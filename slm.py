# slm.py

import math
import re
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as gradient_checkpoint

from tokenizer import SylvaTokenizer

# ============================================================
# 1. Model Config
# ============================================================
#
# 本文件统一使用下面的形状符号：
#   B    = batch size，一个 batch 中的样本数；
#   T    = sequence length，当前前向输入的 token 数；
#   C    = hidden size，也就是每个 token 的隐藏向量维度；
#   V    = vocab size，tokenizer 词表大小；
#   L    = num layers，Transformer block 层数；
#   H    = num attention heads，Q 的注意力头数；
#   Hkv  = num key/value heads，K/V 的注意力头数；
#   G    = H / Hkv，GQA 中每个 KV head 需要复制给多少个 Q head；
#   D    = head dim，单个 attention head 的维度，D = C / H；
#   I    = intermediate size，SwiGLU FFN 的中间层宽度。

@dataclass
class LMConfig:
    """
    语言模型结构配置。

    这份配置只描述模型结构和模型内部 loss 所需的信息；
    batch size、学习率、epoch 等训练过程参数放在 trainer.py 的 TrainingConfig 中。
    """

    # tokenizer / sequence
    vocab_size: int = 6400  # V：Sylva tokenizer 的词表大小，embedding 和 lm_head 都使用它。
    max_seq_len: int = 340  # T_max：RoPE cache 和训练样本允许的最大上下文长度。

    # transformer
    hidden_size: int = 768  # C：每个 token 进入 Transformer 后的隐藏向量维度。
    num_layers: int = 8  # L：堆叠多少个 TransformerBlock。
    num_heads: int = 8  # H：Q 的 attention head 数。
    num_kv_heads: Optional[int] = 4  # Hkv：K/V 的 head 数；小于 H 时就是 GQA。

    # FFN
    intermediate_size: Optional[int] = None  # I：SwiGLU 中 gate/up 分支的输出维度；None 时自动计算。
    multiple_of: int = 256  # I 会向上取整到这个倍数，利于 GPU kernel 对齐。

    # norm / dropout / init
    dropout: float = 0.0  # 训练时 attention output、FFN output、embedding 后使用的 dropout 概率。
    rms_norm_eps: float = 1e-6  # RMSNorm 分母中的 eps，防止除零并稳定 bf16/fp16。
    initializer_range: float = 0.02  # Linear/Embedding 权重正态初始化的标准差。
    ignore_index: int = -100  # labels 中被忽略的位置，例如 padding 后的无效 token。

    # RoPE
    rope_theta: float = 1000000.0  # RoPE 的频率基数；较大 theta 更接近 Sylva/Qwen 风格。

    # misc
    tie_word_embeddings: bool = True  # True 时 lm_head.weight 与 token embedding 共享参数。
    use_cache: bool = True  # 推理时是否默认返回 KV cache，加速逐 token 生成。
    use_gradient_checkpointing: bool = False  # 训练时是否重算 block 激活来节省显存，默认关闭。

    def __post_init__(self):
        # 如果用户没有显式指定 Hkv，就退化为普通 MHA：Hkv = H。
        if self.num_kv_heads is None:
            self.num_kv_heads = self.num_heads

        # C 必须能平均切成 H 个 head，否则无法 reshape 到 [B, H, T, D]。
        if self.hidden_size % self.num_heads != 0:
            raise ValueError(
                f"hidden_size={self.hidden_size} must be divisible by "
                f"num_heads={self.num_heads}"
            )

        # GQA 需要 H 是 Hkv 的整数倍，才能把每个 KV head 复制给固定数量的 Q head。
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_heads={self.num_heads} must be divisible by "
                f"num_kv_heads={self.num_kv_heads}"
            )

        # 序列长度必须为正，否则 RoPE cache 没有可构造的 position。
        if self.max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive.")

        # 词表大小必须为正，否则 embedding/lm_head 都无法建立。
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive.")

        # ignore_index 必须是整数，因为 torch.nn.functional.cross_entropy 要求整数类别 id。
        if not isinstance(self.ignore_index, int):
            raise TypeError("ignore_index must be an integer.")

        # 若未手动指定 FFN 宽度，则使用 LLaMA/SwiGLU 常用的 8/3 * C，再对齐到 multiple_of。
        if self.intermediate_size is None:
            # LLaMA-style SwiGLU FFN width.
            # 因为 SwiGLU 有 gate_proj 和 up_proj 两条上投影分支，
            # 所以不建议继续使用 4 * hidden_size。
            hidden = int(8 * self.hidden_size / 3)
            self.intermediate_size = find_multiple(hidden, self.multiple_of)


def find_multiple(n: int, multiple: int) -> int:
    """把 n 向上取整到 multiple 的整数倍，用于让 FFN 宽度更适合 GPU 矩阵乘。"""
    # multiple <= 0 表示调用方不想做对齐，直接返回原始 n。
    if multiple <= 0:
        return n

    # (n + multiple - 1) // multiple 是整数向上取整，再乘回 multiple。
    return multiple * ((n + multiple - 1) // multiple)


# ============================================================
# 2. RMSNorm
# ============================================================

class RMSNorm(nn.Module):
    """
    Root Mean Square LayerNorm。

    输入 shape：
        x: 任意形状 [..., dim]

    输出 shape：
        与输入完全相同 [..., dim]

    与 LayerNorm 不同，RMSNorm 不减均值，只按最后一维的均方根缩放；
    这在 LLaMA/Sylva 一类 decoder-only 模型里更常见，也更省一点计算。
    """

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()

        # eps 用在 rsqrt(mean(x^2) + eps)，避免全零向量导致除零。
        self.eps = eps
        # weight: [dim]，对最后一维每个通道做可学习缩放。
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 保存输入 dtype；bf16/fp16 训练时，归一化内部用 fp32 算更稳定，最后再转回去。
        orig_dtype = x.dtype

        # x.float(): [..., dim]，只改变 dtype，不改变 shape。
        x = x.float()
        # variance: [..., 1]，最后一维求 mean(x^2)，保留维度以便广播。
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        # x: [..., dim]，每个 token/向量除以自己的 RMS。
        x = x * torch.rsqrt(variance + self.eps)

        # self.weight 会按最后一维广播；输出 shape 仍是 [..., dim]。
        return (self.weight * x).to(orig_dtype)


# ============================================================
# 3. RoPE
# ============================================================

def precompute_rope_cache(
    head_dim: int,
    max_seq_len: int,
    theta: float = 10000.0,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    预计算 RoPE 所需的 cos/sin 查表。

    输入：
        head_dim: D，单个 attention head 的维度，必须是偶数；
        max_seq_len: T_max，可支持的最大位置数；
        theta: RoPE 频率基数；
        device: 可选，指定 cache 创建在哪个设备上。

    输出：
        cos: [max_seq_len, head_dim]
        sin: [max_seq_len, head_dim]

    shape 变化：
        inv_freq: [D/2]
        positions: [T_max]
        freqs = outer(positions, inv_freq): [T_max, D/2]
        repeat_interleave 后 cos/sin: [T_max, D]
    """
    # RoPE 每两个通道组成一对二维旋转平面，所以 D 必须是偶数。
    if head_dim % 2 != 0:
        raise ValueError(f"RoPE requires even head_dim, got {head_dim}")

    # inv_freq: [D/2]，第 i 个旋转平面的角速度。
    inv_freq = 1.0 / (
        theta ** (
            torch.arange(
                0,
                head_dim,
                2,
                dtype=torch.float32,
                device=device,
            ) / head_dim
        )
    )

    # positions: [T_max]，从 0 到 max_seq_len-1 的位置编号。
    positions = torch.arange(
        max_seq_len,
        dtype=torch.float32,
        device=device,
    )

    # freqs: [T_max, D/2]，每个位置在每个旋转平面的角度。
    freqs = torch.outer(positions, inv_freq)

    # repeat_interleave 得到 [cos0, cos0, cos1, cos1, ...]，匹配 rotate_half 的成对旋转布局。
    cos = freqs.cos().repeat_interleave(2, dim=-1)
    # sin 与 cos 同 shape: [T_max, D]。
    sin = freqs.sin().repeat_interleave(2, dim=-1)

    # 返回的 cache 不参与训练，只作为后续 attention 的位置编码查表。
    return cos, sin


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """
    RoPE 中的二维旋转辅助函数。

    输入 shape：
        x: [..., D]

    输出 shape：
        与输入相同 [..., D]

    每两个相邻通道组成一组：
        (x0, x1) -> (-x1, x0)
    """
    # [..., D] -> [..., D/2, 2]，把最后一维按相邻两个通道分组。
    x = x.reshape(*x.shape[:-1], -1, 2)

    # x1/x2: [..., D/2]，分别取每组的第 0/1 个通道。
    x1, x2 = x.unbind(dim=-1)

    # stack 后 [..., D/2, 2]，flatten 后回到 [..., D]。
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_offset: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    对 Q/K 应用 RoPE 位置编码。

    输入 shape：
        q: [B, H, T, D]
        k: [B, Hkv, T, D]
        cos/sin: [T_max, D]
        position_offset: KV cache 已经缓存的历史长度。

    输出 shape：
        q: [B, H, T, D]
        k: [B, Hkv, T, D]
    """
    # seq_len = T，当前这次 forward 传入的 token 数。
    seq_len = q.size(-2)

    # cos: [T, D]，截取当前 token 对应的位置；带 cache 时从 position_offset 开始。
    cos = cos[position_offset: position_offset + seq_len].to(
        device=q.device,
        dtype=q.dtype,
    )

    # sin: [T, D]，与 cos 同步截取并移动到 q 所在设备/dtype。
    sin = sin[position_offset: position_offset + seq_len].to(
        device=q.device,
        dtype=q.dtype,
    )

    # cos/sin: [1, 1, T, D]，方便广播到 q 的 [B, H, T, D] 和 k 的 [B, Hkv, T, D]。
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)

    # q/k 的 shape 不变；每个 head 内最后一维按二维平面做旋转。
    q = q * cos + rotate_half(q) * sin
    k = k * cos + rotate_half(k) * sin

    # 返回应用位置编码后的 q/k，shape 分别仍是 [B, H, T, D] 与 [B, Hkv, T, D]。
    return q, k


# ============================================================
# 4. Attention
# ============================================================

def repeat_kv(x: torch.Tensor, num_repeats: int) -> torch.Tensor:
    """
    GQA 中把 K/V heads 复制到 Q heads 数量。

    输入 shape：
        x: [B, Hkv, T, D]
        num_repeats: G = H / Hkv

    输出 shape：
        [B, H, T, D]
    """
    # 如果 H == Hkv，说明不是 GQA，不需要复制，直接返回原 tensor。
    if num_repeats == 1:
        return x

    # 解包 shape：B=batch，Hkv=KV head 数，T=序列长度，D=head 维度。
    bsz, num_kv_heads, seq_len, head_dim = x.shape

    # [B, Hkv, T, D] -> [B, Hkv, 1, T, D] -> [B, Hkv, G, T, D]
    # expand 只创建视图，不真的复制数据。
    x = x[:, :, None, :, :].expand(
        bsz,
        num_kv_heads,
        num_repeats,
        seq_len,
        head_dim,
    )

    # [B, Hkv, G, T, D] -> [B, Hkv*G, T, D]，也就是 [B, H, T, D]。
    return x.reshape(
        bsz,
        num_kv_heads * num_repeats,
        seq_len,
        head_dim,
    )


class Attention(nn.Module):
    """
    带 RoPE、QK-Norm、GQA、KV cache 的 causal self-attention。

    训练时典型输入：
        x: [B, T, C]
        past_key_value: None
        use_cache: False

    推理首轮 prompt：
        x: [B, T_prompt, C]
        past_key_value: None
        use_cache: True

    推理后续逐 token：
        x: [B, 1, C]
        past_key_value: (past_k, past_v)
    """

    def __init__(self, config: LMConfig):
        super().__init__()

        # C：模型隐藏维度，attention 输入和输出都保持这个维度。
        self.hidden_size = config.hidden_size
        # H：Q 的 head 数。
        self.num_heads = config.num_heads
        # Hkv：K/V 的 head 数；小于 H 时启用 GQA。
        self.num_kv_heads = config.num_kv_heads
        # D：每个 head 的维度，满足 C = H * D。
        self.head_dim = config.hidden_size // config.num_heads
        # G：每个 KV head 复制给多少个 Q head。
        self.num_kv_groups = config.num_heads // config.num_kv_heads
        # attention 概率 dropout；训练时启用，eval 时自动为 0。
        self.dropout = config.dropout

        # q_proj: [B, T, C] -> [B, T, H*D]；因为 H*D=C，所以输出最后一维仍等于 C。
        self.q_proj = nn.Linear(
            config.hidden_size,
            config.num_heads * self.head_dim,
            bias=False,
        )

        # k_proj: [B, T, C] -> [B, T, Hkv*D]；GQA 下 Hkv*D < C。
        self.k_proj = nn.Linear(
            config.hidden_size,
            config.num_kv_heads * self.head_dim,
            bias=False,
        )

        # v_proj: [B, T, C] -> [B, T, Hkv*D]；与 K 使用相同 head 数。
        self.v_proj = nn.Linear(
            config.hidden_size,
            config.num_kv_heads * self.head_dim,
            bias=False,
        )

        # q_norm/k_norm: 对每个 head 的 D 维向量做 RMSNorm，稳定 QK 点积尺度。
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)

        # o_proj: [B, T, H*D] -> [B, T, C]，把多头注意力结果投影回模型维度。
        self.o_proj = nn.Linear(
            config.num_heads * self.head_dim,
            config.hidden_size,
            bias=False,
        )

        # residual dropout: 对 attention 输出做 dropout，shape 不变。
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_offset: int = 0,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:

        # x: [B, T, C]，取出 batch size 与当前序列长度。
        bsz, seq_len, _ = x.shape

        # q: [B, T, H*D]，k/v: [B, T, Hkv*D]。
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # q: [B, T, H, D] -> [B, H, T, D]，把 head 维挪到序列维前面。
        q = q.view(
            bsz,
            seq_len,
            self.num_heads,
            self.head_dim,
        ).transpose(1, 2)

        # k: [B, T, Hkv, D] -> [B, Hkv, T, D]。
        k = k.view(
            bsz,
            seq_len,
            self.num_kv_heads,
            self.head_dim,
        ).transpose(1, 2)

        # v: [B, T, Hkv, D] -> [B, Hkv, T, D]。
        v = v.view(
            bsz,
            seq_len,
            self.num_kv_heads,
            self.head_dim,
        ).transpose(1, 2)

        # q/k norm 不改变 shape：q [B, H, T, D]，k [B, Hkv, T, D]。
        q = self.q_norm(q)
        k = self.k_norm(k)

        # 应用 RoPE 后 shape 不变；position_offset 用于 cache 推理时的位置续接。
        q, k = apply_rotary_pos_emb(
            q,
            k,
            cos,
            sin,
            position_offset=position_offset,
        )

        # 如果传入过去的 K/V cache，把历史 K/V 接到当前 K/V 前面。
        if past_key_value is not None:
            # past_k/past_v: [B, Hkv, T_past, D]。
            past_k, past_v = past_key_value

            # k/v: [B, Hkv, T_past + T, D]。
            k = torch.cat((past_k, k), dim=2)
            v = torch.cat((past_v, v), dim=2)

        # use_cache=True 时返回新的完整 K/V；训练时通常为 None，避免额外显存。
        present_key_value = (k, v) if use_cache else None

        # GQA 展开：k_attn/v_attn: [B, H, T_total, D]，与 q 的 H 对齐。
        k_attn = repeat_kv(k, self.num_kv_groups)
        v_attn = repeat_kv(v, self.num_kv_groups)

        # 默认不手工构造 mask，优先交给 SDPA 的 is_causal fast path。
        attn_mask = None

        # 训练 / prompt 全量前向时，可以直接使用 causal kernel。
        # q 和 k 从同一个序列来，且没有 past cache，因此 is_causal=True 即可。
        is_causal = past_key_value is None and seq_len > 1

        # 使用 KV cache 且一次输入多个 token 时，需要显式构造 causal mask。
        # 普通逐 token generate 时 seq_len=1，不需要 mask。
        if past_key_value is not None and seq_len > 1:
            # total_k_len = T_past + T，表示当前可被注意力访问的全部 K 长度。
            total_k_len = k_attn.size(-2)

            # q_pos: [T, 1]，当前 query token 在全局上下文中的绝对位置。
            q_pos = torch.arange(
                position_offset,
                position_offset + seq_len,
                device=x.device,
            ).unsqueeze(-1)

            # k_pos: [1, T_total]，全部 key token 的绝对位置。
            k_pos = torch.arange(
                total_k_len,
                device=x.device,
            ).unsqueeze(0)

            # attn_mask: [1, 1, T, T_total]；True 表示允许 q 看到对应 k。
            attn_mask = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)
            # 已经给了显式 mask，就不能再让 SDPA 自动生成 causal mask。
            is_causal = False

        # SDPA 输入：
        #   q:      [B, H, T, D]
        #   k_attn: [B, H, T_total, D]
        #   v_attn: [B, H, T_total, D]
        # 输出 y: [B, H, T, D]
        y = F.scaled_dot_product_attention(
            q,
            k_attn,
            v_attn,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal,
        )

        # [B, H, T, D] -> [B, T, H, D] -> [B, T, C]，把多头结果拼回隐藏维。
        y = y.transpose(1, 2).contiguous().view(
            bsz,
            seq_len,
            self.hidden_size,
        )

        # [B, T, C] -> [B, T, C]，输出投影混合各个 head 的信息。
        y = self.o_proj(y)
        # dropout 不改变 shape。
        y = self.resid_dropout(y)

        # 返回 attention 输出 [B, T, C]，以及可选 KV cache。
        return y, present_key_value


# ============================================================
# 5. SwiGLU FFN
# ============================================================

class FeedForward(nn.Module):
    """
    LLaMA 风格 SwiGLU 前馈网络。

    输入 shape：
        x: [B, T, C]

    内部 shape：
        gate_proj(x): [B, T, I]
        up_proj(x):   [B, T, I]
        silu(gate) * up: [B, T, I]
        down_proj(...):  [B, T, C]

    输出 shape：
        [B, T, C]
    """

    def __init__(self, config: LMConfig):
        super().__init__()

        # gate_proj: [B, T, C] -> [B, T, I]，生成门控分支。
        self.gate_proj = nn.Linear(
            config.hidden_size,
            config.intermediate_size,
            bias=False,
        )

        # up_proj: [B, T, C] -> [B, T, I]，生成被门控的内容分支。
        self.up_proj = nn.Linear(
            config.hidden_size,
            config.intermediate_size,
            bias=False,
        )

        # down_proj: [B, T, I] -> [B, T, C]，把 FFN 宽度投回隐藏维。
        self.down_proj = nn.Linear(
            config.intermediate_size,
            config.hidden_size,
            bias=False,
        )

        # dropout 不改变 shape，用于正则化 FFN 输出。
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # gate_proj(x): [B, T, I]；silu 后仍是 [B, T, I]。
        # up_proj(x): [B, T, I]；逐元素相乘得到 SwiGLU 激活 [B, T, I]。
        x = F.silu(self.gate_proj(x)) * self.up_proj(x)
        # [B, T, I] -> [B, T, C]。
        x = self.down_proj(x)
        # [B, T, C] -> [B, T, C]。
        x = self.dropout(x)

        # 返回 FFN 输出，供 TransformerBlock 做 residual add。
        return x


# ============================================================
# 6. Transformer Block
# ============================================================

class TransformerBlock(nn.Module):
    """
    一个 Pre-Norm Transformer decoder block。

    输入 shape：
        x: [B, T, C]

    计算流程：
        1. norm1(x) -> attention -> residual add，shape 始终 [B, T, C]
        2. norm2(x) -> SwiGLU FFN -> residual add，shape 始终 [B, T, C]

    输出 shape：
        x: [B, T, C]
        present_key_value: None 或 (k, v)
            k/v shape: [B, Hkv, T_total, D]
    """

    def __init__(self, config: LMConfig):
        super().__init__()

        # attention 前的 RMSNorm；输入/输出都是 [B, T, C]。
        self.input_layernorm = RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
        )

        # causal self-attention；输入/输出都是 [B, T, C]。
        self.self_attn = Attention(config)

        # FFN 前的 RMSNorm；输入/输出都是 [B, T, C]。
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
        )

        # SwiGLU FFN；输入/输出都是 [B, T, C]。
        self.mlp = FeedForward(config)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_offset: int = 0,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:

        # input_layernorm(x): [B, T, C] -> [B, T, C]。
        # self_attn(...): [B, T, C] -> attn_out [B, T, C]，present_key_value 可选。
        attn_out, present_key_value = self.self_attn(
            self.input_layernorm(x),
            cos,
            sin,
            position_offset=position_offset,
            past_key_value=past_key_value,
            use_cache=use_cache,
        )

        # 第一个残差连接：原 x [B, T, C] + attn_out [B, T, C] -> [B, T, C]。
        x = x + attn_out
        # 第二个残差连接：x + mlp(norm(x))，shape 始终 [B, T, C]。
        x = x + self.mlp(self.post_attention_layernorm(x))

        # 返回 block 输出，以及推理时使用的 KV cache。
        return x, present_key_value


# ============================================================
# 7. Output Dataclass
# ============================================================

@dataclass
class CausalLMOutput:
    """模型 forward 的结构化返回值。"""

    logits: torch.Tensor  # [B, T_logits, V]，训练时 T_logits=T，推理可只保留最后若干 token。
    loss: Optional[torch.Tensor] = None  # 标量 loss；只有传入 labels 时才计算。
    past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None  # 每层的 K/V cache。


# ============================================================
# 8. Main Model
# ============================================================

class LMModel(nn.Module):
    """
    Sylva/LLaMA 风格 decoder-only causal language model。

    训练输入：
        input_ids: [B, T]
        labels:    [B, T]

    训练输出：
        logits: [B, T, V]
        loss:   scalar，使用 logits[:, :-1] 预测 labels[:, 1:]

    推理输入：
        首轮 prompt: input_ids [B, T_prompt], past_key_values=None
        后续 token:  input_ids [B, 1], past_key_values=上一轮返回的 cache

    推理输出：
        logits: [B, logits_to_keep, V] 或 [B, T, V]
        past_key_values: L 层 K/V cache
    """

    def __init__(self, config: LMConfig):
        super().__init__()

        # 保存配置，forward、optimizer、checkpoint 都会读取。
        self.config = config
        # D = C / H，单个 attention head 的维度。
        self.head_dim = config.hidden_size // config.num_heads

        # token embedding: input_ids [B, T] -> hidden states [B, T, C]。
        self.tok_embeddings = nn.Embedding(
            config.vocab_size,
            config.hidden_size,
        )

        # embedding dropout: [B, T, C] -> [B, T, C]。
        self.emb_dropout = nn.Dropout(config.dropout)

        # L 个 TransformerBlock，每层输入/输出都是 [B, T, C]。
        self.layers = nn.ModuleList([
            TransformerBlock(config)
            for _ in range(config.num_layers)
        ])

        # final RMSNorm: [B, T, C] -> [B, T, C]。
        self.norm = RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
        )

        # lm_head: [B, T, C] -> [B, T, V]，把隐藏向量映射到词表 logits。
        self.lm_head = nn.Linear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
        )

        # RoPE cache: cos/sin 都是 [T_max, D]，所有层共享同一份位置编码查表。
        cos, sin = precompute_rope_cache(
            head_dim=self.head_dim,
            max_seq_len=config.max_seq_len,
            theta=config.rope_theta,
        )

        # persistent=False 表示保存 checkpoint 时不保存 cache；加载后可按 config 重新构造。
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        # 对 Linear/Embedding 执行统一初始化。
        self.apply(self._init_weights)

        # 权重绑定：lm_head.weight 与 tok_embeddings.weight 共用同一块参数，减少参数量并常提升小模型效果。
        if config.tie_word_embeddings:
            self.lm_head.weight = self.tok_embeddings.weight

        # 缩放 residual 分支末端投影，降低深层残差累积带来的初始化不稳定。
        self._scale_residual_projections()

    def _init_weights(self, module: nn.Module) -> None:
        """初始化 Linear 和 Embedding 权重。"""
        # Linear 权重: 正态分布 N(0, initializer_range)。
        if isinstance(module, nn.Linear):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=self.config.initializer_range,
            )

            # 当前模型大部分 Linear 都 bias=False；若以后有 bias，这里初始化为 0。
            if module.bias is not None:
                nn.init.zeros_(module.bias)

        # Embedding 权重: [V, C]，同样使用 N(0, initializer_range)。
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=self.config.initializer_range,
            )

    def _scale_residual_projections(self) -> None:
        """
        GPT-2 风格 residual branch scaling:
            1 / sqrt(2 * num_layers)

        被缩放的参数：
            attention o_proj.weight: [C, C]
            FFN down_proj.weight: [C, I]

        目的：
            每个 block 有 attention 和 FFN 两条 residual 分支；
            初始化时缩小分支末端投影，有助于稳定深层残差流。
        """
        # scale 是一个标量，与层数 L 相关。
        scale = 1.0 / math.sqrt(2 * self.config.num_layers)

        # 遍历每一层 block，原地缩放 attention 与 FFN 的输出投影权重。
        for layer in self.layers:
            layer.self_attn.o_proj.weight.data.mul_(scale)
            layer.mlp.down_proj.weight.data.mul_(scale)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: Optional[bool] = None,
        logits_to_keep: int = 0,
    ) -> CausalLMOutput:
        """
        模型前向传播。

        输入：
            input_ids: [B, T]
                每个元素是 tokenizer 产生的 token id。

            labels: Optional[[B, T]]
                与 input_ids 同长度、同位置对齐；
                模型内部使用 logits[:, :-1] 预测 labels[:, 1:]。

            past_key_values:
                None 或长度为 L 的列表；
                每层元素为 (past_k, past_v)，shape 都是 [B, Hkv, T_past, D]。

            use_cache:
                True 时返回新的 KV cache；训练时一般为 False。

            logits_to_keep:
                labels=None 时可只计算最后几个 token 的 logits；
                例如推理采样只需要最后一个 token，所以设置为 1。

        输出：
            logits:
                训练时 [B, T, V]；
                推理且 logits_to_keep=1 时 [B, 1, V]。

            loss:
                labels is None 时为 None；
                labels 不为 None 时是一个标量。

            past_key_values:
                use_cache=True 时为 L 层 K/V cache，否则为 None。
        """
        # input_ids 必须是二维 [B, T]，不能传 [T] 或 [B, T, 1]。
        if input_ids.ndim != 2:
            raise ValueError(
                f"input_ids must have shape [batch, seq_len], "
                f"got {tuple(input_ids.shape)}"
            )

        # 未显式指定 use_cache 时：eval 推理默认开 cache，train 训练默认关 cache。
        if use_cache is None:
            use_cache = self.config.use_cache and not self.training

        # bsz=B，seq_len=T。
        bsz, seq_len = input_ids.shape

        # 没有历史 cache：每层 past 都是 None，当前位置从 0 开始。
        if past_key_values is None:
            past_key_values = [None] * self.config.num_layers
            position_offset = 0
        else:
            # 有历史 cache 时，必须每一层都有一份 K/V。
            if len(past_key_values) != self.config.num_layers:
                raise ValueError(
                    f"past_key_values should contain {self.config.num_layers} layers, "
                    f"got {len(past_key_values)}"
                )

            # past_key_values[0][0]: 第 0 层 past_k，shape [B, Hkv, T_past, D]。
            # size(2) 就是历史 token 数 T_past，也是当前 RoPE 的 position_offset。
            position_offset = past_key_values[0][0].size(2)

        # RoPE cache 只预计算到 max_seq_len；总上下文超过它时必须报错。
        if position_offset + seq_len > self.config.max_seq_len:
            raise ValueError(
                f"sequence length {position_offset + seq_len} exceeds "
                f"max_seq_len={self.config.max_seq_len}. "
                f"Increase config.max_seq_len or crop context."
            )

        # token embedding: input_ids [B, T] -> x [B, T, C]。
        x = self.tok_embeddings(input_ids)
        # embedding dropout: x [B, T, C] -> [B, T, C]。
        x = self.emb_dropout(x)

        # 若 use_cache=True，逐层收集 present_key_value；否则保持 None，节省训练显存。
        new_past_key_values = [] if use_cache else None

        # 依次通过 L 个 TransformerBlock；每层 x 的 shape 都保持 [B, T, C]。
        for layer, past in zip(self.layers, past_key_values):
            # gradient checkpointing 只在训练、不开 cache、没有 past 时启用。
            # 它会丢弃中间激活，在反向传播时重算 block，换取更低显存占用。
            can_checkpoint = (
                self.training
                and self.config.use_gradient_checkpointing
                and not use_cache
                and past is None
            )

            if can_checkpoint:
                # checkpoint 要求闭包输入/输出主要是 Tensor；这里只把 hidden_states 作为显式输入。
                def layer_forward(
                    hidden_states: torch.Tensor,
                    current_layer: TransformerBlock = layer,
                    current_position_offset: int = position_offset,
                ) -> torch.Tensor:
                    # hidden_states: [B, T, C] -> layer_out: [B, T, C]。
                    # current_layer/current_position_offset 用默认参数绑定当前循环值，
                    # 避免 backward 重算时闭包引用到循环结束后的最后一层。
                    layer_out, _ = current_layer(
                        hidden_states,
                        self.rope_cos,
                        self.rope_sin,
                        position_offset=current_position_offset,
                        past_key_value=None,
                        use_cache=False,
                    )
                    return layer_out

                # x: [B, T, C] -> [B, T, C]；反向传播时会重跑 layer_forward。
                x = gradient_checkpoint(
                    layer_forward,
                    x,
                    use_reentrant=False,
                )
                # checkpoint 训练路径不生成 cache。
                present = None
            else:
                # 常规路径：x [B, T, C] -> x [B, T, C]，present 可为 None 或当前层 KV cache。
                x, present = layer(
                    x,
                    self.rope_cos,
                    self.rope_sin,
                    position_offset=position_offset,
                    past_key_value=past,
                    use_cache=use_cache,
                )

            # 推理 cache 路径：收集每层 present，供下一步生成复用。
            if use_cache:
                new_past_key_values.append(present)

        # final RMSNorm: [B, T, C] -> [B, T, C]。
        x = self.norm(x)

        # 推理时通常只需要最后 logits_to_keep 个 token 的 logits，减少 lm_head 计算。
        if labels is None and logits_to_keep > 0:
            # x_for_logits: [B, logits_to_keep, C]。
            x_for_logits = x[:, -logits_to_keep:, :]
        else:
            # 训练或需要完整 logits 时：x_for_logits [B, T, C]。
            x_for_logits = x

        # lm_head: [B, T_logits, C] -> logits [B, T_logits, V]。
        logits = self.lm_head(x_for_logits)

        # 默认不计算 loss；只有训练传入 labels 时才计算。
        loss = None

        if labels is not None:
            # labels 必须与 input_ids 一样是 [B, T]，因为内部会统一 shift。
            if labels.shape != input_ids.shape:
                raise ValueError(
                    f"labels shape {tuple(labels.shape)} must match "
                    f"input_ids shape {tuple(input_ids.shape)}"
                )

            # shift_logits: [B, T-1, V]，第 i 个位置预测第 i+1 个 token。
            shift_logits = logits[:, :-1, :].contiguous()
            # shift_labels: [B, T-1]，真实目标从 labels 的第 1 个 token 开始。
            shift_labels = labels[:, 1:].contiguous()

            # flatten 后：
            #   shift_logits -> [B*(T-1), V]
            #   shift_labels -> [B*(T-1)]
            # ignore_index 的位置不参与 loss，也不贡献梯度。
            loss = F.cross_entropy(
                shift_logits.reshape(-1, shift_logits.size(-1)),
                shift_labels.reshape(-1),
                ignore_index=self.config.ignore_index,
            )

        # 返回 logits、可选 loss、可选 KV cache。
        return CausalLMOutput(
            logits=logits,
            loss=loss,
            past_key_values=new_past_key_values,
        )

    @torch.no_grad()
    def get_num_params(self, non_embedding: bool = False) -> int:
        """
        统计模型参数量。

        参数：
            non_embedding=False:
                返回全模型参数量；
            non_embedding=True:
                从总参数中扣掉 token embedding 参数，便于和论文/项目里常见口径对齐。
        """
        # total 是所有 requires_grad/不 requires_grad 参数的元素总数。
        total = sum(p.numel() for p in self.parameters())

        if non_embedding:
            # 只扣 tok_embeddings；如果 tie_word_embeddings=True，lm_head 与 embedding 共享同一块参数。
            total -= self.tok_embeddings.weight.numel()

        return total

    def configure_optimizers(
        self,
        weight_decay: float = 0.1,
        learning_rate: float = 3e-4,
        betas: Tuple[float, float] = (0.9, 0.95),
        device_type: str = "cuda",
    ) -> torch.optim.Optimizer:
        """
        AdamW 参数分组：
            - dim >= 2 的矩阵参数使用 weight decay
            - norm / bias / 1D 参数不使用 weight decay

        这样分组的原因：
            Linear/Embedding 的二维权重适合做权重衰减；
            RMSNorm 的缩放参数是一维向量，做 weight decay 往往会伤害稳定性。
        """
        decay_params = []
        nodecay_params = []
        seen = set()

        for _, param in self.named_parameters():
            # 冻结参数不交给 optimizer。
            if not param.requires_grad:
                continue

            # tie_word_embeddings=True 时，lm_head.weight 和 tok_embeddings.weight 是同一对象；
            # 用 id 去重可以避免同一参数被放进 optimizer 两次。
            if id(param) in seen:
                continue

            seen.add(id(param))

            # 矩阵/张量权重走 decay；标量/向量参数走 no_decay。
            if param.dim() >= 2:
                decay_params.append(param)
            else:
                nodecay_params.append(param)

        optim_groups = [
            {
                "params": decay_params,
                "weight_decay": weight_decay,
            },
            {
                "params": nodecay_params,
                "weight_decay": 0.0,
            },
        ]

        # PyTorch 新版本的 AdamW 在 CUDA 上支持 fused=True，4090 上通常更快。
        fused_available = "fused" in torch.optim.AdamW.__init__.__code__.co_varnames
        use_fused = fused_available and device_type == "cuda"

        kwargs = {
            "lr": learning_rate,
            "betas": betas,
        }

        if use_fused:
            kwargs["fused"] = True

        # 返回标准 torch.optim.Optimizer，trainer.py 负责 scheduler/step/zero_grad。
        optimizer = torch.optim.AdamW(
            optim_groups,
            **kwargs,
        )

        return optimizer


# ============================================================
# 9. Checkpoint Utils
# ============================================================

def clean_state_dict(state_dict: dict) -> dict:
    """
    清理 DataParallel / DDP / torch.compile 可能产生的前缀。

    输入：
        state_dict: checkpoint 中保存的参数字典。

    输出：
        key 已移除 module. / _orig_mod. 前缀的新字典。
    """
    cleaned = {}

    for key, value in state_dict.items():
        # DDP/DataParallel 常见前缀：module.
        # torch.compile 包装模型后常见前缀：_orig_mod.
        for prefix in ("module.", "_orig_mod."):
            if key.startswith(prefix):
                key = key[len(prefix):]

        cleaned[key] = value

    return cleaned


def _tensor_shape(value) -> Optional[Tuple[int, ...]]:
    """以普通 tuple 读取 tensor/array-like 的 shape。"""
    shape = getattr(value, "shape", None)
    if shape is None:
        return None

    return tuple(int(dim) for dim in shape)


def _infer_config_from_state_dict(
    state_dict: dict,
    tokenizer: SylvaTokenizer,
) -> Optional[dict]:
    """
    从纯 state_dict 推断 LMConfig 字段。

    best_model.pt 为了推理方便只保存权重，不包含 resolved_lm_config。
    当训练结构不是默认 8 层/8 heads 时，需要从权重 shape 恢复结构。
    """
    if not isinstance(state_dict, dict):
        return None

    state_dict = clean_state_dict(state_dict)

    embedding_shape = _tensor_shape(state_dict.get("tok_embeddings.weight"))
    q_norm_shape = _tensor_shape(state_dict.get("layers.0.self_attn.q_norm.weight"))
    k_proj_shape = _tensor_shape(state_dict.get("layers.0.self_attn.k_proj.weight"))
    gate_proj_shape = _tensor_shape(state_dict.get("layers.0.mlp.gate_proj.weight"))

    if (
        embedding_shape is None
        or len(embedding_shape) != 2
        or q_norm_shape is None
        or len(q_norm_shape) != 1
        or k_proj_shape is None
        or len(k_proj_shape) != 2
    ):
        return None

    hidden_size = int(embedding_shape[1])
    head_dim = int(q_norm_shape[0])
    k_proj_out = int(k_proj_shape[0])

    if hidden_size <= 0 or head_dim <= 0 or k_proj_out <= 0:
        return None
    if hidden_size % head_dim != 0:
        return None
    if k_proj_out % head_dim != 0:
        return None

    layer_indices = []
    for key in state_dict.keys():
        match = re.match(r"layers\.(\d+)\.", str(key))
        if match:
            layer_indices.append(int(match.group(1)))

    if not layer_indices:
        return None

    num_layers = max(layer_indices) + 1
    num_heads = hidden_size // head_dim
    num_kv_heads = k_proj_out // head_dim

    config_dict = {
        "vocab_size": tokenizer.n_vocab,
        # RoPE cache 不保存在当前 checkpoint 中；1024 覆盖 SFT/DPO 常用推理长度。
        "max_seq_len": 1024,
        "hidden_size": hidden_size,
        "num_layers": num_layers,
        "num_heads": num_heads,
        "num_kv_heads": num_kv_heads,
        "dropout": 0.0,
        "rms_norm_eps": 1e-6,
        "ignore_index": -100,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": True,
        "use_cache": True,
        "use_gradient_checkpointing": False,
    }

    if gate_proj_shape is not None and len(gate_proj_shape) == 2:
        config_dict["intermediate_size"] = int(gate_proj_shape[0])

    return config_dict


def _build_config_from_checkpoint(
    checkpoint: dict,
    tokenizer: SylvaTokenizer,
    fallback_config: Optional[LMConfig] = None,
) -> LMConfig:
    """
    如果 checkpoint 中保存了 resolved_lm_config，则自动恢复模型结构。
    否则使用 fallback_config；
    再否则使用默认小模型配置。
    """
    if fallback_config is not None:
        fallback_config.vocab_size = tokenizer.n_vocab
        return fallback_config

    config_dict = None

    # 完整 checkpoint 会把 TrainingConfig 和 resolved_lm_config 都放在 config 里。
    if isinstance(checkpoint, dict):
        saved_config = checkpoint.get("config", None)

        if isinstance(saved_config, dict):
            resolved = saved_config.get("resolved_lm_config", None)

            if isinstance(resolved, dict):
                config_dict = dict(resolved)

    if config_dict is None and isinstance(checkpoint, dict):
        config_dict = _infer_config_from_state_dict(checkpoint, tokenizer)

    if config_dict is None:
        # 兼容只保存 state_dict 的 best_model.pt：没有配置时使用当前项目默认结构。
        config_dict = {
            "vocab_size": tokenizer.n_vocab,
            "max_seq_len": 340,
            "hidden_size": 768,
            "num_layers": 8,
            "num_heads": 8,
            "num_kv_heads": 4,
            "dropout": 0.0,
            "rms_norm_eps": 1e-6,
            "ignore_index": -100,
            "rope_theta": 1000000.0,
            "tie_word_embeddings": True,
            "use_cache": True,
            "use_gradient_checkpointing": False,
        }

    # tokenizer 是当前事实来源：即使 checkpoint 里写了旧 vocab_size，也以当前 Sylva tokenizer 为准。
    config_dict["vocab_size"] = tokenizer.n_vocab

    # 丢弃非 LMConfig 字段，避免旧 checkpoint 中多余配置导致构造失败。
    valid_keys = set(LMConfig.__dataclass_fields__.keys())

    config_dict = {
        key: value
        for key, value in config_dict.items()
        if key in valid_keys
    }

    return LMConfig(**config_dict)


def _torch_load_checkpoint(model_path: str):
    """
    加载模型文件，兼容不同 PyTorch 版本的 torch.load 参数。

    新版本 PyTorch 可能默认更偏向只加载权重；
    这里显式 weights_only=False，以便完整 checkpoint 也能读取 config/optimizer 等字段。
    """
    try:
        return torch.load(
            model_path,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        return torch.load(model_path, map_location="cpu")


def load_model_and_tokenizer(
    model_path: Optional[str] = None,
    tokenizer_path: str = "model",
    config: Optional[LMConfig] = None,
    device: Optional[str] = None,
    compile_model: bool = False,
    strict: bool = True,
):
    """
    加载 tokenizer 和模型。

    支持两类 checkpoint：
        1. best_model.pt:
            直接保存的 model.state_dict()

        2. latest_checkpoint.pt / best_checkpoint.pt:
            包含:
                {
                    "model_state_dict": ...,
                    "config": ...,
                    ...
                }

    示例：
        model, tokenizer, device = load_model_and_tokenizer(
            model_path="checkpoints_sylva/best_model.pt",
            tokenizer_path="model",
        )
    """
    if device is None:
        # 推理环境有 CUDA 就用 CUDA，否则退回 CPU。
        device = "cuda" if torch.cuda.is_available() else "cpu"

    device = torch.device(device)

    # tokenizer 先加载，因为模型 vocab_size 必须由 tokenizer 决定。
    tokenizer = SylvaTokenizer(tokenizer_path)

    checkpoint = None
    state_dict = None

    if model_path is not None:
        checkpoint = _torch_load_checkpoint(model_path)

        # 完整 checkpoint: {"model_state_dict": ..., "config": ...}
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            # 纯权重文件：best_model.pt 直接就是 state_dict。
            state_dict = checkpoint

    if config is None:
        if isinstance(checkpoint, dict):
            # 有 checkpoint 配置时，尽量恢复训练时的结构。
            config = _build_config_from_checkpoint(
                checkpoint=checkpoint,
                tokenizer=tokenizer,
                fallback_config=None,
            )
        else:
            # 没有 checkpoint 时，创建一个随机初始化的默认模型，主要用于 smoke test。
            config = LMConfig(vocab_size=tokenizer.n_vocab)
    else:
        # 如果用户显式传入 config，也仍然强制同步当前 tokenizer 的 vocab_size。
        config.vocab_size = tokenizer.n_vocab

    model = LMModel(config)

    if state_dict is not None:
        # 清理前缀后再加载，兼容 torch.compile/DDP 保存出来的权重。
        model.load_state_dict(
            clean_state_dict(state_dict),
            strict=strict,
        )

    model = model.to(device)

    if compile_model:
        # 推理也可以 compile，但首次调用会有编译开销。
        model = torch.compile(model)

    # 推理入口默认 eval，关闭 dropout。
    model.eval()

    return model, tokenizer, device


# ============================================================
# 10. Sampling Utils
# ============================================================

def apply_repetition_penalty_(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    repetition_penalty: float,
) -> None:
    """
    对已经出现过的 token 施加重复惩罚，原地修改 logits。

    输入 shape：
        logits: [B, V]
        input_ids: [B, T_generated]

    规则：
        如果某个 token 的 logit 为正，除以 penalty；
        如果 logit 为负，乘以 penalty；
        这样会降低重复 token 被再次采样的概率。
    """
    if repetition_penalty == 1.0:
        return

    for batch_idx in range(input_ids.size(0)):
        # token_ids 是当前样本已经出现过的 token 集合。
        token_ids = torch.unique(input_ids[batch_idx])
        # token_logits: [num_seen_tokens]。
        token_logits = logits[batch_idx, token_ids]

        # torch.where 保持 shape 不变，只改变已出现 token 的 logit。
        logits[batch_idx, token_ids] = torch.where(
            token_logits < 0,
            token_logits * repetition_penalty,
            token_logits / repetition_penalty,
        )


def top_k_top_p_filtering(
    logits: torch.Tensor,
    top_k: Optional[int] = None,
    top_p: float = 1.0,
    min_tokens_to_keep: int = 1,
) -> torch.Tensor:
    """
    对 logits 做 top-k / top-p 过滤。

    输入 shape：
        logits: [B, V]

    输出 shape：
        filtered_logits: [B, V]

    被过滤掉的位置会写成 -inf，softmax 后概率为 0。
    """
    # clone 避免修改调用方传入的 logits。
    logits = logits.clone()
    vocab_size = logits.size(-1)

    if top_k is not None and top_k > 0:
        # 至少保留 min_tokens_to_keep 个 token，最多不超过词表大小。
        top_k = min(max(top_k, min_tokens_to_keep), vocab_size)

        # threshold: [B, 1]，每个 batch 内第 top_k 大的 logit。
        threshold = torch.topk(
            logits,
            top_k,
            dim=-1,
        ).values[..., -1, None]

        # 小于阈值的 token 全部禁用。
        logits = logits.masked_fill(
            logits < threshold,
            float("-inf"),
        )

    if top_p is not None and 0.0 < top_p < 1.0:
        # sorted_logits/sorted_indices: [B, V]，按概率从大到小排序。
        sorted_logits, sorted_indices = torch.sort(
            logits,
            descending=True,
            dim=-1,
        )

        # cumulative_probs: [B, V]，排序后概率累积和。
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        # 累积概率超过 top_p 的位置准备移除。
        sorted_indices_to_remove = cumulative_probs > top_p

        if min_tokens_to_keep > 1:
            sorted_indices_to_remove[..., :min_tokens_to_keep] = False
        else:
            sorted_indices_to_remove[..., 0] = False

        # 保留第一个超过 top_p 的 token，避免过滤过度。
        sorted_indices_to_remove[..., 1:] = (
            sorted_indices_to_remove[..., :-1].clone()
        )
        sorted_indices_to_remove[..., 0] = False

        # 把排序空间中的 mask scatter 回原始 vocab 顺序。
        indices_to_remove = torch.zeros_like(
            logits,
            dtype=torch.bool,
        )

        indices_to_remove.scatter_(
            dim=-1,
            index=sorted_indices,
            src=sorted_indices_to_remove,
        )

        logits = logits.masked_fill(
            indices_to_remove,
            float("-inf"),
        )

    return logits


# ============================================================
# 11. Generate
# ============================================================

StreamCallback = Callable[[str, str], None]


def _prepare_generate_input_ids(
    tokenizer: SylvaTokenizer,
    prompt: str,
    device: torch.device,
) -> torch.Tensor:
    """把 prompt 编码成 [1, T] 的生成输入。"""
    input_ids = tokenizer.encode(
        prompt,
        add_bos=False,
        add_eos=False,
    )

    if len(input_ids) == 0:
        # 空 prompt 时至少给模型一个起始 token。
        if tokenizer.bos_token_id is not None and tokenizer.bos_token_id >= 0:
            input_ids = [tokenizer.bos_token_id]
        else:
            input_ids = [tokenizer.eos_token_id]

    return torch.tensor(
        [input_ids],
        dtype=torch.long,
        device=device,
    )


def _text_delta(previous_text: str, current_text: str) -> str:
    """根据相邻两次完整 decode 文本计算本次新增片段。"""
    if current_text.startswith(previous_text):
        return current_text[len(previous_text):]

    common_len = 0
    max_common_len = min(len(previous_text), len(current_text))
    while (
        common_len < max_common_len
        and previous_text[common_len] == current_text[common_len]
    ):
        common_len += 1

    previous_tail = previous_text[common_len:]
    current_tail = current_text[common_len:]

    max_overlap = min(len(previous_tail), len(current_tail))
    for overlap_len in range(max_overlap, 0, -1):
        if previous_tail[-overlap_len:] == current_tail[:overlap_len]:
            return current_tail[overlap_len:]

    return current_tail


@torch.inference_mode()
def stream_generate(
    model: nn.Module,
    tokenizer: SylvaTokenizer,
    prompt: str,
    max_new_tokens: int = 100,
    temperature: float = 0.8,
    top_k: Optional[int] = 50,
    top_p: float = 0.95,
    repetition_penalty: float = 1.0,
    do_sample: bool = True,
    eos_token_id: Optional[int] = None,
    device: Optional[torch.device] = None,
    use_cache: bool = True,
    skip_special_tokens: bool = True,
    stream_prompt: bool = False,
    on_token: Optional[StreamCallback] = None,
) -> str:
    """
    自回归流式文本生成。

    支持：
        KV cache
        temperature
        top-k
        top-p
        repetition penalty
        greedy decoding

    如果传入 on_token，则每次产生可显示增量时调用:
        on_token(delta_text, full_text)

    返回值仍然是完整 decode 文本，方便调用方保存历史或做后处理。
    """
    if device is None:
        # 从模型参数自动推断所在设备。
        device = next(model.parameters()).device

    # 记住原训练/推理状态，函数结束后恢复。
    model_was_training = model.training
    model.eval()

    input_ids = _prepare_generate_input_ids(
        tokenizer=tokenizer,
        prompt=prompt,
        device=device,
    )

    max_seq_len = model.config.max_seq_len

    # prompt 过长时保留最后 max_seq_len 个 token。
    if input_ids.size(1) > max_seq_len:
        input_ids = input_ids[:, -max_seq_len:]

    # KV cache 模式下，总长度不能超过 RoPE cache 的 max_seq_len。
    if use_cache and input_ids.size(1) + max_new_tokens > max_seq_len:
        raise ValueError(
            f"prompt_len + max_new_tokens = "
            f"{input_ids.size(1)} + {max_new_tokens} exceeds "
            f"max_seq_len={max_seq_len}. "
            f"Please reduce max_new_tokens or increase max_seq_len."
        )

    if eos_token_id is None:
        eos_token_id = tokenizer.eos_token_id

    # generated: [1, T_current]，每轮会在右侧拼接一个新 token。
    generated = input_ids
    # past_key_values 初始为空，首轮 forward 会把 prompt 全部送入模型。
    past_key_values = None

    previous_text = tokenizer.decode(
        generated[0],
        skip_special_tokens=skip_special_tokens,
    )

    if stream_prompt and previous_text and on_token is not None:
        on_token(previous_text, previous_text)

    for _ in range(max_new_tokens):
        if use_cache and past_key_values is not None:
            # cache 已有历史上下文时，只需要把最后一个 token 送进模型。
            model_input = generated[:, -1:]
        else:
            # 非 cache 模式每轮都喂完整上下文；过长时滑动保留最后 max_seq_len。
            if generated.size(1) > max_seq_len:
                model_input = generated[:, -max_seq_len:]
            else:
                model_input = generated

        # logits_to_keep=1 表示只计算最后一个位置的 vocab logits，节省 lm_head 计算。
        outputs = model(
            input_ids=model_input,
            past_key_values=past_key_values,
            use_cache=use_cache,
            logits_to_keep=1,
        )

        if use_cache:
            past_key_values = outputs.past_key_values

        # logits: [1, V]，转 float32 后做采样更稳定。
        logits = outputs.logits[:, -1, :].float()

        apply_repetition_penalty_(
            logits,
            generated,
            repetition_penalty,
        )

        if not do_sample or temperature <= 0:
            # greedy decoding：直接选 logit 最大的 token。
            next_token = torch.argmax(
                logits,
                dim=-1,
                keepdim=True,
            )
        else:
            # temperature 越高，分布越平；越低，越接近贪心。
            logits = logits / temperature

            logits = top_k_top_p_filtering(
                logits,
                top_k=top_k,
                top_p=top_p,
            )

            probs = F.softmax(logits, dim=-1)

            # 按概率采样下一个 token，shape [1, 1]。
            next_token = torch.multinomial(
                probs,
                num_samples=1,
            )

        # 把新 token 拼到序列右侧：[1, T] + [1, 1] -> [1, T+1]。
        generated = torch.cat(
            (generated, next_token),
            dim=1,
        )

        current_text = tokenizer.decode(
            generated[0],
            skip_special_tokens=skip_special_tokens,
        )
        delta = _text_delta(previous_text, current_text)
        previous_text = current_text

        if delta and on_token is not None:
            on_token(delta, current_text)

        # 生成到 eos 就提前结束。
        if eos_token_id is not None and next_token.item() == eos_token_id:
            break

    if model_was_training:
        model.train()

    # 把完整 token 序列 decode 回文本。
    return tokenizer.decode(
        generated[0],
        skip_special_tokens=skip_special_tokens,
    )


@torch.inference_mode()
def generate(
    model: nn.Module,
    tokenizer: SylvaTokenizer,
    prompt: str,
    max_new_tokens: int = 100,
    temperature: float = 0.8,
    top_k: Optional[int] = 50,
    top_p: float = 0.95,
    repetition_penalty: float = 1.0,
    do_sample: bool = True,
    eos_token_id: Optional[int] = None,
    device: Optional[torch.device] = None,
    use_cache: bool = True,
    skip_special_tokens: bool = True,
) -> str:
    """非流式兼容入口；内部复用 stream_generate。"""
    return stream_generate(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        do_sample=do_sample,
        eos_token_id=eos_token_id,
        device=device,
        use_cache=use_cache,
        skip_special_tokens=skip_special_tokens,
        stream_prompt=False,
        on_token=None,
    )


# ============================================================
# 12. Smoke Test
# ============================================================

if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")

    model, tokenizer, device = load_model_and_tokenizer(
        model_path=None,
        tokenizer_path="model",
        compile_model=False,
    )

    print(f"Device: {device}")
    print(f"Tokenizer vocab size: {tokenizer.n_vocab}")
    print(f"Model parameters: {model.get_num_params() / 1e6:.2f}M")
    print(f"Non-embedding parameters: {model.get_num_params(non_embedding=True) / 1e6:.2f}M")

    prompt = "今天天气真"

    output = generate(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        max_new_tokens=50,
        temperature=0.8,
        top_k=50,
        top_p=0.95,
        repetition_penalty=1.05,
        do_sample=True,
        device=device,
        use_cache=True,
        skip_special_tokens=True,
    )

    print("生成结果：")
    print(output)
