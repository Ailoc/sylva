"""Sylva tokenizer + JSONL 数据的单卡预训练入口。

这个文件负责训练流程，不定义模型结构：
    - 模型结构在 slm.py；
    - 数据读取在 dataset.py；
    - tokenizer 适配在 tokenizer.py；
    - 损失曲线绘制在 plot_training_curves.py。

默认目标硬件：
    单张 RTX 4090 / 24GB 显存。

默认训练策略：
    bf16 mixed precision、AdamW、线性 warmup + cosine decay、
    梯度裁剪、梯度累积、按 epoch 保存 checkpoint。
"""

import argparse
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import JsonlPretrainDataset
from slm import LMConfig, LMModel, SylvaTokenizer


def default_model_config() -> Dict[str, Any]:
    """
    返回默认模型结构配置。

    这些字段最终会传给 slm.py 中的 LMConfig。
    vocab_size 不在这里写死，因为它必须由 Sylva tokenizer 的实际词表大小决定。
    """
    return {
        # Transformer block 数量；8 层在 24GB 显存上更容易稳定跑通。
        "num_layers": 8,
        # C，隐藏向量维度；768 是小模型里比较均衡的宽度。
        "hidden_size": 768,
        # H，Q 的 attention head 数；768 / 8 = 96，每个 head 维度为 96。
        "num_heads": 8,
        # Hkv，K/V head 数；4 表示使用 GQA，能减少 KV 参数和推理 cache。
        "num_kv_heads": 4,
        # 预训练小模型通常先关闭 dropout，让损失更直接地反映数据拟合。
        "dropout": 0.0,
        # Sylva mini 数据默认上下文较短；340 与当前项目历史配置保持一致。
        "max_seq_len": 340,
        # RMSNorm eps，bf16/fp16 下保持数值稳定。
        "rms_norm_eps": 1e-6,
        # padding 标签位置使用 -100，CrossEntropy 会自动忽略。
        "ignore_index": -100,
        # 较大的 RoPE theta 更接近 Qwen/Sylva 风格。
        "rope_theta": 1000000.0,
        # 输入 embedding 与输出 lm_head 共享权重，减少参数量。
        "tie_word_embeddings": True,
        # 推理默认启用 KV cache；训练时 trainer 会显式 use_cache=False。
        "use_cache": True,
        # 显存紧张时可打开；默认关闭，优先保证代码路径简单和速度。
        "use_gradient_checkpointing": False,
    }


def setup_torch_backend() -> None:
    """为 NVIDIA GPU 训练打开更合适的 PyTorch 后端开关。"""
    # CUDA 可用时，TF32 可以显著提升 Ampere/Ada GPU 的 matmul 速度。
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        # cudnn.benchmark 会为固定 shape 搜索更快 kernel；语言模型训练 shape 通常固定。
        torch.backends.cudnn.benchmark = True

    try:
        # PyTorch 2.x 的 matmul 精度提示；不支持的版本会进入 except。
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass


def seed_everything(seed: int = 42) -> None:
    """固定 Python、NumPy、PyTorch 的随机种子，提升实验可复现性。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    """
    DataLoader worker 的随机种子初始化函数。

    worker_id 由 DataLoader 传入；这里使用 torch.initial_seed 派生 NumPy/Python seed，
    避免多个 worker 做随机裁剪时拿到完全相同的随机序列。
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.1,
) -> torch.optim.lr_scheduler.LambdaLR:
    """
    构造线性 warmup + cosine decay 学习率调度器。

    step 含义：
        这里的 step 是 optimizer.step() 的次数，不是 dataloader batch 次数。

    学习率倍率：
        warmup 阶段：min_lr_ratio -> 1.0
        decay 阶段： 1.0 -> min_lr_ratio
    """
    total_steps = max(1, int(total_steps))
    warmup_steps = max(1, int(warmup_steps))
    min_lr_ratio = max(0.0, min(1.0, float(min_lr_ratio)))

    def lr_lambda(step: int) -> float:
        """根据当前 optimizer step 返回学习率倍率。"""
        if step < warmup_steps:
            # progress 从 0 到 1，学习率线性升高。
            progress = step / warmup_steps
            return min_lr_ratio + (1.0 - min_lr_ratio) * progress

        # progress 从 0 到 1，学习率按余弦曲线下降。
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, progress))

        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        return max(min_lr_ratio, cosine_decay)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _load_checkpoint_file(checkpoint_path: str, device: torch.device) -> Dict[str, Any]:
    """
    加载完整训练 checkpoint。

    新版本 PyTorch 对 torch.load 的默认安全策略可能变化；
    这里优先显式 weights_only=False，老版本不支持该参数时自动回退。
    """
    try:
        return torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=False,
        )
    except TypeError:
        return torch.load(checkpoint_path, map_location=device)


class Trainer:
    """封装一次完整的预训练实验。"""

    def __init__(self, config: "TrainingConfig"):
        # config 保存训练超参、路径、日志目录和模型结构字段。
        self.config = config

        # 后端与随机种子要尽早设置，保证后续 DataLoader/模型初始化一致。
        setup_torch_backend()
        seed_everything(config.seed)

        # 训练机器有 CUDA 就用 CUDA；当前 Mac 本地一般会落到 CPU，仅用于静态检查。
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        # checkpoint_dir 保存模型权重；log_dir 保存 training_logs.json 和曲线。
        os.makedirs(config.checkpoint_dir, exist_ok=True)
        os.makedirs(config.log_dir, exist_ok=True)

        # 初始化顺序很重要：tokenizer -> LMConfig -> model -> dataloader -> optimizer。
        self.tokenizer = self._init_tokenizer()
        self.lmconfig = self._init_lm_config()
        self.raw_model = self._init_model()

        # ignore_index 来自 LMConfig，dataset 和 loss 必须使用同一个值。
        self.ignore_index = self.lmconfig.ignore_index

        # 梯度累积步数：scheduler 计算总 optimizer step 时也要用到，所以必须先初始化。
        self.accumulation_steps = max(1, int(config.gradient_accumulation_steps))

        # DataLoader 在模型 config 解析后创建，因为需要 max_seq_len。
        self.train_loader, self.val_loader = self._init_dataloaders()

        # optimizer/scheduler 依赖模型参数和训练总步数。
        self.optimizer = self._init_optimizer()
        self.scheduler = self._init_scheduler()

        # self.model 可能是 torch.compile 包装后的模型；self.raw_model 永远是真实模型。
        self.model = self.raw_model

        if self.config.use_compile:
            print("Compiling model with torch.compile()...")
            self.model = torch.compile(self.raw_model)
            print("Model compiled.")

        # precision 控制 autocast dtype。
        self.precision = self.config.precision.lower()

        # 只有 CUDA 上才启用 AMP；CPU/MPS 环境保持普通 fp32 路径。
        self.use_amp = (
            self.config.use_amp
            and self.device.type == "cuda"
            and self.precision in ("bf16", "fp16")
        )

        if self.precision == "bf16":
            self.amp_dtype = torch.bfloat16
            # bf16 动态范围足够大，通常不需要 GradScaler。
            self.use_grad_scaler = False
        elif self.precision == "fp16":
            self.amp_dtype = torch.float16
            # fp16 容易 underflow，需要 GradScaler。
            self.use_grad_scaler = True
        elif self.precision == "fp32":
            self.amp_dtype = torch.float32
            self.use_amp = False
            self.use_grad_scaler = False
        else:
            raise ValueError("precision must be one of: 'bf16', 'fp16', 'fp32'.")

        self.scaler = self._init_grad_scaler()

        # epoch 级 loss，用于快速观察 5-10 个 epoch 的整体趋势。
        self.train_losses: List[float] = []
        self.val_losses: List[float] = []
        # optimizer step 级学习率，用于曲线绘制。
        self.learning_rates: List[float] = []
        # 更详细的 step 日志，用于绘制 batch loss、吞吐、梯度范数、显存曲线。
        self.train_step_logs: List[Dict[str, Any]] = []
        self.val_epoch_logs: List[Dict[str, Any]] = []
        self.epoch_logs: List[Dict[str, Any]] = []

        # tokens_seen 统计有效目标 token 数，不统计 padding 的 ignore_index。
        self.tokens_seen = 0
        # optimizer_step 统计真正执行 optimizer.step 的次数。
        self.optimizer_step = 0

    def _init_grad_scaler(self):
        """根据 precision 初始化 GradScaler；bf16/fp32 返回 None。"""
        if not self.use_grad_scaler:
            return None

        try:
            # PyTorch 新接口。
            return torch.amp.GradScaler("cuda", enabled=True)
        except Exception:
            # PyTorch 老接口。
            return torch.cuda.amp.GradScaler(enabled=True)

    def _init_tokenizer(self) -> SylvaTokenizer:
        """加载 Sylva tokenizer，并打印关键特殊 token id。"""
        print(f"Loading Sylva tokenizer: {self.config.tokenizer_path}")

        tokenizer = SylvaTokenizer(self.config.tokenizer_path)

        print(f"Tokenizer vocab size: {tokenizer.n_vocab}")
        print(f"pad_token_id: {tokenizer.pad_token_id}")
        print(f"bos_token_id: {tokenizer.bos_token_id}")
        print(f"eos_token_id: {tokenizer.eos_token_id}")

        return tokenizer

    def _init_lm_config(self) -> LMConfig:
        """把 TrainingConfig.model_config 解析成 LMConfig。"""
        model_config = dict(self.config.model_config)

        # 旧字段 max_len 容易和 max_seq_len 混淆，直接拒绝。
        if "max_len" in model_config:
            raise ValueError("Please use 'max_seq_len' instead of old field 'max_len'.")

        # vocab_size 必须与当前 Sylva tokenizer 严格一致。
        model_config["vocab_size"] = self.tokenizer.n_vocab

        # 防止拼错字段静默失效。
        valid_keys = set(LMConfig.__dataclass_fields__.keys())
        unknown_keys = set(model_config.keys()) - valid_keys
        if unknown_keys:
            raise ValueError(f"Unknown LMConfig keys: {sorted(unknown_keys)}")

        lmconfig = LMConfig(**model_config)

        print("\nResolved LMConfig:")
        print(lmconfig)

        return lmconfig

    def _init_model(self) -> LMModel:
        """创建模型、打印参数量，并移动到训练设备。"""
        model = LMModel(self.lmconfig)

        total_params = model.get_num_params()
        non_embedding_params = model.get_num_params(non_embedding=True)

        print(f"Model parameters: {total_params / 1e6:.2f}M")
        print(f"Non-embedding parameters: {non_embedding_params / 1e6:.2f}M")

        model.to(self.device)

        return model

    def _init_dataloaders(self) -> Tuple[DataLoader, DataLoader]:
        """创建训练集和验证集 DataLoader。"""
        print(f"Loading JSONL dataset: {self.config.json_data_path}")

        train_dataset = JsonlPretrainDataset(
            path=self.config.json_data_path,
            tokenizer=self.tokenizer,
            max_length=self.lmconfig.max_seq_len,
            split="train",
            train_split=self.config.train_split,
            seed=self.config.seed,
            max_lines=self.config.max_lines,
            add_bos=True,
            add_eos=True,
            pack_documents=self.config.pack_documents,
            max_docs_per_sample=self.config.max_docs_per_sample,
            random_crop=True,
            shuffle_index=True,
            ignore_index=self.ignore_index,
            tokenizer_cache_size=self.config.tokenizer_cache_size,
        )

        val_dataset = JsonlPretrainDataset(
            path=self.config.json_data_path,
            tokenizer=self.tokenizer,
            max_length=self.lmconfig.max_seq_len,
            split="val",
            train_split=self.config.train_split,
            seed=self.config.seed,
            max_lines=self.config.max_lines,
            add_bos=True,
            add_eos=True,
            pack_documents=self.config.pack_documents,
            max_docs_per_sample=self.config.max_docs_per_sample,
            random_crop=False,
            shuffle_index=True,
            ignore_index=self.ignore_index,
            tokenizer_cache_size=self.config.tokenizer_cache_size,
        )

        print(f"Training samples: {len(train_dataset):,}")
        print(f"Validation samples: {len(val_dataset):,}")

        # generator 控制 DataLoader shuffle 的随机性。
        generator = torch.Generator()
        generator.manual_seed(self.config.seed)

        train_loader_kwargs = {
            "dataset": train_dataset,
            "batch_size": self.config.batch_size,
            "shuffle": True,
            "num_workers": self.config.num_workers,
            "pin_memory": self.device.type == "cuda",
            "drop_last": True,
            "worker_init_fn": seed_worker,
            "generator": generator,
        }

        val_loader_kwargs = {
            "dataset": val_dataset,
            "batch_size": self.config.batch_size,
            "shuffle": False,
            "num_workers": self.config.num_workers,
            "pin_memory": self.device.type == "cuda",
            "drop_last": False,
            "worker_init_fn": seed_worker,
        }

        # persistent_workers/prefetch_factor 只有 num_workers > 0 时才合法。
        if self.config.num_workers > 0:
            train_loader_kwargs["persistent_workers"] = True
            train_loader_kwargs["prefetch_factor"] = self.config.prefetch_factor

            val_loader_kwargs["persistent_workers"] = True
            val_loader_kwargs["prefetch_factor"] = self.config.prefetch_factor

        train_loader = DataLoader(**train_loader_kwargs)
        val_loader = DataLoader(**val_loader_kwargs)

        return train_loader, val_loader

    def _init_optimizer(self) -> torch.optim.Optimizer:
        """使用模型内部的参数分组逻辑创建 AdamW。"""
        return self.raw_model.configure_optimizers(
            weight_decay=self.config.weight_decay,
            learning_rate=self.config.learning_rate,
            betas=self.config.betas,
            device_type=self.device.type,
        )

    def _init_scheduler(self) -> torch.optim.lr_scheduler.LambdaLR:
        """根据训练轮数和梯度累积步数创建学习率调度器。"""
        # len(train_loader) 是 micro-batch 数；除以梯度累积后才是 optimizer step 数。
        steps_per_epoch = math.ceil(len(self.train_loader) / self.accumulation_steps)
        total_steps = max(1, steps_per_epoch * self.config.num_epochs)

        if self.config.warmup_steps > 0:
            warmup_steps = self.config.warmup_steps
        else:
            warmup_steps = max(1, int(total_steps * self.config.warmup_ratio))

        if self.config.learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")

        min_lr_ratio = self.config.min_learning_rate / self.config.learning_rate

        print(f"Scheduler total_steps={total_steps}, warmup_steps={warmup_steps}")

        return get_cosine_schedule_with_warmup(
            optimizer=self.optimizer,
            warmup_steps=warmup_steps,
            total_steps=total_steps,
            min_lr_ratio=min_lr_ratio,
        )

    def _autocast_context(self):
        """返回 autocast 上下文；CPU 或 fp32 时 enabled=False。"""
        return torch.autocast(
            device_type=self.device.type,
            dtype=self.amp_dtype,
            enabled=self.use_amp,
        )

    def _move_batch_to_device(self, batch: Tuple[torch.Tensor, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """把 DataLoader 输出的 batch 移动到训练设备。"""
        input_ids, labels = batch

        # input_ids: [B, T]，long 类型，用于 embedding 查表。
        input_ids = input_ids.to(
            self.device,
            dtype=torch.long,
            non_blocking=True,
        )

        # labels: [B, T]，long 类型，用于 cross_entropy 目标类别。
        labels = labels.to(
            self.device,
            dtype=torch.long,
            non_blocking=True,
        )

        return input_ids, labels

    def _compute_loss(self, batch: Tuple[torch.Tensor, torch.Tensor]) -> Tuple[torch.Tensor, int]:
        """
        前向计算 loss，并返回有效目标 token 数。

        Dataset 返回的 labels 与 input_ids 对齐；
        模型内部会用 logits[:, :-1] 预测 labels[:, 1:]。
        """
        input_ids, labels = self._move_batch_to_device(batch)

        outputs = self.model(
            input_ids=input_ids,
            labels=labels,
            use_cache=False,
        )

        loss = outputs.loss
        if loss is None:
            raise RuntimeError("Model did not return a training loss.")

        # labels[:, 1:] 才是实际参与 causal loss 的目标位置。
        num_tokens = int((labels[:, 1:] != self.ignore_index).sum().item())

        return loss, num_tokens

    def _grad_accumulation_divisor(self, batch_idx: int, num_batches: int) -> int:
        """
        返回当前 micro-batch 的 loss 缩放除数。

        大多数 batch 使用 accumulation_steps；
        如果最后一个累积窗口不足 accumulation_steps，则用最后窗口的真实大小。
        这样可以避免最后一次 optimizer.step 的梯度被过度缩小。
        """
        remainder = num_batches % self.accumulation_steps
        if remainder == 0:
            return self.accumulation_steps

        first_tail_batch = num_batches - remainder
        if batch_idx >= first_tail_batch:
            return remainder

        return self.accumulation_steps

    def _optimizer_step_once(self) -> torch.Tensor:
        """执行一次 optimizer.step，并返回裁剪前的全局梯度范数。"""
        # GradScaler 路径下，裁剪梯度前必须先 unscale。
        if self.scaler is not None:
            self.scaler.unscale_(self.optimizer)

        # clip_grad_norm_ 返回裁剪前的 norm，便于日志观察训练是否爆梯度。
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.raw_model.parameters(),
            max_norm=self.config.max_grad_norm,
        )

        if self.scaler is not None:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()

        # scheduler.step 要跟 optimizer.step 同频。
        self.scheduler.step()
        # set_to_none=True 可以减少显存写入，通常比置零更快。
        self.optimizer.zero_grad(set_to_none=True)

        self.optimizer_step += 1
        self.learning_rates.append(self.optimizer.param_groups[0]["lr"])

        return grad_norm

    def train_epoch(self, epoch: int) -> float:
        """训练一个 epoch，返回 token 加权平均 loss。"""
        self.model.train()

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        total_loss = 0.0
        total_tokens = 0
        start_time = time.time()

        self.optimizer.zero_grad(set_to_none=True)

        num_batches = len(self.train_loader)

        for batch_idx, batch in enumerate(self.train_loader):
            # 到达累积窗口末尾，或到达 epoch 最后一个 batch 时，执行优化器更新。
            should_step = (
                (batch_idx + 1) % self.accumulation_steps == 0
                or (batch_idx + 1) == num_batches
            )

            # 最后一个不完整累积窗口使用真实窗口大小做 loss 缩放。
            accum_divisor = self._grad_accumulation_divisor(batch_idx, num_batches)

            with self._autocast_context():
                loss, num_tokens = self._compute_loss(batch)
                scaled_loss = loss / accum_divisor

            if self.scaler is not None:
                self.scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            loss_value = float(loss.detach().item())

            # 用有效 token 数加权统计 epoch loss，避免短 padding 样本影响均值。
            total_loss += loss_value * max(1, int(num_tokens))
            total_tokens += int(num_tokens)
            self.tokens_seen += int(num_tokens)

            grad_norm = None

            if should_step:
                grad_norm = self._optimizer_step_once()

            if batch_idx % self.config.log_interval == 0:
                elapsed = max(1e-6, time.time() - start_time)
                avg_loss = total_loss / max(1, total_tokens)
                lr = self.optimizer.param_groups[0]["lr"]
                tokens_per_sec = total_tokens / elapsed

                if self.device.type == "cuda":
                    gpu_mem = torch.cuda.max_memory_allocated(self.device) / 1024**3
                else:
                    gpu_mem = 0.0

                grad_norm_text = ""
                grad_norm_value = None
                if grad_norm is not None:
                    grad_norm_value = float(grad_norm.detach().cpu().item())
                    grad_norm_text = f" | GradNorm: {grad_norm_value:.3f}"

                # 这些字段会写入 training_logs.json，plot_training_curves.py 会读取它们。
                self.train_step_logs.append({
                    "epoch": epoch + 1,
                    "batch": batch_idx + 1,
                    "num_batches": num_batches,
                    "optimizer_step": self.optimizer_step,
                    "tokens_seen": self.tokens_seen,
                    "loss": loss_value,
                    "running_loss": avg_loss,
                    "learning_rate": lr,
                    "tokens_per_sec": tokens_per_sec,
                    "grad_norm": grad_norm_value,
                    "gpu_memory_gb": gpu_mem,
                    "elapsed_sec": elapsed,
                })

                print(
                    f"Epoch {epoch + 1} | "
                    f"Batch {batch_idx + 1}/{num_batches} | "
                    f"Loss: {loss_value:.4f} | "
                    f"AvgLoss: {avg_loss:.4f} | "
                    f"LR: {lr:.6e} | "
                    f"Tok/s: {tokens_per_sec:,.0f} | "
                    f"GPU: {gpu_mem:.2f}GB"
                    f"{grad_norm_text} | "
                    f"Time: {elapsed:.1f}s"
                )

        avg_loss = total_loss / max(1, total_tokens)
        self.train_losses.append(avg_loss)

        return avg_loss

    @torch.no_grad()
    def validate(self) -> float:
        """在验证集上计算 token 加权平均 loss。"""
        self.model.eval()

        total_loss = 0.0
        total_tokens = 0
        num_batches = 0

        for batch_idx, batch in enumerate(self.val_loader):
            # val_batches 用于大数据集快速评估；None 表示跑完整验证集。
            if self.config.val_batches is not None and batch_idx >= self.config.val_batches:
                break

            with self._autocast_context():
                loss, num_tokens = self._compute_loss(batch)

            num_tokens = max(1, int(num_tokens))
            total_loss += float(loss.detach().item()) * num_tokens
            total_tokens += int(num_tokens)
            num_batches += 1

        avg_loss = total_loss / max(1, total_tokens)
        self.val_losses.append(avg_loss)
        self.val_epoch_logs.append({
            "epoch": len(self.val_losses),
            "loss": avg_loss,
            "tokens": total_tokens,
            "batches": num_batches,
        })

        return avg_loss

    def _checkpoint_config_dict(self) -> Dict[str, Any]:
        """把训练配置和解析后的 LMConfig 一起写进 checkpoint/log。"""
        try:
            lm_cfg = asdict(self.lmconfig)
        except Exception:
            lm_cfg = dict(self.lmconfig.__dict__)

        if is_dataclass(self.config):
            config_dict = asdict(self.config)
        else:
            config_dict = dict(self.config.__dict__)

        config_dict["resolved_lm_config"] = lm_cfg
        config_dict["tokenizer_vocab_size"] = self.tokenizer.n_vocab

        return config_dict

    def save_checkpoint(self, epoch: int, val_loss: float, is_best: bool = False) -> None:
        """保存 epoch checkpoint；如果是最优模型，同时保存 best_model.pt。"""
        model_state_dict = self.raw_model.state_dict()

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model_state_dict,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "scaler_state_dict": self.scaler.state_dict() if self.scaler is not None else None,
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "learning_rates": self.learning_rates,
            "train_step_logs": self.train_step_logs,
            "val_epoch_logs": self.val_epoch_logs,
            "epoch_logs": self.epoch_logs,
            "tokens_seen": self.tokens_seen,
            "optimizer_step": self.optimizer_step,
            "val_loss": val_loss,
            "config": self._checkpoint_config_dict(),
            "timestamp": datetime.now().isoformat(),
        }

        checkpoint_path = os.path.join(
            self.config.checkpoint_dir,
            f"checkpoint_epoch_{epoch + 1}.pt",
        )

        latest_path = os.path.join(
            self.config.checkpoint_dir,
            "latest_checkpoint.pt",
        )

        torch.save(checkpoint, checkpoint_path)
        torch.save(checkpoint, latest_path)

        if is_best:
            best_model_path = os.path.join(
                self.config.checkpoint_dir,
                "best_model.pt",
            )

            best_checkpoint_path = os.path.join(
                self.config.checkpoint_dir,
                "best_checkpoint.pt",
            )

            # best_model.pt 只保存权重，推理加载更直接。
            torch.save(model_state_dict, best_model_path)
            # best_checkpoint.pt 保存完整训练状态，方便从最优点继续训练。
            torch.save(checkpoint, best_checkpoint_path)

            print(f"Best model weights saved to {best_model_path}")
            print(f"Best full checkpoint saved to {best_checkpoint_path}")

        print(f"Checkpoint saved to {checkpoint_path}")

    def load_checkpoint(self, checkpoint_path: str) -> int:
        """从 latest_checkpoint.pt 恢复训练状态，返回下一轮 epoch 编号。"""
        checkpoint = _load_checkpoint_file(checkpoint_path, self.device)

        self.raw_model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True,
        )

        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        if self.scaler is not None and checkpoint.get("scaler_state_dict") is not None:
            self.scaler.load_state_dict(checkpoint["scaler_state_dict"])

        self.train_losses = checkpoint.get("train_losses", [])
        self.val_losses = checkpoint.get("val_losses", [])
        self.learning_rates = checkpoint.get("learning_rates", [])
        self.train_step_logs = checkpoint.get("train_step_logs", [])
        self.val_epoch_logs = checkpoint.get("val_epoch_logs", [])
        self.epoch_logs = checkpoint.get("epoch_logs", [])
        self.tokens_seen = checkpoint.get("tokens_seen", 0)
        self.optimizer_step = checkpoint.get("optimizer_step", 0)

        start_epoch = int(checkpoint["epoch"]) + 1

        print(
            f"Resumed from checkpoint: "
            f"epoch={checkpoint['epoch'] + 1}, "
            f"val_loss={checkpoint.get('val_loss', float('nan')):.4f}"
        )

        return start_epoch

    def save_training_logs(self) -> None:
        """把曲线绘制需要的训练日志保存成 JSON。"""
        logs = {
            "schema_version": 2,
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "learning_rates": self.learning_rates,
            "train_step_logs": self.train_step_logs,
            "val_epoch_logs": self.val_epoch_logs,
            "epoch_logs": self.epoch_logs,
            "tokens_seen": self.tokens_seen,
            "optimizer_step": self.optimizer_step,
            "config": self._checkpoint_config_dict(),
            "timestamp": datetime.now().isoformat(),
        }

        log_path = os.path.join(
            self.config.log_dir,
            "training_logs.json",
        )

        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(logs, f, ensure_ascii=False, indent=2)

        print(f"Training logs saved to {log_path}")

    def train(self) -> None:
        """执行完整训练循环。"""
        print("=" * 80)
        print("Starting JSONL pretraining with Sylva tokenizer")
        print("=" * 80)

        start_epoch = 0
        best_val_loss = float("inf")

        latest_checkpoint = os.path.join(
            self.config.checkpoint_dir,
            "latest_checkpoint.pt",
        )

        # resume=True 时优先从 latest_checkpoint.pt 接着训练。
        if self.config.resume and os.path.exists(latest_checkpoint):
            start_epoch = self.load_checkpoint(latest_checkpoint)

            if self.val_losses:
                best_val_loss = min(self.val_losses)

        for epoch in range(start_epoch, self.config.num_epochs):
            print(f"\n{'=' * 80}")
            print(f"Epoch {epoch + 1}/{self.config.num_epochs}")
            print(f"{'=' * 80}\n")

            train_loss = self.train_epoch(epoch)
            print(f"\nEpoch {epoch + 1} Training Loss: {train_loss:.4f}")

            val_loss = self.validate()
            print(f"Epoch {epoch + 1} Validation Loss: {val_loss:.4f}")

            is_best = val_loss < best_val_loss

            if is_best:
                best_val_loss = val_loss
                print(f"New best model. Validation loss improved to {val_loss:.4f}")

            self.epoch_logs.append({
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "best_val_loss": best_val_loss,
                "tokens_seen": self.tokens_seen,
                "optimizer_step": self.optimizer_step,
                "learning_rate": self.optimizer.param_groups[0]["lr"],
                "is_best": is_best,
            })

            if (epoch + 1) % self.config.save_interval == 0 or is_best:
                self.save_checkpoint(
                    epoch=epoch,
                    val_loss=val_loss,
                    is_best=is_best,
                )

            self.save_training_logs()

        print("Training completed.")
        print(f"Best validation loss: {best_val_loss:.4f}")
        print(f"Checkpoints saved in: {self.config.checkpoint_dir}")
        print(f"Logs saved in: {self.config.log_dir}")


@dataclass
class TrainingConfig:
    """
    JSONL + Sylva tokenizer 专用训练配置。

    这里用 dataclass 的原因：
        1. 字段、默认值和类型一眼可见；
        2. asdict() 可以直接写入 checkpoint/log；
        3. 命令行覆盖参数时更不容易漏字段。
    """

    # tokenizer
    tokenizer_path: str = "model"

    # dataset
    json_data_path: str = "pretrain_t2t_mini.jsonl"
    max_lines: Optional[int] = None
    train_split: float = 0.9
    pack_documents: bool = True
    max_docs_per_sample: int = 8
    tokenizer_cache_size: int = 4096

    # model
    model_config: Dict[str, Any] = field(default_factory=default_model_config)

    # training
    batch_size: int = 32
    num_epochs: int = 5
    learning_rate: float = 5e-4
    min_learning_rate: float = 5e-5
    warmup_steps: int = 0
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    betas: Tuple[float, float] = (0.9, 0.95)
    gradient_accumulation_steps: int = 8
    max_grad_norm: float = 1.0

    # precision
    use_amp: bool = True
    precision: str = "bf16"
    use_compile: bool = False

    # dataloader
    num_workers: int = 4
    prefetch_factor: int = 2

    # validation
    val_batches: Optional[int] = 200

    # checkpoint / log
    resume: bool = False
    checkpoint_dir: str = "checkpoints_sylva"
    log_dir: str = "logs_sylva"
    log_interval: int = 50
    save_interval: int = 1

    # seed
    seed: int = 42

    @property
    def effective_batch_size(self) -> int:
        """返回等效 batch size：micro batch * 梯度累积步数。"""
        return self.batch_size * self.gradient_accumulation_steps

    def __str__(self) -> str:
        """把配置格式化成便于启动时检查的文本。"""
        info = "\n" + "=" * 80 + "\n"
        info += "Training Configuration: JSONL + Sylva Tokenizer\n"
        info += "=" * 80 + "\n"

        for key, value in asdict(self).items():
            info += f"  {key}: {value}\n"

        info += f"  effective_batch_size: {self.effective_batch_size}\n"
        info += "=" * 80 + "\n"

        return info


def build_arg_parser() -> argparse.ArgumentParser:
    """构造命令行参数解析器，方便不改源码直接启动实验。"""
    parser = argparse.ArgumentParser(description="Train a small Sylva-style language model.")

    parser.add_argument("--data-path", default=None, help="JSONL 训练数据路径。")
    parser.add_argument("--tokenizer-path", default=None, help="Sylva tokenizer 目录，默认 model。")
    parser.add_argument("--epochs", type=int, default=None, help="训练 epoch 数。")
    parser.add_argument("--batch-size", type=int, default=None, help="单次 micro-batch 大小。")
    parser.add_argument("--grad-accum-steps", type=int, default=None, help="梯度累积步数。")
    parser.add_argument("--lr", type=float, default=None, help="最大学习率。")
    parser.add_argument("--min-lr", type=float, default=None, help="余弦衰减后的最小学习率。")
    parser.add_argument("--max-lines", type=int, default=None, help="只读取前 N 行数据，用于调试。")
    parser.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default=None, help="训练精度。")
    parser.add_argument("--num-workers", type=int, default=None, help="DataLoader worker 数。")
    parser.add_argument("--val-batches", type=int, default=None, help="验证最多跑多少个 batch。")
    parser.add_argument("--log-interval", type=int, default=None, help="每隔多少个 batch 记录一次日志。")
    parser.add_argument("--checkpoint-dir", default=None, help="checkpoint 输出目录。")
    parser.add_argument("--log-dir", default=None, help="训练日志输出目录。")

    parser.add_argument("--max-seq-len", type=int, default=None, help="模型最大上下文长度。")
    parser.add_argument("--layers", type=int, default=None, help="Transformer block 层数。")
    parser.add_argument("--hidden-size", type=int, default=None, help="模型隐藏维度。")
    parser.add_argument("--heads", type=int, default=None, help="Q attention head 数。")
    parser.add_argument("--kv-heads", type=int, default=None, help="K/V attention head 数。")
    parser.add_argument("--dropout", type=float, default=None, help="dropout 概率。")

    parser.add_argument("--resume", action="store_true", help="从 latest_checkpoint.pt 继续训练。")
    parser.add_argument("--compile", action="store_true", help="启用 torch.compile。")
    parser.add_argument("--gradient-checkpointing", action="store_true", help="启用梯度检查点节省显存。")
    parser.add_argument("--no-amp", action="store_true", help="关闭自动混合精度。")

    return parser


def apply_cli_overrides(config: TrainingConfig, args: argparse.Namespace) -> TrainingConfig:
    """把命令行参数覆盖到 TrainingConfig。"""
    # 路径和训练参数：只有用户传入非 None 时才覆盖默认值。
    if args.data_path is not None:
        config.json_data_path = args.data_path
    if args.tokenizer_path is not None:
        config.tokenizer_path = args.tokenizer_path
    if args.epochs is not None:
        config.num_epochs = args.epochs
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.grad_accum_steps is not None:
        config.gradient_accumulation_steps = args.grad_accum_steps
    if args.lr is not None:
        config.learning_rate = args.lr
    if args.min_lr is not None:
        config.min_learning_rate = args.min_lr
    if args.max_lines is not None:
        config.max_lines = args.max_lines
    if args.precision is not None:
        config.precision = args.precision
    if args.num_workers is not None:
        config.num_workers = args.num_workers
    if args.val_batches is not None:
        config.val_batches = args.val_batches
    if args.log_interval is not None:
        config.log_interval = args.log_interval
    if args.checkpoint_dir is not None:
        config.checkpoint_dir = args.checkpoint_dir
    if args.log_dir is not None:
        config.log_dir = args.log_dir

    # 模型结构参数写进 model_config，后续 _init_lm_config 会统一校验。
    if args.max_seq_len is not None:
        config.model_config["max_seq_len"] = args.max_seq_len
    if args.layers is not None:
        config.model_config["num_layers"] = args.layers
    if args.hidden_size is not None:
        config.model_config["hidden_size"] = args.hidden_size
    if args.heads is not None:
        config.model_config["num_heads"] = args.heads
    if args.kv_heads is not None:
        config.model_config["num_kv_heads"] = args.kv_heads
    if args.dropout is not None:
        config.model_config["dropout"] = args.dropout

    # 布尔开关。
    if args.resume:
        config.resume = True
    if args.compile:
        config.use_compile = True
    if args.gradient_checkpointing:
        config.model_config["use_gradient_checkpointing"] = True
    if args.no_amp:
        config.use_amp = False
        config.precision = "fp32"

    return config


def main() -> None:
    """命令行入口。"""
    parser = build_arg_parser()
    args = parser.parse_args()

    config = apply_cli_overrides(TrainingConfig(), args)
    print(config)

    trainer = Trainer(config)
    trainer.train()


if __name__ == "__main__":
    main()
