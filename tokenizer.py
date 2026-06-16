import json
import os
from typing import Any, Iterable, List, Optional


class SylvaTokenizer:
    """
    Sylva tokenizer 的轻量适配器。

    本项目不再训练自己的 tokenizer，而是直接使用 Sylva 项目提供的词表文件：
        model/
            tokenizer.json
            tokenizer_config.json

    这个类只暴露训练和推理真正需要的少量接口：
        encode(text, add_bos=False, add_eos=False)
        decode(ids, skip_special_tokens=False)
        n_vocab / pad_token_id / bos_token_id / eos_token_id / eot_token

    这样做的好处是：
        1. trainer.py、dataset.py、slm.py 不需要关心底层是 transformers 还是 tokenizers；
        2. 本地没有 transformers 时，也能用 tokenizers 做 fallback；
        3. 模型的 vocab_size 始终和 Sylva 词表保持一致，避免 embedding 尺寸错配。
    """

    def __init__(self, tokenizer_path: str = "model"):
        # tokenizer_path 可以是目录 model/，也可以直接是 model/tokenizer.json。
        self.tokenizer_path = tokenizer_path
        # tokenizer_dir 用来读取 tokenizer_config.json。
        self.tokenizer_dir = self._resolve_tokenizer_dir(tokenizer_path)
        # tokenizer_config 中记录了 bos/eos/pad/unk 等特殊 token 的字符串。
        self.tokenizer_config = self._load_tokenizer_config(self.tokenizer_dir)
        # _backend 是真正执行 encode/decode 的对象，优先使用 transformers fast tokenizer。
        self._backend = self._load_backend(tokenizer_path)

        # n_vocab 是模型 Embedding 和 lm_head 的 vocab_size 来源。
        self.n_vocab = self._get_vocab_size()
        # 下面几个 id 都尽量从 backend 属性读取；读取不到时再用 token 字符串查表。
        self.pad_token_id = self._get_special_id("pad_token_id", "pad_token", ("<pad>",))
        self.unk_token_id = self._get_special_id("unk_token_id", "unk_token", ("<unk>",))
        self.bos_token_id = self._get_special_id("bos_token_id", "bos_token", ("<s>", "<bos>"))
        self.eos_token_id = self._get_special_id("eos_token_id", "eos_token", ("</s>", "<eos>"))

        # 有些 tokenizer 没有显式 pad；训练 padding 时仍需要一个可用 id。
        if self.pad_token_id is None:
            self.pad_token_id = self.eos_token_id if self.eos_token_id is not None else 0
        # eos 也兜底到 pad，保证 dataset/generate 不会拿到 None。
        if self.eos_token_id is None:
            self.eos_token_id = self.pad_token_id

        # Sylva 语境里 eot 可以直接等价为 eos，生成时遇到它即可停止。
        self.eot_token = self.eos_token_id

    def _resolve_tokenizer_dir(self, tokenizer_path: str) -> str:
        """把传入路径统一解析成 tokenizer 目录路径。"""
        # 如果传进来的是 model/tokenizer.json，则目录就是 model/。
        if os.path.isfile(tokenizer_path):
            return os.path.dirname(tokenizer_path) or "."
        # 如果传进来已经是 model/ 目录，直接返回。
        return tokenizer_path

    def _load_tokenizer_config(self, tokenizer_dir: str) -> dict:
        """读取 tokenizer_config.json；文件不存在时返回空 dict。"""
        config_path = os.path.join(tokenizer_dir, "tokenizer_config.json")
        # 测试或极简部署时可能只有 tokenizer.json；此时特殊 token 会从 backend 尝试获取。
        if not os.path.exists(config_path):
            return {}

        # tokenizer_config.json 是 UTF-8 JSON，里面通常有 bos_token/eos_token 等字段。
        with open(config_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # 防御式处理：只有 dict 才是有效配置，否则按空配置处理。
        return data if isinstance(data, dict) else {}

    def _load_backend(self, tokenizer_path: str):
        """
        加载底层 tokenizer。

        优先级：
            1. transformers.AutoTokenizer.from_pretrained(model_dir)
            2. tokenizers.Tokenizer.from_file(model/tokenizer.json)
        """
        # transformers 读取的是目录；如果用户传 tokenizer.json，需要转成它所在目录。
        load_path = tokenizer_path
        if os.path.isfile(tokenizer_path) and os.path.basename(tokenizer_path) == "tokenizer.json":
            load_path = os.path.dirname(tokenizer_path) or "."

        try:
            # transformers 的 fast tokenizer 与 Sylva 原项目使用方式最一致。
            from transformers import AutoTokenizer

            return AutoTokenizer.from_pretrained(
                load_path,
                use_fast=True,
                trust_remote_code=True,
            )
        except Exception:
            # 如果 transformers 不可用，再尝试直接加载 tokenizer.json。
            tokenizer_file = tokenizer_path
            if os.path.isdir(tokenizer_path):
                tokenizer_file = os.path.join(tokenizer_path, "tokenizer.json")

            try:
                # tokenizers 是 Rust-backed 快速 tokenizer，依赖更轻。
                from tokenizers import Tokenizer

                return Tokenizer.from_file(tokenizer_file)
            except Exception as tokenizers_error:
                # 两种方式都失败时，给出明确的修复方向。
                raise RuntimeError(
                    "Could not load Sylva tokenizer. Put Sylva's "
                    "`tokenizer.json` and `tokenizer_config.json` under `model/`, "
                    "or install `transformers`/`tokenizers` in the training env."
                ) from tokenizers_error

    def _get_vocab_size(self) -> int:
        """从不同 backend 风格中读取词表大小。"""
        try:
            # transformers tokenizer 通常支持 len(tokenizer)。
            return int(len(self._backend))
        except TypeError:
            pass

        # tokenizers.Tokenizer 通常提供 get_vocab_size()。
        if hasattr(self._backend, "get_vocab_size"):
            return int(self._backend.get_vocab_size())

        # 少数 backend 会把 vocab_size 暴露成属性。
        vocab_size = getattr(self._backend, "vocab_size", None)
        if vocab_size is not None:
            return int(vocab_size)

        # vocab_size 是模型结构必需字段，读取不到就不能继续。
        raise ValueError("Tokenizer backend does not expose a vocab size.")

    def _get_config_token(self, config_key: str) -> Optional[str]:
        """从 tokenizer_config 中读取特殊 token 字符串。"""
        value = self.tokenizer_config.get(config_key)
        # 常见格式：{"eos_token": "<|im_end|>"}。
        if isinstance(value, str):
            return value
        # transformers 有时写成 {"content": "...", ...}。
        if isinstance(value, dict) and isinstance(value.get("content"), str):
            return value["content"]
        return None

    def _get_special_id(
        self,
        attr_name: str,
        config_key: str,
        token_candidates: Iterable[str],
    ) -> Optional[int]:
        """读取特殊 token id，兼容 transformers 和 tokenizers 两类 backend。"""
        # transformers tokenizer 往往直接有 pad_token_id/eos_token_id 等属性。
        value = getattr(self._backend, attr_name, None)
        if value is not None:
            return int(value)

        # 如果 config 里写了真实 token 字符串，把它放到候选列表最前面。
        config_token = self._get_config_token(config_key)
        if config_token is not None:
            token_candidates = (config_token, *tuple(token_candidates))

        # 逐个候选 token 查 id，找到第一个有效 id 就返回。
        for token in token_candidates:
            idx = self.token_to_id(token)
            if idx is not None and idx >= 0:
                return int(idx)

        return None

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> List[int]:
        """
        把文本编码成 token id 列表。

        输入：
            text: 原始字符串；
            add_bos/add_eos: 是否在首尾手动追加特殊 token。

        输出：
            List[int]，例如 [1, 123, 456, 2]。
        """
        try:
            # transformers fast tokenizer 支持 add_special_tokens 参数。
            ids = self._backend.encode(text, add_special_tokens=False)
        except TypeError:
            # tokenizers.Tokenizer.encode 返回 Encoding 对象，需要取 .ids。
            encoded = self._backend.encode(text)
            ids = encoded.ids if hasattr(encoded, "ids") else encoded

        # 保证返回类型是普通 Python list，便于 dataset 拼接和缓存。
        if not isinstance(ids, list):
            ids = list(ids)

        # 训练样本开头是否加 bos 由 dataset 控制。
        if add_bos and self.bos_token_id is not None and self.bos_token_id >= 0:
            ids = [int(self.bos_token_id)] + ids

        # 每条文档末尾是否加 eos 由 dataset 控制。
        if add_eos and self.eos_token_id is not None and self.eos_token_id >= 0:
            ids = ids + [int(self.eos_token_id)]

        # 统一转 int，避免 numpy/int64 等类型在 torch.tensor 时产生意外。
        return [int(idx) for idx in ids]

    def decode(
        self,
        ids: Any,
        skip_special_tokens: bool = False,
    ) -> str:
        """
        把 token id 还原成字符串。

        ids 可以是：
            int / list[int] / numpy array / torch.Tensor。
        """
        # 如果传入 torch.Tensor，先 detach，避免和计算图绑定。
        if hasattr(ids, "detach"):
            ids = ids.detach()

        # CUDA tensor 不能直接转 list，需要先搬到 CPU。
        if hasattr(ids, "cpu"):
            ids = ids.cpu()

        # tensor 或 numpy array 都常见 tolist()。
        if hasattr(ids, "tolist"):
            ids = ids.tolist()

        # 单个 id 也统一包装成列表。
        if isinstance(ids, int):
            ids = [ids]

        # backend 解码需要 int 列表。
        ids = [int(idx) for idx in ids]

        try:
            # transformers decode 支持 skip_special_tokens。
            return self._backend.decode(
                ids,
                skip_special_tokens=skip_special_tokens,
            )
        except TypeError:
            # tokenizers decode 的参数签名可能更简单。
            return self._backend.decode(ids)

    def apply_chat_template(
        self,
        messages: Any,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        **kwargs,
    ):
        """
        转发 transformers tokenizer 的 chat_template 渲染能力。

        SFT 训练会优先使用 Sylva tokenizer_config.json 中的 chat_template；
        如果当前 backend 是 tokenizers.Tokenizer 这类轻量实现，它通常没有该方法，
        调用方会捕获 AttributeError 并回退到项目内置的轻量 ChatML 模板。
        """
        apply_chat_template = getattr(self._backend, "apply_chat_template", None)
        if not callable(apply_chat_template):
            raise AttributeError("Tokenizer backend does not support apply_chat_template.")

        return apply_chat_template(
            messages,
            tokenize=tokenize,
            add_generation_prompt=add_generation_prompt,
            **kwargs,
        )

    def token_to_id(self, token: str) -> Optional[int]:
        """把 token 字符串查成 id；查不到返回 None。"""
        # transformers 风格。
        if hasattr(self._backend, "convert_tokens_to_ids"):
            idx = self._backend.convert_tokens_to_ids(token)
            if idx is not None:
                return int(idx)

        # tokenizers 风格。
        if hasattr(self._backend, "token_to_id"):
            idx = self._backend.token_to_id(token)
            if idx is not None:
                return int(idx)

        return None

    def id_to_token(self, idx: int) -> str:
        """把 token id 反查成 token 字符串，主要用于调试和测试。"""
        # transformers 风格。
        if hasattr(self._backend, "convert_ids_to_tokens"):
            return self._backend.convert_ids_to_tokens(int(idx))

        # tokenizers 风格。
        if hasattr(self._backend, "id_to_token"):
            return self._backend.id_to_token(int(idx))

        # 极端 fallback：至少返回可读字符串，避免调试时报错。
        return str(idx)
