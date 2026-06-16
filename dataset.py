"""JSONL 预训练数据集。

这个文件只负责一件事：把 JSONL 文本数据按需读取、编码、拼接成固定长度的
token block，然后交给模型做 causal language modeling 训练。

重要约定：
    1. tokenizer 使用 SylvaTokenizer，由 trainer.py 传入；
    2. input_ids 和 labels 的 shape 都是 [max_length]；
    3. labels 与 input_ids 在位置上对齐，真正的 causal shift 在 slm.py 的模型里完成；
    4. padding 位置的 labels 会写成 ignore_index，默认 -100，不参与 loss。
"""

import json
import os
import random
from collections import OrderedDict
from typing import Any, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


def extract_text_from_json_obj(obj: Any) -> str:
    """
    从一行 JSON 对象中提取可训练文本。

    Sylva 预训练数据通常是：
        {"text": "..."}

    为了让同一个 Dataset 更耐用，这里也兼容一些常见字段：
        {"content": "..."}
        {"prompt": "...", "response": "..."}
        {"instruction": "...", "input": "...", "output": "..."}
        {"messages": [{"role": "...", "content": "..."}]}

    返回：
        去掉首尾空白后的字符串；如果没有可用文本，则返回空字符串。
    """
    # 如果 JSON 行本身就是字符串，直接把它当作训练文本。
    if isinstance(obj, str):
        return obj.strip()

    # 不是 dict 的结构无法稳定提取文本，直接跳过。
    if not isinstance(obj, dict):
        return ""

    # 最常见的单字段文本格式优先处理。
    for key in ("text", "content", "raw", "document"):
        value = obj.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    # Chat/message 格式：只拼接 content，不把 role 写进预训练文本。
    if isinstance(obj.get("messages"), list):
        parts: List[str] = []

        for message in obj["messages"]:
            if not isinstance(message, dict):
                continue

            content = message.get("content", "")
            if isinstance(content, str) and content.strip():
                parts.append(content.strip())

        return "\n".join(parts).strip()

    # 指令/问答格式：按自然阅读顺序拼接已有字段。
    parts: List[str] = []

    for key in (
        "instruction",
        "input",
        "prompt",
        "query",
        "question",
        "answer",
        "response",
        "output",
    ):
        value = obj.get(key)
        if isinstance(value, str) and value.strip():
            parts.append(value.strip())

    return "\n".join(parts).strip()


class JsonlPretrainDataset(Dataset):
    """
    面向 Sylva tokenizer 的 JSONL 预训练 Dataset。

    Dataset 读取流程：
        JSONL 行 -> 提取 text -> tokenizer.encode -> 可选拼接多篇文档 ->
        截断/补齐到 max_length -> 返回 input_ids 和 labels。

    单条样本 shape：
        input_ids: torch.LongTensor, [max_length]
        labels:    torch.LongTensor, [max_length]

    训练时进入 DataLoader 后，batch shape 会变成：
        input_ids: [batch_size, max_length]
        labels:    [batch_size, max_length]
    """

    def __init__(
        self,
        path: str,
        tokenizer,
        max_length: int,
        split: str = "train",
        train_split: float = 0.9,
        seed: int = 42,
        max_lines: Optional[int] = None,
        add_bos: bool = True,
        add_eos: bool = True,
        pack_documents: bool = True,
        max_docs_per_sample: int = 8,
        random_crop: Optional[bool] = None,
        shuffle_index: bool = True,
        ignore_index: int = -100,
        tokenizer_cache_size: int = 4096,
    ):
        super().__init__()

        # path 必须存在，否则训练刚开始就应该明确报错。
        if not os.path.exists(path):
            raise FileNotFoundError(f"JSONL file not found: {path}")

        # max_length 对应模型的 max_seq_len，必须是正数。
        if max_length <= 0:
            raise ValueError("max_length must be positive.")

        # split 只允许这三种，避免因为拼写错误得到空数据集。
        if split not in ("train", "val", "all"):
            raise ValueError("split must be 'train', 'val', or 'all'.")

        # train_split 要留出训练集和验证集两边的数据。
        if not (0.0 < train_split < 1.0):
            raise ValueError("train_split must be in (0, 1).")

        # 保存基础配置，后续 __getitem__ 会频繁读取这些字段。
        self.path = path
        self.tokenizer = tokenizer
        self.max_length = int(max_length)
        self.split = split
        self.train_split = float(train_split)
        self.seed = int(seed)
        self.max_lines = max_lines
        self.add_bos = bool(add_bos)
        self.add_eos = bool(add_eos)
        self.pack_documents = bool(pack_documents)
        self.max_docs_per_sample = max(1, int(max_docs_per_sample))
        self.shuffle_index = bool(shuffle_index)
        self.ignore_index = int(ignore_index)
        self.tokenizer_cache_size = max(0, int(tokenizer_cache_size))

        # 训练集默认随机裁剪长文档；验证集默认固定从开头截断，保证评估稳定。
        if random_crop is None:
            random_crop = split == "train"

        self.random_crop = bool(random_crop)

        # 从 tokenizer 中读取特殊 token id；读取不到时逐级兜底。
        self.eos_token_id = getattr(tokenizer, "eos_token_id", None)
        if self.eos_token_id is None:
            self.eos_token_id = getattr(tokenizer, "eot_token", None)

        self.bos_token_id = getattr(tokenizer, "bos_token_id", None)
        self.pad_token_id = getattr(tokenizer, "pad_token_id", None)
        if self.pad_token_id is None:
            self.pad_token_id = self.eos_token_id

        if self.pad_token_id is None:
            self.pad_token_id = 0

        # line_offsets 只保存有效 JSONL 行在文件中的 byte offset，不把全文读进内存。
        self.line_offsets: List[int] = []
        # sample_indices 是当前 split 对应的全局行索引数组。
        self.sample_indices: np.ndarray

        # _file 在每个 DataLoader worker 内懒加载，避免文件句柄被 pickle。
        self._file = None
        # _encode_cache 是简单 LRU 缓存，减少短文本重复 tokenizer.encode 的开销。
        self._encode_cache = OrderedDict()

        # 初始化时只建立索引，不做全量 tokenization。
        self._build_line_offsets()
        self._build_split_indices()

        print(
            f"JsonlPretrainDataset("
            f"split={self.split}, "
            f"samples={len(self.sample_indices):,}, "
            f"max_length={self.max_length}, "
            f"pack_documents={self.pack_documents}, "
            f"max_docs_per_sample={self.max_docs_per_sample}, "
            f"random_crop={self.random_crop})"
        )

    def _build_line_offsets(self) -> None:
        """
        建立有效 JSONL 行的 byte offset 索引。

        为什么只保存 offset：
            大数据集可能很大，把所有文本一次性读到内存会浪费 RAM；
            保存 offset 后，__getitem__ 只需要 seek 到对应位置读取一行。
        """
        print(f"Building JSONL index: {self.path}")

        offsets: List[int] = []
        total_lines = 0
        valid_lines = 0

        # 用二进制模式读取，f.tell() 得到的 offset 才能稳定用于 seek。
        with open(self.path, "rb") as f:
            while True:
                # offset 是当前行开头在文件中的 byte 位置。
                offset = f.tell()
                line = f.readline()

                # 读到空 bytes 表示文件结束。
                if not line:
                    break

                # max_lines 只用于调试小样本训练。
                if self.max_lines is not None and total_lines >= self.max_lines:
                    break

                total_lines += 1

                # 空行没有训练价值，跳过。
                if not line.strip():
                    continue

                try:
                    # 先解析 JSON，再确认能提取出非空文本。
                    line_str = line.decode("utf-8", errors="ignore").strip()
                    obj = json.loads(line_str)
                    text = extract_text_from_json_obj(obj)
                except Exception:
                    # 坏行不让整个训练中断，直接当作无效行。
                    text = ""

                if not text:
                    continue

                offsets.append(offset)
                valid_lines += 1

        if not offsets:
            raise ValueError(f"No valid text found in JSONL file: {self.path}")

        self.line_offsets = offsets

        print(f"Total lines scanned: {total_lines:,}")
        print(f"Valid text lines: {valid_lines:,}")

    def _build_split_indices(self) -> None:
        """根据 train_split 构造 train/val/all 的样本索引。"""
        # indices 的值是 line_offsets 的下标，也就是全局有效行编号。
        indices = np.arange(len(self.line_offsets), dtype=np.int64)

        # 先确定性 shuffle，再切 train/val，保证相同 seed 下划分稳定。
        if self.shuffle_index:
            rng = np.random.default_rng(self.seed)
            rng.shuffle(indices)

        # all 常用于调试或统计，不切分。
        if self.split == "all":
            self.sample_indices = indices
            return

        # 至少保证 train 和 val 都有样本。
        split_point = int(len(indices) * self.train_split)
        split_point = max(1, min(split_point, len(indices) - 1))

        if self.split == "train":
            self.sample_indices = indices[:split_point]
        else:
            self.sample_indices = indices[split_point:]

        if len(self.sample_indices) == 0:
            raise ValueError(f"Empty split: {self.split}")

    def __len__(self) -> int:
        """返回当前 split 的样本数量。"""
        return len(self.sample_indices)

    def __getstate__(self):
        """
        支持 DataLoader 多进程 worker。

        Python pickle Dataset 时不能可靠地携带打开中的文件句柄；
        因此每个 worker 反序列化后都重新打开文件，并拥有自己的 tokenizer 缓存。
        """
        state = self.__dict__.copy()
        state["_file"] = None
        state["_encode_cache"] = OrderedDict()
        return state

    def _get_file(self):
        """懒打开 JSONL 文件；每个 worker 内只打开一次。"""
        if self._file is None:
            self._file = open(self.path, "rb")

        return self._file

    def _read_text_by_global_index(self, global_index: int) -> str:
        """
        根据全局有效行编号读取原始文本。

        输入：
            global_index: line_offsets 的下标。

        输出：
            提取后的文本字符串。
        """
        # 从 offset 表中找到对应 JSONL 行的文件位置。
        offset = self.line_offsets[int(global_index)]

        # seek 到这一行开头，只读取一行。
        f = self._get_file()
        f.seek(offset)

        line = f.readline().decode("utf-8", errors="ignore").strip()

        if not line:
            return ""

        try:
            obj = json.loads(line)
            text = extract_text_from_json_obj(obj)
        except Exception:
            text = ""

        return text.strip()

    def _encode_text(self, text: str) -> List[int]:
        """
        把单篇文本编码成 token id。

        注意：
            这里不会加 bos；bos 只在最终样本开头加一次。
            这里会按配置给每篇文档末尾加 eos，用于 document packing 时分隔文档。
        """
        if not text:
            return []

        # 命中缓存时，先 pop 再写回，形成简单 LRU 行为。
        if self.tokenizer_cache_size > 0 and text in self._encode_cache:
            ids = self._encode_cache.pop(text)
            self._encode_cache[text] = ids
            return list(ids)

        # tokenizer.encode 输出一维 list[int]，长度记为 T_doc。
        ids = self.tokenizer.encode(
            text,
            add_bos=False,
            add_eos=False,
        )

        if not isinstance(ids, list):
            ids = list(ids)

        # 每篇文档结尾加 eos，packing 多篇短文时能保留文档边界。
        if self.add_eos and self.eos_token_id is not None:
            ids.append(int(self.eos_token_id))

        # 写入缓存，并在超过容量时丢弃最旧条目。
        if self.tokenizer_cache_size > 0:
            self._encode_cache[text] = list(ids)

            if len(self._encode_cache) > self.tokenizer_cache_size:
                self._encode_cache.popitem(last=False)

        return ids

    def _collect_tokens(self, idx: int) -> List[int]:
        """
        从当前样本位置开始收集 token。

        pack_documents=True：
            会从当前文档开始，继续读取后续若干篇文档，尽量填满 max_length。

        pack_documents=False：
            只读取当前一篇文档，适合调试但 token 利用率通常更低。
        """
        tokens: List[int] = []
        local_start = int(idx) % len(self.sample_indices)

        if not self.pack_documents:
            global_index = self.sample_indices[local_start]
            text = self._read_text_by_global_index(global_index)
            return self._encode_text(text)

        for doc_offset in range(self.max_docs_per_sample):
            # 收集够 max_length 后就不用继续读后面的文档。
            if len(tokens) >= self.max_length:
                break

            # 使用取模让最后一个样本也可以向数据集开头环绕读取。
            local_index = (local_start + doc_offset) % len(self.sample_indices)
            global_index = self.sample_indices[local_index]

            text = self._read_text_by_global_index(global_index)
            ids = self._encode_text(text)

            if ids:
                tokens.extend(ids)

        return tokens

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        生成一条训练样本。

        返回 shape：
            input_ids: [max_length]
            labels:    [max_length]
        """
        # tokens 是未 padding 的 token 序列，长度记为 T_raw。
        tokens = self._collect_tokens(idx)

        # 每个训练样本开头最多加一个 bos。
        if self.add_bos and self.bos_token_id is not None:
            tokens = [int(self.bos_token_id)] + tokens

        # 极端情况下文本为空，至少放入一个可用 token。
        if len(tokens) == 0:
            fallback_token = self.eos_token_id
            if fallback_token is None:
                fallback_token = self.pad_token_id
            tokens = [int(fallback_token)]

        # causal loss 至少需要两个位置：第 0 个 token 预测第 1 个 token。
        if len(tokens) == 1:
            fallback_token = self.eos_token_id
            if fallback_token is None:
                fallback_token = self.pad_token_id
            tokens.append(int(fallback_token))

        needed = self.max_length

        # 长度超过 max_length 时做裁剪。
        if len(tokens) > needed:
            if self.random_crop:
                # 训练集随机裁剪，让模型在不同 epoch 看到长文档的不同片段。
                max_start = len(tokens) - needed
                start = random.randint(0, max_start)
            else:
                # 验证集固定裁剪，保证 loss 可比较。
                start = 0

            tokens = tokens[start: start + needed]

        # valid_label_len 是 padding 前的有效 token 数。
        valid_label_len = min(self.max_length, len(tokens))

        # 短样本右侧 padding 到固定长度。
        if len(tokens) < needed:
            pad_len = needed - len(tokens)
            tokens = tokens + [int(self.pad_token_id)] * pad_len

        # input_ids: [max_length]。
        input_ids = tokens[:self.max_length]
        # labels 与 input_ids 对齐，模型内部会做 shift。
        labels = list(input_ids)

        # padding 部分的 labels 写成 ignore_index，loss 会忽略这些位置。
        if valid_label_len < self.max_length:
            labels[valid_label_len:] = [self.ignore_index] * (
                self.max_length - valid_label_len
            )

        # 转成 torch.long，因为 Embedding 和 CrossEntropy 都要求整型 token id。
        input_ids = torch.tensor(input_ids, dtype=torch.long)
        labels = torch.tensor(labels, dtype=torch.long)

        return input_ids, labels
