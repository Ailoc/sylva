"""JSONL DPO 偏好数据集。

Sylva DPO 数据一行一个 JSON 对象，核心字段为：

    {"chosen": [{"role": "user", "content": "..."}, ...],
     "rejected": [{"role": "user", "content": "..."}, ...]}

本模块复用 sft_dataset.py 的 ChatML 渲染和 assistant-only label mask，
保证 SFT 与 DPO 阶段监督同一类 assistant 回复 token。
"""

import json
import os
import random
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Sequence, Tuple

from sft_dataset import (
    Message,
    build_sft_token_ids_and_labels,
    extract_messages_from_json_obj,
    has_assistant_target,
    normalize_role,
)


PreferenceSample = Dict[str, List[int]]


def _messages_from_prompt(prompt: Any) -> List[Message]:
    """把 prompt 字段转换为上下文 messages。"""
    if isinstance(prompt, str) and prompt.strip():
        return [{"role": "user", "content": prompt.strip()}]

    if isinstance(prompt, list):
        return extract_messages_from_json_obj({"messages": prompt})

    if isinstance(prompt, dict):
        messages = extract_messages_from_json_obj(prompt)
        if messages:
            return messages

        return extract_messages_from_json_obj({"messages": [prompt]})

    return []


def _extract_prompt_value_from_obj(obj: Dict[str, Any]) -> Any:
    """按常见偏好数据字段提取 prompt，上下文字段优先，instruction/input 会合并。"""
    for key in ("messages", "conversations"):
        value = obj.get(key)
        if isinstance(value, list) and value:
            return value

    for key in ("prompt", "query", "question"):
        value = obj.get(key)
        if value:
            return value

    user_parts: List[str] = []
    instruction = obj.get("instruction")
    input_text = obj.get("input")

    if isinstance(instruction, str) and instruction.strip():
        user_parts.append(instruction.strip())
    if isinstance(input_text, str) and input_text.strip():
        user_parts.append(input_text.strip())

    if user_parts:
        return "\n".join(user_parts)

    return None


def _prepend_prompt_if_needed(
    prompt_messages: Sequence[Message],
    answer_messages: Sequence[Message],
) -> List[Message]:
    """当 chosen/rejected 只包含 assistant 回复时，把 prompt 上下文拼回去。"""
    messages = list(answer_messages)

    if not prompt_messages or not messages:
        return messages

    first_role = normalize_role(messages[0].get("role"))
    has_non_assistant_context = any(
        normalize_role(message.get("role")) != "assistant"
        for message in messages
    )

    if first_role == "assistant" and not has_non_assistant_context:
        return list(prompt_messages) + messages

    return messages


def _messages_from_preference_value(value: Any, prompt: Any = None) -> List[Message]:
    """把 chosen/rejected 字段转换成标准 messages。"""
    prompt_messages = _messages_from_prompt(prompt)

    if isinstance(value, list):
        messages = extract_messages_from_json_obj({"messages": value})
        return _prepend_prompt_if_needed(prompt_messages, messages)

    if isinstance(value, dict):
        messages = extract_messages_from_json_obj(value)
        if not messages:
            messages = extract_messages_from_json_obj({"messages": [value]})
        if messages:
            return _prepend_prompt_if_needed(prompt_messages, messages)

    if isinstance(value, str) and value.strip():
        if prompt_messages:
            return list(prompt_messages) + [
                {"role": "assistant", "content": value.strip()},
            ]

    return []


def extract_preference_pair_from_json_obj(obj: Any) -> Tuple[List[Message], List[Message]]:
    """
    从 JSON 对象中提取 DPO chosen/rejected 消息。

    主要兼容 Sylva 的 list-of-messages 形态；同时接受常见的
    prompt + chosen/rejected 字符串形态，方便小规模自制偏好数据复用。
    """
    if not isinstance(obj, dict):
        return [], []

    prompt = _extract_prompt_value_from_obj(obj)

    chosen = _messages_from_preference_value(
        obj.get("chosen", obj.get("accepted", obj.get("winner"))),
        prompt=prompt,
    )
    rejected = _messages_from_preference_value(
        obj.get("rejected", obj.get("reject", obj.get("loser"))),
        prompt=prompt,
    )

    return chosen, rejected


def _has_effective_causal_target(labels: Sequence[int], ignore_index: int) -> bool:
    """判断 labels[:, 1:] 是否至少有一个有效监督 token。"""
    return any(int(label) != int(ignore_index) for label in labels[1:])


def build_dpo_token_ids_and_labels(
    tokenizer: Any,
    chosen_messages: Sequence[Message],
    rejected_messages: Sequence[Message],
    max_length: int,
    ignore_index: int = -100,
    truncate_from: str = "left",
    use_chat_template: bool = True,
) -> PreferenceSample:
    """把一条 chosen/rejected 偏好对编码成 DPO 训练所需的 token 与 labels。"""
    if max_length <= 1:
        raise ValueError("max_length must be greater than 1 for DPO.")

    chosen_input_ids, chosen_labels, _ = build_sft_token_ids_and_labels(
        tokenizer=tokenizer,
        messages=chosen_messages,
        max_length=max_length,
        ignore_index=ignore_index,
        train_on_assistant_only=True,
        truncate_from=truncate_from,
        use_chat_template=use_chat_template,
    )
    rejected_input_ids, rejected_labels, _ = build_sft_token_ids_and_labels(
        tokenizer=tokenizer,
        messages=rejected_messages,
        max_length=max_length,
        ignore_index=ignore_index,
        train_on_assistant_only=True,
        truncate_from=truncate_from,
        use_chat_template=use_chat_template,
    )

    if not _has_effective_causal_target(chosen_labels, ignore_index):
        raise ValueError("DPO chosen sample has no supervised assistant tokens.")
    if not _has_effective_causal_target(rejected_labels, ignore_index):
        raise ValueError("DPO rejected sample has no supervised assistant tokens.")

    return {
        "chosen_input_ids": chosen_input_ids,
        "chosen_labels": chosen_labels,
        "rejected_input_ids": rejected_input_ids,
        "rejected_labels": rejected_labels,
    }


class JsonlDPODataset:
    """
    面向 Sylva `dpo.jsonl` 的 DPO Dataset。

    Dataset 返回 dict，每个 tensor shape 都是 [max_length]：
        chosen_input_ids / chosen_labels / rejected_input_ids / rejected_labels
    labels 中非 assistant 回复 token 为 ignore_index。
    """

    def __init__(
        self,
        path: str,
        tokenizer: Any,
        max_length: int,
        split: str = "train",
        train_split: float = 0.9,
        seed: int = 42,
        max_lines: Optional[int] = None,
        truncate_from: str = "left",
        use_chat_template: bool = True,
        ignore_index: int = -100,
        tokenizer_cache_size: int = 2048,
    ):
        if not os.path.exists(path):
            raise FileNotFoundError(f"JSONL file not found: {path}")

        if max_length <= 1:
            raise ValueError("max_length must be greater than 1.")

        if split not in ("train", "val", "all"):
            raise ValueError("split must be 'train', 'val', or 'all'.")

        if not (0.0 < train_split < 1.0):
            raise ValueError("train_split must be in (0, 1).")

        if truncate_from not in ("left", "right"):
            raise ValueError("truncate_from must be 'left' or 'right'.")

        self.path = path
        self.tokenizer = tokenizer
        self.max_length = int(max_length)
        self.split = split
        self.train_split = float(train_split)
        self.seed = int(seed)
        self.max_lines = max_lines
        self.truncate_from = truncate_from
        self.use_chat_template = bool(use_chat_template)
        self.ignore_index = int(ignore_index)
        self.tokenizer_cache_size = max(0, int(tokenizer_cache_size))

        self.pad_token_id = getattr(tokenizer, "pad_token_id", None)
        if self.pad_token_id is None:
            self.pad_token_id = getattr(tokenizer, "eos_token_id", 0)
        if self.pad_token_id is None:
            self.pad_token_id = 0

        self.line_offsets: List[int] = []
        self.sample_indices: List[int] = []
        self._file = None
        self._encode_cache: OrderedDict[int, PreferenceSample] = OrderedDict()

        self._build_line_offsets()
        self._build_split_indices()

        print(
            f"JsonlDPODataset("
            f"split={self.split}, "
            f"samples={len(self.sample_indices):,}, "
            f"max_length={self.max_length}, "
            f"truncate_from={self.truncate_from}, "
            f"use_chat_template={self.use_chat_template})"
        )

    def _build_line_offsets(self) -> None:
        """扫描 JSONL，只索引包含有效 chosen/rejected assistant 目标的样本。"""
        print(f"Building DPO JSONL index: {self.path}")

        offsets: List[int] = []
        total_lines = 0
        valid_lines = 0

        with open(self.path, "rb") as f:
            while True:
                offset = f.tell()
                line = f.readline()

                if not line:
                    break

                if self.max_lines is not None and total_lines >= self.max_lines:
                    break

                total_lines += 1
                if not line.strip():
                    continue

                try:
                    obj = json.loads(line.decode("utf-8", errors="ignore"))
                    chosen, rejected = extract_preference_pair_from_json_obj(obj)
                except Exception:
                    chosen, rejected = [], []

                if not chosen or not rejected:
                    continue
                if not has_assistant_target(chosen) or not has_assistant_target(rejected):
                    continue

                offsets.append(offset)
                valid_lines += 1

        if not offsets:
            raise ValueError(f"No valid DPO preference pairs found in JSONL file: {self.path}")

        self.line_offsets = offsets

        print(f"Total lines scanned: {total_lines:,}")
        print(f"Valid DPO preference pairs: {valid_lines:,}")

    def _build_split_indices(self) -> None:
        """根据 train_split 构造当前 split 的样本索引。"""
        indices = list(range(len(self.line_offsets)))

        rng = random.Random(self.seed)
        rng.shuffle(indices)

        if self.split == "all":
            self.sample_indices = indices
            return

        if len(indices) == 1:
            self.sample_indices = indices
            return

        split_point = int(len(indices) * self.train_split)
        split_point = max(1, min(split_point, len(indices) - 1))

        if self.split == "train":
            self.sample_indices = indices[:split_point]
        else:
            self.sample_indices = indices[split_point:]

        if not self.sample_indices:
            raise ValueError(f"Empty split: {self.split}")

    def __len__(self) -> int:
        return len(self.sample_indices)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_file"] = None
        state["_encode_cache"] = OrderedDict()
        return state

    def _get_file(self):
        if self._file is None:
            self._file = open(self.path, "rb")

        return self._file

    def _read_obj_by_global_index(self, global_index: int) -> Any:
        offset = self.line_offsets[int(global_index)]

        f = self._get_file()
        f.seek(offset)

        line = f.readline().decode("utf-8", errors="ignore").strip()
        if not line:
            return {}

        try:
            return json.loads(line)
        except Exception:
            return {}

    def _cache_get(self, global_index: int) -> Optional[PreferenceSample]:
        if self.tokenizer_cache_size <= 0:
            return None

        cached = self._encode_cache.get(int(global_index))
        if cached is None:
            return None

        self._encode_cache.move_to_end(int(global_index))
        return {key: list(value) for key, value in cached.items()}

    def _cache_put(self, global_index: int, sample: PreferenceSample) -> None:
        if self.tokenizer_cache_size <= 0:
            return

        self._encode_cache[int(global_index)] = {
            key: list(value)
            for key, value in sample.items()
        }
        self._encode_cache.move_to_end(int(global_index))

        while len(self._encode_cache) > self.tokenizer_cache_size:
            self._encode_cache.popitem(last=False)

    def _build_unpadded_sample(self, global_index: int) -> PreferenceSample:
        cached = self._cache_get(global_index)
        if cached is not None:
            return cached

        obj = self._read_obj_by_global_index(global_index)
        chosen, rejected = extract_preference_pair_from_json_obj(obj)

        sample = build_dpo_token_ids_and_labels(
            tokenizer=self.tokenizer,
            chosen_messages=chosen,
            rejected_messages=rejected,
            max_length=self.max_length,
            ignore_index=self.ignore_index,
            truncate_from=self.truncate_from,
            use_chat_template=self.use_chat_template,
        )

        self._cache_put(global_index, sample)
        return sample

    def _pad_ids_and_labels(
        self,
        input_ids: List[int],
        labels: List[int],
    ) -> Tuple[List[int], List[int]]:
        valid_length = min(len(input_ids), self.max_length)
        input_ids = input_ids[:self.max_length]
        labels = labels[:self.max_length]

        if valid_length < self.max_length:
            pad_len = self.max_length - valid_length
            input_ids = input_ids + [int(self.pad_token_id)] * pad_len
            labels = labels + [self.ignore_index] * pad_len

        return input_ids, labels

    def __getitem__(self, idx: int):
        """返回固定长度 DPO pair tensors。"""
        import torch

        local_index = int(idx) % len(self.sample_indices)
        global_index = self.sample_indices[local_index]

        sample = self._build_unpadded_sample(global_index)
        chosen_input_ids, chosen_labels = self._pad_ids_and_labels(
            sample["chosen_input_ids"],
            sample["chosen_labels"],
        )
        rejected_input_ids, rejected_labels = self._pad_ids_and_labels(
            sample["rejected_input_ids"],
            sample["rejected_labels"],
        )

        return {
            "chosen_input_ids": torch.tensor(chosen_input_ids, dtype=torch.long),
            "chosen_labels": torch.tensor(chosen_labels, dtype=torch.long),
            "rejected_input_ids": torch.tensor(rejected_input_ids, dtype=torch.long),
            "rejected_labels": torch.tensor(rejected_labels, dtype=torch.long),
        }
