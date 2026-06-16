"""JSONL SFT 数据集与 ChatML label mask 工具。

Sylva 的 SFT 数据通常是一行一个 JSON 对象，核心字段为：

    {"conversations": [{"role": "user", "content": "..."}, ...]}

本模块把多轮对话渲染为 ChatML 文本，并只对 assistant 回复部分计算
causal language modeling loss。模型内部仍然负责 shift：
    logits[:, :-1] -> labels[:, 1:]
"""

import json
import os
import random
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Sequence, Tuple


Message = Dict[str, Any]


ROLE_ALIASES = {
    "human": "user",
    "user": "user",
    "prompt": "user",
    "instruction": "user",
    "gpt": "assistant",
    "bot": "assistant",
    "assistant": "assistant",
    "model": "assistant",
    "system": "system",
    "tool": "tool",
    "function": "tool",
    "observation": "tool",
}


def normalize_role(role: Any) -> str:
    """把常见 SFT 数据中的 role/from 名称统一为 ChatML role。"""
    if role is None:
        return "user"

    role_text = str(role).strip().lower()
    return ROLE_ALIASES.get(role_text, role_text)


def _extract_message_content(message: Dict[str, Any]) -> str:
    """从一条 message 中读取正文，兼容 content/value/text/output 等字段。"""
    for key in ("content", "value", "text", "output", "response"):
        value = message.get(key)
        if isinstance(value, str):
            return value

    return ""


def extract_messages_from_json_obj(obj: Any) -> List[Message]:
    """
    从 JSON 对象中提取标准化 messages。

    兼容字段：
        - conversations: Sylva SFT 常用字段；
        - messages: OpenAI/HF chat 常用字段；
        - instruction/input/output: 指令微调常用字段。
    """
    if not isinstance(obj, dict):
        return []

    raw_messages = None
    for key in ("conversations", "messages"):
        value = obj.get(key)
        if isinstance(value, list):
            raw_messages = value
            break

    messages: List[Message] = []

    if raw_messages is not None:
        for item in raw_messages:
            if not isinstance(item, dict):
                continue

            role = normalize_role(item.get("role", item.get("from")))
            content = _extract_message_content(item)

            # assistant tool_calls 可能没有普通 content，仍应保留。
            has_tool_calls = bool(item.get("tool_calls"))
            if not content and not has_tool_calls:
                continue

            normalized: Message = {
                "role": role,
                "content": content,
            }

            for optional_key in ("reasoning_content", "tool_calls", "name"):
                if optional_key in item:
                    normalized[optional_key] = item[optional_key]

            messages.append(normalized)

        return messages

    instruction = obj.get("instruction") or obj.get("prompt") or obj.get("query") or obj.get("question")
    input_text = obj.get("input")
    output = obj.get("output") or obj.get("response") or obj.get("answer")

    user_parts: List[str] = []
    if isinstance(instruction, str) and instruction.strip():
        user_parts.append(instruction.strip())
    if isinstance(input_text, str) and input_text.strip():
        user_parts.append(input_text.strip())

    if user_parts and isinstance(output, str) and output.strip():
        return [
            {"role": "user", "content": "\n".join(user_parts)},
            {"role": "assistant", "content": output.strip()},
        ]

    return []


def has_assistant_target(messages: Sequence[Message]) -> bool:
    """判断一组 messages 是否包含可训练的 assistant 回复。"""
    for message in messages:
        if normalize_role(message.get("role")) != "assistant":
            continue

        content = message.get("content")
        if isinstance(content, str) and content.strip():
            return True

        if message.get("tool_calls"):
            return True

    return False


def _json_dumps_compact(value: Any) -> str:
    """用紧凑 JSON 序列化 tool call 参数，保持稳定且节省 token。"""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _render_tool_calls(tool_calls: Any) -> str:
    """把 assistant tool_calls 渲染成 tokenizer_config 中使用的 XML 包裹格式。"""
    if not isinstance(tool_calls, list):
        return ""

    blocks: List[str] = []

    for call in tool_calls:
        if not isinstance(call, dict):
            continue

        function = call.get("function")
        if isinstance(function, dict):
            call = function

        name = call.get("name")
        arguments = call.get("arguments", {})

        if not name:
            continue

        if isinstance(arguments, str):
            arguments_text = arguments
        else:
            arguments_text = _json_dumps_compact(arguments)

        blocks.append(
            "<tool_call>\n"
            f'{{"name": "{name}", "arguments": {arguments_text}}}\n'
            "</tool_call>"
        )

    return "\n".join(blocks)


def render_chat_messages(
    messages: Sequence[Message],
    add_generation_prompt: bool = False,
    open_thinking: bool = False,
) -> str:
    """
    用轻量 ChatML 模板渲染 messages。

    训练环境若安装了 transformers，SFT 数据集会优先调用 tokenizer 自带的
    apply_chat_template；这个函数是无模板环境下的稳定 fallback。
    """
    rendered: List[str] = []

    for message in messages:
        role = normalize_role(message.get("role"))
        content = message.get("content", "")
        if not isinstance(content, str):
            content = ""

        if role in ("system", "user"):
            rendered.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
            continue

        if role == "assistant":
            assistant_content = content
            reasoning_content = message.get("reasoning_content")

            if isinstance(reasoning_content, str):
                reasoning_text = reasoning_content.strip("\n")
            elif "</think>" in assistant_content:
                reasoning_text = (
                    assistant_content
                    .split("</think>", 1)[0]
                    .rstrip("\n")
                    .split("<think>")[-1]
                    .lstrip("\n")
                )
                assistant_content = assistant_content.split("</think>", 1)[-1]
            else:
                reasoning_text = ""

            answer_text = assistant_content.lstrip("\n")
            assistant_content = (
                "<think>\n"
                f"{reasoning_text}\n"
                "</think>\n\n"
                f"{answer_text}"
            )

            tool_call_text = _render_tool_calls(message.get("tool_calls"))
            if tool_call_text:
                if assistant_content:
                    assistant_content = assistant_content.rstrip("\n") + "\n" + tool_call_text
                else:
                    assistant_content = tool_call_text

            rendered.append(f"<|im_start|>assistant\n{assistant_content}<|im_end|>\n")
            continue

        if role == "tool":
            rendered.append(
                "<|im_start|>user\n"
                "<tool_response>\n"
                f"{content}\n"
                "</tool_response><|im_end|>\n"
            )

    if add_generation_prompt:
        rendered.append("<|im_start|>assistant\n")
        if open_thinking:
            rendered.append("<think>\n")
        else:
            rendered.append("<think>\n\n</think>\n\n")

    return "".join(rendered)


def render_with_tokenizer_chat_template(
    tokenizer: Any,
    messages: Sequence[Message],
    add_generation_prompt: bool = False,
) -> str:
    """优先使用 tokenizer 自带 chat_template，失败时回退到轻量 ChatML。"""
    apply_chat_template = getattr(tokenizer, "apply_chat_template", None)

    if callable(apply_chat_template):
        try:
            rendered = apply_chat_template(
                list(messages),
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )
            if isinstance(rendered, str):
                return rendered
        except Exception:
            pass

    return render_chat_messages(
        messages,
        add_generation_prompt=add_generation_prompt,
    )


def find_subsequence(
    sequence: Sequence[int],
    pattern: Sequence[int],
    start: int = 0,
) -> int:
    """返回 pattern 在 sequence 中第一次出现的位置；找不到返回 -1。"""
    if not pattern:
        return -1

    max_start = len(sequence) - len(pattern)
    if max_start < start:
        return -1

    first = pattern[0]
    pattern_len = len(pattern)

    for index in range(max(0, start), max_start + 1):
        if sequence[index] != first:
            continue

        if list(sequence[index: index + pattern_len]) == list(pattern):
            return index

    return -1


def _encode_no_special(tokenizer: Any, text: str) -> List[int]:
    """统一调用项目 tokenizer，不让 backend 自动添加特殊 token。"""
    try:
        ids = tokenizer.encode(
            text,
            add_bos=False,
            add_eos=False,
        )
    except TypeError:
        ids = tokenizer.encode(text)

    if not isinstance(ids, list):
        ids = list(ids)

    return [int(idx) for idx in ids]


def _ensure_minimum_causal_tokens(tokenizer: Any, input_ids: List[int]) -> List[int]:
    """保证 causal LM 至少有两个 token，可形成一个预测目标位置。"""
    if not input_ids:
        eos_token_id = getattr(tokenizer, "eos_token_id", None)
        pad_token_id = getattr(tokenizer, "pad_token_id", 0)
        fallback = eos_token_id if eos_token_id is not None else pad_token_id
        input_ids = [int(fallback)]

    if len(input_ids) == 1:
        eos_token_id = getattr(tokenizer, "eos_token_id", None)
        pad_token_id = getattr(tokenizer, "pad_token_id", 0)
        fallback = eos_token_id if eos_token_id is not None else pad_token_id
        input_ids.append(int(fallback))

    return input_ids


def _truncate_pair(
    input_ids: List[int],
    labels: List[int],
    max_length: int,
    truncate_from: str,
) -> Tuple[List[int], List[int]]:
    """把 input_ids 和 labels 按同一个窗口截断，保持位置对齐。"""
    if len(input_ids) != len(labels):
        raise ValueError("input_ids and labels must have the same length.")

    if len(input_ids) <= max_length:
        return input_ids, labels

    if truncate_from == "left":
        return input_ids[-max_length:], labels[-max_length:]

    if truncate_from == "right":
        return input_ids[:max_length], labels[:max_length]

    raise ValueError("truncate_from must be 'left' or 'right'.")


def _has_effective_target(labels: Sequence[int], ignore_index: int) -> bool:
    """
    判断 labels 是否至少有一个会进入 causal loss 的目标。

    模型内部使用 labels[:, 1:]，所以 labels[0] 即使不是 ignore_index 也不会参与 loss。
    """
    return any(label != ignore_index for label in labels[1:])


def _target_focused_truncate(
    input_ids: List[int],
    labels: List[int],
    max_length: int,
    truncate_from: str,
    ignore_index: int,
) -> Tuple[List[int], List[int]]:
    """
    当常规截断丢掉所有监督 token 时，围绕 assistant 目标区域重新裁剪。

    这主要保护两类样本：
        1. assistant 回复很长，左截断切掉了 header；
        2. prompt 很长，右截断还没截到 assistant。
    """
    target_positions = [
        index
        for index, label in enumerate(labels)
        if label != ignore_index
    ]

    if not target_positions:
        return _truncate_pair(input_ids, labels, max_length, truncate_from)

    if truncate_from == "left":
        anchor = target_positions[-1]
        start = max(0, anchor - max_length + 1)
    else:
        anchor = target_positions[0]
        # 尽量保留目标前一个 token，让第一个目标也能被 causal shift 监督。
        start = max(0, anchor - 1)

    end = min(len(input_ids), start + max_length)
    start = max(0, end - max_length)

    return input_ids[start:end], labels[start:end]


def _build_assistant_only_labels(
    tokenizer: Any,
    input_ids: List[int],
    ignore_index: int,
) -> List[int]:
    """在完整 token 序列上构造 assistant-only labels。"""
    labels = [int(ignore_index)] * len(input_ids)
    assistant_start_ids = _encode_no_special(tokenizer, "<|im_start|>assistant\n")
    assistant_end_ids = _encode_no_special(tokenizer, "<|im_end|>")

    search_pos = 0
    while True:
        start = find_subsequence(
            input_ids,
            assistant_start_ids,
            start=search_pos,
        )
        if start < 0:
            break

        label_start = start + len(assistant_start_ids)
        if label_start >= len(input_ids):
            break

        end = find_subsequence(
            input_ids,
            assistant_end_ids,
            start=label_start,
        )

        if end < 0:
            label_end = len(input_ids)
            search_pos = len(input_ids)
        else:
            label_end = end + len(assistant_end_ids)
            search_pos = label_end

        for index in range(label_start, label_end):
            labels[index] = input_ids[index]

    return labels


def build_sft_token_ids_and_labels(
    tokenizer: Any,
    messages: Sequence[Message],
    max_length: int,
    ignore_index: int = -100,
    train_on_assistant_only: bool = True,
    truncate_from: str = "left",
    use_chat_template: bool = True,
) -> Tuple[List[int], List[int], str]:
    """
    把 messages 转成 input_ids 和 labels。

    labels 与 input_ids 同位置对齐；assistant 回复外的位置为 ignore_index。
    assistant 回复结束的 <|im_end|> 也会被监督，帮助模型学会停止。
    """
    if max_length <= 1:
        raise ValueError("max_length must be greater than 1 for causal SFT.")

    if use_chat_template:
        rendered = render_with_tokenizer_chat_template(tokenizer, messages)
    else:
        rendered = render_chat_messages(messages)

    input_ids = _encode_no_special(tokenizer, rendered)
    input_ids = _ensure_minimum_causal_tokens(tokenizer, input_ids)

    if not train_on_assistant_only:
        labels = list(input_ids)
        input_ids, labels = _truncate_pair(
            input_ids,
            labels,
            int(max_length),
            truncate_from,
        )
        return input_ids, labels, rendered

    labels = _build_assistant_only_labels(
        tokenizer=tokenizer,
        input_ids=input_ids,
        ignore_index=ignore_index,
    )

    if not _has_effective_target(labels, int(ignore_index)) and use_chat_template:
        fallback_rendered = render_chat_messages(messages)

        if fallback_rendered != rendered:
            fallback_input_ids = _encode_no_special(tokenizer, fallback_rendered)
            fallback_input_ids = _ensure_minimum_causal_tokens(tokenizer, fallback_input_ids)
            fallback_labels = _build_assistant_only_labels(
                tokenizer=tokenizer,
                input_ids=fallback_input_ids,
                ignore_index=ignore_index,
            )

            if _has_effective_target(fallback_labels, int(ignore_index)):
                rendered = fallback_rendered
                input_ids = fallback_input_ids
                labels = fallback_labels

    truncated_input_ids, truncated_labels = _truncate_pair(
        input_ids,
        labels,
        int(max_length),
        truncate_from,
    )

    if (
        not _has_effective_target(truncated_labels, int(ignore_index))
        and _has_effective_target(labels, int(ignore_index))
    ):
        truncated_input_ids, truncated_labels = _target_focused_truncate(
            input_ids=input_ids,
            labels=labels,
            max_length=int(max_length),
            truncate_from=truncate_from,
            ignore_index=int(ignore_index),
        )

    return truncated_input_ids, truncated_labels, rendered


class JsonlSFTDataset:
    """
    面向 Sylva `sft_t2t_mini.jsonl` 的 SFT Dataset。

    该类故意不在 import 时依赖 torch；只有 __getitem__ 需要返回 tensor 时才导入，
    便于在无 torch 的本地环境测试纯数据处理逻辑。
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
        train_on_assistant_only: bool = True,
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
        self.train_on_assistant_only = bool(train_on_assistant_only)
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
        self._encode_cache: OrderedDict[int, Tuple[List[int], List[int]]] = OrderedDict()

        self._build_line_offsets()
        self._build_split_indices()

        print(
            f"JsonlSFTDataset("
            f"split={self.split}, "
            f"samples={len(self.sample_indices):,}, "
            f"max_length={self.max_length}, "
            f"assistant_only={self.train_on_assistant_only}, "
            f"truncate_from={self.truncate_from}, "
            f"use_chat_template={self.use_chat_template})"
        )

    def _build_line_offsets(self) -> None:
        """扫描 JSONL，只索引包含 assistant 目标的有效样本。"""
        print(f"Building SFT JSONL index: {self.path}")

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
                    messages = extract_messages_from_json_obj(obj)
                except Exception:
                    messages = []

                if not messages or not has_assistant_target(messages):
                    continue

                offsets.append(offset)
                valid_lines += 1

        if not offsets:
            raise ValueError(f"No valid SFT conversations found in JSONL file: {self.path}")

        self.line_offsets = offsets

        print(f"Total lines scanned: {total_lines:,}")
        print(f"Valid SFT conversations: {valid_lines:,}")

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

    def _cache_get(self, global_index: int) -> Optional[Tuple[List[int], List[int]]]:
        if self.tokenizer_cache_size <= 0:
            return None

        cached = self._encode_cache.get(int(global_index))
        if cached is None:
            return None

        self._encode_cache.move_to_end(int(global_index))
        input_ids, labels = cached
        return list(input_ids), list(labels)

    def _cache_put(self, global_index: int, input_ids: List[int], labels: List[int]) -> None:
        if self.tokenizer_cache_size <= 0:
            return

        self._encode_cache[int(global_index)] = (list(input_ids), list(labels))
        self._encode_cache.move_to_end(int(global_index))

        while len(self._encode_cache) > self.tokenizer_cache_size:
            self._encode_cache.popitem(last=False)

    def _build_unpadded_sample(self, global_index: int) -> Tuple[List[int], List[int]]:
        cached = self._cache_get(global_index)
        if cached is not None:
            return cached

        obj = self._read_obj_by_global_index(global_index)
        messages = extract_messages_from_json_obj(obj)

        input_ids, labels, _ = build_sft_token_ids_and_labels(
            tokenizer=self.tokenizer,
            messages=messages,
            max_length=self.max_length,
            ignore_index=self.ignore_index,
            train_on_assistant_only=self.train_on_assistant_only,
            truncate_from=self.truncate_from,
            use_chat_template=self.use_chat_template,
        )

        self._cache_put(global_index, input_ids, labels)
        return input_ids, labels

    def __getitem__(self, idx: int):
        """返回固定长度 input_ids 和 labels，shape 都是 [max_length]。"""
        import torch

        local_index = int(idx) % len(self.sample_indices)
        global_index = self.sample_indices[local_index]

        input_ids, labels = self._build_unpadded_sample(global_index)

        valid_length = min(len(input_ids), self.max_length)
        input_ids = input_ids[:self.max_length]
        labels = labels[:self.max_length]

        if valid_length < self.max_length:
            pad_len = self.max_length - valid_length
            input_ids = input_ids + [int(self.pad_token_id)] * pad_len
            labels = labels + [self.ignore_index] * pad_len

        return (
            torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long),
        )
