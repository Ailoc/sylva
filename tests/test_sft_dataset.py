"""SFT 数据处理的轻量测试。

这些测试不依赖 torch；它们只验证 conversations 解析、ChatML 渲染和
assistant-only label mask 的核心行为。
"""

class CharTokenizer:
    """把每个字符映射成 ord，方便精确检查 label mask 的位置。"""

    pad_token_id = 0
    eos_token_id = ord(">")
    bos_token_id = None

    def encode(self, text, add_bos=False, add_eos=False):
        assert add_bos is False
        assert add_eos is False
        return [ord(ch) for ch in text]


class BadTemplateTokenizer(CharTokenizer):
    """模拟不可用于 assistant marker 搜索的 chat_template。"""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        assert tokenize is False
        return "\n".join(f"{message['role']}: {message['content']}" for message in messages)


def test_extract_messages_accepts_sylva_conversations_shape():
    from sft_dataset import extract_messages_from_json_obj

    obj = {
        "conversations": [
            {"from": "human", "value": "你好"},
            {"from": "gpt", "value": "你好，我在。"},
        ]
    }

    messages = extract_messages_from_json_obj(obj)

    assert messages == [
        {"role": "user", "content": "你好"},
        {"role": "assistant", "content": "你好，我在。"},
    ]


def test_build_sft_labels_only_supervises_assistant_reply():
    from sft_dataset import build_sft_token_ids_and_labels, render_chat_messages

    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "ok"},
    ]

    input_ids, labels, rendered = build_sft_token_ids_and_labels(
        tokenizer=CharTokenizer(),
        messages=messages,
        max_length=256,
        ignore_index=-100,
        use_chat_template=False,
    )

    expected_rendered = render_chat_messages(messages)
    assert rendered == expected_rendered
    assert input_ids == [ord(ch) for ch in rendered]

    assistant_header = "<|im_start|>assistant\n"
    label_start = rendered.index(assistant_header) + len(assistant_header)
    label_end = rendered.index("<|im_end|>", label_start) + len("<|im_end|>")

    for pos, token_id in enumerate(input_ids):
        if label_start <= pos < label_end:
            assert labels[pos] == token_id
        else:
            assert labels[pos] == -100


def test_build_sft_labels_handles_multiple_assistant_turns():
    from sft_dataset import build_sft_token_ids_and_labels

    messages = [
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": "two"},
        {"role": "user", "content": "three"},
        {"role": "assistant", "content": "four"},
    ]

    _, labels, rendered = build_sft_token_ids_and_labels(
        tokenizer=CharTokenizer(),
        messages=messages,
        max_length=512,
        ignore_index=-100,
        use_chat_template=False,
    )

    supervised_text = "".join(
        chr(label)
        for label in labels[: len(rendered)]
        if label != -100
    )

    assert supervised_text == (
        "<think>\n\n</think>\n\ntwo<|im_end|>"
        "<think>\n\n</think>\n\nfour<|im_end|>"
    )


def test_build_sft_labels_can_keep_tail_when_truncating():
    from sft_dataset import build_sft_token_ids_and_labels

    messages = [
        {"role": "system", "content": "x" * 80},
        {"role": "user", "content": "y" * 80},
        {"role": "assistant", "content": "answer"},
    ]

    input_ids, labels, _ = build_sft_token_ids_and_labels(
        tokenizer=CharTokenizer(),
        messages=messages,
        max_length=64,
        ignore_index=-100,
        truncate_from="left",
        use_chat_template=False,
    )

    assert len(input_ids) == 64
    assert len(labels) == 64
    assert any(label != -100 for label in labels)
    assert "answer" in "".join(chr(label) for label in labels if label != -100)


def test_build_sft_labels_keeps_targets_when_assistant_header_is_truncated():
    from sft_dataset import build_sft_token_ids_and_labels

    messages = [
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": "a" * 120},
    ]

    input_ids, labels, _ = build_sft_token_ids_and_labels(
        tokenizer=CharTokenizer(),
        messages=messages,
        max_length=48,
        ignore_index=-100,
        truncate_from="left",
        use_chat_template=False,
    )

    supervised_text = "".join(chr(label) for label in labels[1:] if label != -100)

    assert len(input_ids) == 48
    assert len(labels) == 48
    assert supervised_text
    assert set(supervised_text) <= {"a", "<", "|", "i", "m", "_", "e", "n", "d", ">"}
    assert "a" * 16 in supervised_text


def test_build_sft_labels_falls_back_when_tokenizer_template_has_no_chatml_markers():
    from sft_dataset import build_sft_token_ids_and_labels, render_chat_messages

    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "ok"},
    ]

    _, labels, rendered = build_sft_token_ids_and_labels(
        tokenizer=BadTemplateTokenizer(),
        messages=messages,
        max_length=128,
        ignore_index=-100,
        use_chat_template=True,
    )

    assert rendered == render_chat_messages(messages)
    assert "".join(chr(label) for label in labels if label != -100) == (
        "<think>\n\n</think>\n\nok<|im_end|>"
    )


def test_sft_dataset_single_line_can_build_train_and_val_splits(tmp_path):
    from sft_dataset import JsonlSFTDataset

    path = tmp_path / "one.jsonl"
    path.write_text(
        '{"conversations":[{"from":"human","value":"hi"},{"from":"gpt","value":"ok"}]}\n',
        encoding="utf-8",
    )

    train_dataset = JsonlSFTDataset(
        path=str(path),
        tokenizer=CharTokenizer(),
        max_length=128,
        split="train",
        use_chat_template=False,
    )
    val_dataset = JsonlSFTDataset(
        path=str(path),
        tokenizer=CharTokenizer(),
        max_length=128,
        split="val",
        use_chat_template=False,
    )

    assert len(train_dataset) == 1
    assert len(val_dataset) == 1


def test_sft_dataset_source_does_not_require_torch_at_import_time():
    """本地测试环境没有 torch，sft_dataset 的纯函数仍应可导入。"""
    import sft_dataset

    assert callable(sft_dataset.render_chat_messages)
    assert callable(sft_dataset.build_sft_token_ids_and_labels)


def test_train_sft_entrypoint_exposes_pretrained_checkpoint_loading():
    source_path = __import__("pathlib").Path("train_sft.py")

    assert source_path.exists()
    source = source_path.read_text(encoding="utf-8")

    assert "JsonlSFTDataset" in source
    assert "pretrained_model_path" in source
    assert "_load_pretrained_weights" in source
    assert "config_from_checkpoint" in source
    assert "--pretrained-model-path" in source
    assert "checkpoints_sft" in source


def test_train_sft_default_context_matches_sylva_sft_recommendation():
    source = __import__("pathlib").Path("train_sft.py").read_text(encoding="utf-8")

    assert '"max_seq_len": 768' in source
    assert 'json_data_path: str = "sft_t2t_mini.jsonl"' in source
