"""DPO 数据处理与训练入口的轻量测试。

这些测试优先覆盖纯 Python 数据解析和源码结构，不依赖真实训练或 CUDA。
"""

from pathlib import Path


class CharTokenizer:
    """把每个字符映射成 ord，方便精确检查 label mask 的位置。"""

    pad_token_id = 0
    eos_token_id = ord(">")
    bos_token_id = None

    def encode(self, text, add_bos=False, add_eos=False):
        assert add_bos is False
        assert add_eos is False
        return [ord(ch) for ch in text]


def test_extract_preference_pair_accepts_sylva_dpo_shape():
    from dpo_dataset import extract_preference_pair_from_json_obj

    obj = {
        "chosen": [
            {"role": "user", "content": "Q"},
            {"role": "assistant", "content": "good answer"},
        ],
        "rejected": [
            {"role": "user", "content": "Q"},
            {"role": "assistant", "content": "bad answer"},
        ],
    }

    chosen, rejected = extract_preference_pair_from_json_obj(obj)

    assert chosen == [
        {"role": "user", "content": "Q"},
        {"role": "assistant", "content": "good answer"},
    ]
    assert rejected == [
        {"role": "user", "content": "Q"},
        {"role": "assistant", "content": "bad answer"},
    ]


def test_build_dpo_token_ids_masks_only_assistant_answers():
    from dpo_dataset import build_dpo_token_ids_and_labels

    chosen = [
        {"role": "user", "content": "Q"},
        {"role": "assistant", "content": "good"},
    ]
    rejected = [
        {"role": "user", "content": "Q"},
        {"role": "assistant", "content": "bad"},
    ]

    sample = build_dpo_token_ids_and_labels(
        tokenizer=CharTokenizer(),
        chosen_messages=chosen,
        rejected_messages=rejected,
        max_length=256,
        ignore_index=-100,
        use_chat_template=False,
    )

    chosen_supervised = "".join(
        chr(label)
        for label in sample["chosen_labels"]
        if label != -100
    )
    rejected_supervised = "".join(
        chr(label)
        for label in sample["rejected_labels"]
        if label != -100
    )

    assert chosen_supervised == "<think>\n\n</think>\n\ngood<|im_end|>"
    assert rejected_supervised == "<think>\n\n</think>\n\nbad<|im_end|>"
    assert len(sample["chosen_input_ids"]) == len(sample["chosen_labels"])
    assert len(sample["rejected_input_ids"]) == len(sample["rejected_labels"])


def test_extract_preference_pair_prepends_prompt_when_answers_are_separate():
    from dpo_dataset import extract_preference_pair_from_json_obj

    obj = {
        "prompt": [{"role": "user", "content": "Q"}],
        "chosen": [{"role": "assistant", "content": "good"}],
        "rejected": {"role": "assistant", "content": "bad"},
    }

    chosen, rejected = extract_preference_pair_from_json_obj(obj)

    assert chosen == [
        {"role": "user", "content": "Q"},
        {"role": "assistant", "content": "good"},
    ]
    assert rejected == [
        {"role": "user", "content": "Q"},
        {"role": "assistant", "content": "bad"},
    ]


def test_extract_preference_pair_combines_instruction_and_input_prompt():
    from dpo_dataset import extract_preference_pair_from_json_obj

    obj = {
        "instruction": "Translate the text.",
        "input": "hello",
        "chosen": "你好",
        "rejected": "再见",
    }

    chosen, rejected = extract_preference_pair_from_json_obj(obj)

    assert chosen == [
        {"role": "user", "content": "Translate the text.\nhello"},
        {"role": "assistant", "content": "你好"},
    ]
    assert rejected == [
        {"role": "user", "content": "Translate the text.\nhello"},
        {"role": "assistant", "content": "再见"},
    ]


def test_dpo_dataset_single_line_can_build_train_and_val_splits(tmp_path):
    from dpo_dataset import JsonlDPODataset

    path = tmp_path / "dpo.jsonl"
    path.write_text(
        (
            '{"chosen":[{"role":"user","content":"Q"},'
            '{"role":"assistant","content":"good"}],'
            '"rejected":[{"role":"user","content":"Q"},'
            '{"role":"assistant","content":"bad"}]}\n'
        ),
        encoding="utf-8",
    )

    train_dataset = JsonlDPODataset(
        path=str(path),
        tokenizer=CharTokenizer(),
        max_length=128,
        split="train",
        use_chat_template=False,
    )
    val_dataset = JsonlDPODataset(
        path=str(path),
        tokenizer=CharTokenizer(),
        max_length=128,
        split="val",
        use_chat_template=False,
    )

    assert len(train_dataset) == 1
    assert len(val_dataset) == 1


def test_train_dpo_entrypoint_exposes_sft_policy_and_reference_loading():
    source_path = Path("train_dpo.py")

    assert source_path.exists()
    source = source_path.read_text(encoding="utf-8")

    assert "JsonlDPODataset" in source
    assert "DPOTrainingConfig" in source
    assert "DPOTrainer" in source
    assert "pretrained_model_path" in source
    assert "reference_model" in source
    assert "requires_grad_(False)" in source
    assert "compute_dpo_loss" in source
    assert "--sft-model-path" in source
    assert "checkpoints_dpo" in source


def test_train_dpo_defaults_follow_sylva_dpo_recommendations():
    source = Path("train_dpo.py").read_text(encoding="utf-8")

    assert 'json_data_path: str = "dpo.jsonl"' in source
    assert '"max_seq_len": 1024' in source
    assert "learning_rate: float = 4e-8" in source
    assert "beta: float = 0.15" in source


def test_train_dpo_loss_uses_shifted_masked_sequence_log_probs():
    source = Path("train_dpo.py").read_text(encoding="utf-8")

    assert "def sequence_log_probs(" in source
    assert "shift_logits = logits[:, :-1, :]" in source
    assert "shift_labels = labels[:, 1:]" in source
    assert "masked_fill(~mask" in source
    assert "F.log_softmax" in source
    assert "torch.gather" in source
    assert "token_log_probs * mask" in source
    assert "F.logsigmoid(self.config.beta * logits)" in source


def test_train_dpo_gradient_accumulation_weights_loss_by_pair_count():
    source = Path("train_dpo.py").read_text(encoding="utf-8")

    assert "window_pairs" in source
    assert "pair_weight = float(num_pairs) / float(window_pairs)" in source
    assert "scaled_loss = loss * pair_weight" in source


def test_train_dpo_48g_script_uses_sft_checkpoint_and_low_lr_defaults():
    source_path = Path("train_dpo_48g.sh")

    assert source_path.exists()
    source = source_path.read_text(encoding="utf-8")

    assert "python train_dpo.py" in source
    assert "--data-path dpo.jsonl" in source
    assert "--sft-model-path checkpoints_sft/best_checkpoint.pt" in source
    assert "--max-seq-len 1024" in source
    assert "--lr 4e-8" in source
    assert "--beta 0.15" in source
