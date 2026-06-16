"""Sylva 迁移后的静态与轻量单元测试。

这些测试故意不 import torch，也不跑真实训练；
当前 Mac 环境没有 CUDA 和训练依赖时，仍然可以验证关键代码结构没有退化。
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace


class FakeFastTokenizer:
    """模拟 transformers fast tokenizer，避免测试依赖真实 transformers 包。"""

    # 模拟 transformers tokenizer 常见的特殊 token id 属性。
    pad_token_id = 0
    bos_token_id = 1
    eos_token_id = 2
    unk_token_id = 3
    pad_token = "<pad>"
    bos_token = "<s>"
    eos_token = "</s>"
    unk_token = "<unk>"

    def __len__(self):
        """transformers tokenizer 通常支持 len(tokenizer)。"""
        return 6400

    @property
    def vocab_size(self):
        """有些 backend 也会暴露 vocab_size 属性。"""
        return 6400

    def encode(self, text, add_special_tokens=False):
        """模拟 encode，并确认项目代码没有让 backend 自动添加特殊 token。"""
        assert add_special_tokens is False
        return [10 + index for index, _ in enumerate(text)]

    def decode(self, ids, skip_special_tokens=False):
        """模拟 decode，支持 skip_special_tokens。"""
        special = {
            self.pad_token_id,
            self.bos_token_id,
            self.eos_token_id,
            self.unk_token_id,
        }
        if skip_special_tokens:
            ids = [idx for idx in ids if idx not in special]
        return "|".join(str(idx) for idx in ids)

    def convert_tokens_to_ids(self, token):
        """transformers 风格的 token -> id 查询接口。"""
        return {
            "<pad>": self.pad_token_id,
            "<s>": self.bos_token_id,
            "</s>": self.eos_token_id,
            "<unk>": self.unk_token_id,
        }.get(token)

    def convert_ids_to_tokens(self, idx):
        """transformers 风格的 id -> token 查询接口。"""
        return {
            self.pad_token_id: "<pad>",
            self.bos_token_id: "<s>",
            self.eos_token_id: "</s>",
            self.unk_token_id: "<unk>",
        }.get(idx, f"tok{idx}")


def test_sylva_tokenizer_uses_transformers_directory(monkeypatch, tmp_path):
    """优先使用 transformers，并且传给 from_pretrained 的应该是 tokenizer 目录。"""
    calls = []

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(path, use_fast=True, trust_remote_code=True):
            calls.append((path, use_fast, trust_remote_code))
            return FakeFastTokenizer()

    # 把假的 transformers 模块塞进 sys.modules，避免安装真实依赖。
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoTokenizer=FakeAutoTokenizer),
    )

    from tokenizer import SylvaTokenizer

    tokenizer = SylvaTokenizer(str(tmp_path))

    assert calls == [(str(tmp_path), True, True)]
    assert tokenizer.n_vocab == 6400
    assert tokenizer.pad_token_id == 0
    assert tokenizer.bos_token_id == 1
    assert tokenizer.eos_token_id == 2
    assert tokenizer.eot_token == 2
    assert tokenizer.encode("你好", add_bos=True, add_eos=True) == [1, 10, 11, 2]
    assert tokenizer.decode([1, 10, 2], skip_special_tokens=True) == "10"
    assert tokenizer.token_to_id("<s>") == 1
    assert tokenizer.id_to_token(2) == "</s>"


def test_tokenizers_fallback_reads_sylva_special_tokens(monkeypatch, tmp_path):
    """transformers 不可用时，tokenizers fallback 也必须读取 Sylva 特殊 token。"""
    tokenizer_json = tmp_path / "tokenizer.json"
    tokenizer_json.write_text("{}", encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "bos_token": "<|im_start|>",
                "eos_token": "<|im_end|>",
                "pad_token": "<|endoftext|>",
                "unk_token": "<|endoftext|>",
            }
        ),
        encoding="utf-8",
    )

    class FakeTokenizerBackend:
        """模拟 tokenizers.Tokenizer backend。"""

        def get_vocab_size(self):
            return 6400

        def token_to_id(self, token):
            return {
                "<|endoftext|>": 0,
                "<|im_start|>": 1,
                "<|im_end|>": 2,
            }.get(token)

        def id_to_token(self, idx):
            return {
                0: "<|endoftext|>",
                1: "<|im_start|>",
                2: "<|im_end|>",
            }.get(idx, f"tok{idx}")

        def encode(self, text):
            return SimpleNamespace(ids=[20 + index for index, _ in enumerate(text)])

        def decode(self, ids):
            return "|".join(str(idx) for idx in ids)

    class FakeTokenizer:
        @staticmethod
        def from_file(path):
            assert path == str(tokenizer_json)
            return FakeTokenizerBackend()

    class BrokenAutoTokenizer:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            raise ImportError("transformers unavailable")

    # 第一个 backend 故意失败，确保代码真的走 fallback。
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoTokenizer=BrokenAutoTokenizer),
    )
    monkeypatch.setitem(
        sys.modules,
        "tokenizers",
        SimpleNamespace(Tokenizer=FakeTokenizer),
    )

    from tokenizer import SylvaTokenizer

    tokenizer = SylvaTokenizer(str(tmp_path))

    assert tokenizer.n_vocab == 6400
    assert tokenizer.pad_token_id == 0
    assert tokenizer.unk_token_id == 0
    assert tokenizer.bos_token_id == 1
    assert tokenizer.eos_token_id == 2
    assert tokenizer.eot_token == 2
    assert tokenizer.encode("好", add_bos=True, add_eos=True) == [1, 20, 2]


def test_project_no_longer_references_sentencepiece_tokenizer():
    """项目代码不应再引用旧的自训练 tokenizer / SentencePiece 逻辑。"""
    forbidden = ("SentencePiece", "sentencepiece", "chinese_sp_")
    checked_files = [
        Path("slm.py"),
        Path("trainer.py"),
        Path("dataset.py"),
        Path("generate.py"),
    ]

    for path in checked_files:
        source = path.read_text(encoding="utf-8")
        for needle in forbidden:
            assert needle not in source, f"{path} still references {needle}"

    assert not Path("train_tokenizer.py").exists()
    assert not Path("generate_text.py").exists()
    assert not Path("generate_interactive.py").exists()
    assert Path("generate.py").exists()


def test_trainer_delegates_causal_shift_to_model():
    """trainer 只负责传 labels，真正的 shift 必须由模型内部统一完成。"""
    source = Path("trainer.py").read_text(encoding="utf-8")
    compute_loss = source.split("    def _compute_loss(self, batch:", 1)[1]
    compute_loss = compute_loss.split("    def _grad_accumulation_divisor", 1)[0]

    assert "labels=labels" in compute_loss
    assert "F.cross_entropy" not in compute_loss
    assert "labels[:, 1:] != self.ignore_index" in compute_loss


def test_model_loss_and_checkpointing_are_config_driven():
    """loss ignore_index 与 gradient checkpointing 都应由配置控制。"""
    slm_source = Path("slm.py").read_text(encoding="utf-8")
    trainer_source = Path("trainer.py").read_text(encoding="utf-8")

    assert "ignore_index: int = -100" in slm_source
    assert "ignore_index=self.config.ignore_index" in slm_source
    assert "use_gradient_checkpointing: bool = False" in slm_source
    assert "gradient_checkpoint(" in slm_source
    assert "current_layer: TransformerBlock = layer" in slm_source
    assert "dataset.py 中返回 shift 好的" not in slm_source

    assert "self.ignore_index = self.lmconfig.ignore_index" in trainer_source
    assert '"use_gradient_checkpointing": False' in trainer_source
    assert "LMmodel =" not in slm_source


def test_pure_best_model_checkpoint_can_infer_architecture_from_state_dict():
    """best_model.pt 只有权重时，也应能从 tensor shape 推断模型结构。"""
    slm_source = Path("slm.py").read_text(encoding="utf-8")

    assert "def _infer_config_from_state_dict(" in slm_source
    assert 'r"layers\\.(\\d+)\\."' in slm_source
    assert '"tok_embeddings.weight"' in slm_source
    assert '"layers.0.self_attn.q_norm.weight"' in slm_source
    assert '"layers.0.self_attn.k_proj.weight"' in slm_source
    assert "num_heads = hidden_size // head_dim" in slm_source
    assert "num_kv_heads = k_proj_out // head_dim" in slm_source
    assert "_infer_config_from_state_dict(checkpoint, tokenizer)" in slm_source


def test_training_logs_support_detailed_curve_plotting():
    """训练日志必须支持 5-10 epoch 下的详细曲线绘制。"""
    trainer_source = Path("trainer.py").read_text(encoding="utf-8")
    plot_source = Path("plot_training_curves.py").read_text(encoding="utf-8")

    for field in (
        "train_step_logs",
        "val_epoch_logs",
        "epoch_logs",
        "tokens_per_sec",
        "grad_norm",
        "gpu_memory_gb",
        "schema_version",
    ):
        assert field in trainer_source

    assert "num_epochs: int = 5" in trainer_source
    assert "def _grad_accumulation_divisor" in trainer_source
    assert trainer_source.index("self.accumulation_steps") < trainer_source.index("self.scheduler = self._init_scheduler()")
    assert "_plot_step_losses" in plot_source
    assert "_plot_throughput" in plot_source
    assert "_plot_grad_norm" in plot_source
    assert "_plot_gpu_memory" in plot_source
    assert "plt.show()" not in plot_source.split("if show:", 1)[0]
