"""Sylva-style 模型的监督微调 SFT 入口。

设计目标：
    1. 复用 trainer.py 中已经跑通的优化器、AMP、scheduler、日志和 checkpoint；
    2. 使用 sft_t2t_mini.jsonl 的 conversations 格式；
    3. 加载预训练 checkpoint 后，只对 assistant 回复 token 计算 loss。
"""

import argparse
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import torch
from torch.utils.data import DataLoader

from sft_dataset import JsonlSFTDataset
from slm import LMConfig, LMModel, clean_state_dict
from trainer import (
    Trainer,
    TrainingConfig,
    _load_checkpoint_file,
    seed_worker,
    setup_torch_backend,
)


def default_sft_model_config() -> Dict[str, Any]:
    """SFT 默认模型结构；checkpoint 中有结构配置时会优先继承 checkpoint。"""
    return {
        "num_layers": 8,
        "hidden_size": 768,
        "num_heads": 8,
        "num_kv_heads": 4,
        "dropout": 0.0,
        "max_seq_len": 768,
        "rms_norm_eps": 1e-6,
        "ignore_index": -100,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": True,
        "use_cache": True,
        "use_gradient_checkpointing": False,
    }


def _extract_resolved_lm_config(checkpoint: Any) -> Optional[Dict[str, Any]]:
    """从完整 checkpoint 中取出 trainer 保存的 resolved_lm_config。"""
    if not isinstance(checkpoint, dict):
        return None

    saved_config = checkpoint.get("config")
    if not isinstance(saved_config, dict):
        return None

    resolved_lm_config = saved_config.get("resolved_lm_config")
    if not isinstance(resolved_lm_config, dict):
        return None

    return dict(resolved_lm_config)


@dataclass
class SFTTrainingConfig(TrainingConfig):
    """SFT 专用训练配置。"""

    json_data_path: str = "sft_t2t_mini.jsonl"
    model_config: Dict[str, Any] = field(default_factory=default_sft_model_config)

    # SFT 通常使用比预训练更小的学习率。
    batch_size: int = 16
    num_epochs: int = 2
    learning_rate: float = 2e-5
    min_learning_rate: float = 2e-6
    warmup_ratio: float = 0.03
    gradient_accumulation_steps: int = 8
    weight_decay: float = 0.01

    # checkpoint / log
    checkpoint_dir: str = "checkpoints_sft"
    log_dir: str = "logs_sft"
    log_interval: int = 20
    val_batches: Optional[int] = 200

    # SFT behavior
    pretrained_model_path: Optional[str] = None
    strict_pretrained_load: bool = True
    config_from_checkpoint: bool = True
    train_on_assistant_only: bool = True
    truncate_from: str = "left"
    use_chat_template: bool = True
    model_config_overrides: Dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        info = "\n" + "=" * 80 + "\n"
        info += "Training Configuration: SFT + Sylva Tokenizer\n"
        info += "=" * 80 + "\n"

        for key, value in self.__dict__.items():
            info += f"  {key}: {value}\n"

        info += f"  effective_batch_size: {self.effective_batch_size}\n"
        info += "=" * 80 + "\n"

        return info


class SFTTrainer(Trainer):
    """在现有 Trainer 基础上替换数据集，并支持加载预训练权重。"""

    def __init__(self, config: SFTTrainingConfig):
        self._pretrained_checkpoint_cache = None
        self._pretrained_checkpoint_loaded = False
        super().__init__(config)

    @property
    def config(self) -> SFTTrainingConfig:
        return self.__dict__["config"]

    @config.setter
    def config(self, value: SFTTrainingConfig) -> None:
        self.__dict__["config"] = value

    def _load_pretrained_checkpoint(self):
        """懒加载预训练 checkpoint，供结构继承和权重加载复用。"""
        if not self.config.pretrained_model_path:
            return None

        if self._pretrained_checkpoint_loaded:
            return self._pretrained_checkpoint_cache

        if not os.path.exists(self.config.pretrained_model_path):
            raise FileNotFoundError(
                f"Pretrained model file not found: {self.config.pretrained_model_path}"
            )

        print(f"Loading pretrained checkpoint metadata: {self.config.pretrained_model_path}")
        self._pretrained_checkpoint_cache = _load_checkpoint_file(
            self.config.pretrained_model_path,
            torch.device("cpu"),
        )
        self._pretrained_checkpoint_loaded = True

        return self._pretrained_checkpoint_cache

    def _resume_checkpoint_path(self) -> Optional[str]:
        """返回当前 SFT 实验可用的 latest checkpoint 路径。"""
        latest_checkpoint = os.path.join(
            self.config.checkpoint_dir,
            "latest_checkpoint.pt",
        )

        if self.config.resume and os.path.exists(latest_checkpoint):
            return latest_checkpoint

        return None

    def _load_resume_checkpoint_for_config(self):
        """resume 时优先用 SFT latest checkpoint 里的结构配置初始化模型。"""
        latest_checkpoint = self._resume_checkpoint_path()
        if latest_checkpoint is None:
            return None

        print(f"Loading resume checkpoint metadata: {latest_checkpoint}")
        return _load_checkpoint_file(latest_checkpoint, torch.device("cpu"))

    def _init_lm_config(self) -> LMConfig:
        """
        解析 LMConfig。

        如果完整预训练 checkpoint 中带 resolved_lm_config，则继承层数、hidden size、
        head 数等结构参数；SFT 的 max_seq_len 默认仍使用 768。
        """
        model_config = dict(self.config.model_config)
        config_checkpoint = self._load_resume_checkpoint_for_config()

        if config_checkpoint is None and self.config.config_from_checkpoint:
            config_checkpoint = self._load_pretrained_checkpoint()

        checkpoint_config = None
        if self.config.config_from_checkpoint and config_checkpoint is not None:
            checkpoint_config = _extract_resolved_lm_config(config_checkpoint)

        if checkpoint_config is not None:
            sft_max_seq_len = int(model_config.get("max_seq_len", 768))
            model_config = dict(checkpoint_config)
            model_config["max_seq_len"] = sft_max_seq_len
            model_config.update(self.config.model_config_overrides)
            print("Loaded LM architecture from checkpoint config.")
        else:
            if config_checkpoint is not None:
                print(
                    "Warning: pretrained checkpoint has no resolved_lm_config; "
                    "using CLI/default LMConfig. For pure best_model.pt, pass the "
                    "exact pretraining --layers, --hidden-size, --heads, and --kv-heads."
                )
            model_config.update(self.config.model_config_overrides)

        if "max_len" in model_config:
            raise ValueError("Please use 'max_seq_len' instead of old field 'max_len'.")

        model_config["vocab_size"] = self.tokenizer.n_vocab

        valid_keys = set(LMConfig.__dataclass_fields__.keys())
        unknown_keys = set(model_config.keys()) - valid_keys
        if unknown_keys:
            raise ValueError(f"Unknown LMConfig keys: {sorted(unknown_keys)}")

        lmconfig = LMConfig(**model_config)

        print("\nResolved SFT LMConfig:")
        print(lmconfig)

        return lmconfig

    def _init_model(self) -> LMModel:
        """创建模型并加载预训练权重。"""
        model = LMModel(self.lmconfig)

        total_params = model.get_num_params()
        non_embedding_params = model.get_num_params(non_embedding=True)

        print(f"Model parameters: {total_params / 1e6:.2f}M")
        print(f"Non-embedding parameters: {non_embedding_params / 1e6:.2f}M")

        resume_checkpoint = self._resume_checkpoint_path()

        if resume_checkpoint is not None:
            print(f"Resume checkpoint found; skip pretrained weight loading: {resume_checkpoint}")
        elif self.config.pretrained_model_path:
            self._load_pretrained_weights(model)
        elif not self.config.resume:
            print("Warning: --pretrained-model-path was not set; SFT will start from random weights.")

        model.to(self.device)

        return model

    def _load_pretrained_weights(self, model: LMModel) -> None:
        """把预训练权重加载到 SFT 模型。"""
        checkpoint = self._load_pretrained_checkpoint()
        if checkpoint is None:
            return

        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint

        if not isinstance(state_dict, dict):
            raise ValueError(
                f"Unsupported pretrained checkpoint format: {self.config.pretrained_model_path}"
            )

        incompatible = model.load_state_dict(
            clean_state_dict(state_dict),
            strict=self.config.strict_pretrained_load,
        )

        print(f"Loaded pretrained weights from: {self.config.pretrained_model_path}")

        if not self.config.strict_pretrained_load:
            missing = list(incompatible.missing_keys)
            unexpected = list(incompatible.unexpected_keys)
            print(f"Missing keys: {missing}")
            print(f"Unexpected keys: {unexpected}")

    def _init_dataloaders(self) -> Tuple[DataLoader, DataLoader]:
        """创建 SFT 训练集和验证集 DataLoader。"""
        print(f"Loading SFT JSONL dataset: {self.config.json_data_path}")

        train_dataset = JsonlSFTDataset(
            path=self.config.json_data_path,
            tokenizer=self.tokenizer,
            max_length=self.lmconfig.max_seq_len,
            split="train",
            train_split=self.config.train_split,
            seed=self.config.seed,
            max_lines=self.config.max_lines,
            train_on_assistant_only=self.config.train_on_assistant_only,
            truncate_from=self.config.truncate_from,
            use_chat_template=self.config.use_chat_template,
            ignore_index=self.ignore_index,
            tokenizer_cache_size=self.config.tokenizer_cache_size,
        )

        val_dataset = JsonlSFTDataset(
            path=self.config.json_data_path,
            tokenizer=self.tokenizer,
            max_length=self.lmconfig.max_seq_len,
            split="val",
            train_split=self.config.train_split,
            seed=self.config.seed,
            max_lines=self.config.max_lines,
            train_on_assistant_only=self.config.train_on_assistant_only,
            truncate_from=self.config.truncate_from,
            use_chat_template=self.config.use_chat_template,
            ignore_index=self.ignore_index,
            tokenizer_cache_size=self.config.tokenizer_cache_size,
        )

        print(f"Training samples: {len(train_dataset):,}")
        print(f"Validation samples: {len(val_dataset):,}")

        generator = torch.Generator()
        generator.manual_seed(self.config.seed)

        train_loader_kwargs = {
            "dataset": train_dataset,
            "batch_size": self.config.batch_size,
            "shuffle": True,
            "num_workers": self.config.num_workers,
            "pin_memory": self.device.type == "cuda",
            "drop_last": False,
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

        if self.config.num_workers > 0:
            train_loader_kwargs["persistent_workers"] = True
            train_loader_kwargs["prefetch_factor"] = self.config.prefetch_factor
            val_loader_kwargs["persistent_workers"] = True
            val_loader_kwargs["prefetch_factor"] = self.config.prefetch_factor

        return DataLoader(**train_loader_kwargs), DataLoader(**val_loader_kwargs)

    def _compute_loss(self, batch: Tuple[torch.Tensor, torch.Tensor]) -> Tuple[torch.Tensor, int]:
        """计算 SFT loss，并拒绝没有任何 assistant 目标的 batch。"""
        input_ids, labels = self._move_batch_to_device(batch)
        num_tokens = int((labels[:, 1:] != self.ignore_index).sum().item())

        if num_tokens <= 0:
            raise RuntimeError(
                "SFT batch has no supervised assistant tokens. "
                "Check chat template rendering, truncate_from, and max_seq_len."
            )

        outputs = self.model(
            input_ids=input_ids,
            labels=labels,
            use_cache=False,
        )

        loss = outputs.loss
        if loss is None:
            raise RuntimeError("Model did not return a training loss.")

        if not torch.isfinite(loss.detach()):
            raise FloatingPointError(
                f"Non-finite SFT loss detected: {float(loss.detach().cpu().item())}. "
                "Try lowering --lr, checking data quality, or reducing --batch-size."
            )

        return loss, num_tokens

    def train_epoch(self, epoch: int) -> float:
        """
        训练一个 SFT epoch，按 assistant 目标 token 数做梯度累积归一化。

        普通 Trainer 会对每个 micro-batch 的平均 loss 等权累积；SFT 样本的
        assistant token 数差异很大，等权 micro-batch 会让短回答 batch 权重偏大。
        这里把一个梯度累积窗口内的 loss 还原为 token 加权平均：
            sum(loss_i * target_tokens_i) / sum(target_tokens_i)
        """
        self.model.train()

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        total_loss = 0.0
        total_tokens = 0
        start_time = time.time()

        self.optimizer.zero_grad(set_to_none=True)

        num_batches = len(self.train_loader)
        batch_iter = iter(self.train_loader)
        batch_idx = 0

        while batch_idx < num_batches:
            window_batches = []
            window_token_counts = []

            for _ in range(self.accumulation_steps):
                if batch_idx >= num_batches:
                    break

                batch = next(batch_iter)
                labels = batch[1]
                num_tokens = int((labels[:, 1:] != self.ignore_index).sum().item())

                if num_tokens <= 0:
                    raise RuntimeError(
                        "SFT batch has no supervised assistant tokens before forward. "
                        "Check chat template rendering, truncate_from, and max_seq_len."
                    )

                window_batches.append((batch_idx, batch))
                window_token_counts.append(num_tokens)
                batch_idx += 1

            window_tokens = sum(window_token_counts)
            if window_tokens <= 0:
                raise RuntimeError("SFT accumulation window has no supervised assistant tokens.")

            last_loss_value = 0.0
            last_num_tokens = 0

            for (current_batch_idx, batch), expected_tokens in zip(window_batches, window_token_counts):
                with self._autocast_context():
                    loss, num_tokens = self._compute_loss(batch)

                    if num_tokens != expected_tokens:
                        raise RuntimeError(
                            "SFT target token count changed after moving batch to device."
                        )

                    token_weight = float(num_tokens) / float(window_tokens)
                    scaled_loss = loss * token_weight

                if self.scaler is not None:
                    self.scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                loss_value = float(loss.detach().item())
                last_loss_value = loss_value
                last_num_tokens = int(num_tokens)

                total_loss += loss_value * max(1, int(num_tokens))
                total_tokens += int(num_tokens)
                self.tokens_seen += int(num_tokens)

                if current_batch_idx % self.config.log_interval == 0:
                    elapsed = max(1e-6, time.time() - start_time)
                    avg_loss = total_loss / max(1, total_tokens)
                    lr = self.optimizer.param_groups[0]["lr"]
                    tokens_per_sec = total_tokens / elapsed

                    if self.device.type == "cuda":
                        gpu_mem = torch.cuda.max_memory_allocated(self.device) / 1024**3
                    else:
                        gpu_mem = 0.0

                    self.train_step_logs.append({
                        "epoch": epoch + 1,
                        "batch": current_batch_idx + 1,
                        "num_batches": num_batches,
                        "optimizer_step": self.optimizer_step,
                        "tokens_seen": self.tokens_seen,
                        "loss": loss_value,
                        "running_loss": avg_loss,
                        "learning_rate": lr,
                        "tokens_per_sec": tokens_per_sec,
                        "grad_norm": None,
                        "gpu_memory_gb": gpu_mem,
                        "elapsed_sec": elapsed,
                        "target_tokens": int(num_tokens),
                        "window_target_tokens": int(window_tokens),
                    })

                    print(
                        f"SFT Epoch {epoch + 1} | "
                        f"Batch {current_batch_idx + 1}/{num_batches} | "
                        f"Loss: {loss_value:.4f} | "
                        f"AvgLoss: {avg_loss:.4f} | "
                        f"LR: {lr:.6e} | "
                        f"TargetTok: {num_tokens:,}/{window_tokens:,} | "
                        f"Tok/s: {tokens_per_sec:,.0f} | "
                        f"GPU: {gpu_mem:.2f}GB | "
                        f"Time: {elapsed:.1f}s"
                    )

            grad_norm = self._optimizer_step_once()
            grad_norm_value = float(grad_norm.detach().cpu().item())

            if self.train_step_logs:
                self.train_step_logs[-1]["grad_norm"] = grad_norm_value

            if self.device.type == "cuda":
                gpu_mem = torch.cuda.max_memory_allocated(self.device) / 1024**3
            else:
                gpu_mem = 0.0

            elapsed = max(1e-6, time.time() - start_time)
            avg_loss = total_loss / max(1, total_tokens)

            print(
                f"SFT Epoch {epoch + 1} | "
                f"Step {self.optimizer_step} | "
                f"LastLoss: {last_loss_value:.4f} | "
                f"AvgLoss: {avg_loss:.4f} | "
                f"LR: {self.optimizer.param_groups[0]['lr']:.6e} | "
                f"GradNorm: {grad_norm_value:.3f} | "
                f"LastTargetTok: {last_num_tokens:,} | "
                f"GPU: {gpu_mem:.2f}GB | "
                f"Time: {elapsed:.1f}s"
            )

        avg_loss = total_loss / max(1, total_tokens)
        self.train_losses.append(avg_loss)

        return avg_loss

    def train(self) -> None:
        """执行完整 SFT 训练循环。"""
        print("=" * 80)
        print("Starting supervised fine-tuning with Sylva tokenizer")
        print("=" * 80)

        start_epoch = 0
        best_val_loss = float("inf")

        latest_checkpoint = self._resume_checkpoint_path()

        if latest_checkpoint is not None:
            start_epoch = self.load_checkpoint(latest_checkpoint)

            if self.val_losses:
                best_val_loss = min(self.val_losses)

        for epoch in range(start_epoch, self.config.num_epochs):
            print(f"\n{'=' * 80}")
            print(f"SFT Epoch {epoch + 1}/{self.config.num_epochs}")
            print(f"{'=' * 80}\n")

            train_loss = self.train_epoch(epoch)
            print(f"\nSFT Epoch {epoch + 1} Training Loss: {train_loss:.4f}")

            val_loss = self.validate()
            print(f"SFT Epoch {epoch + 1} Validation Loss: {val_loss:.4f}")

            is_best = val_loss < best_val_loss

            if is_best:
                best_val_loss = val_loss
                print(f"New best SFT model. Validation loss improved to {val_loss:.4f}")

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

        print("SFT training completed.")
        print(f"Best SFT validation loss: {best_val_loss:.4f}")
        print(f"Checkpoints saved in: {self.config.checkpoint_dir}")
        print(f"Logs saved in: {self.config.log_dir}")


def build_arg_parser() -> argparse.ArgumentParser:
    """构造 SFT 命令行参数。"""
    parser = argparse.ArgumentParser(description="Supervised fine-tune a Sylva-style model.")

    parser.add_argument("--data-path", default=None, help="SFT JSONL 数据路径，默认 sft_t2t_mini.jsonl。")
    parser.add_argument("--tokenizer-path", default=None, help="Sylva tokenizer 目录，默认 model。")
    parser.add_argument("--pretrained-model-path", default=None, help="预训练 best_model.pt / best_checkpoint.pt 路径。")

    parser.add_argument("--epochs", type=int, default=None, help="训练 epoch 数。")
    parser.add_argument("--batch-size", type=int, default=None, help="单次 micro-batch 大小。")
    parser.add_argument("--grad-accum-steps", type=int, default=None, help="梯度累积步数。")
    parser.add_argument("--lr", type=float, default=None, help="最大学习率。")
    parser.add_argument("--min-lr", type=float, default=None, help="余弦衰减后的最小学习率。")
    parser.add_argument("--warmup-ratio", type=float, default=None, help="warmup 占总 optimizer step 的比例。")
    parser.add_argument("--max-lines", type=int, default=None, help="只读取前 N 行数据，用于调试。")
    parser.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default=None, help="训练精度。")
    parser.add_argument("--num-workers", type=int, default=None, help="DataLoader worker 数。")
    parser.add_argument("--val-batches", type=int, default=None, help="验证最多跑多少个 batch。")
    parser.add_argument("--log-interval", type=int, default=None, help="每隔多少个 batch 记录一次日志。")
    parser.add_argument("--checkpoint-dir", default=None, help="SFT checkpoint 输出目录。")
    parser.add_argument("--log-dir", default=None, help="SFT 训练日志输出目录。")

    parser.add_argument("--max-seq-len", type=int, default=None, help="SFT 最大上下文长度，默认 768。")
    parser.add_argument("--layers", type=int, default=None, help="Transformer block 层数。")
    parser.add_argument("--hidden-size", type=int, default=None, help="模型隐藏维度。")
    parser.add_argument("--heads", type=int, default=None, help="Q attention head 数。")
    parser.add_argument("--kv-heads", type=int, default=None, help="K/V attention head 数。")
    parser.add_argument("--dropout", type=float, default=None, help="dropout 概率。")

    parser.add_argument("--truncate-from", choices=("left", "right"), default=None, help="超长对话从哪侧截断。")
    parser.add_argument("--train-on-all-tokens", action="store_true", help="不做 assistant-only mask，所有 token 都参与 loss。")
    parser.add_argument("--no-tokenizer-chat-template", action="store_true", help="不用 tokenizer_config chat_template，改用内置 ChatML fallback。")
    parser.add_argument("--no-config-from-checkpoint", action="store_true", help="不从完整 checkpoint 继承模型结构。")
    parser.add_argument("--no-strict-pretrained-load", action="store_true", help="加载预训练权重时 strict=False。")

    parser.add_argument("--resume", action="store_true", help="从 SFT latest_checkpoint.pt 继续训练。")
    parser.add_argument("--compile", action="store_true", help="启用 torch.compile。")
    parser.add_argument("--gradient-checkpointing", action="store_true", help="启用梯度检查点节省显存。")
    parser.add_argument("--no-amp", action="store_true", help="关闭自动混合精度。")

    return parser


def _set_model_override(config: SFTTrainingConfig, key: str, value: Any) -> None:
    """同时更新默认 model_config 和 checkpoint 结构覆盖表。"""
    config.model_config[key] = value
    config.model_config_overrides[key] = value


def apply_cli_overrides(config: SFTTrainingConfig, args: argparse.Namespace) -> SFTTrainingConfig:
    """把命令行参数覆盖到 SFTTrainingConfig。"""
    if args.data_path is not None:
        config.json_data_path = args.data_path
    if args.tokenizer_path is not None:
        config.tokenizer_path = args.tokenizer_path
    if args.pretrained_model_path is not None:
        config.pretrained_model_path = args.pretrained_model_path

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
    if args.warmup_ratio is not None:
        config.warmup_ratio = args.warmup_ratio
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

    if args.max_seq_len is not None:
        _set_model_override(config, "max_seq_len", args.max_seq_len)
    if args.layers is not None:
        _set_model_override(config, "num_layers", args.layers)
    if args.hidden_size is not None:
        _set_model_override(config, "hidden_size", args.hidden_size)
    if args.heads is not None:
        _set_model_override(config, "num_heads", args.heads)
    if args.kv_heads is not None:
        _set_model_override(config, "num_kv_heads", args.kv_heads)
    if args.dropout is not None:
        _set_model_override(config, "dropout", args.dropout)

    if args.truncate_from is not None:
        config.truncate_from = args.truncate_from
    if args.train_on_all_tokens:
        config.train_on_assistant_only = False
    if args.no_tokenizer_chat_template:
        config.use_chat_template = False
    if args.no_config_from_checkpoint:
        config.config_from_checkpoint = False
    if args.no_strict_pretrained_load:
        config.strict_pretrained_load = False

    if args.resume:
        config.resume = True
    if args.compile:
        config.use_compile = True
    if args.gradient_checkpointing:
        _set_model_override(config, "use_gradient_checkpointing", True)
    if args.no_amp:
        config.use_amp = False
        config.precision = "fp32"

    return config


def main() -> None:
    """命令行入口。"""
    setup_torch_backend()

    parser = build_arg_parser()
    args = parser.parse_args()

    config = apply_cli_overrides(SFTTrainingConfig(), args)
    print(config)

    if config.learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")
    if config.min_learning_rate <= 0:
        raise ValueError("min_learning_rate must be positive.")
    if config.min_learning_rate > config.learning_rate:
        raise ValueError("min_learning_rate must be <= learning_rate.")
    if config.truncate_from not in ("left", "right"):
        raise ValueError("truncate_from must be 'left' or 'right'.")

    trainer = SFTTrainer(config)
    trainer.train()


if __name__ == "__main__":
    main()
