"""Sylva-style 模型的 DPO 偏好优化入口。

DPO 阶段从已经完成 SFT 的 checkpoint 继续训练：
    1. policy model 加载 SFT 权重并参与更新；
    2. reference model 加载同一份 SFT 权重、冻结参数、只做前向；
    3. 对 dpo.jsonl 中 chosen/rejected 的 assistant 回复 token 求序列 log-prob；
    4. 使用 Direct Preference Optimization 损失优化 policy。
"""

import argparse
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dpo_dataset import JsonlDPODataset
from slm import LMConfig, LMModel, clean_state_dict
from train_sft import (
    SFTTrainer,
    SFTTrainingConfig,
    _extract_resolved_lm_config,
)
from trainer import _load_checkpoint_file, seed_worker, setup_torch_backend


def default_dpo_model_config() -> Dict[str, Any]:
    """DPO 默认模型结构；checkpoint 中有结构配置时会优先继承 checkpoint。"""
    return {
        "num_layers": 8,
        "hidden_size": 768,
        "num_heads": 8,
        "num_kv_heads": 4,
        "dropout": 0.0,
        "max_seq_len": 1024,
        "rms_norm_eps": 1e-6,
        "ignore_index": -100,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": True,
        "use_cache": True,
        "use_gradient_checkpointing": False,
    }


def sequence_log_probs(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    计算每条序列在 labels 有效位置上的 log-prob 之和。

    模型 forward 返回未 shift 的 logits；这里与 LMModel 内部 CE loss 保持一致：
    logits[:, :-1] 预测 labels[:, 1:]。
    """
    if logits.ndim != 3:
        raise ValueError(f"logits must have shape [batch, seq_len, vocab], got {tuple(logits.shape)}")
    if labels.ndim != 2:
        raise ValueError(f"labels must have shape [batch, seq_len], got {tuple(labels.shape)}")
    if logits.shape[:2] != labels.shape:
        raise ValueError(
            f"logits sequence shape {tuple(logits.shape[:2])} must match "
            f"labels shape {tuple(labels.shape)}"
        )

    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    mask = shift_labels != int(ignore_index)

    safe_labels = shift_labels.masked_fill(~mask, 0)
    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_log_probs = torch.gather(
        log_probs,
        dim=-1,
        index=safe_labels.unsqueeze(-1),
    ).squeeze(-1)

    mask = mask.to(token_log_probs.dtype)
    sequence_logps = (token_log_probs * mask).sum(dim=-1)
    token_counts = mask.sum(dim=-1)

    return sequence_logps, token_counts


@dataclass
class DPOTrainingConfig(SFTTrainingConfig):
    """DPO 专用训练配置。"""

    json_data_path: str = "dpo.jsonl"
    model_config: Dict[str, Any] = field(default_factory=default_dpo_model_config)

    # Sylva DPO 推荐极低学习率，避免偏好微调破坏 SFT 后的基本能力。
    batch_size: int = 4
    num_epochs: int = 1
    learning_rate: float = 4e-8
    min_learning_rate: float = 4e-9
    warmup_ratio: float = 0.03
    gradient_accumulation_steps: int = 4
    weight_decay: float = 0.0

    # checkpoint / log
    checkpoint_dir: str = "checkpoints_dpo"
    log_dir: str = "logs_dpo"
    log_interval: int = 20
    val_batches: Optional[int] = 200

    # DPO behavior
    pretrained_model_path: Optional[str] = "checkpoints_sft/best_checkpoint.pt"
    reference_model_path: Optional[str] = None
    beta: float = 0.15
    truncate_from: str = "left"
    use_chat_template: bool = True

    def __str__(self) -> str:
        info = "\n" + "=" * 80 + "\n"
        info += "Training Configuration: DPO + Sylva Tokenizer\n"
        info += "=" * 80 + "\n"

        for key, value in self.__dict__.items():
            info += f"  {key}: {value}\n"

        info += f"  effective_batch_size: {self.effective_batch_size}\n"
        info += "=" * 80 + "\n"

        return info


class DPOTrainer(SFTTrainer):
    """在 SFTTrainer 基础上加入冻结 reference model 与 DPO loss。"""

    def __init__(self, config: DPOTrainingConfig):
        super().__init__(config)
        self.reference_model = self._init_reference_model()

    @property
    def config(self) -> DPOTrainingConfig:
        return self.__dict__["config"]

    @config.setter
    def config(self, value: DPOTrainingConfig) -> None:
        self.__dict__["config"] = value

    def _init_reference_model(self) -> LMModel:
        """创建冻结参考模型；默认使用与 policy 相同的 SFT checkpoint。"""
        checkpoint_path = self.config.reference_model_path or self.config.pretrained_model_path

        if not checkpoint_path:
            raise ValueError("DPO requires an SFT checkpoint. Pass --sft-model-path.")

        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Reference/SFT model file not found: {checkpoint_path}")

        print(f"Loading DPO reference model: {checkpoint_path}")
        reference_model = LMModel(self.lmconfig)
        checkpoint = _load_checkpoint_file(checkpoint_path, torch.device("cpu"))

        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint

        if not isinstance(state_dict, dict):
            raise ValueError(f"Unsupported reference checkpoint format: {checkpoint_path}")

        incompatible = reference_model.load_state_dict(
            clean_state_dict(state_dict),
            strict=self.config.strict_pretrained_load,
        )

        if not self.config.strict_pretrained_load:
            print(f"Reference missing keys: {list(incompatible.missing_keys)}")
            print(f"Reference unexpected keys: {list(incompatible.unexpected_keys)}")

        reference_model.to(self.device)
        reference_model.eval()
        reference_model.requires_grad_(False)

        return reference_model

    def _init_lm_config(self):
        """
        解析 LMConfig。

        DPO 默认继承 SFT checkpoint 的模型结构，但把 max_seq_len 调整为 DPO 配置。
        """
        model_config = dict(self.config.model_config)
        config_checkpoint = self._load_resume_checkpoint_for_config()

        if config_checkpoint is None and self.config.config_from_checkpoint:
            config_checkpoint = self._load_pretrained_checkpoint()

        checkpoint_config = None
        if self.config.config_from_checkpoint and config_checkpoint is not None:
            checkpoint_config = _extract_resolved_lm_config(config_checkpoint)

        if checkpoint_config is not None:
            dpo_max_seq_len = int(model_config.get("max_seq_len", 1024))
            model_config = dict(checkpoint_config)
            model_config["max_seq_len"] = dpo_max_seq_len
            model_config.update(self.config.model_config_overrides)
            print("Loaded DPO LM architecture from checkpoint config.")
        else:
            if config_checkpoint is not None:
                print(
                    "Warning: SFT checkpoint has no resolved_lm_config; using "
                    "CLI/default DPO LMConfig. For pure best_model.pt, pass the "
                    "exact --layers, --hidden-size, --heads, and --kv-heads."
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

        print("\nResolved DPO LMConfig:")
        print(lmconfig)

        return lmconfig

    def _init_dataloaders(self) -> Tuple[DataLoader, DataLoader]:
        """创建 DPO 训练集和验证集 DataLoader。"""
        print(f"Loading DPO JSONL dataset: {self.config.json_data_path}")

        train_dataset = JsonlDPODataset(
            path=self.config.json_data_path,
            tokenizer=self.tokenizer,
            max_length=self.lmconfig.max_seq_len,
            split="train",
            train_split=self.config.train_split,
            seed=self.config.seed,
            max_lines=self.config.max_lines,
            truncate_from=self.config.truncate_from,
            use_chat_template=self.config.use_chat_template,
            ignore_index=self.ignore_index,
            tokenizer_cache_size=self.config.tokenizer_cache_size,
        )

        val_dataset = JsonlDPODataset(
            path=self.config.json_data_path,
            tokenizer=self.tokenizer,
            max_length=self.lmconfig.max_seq_len,
            split="val",
            train_split=self.config.train_split,
            seed=self.config.seed,
            max_lines=self.config.max_lines,
            truncate_from=self.config.truncate_from,
            use_chat_template=self.config.use_chat_template,
            ignore_index=self.ignore_index,
            tokenizer_cache_size=self.config.tokenizer_cache_size,
        )

        print(f"Training pairs: {len(train_dataset):,}")
        print(f"Validation pairs: {len(val_dataset):,}")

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

    def _move_batch_to_device(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """把 DPO batch 中的四个 tensor 移动到训练设备。"""
        return {
            key: value.to(self.device, dtype=torch.long, non_blocking=True)
            for key, value in batch.items()
        }

    def _model_sequence_logps(
        self,
        model: LMModel,
        batch: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """一次前向拼接 chosen/rejected，提高 GPU 利用率并对齐上游 Sylva 实现。"""
        input_ids = torch.cat(
            [batch["chosen_input_ids"], batch["rejected_input_ids"]],
            dim=0,
        )
        labels = torch.cat(
            [batch["chosen_labels"], batch["rejected_labels"]],
            dim=0,
        )

        outputs = model(
            input_ids=input_ids,
            labels=None,
            use_cache=False,
        )

        sequence_logps, token_counts = sequence_log_probs(
            logits=outputs.logits,
            labels=labels,
            ignore_index=self.ignore_index,
        )

        chosen_logps, rejected_logps = sequence_logps.chunk(2, dim=0)
        chosen_tokens, rejected_tokens = token_counts.chunk(2, dim=0)

        if torch.any(chosen_tokens <= 0) or torch.any(rejected_tokens <= 0):
            raise RuntimeError(
                "DPO batch contains a pair without supervised assistant tokens. "
                "Check dpo.jsonl, chat template rendering, truncate_from, and max_seq_len."
            )

        return chosen_logps, rejected_logps, chosen_tokens, rejected_tokens

    def compute_dpo_loss(
        self,
        batch: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, int, Dict[str, float]]:
        """计算 DPO loss、有效 token 数和日志指标。"""
        batch = self._move_batch_to_device(batch)

        policy_chosen_logps, policy_rejected_logps, chosen_tokens, rejected_tokens = (
            self._model_sequence_logps(self.model, batch)
        )

        with torch.no_grad():
            reference_chosen_logps, reference_rejected_logps, _, _ = (
                self._model_sequence_logps(self.reference_model, batch)
            )

        pi_logratios = policy_chosen_logps - policy_rejected_logps
        ref_logratios = reference_chosen_logps - reference_rejected_logps
        logits = pi_logratios - ref_logratios
        losses = -F.logsigmoid(self.config.beta * logits)
        loss = losses.mean()

        if not torch.isfinite(loss.detach()):
            raise FloatingPointError(
                f"Non-finite DPO loss detected: {float(loss.detach().cpu().item())}. "
                "Try lowering --lr, checking preference pairs, or reducing --batch-size."
            )

        chosen_rewards = self.config.beta * (
            policy_chosen_logps - reference_chosen_logps
        ).detach()
        rejected_rewards = self.config.beta * (
            policy_rejected_logps - reference_rejected_logps
        ).detach()
        reward_margin = chosen_rewards - rejected_rewards
        reward_accuracy = (chosen_rewards > rejected_rewards).float()

        total_tokens = int((chosen_tokens + rejected_tokens).sum().detach().cpu().item())
        metrics = {
            "num_pairs": float(policy_chosen_logps.numel()),
            "target_tokens": float(total_tokens),
            "chosen_reward": float(chosen_rewards.mean().detach().cpu().item()),
            "rejected_reward": float(rejected_rewards.mean().detach().cpu().item()),
            "reward_margin": float(reward_margin.mean().detach().cpu().item()),
            "reward_accuracy": float(reward_accuracy.mean().detach().cpu().item()),
            "policy_chosen_logps": float(policy_chosen_logps.mean().detach().cpu().item()),
            "policy_rejected_logps": float(policy_rejected_logps.mean().detach().cpu().item()),
            "reference_chosen_logps": float(reference_chosen_logps.mean().detach().cpu().item()),
            "reference_rejected_logps": float(reference_rejected_logps.mean().detach().cpu().item()),
        }

        return loss, total_tokens, metrics

    def _compute_loss(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, int]:
        """兼容 Trainer.validate 的基础接口。"""
        loss, num_tokens, _ = self.compute_dpo_loss(batch)
        return loss, num_tokens

    def train_epoch(self, epoch: int) -> float:
        """训练一个 DPO epoch，按偏好对数量统计平均 loss。"""
        self.model.train()
        self.reference_model.eval()

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        total_loss = 0.0
        total_pairs = 0.0
        total_tokens = 0
        total_reward_accuracy = 0.0
        total_reward_margin = 0.0
        start_time = time.time()

        self.optimizer.zero_grad(set_to_none=True)

        num_batches = len(self.train_loader)
        batch_iter = iter(self.train_loader)
        batch_idx = 0

        while batch_idx < num_batches:
            window_batches = []
            window_pair_counts = []

            for _ in range(self.accumulation_steps):
                if batch_idx >= num_batches:
                    break

                batch = next(batch_iter)
                num_pairs = int(batch["chosen_input_ids"].size(0))

                if num_pairs <= 0:
                    raise RuntimeError("DPO micro-batch has no preference pairs.")

                window_batches.append((batch_idx, batch))
                window_pair_counts.append(num_pairs)
                batch_idx += 1

            window_pairs = sum(window_pair_counts)
            if window_pairs <= 0:
                raise RuntimeError("DPO accumulation window has no preference pairs.")

            for (current_batch_idx, batch), expected_pairs in zip(window_batches, window_pair_counts):
                with self._autocast_context():
                    loss, num_tokens, metrics = self.compute_dpo_loss(batch)
                    num_pairs = int(metrics["num_pairs"])

                    if num_pairs != expected_pairs:
                        raise RuntimeError(
                            "DPO pair count changed after moving batch to device."
                        )

                    pair_weight = float(num_pairs) / float(window_pairs)
                    scaled_loss = loss * pair_weight

                if self.scaler is not None:
                    self.scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                loss_value = float(loss.detach().item())

                total_loss += loss_value * num_pairs
                total_pairs += float(num_pairs)
                total_tokens += int(num_tokens)
                total_reward_accuracy += metrics["reward_accuracy"] * num_pairs
                total_reward_margin += metrics["reward_margin"] * num_pairs
                self.tokens_seen += int(num_tokens)

                if current_batch_idx % self.config.log_interval == 0:
                    elapsed = max(1e-6, time.time() - start_time)
                    avg_loss = total_loss / max(1.0, total_pairs)
                    avg_acc = total_reward_accuracy / max(1.0, total_pairs)
                    avg_margin = total_reward_margin / max(1.0, total_pairs)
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
                        "pairs": int(num_pairs),
                        "window_pairs": int(window_pairs),
                        "reward_accuracy": metrics["reward_accuracy"],
                        "running_reward_accuracy": avg_acc,
                        "reward_margin": metrics["reward_margin"],
                        "running_reward_margin": avg_margin,
                        "chosen_reward": metrics["chosen_reward"],
                        "rejected_reward": metrics["rejected_reward"],
                        "policy_chosen_logps": metrics["policy_chosen_logps"],
                        "policy_rejected_logps": metrics["policy_rejected_logps"],
                        "reference_chosen_logps": metrics["reference_chosen_logps"],
                        "reference_rejected_logps": metrics["reference_rejected_logps"],
                    })

                    print(
                        f"DPO Epoch {epoch + 1} | "
                        f"Batch {current_batch_idx + 1}/{num_batches} | "
                        f"Loss: {loss_value:.4f} | "
                        f"AvgLoss: {avg_loss:.4f} | "
                        f"RewardAcc: {metrics['reward_accuracy']:.3f}/{avg_acc:.3f} | "
                        f"Margin: {metrics['reward_margin']:.4f}/{avg_margin:.4f} | "
                        f"LR: {lr:.6e} | "
                        f"Pairs: {num_pairs:,}/{window_pairs:,} | "
                        f"TargetTok: {num_tokens:,} | "
                        f"Tok/s: {tokens_per_sec:,.0f} | "
                        f"GPU: {gpu_mem:.2f}GB | "
                        f"Time: {elapsed:.1f}s"
                    )

            grad_norm = self._optimizer_step_once()
            grad_norm_value = float(grad_norm.detach().cpu().item())

            if self.train_step_logs:
                self.train_step_logs[-1]["grad_norm"] = grad_norm_value

            print(
                f"DPO Epoch {epoch + 1} | "
                f"Step {self.optimizer_step} | "
                f"AvgLoss: {total_loss / max(1.0, total_pairs):.4f} | "
                f"LR: {self.optimizer.param_groups[0]['lr']:.6e} | "
                f"GradNorm: {grad_norm_value:.3f} | "
                f"WindowPairs: {window_pairs:,} | "
                f"Time: {time.time() - start_time:.1f}s"
            )

        avg_loss = total_loss / max(1.0, total_pairs)
        self.train_losses.append(avg_loss)

        return avg_loss

    @torch.no_grad()
    def validate(self) -> float:
        """在验证集上计算按偏好对加权的 DPO loss。"""
        self.model.eval()
        self.reference_model.eval()

        total_loss = 0.0
        total_pairs = 0.0
        total_tokens = 0
        total_reward_accuracy = 0.0
        total_reward_margin = 0.0
        num_batches = 0

        for batch_idx, batch in enumerate(self.val_loader):
            if self.config.val_batches is not None and batch_idx >= self.config.val_batches:
                break

            with self._autocast_context():
                loss, num_tokens, metrics = self.compute_dpo_loss(batch)

            num_pairs = max(1.0, metrics["num_pairs"])
            total_loss += float(loss.detach().item()) * num_pairs
            total_pairs += num_pairs
            total_tokens += int(num_tokens)
            total_reward_accuracy += metrics["reward_accuracy"] * num_pairs
            total_reward_margin += metrics["reward_margin"] * num_pairs
            num_batches += 1

        avg_loss = total_loss / max(1.0, total_pairs)
        avg_reward_accuracy = total_reward_accuracy / max(1.0, total_pairs)
        avg_reward_margin = total_reward_margin / max(1.0, total_pairs)

        self.val_losses.append(avg_loss)
        self.val_epoch_logs.append({
            "epoch": len(self.val_losses),
            "loss": avg_loss,
            "tokens": total_tokens,
            "pairs": total_pairs,
            "batches": num_batches,
            "reward_accuracy": avg_reward_accuracy,
            "reward_margin": avg_reward_margin,
        })

        print(
            f"DPO validation | "
            f"Loss: {avg_loss:.4f} | "
            f"RewardAcc: {avg_reward_accuracy:.3f} | "
            f"Margin: {avg_reward_margin:.4f} | "
            f"Pairs: {int(total_pairs):,} | "
            f"TargetTok: {total_tokens:,}"
        )

        return avg_loss

    def train(self) -> None:
        """执行完整 DPO 训练循环。"""
        print("=" * 80)
        print("Starting DPO preference optimization with Sylva tokenizer")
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
            print(f"DPO Epoch {epoch + 1}/{self.config.num_epochs}")
            print(f"{'=' * 80}\n")

            train_loss = self.train_epoch(epoch)
            print(f"\nDPO Epoch {epoch + 1} Training Loss: {train_loss:.4f}")

            val_loss = self.validate()
            print(f"DPO Epoch {epoch + 1} Validation Loss: {val_loss:.4f}")

            is_best = val_loss < best_val_loss

            if is_best:
                best_val_loss = val_loss
                print(f"New best DPO model. Validation loss improved to {val_loss:.4f}")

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

        print("DPO training completed.")
        print(f"Best DPO validation loss: {best_val_loss:.4f}")
        print(f"Checkpoints saved in: {self.config.checkpoint_dir}")
        print(f"Logs saved in: {self.config.log_dir}")


def build_arg_parser() -> argparse.ArgumentParser:
    """构造 DPO 命令行参数。"""
    parser = argparse.ArgumentParser(description="Run DPO for a Sylva-style SFT model.")

    parser.add_argument("--data-path", default=None, help="DPO JSONL 数据路径，默认 dpo.jsonl。")
    parser.add_argument("--tokenizer-path", default=None, help="Sylva tokenizer 目录，默认 model。")
    parser.add_argument("--sft-model-path", default=None, help="SFT best_model.pt / best_checkpoint.pt 路径。")
    parser.add_argument("--pretrained-model-path", dest="sft_model_path", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--reference-model-path", default=None, help="可选 reference checkpoint；默认等于 SFT 权重。")

    parser.add_argument("--epochs", type=int, default=None, help="训练 epoch 数。")
    parser.add_argument("--batch-size", type=int, default=None, help="单次 micro-batch 偏好对数量。")
    parser.add_argument("--grad-accum-steps", type=int, default=None, help="梯度累积步数。")
    parser.add_argument("--lr", type=float, default=None, help="最大学习率。")
    parser.add_argument("--min-lr", type=float, default=None, help="余弦衰减后的最小学习率。")
    parser.add_argument("--warmup-ratio", type=float, default=None, help="warmup 占总 optimizer step 的比例。")
    parser.add_argument("--beta", type=float, default=None, help="DPO beta，控制偏离 reference 的强度。")
    parser.add_argument("--max-lines", type=int, default=None, help="只读取前 N 行数据，用于调试。")
    parser.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default=None, help="训练精度。")
    parser.add_argument("--num-workers", type=int, default=None, help="DataLoader worker 数。")
    parser.add_argument("--val-batches", type=int, default=None, help="验证最多跑多少个 batch。")
    parser.add_argument("--log-interval", type=int, default=None, help="每隔多少个 batch 记录一次日志。")
    parser.add_argument("--checkpoint-dir", default=None, help="DPO checkpoint 输出目录。")
    parser.add_argument("--log-dir", default=None, help="DPO 训练日志输出目录。")

    parser.add_argument("--max-seq-len", type=int, default=None, help="DPO 最大上下文长度，默认 1024。")
    parser.add_argument("--layers", type=int, default=None, help="Transformer block 层数。")
    parser.add_argument("--hidden-size", type=int, default=None, help="模型隐藏维度。")
    parser.add_argument("--heads", type=int, default=None, help="Q attention head 数。")
    parser.add_argument("--kv-heads", type=int, default=None, help="K/V attention head 数。")
    parser.add_argument("--dropout", type=float, default=None, help="dropout 概率。")

    parser.add_argument("--truncate-from", choices=("left", "right"), default=None, help="超长样本从哪侧截断。")
    parser.add_argument("--no-tokenizer-chat-template", action="store_true", help="不用 tokenizer_config chat_template，改用内置 ChatML fallback。")
    parser.add_argument("--no-config-from-checkpoint", action="store_true", help="不从完整 SFT checkpoint 继承模型结构。")
    parser.add_argument("--no-strict-pretrained-load", action="store_true", help="加载 SFT/reference 权重时 strict=False。")

    parser.add_argument("--resume", action="store_true", help="从 DPO latest_checkpoint.pt 继续训练。")
    parser.add_argument("--compile", action="store_true", help="启用 torch.compile。")
    parser.add_argument("--gradient-checkpointing", action="store_true", help="启用梯度检查点节省显存。")
    parser.add_argument("--no-amp", action="store_true", help="关闭自动混合精度。")

    return parser


def _set_model_override(config: DPOTrainingConfig, key: str, value: Any) -> None:
    """同时更新默认 model_config 和 checkpoint 结构覆盖表。"""
    config.model_config[key] = value
    config.model_config_overrides[key] = value


def apply_cli_overrides(config: DPOTrainingConfig, args: argparse.Namespace) -> DPOTrainingConfig:
    """把命令行参数覆盖到 DPOTrainingConfig。"""
    if args.data_path is not None:
        config.json_data_path = args.data_path
    if args.tokenizer_path is not None:
        config.tokenizer_path = args.tokenizer_path
    if args.sft_model_path is not None:
        config.pretrained_model_path = args.sft_model_path
    if args.reference_model_path is not None:
        config.reference_model_path = args.reference_model_path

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
    if args.beta is not None:
        config.beta = args.beta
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

    config = apply_cli_overrides(DPOTrainingConfig(), args)
    print(config)

    if not config.pretrained_model_path:
        raise ValueError("DPO requires an SFT checkpoint. Pass --sft-model-path.")
    if config.learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")
    if config.min_learning_rate <= 0:
        raise ValueError("min_learning_rate must be positive.")
    if config.min_learning_rate > config.learning_rate:
        raise ValueError("min_learning_rate must be <= learning_rate.")
    if config.beta <= 0:
        raise ValueError("beta must be positive.")
    if config.truncate_from not in ("left", "right"):
        raise ValueError("truncate_from must be 'left' or 'right'.")

    trainer = DPOTrainer(config)
    trainer.train()


if __name__ == "__main__":
    main()
