"""训练曲线绘制工具。

trainer.py 每个 epoch 会把日志写到：
    logs_sylva/training_logs.json

本脚本读取该 JSON，并绘制：
    1. batch/step 级训练 loss；
    2. epoch 级 train/validation loss；
    3. learning rate；
    4. tokens/sec 吞吐；
    5. grad norm；
    6. GPU 显存峰值。

如果环境安装了 matplotlib，会输出 PNG；
如果没有 matplotlib，会自动退回到纯标准库 SVG，保证训练服务器上也能拿到曲线文件。
"""

import argparse
import json
import os
from html import escape
from typing import Any, Dict, List


# 默认日志路径，与 trainer.py 的 TrainingConfig.log_dir 对齐。
DEFAULT_LOG_PATH = "logs_sylva/training_logs.json"
# 默认图片路径；没有 matplotlib 时会自动改成同名 .svg。
DEFAULT_SAVE_PATH = "logs_sylva/training_curves.png"


def _load_logs(log_path: str) -> Dict[str, Any]:
    """读取 trainer.py 生成的 training_logs.json。"""
    with open(log_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _series(items: List[Dict[str, Any]], key: str) -> List[float]:
    """从 list[dict] 中抽取某个数值字段，忽略 None。"""
    values = []
    for item in items:
        value = item.get(key)
        if value is not None:
            values.append(float(value))
    return values


def _x_values(items: List[Dict[str, Any]], key: str, fallback_start: int = 1) -> List[int]:
    """从日志中抽取 x 轴字段；缺失时使用 1, 2, 3... 作为兜底。"""
    values = []
    for index, item in enumerate(items, start=fallback_start):
        value = item.get(key, index)
        values.append(int(value))
    return values


def _plot_epoch_losses(ax, train_losses: List[float], val_losses: List[float]) -> None:
    """绘制每个 epoch 的训练/验证 loss。"""
    if train_losses:
        # epochs: [1, 2, ..., num_epochs]。
        epochs = list(range(1, len(train_losses) + 1))
        ax.plot(epochs, train_losses, marker="o", linewidth=2, label="Train")
    if val_losses:
        epochs = list(range(1, len(val_losses) + 1))
        ax.plot(epochs, val_losses, marker="s", linewidth=2, label="Validation")

    ax.set_title("Epoch Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.3)
    ax.legend()


def _plot_step_losses(ax, train_step_logs: List[Dict[str, Any]]) -> None:
    """绘制 batch/step 级 loss，用于观察一个 epoch 内是否平稳下降。"""
    if not train_step_logs:
        ax.text(0.5, 0.5, "No step-level logs", ha="center", va="center")
        ax.set_axis_off()
        return

    # optimizer_step 是真实参数更新次数；loss/running_loss 是 y 轴。
    steps = _x_values(train_step_logs, "optimizer_step")
    losses = _series(train_step_logs, "loss")
    running_losses = _series(train_step_logs, "running_loss")

    # 单个 batch loss 波动会比较大，所以透明度低一点。
    ax.plot(steps[:len(losses)], losses, linewidth=1.2, alpha=0.45, label="Batch loss")
    if running_losses:
        # running_loss 是 token 加权平均，更适合观察整体趋势。
        ax.plot(
            steps[:len(running_losses)],
            running_losses,
            linewidth=2,
            label="Running token-weighted loss",
        )

    ax.set_title("Training Loss by Logged Step")
    ax.set_xlabel("Optimizer Step")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.3)
    ax.legend()


def _plot_learning_rate(ax, logs: Dict[str, Any], train_step_logs: List[Dict[str, Any]]) -> None:
    """绘制学习率曲线，检查 warmup 和 cosine decay 是否符合预期。"""
    if train_step_logs:
        steps = _x_values(train_step_logs, "optimizer_step")
        lrs = _series(train_step_logs, "learning_rate")
    else:
        # 兼容旧日志：如果没有 step 级日志，就使用 learning_rates 列表。
        lrs = [float(x) for x in logs.get("learning_rates", [])]
        steps = list(range(1, len(lrs) + 1))

    if not lrs:
        ax.text(0.5, 0.5, "No learning-rate logs", ha="center", va="center")
        ax.set_axis_off()
        return

    ax.plot(steps[:len(lrs)], lrs, linewidth=2, color="tab:green")
    ax.set_title("Learning Rate")
    ax.set_xlabel("Optimizer Step")
    ax.set_ylabel("LR")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)


def _plot_throughput(ax, train_step_logs: List[Dict[str, Any]]) -> None:
    """绘制 tokens/sec，观察数据加载或 GPU 计算是否存在瓶颈。"""
    if not train_step_logs:
        ax.text(0.5, 0.5, "No throughput logs", ha="center", va="center")
        ax.set_axis_off()
        return

    steps = _x_values(train_step_logs, "optimizer_step")
    throughput = _series(train_step_logs, "tokens_per_sec")

    ax.plot(steps[:len(throughput)], throughput, linewidth=1.8, color="tab:purple")
    ax.set_title("Training Throughput")
    ax.set_xlabel("Optimizer Step")
    ax.set_ylabel("Tokens / sec")
    ax.grid(True, alpha=0.3)


def _plot_grad_norm(ax, train_step_logs: List[Dict[str, Any]]) -> None:
    """绘制梯度范数，帮助观察是否出现梯度爆炸或训练不稳定。"""
    # grad_norm 只有执行 optimizer.step 的日志点才会记录，因此要过滤 None。
    points = [
        (int(item.get("optimizer_step", index)), float(item["grad_norm"]))
        for index, item in enumerate(train_step_logs, start=1)
        if item.get("grad_norm") is not None
    ]

    if not points:
        ax.text(0.5, 0.5, "No grad-norm logs", ha="center", va="center")
        ax.set_axis_off()
        return

    steps, grad_norms = zip(*points)
    ax.plot(steps, grad_norms, linewidth=1.8, color="tab:red")
    ax.set_title("Gradient Norm")
    ax.set_xlabel("Optimizer Step")
    ax.set_ylabel("Global grad norm")
    ax.grid(True, alpha=0.3)


def _plot_gpu_memory(ax, train_step_logs: List[Dict[str, Any]]) -> None:
    """绘制 CUDA peak memory，帮助判断是否接近 24GB 显存上限。"""
    if not train_step_logs:
        ax.text(0.5, 0.5, "No GPU-memory logs", ha="center", va="center")
        ax.set_axis_off()
        return

    steps = _x_values(train_step_logs, "optimizer_step")
    memory = _series(train_step_logs, "gpu_memory_gb")

    ax.plot(steps[:len(memory)], memory, linewidth=1.8, color="tab:orange")
    ax.set_title("Peak GPU Memory")
    ax.set_xlabel("Optimizer Step")
    ax.set_ylabel("GB")
    ax.grid(True, alpha=0.3)


def _svg_path(save_path: str) -> str:
    """把用户传入的保存路径转换成 SVG 路径。"""
    root, ext = os.path.splitext(save_path)
    if ext.lower() == ".svg":
        return save_path
    return f"{root}.svg"


def _normalize(value: float, min_value: float, max_value: float) -> float:
    """把数值归一化到 0-1，用于 SVG 坐标映射。"""
    if max_value == min_value:
        return 0.5
    return (value - min_value) / (max_value - min_value)


def _svg_polyline(
    xs: List[float],
    ys: List[float],
    left: int,
    top: int,
    width: int,
    height: int,
) -> str:
    """把一组 x/y 数值转换成 SVG polyline points 字符串。"""
    if not xs or not ys:
        return ""

    # x 和 y 长度不一致时，只绘制两者共同长度。
    xs = xs[:len(ys)]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    points = []

    for x_value, y_value in zip(xs, ys):
        # SVG y 轴向下增加，所以 y_pos 要用 1 - normalized_y。
        x_pos = left + _normalize(x_value, min_x, max_x) * width
        y_pos = top + (1.0 - _normalize(y_value, min_y, max_y)) * height
        points.append(f"{x_pos:.1f},{y_pos:.1f}")

    return " ".join(points)


def _svg_chart(
    title: str,
    series: List[Dict[str, Any]],
    left: int,
    top: int,
    width: int,
    height: int,
    x_label: str,
    y_label: str,
) -> str:
    """生成一个 SVG 子图，包括标题、边框、坐标标签、折线和图例。"""
    chart = [
        f'<text x="{left}" y="{top - 16}" class="title">{escape(title)}</text>',
        f'<rect x="{left}" y="{top}" width="{width}" height="{height}" class="plot-bg" />',
        f'<text x="{left + width / 2}" y="{top + height + 42}" class="axis-label" text-anchor="middle">{escape(x_label)}</text>',
        f'<text x="{left - 46}" y="{top + height / 2}" class="axis-label" text-anchor="middle" transform="rotate(-90 {left - 46} {top + height / 2})">{escape(y_label)}</text>',
    ]

    all_y = []
    for item in series:
        all_y.extend(item["ys"])

    if not all_y:
        # 没有数据时仍然保留子图位置，方便判断哪个指标缺失。
        chart.append(f'<text x="{left + width / 2}" y="{top + height / 2}" class="empty" text-anchor="middle">No data</text>')
        return "\n".join(chart)

    # 简单标注 x/y 边界值，不依赖第三方绘图库。
    y_min, y_max = min(all_y), max(all_y)
    chart.append(f'<text x="{left}" y="{top + height + 18}" class="tick">{series[0]["xs"][0] if series[0]["xs"] else ""}</text>')
    chart.append(f'<text x="{left + width}" y="{top + height + 18}" class="tick" text-anchor="end">{series[0]["xs"][-1] if series[0]["xs"] else ""}</text>')
    chart.append(f'<text x="{left - 8}" y="{top + 5}" class="tick" text-anchor="end">{y_max:.4g}</text>')
    chart.append(f'<text x="{left - 8}" y="{top + height}" class="tick" text-anchor="end">{y_min:.4g}</text>')

    legend_x = left + width - 150
    legend_y = top + 18
    for index, item in enumerate(series):
        # 每个 series 生成一条 polyline。
        points = _svg_polyline(item["xs"], item["ys"], left, top, width, height)
        if points:
            chart.append(f'<polyline points="{points}" fill="none" stroke="{item["color"]}" stroke-width="{item.get("width", 2)}" opacity="{item.get("opacity", 1.0)}" />')
        # 同时绘制图例线段和文字。
        chart.append(f'<line x1="{legend_x}" y1="{legend_y + index * 18}" x2="{legend_x + 22}" y2="{legend_y + index * 18}" stroke="{item["color"]}" stroke-width="3" />')
        chart.append(f'<text x="{legend_x + 28}" y="{legend_y + index * 18 + 4}" class="legend">{escape(item["label"])}</text>')

    return "\n".join(chart)


def _save_svg_report(logs: Dict[str, Any], save_path: str) -> str:
    """无 matplotlib 时，用纯标准库生成 SVG 曲线报告。"""
    svg_path = _svg_path(save_path)
    # epoch 级 loss。
    train_losses = [float(x) for x in logs.get("train_losses", [])]
    val_losses = [float(x) for x in logs.get("val_losses", [])]
    # step 级日志。
    train_step_logs = logs.get("train_step_logs", [])

    # 下面这些数组会分别送到 6 个 SVG 子图。
    step_x = [float(x) for x in _x_values(train_step_logs, "optimizer_step")]
    step_loss = _series(train_step_logs, "loss")
    running_loss = _series(train_step_logs, "running_loss")
    step_lr = _series(train_step_logs, "learning_rate")
    throughput = _series(train_step_logs, "tokens_per_sec")
    memory = _series(train_step_logs, "gpu_memory_gb")
    grad_points = [
        (float(item.get("optimizer_step", index)), float(item["grad_norm"]))
        for index, item in enumerate(train_step_logs, start=1)
        if item.get("grad_norm") is not None
    ]

    # 每个 _svg_chart 返回一段 SVG 字符串。
    charts = [
        _svg_chart(
            "Training Loss by Logged Step",
            [
                {"xs": step_x, "ys": step_loss, "label": "Batch loss", "color": "#4C78A8", "opacity": 0.45},
                {"xs": step_x, "ys": running_loss, "label": "Running loss", "color": "#1F77B4", "width": 3},
            ],
            90,
            80,
            520,
            260,
            "Optimizer Step",
            "Loss",
        ),
        _svg_chart(
            "Epoch Loss",
            [
                {"xs": list(range(1, len(train_losses) + 1)), "ys": train_losses, "label": "Train", "color": "#1F77B4"},
                {"xs": list(range(1, len(val_losses) + 1)), "ys": val_losses, "label": "Validation", "color": "#D62728"},
            ],
            760,
            80,
            520,
            260,
            "Epoch",
            "Loss",
        ),
        _svg_chart(
            "Learning Rate",
            [{"xs": step_x, "ys": step_lr, "label": "LR", "color": "#2CA02C"}],
            90,
            430,
            520,
            260,
            "Optimizer Step",
            "LR",
        ),
        _svg_chart(
            "Training Throughput",
            [{"xs": step_x, "ys": throughput, "label": "Tokens/sec", "color": "#9467BD"}],
            760,
            430,
            520,
            260,
            "Optimizer Step",
            "Tokens/sec",
        ),
        _svg_chart(
            "Gradient Norm",
            [{"xs": [x for x, _ in grad_points], "ys": [y for _, y in grad_points], "label": "Grad norm", "color": "#D62728"}],
            90,
            780,
            520,
            260,
            "Optimizer Step",
            "Norm",
        ),
        _svg_chart(
            "Peak GPU Memory",
            [{"xs": step_x, "ys": memory, "label": "GB", "color": "#FF7F0E"}],
            760,
            780,
            520,
            260,
            "Optimizer Step",
            "GB",
        ),
    ]

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="1360" height="1120" viewBox="0 0 1360 1120">
<style>
  .page-title {{ font: 700 24px sans-serif; fill: #111; }}
  .title {{ font: 700 16px sans-serif; fill: #111; }}
  .axis-label {{ font: 12px sans-serif; fill: #333; }}
  .tick {{ font: 11px sans-serif; fill: #555; }}
  .legend {{ font: 12px sans-serif; fill: #222; }}
  .empty {{ font: 14px sans-serif; fill: #777; }}
  .plot-bg {{ fill: #fff; stroke: #ccc; stroke-width: 1; }}
  svg {{ background: #f7f7f7; }}
</style>
<text x="680" y="36" class="page-title" text-anchor="middle">Sylva Pretraining Curves</text>
{''.join(charts)}
</svg>
'''
    # 确保输出目录存在。
    os.makedirs(os.path.dirname(svg_path) or ".", exist_ok=True)
    with open(svg_path, "w", encoding="utf-8") as f:
        f.write(svg)
    return svg_path


def _print_summary(logs: Dict[str, Any]) -> None:
    """在终端打印训练摘要，方便快速确认曲线对应的数值。"""
    train_losses = [float(x) for x in logs.get("train_losses", [])]
    val_losses = [float(x) for x in logs.get("val_losses", [])]
    train_step_logs = logs.get("train_step_logs", [])

    print("\n" + "=" * 60)
    print("Training Statistics")
    print("=" * 60)
    print(f"Epochs logged: {len(train_losses)}")
    print(f"Optimizer steps: {logs.get('optimizer_step', 0)}")
    print(f"Tokens seen: {logs.get('tokens_seen', 0):,}")
    print(f"Step-level points: {len(train_step_logs)}")

    if train_losses:
        best_train = min(train_losses)
        print(f"Initial train loss: {train_losses[0]:.4f}")
        print(f"Final train loss: {train_losses[-1]:.4f}")
        print(f"Best train loss: {best_train:.4f} (epoch {train_losses.index(best_train) + 1})")

    if val_losses:
        best_val = min(val_losses)
        print(f"Initial val loss: {val_losses[0]:.4f}")
        print(f"Final val loss: {val_losses[-1]:.4f}")
        print(f"Best val loss: {best_val:.4f} (epoch {val_losses.index(best_val) + 1})")

    print("=" * 60)


def plot_training_curves(
    log_path: str = DEFAULT_LOG_PATH,
    save_path: str = DEFAULT_SAVE_PATH,
    show: bool = False,
) -> None:
    """读取日志并保存训练曲线图片。"""
    logs = _load_logs(log_path)
    train_losses = [float(x) for x in logs.get("train_losses", [])]
    val_losses = [float(x) for x in logs.get("val_losses", [])]
    train_step_logs = logs.get("train_step_logs", [])

    try:
        # matplotlib 不作为硬依赖；训练服务器没装时自动走 SVG fallback。
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        svg_path = _save_svg_report(logs, save_path)
        print(f"matplotlib is not installed; SVG curves saved to {svg_path}")
        _print_summary(logs)
        return

    # 3 行 2 列，总共 6 个训练诊断子图。
    fig, axes = plt.subplots(3, 2, figsize=(16, 14))
    fig.suptitle("Sylva Pretraining Curves", fontsize=16, fontweight="bold")

    _plot_step_losses(axes[0, 0], train_step_logs)
    _plot_epoch_losses(axes[0, 1], train_losses, val_losses)
    _plot_learning_rate(axes[1, 0], logs, train_step_logs)
    _plot_throughput(axes[1, 1], train_step_logs)
    _plot_grad_norm(axes[2, 0], train_step_logs)
    _plot_gpu_memory(axes[2, 1], train_step_logs)

    # tight_layout 留出 suptitle 的顶部空间。
    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"Training curves saved to {save_path}")
    _print_summary(logs)

    if show:
        plt.show()
    else:
        plt.close(fig)


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="Plot Sylva training curves.")
    parser.add_argument("--log-path", default=DEFAULT_LOG_PATH)
    parser.add_argument("--save-path", default=DEFAULT_SAVE_PATH)
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if not os.path.exists(args.log_path):
        # 没有日志时不抛异常，给出清晰提示即可。
        print(f"Error: training log file not found: {args.log_path}")
        print("Please run trainer.py first to generate training logs.")
    else:
        plot_training_curves(
            log_path=args.log_path,
            save_path=args.save_path,
            show=args.show,
        )
