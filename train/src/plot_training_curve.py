# -*- coding: utf-8 -*-
"""从 LLaMAFactory 的 trainer_log.jsonl 绘制训练曲线（即使训练中途终止也可用）。

用法:
  python train/src/plot_training_curve.py \
      --log-dir train/experiments/lora_sft/qwen3_5_2b_lora_sft
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_log(path: Path) -> tuple[list[dict], list[dict]]:
    train_rows, eval_rows = [], []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        step = rec.get("current_steps") or rec.get("step")
        if step is None:
            continue
        if "eval_loss" in rec:
            eval_rows.append(rec)
        elif "loss" in rec:
            train_rows.append(rec)
    train_rows.sort(key=lambda r: r["current_steps"])
    eval_rows.sort(key=lambda r: r["current_steps"])
    return train_rows, eval_rows


def moving_average(values: list[float], window: int) -> list[float]:
    out, acc = [], 0.0
    for i, v in enumerate(values):
        acc += v
        if i >= window:
            acc -= values[i - window]
        out.append(acc / min(i + 1, window))
    return out


def main():
    parser = argparse.ArgumentParser(description="绘制 trainer_log.jsonl 训练曲线")
    parser.add_argument("--log-dir", required=True, help="训练输出目录（含 trainer_log.jsonl）")
    parser.add_argument("--smooth-window", type=int, default=20, help="训练 loss 滑动平均点数")
    parser.add_argument("--out", default=None, help="输出 PNG 路径，默认 <log-dir>/training_curves.png")
    args = parser.parse_args()

    log_dir = Path(args.log_dir)
    log_path = log_dir / "trainer_log.jsonl"
    if not log_path.exists():
        raise FileNotFoundError(f"未找到 {log_path}")
    train_rows, eval_rows = load_log(log_path)
    if not train_rows:
        raise RuntimeError(f"{log_path} 中没有训练 loss 记录")

    steps = [r["current_steps"] for r in train_rows]
    losses = [float(r["loss"]) for r in train_rows]
    epochs = [r.get("epoch") for r in train_rows]
    lrs = [r.get("lr", r.get("learning_rate")) for r in train_rows]
    smooth = moving_average(losses, max(1, args.smooth_window))

    # 导出 CSV
    with open(log_dir / "train_curve.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "epoch", "loss", "loss_smoothed", "lr"])
        for s, e, l, sm, lr in zip(steps, epochs, losses, smooth, lrs):
            w.writerow([s, e, l, sm, lr])
    if eval_rows:
        with open(log_dir / "eval_curve.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["step", "epoch", "eval_loss"])
            for r in eval_rows:
                w.writerow([r["current_steps"], r.get("epoch"), r["eval_loss"]])

    n_panels = 3 if eval_rows else 2
    fig, axes = plt.subplots(n_panels, 1, figsize=(10, 3.2 * n_panels), sharex=True, dpi=150)

    ax = axes[0]
    ax.plot(steps, losses, color="#9ecae1", linewidth=0.8, label="train loss")
    ax.plot(steps, smooth, color="#08519c", linewidth=1.6, label=f"train loss (MA {args.smooth_window})")
    ax.set_yscale("log")
    ax.set_ylabel("Loss (log)")
    ax.set_title("Training loss")
    ax.grid(alpha=0.3)
    ax.legend()

    idx = 1
    if eval_rows:
        ax = axes[idx]
        es = [r["current_steps"] for r in eval_rows]
        el = [float(r["eval_loss"]) for r in eval_rows]
        ax.plot(es, el, marker="o", color="#d94801", linewidth=1.5, label="eval loss")
        ax.set_yscale("log")
        ax.set_ylabel("Eval loss (log)")
        ax.set_title("Validation loss")
        ax.grid(alpha=0.3)
        ax.legend()
        idx += 1

    ax = axes[idx]
    ax.plot(steps, lrs, color="#238b45", linewidth=1.2)
    ax.set_ylabel("Learning rate")
    ax.set_xlabel("Step")
    ax.set_title("Learning rate schedule")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    out_path = Path(args.out) if args.out else log_dir / "training_curves.png"
    fig.savefig(out_path)
    plt.close(fig)

    last = train_rows[-1]
    summary = {
        "n_train_points": len(train_rows),
        "n_eval_points": len(eval_rows),
        "first_step": steps[0],
        "last_step": steps[-1],
        "total_steps": last.get("total_steps"),
        "last_loss": losses[-1],
        "min_loss": min(losses),
        "last_lr": lrs[-1],
        "last_epoch": epochs[-1],
        "last_eval_loss": float(eval_rows[-1]["eval_loss"]) if eval_rows else None,
        "best_eval_loss": min(float(r["eval_loss"]) for r in eval_rows) if eval_rows else None,
        "plot_path": str(out_path),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
