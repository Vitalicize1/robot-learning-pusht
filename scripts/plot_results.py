#!/usr/bin/env python3
"""Plot ACT training loss and PushT success-rate learning curves."""

import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--loss-log", default="logs/act_long_training.log")
    parser.add_argument("--results", default="results/learning_curve.csv")
    parser.add_argument("--output-dir", default="assets")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    loss_steps, losses = _read_losses(root / args.loss_log)
    if not loss_steps:
        raise SystemExit(f"No loss lines found in {root / args.loss_log}")
    plt.figure(figsize=(8, 5))
    plt.plot(loss_steps, losses, marker="o", linewidth=1.5)
    plt.xlabel("Training steps")
    plt.ylabel("ACT loss")
    plt.title("ACT training loss on PushT")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_dir / "training_loss.png", dpi=160)
    plt.close()

    rows = list(csv.DictReader((root / args.results).open()))
    if not rows:
        raise SystemExit(f"No checkpoint results found in {root / args.results}")
    steps = [int(row["training_steps"]) for row in rows]
    success = [float(row["success_rate_percent"]) for row in rows]
    summary = json.loads((root / "results_summary.json").read_text())
    reference = float(summary["pretrained_diffusion"]["success_rate_percent"])
    plt.figure(figsize=(8, 5))
    plt.plot(steps, success, marker="o", linewidth=1.5, label="ACT checkpoint")
    plt.axhline(reference, color="tab:red", linestyle="--", label=f"Pretrained Diffusion ({reference:.0f}%)")
    plt.xlabel("ACT training steps")
    plt.ylabel("PushT success rate (%)")
    plt.title("PushT success rate vs. training")
    plt.ylim(0, 100)
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "success_rate_curve.png", dpi=160)
    plt.close()
    print(f"Wrote {output_dir / 'training_loss.png'}")
    print(f"Wrote {output_dir / 'success_rate_curve.png'}")


def _read_losses(path: Path) -> tuple[list[int], list[float]]:
    pattern = re.compile(r"step:(\d+).*?loss:([0-9.]+)")
    steps, losses = [], []
    for line in path.read_text().splitlines():
        match = pattern.search(line)
        if match:
            steps.append(int(match.group(1)))
            losses.append(float(match.group(2)))
    return steps, losses


if __name__ == "__main__":
    main()
