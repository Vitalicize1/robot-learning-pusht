"""Plot the fixed-seed ACT ablation comparison."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "results" / "ablations.csv"
OUT_PATH = ROOT / "assets" / "ablation_results.png"


def main() -> None:
    with CSV_PATH.open(newline="") as f:
        rows = list(csv.DictReader(f))

    labels = [row["ablation"].replace("_", "\n") for row in rows]
    success = [float(row["success_rate_percent"]) for row in rows]
    reward = [float(row["avg_sum_reward"]) for row in rows]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    axes[0].bar(labels, success, color="#4c78a8")
    axes[0].set_ylabel("PushT success rate (%)")
    axes[0].set_title("Success on 20 fixed seeds")
    axes[0].set_ylim(0, max(5, max(success) + 5))
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(labels, reward, color="#f58518")
    axes[1].set_ylabel("Average sum reward")
    axes[1].set_title("Reward on 20 fixed seeds")
    axes[1].grid(axis="y", alpha=0.25)

    fig.suptitle("ACT 5,000-step ablations on PushT")
    fig.tight_layout()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=160)
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
