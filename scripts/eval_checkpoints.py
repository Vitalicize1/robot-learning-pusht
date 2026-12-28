#!/usr/bin/env python3
"""Evaluate every ACT checkpoint on the fixed 50-seed PushT benchmark."""

import argparse
import csv
import json
import os
import subprocess
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", default="outputs/train/act_pusht_long/checkpoints")
    parser.add_argument("--results", default="results/learning_curve.csv")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    checkpoints = sorted(Path(args.checkpoints).glob("*/pretrained_model"))
    if not checkpoints:
        raise SystemExit(f"No checkpoints found under {args.checkpoints}")
    device = args.device or ("mps" if _mps_available(root) else "cpu")
    results_path = Path(args.results)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    wandb_run = _maybe_start_wandb(args)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root / "vendor/lerobot/src") + os.pathsep + env.get("PYTHONPATH", "")

    for checkpoint in checkpoints:
        if not checkpoint.parent.name.isdigit():
            continue
        step = int(checkpoint.parent.name)
        eval_dir = results_path.parent / "checkpoint_evals" / checkpoint.parent.name
        eval_dir.mkdir(parents=True, exist_ok=True)
        info_path = eval_dir / "eval_info.json"
        if not info_path.exists():
            command = [
                str(root / ".venv/bin/lerobot-eval"),
                f"--policy.path={checkpoint}",
                "--env.type=pusht",
                f"--eval.batch_size={min(10, args.episodes)}",
                f"--eval.n_episodes={args.episodes}",
                "--eval.recording=false",
                f"--output_dir={eval_dir}",
                "--seed=1000",
                "--policy.use_amp=false",
                f"--policy.device={device}",
            ]
            print("Evaluating", checkpoint)
            with (eval_dir / "eval.log").open("w") as log:
                subprocess.run(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        info = json.loads(info_path.read_text())
        overall = info["overall"]
        rows.append(
            {
                "training_steps": step,
                "success_rate_percent": overall["pc_success"],
                "avg_sum_reward": overall["avg_sum_reward"],
                "n_episodes": overall["n_episodes"],
                "device": device,
            }
        )
        if wandb_run is not None:
            wandb_run.log(
                {
                    "eval/success_rate_percent": overall["pc_success"],
                    "eval/avg_sum_reward": overall["avg_sum_reward"],
                    "eval/n_episodes": overall["n_episodes"],
                },
                step=step,
            )

    with results_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {results_path}")
    if wandb_run is not None:
        wandb_run.finish()


def _maybe_start_wandb(args):
    if not os.environ.get("WANDB_API_KEY"):
        return None
    try:
        import wandb
    except ImportError:
        print("WANDB_API_KEY is set but wandb is not installed; keeping evaluation local.")
        return None
    return wandb.init(
        project=os.environ.get("WANDB_PROJECT", "robot-learning-pusht"),
        name=os.environ.get("WANDB_RUN_NAME", "act_overnight_eval"),
        config={"episodes": args.episodes, "device": args.device},
    )


def _mps_available(root: Path) -> bool:
    result = subprocess.run(
        [str(root / ".venv/bin/python"), "-c", "import torch; print(torch.backends.mps.is_available())"],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip() == "True"


if __name__ == "__main__":
    main()
