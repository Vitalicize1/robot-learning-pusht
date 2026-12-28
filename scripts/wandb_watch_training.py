#!/usr/bin/env python3
"""Tail a LeRobot training log and mirror loss metrics to W&B."""

import argparse
import os
import re
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("log_file", type=Path)
    parser.add_argument("--project", default=os.environ.get("WANDB_PROJECT", "robot-learning-pusht"))
    parser.add_argument("--run-name", default=os.environ.get("WANDB_RUN_NAME", "act_overnight_mps"))
    parser.add_argument("--stop-file", type=Path, required=True)
    args = parser.parse_args()

    import wandb

    run = wandb.init(project=args.project, name=args.run_name, config={"device": "mps"})
    pattern = re.compile(r"step:(\d+).*?loss:([0-9.]+).*?l1_loss:([0-9.]+).*?kld_loss:([0-9.]+)")
    position = 0
    try:
        while not args.stop_file.exists():
            if args.log_file.exists():
                with args.log_file.open() as handle:
                    handle.seek(position)
                    for line in handle:
                        match = pattern.search(line)
                        if match:
                            step, loss, l1, kld = match.groups()
                            wandb.log(
                                {"train/loss": float(loss), "train/l1_loss": float(l1), "train/kld_loss": float(kld)},
                                step=int(step),
                            )
                    position = handle.tell()
            time.sleep(5)
    finally:
        run.finish()


if __name__ == "__main__":
    main()
