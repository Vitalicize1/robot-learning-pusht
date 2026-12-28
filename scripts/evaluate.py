"""Run a reproducible PushT evaluation and save rollout recordings."""

import argparse
import subprocess
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--episodes", type=int, default=10)
    args = parser.parse_args()

    device = "mps" if _mps_available() else "cpu"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path("vendor/lerobot/src").resolve()) + os.pathsep + env.get("PYTHONPATH", "")
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    cmd = [
        "lerobot-eval",
        f"--policy.path={args.policy}",
        "--env.type=pusht",
        "--eval.batch_size=10",
        f"--eval.n_episodes={args.episodes}",
        "--eval.recording=true",
        f"--output_dir={args.output_dir}",
        "--policy.use_amp=false",
        f"--policy.device={device}",
    ]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True, env=env)
    print(f"Evaluation artifacts are in {args.output_dir}")


def _mps_available() -> bool:
    import torch

    return bool(torch.backends.mps.is_available())


if __name__ == "__main__":
    main()

