#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$(pwd)/vendor/lerobot/src:${PYTHONPATH:-}"

DEVICE=cpu
if .venv/bin/python -c 'import torch; raise SystemExit(0 if torch.backends.mps.is_available() else 1)'; then
  DEVICE=mps
fi

.venv/bin/lerobot-train \
  --dataset.repo_id=lerobot/pusht \
  --policy.type=act \
  --policy.device="$DEVICE" \
  --output_dir=outputs/train/act_pusht_short \
  --job_name=act_pusht_short \
  --batch_size=4 \
  --steps=100 \
  --log_freq=10 \
  --save_freq=100 \
  --policy.push_to_hub=false \
  --trackio.enable=false

