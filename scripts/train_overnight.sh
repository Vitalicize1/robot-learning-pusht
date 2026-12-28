#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT/vendor/lerobot/src:${PYTHONPATH:-}"

OUTPUT_DIR="${OUTPUT_DIR:-outputs/train/act_pusht_overnight}"
LOG_DIR="${LOG_DIR:-logs}"
LOG_FILE="${LOG_FILE:-$LOG_DIR/act_overnight_training.log}"
TOTAL_STEPS="${TOTAL_STEPS:-40000}"
BATCH_SIZE="${BATCH_SIZE:-32}"
WANDB_STOP_FILE="$LOG_DIR/act_overnight_wandb.stop"

mkdir -p "$LOG_DIR" "$OUTPUT_DIR"

if [[ "${1:-}" == "--background" ]]; then
  shift
  PID_FILE="${PID_FILE:-$LOG_DIR/act_overnight_training.pid}"
  if [[ -s "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "Training is already running with PID $(cat "$PID_FILE")"
    exit 0
  fi
  nohup caffeinate -dimsu "$0" --run "$@" </dev/null >/dev/null 2>&1 &
  background_pid=$!
  disown "$background_pid" 2>/dev/null || true
  echo "$background_pid" > "$PID_FILE"
  echo "Started background training with PID $background_pid"
  echo "Log: $LOG_FILE"
  exit 0
fi

if [[ "${1:-}" == "--run" ]]; then
  shift
fi

if ! .venv/bin/python -c 'import torch; raise SystemExit(0 if torch.backends.mps.is_available() else 1)'; then
  echo "MPS is unavailable; refusing to start the overnight MPS run." >&2
  exit 1
fi

RESUME_ARGS=()
if find "$OUTPUT_DIR/checkpoints" -mindepth 1 -maxdepth 1 -type d -print -quit 2>/dev/null | grep -q .; then
  RESUME_ARGS=(--resume=true)
fi

exec > >(tee -a "$LOG_FILE") 2>&1
rm -f "$WANDB_STOP_FILE"
echo "[$(date)] ACT overnight run: device=mps batch_size=$BATCH_SIZE steps=$TOTAL_STEPS output=$OUTPUT_DIR"
if [[ -n "${WANDB_API_KEY:-}" ]]; then
  echo "[$(date)] WANDB_API_KEY is set; mirroring training loss to W&B."
  .venv/bin/python scripts/wandb_watch_training.py "$LOG_FILE" --stop-file "$WANDB_STOP_FILE" &
  WANDB_PID=$!
else
  echo "[$(date)] WANDB_API_KEY is unset; using the local log only."
  WANDB_PID=""
fi

command=(
  .venv/bin/lerobot-train \
  --dataset.repo_id=lerobot/pusht \
  --policy.type=act \
  --policy.device=mps \
  --policy.chunk_size=100 \
  --policy.n_action_steps=1 \
  --policy.temporal_ensemble_coeff=0.01 \
  --output_dir="$OUTPUT_DIR" \
  --job_name=act_pusht_overnight \
  --batch_size="$BATCH_SIZE" \
  --steps="$TOTAL_STEPS" \
  --log_freq=100 \
  --save_freq=2000 \
  --policy.push_to_hub=false \
  --trackio.enable=false
)
if ((${#RESUME_ARGS[@]})); then
  command+=("${RESUME_ARGS[@]}")
fi
command+=("$@")

set +e
"${command[@]}"
status=$?
set -e

touch "$WANDB_STOP_FILE"
if [[ -n "$WANDB_PID" ]]; then
  wait "$WANDB_PID" || true
fi
if ((status != 0)); then
  echo "[$(date)] Training failed with status $status. Re-run this script to resume from the latest checkpoint."
  exit "$status"
fi
echo "[$(date)] Training finished."
