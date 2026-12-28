#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT/vendor/lerobot/src:${PYTHONPATH:-}"

OUTPUT_DIR="${OUTPUT_DIR:-outputs/train/act_pusht_long}"
LOG_DIR="${LOG_DIR:-logs}"
LOG_FILE="${LOG_FILE:-$LOG_DIR/act_long_training.log}"
TOTAL_STEPS="${TOTAL_STEPS:-20000}"
CPU_STEPS="${CPU_STEPS:-5000}"
DEVICE="cpu"

mkdir -p "$LOG_DIR" results

if [[ "${1:-}" == "--background" ]]; then
  shift
  PID_FILE="${PID_FILE:-$LOG_DIR/act_long_training.pid}"
  if [[ -s "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "Training is already running with PID $(cat "$PID_FILE")"
    exit 0
  fi
  nohup caffeinate -dimsu "$0" --run "$@" </dev/null >> "$LOG_FILE" 2>&1 &
  background_pid=$!
  disown "$background_pid" 2>/dev/null || true
  echo "$background_pid" > "$PID_FILE"
  echo "Started background training with PID $background_pid"
  echo "Log: $LOG_FILE"
  exit 0
fi

if .venv/bin/python -c 'import torch; raise SystemExit(0 if torch.backends.mps.is_available() else 1)'; then
  DEVICE="mps"
fi

if [[ "${1:-}" == "--run" ]]; then
  shift
fi

RESUME_ARGS=()
if find "$OUTPUT_DIR/checkpoints" -mindepth 1 -maxdepth 1 -type d -print -quit 2>/dev/null | grep -q .; then
  RESUME_ARGS=(--resume=true)
fi

run_training() {
  local run_device="$1"
  local run_steps="$2"
  echo "[$(date)] Starting ACT training: device=$run_device steps=$run_steps output=$OUTPUT_DIR"
  local command=(
    .venv/bin/lerobot-train \
    --dataset.repo_id=lerobot/pusht \
    --policy.type=act \
    --policy.device="$run_device" \
    --output_dir="$OUTPUT_DIR" \
    --job_name=act_pusht_long \
    --batch_size=4 \
    --steps="$run_steps" \
    --log_freq=100 \
    --save_freq=1000 \
    --policy.push_to_hub=false \
    --trackio.enable=false
  )
  if ((${#RESUME_ARGS[@]})); then
    command+=("${RESUME_ARGS[@]}")
  fi
  if (($# > 2)); then
    command+=("${@:3}")
  fi
  "${command[@]}"
}

exec > >(tee -a "$LOG_FILE") 2>&1
echo "[$(date)] Training log: $LOG_FILE"
echo "[$(date)] Selected device: $DEVICE"

if [[ "$DEVICE" == "mps" ]]; then
  if ! run_training mps "$TOTAL_STEPS"; then
    echo "[$(date)] MPS training failed; retrying on CPU with $CPU_STEPS steps."
    RESUME_ARGS=()
    run_training cpu "$CPU_STEPS"
  fi
else
  echo "[$(date)] MPS unavailable; using CPU with $CPU_STEPS steps."
  run_training cpu "$CPU_STEPS"
fi

echo "[$(date)] Training finished."
