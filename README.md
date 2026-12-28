# Robot Learning PushT Portfolio

This project trains and evaluates an imitation-learning policy in the LeRobot PushT simulator on an Apple Silicon Mac.

Imitation learning trains a policy to copy actions from demonstrations instead of discovering behavior from trial-and-error rewards. Given observations such as images and robot state, the policy learns to predict the demonstrated action sequence.

## Setup

Current LeRobot main requires Python 3.12+. The project uses Python 3.12.16, LeRobot 0.7.2 from the source checkout, and the training, Diffusion, evaluation, and PushT extras.

```bash
cd robot-learning-pusht
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e 'vendor/lerobot[training,diffusion,pusht,evaluation]'
```

The checked-out source is added to `PYTHONPATH` by the included scripts because the workspace path contains spaces. The scripts use MPS when PyTorch reports it available and otherwise use CPU.

## Reproduce

Run the public pretrained policy on 10 episodes and save rollout recordings:

```bash
PYTHONPATH="$(pwd)/vendor/lerobot/src:${PYTHONPATH:-}" \
.venv/bin/lerobot-eval \
  --policy.path=lerobot/diffusion_pusht \
  --env.type=pusht \
  --eval.batch_size=10 \
  --eval.n_episodes=10 \
  --eval.recording=true \
  --output_dir=results/pretrained_eval \
  --policy.use_amp=false \
  --policy.device=cpu \
  --policy.num_inference_steps=10
```

Train the small local ACT baseline. It is intentionally only 100 steps so it completes quickly; use the Colab notebook for a meaningful longer run.

```bash
./scripts/train_short.sh 2>&1 | tee training.log
```

Evaluate the trained checkpoint:

```bash
PYTHONPATH="$(pwd)/vendor/lerobot/src:${PYTHONPATH:-}" \
.venv/bin/lerobot-eval \
  --policy.path=outputs/train/act_pusht_short/checkpoints/000100/pretrained_model \
  --env.type=pusht \
  --eval.batch_size=10 \
  --eval.n_episodes=10 \
  --eval.recording=true \
  --output_dir=results/act_eval \
  --policy.use_amp=false \
  --policy.device=mps
```

## Results

Both policies used the same 10 seeds (1000–1009) and the same PushT environment. The pretrained Diffusion evaluation used 10 denoising steps so the CPU run completed in about 100 seconds; the default Diffusion inference setting was too slow without MPS.

| Policy | Training | Eval device | Success | Average sum reward |
|---|---:|---|---:|---:|
| `lerobot/diffusion_pusht` | pretrained | CPU | **80% (8/10)** | 78.77 |
| Short ACT checkpoint | 100 steps | MPS | **0% (0/10)** | 6.64 |

The short ACT result is a sanity-check baseline, not a converged policy. Its loss was logged every 10 steps in [`training.log`](training.log), ending at 4.253; train longer in Colab before drawing a model-quality conclusion.

## Rollout videos

- [Pretrained Diffusion PushT rollout](assets/videos/pretrained_pusht_env0.mp4)
- [Short ACT PushT rollout](assets/videos/act_short_pusht_env0.mp4)

## Google Colab

Open [`notebooks/train_pusht_colab.ipynb`](notebooks/train_pusht_colab.ipynb) in Colab, select a free GPU runtime, and run the cells. It installs current LeRobot, trains ACT for 5,000 steps, saves checkpoints, and evaluates the final checkpoint on PushT.

## Long ACT run

A 50-step MPS timing test took 21.4 seconds including startup; steady-state throughput was about 9.8 steps/second. The selected 20,000-step run is therefore estimated at roughly 35–45 minutes, with checkpoints every 1,000 steps. `train_long.sh` uses MPS when available, falls back to CPU at 5,000 steps if MPS fails, resumes from the latest checkpoint, and uses `caffeinate` in background mode.

Start it safely in a Terminal window:

```bash
./scripts/train_long.sh --background
```

Check progress:

```bash
tail -f logs/act_long_training.log
find outputs/train/act_pusht_long/checkpoints -maxdepth 1 -type d | sort | tail
```

After training finishes, evaluate all saved checkpoints on the fixed 50 seeds (1000–1049), then make both charts:

```bash
PYTHONPATH="$(pwd)/vendor/lerobot/src:${PYTHONPATH:-}" \
.venv/bin/python scripts/eval_checkpoints.py --episodes 50

PYTHONPATH="$(pwd)/vendor/lerobot/src:${PYTHONPATH:-}" \
.venv/bin/python scripts/plot_results.py
```

The evaluator writes [`results/learning_curve.csv`](results/learning_curve.csv). The plotter writes [`assets/training_loss.png`](assets/training_loss.png) and [`assets/success_rate_curve.png`](assets/success_rate_curve.png). After selecting the best checkpoint, record one rollout with `lerobot-eval --eval.recording=true`, copy its MP4 to `assets/videos/`, update the results table above, and commit/push.

## Project layout

```text
scripts/train_short.sh       # local short training run
scripts/evaluate.py          # reusable evaluation wrapper
notebooks/train_pusht_colab.ipynb
assets/videos/               # representative rollout videos
results_summary.json         # recorded metrics
```

