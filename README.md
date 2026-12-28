# Robot Learning PushT Portfolio

This project trains and evaluates an imitation-learning policy in the LeRobot PushT simulator on an Apple Silicon Mac.

## 30-second summary

I built a reproducible LeRobot PushT portfolio project comparing ACT imitation learning with a pretrained Diffusion policy. The pretrained Diffusion policy reached 80% success (8/10), while my 15,000-step ACT run reached 2% (1/50) but improved average reward from 6.64 at 100 steps to 27.63. Failure videos showed ACT usually moved toward the T but struggled with long-horizon correction and final rotation, so I tested temporal ensembling, chunk size, and batch size rather than overstating the result. Two follow-up tracks are in progress: a larger-batch ACT run on MPS and a from-scratch Diffusion run on a free Colab GPU.

| Experiment | Status | Success | Average reward |
|---|---|---:|---:|
| Pretrained `lerobot/diffusion_pusht` | complete | **80% (8/10)** | 78.77 |
| ACT baseline | complete · 100 steps | **0% (0/10)** | 6.64 |
| ACT long run | complete · 15,000 steps | **2% (1/50)** | 27.63 |
| ACT overnight, batch 32 + temporal ensemble | **in progress** · fill in tomorrow | — | — |
| Diffusion from scratch on Colab | **in progress** · fill in tomorrow | — | — |

![PushT success curve](assets/success_rate_curve.png)

[Watch the matched ACT vs. Diffusion failure analysis](assets/failure_analysis_side_by_side.mp4).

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
| Long ACT checkpoint | 15,000 steps | MPS train / CPU eval | **2% (1/50)** | 27.63 |

The 100-step ACT result is a sanity-check baseline, not a converged policy. After 15,000 MPS training steps, ACT reached one success in the fixed 50-seed evaluation, and its average reward increased to 27.63, but the success rate remains very low. The pretrained Diffusion policy is still much stronger at 80% (8/10), reflecting both its different policy family and pretrained starting point. The long-run curve is noisy and near zero, so these results call for more data, tuning, or longer training rather than a claim of convergence.

### Learning curves

![ACT training loss](assets/training_loss.png)

![PushT success rate](assets/success_rate_curve.png)

The success-rate chart includes the pretrained Diffusion result as a dashed 80% reference line. The long-run ACT checkpoint was selected from the 50-seed curve by highest success rate, breaking the 13,000/15,000-step tie with average reward.

## Rollout videos

- [Pretrained Diffusion PushT rollout](assets/videos/pretrained_pusht_env0.mp4)
- [Short ACT PushT rollout](assets/videos/act_short_pusht_env0.mp4)
- [Best-checkpoint ACT PushT rollout, 15,000 steps](assets/videos/act_long_best_pusht.mp4)

<video controls src="assets/videos/act_long_best_pusht.mp4" width="384"></video>

## Google Colab

Open [`notebooks/train_pusht_colab.ipynb`](notebooks/train_pusht_colab.ipynb) in Colab, select a free GPU runtime, and run the cells. It installs current LeRobot, trains ACT for 5,000 steps, saves checkpoints, and evaluates the final checkpoint on PushT.

## What went wrong and what I tried

Five matched-seed rollouts are shown in [`assets/failure_analysis_side_by_side.mp4`](assets/failure_analysis_side_by_side.mp4), with ACT on the left and pretrained Diffusion on the right. ACT generally moves the blue agent toward the T, but it usually stops with the T still displaced from the green goal; in the closest case it contacts the target but leaves the T at the wrong rotation. Diffusion reached and aligned the target on 4/5 of these seeds, while ACT reached 0/5, so the main observed problem is weak long-horizon closed-loop correction rather than a simple failure to move.

The 15,000-step ACT checkpoint uses the dataset's saved MEAN_STD statistics for all visual, state, and action features. Its inputs are exactly `observation.image` and `observation.state`, and its output is the 2-D `action`; the saved statistics cover 25,650 frames, with 3-channel image statistics and 2-D state/action statistics. `chunk_size=100`, `n_action_steps=100`, and no temporal ensembling are valid for this LeRobot version; temporal ensembling requires `n_action_steps=1`, which was tested below.

Three 5,000-step MPS ablations were trained and evaluated on seeds 1000–1019. The baseline row is the original 5,000-step long-run checkpoint evaluated on the same seeds.

| Run | Change | Success | Average sum reward |
|---|---|---:|---:|
| Baseline | chunk 100 / action steps 100 / batch 4 | 0% (0/20) | 12.43 |
| Temporal ensemble | coeff 0.01 / action steps 1 | 0% (0/20) | **23.30** |
| Smaller chunk | chunk 50 / action steps 50 | 0% (0/20) | 20.17 |
| Larger batch | batch size 8 | 0% (0/20) | 18.90 |

![ACT ablation results](assets/ablation_results.png)

None of the tested settings produced a success on 20 seeds, so there was no defensible “clearly helpful” fix to extend for another 20,000 steps. Temporal ensembling improved average reward the most, but it still did not solve target placement or rotation. The normalization, observation keys, and ACT chunk settings were internally consistent, so the likely next experiments are dataset/augmentation changes, more demonstrations, or a policy/configuration change rather than another blind overnight run. These 20-episode results are small-sample diagnostics, not evidence that any setting is definitively better.

## Long ACT run

A 50-step MPS timing test took 21.4 seconds including startup; steady-state throughput was about 9.8 steps/second. The selected 20,000-step run was estimated at roughly 35–45 minutes and completed in about 50 minutes on MPS, with checkpoints every 1,000 steps. `train_long.sh` uses MPS when available, falls back to CPU at 5,000 steps if MPS fails, resumes from the latest checkpoint, and uses `caffeinate` in background mode.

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

The evaluator writes [`results/learning_curve.csv`](results/learning_curve.csv). The plotter writes [`assets/training_loss.png`](assets/training_loss.png) and [`assets/success_rate_curve.png`](assets/success_rate_curve.png). The checked-in best-checkpoint rollout is [`assets/videos/act_long_best_pusht.mp4`](assets/videos/act_long_best_pusht.mp4).

## Next experiments

### Track A: overnight ACT on MPS

The 20-step probe passed at `batch_size=32` on MPS, and the exact temporal-ensemble configuration also passed. The overnight script uses batch 32, temporal ensembling (`coeff=0.01`, `n_action_steps=1`), and a conservative 60,000-step target; the measured steady-state rate is about 2.8 steps/sec, or roughly six hours with margin for slowdown and checkpoint overhead. Checkpoints are saved every 2,000 steps and the script resumes from the latest checkpoint after interruption. It uses the local log by default. If `WANDB_API_KEY` is exported and the W&B client is installed, it mirrors training loss to W&B; `eval_checkpoints.py` mirrors checkpoint reward metrics when the same key is present.

Start and monitor it:

```bash
./scripts/train_overnight.sh --background
tail -f logs/act_overnight_training.log
find outputs/train/act_pusht_overnight/checkpoints -maxdepth 1 -type d | sort | tail
```

In the morning, evaluate the same 50 seeds and make plots:

```bash
PYTHONPATH="$(pwd)/vendor/lerobot/src:${PYTHONPATH:-}" \
.venv/bin/python scripts/eval_checkpoints.py \
  --checkpoints outputs/train/act_pusht_overnight/checkpoints \
  --results results/act_overnight_learning_curve.csv \
  --episodes 50

PYTHONPATH="$(pwd)/vendor/lerobot/src:${PYTHONPATH:-}" \
.venv/bin/python scripts/plot_results.py \
  --loss-log logs/act_overnight_training.log \
  --results results/act_overnight_learning_curve.csv
```

### Track B: Diffusion Policy on a free Colab GPU

Open [`notebooks/train_diffusion_colab.ipynb`](notebooks/train_diffusion_colab.ipynb) in Colab. Click **Runtime → Change runtime type → T4 GPU** (or the free GPU offered), click **Save**, then run the cells from top to bottom. The first cell mounts Drive and asks for authorization; the install cell clones current LeRobot; the training cell writes `/My Drive/robot-learning-pusht/diffusion_runs` and automatically resumes its latest 5,000-step checkpoint; the final cell evaluates seeds 1000–1049 and downloads `diffusion_eval.csv`. The notebook recommends 10,000–20,000 steps per Colab session, with a rough T4 throughput estimate of 2,000–5,000 steps/hour.

## Project layout

```text
scripts/train_short.sh       # local short training run
scripts/evaluate.py          # reusable evaluation wrapper
notebooks/train_pusht_colab.ipynb
assets/videos/               # representative rollout videos
results_summary.json         # recorded metrics
```

