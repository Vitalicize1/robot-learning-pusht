# Resume bullets

- Built a reproducible imitation-learning benchmark with Hugging Face LeRobot on PushT, training ACT on Apple Silicon MPS and evaluating against the pretrained `lerobot/diffusion_pusht` policy.
- Designed fixed-seed evaluation and rollout failure analysis that measured 80% success for pretrained Diffusion versus 2% (1/50) for a 15,000-step ACT checkpoint, while average ACT reward improved from 6.64 at 100 steps to 27.63.
- Ran controlled ACT ablations across temporal ensembling, action-chunk size, and batch size; temporal ensembling raised average reward to 23.30 on 20 seeds but produced 0/20 successes, leading to documented next experiments rather than an overstated convergence claim.
