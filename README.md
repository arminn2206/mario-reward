# Reward design for PPO in Super Mario Bros World 1-1

Course project, Reinforcement Learning, ETF Sarajevo. Author: Armin Memišević (20016).

**Question:** how does the reward definition change what a PPO agent learns in World 1-1 under sticky actions?
Three rewards are compared, built from the environment's own per-frame reward terms:

| Variant | Reward terms | Meaning |
|---|---|---|
| `sparse` | completion | +50 only when the flag is reached |
| `prog` | progress + completion | reward for new rightward progress, plus the flag |
| `full` | progress + time + death + completion | adds −1 per clock tick and −25 on death |

All rewards are multiplied by 0.1 before training (same constant for every variant).

## Main results (3M steps, 5 seeds per variant, 20 evaluation episodes per seed)

| Condition | R_full completion | R_prog completion | R_sparse completion |
|---|---|---|---|
| World 1-1, sticky p=0.25 (training condition) | 53 ± 28 % | 71 ± 14 % | 0 % |
| Same, greedy actions (most likely action) | 37 ± 22 % | 57 ± 16 % | 0 % |
| World 1-1, sticky p=0.5 | 21 ± 15 % | 35 ± 15 % | 0 % |
| World 1-2 (never seen in training) | 0 % | 0 % | 0 % |

Baselines on World 1-1: random policy and fixed "run and jump" script both complete 0 % (furthest x 646 and 1515; flag at x = 3161).
R_full vs R_prog at the final checkpoint: exact permutation test p = 0.29 (World 1-1, sampled) and p = 0.16 (greedy), not significant with 5 seeds.
Full tables: `results/summary.csv`, `results/stats.csv`. Figures: `figures/`.

## Setup (Windows 11, tested)

Requires Python 3.13 and an NVIDIA GPU with a recent driver (CPU works, slower).

```
py -3.13 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
pip install -r requirements.txt
python check_install.py
python test_env.py
```

Install PyTorch **before** `requirements.txt`, otherwise pip installs the CPU-only build.
`check_install.py` must end with `ALL CHECKS PASSED`; `test_env.py` with `ALL ENVIRONMENT TESTS PASSED`.

## Reproducing everything

| Step | Command | Output |
|---|---|---|
| Baselines | `python evaluate.py` | `results/baselines.csv` |
| Train one run | `python train.py --variant full --seed 0` | `checkpoints/full_s0/`, `results/train/full_s0/` |
| Train all 15 runs | `full_s0` with the command above, then `run_all.bat` (the other 14) | |
| Atari-settings comparison | `python train.py --variant full --seed 0 --hparams zoo --name zoo_full_s0` (seeds 0-2) | |
| Evaluate checkpoints | `python evaluate.py full_s0 prog_s0 ...` | `results/eval/1-1_p0.25/<run>.csv` |
| Robustness | add `--sticky 0.5` or `--level 1-2` | `results/eval/1-1_p0.5/`, `results/eval/1-2_p0.25/` |
| Greedy evaluation of final agents | add `--greedy --steps 3000000` | `results/eval/1-1_p0.25_greedy/` |
| Tables, statistics, figures | `python analyze.py` | `results/summary.csv`, `stats.csv`, `sample_efficiency.csv`, `figures/*.png` |
| Videos | `python record.py prog_s4 1000` (add `--level 1-2`) | `videos/*.mp4`; also prints the share of each action in the episode |
| Reward-scale check (diagnostic, not stored) | `python train.py --variant full --seed 0 --steps 30720 --reward-scale 1.0 --name scale1_s0` (and seed 1; compare with `--reward-scale 0.1`) | `results/train/<name>/progress.csv` (`train/entropy_loss`) |

One training run took 2.3-3.3 h (253-365 steps/s) on an RTX 4060 Laptop GPU with a Ryzen 7 7435HS, 8 parallel environments.
Evaluating all checkpoints of 15 runs takes about 15-40 min per condition.

## Files

| File | Purpose |
|---|---|
| `mario_env.py` | Environment: sticky actions, reward variants, frame skip, time limit, 84×84 grayscale, 4-frame stack |
| `train.py` | PPO training (Stable-Baselines3), checkpoints every 250k steps |
| `evaluate.py` | Baselines, checkpoint evaluation, end-cause classification (flag / enemy / pit / timeout / truncated) |
| `analyze.py` | Aggregate tables (incl. time left at the flag), permutation tests, figures (learning curves, robustness, end causes, death locations, settings comparison) |
| `record.py` | Replays one evaluation episode and saves it as MP4 |
| `test_env.py` | Checks reward wrappers against the game's own reward terms, seed reproducibility, and that the in-game clock ends a standing-still episode after 2,005 decisions |
| `check_install.py` | Checks versions, GPU and the emulator |
| `results/` | Raw per-episode evaluation results, training logs, aggregate tables |

Checkpoints (~20 MB each) and videos are not in the repository.

## Environment details

- `gym-super-mario-bros` 9.1.0, `SuperMarioBros-1-1-v0`, `SIMPLE_MOVEMENT` (7 actions).
- Sticky actions: on every frame, with probability p = 0.25 the previous action is repeated (Machado et al., 2018). Applied per frame, inside the 4-frame skip.
- Frame skip 4 (rewards summed, last two frames max-pooled), 84×84 grayscale, stack of 4 frames.
- Episode ends at the flag, at Mario's death, or when the in-game clock reaches 0 (about 2,005 decisions; the game treats this as a death). A 3,000-decision limit exists as a backstop and is never reached in World 1-1.

## PPO settings

| Setting | Main runs (`--hparams mario`) | Atari comparison (`--hparams zoo`) |
|---|---|---|
| Parallel envs × steps per env | 8 × 128 | 8 × 128 |
| Epochs / minibatch size | 8 / 64 | 4 / 256 |
| Learning rate | 2.5e-4 constant | 2.5e-4 → 0 linear |
| Clip range | 0.2 constant | 0.1 → 0 linear |
| Discount γ / GAE λ | 0.9 / 0.95 | 0.99 / 0.95 |
| Entropy / value coefficient | 0.01 / 0.5 | 0.01 / 0.5 |
| Max gradient norm | 0.5 | 0.5 |
| Policy | `CnnPolicy` (Nature CNN) | same |
| Budget | 3,000,320 steps | same |

The Mario settings follow the documented World 1-1 settings of the Mario-PPO project (github.com/alirezakazemipour/Mario-PPO). The Atari settings (rl-baselines3-zoo) reached 0 % completion in 3M steps on 3 seeds, which is why they were replaced; see `figures/hyperparameter_comparison.png`.

## Seeds and evaluation protocol

- Training seed `s` (0-4) sets the network initialisation; the 8 training environments use seeds `100·s + 0…7`.
- Evaluation uses seeds 1000-1019 for every policy (same sticky-action randomness for all policies).
- Main evaluation: actions are **sampled** from the learned policy with fixed seeds (rl-baselines3-zoo practice for Atari). This stochasticity is part of the evaluated policy; no extra exploration is added.
- Greedy evaluation (most likely action) of all 15 final agents is reported as well. It gives lower completion (R_full 37 %, R_prog 57 %, R_sparse 0 %), mainly because greedy policies get stuck at obstacles until the clock runs out (17-18 % of episodes vs. ≤ 1 % when sampled). The ranking of the reward variants is the same under both protocols.
- Metrics per checkpoint: completion rate, furthest x, end cause; mean ± SD across the 5 seeds.
- Evaluation is exactly reproducible (CPU, fixed seeds): re-running `evaluate.py` on the same checkpoints gives identical CSVs. Training ran on a GPU, where PyTorch does not guarantee bit-identical results, so re-training with the same seed can give somewhat different agents.

## Changes from the approved proposal

| Proposal | Final | Reason |
|---|---|---|
| Rewards as defined | Same, × 0.1 | Without scaling, policy entropy collapsed to ~0 within 30k steps in 2/2 test seeds |
| rl-baselines3-zoo Atari settings | Mario-PPO settings (table above) | Atari settings: 0 % completion after 3M steps (3 seeds) |
| Discount γ = 0.99 (horizon ≈ 100 decisions) | γ = 0.9 (horizon ≈ 10 decisions), part of the Mario-PPO settings | Same reason; consequence: the flag reward of R_sparse is discounted to almost nothing unless the flag is within a few decisions |
| Greedy evaluation | Sampled actions (main) + greedy (also reported) | Greedy agents get stuck at obstacles much more often (timeouts 17-18 % vs ≤ 1 %); both are reported, same ranking |
| Truncation at 3,000 decisions | Unchanged, but the in-game clock ends episodes first | Measured: clock runs out after 2,005 decisions |

## Software versions

Python 3.13.17, torch 2.15.0+cu132, stable-baselines3 2.9.2, gymnasium 1.4.0, gym-super-mario-bros 9.1.0, nes-py 9.0.1, numpy 2.5.5, opencv-python 5.1.0.95, pandas 3.1.2, matplotlib 3.11.2.

## References

- Schulman et al., *Proximal Policy Optimization Algorithms*, 2017.
- Machado et al., *Revisiting the Arcade Learning Environment*, JAIR 2018 (sticky actions).
- Raffin et al., *Stable-Baselines3*, JMLR 2021; rl-baselines3-zoo.
- Kauten, *gym-super-mario-bros*, GitHub.
- Kazemipour, *Mario-PPO*, GitHub.
