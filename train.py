import argparse
from functools import partial
from pathlib import Path

from gymnasium.wrappers import TransformReward
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

from mario_env import REWARD_TERMS, make_env

CHECKPOINT_EVERY = 250_000


def linear(start):
    return lambda progress_remaining: progress_remaining * start


HPARAMS = {
    "zoo": dict(n_steps=128, n_epochs=4, batch_size=256, learning_rate=linear(2.5e-4), clip_range=linear(0.1),
                ent_coef=0.01, vf_coef=0.5, gamma=0.99, gae_lambda=0.95, max_grad_norm=0.5),
    "mario": dict(n_steps=128, n_epochs=8, batch_size=64, learning_rate=2.5e-4, clip_range=0.2,
                  ent_coef=0.01, vf_coef=0.5, gamma=0.9, gae_lambda=0.95, max_grad_norm=0.5),
}


def make_train_env(variant, scale):
    return TransformReward(make_env(variant), lambda r: r * scale)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=list(REWARD_TERMS), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=3_000_000)
    parser.add_argument("--reward-scale", type=float, default=0.1)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--hparams", choices=list(HPARAMS), default="mario")
    parser.add_argument("--name", default=None)
    args = parser.parse_args()

    name = args.name or f"{args.variant}_s{args.seed}"
    log_dir = Path("results/train") / name
    ckpt_dir = Path("checkpoints") / name
    log_dir.mkdir(parents=True, exist_ok=True)

    env_fn = partial(make_train_env, args.variant, args.reward_scale)
    venv = VecMonitor(SubprocVecEnv([env_fn] * args.n_envs), str(log_dir), info_keywords=("x_pos_max", "flag_get"))
    model = PPO("CnnPolicy", venv, **HPARAMS[args.hparams], seed=args.seed, verbose=1)
    venv.seed(100 * args.seed)
    model.set_logger(configure(str(log_dir), ["stdout", "csv"]))
    model.save(ckpt_dir / "ppo_0_steps")
    model.learn(
        args.steps,
        callback=CheckpointCallback(max(CHECKPOINT_EVERY // args.n_envs, 1), str(ckpt_dir), name_prefix="ppo"),
        log_interval=10,
    )
    model.save(ckpt_dir / "ppo_final")
    venv.close()