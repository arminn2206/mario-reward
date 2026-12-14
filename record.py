import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from stable_baselines3 import PPO

from evaluate import end_cause
from mario_env import make_env


def record(run, seed, level="1-1", sticky_p=0.25, steps=3_000_000):
    torch.set_num_threads(1)
    zero = {"learning_rate": 0.0, "lr_schedule": lambda _: 0.0, "clip_range": lambda _: 0.0}
    model = PPO.load(Path("checkpoints") / run / f"ppo_{steps}_steps.zip", device="cpu", custom_objects=zero)
    env = make_env("full", sticky_p, level, render_mode="rgb_array")
    torch.manual_seed(seed)
    obs, info = env.reset(seed=seed)
    frames, actions, done = [env.render().copy()], [], False
    while not done:
        actions.append(int(model.predict(obs, deterministic=False)[0]))
        obs, _, terminated, truncated, info = env.step(actions[-1])
        frames.append(env.render().copy())
        done = terminated or truncated
    env.close()
    out = Path("videos") / f"{run}_{level}_p{sticky_p}_seed{seed}.mp4"
    out.parent.mkdir(exist_ok=True)
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), 15, (2 * w, 2 * h))
    for f in frames:
        writer.write(cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2BGR), (2 * w, 2 * h), interpolation=cv2.INTER_NEAREST))
    writer.release()
    print(f"{out}: {end_cause(info, terminated, truncated)}, x_max={info['x_pos_max']}, decisions={len(frames) - 1}")
    shares = np.bincount(actions, minlength=len(SIMPLE_MOVEMENT)) / len(actions)
    print("  actions chosen: " + ", ".join(f"{'+'.join(a)} {100 * s:.0f}%" for a, s in zip(SIMPLE_MOVEMENT, shares)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("seed", type=int)
    parser.add_argument("--level", default="1-1")
    parser.add_argument("--sticky", type=float, default=0.25)
    args = parser.parse_args()
    record(args.run, args.seed, args.level, args.sticky)
