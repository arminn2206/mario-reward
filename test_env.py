import gymnasium as gym
import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv

from mario_env import REWARD_TERMS, RewardVariant, make_env


class FrameLog(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.frames = []

    def step(self, action):
        out = self.env.step(action)
        info = out[4]
        parts = info["reward_components"]
        assert abs(sum(parts.values()) - info["reward_total_unclipped"]) < 1e-6
        self.frames.append(parts)
        return out


def scripted(t):
    return 4 if t % 8 < 6 else 3


def run_logged(variant, seed=0):
    env = make_env(variant)
    layer = env
    while not isinstance(layer, RewardVariant):
        layer = layer.env
    layer.env = log = FrameLog(layer.env)
    obs, _ = env.reset(seed=seed)
    total, t, done = 0.0, 0, False
    while not done:
        obs, r, terminated, truncated, info = env.step(scripted(t))
        total += r
        t += 1
        done = terminated or truncated
    expected = sum(f[k] for f in log.frames for k in REWARD_TERMS[variant])
    env.close()
    return total, expected, t, info, obs


def episode_ends(seed, steps=1500):
    venv = DummyVecEnv([make_env, make_env])
    venv.seed(seed)
    venv.reset()
    rng = np.random.default_rng(0)
    ends = []
    for _ in range(steps):
        _, _, dones, infos = venv.step(rng.integers(7, size=2))
        ends += [int(i["x_pos"]) for i, d in zip(infos, dones) if d]
    venv.close()
    return ends


env = make_env()
print("observation space:", env.observation_space.shape, env.observation_space.dtype, "| actions:", env.action_space)
assert env.observation_space.shape == (4, 84, 84)
env.close()

final_x = set()
for variant in REWARD_TERMS:
    total, expected, t, info, obs = run_logged(variant)
    print(f"{variant:6s} return={total:9.2f}  expected={expected:9.2f}  decisions={t}  x={info['x_pos']}  died={info['death']}")
    assert abs(total - expected) < 1e-6 and obs.shape == (4, 84, 84)
    final_x.add((t, info["x_pos"]))
assert len(final_x) == 1

a, b, c = episode_ends(0), episode_ends(0), episode_ends(1)
print("seed 0, run 1 episode-end x:", a)
print("seed 0, run 2 episode-end x:", b)
print("seed 1        episode-end x:", c)
assert a == b and a != c and len(a) >= 4

env = make_env(sticky_p=0.0)
env.reset(seed=0)
t, done = 0, False
while not done:
    _, _, terminated, truncated, info = env.step(scripted(t))
    t += 1
    done = terminated or truncated
print("scripted policy without sticky actions reaches x =", info["x_pos_max"])
assert info["x_pos_max"] == 1804
env = make_env("full", sticky_p=0.0)
env.reset(seed=0)
total, t, done = 0.0, 0, False
while not done:
    _, r, terminated, truncated, info = env.step(0)
    total += r
    t += 1
    done = terminated or truncated
print(f"standing still: clock ends the episode after {t} decisions, time left {info['time']}, R_full return {total:.0f}")
assert terminated and not truncated and info["time"] == 0 and t == 2005 and total == -425
print("ALL ENVIRONMENT TESTS PASSED")
