import platform
import time
from importlib.metadata import version

import torch
import gym_super_mario_bros as gsmb
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from nes_py.wrappers import JoypadSpace

print("Python", platform.python_version(), "on", platform.system())
for name in ["gym-super-mario-bros", "nes-py", "gymnasium", "stable-baselines3", "numpy",
             "torch", "opencv-python", "pandas", "matplotlib"]:
    print(f"  {name:22s} {version(name)}")

print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    x = torch.ones(1000, 1000, device="cuda")
    print("GPU test (should be 1000.0):", (x @ x)[0, 0].item())

env = JoypadSpace(gsmb.make("SuperMarioBros-1-1-v0"), SIMPLE_MOVEMENT)
obs, info = env.reset(seed=0)
for frame in range(1, 1001):
    obs, reward, terminated, truncated, info = env.step(3)
    parts = info["reward_components"]
    assert abs(sum(parts.values()) - info["reward_total_unclipped"]) < 1e-6
    if terminated or truncated:
        break
print(f"Mario test: {frame} frames, x_pos={info['x_pos']}, died={terminated}, obs shape={obs.shape}")

env.reset(seed=0)
start, n = time.time(), 0
while time.time() - start < 5:
    _, _, terminated, truncated, _ = env.step(n % 7)
    n += 1
    if terminated or truncated:
        env.reset()
print(f"Emulator speed: {n / (time.time() - start):.0f} frames/s on one CPU core")
env.close()
print("ALL CHECKS PASSED")