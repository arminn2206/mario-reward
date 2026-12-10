import gymnasium as gym
import gym_super_mario_bros as gsmb
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from gymnasium.wrappers import (FrameStackObservation, GrayscaleObservation, MaxAndSkipObservation,
                                ResizeObservation, TimeLimit)
from nes_py.wrappers import JoypadSpace

REWARD_TERMS = {
    "sparse": ["completion"],
    "prog": ["progress", "completion"],
    "full": ["progress", "time", "death", "completion"],
}
FLAG_X = 3161
MAX_DECISIONS = 3000


class StickyActions(gym.Wrapper):
    def __init__(self, env, p):
        super().__init__(env)
        self.p = p
        self.last_action = 0

    def reset(self, **kwargs):
        self.last_action = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        if self.np_random.random() < self.p:
            action = self.last_action
        self.last_action = action
        return self.env.step(action)


class RewardVariant(gym.Wrapper):
    def __init__(self, env, variant):
        super().__init__(env)
        self.terms = REWARD_TERMS[variant]

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)
        parts = info["reward_components"]
        return obs, float(sum(parts[t] for t in self.terms)), terminated, truncated, info


def make_env(variant="full", sticky_p=0.25, level="1-1", render_mode=None):
    env = gsmb.make(f"SuperMarioBros-{level}-v0", render_mode=render_mode)
    env = JoypadSpace(env, SIMPLE_MOVEMENT)
    env = StickyActions(env, sticky_p)
    env = RewardVariant(env, variant)
    env = MaxAndSkipObservation(env, skip=4)
    env = TimeLimit(env, max_episode_steps=MAX_DECISIONS)
    env = GrayscaleObservation(env)
    env = ResizeObservation(env, (84, 84))
    return FrameStackObservation(env, stack_size=4)