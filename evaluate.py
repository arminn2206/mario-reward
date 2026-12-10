from pathlib import Path

import numpy as np
import pandas as pd

from mario_env import FLAG_X, make_env

EVAL_SEEDS = list(range(1000, 1020))


def end_cause(info, terminated, truncated):
    if info["flag_get"]:
        return "flag"
    if truncated:
        return "truncated"
    if info["time"] == 0:
        return "timeout"
    if info["y_viewport"] > 1:
        return "pit"
    return "enemy"


def run_episode(env, act, seed):
    obs, info = env.reset(seed=seed)
    t, done = 0, False
    while not done:
        obs, _, terminated, truncated, info = env.step(act(obs, t))
        t += 1
        done = terminated or truncated
    return {
        "seed": seed,
        "x_max": int(info["x_pos_max"]),
        "progress_pct": 100 * info["x_pos_max"] / FLAG_X,
        "flag": bool(info["flag_get"]),
        "time_left": int(info["time"]),
        "decisions": t,
        "cause": end_cause(info, terminated, truncated),
    }


def baselines(sticky_p=0.25, level="1-1"):
    env = make_env("full", sticky_p, level)
    rows = []
    for seed in EVAL_SEEDS:
        rng = np.random.default_rng(seed)
        rows.append({"policy": "random", **run_episode(env, lambda obs, t: int(rng.integers(7)), seed)})
        rows.append({"policy": "scripted", **run_episode(env, lambda obs, t: 4 if t % 8 < 6 else 3, seed)})
    env.close()
    return pd.DataFrame(rows)


def summarize(df, by):
    return df.groupby(by).agg(
        episodes=("flag", "size"),
        flags=("flag", "sum"),
        x_mean=("x_max", "mean"),
        x_sd=("x_max", "std"),
        x_min=("x_max", "min"),
        x_max=("x_max", "max"),
        progress_pct=("progress_pct", "mean"),
    ).round(1)


if __name__ == "__main__":
    Path("results").mkdir(exist_ok=True)
    df = baselines()
    df.to_csv("results/baselines.csv", index=False)
    print(summarize(df, "policy"))
    print()
    print(pd.crosstab(df["policy"], df["cause"]))