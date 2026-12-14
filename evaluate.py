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


def evaluate_checkpoint(path, sticky_p=0.25, level="1-1", greedy=False):
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(1)
    zero = {"learning_rate": 0.0, "lr_schedule": lambda _: 0.0, "clip_range": lambda _: 0.0}
    model = PPO.load(path, device="cpu", custom_objects=zero)
    env = make_env("full", sticky_p, level)
    act = lambda obs, t: int(model.predict(obs, deterministic=greedy)[0])
    steps = int(Path(path).stem.split("_")[1])
    rows = []
    for s in EVAL_SEEDS:
        torch.manual_seed(s)
        rows.append({"run": Path(path).parent.name, "steps": steps, **run_episode(env, act, s)})
    env.close()
    return rows


def evaluate_runs(runs, sticky_p, level, workers, greedy=False, steps=None):
    from multiprocessing import Pool
    out_dir = Path("results/eval") / f"{level}_p{sticky_p}{'_greedy' if greedy else ''}"
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [r for r in runs if not (out_dir / f"{r}.csv").exists()]
    pattern = f"ppo_{steps}_steps.zip" if steps else "ppo_*_steps.zip"
    tasks = [(str(p), sticky_p, level, greedy) for r in todo for p in Path("checkpoints", r).glob(pattern)]
    with Pool(workers) as pool:
        rows = [row for chunk in pool.starmap(evaluate_checkpoint, tasks) for row in chunk]
    if rows:
        df = pd.DataFrame(rows).sort_values(["run", "steps", "seed"])
        for run, part in df.groupby("run"):
            part.to_csv(out_dir / f"{run}.csv", index=False)
    return pd.concat([pd.read_csv(out_dir / f"{r}.csv") for r in runs])


if __name__ == "__main__":
    import argparse
    import os
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="*")
    parser.add_argument("--sticky", type=float, default=0.25)
    parser.add_argument("--level", default="1-1")
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()
    Path("results").mkdir(exist_ok=True)
    if not args.runs:
        df = baselines()
        df.to_csv("results/baselines.csv", index=False)
        print(summarize(df, "policy"))
        print()
        print(pd.crosstab(df["policy"], df["cause"]))
    else:
        df = evaluate_runs(args.runs, args.sticky, args.level, args.workers, args.greedy, args.steps)
        df["completion_pct"] = 100 * df["flag"]
        table = df.pivot_table(index="steps", columns="run", values=["completion_pct", "x_max"], aggfunc="mean").round(0)
        print(table.to_string())
        last = df[df["steps"] == df["steps"].max()]
        print("\nFinal checkpoint, end causes:")
        print(pd.crosstab(last["run"], last["cause"]))
