from itertools import combinations
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

VARIANTS = ["full", "prog", "sparse"]
LABELS = {"full": "R_full", "prog": "R_prog", "sparse": "R_sparse", "zoo_full": "R_full (Atari settings)"}
COLORS = {"full": "#257de0", "prog": "#f47230", "sparse": "#00b894", "zoo_full": "#8c8c8c"}
CAUSE_COLORS = {"flag": "#257de0", "enemy": "#f47230", "pit": "#00b894", "timeout": "#f2a600"}
CONDITIONS = {"1-1_p0.25": "World 1-1, sticky p=0.25", "1-1_p0.25_greedy": "World 1-1, p=0.25, greedy actions",
              "1-1_p0.5": "World 1-1, sticky p=0.5", "1-2_p0.25": "World 1-2 (unseen), p=0.25"}
FINAL = 3_000_000
CONDITIONS = {k: v for k, v in CONDITIONS.items() if (Path("results/eval") / k).exists()}
OUT = Path("results")
FIG = Path("figures")


def load(condition):
    files = sorted((OUT / "eval" / condition).glob("*.csv"))
    df = pd.concat([pd.read_csv(f) for f in files])
    df["variant"] = df["run"].str.rsplit("_s", n=1).str[0]
    df["completion"] = 100 * df["flag"]
    return df


def per_run(df):
    return df.groupby(["variant", "run", "steps"], as_index=False)[["completion", "x_max"]].mean()


def permutation_p(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    pooled = np.concatenate([a, b])
    observed = abs(a.mean() - b.mean())
    diffs = [abs(pooled[list(i)].mean() - np.delete(pooled, list(i)).mean()) for i in combinations(range(len(pooled)), len(a))]
    return float(np.mean(np.array(diffs) >= observed - 1e-12))


def summary_tables():
    rows, stats = [], []
    for cond, title in CONDITIONS.items():
        episodes = load(cond)
        runs = per_run(episodes)
        final = runs[runs["steps"] == FINAL]
        flags = episodes[(episodes["steps"] == FINAL) & episodes["flag"]]
        last3 = runs[runs["steps"] >= FINAL - 500_000].groupby(["variant", "run"], as_index=False)[["completion", "x_max"]].mean()
        for v in VARIANTS + ["zoo_full"]:
            f = final[final["variant"] == v]
            if f.empty:
                continue
            rows.append({"condition": title, "policy": LABELS[v], "seeds": len(f),
                         "completion_mean": f["completion"].mean(), "completion_sd": f["completion"].std(),
                         "x_mean": f["x_max"].mean(), "x_sd": f["x_max"].std(),
                         "flag_episodes": int((flags["variant"] == v).sum()),
                         "time_left_at_flag_mean": flags.loc[flags["variant"] == v, "time_left"].mean(),
                         "time_left_at_flag_sd": flags.loc[flags["variant"] == v, "time_left"].std()})
        bases = [("final checkpoint (primary)", final)]
        if runs["steps"].nunique() > 1:
            bases.append(("mean of last 3 checkpoints (secondary, chosen after seeing data)", last3))
        for label, data in bases:
            a, b = data[data["variant"] == "full"], data[data["variant"] == "prog"]
            for metric in ["completion", "x_max"]:
                stats.append({"condition": title, "comparison": "R_full vs R_prog", "basis": label, "metric": metric,
                              "R_full_mean": a[metric].mean(), "R_prog_mean": b[metric].mean(),
                              "permutation_p": permutation_p(a[metric], b[metric])})
    base = pd.read_csv(OUT / "baselines.csv")
    for p, g in base.groupby("policy"):
        rows.append({"condition": CONDITIONS["1-1_p0.25"], "policy": f"{p} baseline", "seeds": 1,
                     "completion_mean": 100 * g["flag"].mean(), "completion_sd": np.nan,
                     "x_mean": g["x_max"].mean(), "x_sd": np.nan})
    return pd.DataFrame(rows).round(1), pd.DataFrame(stats).round(3)


def sample_efficiency():
    runs = per_run(load("1-1_p0.25"))
    out = []
    for run, g in runs[runs["variant"].isin(VARIANTS)].groupby("run"):
        hit = g[g["completion"] >= 50]["steps"]
        out.append({"run": run, "variant": g["variant"].iloc[0], "first_step_with_50pct_completion": int(hit.min()) if len(hit) else None})
    return pd.DataFrame(out)


def band(ax, g, metric, v, label):
    m = g.groupby("steps")[metric].agg(["mean", "std"]).reset_index()
    x = m["steps"] / 1e6
    ax.plot(x, m["mean"], color=COLORS[v], lw=2, label=label)
    lo, hi = m["mean"] - m["std"].fillna(0), m["mean"] + m["std"].fillna(0)
    if metric == "completion":
        lo, hi = lo.clip(0, 100), hi.clip(0, 100)
    ax.fill_between(x, lo, hi, color=COLORS[v], alpha=0.15, lw=0)
    ax.annotate(label, (x.iloc[-1], m["mean"].iloc[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color="#333333")


def style(ax, ylabel):
    ax.set_xlabel("Training steps (millions)")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)


def learning_curves():
    runs = per_run(load("1-1_p0.25"))
    base = pd.read_csv(OUT / "baselines.csv").groupby("policy")["x_max"].mean()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for v in VARIANTS:
        g = runs[runs["variant"] == v]
        band(axes[0], g, "completion", v, LABELS[v])
        band(axes[1], g, "x_max", v, LABELS[v])
    for name, val in base.items():
        axes[1].axhline(val, color="#9c9c9c", ls="--", lw=1)
        axes[1].annotate(f"{name} baseline", (0, val), xytext=(2, 3), textcoords="offset points", fontsize=8, color="#666666")
    style(axes[0], "Level completion (%)")
    style(axes[1], "Furthest x reached")
    axes[0].set_title("Completion rate, mean ± SD over 5 seeds", fontsize=11, loc="left")
    axes[1].set_title("Furthest position, mean ± SD over 5 seeds", fontsize=11, loc="left")
    axes[0].legend(frameon=False, loc="upper left")
    for ax in axes:
        ax.set_xlim(0, 3.45)
    fig.tight_layout()
    fig.savefig(FIG / "learning_curves.png", dpi=200)
    plt.close(fig)


def hparam_comparison():
    runs = per_run(load("1-1_p0.25"))
    runs = runs[runs["run"].isin(["full_s0", "full_s1", "full_s2", "zoo_full_s0", "zoo_full_s1", "zoo_full_s2"])]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    band(ax, runs[runs["variant"] == "full"], "completion", "full", "Mario settings (seeds 0-2)")
    band(ax, runs[runs["variant"] == "zoo_full"], "completion", "zoo_full", "Atari settings (seeds 0-2)")
    style(ax, "Level completion (%)")
    ax.set_title("R_full: Atari (zoo) vs Mario PPO settings, mean ± SD", fontsize=11, loc="left")
    ax.legend(frameon=False, loc="upper left")
    ax.set_xlim(0, 3.9)
    fig.tight_layout()
    fig.savefig(FIG / "hyperparameter_comparison.png", dpi=200)
    plt.close(fig)


def robustness():
    fig, axes = plt.subplots(1, 2, figsize=(4 * len(CONDITIONS), 4.5))
    width = 0.26
    for j, metric in enumerate(["completion", "x_max"]):
        ax = axes[j]
        for i, v in enumerate(VARIANTS):
            means, sds = [], []
            for cond in CONDITIONS:
                f = per_run(load(cond))
                f = f[(f["steps"] == FINAL) & (f["variant"] == v)][metric]
                means.append(f.mean())
                sds.append(f.std())
            pos = np.arange(len(CONDITIONS)) + (i - 1) * width
            bars = ax.bar(pos, means, width - 0.03, yerr=sds, color=COLORS[v], label=LABELS[v],
                          error_kw={"ecolor": "#555555", "lw": 1, "capsize": 3})
            ax.bar_label(bars, labels=[f"{m:.0f}" for m in means], padding=2, fontsize=8, color="#333333")
        ax.set_xticks(np.arange(len(CONDITIONS)), [c.replace(", ", "\n") for c in CONDITIONS.values()])
        ax.set_ylabel("Level completion (%)" if metric == "completion" else "Furthest x reached")
        ax.grid(axis="y", color="#e5e5e5", lw=0.8)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
    axes[0].set_title("Completion at 3M steps, mean ± SD over 5 seeds", fontsize=11, loc="left")
    axes[1].set_title("Furthest x at 3M steps (x is level-specific)", fontsize=11, loc="left")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "robustness.png", dpi=200)
    plt.close(fig)


def failure_causes():
    fig, axes = plt.subplots(1, len(CONDITIONS), figsize=(4.4 * len(CONDITIONS), 4.2), sharey=True)
    for ax, (cond, title) in zip(axes, CONDITIONS.items()):
        df = load(cond)
        df = df[(df["steps"] == FINAL) & df["variant"].isin(VARIANTS)]
        shares = pd.crosstab(df["variant"], df["cause"], normalize="index").reindex(VARIANTS).fillna(0) * 100
        bottom = np.zeros(len(VARIANTS))
        for cause, color in CAUSE_COLORS.items():
            vals = shares[cause].values if cause in shares else np.zeros(len(VARIANTS))
            ax.bar([LABELS[v] for v in VARIANTS], vals, 0.6, bottom=bottom, color=color, label=cause, edgecolor="white", lw=2)
            for k, val in enumerate(vals):
                if val >= 8:
                    ax.text(k, bottom[k] + val / 2, f"{val:.0f}%", ha="center", va="center", fontsize=8, color="#111111")
            bottom += vals
        ax.set_title(title, fontsize=10, loc="left")
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("Share of evaluation episodes (%)")
    axes[-1].legend(frameon=False, bbox_to_anchor=(1.0, 1.0), loc="upper left", title="Episode ended by")
    fig.tight_layout()
    fig.savefig(FIG / "failure_causes.png", dpi=200)
    plt.close(fig)


def death_locations():
    df = load("1-1_p0.25")
    df = df[(df["steps"] == FINAL) & ~df["flag"] & df["variant"].isin(VARIANTS)]
    bins = np.arange(0, 3300, 100)
    fig, axes = plt.subplots(3, 1, figsize=(11, 6.5), sharex=True, sharey=True)
    for ax, v in zip(axes, VARIANTS):
        g = df[df["variant"] == v]
        bottom = np.zeros(len(bins) - 1)
        for cause in ["enemy", "pit", "timeout"]:
            counts, _ = np.histogram(g.loc[g["cause"] == cause, "x_max"], bins)
            ax.bar(bins[:-1] + 50, counts, 92, bottom=bottom, color=CAUSE_COLORS[cause], label=cause)
            bottom += counts
        ax.set_title(f"{LABELS[v]}: {len(g)} failed episodes of 100", fontsize=10, loc="left")
        ax.set_ylabel("Episodes")
        ax.grid(axis="y", color="#e5e5e5", lw=0.8)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
    axes[-1].set_xlabel("Furthest x reached before the episode ended (flag at x = 3161)")
    axes[0].legend(frameon=False, title="Episode ended by", loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "death_locations.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    table, stats = summary_tables()
    eff = sample_efficiency()
    table.to_csv(OUT / "summary.csv", index=False)
    stats.to_csv(OUT / "stats.csv", index=False)
    eff.to_csv(OUT / "sample_efficiency.csv", index=False)
    learning_curves()
    hparam_comparison()
    robustness()
    failure_causes()
    death_locations()
    pd.set_option("display.width", 200)
    print(table.to_string(index=False))
    print()
    print(stats.to_string(index=False))
    print()
    print(eff.to_string(index=False))
    print("\nFigures saved to", FIG.resolve())
