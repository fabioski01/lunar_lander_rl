"""Make the README figures and tables from results/."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAMES = {"dqn_no_target": "DQN, no target network", "dqn": "DQN", "double_dqn": "Double DQN"}
COLORS = {"dqn_no_target": "#8c6d1f", "dqn": "#2a78d6", "double_dqn": "#c2410c"}
MARKERS = {"dqn_no_target": "^", "dqn": "s", "double_dqn": "o"}
CONDITIONS = {0: "Trained in calm", 15: "Trained in wind (power 15)"}
SOLVED = 200


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.axhline(SOLVED, color="#777777", linewidth=1, linestyle="--")


def plot_training(runs):
    grid = np.arange(20_000, 400_001, 5_000)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for ax, (wind, title) in zip(axes, CONDITIONS.items()):
        for variant, name in NAMES.items():
            curves = []
            for path in sorted(runs.glob(f"{variant}_wind{wind}_seed*.json")):
                with open(path) as f:
                    run = json.load(f)
                ends, scores = np.array(run["episode_ends"]), np.array(run["scores"])
                curves.append([scores[max(0, k - 100):k].mean() for k in np.searchsorted(ends, grid, "right")])
            curves = np.array(curves)
            ax.plot(grid / 1000, curves.mean(0), color=COLORS[variant], label=name, linewidth=2)
            ax.fill_between(grid / 1000, curves.min(0), curves.max(0), color=COLORS[variant], alpha=0.13, linewidth=0)
        style(ax)
        ax.set_title(title)
        ax.set_xlabel("Environment steps (thousands)")
    axes[0].set_ylabel("Reward, mean of last 100 episodes")
    axes[0].legend(frameon=False, loc="lower right")
    fig.savefig("figures/training.png", dpi=160)


def seed_means(rows, variant, train_wind, test_wind, fn=np.mean):
    return np.array([fn(np.array(r["scores"])) for r in rows if r["variant"] == variant
                     and r["train_wind"] == train_wind and r["test_wind"] == test_wind])


def plot_wind(rows, winds):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for ax, (train_wind, title) in zip(axes, CONDITIONS.items()):
        for k, (variant, name) in enumerate(NAMES.items()):
            data = [seed_means(rows, variant, train_wind, w) for w in winds]
            x = np.array(winds) + (k - 1) * 0.5
            ax.plot(x, [d.mean() for d in data], color=COLORS[variant], marker=MARKERS[variant], label=name, linewidth=2)
            for xi, d in zip(x, data):
                ax.scatter([xi] * len(d), d, color=COLORS[variant], s=12, alpha=0.4, linewidths=0)
        style(ax)
        ax.set_title(title)
        ax.set_xticks(winds)
        ax.set_xlabel("Wind power during the test")
    axes[0].set_ylabel("Mean reward over 100 test episodes")
    axes[0].legend(frameon=False, loc="lower left")
    fig.savefig("figures/wind_robustness.png", dpi=160)


def print_tables(rows, winds):
    for label, fn in (("Mean reward", np.mean), ("Episodes scoring 200 or more (%)", lambda s: 100 * (s >= SOLVED).mean())):
        print(f"\n{label}: mean ± standard deviation over seeds\n")
        print("| Agent | Trained in | " + " | ".join(f"Wind {w}" for w in winds) + " |")
        print("|---|---|" + "---|" * len(winds))
        for train_wind in CONDITIONS:
            for variant, name in NAMES.items():
                cells = [seed_means(rows, variant, train_wind, w, fn) for w in winds]
                print(f"| {name} | {'wind' if train_wind else 'calm'} | "
                      + " | ".join(f"{c.mean():.0f} ± {c.std(ddof=1):.0f}" for c in cells) + " |")


def main():
    Path("figures").mkdir(exist_ok=True)
    with open("results/evaluation.json") as f:
        rows = json.load(f)
    winds = sorted({r["test_wind"] for r in rows})
    plot_training(Path("results/runs"))
    plot_wind(rows, winds)
    print_tables(rows, winds)


if __name__ == "__main__":
    main()
