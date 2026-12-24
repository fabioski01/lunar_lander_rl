"""Test every trained agent on the same new episodes at several wind strengths.

The policy is greedy (no exploration) and the network is the last one of training,
not the best one, so nothing is selected on the test episodes.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from agents import Agent
from lander_env import make_env

WINDS = (0, 5, 10, 15, 20)
FIRST_TEST_SEED = 10_000


def evaluate(agent, wind, episodes):
    env = make_env(wind)
    scores = []
    for i in range(episodes):
        state, _ = env.reset(seed=FIRST_TEST_SEED + i)
        score, done = 0.0, False
        while not done:
            state, reward, terminated, truncated, _ = env.step(agent.choose_action(state))
            score += reward
            done = terminated or truncated
        scores.append(float(score))
    env.close()
    return scores


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default="results/runs")
    p.add_argument("--out", default="results/evaluation.json")
    p.add_argument("--episodes", type=int, default=100)
    a = p.parse_args()

    torch.set_num_threads(1)
    rows = []
    for path in sorted(Path(a.runs).glob("*.pt")):
        with open(path.with_suffix(".json")) as f:
            config = json.load(f)["config"]
        agent = Agent.load_model(path)
        for wind in WINDS:
            scores = evaluate(agent, wind, a.episodes)
            rows.append({"variant": config["variant"], "train_wind": config["wind"],
                         "seed": config["seed"], "test_wind": wind, "scores": scores})
        print(path.stem, [round(float(np.mean(r["scores"]))) for r in rows[-len(WINDS):]], flush=True)
    with open(a.out, "w") as f:
        json.dump(rows, f)


if __name__ == "__main__":
    main()
