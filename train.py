"""Train one agent.

    python train.py --variant double_dqn --wind 0 --seed 0
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from agents import VARIANTS, Agent
from lander_env import make_env

LEARN_EVERY = 4        # environment steps per learning step
EPSILON_END = 0.01


def epsilon_at(step, decay_steps):
    """Linear decay from 1 to EPSILON_END over decay_steps, then constant."""
    return max(EPSILON_END, 1.0 - (1.0 - EPSILON_END) * step / decay_steps)


def train(variant, wind, seed, total_steps, decay_steps, lr, device="cpu"):
    env = make_env(wind)
    agent = Agent(variant=variant, seed=seed, lr=lr, device=device)
    state, _ = env.reset(seed=seed)
    score, scores, episode_ends = 0.0, [], []
    start = time.time()
    for step in range(1, total_steps + 1):
        action = agent.choose_action(state, epsilon_at(step, decay_steps))
        new_state, reward, terminated, truncated, _ = env.step(action)
        # Only a real ending is terminal. A time limit is not, so its value is still bootstrapped.
        agent.memory.save(state, action, reward, new_state, terminated)
        state = new_state
        score += reward
        if step % LEARN_EVERY == 0:
            agent.learn()
        if terminated or truncated:
            scores.append(float(score))
            episode_ends.append(step)
            score = 0.0
            state, _ = env.reset()
        if step % 50_000 == 0:
            print(f"{variant} wind={wind:g} seed={seed} step {step}: mean reward of last 100 "
                  f"episodes {np.mean(scores[-100:]):.0f} ({time.time() - start:.0f} s)", flush=True)
    env.close()
    return agent, scores, episode_ends


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", choices=VARIANTS, default="double_dqn")
    p.add_argument("--wind", type=float, default=0.0, help="wind power, 0 to 20")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=400_000)
    p.add_argument("--decay-steps", type=int, default=100_000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="results/runs")
    a = p.parse_args()

    torch.set_num_threads(1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    agent, scores, ends = train(a.variant, a.wind, a.seed, a.steps, a.decay_steps, a.lr, a.device)
    name = f"{a.variant}_wind{a.wind:g}_seed{a.seed}"
    agent.save_model(out / f"{name}.pt")
    with open(out / f"{name}.json", "w") as f:
        json.dump({"config": vars(a), "scores": scores, "episode_ends": ends}, f)


if __name__ == "__main__":
    main()
