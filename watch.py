"""Watch a trained agent land.

    python watch.py results/runs/double_dqn_wind0_seed0.pt --wind 10
"""
import argparse

from agents import Agent
from lander_env import make_env

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("model")
p.add_argument("--wind", type=float, default=0.0)
p.add_argument("--episodes", type=int, default=5)
a = p.parse_args()

agent = Agent.load_model(a.model)
env = make_env(a.wind, render_mode="human")
for episode in range(a.episodes):
    state, _ = env.reset()
    score, done = 0.0, False
    while not done:
        state, reward, terminated, truncated, _ = env.step(agent.choose_action(state))
        score += reward
        done = terminated or truncated
    print(f"Episode {episode + 1}: {score:.0f}")
env.close()
