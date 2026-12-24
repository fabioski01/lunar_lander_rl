"""Score the saved PPO agent, then watch it land. Use --no-render to only score it."""
import argparse
from pathlib import Path

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--no-render", action="store_true")
a = p.parse_args()

model = PPO.load(Path(__file__).with_name("ppo-LunarLander-v2.zip"), device="cpu")
mean_reward, std_reward = evaluate_policy(
    model, Monitor(gym.make("LunarLander-v3")), n_eval_episodes=100, deterministic=True)
print(f"mean_reward={mean_reward:.2f} +/- {std_reward:.2f}")

if not a.no_render:
    env = gym.make("LunarLander-v3", render_mode="human")
    for _ in range(5):
        state, _ = env.reset()
        done = False
        while not done:
            action, _ = model.predict(state, deterministic=True)
            state, _, terminated, truncated, _ = env.step(int(action))
            done = terminated or truncated
    env.close()
