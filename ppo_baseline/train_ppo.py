"""Train a PPO agent with Stable-Baselines3, as a reference from an established library."""
from pathlib import Path

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor

MODEL = Path(__file__).with_name("ppo-LunarLander-new")

model = PPO(
    policy="MlpPolicy",
    env=gym.make("LunarLander-v3"),
    n_steps=1024,
    batch_size=64,
    n_epochs=4,
    gamma=0.999,
    gae_lambda=0.98,
    ent_coef=0.01,
    verbose=1,
)
model.learn(total_timesteps=500_000)
model.save(MODEL)

mean_reward, std_reward = evaluate_policy(
    model, Monitor(gym.make("LunarLander-v3")), n_eval_episodes=10, deterministic=True)
print(f"mean_reward={mean_reward:.2f} +/- {std_reward:.2f}")
