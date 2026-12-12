from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

import resource_allocation_rl  # noqa: F401
from resource_allocation_rl.env import EnvConfig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="models/ppo_resource_allocator.zip")
    args = parser.parse_args()

    env = Monitor(gym.make("ResourceAllocation-v0", config=EnvConfig()))
    model = PPO(
        "MlpPolicy",
        env,
        seed=args.seed,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=64,
        gamma=0.98,
        verbose=1,
        tensorboard_log="logs/tensorboard",
    )
    model.learn(total_timesteps=args.timesteps, progress_bar=False)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    model.save(args.out)
    env.close()
    print(args.out)


if __name__ == "__main__":
    main()
