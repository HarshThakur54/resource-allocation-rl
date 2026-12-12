from __future__ import annotations

import argparse
import csv
from pathlib import Path

import gymnasium as gym
import numpy as np

import resource_allocation_rl  # noqa: F401
from resource_allocation_rl.baselines import GreedyLeastLoadPolicy, RoundRobinPolicy
from resource_allocation_rl.env import EnvConfig


def run_episode(env: gym.Env, policy, seed: int) -> dict:
    obs, _ = env.reset(seed=seed)
    reward_sum = 0.0
    done = False
    info = {}
    while not done:
        action, _ = policy.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        reward_sum += reward
        done = terminated or truncated
    return {
        "reward": reward_sum,
        "avg_completion_time": info["avg_completion_time"],
        "load_variance": info["load_variance"],
        "utilization": info["utilization"],
    }


def evaluate_policy(name: str, policy, regime: str, episodes: int, seed: int) -> list[dict]:
    options = {
        "steady": {},
        "bursty": {"burst_probability": 0.2, "burst_multiplier": 4.0},
        "failure": {"failure_probability": 0.05},
    }[regime]
    env = gym.make("ResourceAllocation-v0", config=EnvConfig(**options))
    rows = []
    for i in range(episodes):
        rows.append({"policy": name, "regime": regime, "episode": i, **run_episode(env, policy, seed + i)})
    env.close()
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="results/evaluation.csv")
    args = parser.parse_args()

    policies = {
        "round_robin": lambda: RoundRobinPolicy(4),
        "greedy_least_load": lambda: GreedyLeastLoadPolicy(4),
    }
    if args.model:
        from stable_baselines3 import PPO

        policies["ppo"] = lambda: PPO.load(args.model)

    rows = []
    for regime in ("steady", "bursty", "failure"):
        for name, factory in policies.items():
            rows.extend(evaluate_policy(name, factory(), regime, args.episodes, args.seed))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    for policy in sorted({r["policy"] for r in rows}):
        subset = [r for r in rows if r["policy"] == policy]
        print(policy, {k: round(float(np.mean([r[k] for r in subset])), 4) for k in ("reward", "avg_completion_time", "load_variance", "utilization")})


if __name__ == "__main__":
    main()
