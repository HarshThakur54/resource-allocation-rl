import gymnasium as gym
import numpy as np

import resource_allocation_rl  # noqa: F401


def test_env_reset_and_step():
    env = gym.make("ResourceAllocation-v0")
    obs, info = env.reset(seed=7)
    assert env.observation_space.contains(obs)
    assert "loads" in info
    obs, reward, terminated, truncated, info = env.step(0)
    assert env.observation_space.contains(obs)
    assert isinstance(reward, float)
    assert not terminated
    assert isinstance(truncated, bool)
    assert np.all(info["loads"] >= 0)
