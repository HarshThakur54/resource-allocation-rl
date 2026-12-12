from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from gymnasium import spaces


@dataclass(frozen=True)
class EnvConfig:
    n_servers: int = 4
    episode_steps: int = 200
    max_job_size: float = 8.0
    arrival_rate: float = 1.0
    burst_probability: float = 0.08
    burst_multiplier: float = 3.0
    failure_probability: float = 0.0
    max_load: float = 60.0


class ResourceAllocationEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 4}

    def __init__(self, config: EnvConfig | None = None, render_mode: str | None = None):
        super().__init__()
        self.config = config or EnvConfig()
        self.render_mode = render_mode
        self.server_speeds = np.linspace(0.8, 1.4, self.config.n_servers).astype(np.float32)
        self.action_space = spaces.Discrete(self.config.n_servers)
        low = np.zeros(self.config.n_servers * 2 + 2, dtype=np.float32)
        high = np.ones_like(low, dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)
        self.loads = np.zeros(self.config.n_servers, dtype=np.float32)
        self.failed = np.zeros(self.config.n_servers, dtype=bool)
        self.next_job = 0.0
        self.step_count = 0
        self.total_completion_time = 0.0
        self.total_jobs = 0

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if options:
            for key, value in options.items():
                if hasattr(self.config, key):
                    self.config = EnvConfig(**{**self.config.__dict__, key: value})
        self.loads.fill(0.0)
        self.failed.fill(False)
        self.step_count = 0
        self.total_completion_time = 0.0
        self.total_jobs = 0
        self.next_job = self._sample_job()
        return self._obs(), self._info()

    def step(self, action: int):
        action = int(action)
        self.step_count += 1
        effective_speeds = np.where(self.failed, 0.0, self.server_speeds)
        action_speed = max(float(self.server_speeds[action]), 1e-6)
        delay_before = self.loads[action] / action_speed
        overload = float(self.loads[action] + self.next_job > self.config.max_load)
        invalid = float(self.failed[action])

        if not self.failed[action]:
            self.loads[action] += self.next_job

        interarrival = self._sample_interarrival()
        self.loads = np.maximum(0.0, self.loads - effective_speeds * interarrival)
        self.failed = self.np_random.random(self.config.n_servers) < self.config.failure_probability

        completion_time = delay_before + self.next_job / action_speed
        load_variance = float(np.var(self.loads / self.config.max_load))
        utilization = float(np.mean(np.clip(self.loads / self.config.max_load, 0.0, 1.0)))
        reward = 0.4 * utilization - 0.08 * completion_time - 1.5 * load_variance - 2.0 * invalid - 1.0 * overload

        self.total_completion_time += completion_time
        self.total_jobs += 1
        self.next_job = self._sample_job()
        terminated = False
        truncated = self.step_count >= self.config.episode_steps
        return self._obs(), float(reward), terminated, truncated, self._info()

    def render(self):
        print(f"step={self.step_count} loads={np.round(self.loads, 2)} next_job={self.next_job:.2f}")

    def _sample_job(self) -> float:
        burst = self.config.burst_multiplier if self.np_random.random() < self.config.burst_probability else 1.0
        return float(np.clip(self.np_random.gamma(shape=2.0, scale=1.5) * burst, 0.5, self.config.max_job_size))

    def _sample_interarrival(self) -> float:
        return float(self.np_random.exponential(1.0 / self.config.arrival_rate))

    def _obs(self) -> np.ndarray:
        return np.concatenate(
            [
                np.clip(self.loads / self.config.max_load, 0.0, 1.0),
                self.server_speeds / self.server_speeds.max(),
                np.array([self.next_job / self.config.max_job_size, self.step_count / self.config.episode_steps], dtype=np.float32),
            ]
        ).astype(np.float32)

    def _info(self) -> dict:
        return {
            "loads": self.loads.copy(),
            "failed": self.failed.copy(),
            "next_job": self.next_job,
            "avg_completion_time": self.total_completion_time / max(self.total_jobs, 1),
            "load_variance": float(np.var(self.loads)),
            "utilization": float(np.mean(np.clip(self.loads / self.config.max_load, 0.0, 1.0))),
        }
