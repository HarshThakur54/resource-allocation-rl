from __future__ import annotations

import numpy as np


class RoundRobinPolicy:
    def __init__(self, n_servers: int):
        self.n_servers = n_servers
        self.index = 0

    def predict(self, obs, deterministic: bool = True):
        action = self.index
        self.index = (self.index + 1) % self.n_servers
        return action, None


class GreedyLeastLoadPolicy:
    def __init__(self, n_servers: int):
        self.n_servers = n_servers

    def predict(self, obs, deterministic: bool = True):
        return int(np.argmin(obs[: self.n_servers])), None
