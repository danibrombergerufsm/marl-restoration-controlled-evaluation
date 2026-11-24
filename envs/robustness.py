"""
envs/robustness.py
===================
Robustness to load-estimation errors.

In real operation the DSO does not know the load of each bus exactly: it comes
from pseudo-measurements with typical errors of 10-30%. Here the error is a
multiplicative factor per bus, drawn once per event,
    P_i^est = f_i * P_i,   f_i = clip(1 + sigma * N(0, 1), 0.3, 2.0),
with the same sequence of factors for all methods (seed = seed of the
evaluation environment + episode index).

  - Causal optimizer: plans switching and dispatch on a clone of the environment
    with the estimated loads; the action is executed on the true network.
  - Agent (MAPPO): receives the estimated loads in the bus features. Island
    dispatch is a fraction of the deficit measured locally by the grid-forming
    unit ("island_fraction" action), which does not depend on the estimate.
  - Greedy heuristic: decides on the observation with the estimated loads.
"""
from __future__ import annotations

import numpy as np

LOAD_FEATURE_COLS = (1, 2)      # nominal load P and Q of each bus in the graph node features


def _factors(env, sigma: float) -> np.ndarray:
    rng = np.random.default_rng([int(env.eval_seed), int(env.episode_count)])
    return np.clip(1.0 + sigma * rng.standard_normal(len(env.net.bus)), 0.3, 2.0)


class NoisyLoadOptimizer:
    """Wraps RollingOptimizer: the clone used for planning has the estimated loads."""

    def __init__(self, inner, sigma: float):
        self.inner, self.sigma = inner, sigma
        self.name = f"{inner.name}_noise{int(round(100 * sigma))}"

    def on_episode_start(self, env):
        self.inner.on_episode_start(env)
        f = _factors(env, self.sigma)
        sc = self.inner.ev.scratch
        sc.net.load["p_mw"] = sc.net.load.p_mw.values * f[sc.net.load.bus.values.astype(int)]
        sc.net.load["q_mvar"] = sc.net.load.q_mvar.values * f[sc.net.load.bus.values.astype(int)]
        sc.load_by_bus = sc.load_by_bus * f
        self.inner.ev.cache.clear()

    def select_action(self, obs):
        return self.inner.select_action(obs)

    def __getattr__(self, k):
        return getattr(self.inner, k)


class NoisyObsAgent:
    """Wraps an agent that decides from the observation: scales the load features."""

    def __init__(self, inner, sigma: float, name: str):
        self.inner, self.sigma, self.name = inner, sigma, name
        self.f = None

    def on_episode_start(self, env):
        if hasattr(self.inner, "on_episode_start"):
            self.inner.on_episode_start(env)
        self.f = _factors(env, self.sigma)

    def select_action(self, obs):
        x, ea, w, t = obs
        x = np.array(x, dtype=np.float32, copy=True)
        for c in LOAD_FEATURE_COLS:
            x[:, c] = x[:, c] * self.f
        return self.inner.select_action((x, ea, w, t))

    def __getattr__(self, k):
        return getattr(self.inner, k)
