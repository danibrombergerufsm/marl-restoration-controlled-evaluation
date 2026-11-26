"""
analyses/decision_time.py
=========================
Decision time per step (paper, Table 2), measured in a single process on one CPU thread,
with no other evaluation running. The causal optimizer is measured with its evaluation
cache cleared before every decision, so that each step solves all candidate power flows
(the cache does not change its decisions, only the time); the cached time is reported
for reference. Same policies and evaluation environments as the evaluation
(env seed 10000+S), three training seeds, five events per scenario.

Usage: MAPPO_OBS_FAILURES=1 python3 analyses/decision_time.py
Writes analyses/decision_time.json.
"""
import json
import logging
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
logging.disable(logging.WARNING)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from run_v2_campaign import load_patched_module  # noqa: E402
from run_v2_evaluation import _make_method, EVAL_SEED_OFFSET  # noqa: E402
from envs.env_v2_patch import evaluate_agent_v2  # noqa: E402
from envs.optimization_benchmarks import RollingOptimizer  # noqa: E402

SEEDS = [42, 123, 456]
SCENARIOS = ["ALERT", "STORM", "HURRICANE"]
METHODS = ["greedy_fixed", "rolling_optimizer_nocache", "rolling_optimizer",
           "mappo_gnn_pirl", "mlp_mappo", "joint_ppo"]
N_EPISODES = 5
TRAIN = os.path.join(ROOT, "training_results_v6")


class NoCacheOptimizer(RollingOptimizer):
    """Causal optimizer with the evaluation cache cleared before every decision."""

    def select_action(self, obs):
        if getattr(self, "ev", None) is not None:
            self.ev.cache.clear()
        return super().select_action(obs)


def main():
    torch.set_num_threads(1)
    mod = load_patched_module(33)
    out = {}
    for m in METHODS:
        out[m] = {sc: [] for sc in SCENARIOS}
        for s in SEEDS:
            agent = NoCacheOptimizer(mod) if m == "rolling_optimizer_nocache" else \
                _make_method(mod, m, s, TRAIN, 150_000)
            env = mod.SimulatedEnvironment(seed=EVAL_SEED_OFFSET + s)
            for sc in SCENARIOS:
                r = evaluate_agent_v2(mod, env, agent, sc, n_episodes=N_EPISODES)
                out[m][sc].append(r["mean"]["decision_ms_per_step"])
        out[m] = {sc: float(np.mean(v)) for sc, v in out[m].items()}
        print(m, {sc: round(v, 2) for sc, v in out[m].items()}, flush=True)
    meta = {"threads": 1, "seeds": SEEDS, "episodes_per_scenario": N_EPISODES,
            "torch": torch.__version__, "python": sys.version.split()[0]}
    json.dump({"ms_per_step": out, "meta": meta},
              open(os.path.join(ROOT, "analyses", "decision_time.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
