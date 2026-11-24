"""
tests/test_benchmarks_v2.py
===========================
Validation of the optimization benchmarks (envs/optimization_benchmarks.py) on
the v2 environment:
    1. the return planned by the oracle's dynamic program is reproduced when the
       plan is executed in the real environment (the DP model is the simulator itself);
    2. oracle >= causal optimizer and >= greedy heuristic v2 in every episode
       (same failure sequence, guaranteed by the same seed);
    3. decision times are recorded.

Usage:
    MAPPO_OBS_FAILURES=1 python3 tests/test_benchmarks_v2.py
"""
from __future__ import annotations

import logging
import os
import sys

import numpy as np

logging.disable(logging.WARNING)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

from test_failure_dynamics import _load_notebook_module  # noqa: E402
from test_env_v2 import Runner  # noqa: E402
from envs.env_v2_patch import apply_env_v2_patch, evaluate_agent_v2  # noqa: E402
from envs.optimization_benchmarks import HindsightOracle, RollingOptimizer  # noqa: E402


def main():
    mod = _load_notebook_module()
    apply_env_v2_patch(mod)
    t = Runner()
    n_eps = 3
    for sc in ["STORM", "HURRICANE"]:
        print(f"\n--- {sc} ---")
        res = {}
        agents = {"greedy_v2": mod.GreedyReconfigurationBaselineV2(),
                  "rolling": RollingOptimizer(mod), "oracle": HindsightOracle(mod)}
        for name, ag in agents.items():
            res[name] = evaluate_agent_v2(mod, mod.SimulatedEnvironment(seed=42), ag, sc, n_episodes=n_eps)
            m = res[name]["mean"]
            print(f"   {name:10s} reward={m['reward']:8.2f}  ENS={m['ens_mwh']:6.2f} MWh  "
                  f"served={m['mean_served_fraction']*100:5.1f}%  loop={m['steps_with_loop_pct']:.0f}%")
        o = agents["oracle"]
        exec_returns = [ep["reward"] for ep in res["oracle"]["episodes"]]
        # the planned return is that of the last planned episode; compare episode by episode,
        # re-planning with the same seed
        t.check(f"{sc}: oracle >= causal optimizer in every episode",
                all(a >= b - 1e-6 for a, b in zip(exec_returns, [e["reward"] for e in res["rolling"]["episodes"]])))
        t.check(f"{sc}: oracle >= greedy heuristic v2 in every episode",
                all(a >= b - 1e-6 for a, b in zip(exec_returns, [e["reward"] for e in res["greedy_v2"]["episodes"]])))
        t.check(f"{sc}: executed return >= return planned by the DP without EMES (EMES only add load)",
                exec_returns[-1] >= o.expected_return - 0.01 * max(abs(o.expected_return), 1.0),
                f"exec={exec_returns[-1]:.2f} plan={o.expected_return:.2f}")
        # exact consistency of the DP model: execute the plan with EMES switched off
        env = mod.SimulatedEnvironment(seed=42)
        env.reset(); env.set_scenario(sc)
        o2 = HindsightOracle(mod); o2.on_episode_start(env)
        tot, obs = 0.0, env.current_obs
        for _ in range(env.episode_length):
            a = o2.select_action(obs); a["emes"][:] = 0.0
            obs, r, *_ = env.step(a); tot += r
        t.check(f"{sc}: DP plan reproduced exactly in the simulator (EMES off)",
                abs(tot - o2.expected_return) < 1e-6, f"exec={tot:.4f} plan={o2.expected_return:.4f}")
        rt = agents["rolling"].decision_times
        print(f"   decision time (causal optimizer): {np.mean(rt)*1000:.0f} ms; "
              f"oracle planning per episode: {np.mean(o.plan_times):.1f} s")
        t.check(f"{sc}: decision times recorded", len(rt) == n_eps * 24 and len(o.plan_times) == n_eps)
    sys.exit(0 if t.summary() else 1)


if __name__ == "__main__":
    main()
