"""
tests/test_nonconvergence_metric.py
===================================
When the AC power flow of the substation-connected component does not converge
(voltage collapse), the load of that component must be counted as not served in
the metrics of that step (ENS, SAIDI/SAIFI, served and critical-served fractions).
Before the fix, the served fraction was inferred from the topology alone and the
whole component counted as served.

The case is the one found in the audit: corrected greedy heuristic, evaluation
environment of seed 42 (10042), first Storm episode after the Normal and Alert
blocks, in which the power flow fails in several steps.

Run: MAPPO_OBS_FAILURES=1 python3 tests/test_nonconvergence_metric.py
"""
import logging
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
logging.disable(logging.WARNING)

from run_v2_campaign import load_patched_module  # noqa: E402
from envs.env_v2_patch import evaluate_agent_v2, _components, _in_service_edges  # noqa: E402


def main() -> int:
    mod = load_patched_module(33)
    env = mod.SimulatedEnvironment(seed=10042, episode_length=24)
    agent = mod.GreedyReconfigurationBaselineFixed()
    for sc in ("NORMAL", "ALERT"):
        evaluate_agent_v2(mod, env, agent, sc, n_episodes=20)
    env.reset()
    env.set_scenario("STORM")
    obs = env.current_obs
    n_nonconv, n_ok = 0, 0
    for _ in range(env.episode_length):
        obs, _r, _te, _tr, info = env.step(agent.select_action(obs))
        if info["nonconvergence"]:
            n_nonconv += 1
            comp = _components(mod.NUM_BUSES, _in_service_edges(env.net))
            sub_load = float(env.load_by_bus[comp == comp[0]].sum())
            n_ok += int(info["ens_step"] >= sub_load * env.v2.dt_hours - 1e-9)
    ok = n_nonconv > 0 and n_ok == n_nonconv
    print(f"non-convergent steps: {n_nonconv}; with the substation load counted as not served: {n_ok}")
    print("=== 1/1 TESTS PASSED ===" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
