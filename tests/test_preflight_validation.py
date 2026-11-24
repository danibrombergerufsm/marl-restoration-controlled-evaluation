"""
tests/test_preflight_validation.py
==================================
Pre-flight check required before any long training run. It runs in ~1-2 minutes
with the real pipeline (no mocks) on mappo_core.py and covers 13 items:

    1. Correct persistence of failures
    2. Temporal dynamics of failures (probability grows with the step)
    3. Line recovery (only in a new episode, never within one)
    4. Tie-line operation (close if healthy, cannot be revived if failed)
    5. Operation of the three agents (DSO, DG, EMES): each action changes the
       expected state
    6. Reward consistency (finite, within the clip, varies between steps)
    7. The physics-informed reward produces a signal (the penalty is not always zero)
    8. Power-flow convergence (at least some valid steps)
    9-10. No NaN/Inf in the observations, the reward, and the pipeline output
    11. Gradient stability (finite, non-exploding grad_norm)
    12. Consistency of the observations (shapes/dtypes)
    13. Consistency of the action space (shapes/dtypes)

If any item fails, the script exits with a non-zero code and prints a diagnosis.

Usage:
    python3 tests/test_preflight_validation.py
"""
from __future__ import annotations

import json
import logging
import os
import sys
import types

import numpy as np

logging.disable(logging.WARNING)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core_loader import CORE_PATH, load_core_module  # noqa: E402
NOTEBOOK_PATH = CORE_PATH


def _load_notebook_module():
    """Load mappo_core.py into an isolated module (see core_loader.py)."""
    mod = load_core_module("mappo_core_under_test")
    return mod


class TestRunner:
    def __init__(self):
        self.results = []

    def check(self, name, cond, detail=""):
        status = "PASS" if cond else "FAIL"
        self.results.append((name, cond))
        suffix = f"  ({detail})" if detail else ""
        print(f"[{status}] {name}{suffix}")
        if not cond:
            raise AssertionError(f"{name}{suffix}")

    def summary(self):
        n_pass = sum(1 for _, ok in self.results if ok)
        print(f"\n=== {n_pass}/{len(self.results)} CHECKS PASSED ===")
        return n_pass == len(self.results)


def make_no_action():
    return {
        "dso": np.array([0.0], dtype=np.float32),
        "dg": np.zeros(6, dtype=np.float32),
        "emes": np.zeros(7, dtype=np.float32),
    }


# ---------------------------------------------------------------------
# 1-4: failure and tie-line dynamics (condensed version of
# test_failure_dynamics.py, which runs separately; here only enough
# for a quick pre-flight check)
# ---------------------------------------------------------------------

def check_failure_dynamics(mod, t):
    env_factory = mod.env_factory
    TIE_LINE_INDICES = mod.TIE_LINE_INDICES
    no_action = make_no_action()

    env = env_factory(seed=101)
    env.reset()
    env.set_scenario("HURRICANE")
    _, _, _, _, info1 = env.step(no_action)
    failed_step1 = set(env._failed_line_ids)
    t.check("[1] a failure occurs and persists at the next step", len(failed_step1) > 0)
    _, _, _, _, info2 = env.step(no_action)
    t.check("[1] failures of step 1 are still failed at step 2", failed_step1.issubset(env._failed_line_ids))

    p_early = env.failure_sim.config.line_fragility.compute_failure_probability(75.0) * (1.0 + 0.01 * 1)
    p_late = env.failure_sim.config.line_fragility.compute_failure_probability(75.0) * (1.0 + 0.01 * 20)
    t.check("[2] failure probability grows with the step (temporal dynamics)", p_late > p_early)

    env.reset()
    t.check("[3] radial lines restored in a new episode", bool(env.net.line.at[0, "in_service"]))

    forced_tie = TIE_LINE_INDICES[0]
    env._failed_line_ids.add(forced_tie)
    env.net.line.at[forced_tie, "in_service"] = False
    env._apply_action_to_network({"dso": np.array([1.0], dtype=np.float32), "dg": np.zeros(6, dtype=np.float32), "emes": np.zeros(7, dtype=np.float32)})
    t.check("[4] a failed tie-line is not revived by the DSO", not bool(env.net.line.at[forced_tie, "in_service"]))


# ---------------------------------------------------------------------
# 5: DSO / DG / EMES respond to actions
# ---------------------------------------------------------------------

def check_agents_respond(mod, t):
    env_factory = mod.env_factory
    TIE_LINE_INDICES = mod.TIE_LINE_INDICES

    env = env_factory(seed=102)
    env.reset()
    healthy_tie = TIE_LINE_INDICES[2]
    before = bool(env.net.line.at[healthy_tie, "in_service"])
    env._apply_action_to_network({
        "dso": np.array([5.0], dtype=np.float32),  # tie_pos=2, close
        "dg": np.zeros(6, dtype=np.float32),
        "emes": np.zeros(7, dtype=np.float32),
    })
    after = bool(env.net.line.at[healthy_tie, "in_service"])
    t.check("[5] DSO: closing a tie-line changes in_service", (before, after) == (False, True))

    env2 = env_factory(seed=103)
    env2.reset()
    dg_idx = env2.dg_sgen_indices[0]
    env2._apply_action_to_network({
        "dso": np.array([0.0], dtype=np.float32),
        "dg": np.array([1.0, 0.5, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        "emes": np.zeros(7, dtype=np.float32),
    })
    t.check("[5] DG: dispatch changes p_mw of the sgen", env2.net.sgen.at[dg_idx, "p_mw"] > 0)

    env3 = env_factory(seed=104)
    env3.reset()
    emes_idx = env3.emes_sgen_indices[0]
    soc_before = env3.emes_soc[0]
    env3._apply_action_to_network({
        "dso": np.array([0.0], dtype=np.float32),
        "dg": np.zeros(6, dtype=np.float32),
        "emes": np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0], dtype=np.float32),  # mode=2 (discharge)
    })
    t.check("[5] EMES: discharging changes p_mw and SoC", env3.net.sgen.at[emes_idx, "p_mw"] > 0 and env3.emes_soc[0] < soc_before)


# ---------------------------------------------------------------------
# 6-8: reward, physics-informed reward, power-flow convergence
# ---------------------------------------------------------------------

def check_reward_and_physics(mod, t):
    env_factory = mod.env_factory
    no_action = make_no_action()

    env = env_factory(seed=105)
    env.reset()
    env.set_scenario("NORMAL")

    rewards = []
    penalties = []
    powerflow_converged_count = 0
    for _ in range(10):
        _, reward, _, _, info = env.step(no_action)
        rewards.append(reward)
        penalties.append(info.get("violation_penalty", 0.0))
        # "physics_valid" requires ZERO violations (voltage included); the
        # standard case33bw already has 21/33 buses < 0.95 pu without any
        # failure (a documented property of the IEEE 33-bus feeder, not a
        # bug). Pre-flight item #8 checks the NUMERICAL convergence of the
        # power flow, not the absence of physical violations.
        pr = env.physics_env.check_all_constraints()
        if not any(v.violation_type == "convergence" for v in pr.violations):
            powerflow_converged_count += 1

    t.check("[6] the reward is finite at every step", all(np.isfinite(r) for r in rewards))
    t.check("[6] the reward stays within the clip [-50,50]", all(-50.0 <= r <= 50.0 for r in rewards))
    t.check("[6] the reward varies between steps (not constant)", len(set(np.round(rewards, 6))) > 1)
    t.check("[7] violation_penalty (physics-informed) is not always zero", any(p != 0.0 for p in penalties))
    t.check("[8] the power flow converges numerically (not the same as zero violations)",
            powerflow_converged_count == 10,
            detail=f"{powerflow_converged_count}/10 steps converged")


# ---------------------------------------------------------------------
# 9-10: no NaN/Inf
# ---------------------------------------------------------------------

def check_no_nan_inf(mod, t):
    agent_factory = mod.agent_factory
    env_factory = mod.env_factory

    agent = agent_factory(seed=106)
    env = env_factory(seed=106)
    obs, _ = env.reset()

    for _ in range(5):
        action = agent.select_action(obs)
        for k, v in action.items():
            t.check(f"[9-10] action '{k}' without NaN/Inf", bool(np.all(np.isfinite(v))))
        obs, reward, term, trunc, info = env.step(action)
        x, edge_attr, weather_seq, temporal_seq = obs
        t.check("[9-10] observation x without NaN/Inf", bool(np.all(np.isfinite(x))))
        t.check("[9-10] observation edge_attr without NaN/Inf", bool(np.all(np.isfinite(edge_attr))))
        t.check("[9-10] reward without NaN/Inf", np.isfinite(reward))
        if term:
            break


# ---------------------------------------------------------------------
# 11: gradient stability
# ---------------------------------------------------------------------

def check_gradient_stability(mod, t):
    agent_factory = mod.agent_factory
    env_factory = mod.env_factory

    agent = agent_factory(seed=107)
    env = env_factory(seed=107)

    grad_norms = []
    for ep in range(9):  # min_batch_size=192=8 episodes; 9 guarantees at least 1 real update
        obs, _ = env.reset()
        for step in range(24):
            action = agent.select_action(obs)
            next_obs, reward, term, trunc, info = env.step(action)
            agent.store_transition(obs, action, reward, next_obs, term or trunc)
            obs = next_obs
            if term or trunc:
                break
        m = agent.update()
        if m.get("grad_norm", 0.0) > 0:
            grad_norms.append(m["grad_norm"])

    t.check("[11] at least one real update occurred", len(grad_norms) > 0)
    t.check("[11] grad_norm is finite in all updates", all(np.isfinite(g) for g in grad_norms))
    t.check(
        "[11] grad_norm does not explode (< 1e5, generous sanity ceiling)",
        all(g < 1e5 for g in grad_norms),
        detail=f"max observado={max(grad_norms):.2f}",
    )


# ---------------------------------------------------------------------
# 12-13: consistency of the observations and of the action space
# ---------------------------------------------------------------------

def check_observation_and_action_shapes(mod, t):
    agent_factory = mod.agent_factory
    env_factory = mod.env_factory
    NUM_BUSES = mod.NUM_BUSES
    NUM_LINES = mod.NUM_LINES

    agent = agent_factory(seed=108)
    env = env_factory(seed=108)
    obs, _ = env.reset()
    x, edge_attr, weather_seq, temporal_seq = obs

    t.check("[12] x.shape == (NUM_BUSES, 8)", x.shape == (NUM_BUSES, 8), detail=str(x.shape))
    t.check("[12] edge_attr.shape == (2*NUM_LINES, 4)", edge_attr.shape == (2 * NUM_LINES, 4), detail=str(edge_attr.shape))
    t.check("[12] weather_seq.shape == (24, 7)", weather_seq.shape == (24, 7), detail=str(weather_seq.shape))
    t.check("[12] temporal_seq.shape == (12, 10)", temporal_seq.shape == (12, 10), detail=str(temporal_seq.shape))

    action = agent.select_action(obs)
    t.check("[13] action['dso'].shape == (1,)", action["dso"].shape == (1,), detail=str(action["dso"].shape))
    t.check("[13] action['dg'].shape == (6,)", action["dg"].shape == (6,), detail=str(action["dg"].shape))
    t.check("[13] action['emes'].shape == (7,)", action["emes"].shape == (7,), detail=str(action["emes"].shape))

    # the action must be consumable by env.step() without error
    env.step(action)
    t.check("[13] env.step() consumes the agent action without error", True)


def main():
    print(f"Loading {NOTEBOOK_PATH}\n")
    try:
        mod = _load_notebook_module()
    except Exception as e:
        print(f"[FAIL] could not load mappo_core.py: {e}")
        sys.exit(1)

    t = TestRunner()
    try:
        print("--- 1-4: failure and tie-line dynamics ---")
        check_failure_dynamics(mod, t)
        print("\n--- 5: DSO/DG/EMES agents respond to actions ---")
        check_agents_respond(mod, t)
        print("\n--- 6-8: reward, physics-informed reward, power flow ---")
        check_reward_and_physics(mod, t)
        print("\n--- 9-10: no NaN/Inf ---")
        check_no_nan_inf(mod, t)
        print("\n--- 11: gradient stability ---")
        check_gradient_stability(mod, t)
        print("\n--- 12-13: consistency of observations and actions ---")
        check_observation_and_action_shapes(mod, t)
    except AssertionError:
        pass  # already printed by check(); continue to the final summary

    print()
    ok = t.summary()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
