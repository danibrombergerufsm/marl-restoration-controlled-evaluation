"""
tests/test_failure_dynamics.py
==============================
Unit and integration tests of the failure dynamics of the environment
(FailureSimulator + SimulatedEnvironment), run on mappo_core.py.

They cover the correction of three threats to experimental validity:
    1. the RNG of the FailureSimulator was reset at every episode (the failure
       sequence repeated across episodes instead of varying);
    2. existing_failures was never passed to simulate_failures(), so
       max_concurrent_failures did not limit the total number of lines
       out of service at the same time;
    3. the DSO could "close" (revive) a tie-line physically destroyed
       by a weather failure.

Tests:
    - persistence of failures within the episode
    - concurrent-failure cap
    - no recovery of radial lines within the episode (no repair)
    - blocking of the reconnection of a destroyed tie-line
    - actual influence of the DSO action on the future state
    - diversity of failures across episodes (regression test of the RNG bug)

Usage:
    python3 tests/test_failure_dynamics.py
"""
from __future__ import annotations

import json
import logging
import os
import sys
import types

import numpy as np

logging.disable(logging.WARNING)

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)
from core_loader import CORE_PATH, load_core_module  # noqa: E402


def _load_notebook_module():
    """Load mappo_core.py into an isolated module (see core_loader.py)."""
    return load_core_module("mappo_core_under_test")


class TestRunner:
    def __init__(self):
        self.results = []

    def check(self, name, cond):
        status = "PASS" if cond else "FAIL"
        self.results.append((name, cond))
        print(f"[{status}] {name}")
        if not cond:
            raise AssertionError(name)

    def summary(self):
        n_pass = sum(1 for _, ok in self.results if ok)
        print(f"\n=== {n_pass}/{len(self.results)} TESTS PASSED ===")
        return n_pass == len(self.results)


def make_no_action():
    return {
        "dso": np.array([0.0], dtype=np.float32),
        "dg": np.zeros(6, dtype=np.float32),
        "emes": np.zeros(7, dtype=np.float32),
    }


def test_failure_persistence(mod, t):
    env_factory = mod.env_factory
    no_action = make_no_action()

    env = env_factory(seed=1)
    env.reset()
    env.set_scenario("HURRICANE")

    failed_at_step1 = None
    for step in range(5):
        _, _, _, _, info = env.step(no_action)
        if step == 0:
            failed_at_step1 = set(env._failed_line_ids)
            t.check("a failure occurs under HURRICANE at the first step", len(failed_at_step1) > 0)
        else:
            t.check(
                f"failures of step 1 persist at step {step + 1}",
                failed_at_step1.issubset(env._failed_line_ids),
            )
            for line_id in failed_at_step1:
                assert not bool(env.net.line.at[line_id, "in_service"])


def test_max_concurrent_failures(mod, t):
    env_factory = mod.env_factory
    no_action = make_no_action()

    env = env_factory(seed=2)
    env.reset()
    env.set_scenario("HURRICANE")
    cap = env.failure_sim.config.max_concurrent_failures

    for step in range(24):
        _, _, term, _, _ = env.step(no_action)
        t.check(
            f"step {step + 1}: concurrent failures ({len(env._failed_line_ids)}) <= cap ({cap})",
            len(env._failed_line_ids) <= cap,
        )
        if term:
            break


def test_no_recovery_within_episode(mod, t):
    env_factory = mod.env_factory
    TIE_LINE_INDICES = mod.TIE_LINE_INDICES
    no_action = make_no_action()

    env = env_factory(seed=3)
    env.reset()
    env.set_scenario("HURRICANE")
    for _ in range(10):
        env.step(no_action)
    failed_before_reset = set(env._failed_line_ids)
    t.check("failures accumulated before the reset", len(failed_before_reset) > 0)

    env.reset()
    t.check("_failed_line_ids emptied after reset (new episode)", len(env._failed_line_ids) == 0)
    for line_id in failed_before_reset:
        if line_id not in TIE_LINE_INDICES:
            t.check(
                f"radial line {line_id} restored in a new episode",
                bool(env.net.line.at[line_id, "in_service"]),
            )


def test_failed_tie_line_cannot_be_revived(mod, t):
    env_factory = mod.env_factory
    TIE_LINE_INDICES = mod.TIE_LINE_INDICES

    env = env_factory(seed=4)
    env.reset()
    forced_tie = TIE_LINE_INDICES[0]
    env._failed_line_ids.add(forced_tie)
    env.net.line.at[forced_tie, "in_service"] = False

    close_action = {
        "dso": np.array([1.0], dtype=np.float32),  # tie_pos=0, fechar
        "dg": np.zeros(6, dtype=np.float32),
        "emes": np.zeros(7, dtype=np.float32),
    }
    env._apply_action_to_network(close_action)
    t.check(
        "the DSO cannot revive a physically failed tie-line",
        not bool(env.net.line.at[forced_tie, "in_service"]),
    )

    env2 = env_factory(seed=5)
    env2.reset()
    healthy_tie = TIE_LINE_INDICES[1]
    close_healthy = {
        "dso": np.array([3.0], dtype=np.float32),  # tie_pos=1, fechar
        "dg": np.zeros(6, dtype=np.float32),
        "emes": np.zeros(7, dtype=np.float32),
    }
    env2._apply_action_to_network(close_healthy)
    t.check(
        "the DSO can close a healthy tie-line normally (negative control)",
        bool(env2.net.line.at[healthy_tie, "in_service"]),
    )


def test_agent_action_influences_future_state(mod, t):
    env_factory = mod.env_factory
    GreedyReconfigurationBaseline = mod.GreedyReconfigurationBaseline
    no_action = make_no_action()
    radial_to_fail = 5

    def prep_env(seed):
        env = env_factory(seed=seed)
        env.reset()
        env.set_scenario("STORM")
        env.failure_sim.simulate_failures = lambda *a, **k: []  # isolates the effect of the action
        env.net.line.at[radial_to_fail, "in_service"] = False
        env._failed_line_ids.add(radial_to_fail)
        return env

    env = prep_env(6)
    obs = env._generate_observation()
    isolated_before = int((~env._compute_energized_mask()).sum())
    t.check("there is isolation before the action (precondition)", isolated_before > 0)

    baseline = GreedyReconfigurationBaseline()
    action = baseline.select_action(obs)
    _, _, _, _, info_guided = env.step(action)

    env_noop = prep_env(6)
    _, _, _, _, info_noop = env_noop.step(no_action)

    print(f"    isolated before={isolated_before}  after guided action={info_guided['isolated_buses']}  "
          f"after null action={info_noop['isolated_buses']}")
    t.check(
        "the DSO action reduces (or keeps) isolated buses when a feasible option exists",
        info_guided["isolated_buses"] <= isolated_before,
    )
    t.check(
        "the guided action restores at least as many buses as the null action",
        info_guided["isolated_buses"] <= info_noop["isolated_buses"],
    )


def test_episode_diversity(mod, t):
    """Regression test of the RNG reset at every episode. Uses ALERT (failure
    probability per line ~23% in the unpatched core); HURRICANE saturates near 100% and makes
    any RNG sequence converge to the same result, masking the test."""
    env_factory = mod.env_factory
    no_action = make_no_action()

    env = env_factory(seed=8)
    patterns = []
    for _ in range(5):
        env.reset()
        env.set_scenario("ALERT")
        for _ in range(3):
            env.step(no_action)
        patterns.append(frozenset(env._failed_line_ids))

    for i, p in enumerate(patterns):
        print(f"    episode {i + 1}: {sorted(p)}")

    t.check(
        "the failure pattern varies across episodes of the same instance (the RNG evolves, does not repeat)",
        not all(p == patterns[0] for p in patterns),
    )


def main():
    print(f"Loading {CORE_PATH}\n")
    mod = _load_notebook_module()
    t = TestRunner()

    print("--- Persistence of failures ---")
    test_failure_persistence(mod, t)
    print("\n--- Concurrent-failure cap ---")
    test_max_concurrent_failures(mod, t)
    print("\n--- No recovery within the episode ---")
    test_no_recovery_within_episode(mod, t)
    print("\n--- A failed tie-line cannot be revived ---")
    test_failed_tie_line_cannot_be_revived(mod, t)
    print("\n--- The agent action influences the future state ---")
    test_agent_action_influences_future_state(mod, t)
    print("\n--- Diversity of failures across episodes ---")
    test_episode_diversity(mod, t)

    print()
    ok = t.summary()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
