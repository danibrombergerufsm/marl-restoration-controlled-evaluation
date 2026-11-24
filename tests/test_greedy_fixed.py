"""
tests/test_greedy_fixed.py
==========================
Tests of the corrected greedy heuristic (GreedyReconfigurationBaselineFixed,
envs/env_v2_patch.py), introduced in the audit of 2026-11-19.

Tests (33- and 69-bus feeders, Storm and Hurricane, corrected greedy policy):
    1. within an episode, it never repeats the request to close a destroyed tie-line
    2. the switching action never reduces the number of energized buses
    3. when it closes no useful tie-line, the action is a true no-op (topology unchanged)
    4. the memory of blocked tie-lines is reset at the start of each episode

Usage:
    MAPPO_OBS_FAILURES=1 python3 tests/test_greedy_fixed.py           # all
    MAPPO_OBS_FAILURES=1 python3 tests/test_greedy_fixed.py --quick   # fewer episodes
"""
from __future__ import annotations

import copy
import logging
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
logging.disable(logging.WARNING)
from run_v2_campaign import load_patched_module  # noqa: E402


def _run(net: int, n_eps: int) -> dict:
    mod = load_patched_module(net)
    ei = mod.EDGE_INDEX.numpy()
    agent = mod.GreedyReconfigurationBaselineFixed()
    env = mod.SimulatedEnvironment(seed=777, episode_length=24)
    ties = list(env.tie_line_indices)
    c = dict(steps=0, repeated_failed_close=0, lost_buses=0, noop_changed_topology=0, memory_not_reset=0)
    for sc in ("STORM", "HURRICANE"):
        for _ in range(n_eps):
            env.reset(); env.set_scenario(sc); obs = env.current_obs
            rejected = set()
            for t in range(env.episode_length):
                action = agent.select_action(obs)
                if t == 0 and agent._blocked:
                    c["memory_not_reset"] += 1
                k = int(action["dso"][0])
                c["steps"] += 1
                if k % 2 == 1 and ties[k // 2] in env._failed_line_ids:
                    c["repeated_failed_close"] += int(k // 2 in rejected)
                    rejected.add(k // 2)
                trial = copy.deepcopy(env)
                before = tuple(trial.net.line.in_service.values)
                n0 = mod._energized_mask_from_obs(obs[0], ei, obs[1]).sum()
                trial._apply_action_to_network(action)
                after = tuple(trial.net.line.in_service.values)
                ea = obs[1].copy()
                ea[0::2, 0] = ea[1::2, 0] = np.array(after, dtype=np.float32)
                c["lost_buses"] += int(mod._energized_mask_from_obs(obs[0], ei, ea).sum() < n0)
                if (k % 2 == 0 or before[ties[k // 2]]) and after != before:
                    c["noop_changed_topology"] += 1
                obs, _, term, trunc, _ = env.step(action)
                if term or trunc:
                    break
    return c


def main():
    n_eps = 5 if "--quick" in sys.argv else 15
    ok = True
    for net in (33, 69):
        c = _run(net, n_eps)
        print(f"network {net}: {c}")
        for k in ("repeated_failed_close", "lost_buses", "noop_changed_topology", "memory_not_reset"):
            if c[k] != 0:
                ok = False
                print(f"  FAILED: {k} = {c[k]}")
    print("OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
