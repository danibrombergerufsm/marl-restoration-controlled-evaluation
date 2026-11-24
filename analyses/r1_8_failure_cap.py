"""
analyses/r1_8_failure_cap.py
============================
Effect of the failure cap and independence of the failures from the actions (paper,
Sections 4.4 and 2.2; reviewer comments R1.8 and R1.2). Read-only: changes neither the
environment nor the campaign results.

R1.8  Effect of the cap of 10 simultaneous failures. Each episode is simulated twice with the
      same seed: with the cap (model of the paper) and without it. The environment always draws
      one random number per line and one permutation per step, so the wind and the draws are
      identical in both runs (paired comparison); the only difference is the truncation.
R1.2  Independence of the failures from the actions: the same episode is simulated with two very
      different policies (corrected greedy heuristic and random admissible actions) and the
      failure sequences (line, step) are compared.

Usage:
    MAPPO_OBS_FAILURES=1 python3 analyses/r1_8_failure_cap.py --network 33 --episodes 300
Output: analyses/r1_8_failure_cap_ieee<N>.json and a summary on the terminal.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
logging.disable(logging.WARNING)
from run_v2_campaign import load_patched_module  # noqa: E402

SCEN = ["NORMAL", "ALERT", "STORM", "HURRICANE"]


def episode(mod, seed: int, scen: str, policy: str, cap: int | None) -> list[tuple[int, int]]:
    """Simulates one episode and returns the failure sequence [(step, line)]."""
    cfg = mod.ENV_V2_CONFIG
    old = cfg.max_concurrent_failures
    cfg.max_concurrent_failures = cap if cap is not None else 10 ** 6
    try:
        env = mod.SimulatedEnvironment(seed=seed, episode_length=24)
        env.reset(); env.set_scenario(scen); obs = env.current_obs
        rng = np.random.default_rng(seed + 1)
        greedy = mod.GreedyReconfigurationBaselineFixed()
        n_dg, n_em = len(env.dg_sgen_indices), len(env.emes_sgen_indices)
        seq, seen = [], set()
        for t in range(env.episode_length):
            if policy == "greedy":
                act = greedy.select_action(obs)
            else:
                mask = mod.dso_action_mask(obs[0], obs[1])
                act = {"dso": np.array([rng.choice(np.flatnonzero(mask))], np.float32),
                       "dg": rng.uniform(-1, 1, 2 * n_dg).astype(np.float32),
                       "emes": np.concatenate([rng.uniform(-1, 1, 2 * n_em), [rng.integers(0, 3)]]).astype(np.float32),
                       "der_param": "island_fraction"}
            obs, _, term, trunc, _ = env.step(act)
            for l in sorted(env._failed_line_ids - seen):
                seq.append((t + 1, int(l)))
            seen = set(env._failed_line_ids)
            if term or trunc:
                break
        return seq
    finally:
        cfg.max_concurrent_failures = old


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--network", type=int, choices=[33, 69], default=33)
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--indep-episodes", type=int, default=40, help="episodes per scenario in the R1.2 test")
    a = ap.parse_args()
    mod = load_patched_module(a.network)
    n_lines = mod.NUM_LINES
    out = {"network": a.network, "episodes": a.episodes, "cap": mod.ENV_V2_CONFIG.max_concurrent_failures,
           "R1_8": {}, "R1_2": {}}
    for sc in SCEN:
        capped, free, binds, lost = [], [], 0, 0
        per_line_c, per_line_f = np.zeros(n_lines), np.zeros(n_lines)
        first_bind = []
        for e in range(a.episodes):
            s = 20000 + e
            c = episode(mod, s, sc, "greedy", mod.ENV_V2_CONFIG.max_concurrent_failures)
            f = episode(mod, s, sc, "greedy", None)
            nc, nf = len(c), len(f)
            capped.append(nc); free.append(nf)
            binds += int(nf > nc); lost += nf - nc
            for _, l in c: per_line_c[l] += 1
            for _, l in f: per_line_f[l] += 1
            if nf > nc:
                first_bind.append(c[-1][0])
        capped, free = np.array(capped), np.array(free)
        pc, pf = per_line_c / a.episodes, per_line_f / a.episodes
        nz = pf > 0
        out["R1_8"][sc] = {
            "failures_capped_mean": float(capped.mean()), "failures_capped_p95": float(np.percentile(capped, 95)),
            "failures_uncapped_mean": float(free.mean()), "failures_uncapped_p95": float(np.percentile(free, 95)),
            "failures_uncapped_max": int(free.max()),
            "pct_episodes_cap_binds": 100.0 * binds / a.episodes,
            "pct_failures_suppressed": 100.0 * lost / max(free.sum(), 1),
            "step_cap_reached_median": float(np.median(first_bind)) if first_bind else None,
            "per_line_prob_ratio_capped_over_uncapped_min": float((pc[nz] / pf[nz]).min()) if nz.any() else None,
            "per_line_prob_ratio_capped_over_uncapped_mean": float((pc[nz] / pf[nz]).mean()) if nz.any() else None,
        }
        print(sc, json.dumps(out["R1_8"][sc]))
        # R1.2: same seed, different policies -> same failure sequence?
        same = 0
        for e in range(a.indep_episodes):
            s = 30000 + e
            same += int(episode(mod, s, sc, "greedy", 10) == episode(mod, s, sc, "random", 10))
        out["R1_2"][sc] = {"episodes": a.indep_episodes, "identical_failure_sequences": same}
        print(sc, "R1.2 identical sequences:", same, "/", a.indep_episodes)
    p = os.path.join(ROOT, "analyses", f"r1_8_failure_cap_ieee{a.network}.json")
    json.dump(out, open(p, "w"), indent=2)
    print("saved to", os.path.relpath(p, ROOT))


if __name__ == "__main__":
    main()
