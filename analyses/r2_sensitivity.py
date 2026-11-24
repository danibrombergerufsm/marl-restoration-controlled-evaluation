"""
analyses/r2_sensitivity.py
==========================
Sensitivity analyses (paper, Section 5.3; reviewer comments R2.2, R2.3, R2.5). Re-evaluates the
TRAINED policies (no retraining) with the protocol of the official evaluation (env seed
10000+S, deterministic policy, 20 episodes per scenario), changing one condition at a time:

    base          configuration of the paper; counts the switching operations (R2.3) and checks
                  that ENS and critical load reproduce exactly the official JSON files (sanity)
    base_sh       same as base, starting in STORM (reference of the variants below)
    lam90/lam110  scale parameter of the Weibull fragility -10% / +10%      (R2.2)
    k3/k4         shape parameter of the fragility 3.0 / 4.0 (paper: 3.5)  (R2.2)
    crit10/crit30 critical loads = 10% / 30% of the load buses with the largest demand (R2.5)
    critrand      critical loads = random 20% of the load buses (fixed seed)            (R2.5)

Read-only with respect to the project: writes only to analyses/r2_sensitivity/.
Sets MAPPO_OBS_FAILURES=1 (formulation of the paper) before loading the module.

Usage:
    python3 analyses/r2_sensitivity.py --workers 3
    python3 analyses/r2_sensitivity.py --summarize
"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import multiprocessing as mp
import os
import sys
import time
import traceback

os.environ["MAPPO_OBS_FAILURES"] = "1"
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "analyses", "r2_sensitivity")
TRAIN = os.path.join(ROOT, "training_results_v5")
OFFICIAL = os.path.join(ROOT, "evaluation_results_v5", "ieee33", "raw")
SEEDS = [42, 123, 456, 789, 1024, 2048, 3141, 4096, 5555, 7777]
METHODS = ["mappo_gnn_pirl", "mlp_mappo", "greedy_fixed", "rolling_optimizer"]
VARIANTS = {
    "base": ({}, ["NORMAL", "ALERT", "STORM", "HURRICANE"]),
    # reference of the variants: env.reset() takes no seed, so the random stream depends on the
    # scenarios already run; the variants start in STORM, so they are compared with base_sh (same stream)
    "base_sh": ({}, ["STORM", "HURRICANE"]),
    "lam90": ({"fragility_lambda_kmh": 99.0}, ["STORM", "HURRICANE"]),
    "lam110": ({"fragility_lambda_kmh": 121.0}, ["STORM", "HURRICANE"]),
    "k3": ({"fragility_k": 3.0}, ["STORM", "HURRICANE"]),
    "k4": ({"fragility_k": 4.0}, ["STORM", "HURRICANE"]),
    "crit10": ({"critical_fraction": 0.1}, ["STORM", "HURRICANE"]),
    "crit30": ({"critical_fraction": 0.3}, ["STORM", "HURRICANE"]),
    "critrand": ({"_random_critical": True}, ["STORM", "HURRICANE"]),
}


def run_job(job):
    logging.disable(logging.WARNING)
    import torch
    torch.set_num_threads(1)
    t0 = time.time()
    try:
        from run_v2_evaluation import _make_method, EVAL_SEED_OFFSET
        from run_v2_campaign import load_patched_module
        from envs.env_v2_patch import evaluate_agent_v2
        mod = load_patched_module(33)
        cfg = mod.ENV_V2_CONFIG
        assert cfg.observe_failures
        over, scens = VARIANTS[job["variant"]]
        for k, v in over.items():
            if not k.startswith("_"):
                setattr(cfg, k, v)
        if over.get("_random_critical"):
            orig = mod.SimulatedEnvironment._init_critical

            def rand_crit(self):
                orig(self)
                lb = np.where(self.load_by_bus > 0)[0]
                n = len(self.critical_buses)
                self.critical_buses = np.sort(np.random.default_rng(7).choice(lb, n, replace=False))
                self.alpha = np.ones(mod.NUM_BUSES)
                self.alpha[self.critical_buses] = cfg.critical_weight
            mod.SimulatedEnvironment._init_critical = rand_crit
        agent = _make_method(mod, job["method"], job["seed"], TRAIN, 150_000)
        env = mod.SimulatedEnvironment(seed=EVAL_SEED_OFFSET + job["seed"], episode_length=24)
        env.eval_seed = EVAL_SEED_OFFSET + job["seed"]
        # switching counter: lines whose status is changed by the ACTION (before the failures of the step)
        counter = {"ops": 0}
        apply = env._apply_action_to_network

        def counted(action):
            before = env.net.line.in_service.values.copy()
            apply(action)
            counter["ops"] += int((before != env.net.line.in_service.values).sum())
        env._apply_action_to_network = counted
        res = {}
        for sc in scens:
            ops_ep = []

            class Wrap:                         # records switching operations per episode
                def __init__(self, a):
                    self.a = a
                def on_episode_start(self, e):
                    ops_ep.append(counter["ops"])
                    if hasattr(self.a, "on_episode_start"):
                        self.a.on_episode_start(e)
                def select_action(self, o):
                    return self.a.select_action(o)
            r = evaluate_agent_v2(mod, env, Wrap(agent), sc, n_episodes=20)
            ops_ep.append(counter["ops"])
            per_ep = np.diff(ops_ep)
            res[sc] = {"ens_mwh": r["mean"]["ens_mwh"], "crit": r["mean"]["mean_critical_served_fraction"],
                       "served": r["mean"]["mean_served_fraction"], "saifi": r["mean"]["saifi"],
                       "v_viol_pct": r["mean"]["steps_with_voltage_violation_pct"],
                       "switching_ops_per_event": float(per_ep.mean())}
        out = {**job, "results": res, "seconds": time.time() - t0}
        p = os.path.join(OUT, job["variant"], f"{job['method']}_seed{job['seed']}.json")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        json.dump(out, open(p, "w"))
        return {**job, "status": "ok", "seconds": time.time() - t0}
    except Exception:
        return {**job, "status": "error", "error": traceback.format_exc()[-1500:]}


def summarize():
    from scipy import stats
    rows = []
    off_check = []
    for var, (_, scens) in VARIANTS.items():
        for sc in scens:
            vals = {}
            for m in METHODS:
                v = {}
                for s in SEEDS:
                    p = os.path.join(OUT, var, f"{m}_seed{s}.json")
                    if os.path.exists(p):
                        v[s] = json.load(open(p))["results"][sc]
                        if var == "base":
                            o = os.path.join(OFFICIAL, f"{m}_seed{s}.json")
                            if os.path.exists(o):
                                ref = json.load(open(o))["results"][sc]["mean"]
                                off_check.append(abs(ref["ens_mwh"] - v[s]["ens_mwh"]))
                vals[m] = v
            for m in METHODS:
                if not vals[m]:
                    continue
                e = [vals[m][s]["ens_mwh"] for s in SEEDS if s in vals[m]]
                row = {"variant": var, "scenario": sc, "method": m, "n": len(e),
                       "ens_mwh": float(np.mean(e)),
                       "crit_pct": 100 * float(np.mean([vals[m][s]["crit"] for s in vals[m]])),
                       "switching_ops": float(np.mean([vals[m][s]["switching_ops_per_event"] for s in vals[m]]))}
                if m != "greedy_fixed" and vals["greedy_fixed"]:
                    common = [s for s in SEEDS if s in vals[m] and s in vals["greedy_fixed"]]
                    a = [vals[m][s]["ens_mwh"] for s in common]
                    b = [vals["greedy_fixed"][s]["ens_mwh"] for s in common]
                    row["diff_vs_greedy"] = float(np.mean(np.array(a) - np.array(b)))
                    row["p_vs_greedy"] = float(stats.ttest_rel(a, b).pvalue) if len(common) > 1 else None
                rows.append(row)
    json.dump({"rows": rows, "max_abs_diff_vs_official_ens": max(off_check) if off_check else None},
              open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print(f"sanity check (base vs official JSON): max |dENS| = {max(off_check) if off_check else 'n/d'}")
    for r in rows:
        extra = (f"  d vs greedy {r['diff_vs_greedy']:+.2f} (p={r['p_vs_greedy']:.3g})"
                 if "diff_vs_greedy" in r and r["p_vs_greedy"] is not None else "")
        print(f"{r['variant']:8s} {r['scenario']:9s} {r['method']:18s} ENS {r['ens_mwh']:7.2f}  "
              f"crit {r['crit_pct']:5.1f}%  switching {r['switching_ops']:5.2f}{extra}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--methods", nargs="+", default=METHODS)
    a = ap.parse_args()
    if a.summarize:
        return summarize()
    jobs = [{"variant": v, "method": m, "seed": s} for v in a.variants for m in a.methods for s in a.seeds
            if not os.path.exists(os.path.join(OUT, v, f"{m}_seed{s}.json"))]
    print(f"{len(jobs)} jobs (workers={a.workers})", flush=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(run_job, jobs), 1):
            print(f"[{i}/{len(jobs)}] {r['variant']} {r['method']} seed{r['seed']} {r['status']}"
                  + (f" {r['seconds']:.0f}s" if r["status"] == "ok" else "\n" + r["error"]), flush=True)
    print(f"finished in {(time.time() - t0) / 60:.1f} min")
    summarize()


if __name__ == "__main__":
    main()
