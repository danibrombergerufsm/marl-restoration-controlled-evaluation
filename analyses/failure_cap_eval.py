"""
analyses/failure_cap_eval.py
============================
Sensitivity of the main comparison to the cap on failed lines (paper, Section 4.4; reviewer
comment R1.8). The trained policies and the benchmarks are re-evaluated, without retraining,
with the cap raised from 10 to 20 failed lines and with no cap. Everything else is as in the
official evaluation (run_v2_evaluation.py): same policies, environment seed 10000+S, 20 events
per scenario, scenarios in the same order. The environment draws one random number per line
and one permutation per step whatever the cap, so the wind and the draws are identical for all
caps and the comparison between caps is paired; with cap 10 the official results are reproduced
exactly (checked by this script).

The learned policies were trained with the cap of 10, so with a higher cap they also face more
failed lines than in training; the heuristic and the optimizer are not trained.

Usage:
    MAPPO_OBS_FAILURES=1 python3 analyses/failure_cap_eval.py --workers 6
    MAPPO_OBS_FAILURES=1 python3 analyses/failure_cap_eval.py --summary-only
Output: analyses/failure_cap_eval/ieee<N>/cap<K>/<method>_seed<S>.json and
        analyses/failure_cap_eval/summary.json.
"""
from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import os
import sys
import time
import traceback

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

SEEDS = [42, 123, 456, 789, 1024, 2048, 3141, 4096, 5555, 7777]
CAPS = {"10": 10, "20": 20, "none": None}
METHODS = {33: ["greedy_fixed", "rolling_optimizer", "mappo_gnn_pirl"],
           69: ["greedy_fixed", "rolling_optimizer", "zs33_mappo_gnn_pirl"]}
REF = {33: "mappo_gnn_pirl", 69: "zs33_mappo_gnn_pirl"}
SCENARIOS = ["NORMAL", "ALERT", "STORM", "HURRICANE"]
TESTED = ["STORM", "HURRICANE"]
KEYS = ["ens_mwh", "ens_mwh_uv090", "failed_lines_end", "steps_nonconvergent_pct"]
OUT = os.path.join(ROOT, "analyses", "failure_cap_eval")
TRAIN = os.path.join(ROOT, "training_results_v6")
OFFICIAL = os.path.join(ROOT, "evaluation_results_v6")


def _path(net, cap, method, seed):
    return os.path.join(OUT, f"ieee{net}", f"cap{cap}", f"{method}_seed{seed}.json")


def run_job(job):
    logging.disable(logging.WARNING)
    import torch
    torch.set_num_threads(1)
    t0 = time.time()
    try:
        from run_v2_campaign import load_patched_module
        from run_v2_evaluation import _make_method, EVAL_SEED_OFFSET
        from envs.env_v2_patch import evaluate_agent_v2
        mod = load_patched_module(job["net"])
        cap = CAPS[job["cap"]]
        mod.ENV_V2_CONFIG.max_concurrent_failures = cap if cap is not None else 10 ** 6
        agent = _make_method(mod, job["method"], job["seed"], TRAIN, 150_000)
        env = mod.SimulatedEnvironment(seed=EVAL_SEED_OFFSET + job["seed"], episode_length=24)
        env.eval_seed = EVAL_SEED_OFFSET + job["seed"]
        res = {}
        for sc in SCENARIOS:
            r = evaluate_agent_v2(mod, env, agent, sc, n_episodes=20)
            res[sc] = {"mean": r["mean"], "std": r["std"], "episodes": r["episodes"]}
        p = _path(job["net"], job["cap"], job["method"], job["seed"])
        os.makedirs(os.path.dirname(p), exist_ok=True)
        json.dump({**job, "results": res, "seconds": time.time() - t0}, open(p, "w"))
        return {**job, "status": "ok", "seconds": time.time() - t0}
    except Exception:
        return {**job, "status": "error", "error": traceback.format_exc()[-1500:]}


def _holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, k in enumerate(order):
        run = max(run, (len(p) - i) * p[k])
        adj[k] = min(run, 1.0)
    return adj


def summarize():
    from scipy import stats
    load = lambda n, c, m, s, sc, k: json.load(open(_path(n, c, m, s)))["results"][sc]["mean"][k]
    out = {"reproduction_cap10": {}, "means": [], "tests": []}
    # exact reproduction of the official evaluation with cap 10
    for net, ms in METHODS.items():
        diffs = []
        for m in ms:
            for s in SEEDS:
                off = json.load(open(os.path.join(OFFICIAL, f"ieee{net}", "raw", f"{m}_seed{s}.json")))["results"]
                for sc in SCENARIOS:
                    for k in ("ens_mwh", "ens_mwh_uv090"):
                        diffs.append(abs(off[sc]["mean"][k] - load(net, "10", m, s, sc, k)))
        out["reproduction_cap10"][f"ieee{net}"] = {"max_abs_diff": float(max(diffs)), "n_values": len(diffs)}
    for net, ms in METHODS.items():
        for cap in CAPS:
            for sc in TESTED:
                for m in ms:
                    out["means"].append({"net": net, "cap": cap, "scenario": sc, "method": m,
                                         **{k: float(np.mean([load(net, cap, m, s, sc, k) for s in SEEDS]))
                                            for k in KEYS}})
                for a, b in ((REF[net], "greedy_fixed"), ("rolling_optimizer", "greedy_fixed")):
                    x = np.array([load(net, cap, a, s, sc, "ens_mwh") for s in SEEDS])
                    y = np.array([load(net, cap, b, s, sc, "ens_mwh") for s in SEEDS])
                    out["tests"].append({"net": net, "cap": cap, "scenario": sc, "test": f"{a} vs {b}",
                                         "mean_a": float(x.mean()), "mean_b": float(y.mean()),
                                         "diff": float((x - y).mean()),
                                         "p_paired_t": float(stats.ttest_rel(x, y).pvalue)})
    # Holm within each family: same cap, both feeders, both scenarios, both comparisons (8 tests)
    for cap in CAPS:
        idx = [i for i, t in enumerate(out["tests"]) if t["cap"] == cap]
        for i, ph in zip(idx, _holm([out["tests"][i]["p_paired_t"] for i in idx])):
            out["tests"][i]["p_holm"] = float(ph)
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print(json.dumps(out["reproduction_cap10"]))
    for t in out["tests"]:
        print(f'{t["net"]} cap={t["cap"]:>4} {t["scenario"]:9} {t["test"]:42} '
              f'{t["mean_a"]:7.2f} {t["mean_b"]:7.2f} diff={t["diff"]:+6.2f} p={t["p_paired_t"]:.4f} pH={t["p_holm"]:.3f}')
    for r in out["means"]:
        print(r["net"], r["cap"], r["scenario"], r["method"], {k: round(v, 2) for k, v in r.items() if k in KEYS})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    if not a.summary_only:
        jobs = [dict(net=n, cap=c, method=m, seed=s) for n, ms in METHODS.items() for c in CAPS
                for m in ms for s in SEEDS if not os.path.exists(_path(n, c, m, s))]
        print(len(jobs), "jobs", flush=True)
        with mp.get_context("spawn").Pool(a.workers) as pool:
            for i, r in enumerate(pool.imap_unordered(run_job, jobs), 1):
                print(i, r["net"], r["cap"], r["method"], r["seed"], r["status"],
                      round(r.get("seconds", 0)), r.get("error", ""), flush=True)
    summarize()


if __name__ == "__main__":
    main()
