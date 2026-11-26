"""
compute_stats.py
================
Paired statistics reported in the paper. Each family of tests is corrected
separately with the Holm-Bonferroni procedure:

    main33   MAPPO-GNN-PIRL vs {greedy, optimizer, oracle, MAPPO-MLP, Joint PPO}
             x {Alert, Storm, Hurricane} x {ENS, critical load served, SAIFI}   (45 tests, 10 seeds)
    ablation MAPPO-GNN-PIRL vs {w/o island-deficit action, w/o mask, w/o penalty}
             x {Alert, Storm, Hurricane} x {ENS}                                 (9 tests, 5 seeds)
    zs69     MAPPO-GNN-PIRL (zero-shot) vs {greedy, optimizer, Joint PPO zero-shot}
             x {Alert, Storm, Hurricane} x {ENS, SAIFI}                          (18 tests, 10 seeds)

Test: paired t-test (seeds as units); paired Wilcoxon test as a non-parametric
check; 95% bootstrap CI (10,000 resamples) of the mean difference.
Output: evaluation_results_<campaign>/stats_<campaign>_<greedy>.csv

Usage: python3 compute_stats.py            (paper: campaign v6, corrected greedy heuristic)
       python3 compute_stats.py --campaign v6 --greedy greedy_fixed
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np
from scipy.stats import ttest_rel, wilcoxon

ROOT = os.path.dirname(os.path.abspath(__file__))
S10 = [42, 123, 456, 789, 1024, 2048, 3141, 4096, 5555, 7777]
SCEN = ["ALERT", "STORM", "HURRICANE"]
CAMP = "v6"  # set by --campaign


def _alert100(raw_dir: str, scen: str) -> str:
    """In Alert, uses the evaluation with 100 events per seed (evaluation_results_<campaign>_alert100*)
    when it exists; 20 events per seed in the other scenarios."""
    if scen != "ALERT":
        return raw_dir
    rel = os.path.relpath(raw_dir, ROOT)
    E = f"evaluation_results_{CAMP}"
    for src, dst in ((E + "_ckpt", E + "_alert100_ckpt"),
                     (E + os.sep, E + "_alert100" + os.sep)):
        if rel.startswith(src):
            cand = os.path.join(ROOT, dst + rel[len(src):])
            return cand if os.path.isdir(cand) else raw_dir
    return raw_dir


def _v(raw, m, sc, k, seeds):
    raw = _alert100(raw, sc)
    return np.array([json.load(open(os.path.join(raw, f"{m}_seed{s}.json")))["results"][sc]["mean"][k] for s in seeds])


def _holm(p):
    p = np.asarray(p); order = np.argsort(p); n = len(p); adj = np.empty(n); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (n - r) * p[i])); adj[i] = run
    return adj


def _boot(d, n=10_000):
    rng = np.random.default_rng(0)
    return np.percentile(rng.choice(d, (n, len(d))).mean(1), [2.5, 97.5])


def family(name, raw, ref, others, metrics, seeds):
    rows = []
    for m in others:
        for sc in SCEN:
            for k in metrics:
                a, b = _v(raw, ref, sc, k, seeds), _v(raw, m, sc, k, seeds)
                d = a - b
                pt = ttest_rel(a, b).pvalue if np.any(d != 0) else 1.0
                try:
                    pw = wilcoxon(a, b).pvalue
                except ValueError:
                    pw = 1.0
                lo, hi = _boot(d)
                sd = d.std(ddof=1)
                rows.append(dict(family=name, method=m, scenario=sc, metric=k, n=len(seeds), ref_mean=a.mean(),
                                 method_mean=b.mean(), diff=d.mean(), ci_lo=lo, ci_hi=hi,
                                 cohen_dz=d.mean() / sd if sd > 0 else 0.0, p_t=pt, p_wilcoxon=pw))
    for r, h in zip(rows, _holm([r["p_t"] for r in rows])):
        r["p_holm"] = h
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", default="v6", help="suffix of the evaluation_results_<campaign> folders")
    ap.add_argument("--greedy", default="greedy_fixed", help="greedy heuristic compared (greedy_v2 | greedy_fixed)")
    args = ap.parse_args()
    CAMP, G = args.campaign, args.greedy
    E = f"evaluation_results_{CAMP}"
    r33 = os.path.join(ROOT, E, "ieee33", "raw")
    r69 = os.path.join(ROOT, E, "ieee69", "raw")
    rows = family("main33", r33, "mappo_gnn_pirl",
                  [G, "rolling_optimizer", "hindsight_oracle", "mlp_mappo", "joint_ppo"],
                  ["ens_mwh", "mean_critical_served_fraction", "saifi"], S10)
    rows += family("ablation", r33, "mappo_gnn_pirl", ["no_island_action", "no_action_mask", "no_physics"],
                   ["ens_mwh"], S10[:5])
    rows += family("zs69", r69, "zs33_mappo_gnn_pirl", [G, "rolling_optimizer", "zs33_joint_ppo"],
                   ["ens_mwh", "saifi"], S10)
    out = os.path.join(ROOT, E, f"stats_{CAMP}.csv" if G == "greedy_v2" else f"stats_{CAMP}_{G}.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows:
        if r["p_holm"] < 0.05 or r["method"] == G:
            print(f"{r['family']:8s} {r['method']:20s} {r['scenario']:9s} {r['metric'][:12]:12s} "
                  f"ref={r['ref_mean']:.3f} m={r['method_mean']:.3f} d={r['diff']:+.3f} "
                  f"[{r['ci_lo']:+.3f},{r['ci_hi']:+.3f}] p_holm={r['p_holm']:.4f} pW={r['p_wilcoxon']:.4f}")
    print("saved to", os.path.relpath(out, ROOT))
