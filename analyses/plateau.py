"""
analyses/plateau.py
===================
Learning plateau of MAPPO-GNN-PIRL (paper, Section 5.2): ENS per event of the policy at
30k training steps against the final policy (150k), paired over the ten training seeds
(paired t-test), in Storm and Hurricane. Reads only the evaluation files.

Usage: python3 analyses/plateau.py [--campaign v6]
Writes analyses/plateau.json.
"""
import argparse
import json
import os

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS = [42, 123, 456, 789, 1024, 2048, 3141, 4096, 5555, 7777]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", default="v6")
    ap.add_argument("--step", type=int, default=30000)
    a = ap.parse_args()
    final = os.path.join(ROOT, f"evaluation_results_{a.campaign}", "ieee33", "raw")
    early = os.path.join(ROOT, f"evaluation_results_{a.campaign}_ckpt", f"step{a.step}", "ieee33", "raw")
    out = {}
    for sc in ("STORM", "HURRICANE"):
        e, f = [], []
        for s in SEEDS:
            fe = os.path.join(early, f"mappo_gnn_pirl_seed{s}.json")
            ff = os.path.join(final, f"mappo_gnn_pirl_seed{s}.json")
            if os.path.exists(fe) and os.path.exists(ff):
                e.append(json.load(open(fe))["results"][sc]["mean"]["ens_mwh"])
                f.append(json.load(open(ff))["results"][sc]["mean"]["ens_mwh"])
        e, f = np.array(e), np.array(f)
        out[sc] = {"n_seeds": len(e), f"ens_step{a.step}": float(e.mean()), "ens_step150000": float(f.mean()),
                   "p_paired_t": float(stats.ttest_rel(e, f).pvalue)}
        print(sc, json.dumps(out[sc]))
    json.dump(out, open(os.path.join(ROOT, "analyses", "plateau.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
