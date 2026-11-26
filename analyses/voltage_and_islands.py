"""
analyses/voltage_and_islands.py
===============================
Supplementary numbers of the paper that are read from existing result files (no simulation):

1. Non-convergent power flows and undervoltage (Section 4.6). Per method and scenario, the
   share of steps in which the AC power flow of the substation-connected component did not
   converge, the share of steps with a load bus below 0.90 pu, and the ENS when the load of
   those buses is also counted as unserved (ens_mwh_uv090). Paired t-tests over the ten
   training seeds of MAPPO-GNN-PIRL against the greedy heuristic and the causal optimizer.
2. Grid-forming units in served islands (Sections 4.9 and 5.4), from the post-hoc AC check:
   share of served island steps with a DG unit available as slack, and share of the island
   energy supplied by islands with storage only.

Usage: python3 analyses/voltage_and_islands.py
Writes analyses/voltage_and_islands.json.
"""
import glob
import json
import os

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS = [42, 123, 456, 789, 1024, 2048, 3141, 4096, 5555, 7777]
RAW = {33: os.path.join(ROOT, "evaluation_results_v6", "ieee33", "raw"),
       69: os.path.join(ROOT, "evaluation_results_v6", "ieee69", "raw")}
REF = {33: "mappo_gnn_pirl", 69: "zs33_mappo_gnn_pirl"}
METHODS = {33: ["greedy_fixed", "rolling_optimizer", "hindsight_oracle", "mappo_gnn_pirl", "mlp_mappo", "joint_ppo"],
           69: ["greedy_fixed", "rolling_optimizer", "hindsight_oracle", "zs33_mappo_gnn_pirl", "zs33_joint_ppo"]}
KEYS = ["ens_mwh", "ens_mwh_uv090", "steps_undervoltage090_pct", "steps_nonconvergent_pct"]


def _v(net, m, sc, k):
    return np.array([json.load(open(os.path.join(RAW[net], f"{m}_seed{s}.json")))["results"][sc]["mean"][k]
                     for s in SEEDS])


def voltage():
    out = []
    for net in (33, 69):
        for sc in ("STORM", "HURRICANE"):
            for m in METHODS[net]:
                out.append({"net": net, "scenario": sc, "method": m,
                            **{k: float(_v(net, m, sc, k).mean()) for k in KEYS}})
            for m in ("greedy_fixed", "rolling_optimizer"):
                for k in ("ens_mwh_uv090", "steps_undervoltage090_pct"):
                    a, b = _v(net, REF[net], sc, k), _v(net, m, sc, k)
                    out.append({"net": net, "scenario": sc, "test": f"{REF[net]} vs {m}", "metric": k,
                                "ref_mean": float(a.mean()), "method_mean": float(b.mean()),
                                "p_paired_t": float(stats.ttest_rel(a, b).pvalue)})
    return out


def islands():
    out = {}
    for net in (33, 69):
        n = dg = 0
        e = e_st = 0.0
        for f in glob.glob(os.path.join(ROOT, "analyses", "r1_3_island_acpf", f"ieee{net}", "*_seed*.json")):
            for r in json.load(open(f))["islands"]:
                if r["served_mw"] <= 0:
                    continue
                n += 1
                dg += r["slack_kind"] == "dg"
                e += r["served_mw"]
                e_st += r["served_mw"] if r["slack_kind"] != "dg" else 0.0
        out[f"ieee{net}"] = {"served_island_steps": n, "pct_with_dg_slack": 100 * dg / n,
                             "pct_energy_storage_only_islands": 100 * e_st / e}
    return out


def main():
    res = {"voltage": voltage(), "islands": islands()}
    json.dump(res, open(os.path.join(ROOT, "analyses", "voltage_and_islands.json"), "w"), indent=1)
    for r in res["voltage"]:
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}))
    print(json.dumps(res["islands"], indent=1))


if __name__ == "__main__":
    main()
