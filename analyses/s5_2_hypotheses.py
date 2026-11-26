"""
analyses/s5_2_hypotheses.py
===========================
Tests of the explanations given in Section 5.2 of the paper ("Why the learned policies fall
short"), with the TRAINED policies (no retraining), in the protocol of the official evaluation
(env seed 10000+S, deterministic policy, 20 episodes per scenario).

Methods evaluated (IEEE 33-bus, Storm and Hurricane):
    mappo        MAPPO-GNN-PIRL policy (reference; ENS must reproduce the official evaluation files)
    greedy       corrected greedy heuristic (reference)
    hyb_gsw      greedy switching + MAPPO DG/EMES dispatch      -> cost of the learned dispatch
    hyb_msw      MAPPO switching + greedy DG/EMES dispatch      -> cost of the learned switching
    mappo_phi1   MAPPO with every ISLANDED DG/EMES unit covering the whole deficit of its island
                 (phi = 1); grid-connected units, Q, EMES mode and switching from MAPPO
                 -> is the dispatch loss under-supply?
Saturation (mappo): for each applied P component (through _island_fraction_dispatch), records
whether the unit was in an island or connected to the substation and whether the action was above
+1, below -1, or within [-1, 1].
Per-step diagnostics (policies that choose the switching):
    class of the switching action, evaluated on the observation (energized buses before/after):
        best      gain = largest possible gain (includes the no-op when no closure helps)
        sub       positive gain, but smaller than the largest
        neutral   no change in energized buses although a gain was possible (missed opportunity)
        harmful   de-energizes buses
    reversals: opening a tie-line closed by the agent itself in the same episode
    switching operations: lines whose status is changed by the action
Sensitivity to the load features (mappo only): the action is recomputed with columns 1-2 (load
P, Q) multiplied by 0 and by 2; measures the fraction of steps with a different DSO action and the
mean |delta| of the DG/EMES actions.

Read-only with respect to the project: writes only to analyses/s5_2_hypotheses/.
Usage:
    python3 analyses/s5_2_hypotheses.py --workers 3
    python3 analyses/s5_2_hypotheses.py --summarize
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

os.environ["MAPPO_OBS_FAILURES"] = "1"
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "analyses", "s5_2_hypotheses")
TRAIN = os.path.join(ROOT, "training_results_v6")
# sanity reference: the official evaluation files. env.reset() takes no seed, so the random
# stream depends on the order of the scenarios: Normal and Alert are run first (and discarded)
# so that Storm and Hurricane see the same events as the official evaluation (Table 2).
OFFICIAL = os.path.join(ROOT, "evaluation_results_v6", "ieee33", "raw")
WARMUP_SCENARIOS = ["NORMAL", "ALERT"]
SEEDS = [42, 123, 456, 789, 1024, 2048, 3141, 4096, 5555, 7777]
METHODS = ["mappo", "greedy", "hyb_gsw", "hyb_msw", "mappo_phi1"]
SCENARIOS = ["STORM", "HURRICANE"]
LOAD_COLS = (1, 2)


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
        assert mod.ENV_V2_CONFIG.observe_failures
        ei = mod.EDGE_INDEX.numpy()
        ties = list(mod.TIE_LINE_INDICES)
        m = job["method"]
        mappo = _make_method(mod, "mappo_gnn_pirl", job["seed"], TRAIN, 150_000) if m != "greedy" else None
        greedy = mod.GreedyReconfigurationBaselineFixed()
        env = mod.SimulatedEnvironment(seed=EVAL_SEED_OFFSET + job["seed"], episode_length=24)
        env.eval_seed = EVAL_SEED_OFFSET + job["seed"]

        counter = {"ops": 0}
        apply = env._apply_action_to_network

        def counted(action):
            before = env.net.line.in_service.values.copy()
            apply(action)
            counter["ops"] += int((before != env.net.line.in_service.values).sum())
        env._apply_action_to_network = counted

        def n_en(x, ea):
            return int(mod._energized_mask_from_obs(x, ei, ea).sum())

        def classify(obs, dso):
            x, ea = np.asarray(obs[0]), np.asarray(obs[1])
            base = n_en(x, ea)

            def after(a):
                pos, close = a // 2, a % 2 == 1
                e2 = ea.copy()
                if close and ea.shape[1] > 4 and ea[2 * ties[pos], 4] > 0.5:
                    return base                     # damaged tie-line: the environment rejects the closure
                e2[2 * ties[pos], 0] = e2[2 * ties[pos] + 1, 0] = 1.0 if close else 0.0
                return n_en(x, e2)
            gains = [after(a) - base for a in range(2 * len(ties))]
            g, gmax = gains[dso], max(gains)
            if g < 0:
                return "harmful"
            if g == gmax:
                return "best"
            return "sub" if g > 0 else "neutral"

        sat = []
        orig_ifd = env._island_fraction_dispatch

        def ifd(action_dict):
            from envs.env_v2_patch import _components, _in_service_edges
            comp = _components(mod.NUM_BUSES, _in_service_edges(env.net))
            dg_a = np.asarray(action_dict["dg"], dtype=np.float32).reshape(-1)
            em_a = np.asarray(action_dict["emes"], dtype=np.float32).reshape(-1)
            for i, idx in enumerate(env.dg_sgen_indices):
                sat.append(("dg", comp[int(env.net.sgen.at[idx, "bus"])] != comp[0], float(dg_a[2 * i])))
            for i, idx in enumerate(env.emes_sgen_indices):
                sat.append(("emes", comp[int(env.net.sgen.at[idx, "bus"])] != comp[0], float(em_a[2 * i])))
            if m != "mappo_phi1":
                return orig_ifd(action_dict)
            # phi = 1 intervention: islanded units cover the whole deficit of their island;
            # grid-connected units keep the policy's command (storage charging is unchanged)
            orig_ifd(action_dict)
            grid = {idx: (float(env.net.sgen.at[idx, "p_mw"]), float(env.net.sgen.at[idx, "q_mvar"]))
                    for idx in list(env.dg_sgen_indices) + list(env.emes_sgen_indices)
                    if comp[int(env.net.sgen.at[idx, "bus"])] == comp[0]}
            a1 = dict(action_dict)
            dg1 = dg_a.copy(); dg1[0::2] = 1.0
            em1 = em_a.copy(); em1[0:-1:2] = 1.0
            a1["dg"], a1["emes"] = dg1, em1
            orig_ifd(a1)
            for idx, (pv, qv) in grid.items():
                env.net.sgen.at[idx, "p_mw"] = pv
                env.net.sgen.at[idx, "q_mvar"] = qv
        env._island_fraction_dispatch = ifd

        diag = {"cls": [], "rev": 0, "dso_steps": 0, "load_dso_change": [], "load_cont_change": []}

        class Hybrid:
            def __init__(self):
                self.closed_by_me = set()

            def on_episode_start(self, e):
                self.closed_by_me = set()

            def _mappo_action(self, obs):
                if job.get("load_test"):
                    x, ea, w, t = obs
                    outs = []
                    for f in (0.0, 2.0):
                        xp = np.array(x, dtype=np.float32, copy=True)
                        for c in LOAD_COLS:
                            xp[:, c] = xp[:, c] * f
                        outs.append(mappo.select_action((xp, ea, w, t)))
                    ref = mappo.select_action(obs)          # last, so that the internal state (mask) is correct
                    for o in outs:
                        diag["load_dso_change"].append(int(int(o["dso"][0]) != int(ref["dso"][0])))
                        diag["load_cont_change"].append(float(np.mean(np.abs(
                            np.concatenate([o["dg"], o["emes"][:-1]]) - np.concatenate([ref["dg"], ref["emes"][:-1]])))))
                    return ref
                return mappo.select_action(obs)

            def select_action(self, obs):
                if m == "greedy":
                    a = greedy.select_action(obs)
                elif m == "mappo":
                    a = self._mappo_action(obs)
                elif m == "hyb_gsw":
                    g = greedy.select_action(obs)
                    a = dict(self._mappo_action(obs))
                    a["dso"] = g["dso"]
                elif m == "mappo_phi1":
                    a = self._mappo_action(obs)              # phi = 1 is applied in the dispatch (ifd)
                else:                                       # hyb_msw
                    ma = self._mappo_action(obs)
                    a = greedy._der_dispatch(obs, {"dso": np.array([int(ma["dso"][0])], dtype=np.float32)})
                dso = int(a["dso"][0])
                diag["cls"].append(classify(obs, dso))
                diag["dso_steps"] += 1
                pos = dso // 2
                if dso % 2 == 1:
                    self.closed_by_me.add(pos)
                elif pos in self.closed_by_me and np.asarray(obs[1])[2 * ties[pos], 0] > 0.5:
                    diag["rev"] += 1
                    self.closed_by_me.discard(pos)
                return a

        agent = Hybrid()
        res = {}
        for sc in WARMUP_SCENARIOS:
            evaluate_agent_v2(mod, env, agent, sc, n_episodes=20)
        for sc in SCENARIOS:
            for k in ("cls", "load_dso_change", "load_cont_change"):
                diag[k] = []
            diag["rev"], diag["dso_steps"] = 0, 0
            sat.clear()
            ops0 = counter["ops"]
            r = evaluate_agent_v2(mod, env, agent, sc, n_episodes=20)
            cls = diag["cls"]
            res[sc] = {"ens_mwh": r["mean"]["ens_mwh"],
                       "crit": r["mean"]["mean_critical_served_fraction"],
                       "switching_ops_per_event": (counter["ops"] - ops0) / 20,
                       "reversals_per_event": diag["rev"] / 20,
                       "cls": {c: cls.count(c) / max(len(cls), 1) for c in ("best", "sub", "neutral", "harmful")}}
            if sat and m == "mappo":
                st = {}
                for kind in ("dg", "emes"):
                    for isl in (True, False):
                        v = np.array([a for k, i, a in sat if k == kind and i == isl])
                        key = f"{kind}_{'island' if isl else 'main'}"
                        st[key] = {"n": int(v.size),
                                   "above": float((v > 1).mean()) if v.size else None,
                                   "below": float((v < -1).mean()) if v.size else None,
                                   "phi_mean": float(np.clip(0.5 * (v + 1), 0, 1).mean()) if v.size else None}
                res[sc]["saturation"] = st
            if diag["load_dso_change"]:
                res[sc]["load_dso_change_frac"] = float(np.mean(diag["load_dso_change"]))
                res[sc]["load_cont_change_mean"] = float(np.mean(diag["load_cont_change"]))
        out = {**job, "results": res, "seconds": time.time() - t0}
        p = os.path.join(OUT, f"{m}{'_load' if job.get('load_test') else ''}_seed{job['seed']}.json")
        os.makedirs(OUT, exist_ok=True)
        json.dump(out, open(p, "w"))
        return {**job, "status": "ok", "seconds": time.time() - t0}
    except Exception:
        return {**job, "status": "error", "error": traceback.format_exc()[-1500:]}


def summarize():
    from scipy import stats
    def load(name):
        v = {}
        for s in SEEDS:
            p = os.path.join(OUT, f"{name}_seed{s}.json")
            if os.path.exists(p):
                v[s] = json.load(open(p))["results"]
        return v
    data = {m: load(m) for m in METHODS}
    lt = load("mappo_load")
    rows, sanity = [], []
    for s, r in data["mappo"].items():
        o = os.path.join(OFFICIAL, f"mappo_gnn_pirl_seed{s}.json")
        if os.path.exists(o):
            ref = json.load(open(o))["results"]
            sanity += [abs(ref[sc].get("mean", ref[sc])["ens_mwh"] - r[sc]["ens_mwh"]) for sc in SCENARIOS]
    for s, r in data["greedy"].items():
        o = os.path.join(OFFICIAL, f"greedy_fixed_seed{s}.json")
        if os.path.exists(o):
            ref = json.load(open(o))["results"]
            sanity += [abs(ref[sc].get("mean", ref[sc])["ens_mwh"] - r[sc]["ens_mwh"]) for sc in SCENARIOS]
    for sc in SCENARIOS:
        for m in METHODS:
            v = data[m]
            if not v:
                continue
            row = {"scenario": sc, "method": m, "n": len(v),
                   "ens_mwh": float(np.mean([v[s][sc]["ens_mwh"] for s in v])),
                   "ops": float(np.mean([v[s][sc]["switching_ops_per_event"] for s in v])),
                   "reversals": float(np.mean([v[s][sc]["reversals_per_event"] for s in v])),
                   "cls": {c: float(np.mean([v[s][sc]["cls"][c] for s in v])) for c in ("best", "sub", "neutral", "harmful")}}
            for refm in ("greedy", "mappo"):
                if m != refm and data[refm]:
                    c = [s for s in SEEDS if s in v and s in data[refm]]
                    a = np.array([v[s][sc]["ens_mwh"] for s in c]); b = np.array([data[refm][s][sc]["ens_mwh"] for s in c])
                    row[f"diff_vs_{refm}"] = float(np.mean(a - b))
                    row[f"p_vs_{refm}"] = float(stats.ttest_rel(a, b).pvalue) if len(c) > 1 else None
                    row[f"pw_vs_{refm}"] = float(stats.wilcoxon(a, b).pvalue) if len(c) > 5 and np.any(a != b) else None
            rows.append(row)
        if data["mappo"] and "saturation" in next(iter(data["mappo"].values()))[sc]:
            v = data["mappo"]
            agg = {}
            for key in next(iter(v.values()))[sc]["saturation"]:
                ns = [v[s][sc]["saturation"][key]["n"] for s in v]
                if sum(ns) == 0:
                    continue
                agg[key] = {f: float(np.average([v[s][sc]["saturation"][key][f] or 0 for s in v], weights=ns))
                            for f in ("above", "below", "phi_mean")}
                agg[key]["n"] = int(sum(ns))
            rows.append({"scenario": sc, "method": "mappo_saturation", **agg})
        if lt:
            rows.append({"scenario": sc, "method": "mappo_load_test", "n": len(lt),
                         "load_dso_change_frac": float(np.mean([lt[s][sc]["load_dso_change_frac"] for s in lt])),
                         "load_dso_change_max": float(np.max([lt[s][sc]["load_dso_change_frac"] for s in lt])),
                         "load_cont_change_mean": float(np.mean([lt[s][sc]["load_cont_change_mean"] for s in lt]))})
    out = {"rows": rows, "max_abs_diff_vs_official_ens": max(sanity) if sanity else None}
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print(f"sanity check (vs reference JSON): max |dENS| = {out['max_abs_diff_vs_official_ens']}")
    for r in rows:
        print(json.dumps(r))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--methods", nargs="+", default=METHODS + ["mappo_load"])
    a = ap.parse_args()
    if a.summarize:
        return summarize()
    jobs = []
    for m in a.methods:
        for s in a.seeds:
            name = m
            job = {"method": "mappo", "seed": s, "load_test": True} if m == "mappo_load" else {"method": m, "seed": s}
            if not os.path.exists(os.path.join(OUT, f"{name}_seed{s}.json")):
                jobs.append(job)
    print(f"{len(jobs)} jobs (workers={a.workers})", flush=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(run_job, jobs), 1):
            print(f"[{i}/{len(jobs)}] {r['method']}{'_load' if r.get('load_test') else ''} seed{r['seed']} {r['status']}"
                  + (f" {r['seconds']:.0f}s" if r["status"] == "ok" else "\n" + r["error"]), flush=True)
    print(f"finished in {(time.time() - t0) / 60:.1f} min")
    summarize()


if __name__ == "__main__":
    main()
