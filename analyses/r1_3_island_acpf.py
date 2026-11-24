"""
analyses/r1_3_island_acpf.py
============================
Post-hoc AC power-flow check of DER-supplied islands (paper, Section 4.9; reviewer comments
R1.3 and R2.1).

In the v2 environment, the load served inside an island supplied by DG/EMES is decided by
ACTIVE-POWER balance (compute_served_fraction); the AC power flow of the environment covers
only the component connected to the substation (pandapower drops buses without ext_grid).
This script checks after the fact, without changing the environment or the policies, whether
each island declared as served admits a feasible AC operating point.

Protocol (identical to the official evaluation): trained policies, deterministic policy,
env seed 10000+S, 20 episodes per scenario, scenarios run in the order of the official
evaluation (NORMAL, ALERT, STORM, HURRICANE) to reproduce exactly the same events.

At each step and in each island with served load > 0:
  * sub-network = island buses + in-service lines between them (parameters of the feeder);
  * loads = nominal P and Q x served fraction of the bus (shedding at constant power factor);
  * an EMES charging inside the island is a load (the environment ignores it in the balance);
  * grid-forming unit (slack, V = 1.0 pu) = the injecting DG unit with the largest rating
    (without DG, the injecting EMES with the largest rating);
  * droop-like sharing, iterated to convergence: total P (load + losses) shared in proportion
    to the environment's dispatch; total Q shared in proportion to the modelled reactive
    capability (DG 0.2 Mvar, EMES 0.1 Mvar, the action limits of the environment);
  * Newton-Raphson AC power flow.
Criteria (all must hold for the island to be "feasible"):
  convergence; 0.95 <= V <= 1.05 pu; line loading <= 100%;
  total DER P <= P credited to the island by the environment; |total Q| <= reactive capability.
Two ENS corrections: (i) strict, all the load of infeasible islands counts as unserved;
(ii) minimum shedding, the smallest load reduction (constant power factor) that satisfies the
P and Q limits (islands with voltage/line violations or without convergence count in full).
Also recorded: V within [0.90, 1.10] (wider band) and a second attempt with the slack
voltage set-point at {1.025, 1.05} pu when 1.0 pu violates the voltage limits.

Output: analyses/r1_3_island_acpf/ieee<N>/<method>_seed<S>.json and summary.json.

Usage:
    python3 analyses/r1_3_island_acpf.py --network 33 --workers 3
    python3 analyses/r1_3_island_acpf.py --network 69 --workers 3
    python3 analyses/r1_3_island_acpf.py --network 33 --summarize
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
OUT = os.path.join(ROOT, "analyses", "r1_3_island_acpf")
TRAIN = os.path.join(ROOT, "training_results_v6")
SEEDS = [42, 123, 456, 789, 1024, 2048, 3141, 4096, 5555, 7777]
SCENARIOS = ["NORMAL", "ALERT", "STORM", "HURRICANE"]     # order of the official evaluation
METHODS = {33: ["mappo_gnn_pirl", "mlp_mappo", "greedy_fixed", "rolling_optimizer"],
           69: ["zs33_mappo_gnn_pirl", "greedy_fixed", "rolling_optimizer"]}
Q_CAP = {"dg": 0.2, "emes": 0.1}                         # Mvar, action limits of the environment
V_LIM, V_LIM_WIDE = (0.95, 1.05), (0.90, 1.10)


def _components(n, edges):
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for u, v in edges:
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
    return np.array([find(i) for i in range(n)])


def check_islands(env, frac):
    """AC power flow of each served island. Returns a list of records (one per island)."""
    import pandapower as pp
    net = env.net
    n = len(net.bus)
    lines = net.line[net.line.in_service]
    comp = _components(n, list(zip(lines.from_bus.astype(int), lines.to_bus.astype(int))))
    main = comp[0]
    load_p = np.zeros(n)
    load_q = np.zeros(n)
    for _, r in net.load.iterrows():
        load_p[int(r.bus)] += r.p_mw * r.scaling
        load_q[int(r.bus)] += r.q_mvar * r.scaling
    units = [(int(i), "dg") for i in env.dg_sgen_indices] + [(int(i), "emes") for i in env.emes_sgen_indices]
    recs = []
    for c in sorted(set(comp.tolist()) - {main}):
        buses = np.where(comp == c)[0]
        served_p = float((load_p[buses] * frac[buses]).sum())
        if served_p <= 1e-9:
            continue
        isl = [(i, k) for i, k in units if comp[int(net.sgen.at[i, "bus"])] == c]
        disp = {i: float(net.sgen.at[i, "p_mw"]) for i, _ in isl}
        gen = [(i, k) for i, k in isl if disp[i] > 1e-9]          # unidades injetando P
        charging = sum(-disp[i] for i, _ in isl if disp[i] < -1e-9)  # charging EMES = load
        p_avail = sum(disp[i] for i, _ in gen)                     # P credited to the island by the environment
        q_cap = sum(Q_CAP[k] for _, k in isl)
        rec = {"served_mw": served_p, "n_buses": int(len(buses)), "n_der": len(isl), "p_avail": p_avail,
               "charging_mw": charging, "q_cap": q_cap}
        if not gen:
            rec.update(converged=False, feasible=False, reason="no_injection", min_shed_mw=served_p)
            recs.append(rec)
            continue
        dgs = [u for u in gen if u[1] == "dg"]
        slack_i, slack_k = max(dgs or gen, key=lambda u: (float(net.sgen.at[u[0], "max_p_mw"]), -u[0]))
        rec["slack_kind"] = slack_k
        others = [(i, k) for i, k in isl if i != slack_i]

        def solve(vset):
            sub = pp.create_empty_network(sn_mva=float(net.sn_mva))
            bmap = {int(b): pp.create_bus(sub, vn_kv=float(net.bus.at[b, "vn_kv"])) for b in buses}
            for _, r in lines.iterrows():
                if int(r.from_bus) in bmap and int(r.to_bus) in bmap:
                    pp.create_line_from_parameters(
                        sub, bmap[int(r.from_bus)], bmap[int(r.to_bus)], length_km=float(r.length_km),
                        r_ohm_per_km=float(r.r_ohm_per_km), x_ohm_per_km=float(r.x_ohm_per_km),
                        c_nf_per_km=float(r.c_nf_per_km), max_i_ka=float(r.max_i_ka))
            for b in buses:
                if load_p[b] > 0 or load_q[b] != 0:
                    pp.create_load(sub, bmap[int(b)], p_mw=load_p[b] * frac[b], q_mvar=load_q[b] * frac[b])
            for i, _ in isl:
                if disp[i] < -1e-9:                                 # EMES carregando consome P
                    pp.create_load(sub, bmap[int(net.sgen.at[i, "bus"])], p_mw=-disp[i], q_mvar=0.0)
            sg = {i: pp.create_sgen(sub, bmap[int(net.sgen.at[i, "bus"])], p_mw=0.0, q_mvar=0.0)
                  for i, _ in others}
            pp.create_ext_grid(sub, bmap[int(net.sgen.at[slack_i, "bus"])], vm_pu=vset)
            # droop-like sharing: P in proportion to the dispatch, Q in proportion to the capability
            p_tot = served_p + charging
            q_tot = float((load_q[buses] * frac[buses]).sum())
            for _ in range(5):
                for i, k in others:
                    sub.sgen.at[sg[i], "p_mw"] = p_tot * max(disp[i], 0.0) / p_avail
                    sub.sgen.at[sg[i], "q_mvar"] = q_tot * Q_CAP[k] / q_cap
                try:
                    pp.runpp(sub, algorithm="nr", max_iteration=50)
                except Exception:
                    return {"converged": False, "feasible": False}
                p_tot = float(sub.sgen.p_mw.sum() + sub.res_ext_grid.p_mw.iloc[0])
                q_tot = float(sub.sgen.q_mvar.sum() + sub.res_ext_grid.q_mvar.iloc[0])
            vm = sub.res_bus.vm_pu.values
            ld = sub.res_line.loading_percent.values if len(sub.line) else np.zeros(1)
            r = {"converged": True, "vmin": float(vm.min()), "vmax": float(vm.max()),
                 "max_loading": float(ld.max()), "p_der": p_tot, "q_der": q_tot,
                 "losses_mw": float(sub.res_line.pl_mw.sum()) if len(sub.line) else 0.0}
            r["v_ok"] = V_LIM[0] - 1e-6 <= r["vmin"] and r["vmax"] <= V_LIM[1] + 1e-6
            r["v_ok_wide"] = V_LIM_WIDE[0] - 1e-6 <= r["vmin"] and r["vmax"] <= V_LIM_WIDE[1] + 1e-6
            r["line_ok"] = r["max_loading"] <= 100.0 + 1e-6
            r["p_ok"] = p_tot <= p_avail * (1 + 1e-4) + 1e-6
            r["q_ok"] = abs(q_tot) <= q_cap + 1e-6
            r["feasible"] = r["v_ok"] and r["line_ok"] and r["p_ok"] and r["q_ok"]
            # smallest shedding (constant power factor) that satisfies P and Q, with V and lines kept
            keep = min(1.0, p_avail / max(p_tot, 1e-9), q_cap / max(abs(q_tot), 1e-9))
            r["min_shed_mw"] = served_p * (1.0 - keep) if (r["v_ok"] and r["line_ok"]) else served_p
            return r

        r = solve(1.0)
        rec.update(r)
        rec["feasible_with_vset"] = 1.0 if r["feasible"] else None
        if r["converged"] and not r["v_ok"]:
            for vset in (1.025, 1.05):
                r2 = solve(vset)
                if r2.get("feasible"):
                    rec["feasible_with_vset"] = vset
                    break
        if not r["converged"]:
            rec["min_shed_mw"] = served_p
        recs.append(rec)
    return recs


def run_job(job):
    logging.disable(logging.WARNING)
    import torch
    torch.set_num_threads(1)
    t0 = time.time()
    try:
        from run_v2_evaluation import _make_method, EVAL_SEED_OFFSET
        from run_v2_campaign import load_patched_module
        from envs.env_v2_patch import evaluate_agent_v2
        mod = load_patched_module(job["network"])
        assert mod.ENV_V2_CONFIG.observe_failures
        agent = _make_method(mod, job["method"], job["seed"], TRAIN, 150_000)
        env = mod.SimulatedEnvironment(seed=EVAL_SEED_OFFSET + job["seed"], episode_length=24)
        env.eval_seed = EVAL_SEED_OFFSET + job["seed"]
        log = []
        step = env.step

        def checked_step(action):
            out = step(action)
            frac = env._compute_served_fraction()
            for r in check_islands(env, frac):
                r["scenario"] = env.current_scenario_name
                r["t"] = int(env.step_count)
                log.append(r)
            return out
        env.step = checked_step
        res = {}
        for sc in SCENARIOS:
            r = evaluate_agent_v2(mod, env, agent, sc, n_episodes=20)
            res[sc] = {"ens_mwh": r["mean"]["ens_mwh"], "crit": r["mean"]["mean_critical_served_fraction"]}
        out = {**job, "eval": res, "islands": log, "seconds": time.time() - t0}
        p = os.path.join(OUT, f"ieee{job['network']}", f"{job['method']}_seed{job['seed']}.json")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        json.dump(out, open(p, "w"))
        return {**job, "status": "ok", "seconds": time.time() - t0}
    except Exception:
        return {**job, "status": "error", "error": traceback.format_exc()[-1500:]}


def summarize(network):
    d = os.path.join(OUT, f"ieee{network}")
    off = os.path.join(ROOT, "evaluation_results_v6", f"ieee{network}", "raw")
    rows, check = [], []
    dt = 1.0
    for m in METHODS[network]:
        files = [os.path.join(d, f"{m}_seed{s}.json") for s in SEEDS]
        data = [json.load(open(f)) for f in files if os.path.exists(f)]
        if not data:
            continue
        for x in data:
            o = os.path.join(off, f"{m}_seed{x['seed']}.json")
            if os.path.exists(o):
                ref = json.load(open(o))["results"]
                check += [abs(ref[sc]["mean"]["ens_mwh"] - x["eval"][sc]["ens_mwh"]) for sc in SCENARIOS]
        for sc in SCENARIOS:
            isl = [r for x in data for r in x["islands"] if r["scenario"] == sc]
            n_ep = 20 * len(data)
            e_isl = sum(r["served_mw"] for r in isl) * dt
            infeas = [r for r in isl if not r["feasible"]]
            infeas_adj = [r for r in isl if r.get("feasible_with_vset") is None]
            ens = float(np.mean([x["eval"][sc]["ens_mwh"] for x in data]))
            # ENS if the load of infeasible islands were counted as unserved (per episode)
            ens_pen = ens + sum(r["served_mw"] for r in infeas) * dt / n_ep
            ens_pen_adj = ens + sum(r["served_mw"] for r in infeas_adj) * dt / n_ep
            conv = [r for r in isl if r["converged"]]
            ens_minshed = ens + sum(r["min_shed_mw"] for r in isl) * dt / n_ep
            row = {"method": m, "scenario": sc, "n_seeds": len(data), "island_steps": len(isl),
                   "island_energy_mwh_per_event": e_isl / n_ep,
                   "pct_converged": 100 * len(conv) / len(isl) if isl else None,
                   "pct_feasible": 100 * (len(isl) - len(infeas)) / len(isl) if isl else None,
                   "pct_feasible_with_vset": 100 * (len(isl) - len(infeas_adj)) / len(isl) if isl else None,
                   "pct_energy_infeasible": 100 * sum(r["served_mw"] for r in infeas) / e_isl if e_isl else None,
                   "pct_v_viol": 100 * sum(1 for r in conv if not r["v_ok"]) / len(conv) if conv else None,
                   "pct_v_viol_wide": 100 * sum(1 for r in conv if not r["v_ok_wide"]) / len(conv) if conv else None,
                   "pct_line_viol": 100 * sum(1 for r in conv if not r["line_ok"]) / len(conv) if conv else None,
                   "pct_p_slack_viol": 100 * sum(1 for r in conv if not r["p_ok"]) / len(conv) if conv else None,
                   "pct_q_slack_viol": 100 * sum(1 for r in conv if not r["q_ok"]) / len(conv) if conv else None,
                   "vmin_p5": float(np.percentile([r["vmin"] for r in conv], 5)) if conv else None,
                   "vmin_min": float(min(r["vmin"] for r in conv)) if conv else None,
                   "vmax_max": float(max(r["vmax"] for r in conv)) if conv else None,
                   "max_loading_max": float(max(r["max_loading"] for r in conv)) if conv else None,
                   "ens_mwh": ens, "ens_if_infeasible_unserved": ens_pen,
                   "ens_if_infeasible_unserved_vset": ens_pen_adj, "ens_min_shedding": ens_minshed,
                   "pct_steps_charging_in_island": 100 * sum(1 for r in isl if r.get("charging_mw", 0) > 0) / len(isl) if isl else None,
                   "mean_losses_pct": 100 * float(np.mean([r["losses_mw"] / r["served_mw"] for r in conv])) if conv else None}
            rows.append(row)
    summ = {"network": network, "max_abs_diff_vs_official_ens": max(check) if check else None, "rows": rows}
    json.dump(summ, open(os.path.join(d, "summary.json"), "w"), indent=1)
    print(f"ieee{network} sanity check: max |dENS| vs official = {summ['max_abs_diff_vs_official_ens']}")
    for r in rows:
        if not r["island_steps"]:
            print(f"{r['method']:20s} {r['scenario']:9s} no served islands")
            continue
        print(f"{r['method']:20s} {r['scenario']:9s} islands {r['island_steps']:5d}  E_island {r['island_energy_mwh_per_event']:6.2f}"
              f"  conv {r['pct_converged']:5.1f}%  feasible {r['pct_feasible']:5.1f}% (w/ Vref {r['pct_feasible_with_vset']:5.1f}%)"
              f"  V {r['pct_v_viol']:5.1f}% (wide {r['pct_v_viol_wide']:5.1f}%)  line {r['pct_line_viol']:4.1f}%"
              f"  P {r['pct_p_slack_viol']:4.1f}%  Q {r['pct_q_slack_viol']:4.1f}%  Vmin {r['vmin_min']:.3f}"
              f"  losses {r['mean_losses_pct']:.1f}%  ENS {r['ens_mwh']:6.2f} -> min shed {r['ens_min_shedding']:6.2f} | strict {r['ens_if_infeasible_unserved']:6.2f}")


def paired_vs_greedy():
    """Paired t-tests (over seeds) of the ENS of each method against the corrected greedy
    heuristic, as simulated ("orig") and with the two corrections of the AC check:
    "min" (minimum load shedding that makes each island feasible) and "strict" (load of
    infeasible islands counted as not served). Writes paired_vs_greedy.json."""
    from scipy import stats
    out = []
    for net in (33, 69):
        d = os.path.join(OUT, f"ieee{net}")
        def per_seed(m, sc, mode):
            v = {}
            for s in SEEDS:
                f = os.path.join(d, f"{m}_seed{s}.json")
                if not os.path.exists(f):
                    continue
                x = json.load(open(f))
                isl = [r for r in x["islands"] if r["scenario"] == sc]
                e = x["eval"][sc]["ens_mwh"]
                if mode == "min":
                    e += sum(r["min_shed_mw"] for r in isl) / 20
                elif mode == "strict":
                    e += sum(r["served_mw"] for r in isl if not r["feasible"]) / 20
                v[s] = e
            return v
        for sc in ("STORM", "HURRICANE"):
            for mode in ("orig", "min", "strict"):
                g = per_seed("greedy_fixed", sc, mode)
                for m in METHODS[net]:
                    if m == "greedy_fixed":
                        continue
                    v = per_seed(m, sc, mode)
                    ss = sorted(set(v) & set(g))
                    if len(ss) < 2:
                        continue
                    a, b = np.array([v[s] for s in ss]), np.array([g[s] for s in ss])
                    out.append({"net": net, "sc": sc, "mode": mode, "method": m, "ens": float(a.mean()),
                                "greedy": float(b.mean()), "diff": float((a - b).mean()),
                                "p": float(stats.ttest_rel(a, b).pvalue)})
    json.dump(out, open(os.path.join(OUT, "paired_vs_greedy.json"), "w"), indent=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--network", type=int, choices=[33, 69], required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--paired", action="store_true", help="only write paired_vs_greedy.json (both feeders)")
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--methods", nargs="+", default=None)
    a = ap.parse_args()
    if a.paired:
        return paired_vs_greedy()
    if a.summarize:
        return summarize(a.network)
    methods = a.methods or METHODS[a.network]
    jobs = [{"network": a.network, "method": m, "seed": s} for m in methods for s in a.seeds
            if not os.path.exists(os.path.join(OUT, f"ieee{a.network}", f"{m}_seed{s}.json"))]
    print(f"{len(jobs)} jobs (workers={a.workers})", flush=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(run_job, jobs), 1):
            print(f"[{i}/{len(jobs)}] {r['method']} seed{r['seed']} {r['status']}"
                  + (f" {r['seconds']:.0f}s" if r["status"] == "ok" else "\n" + r["error"]), flush=True)
    print(f"finished in {(time.time() - t0) / 60:.1f} min")
    summarize(a.network)


if __name__ == "__main__":
    main()
