"""
run_v2_evaluation.py
=====================
Paired evaluation on the v2 environment: agents trained by run_v2_campaign.py,
the greedy heuristics, and the optimization benchmarks (causal optimizer and
hindsight oracle), with engineering indices.

Pairing: for each seed S, all methods are evaluated in an environment with
seed 10000+S (different from the training seed). Because the wind and the
failures do not depend on the actions (tests/test_env_v2.py), all methods face
exactly the same sequence of events in each episode.

Methods:
    greedy_v2, greedy_fixed, rolling_optimizer, hindsight_oracle   always available
                                                          (greedy_fixed: corrected greedy heuristic, see
                                                          GreedyReconfigurationBaselineFixed)
    <variant>                                             checkpoints in <train-dir>/ieee<N>/
    zs33_<variant>                                        (--zero-shot, 69-bus) models trained on the
                                                          33-bus feeder, evaluated on the 69-bus feeder
                                                          without retraining (mlp_mappo excluded: fixed input size)

Outputs:
    <out>/ieee<N>/raw/<method>_seed<S>.json
    <out>/ieee<N>/summary.json
    <out>/ieee<N>/table_main.csv / table_main.tex
    <out>/ieee<N>/comparisons.csv   (paired vs mappo_gnn_pirl, Holm-Bonferroni)

The statistics of the paper are computed by compute_stats.py from the raw files.

Usage (the commands of the paper are in run_campaign.sh):
    MAPPO_OBS_FAILURES=1 python3 run_v2_evaluation.py --network 33 --methods mappo_gnn_pirl greedy_fixed \\
        --train-dir training_results_v5 --out evaluation_results_v5 --workers 3
    python3 run_v2_evaluation.py --network 33 --out evaluation_results_v5 --summarize-only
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

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from run_v2_campaign import SEEDS_10, load_patched_module  # noqa: E402

SCENARIOS = ["NORMAL", "ALERT", "STORM", "HURRICANE"]
BENCHMARKS = ["greedy_v2", "greedy_fixed", "rolling_optimizer", "hindsight_oracle"]
REFERENCE = "mappo_gnn_pirl"
EVAL_SEED_OFFSET = 10_000
KEY_METRICS = ["ens_mwh", "mean_served_fraction", "mean_critical_served_fraction", "saidi_min", "saifi",
               "steps_with_voltage_violation_pct", "steps_with_thermal_violation_pct", "steps_with_loop_pct",
               "dg_energy_mwh", "reward", "decision_ms_per_step"]


DETERMINISTIC = True


def _split_noise(method: str):
    """'<method>_noise20' -> ('<method>', 0.20); no suffix -> (method, 0.0)."""
    if "_noise" in method:
        base, lvl = method.rsplit("_noise", 1)
        return base, int(lvl) / 100.0
    return method, 0.0


def _make_method(mod, method: str, seed: int, train_dir: str, step: int):
    base, sigma = _split_noise(method)
    agent = _make_base_method(mod, base, seed, train_dir, step)
    if sigma <= 0:
        return agent
    from envs.robustness import NoisyLoadOptimizer, NoisyObsAgent
    if base == "rolling_optimizer":
        return NoisyLoadOptimizer(agent, sigma)
    if base == "hindsight_oracle":
        raise ValueError("the oracle has no noisy version")
    return NoisyObsAgent(agent, sigma, method)


def _make_base_method(mod, method: str, seed: int, train_dir: str, step: int):
    import torch
    from envs.optimization_benchmarks import HindsightOracle, RollingOptimizer
    from envs.agents_v2 import make_agent
    if method == "greedy_v2":
        return mod.GreedyReconfigurationBaselineV2()
    if method == "greedy_fixed":                              # corrected greedy heuristic (audit of 2026-11-19)
        return mod.GreedyReconfigurationBaselineFixed()
    if method == "rolling_optimizer":
        return RollingOptimizer(mod)
    if method == "hindsight_oracle":
        return HindsightOracle(mod)
    variant, net = method, None
    if method.startswith("zs33_"):
        variant, net = method[len("zs33_"):], 33
    net = net or mod.NUM_BUSES
    path = os.path.join(train_dir, f"ieee{net}", variant, f"seed{seed}_step{step}.pth")
    agent = make_agent(mod, variant, seed)
    state = torch.load(path, map_location="cpu", weights_only=False)
    agent.pipeline.load_state_dict(state["pipeline"])
    agent.edge_index = mod.EDGE_INDEX.to(agent.device)        # topology of the evaluated feeder (zero-shot)
    agent.deterministic = DETERMINISTIC                       # deterministic policy (mean/argmax) in evaluation
    return agent


def run_eval_job(job: dict) -> dict:
    logging.disable(logging.WARNING)
    import torch
    torch.set_num_threads(1)
    t0 = time.time()
    out_path = job["out_path"]
    try:
        from envs.env_v2_patch import evaluate_agent_v2
        mod = load_patched_module(job["network"])
        if job.get("placement", "base") != "base":
            from envs.placements import apply_placement
            apply_placement(mod, job["placement"])          # alternative DG/EMES placement (no retraining)
        agent = _make_method(mod, job["method"], job["seed"], job["train_dir"], job["step"])
        env = mod.SimulatedEnvironment(seed=EVAL_SEED_OFFSET + job["seed"], episode_length=24)
        env.eval_seed = EVAL_SEED_OFFSET + job["seed"]            # seed of the load-error factors
        res = {}
        for sc in job.get("scenarios") or SCENARIOS:
            r = evaluate_agent_v2(mod, env, agent, sc, n_episodes=job["episodes"])
            res[sc] = {"mean": r["mean"], "std": r["std"], "episodes": r["episodes"]}
        extra = {}
        if hasattr(agent, "plan_times"):
            extra["plan_seconds_per_episode"] = float(np.mean(agent.plan_times))
        payload = {**{k: job[k] for k in ("network", "method", "seed", "episodes", "step")},
                   "eval_env_seed": EVAL_SEED_OFFSET + job["seed"], "results": res, **extra,
                   "seconds": time.time() - t0}
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        return {**job, "status": "ok", "seconds": time.time() - t0}
    except Exception:
        return {**job, "status": "error", "error": traceback.format_exc()[-1200:], "seconds": time.time() - t0}


# ============================================================================
# Statistical summary
# ============================================================================

def _boot_ci(x, n_boot=10_000, seed=0):
    x = np.asarray(x, float)
    if len(x) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(running, 1.0)
    return adj


def summarize(eval_dir: str) -> dict:
    from scipy import stats
    raw = {}
    for p in glob.glob(os.path.join(eval_dir, "raw", "*.json")):
        d = json.load(open(p, encoding="utf-8"))
        raw.setdefault(d["method"], {})[d["seed"]] = d
    if not raw:
        raise SystemExit(f"no results in {eval_dir}/raw")
    summary = {"methods": {}, "comparisons": []}
    for method, by_seed in raw.items():
        summary["methods"][method] = {"seeds": sorted(by_seed), "scenarios": {}}
        plan = [d.get("plan_seconds_per_episode") for d in by_seed.values() if d.get("plan_seconds_per_episode")]
        if plan:
            summary["methods"][method]["plan_seconds_per_episode"] = float(np.mean(plan))
        for sc in SCENARIOS:
            entry = {}
            for k in KEY_METRICS:
                vals = [by_seed[s]["results"][sc]["mean"][k] for s in sorted(by_seed)]
                lo, hi = _boot_ci(vals)
                entry[k] = {"mean": float(np.mean(vals)), "ci95": [lo, hi], "per_seed": vals}
            summary["methods"][method]["scenarios"][sc] = entry
    # paired comparisons vs the reference (per seed)
    if REFERENCE in raw:
        rows = []
        for method in sorted(raw):
            if method == REFERENCE:
                continue
            seeds = sorted(set(raw[method]) & set(raw[REFERENCE]))
            if len(seeds) < 3:
                continue
            for sc in SCENARIOS:
                for k in ("ens_mwh", "mean_served_fraction", "mean_critical_served_fraction"):
                    a = np.array([raw[REFERENCE][s]["results"][sc]["mean"][k] for s in seeds])
                    b = np.array([raw[method][s]["results"][sc]["mean"][k] for s in seeds])
                    d = a - b
                    if np.allclose(d, 0):
                        p_t = p_w = 1.0
                    else:
                        p_t = float(stats.ttest_rel(a, b).pvalue)
                        try:
                            p_w = float(stats.wilcoxon(a, b).pvalue)
                        except ValueError:
                            p_w = 1.0
                    lo, hi = _boot_ci(d)
                    rows.append({"method": method, "scenario": sc, "metric": k, "n_seeds": len(seeds),
                                 "reference_mean": float(a.mean()), "method_mean": float(b.mean()),
                                 "diff_mean": float(d.mean()), "diff_ci95": [lo, hi],
                                 "p_ttest": p_t, "p_wilcoxon": p_w})
        if rows:
            adj = _holm(np.array([r["p_ttest"] for r in rows]))
            for r, pa in zip(rows, adj):
                r["p_ttest_holm"] = float(pa)
        summary["comparisons"] = rows
    with open(os.path.join(eval_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    _write_tables(eval_dir, summary)
    return summary


LABELS = {"hindsight_oracle": "Hindsight oracle (perfect failure foresight)",
          "rolling_optimizer": "Rolling one-step optimizer (exact AC)",
          "greedy_v2": "Greedy reconfiguration", "greedy_fixed": "Greedy reconfiguration (corrected)", "mappo_gnn_pirl": "MAPPO-GNN-PIRL (proposed)",
          "joint_ppo": "Single-agent PPO (joint ratio)", "mlp_mappo": "MAPPO with MLP encoder"}


def _write_tables(eval_dir: str, summary: dict):
    methods = summary["methods"]
    order = [m for m in ["hindsight_oracle", "rolling_optimizer", "mappo_gnn_pirl", "joint_ppo", "mlp_mappo",
                         "greedy_v2", "greedy_fixed"] if m in methods] + sorted(m for m in methods if m not in LABELS)
    with open(os.path.join(eval_dir, "table_main.csv"), "w", encoding="utf-8") as f:
        f.write("method,scenario,ens_mwh,ens_ci_lo,ens_ci_hi,served_pct,critical_served_pct,saidi_min,saifi,"
                "voltage_viol_steps_pct,loop_steps_pct,decision_ms\n")
        for m in order:
            for sc in SCENARIOS:
                e = methods[m]["scenarios"][sc]
                f.write(f"{m},{sc},{e['ens_mwh']['mean']:.3f},{e['ens_mwh']['ci95'][0]:.3f},{e['ens_mwh']['ci95'][1]:.3f},"
                        f"{100*e['mean_served_fraction']['mean']:.2f},{100*e['mean_critical_served_fraction']['mean']:.2f},"
                        f"{e['saidi_min']['mean']:.1f},{e['saifi']['mean']:.3f},"
                        f"{e['steps_with_voltage_violation_pct']['mean']:.1f},{e['steps_with_loop_pct']['mean']:.1f},"
                        f"{e['decision_ms_per_step']['mean']:.2f}\n")
    with open(os.path.join(eval_dir, "table_main.tex"), "w", encoding="utf-8") as f:
        f.write("\\begin{tabular}{@{}llrrrrr@{}}\n\\toprule\n")
        f.write("Method & Scenario & ENS (MWh) & Load served (\\%) & Critical served (\\%) & SAIDI (min) & Decision (ms) \\\\\n\\midrule\n")
        for m in order:
            for i, sc in enumerate(SCENARIOS):
                e = methods[m]["scenarios"][sc]
                name = LABELS.get(m, m.replace("_", "\\_")) if i == 0 else ""
                f.write(f"{name} & {sc.title()} & {e['ens_mwh']['mean']:.2f} [{e['ens_mwh']['ci95'][0]:.2f}, {e['ens_mwh']['ci95'][1]:.2f}]"
                        f" & {100*e['mean_served_fraction']['mean']:.1f} & {100*e['mean_critical_served_fraction']['mean']:.1f}"
                        f" & {e['saidi_min']['mean']:.0f} & {e['decision_ms_per_step']['mean']:.1f} \\\\\n")
            f.write("\\midrule\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    if summary["comparisons"]:
        with open(os.path.join(eval_dir, "comparisons.csv"), "w", encoding="utf-8") as f:
            f.write("method,scenario,metric,n_seeds,reference_mean,method_mean,diff_mean,diff_ci_lo,diff_ci_hi,p_ttest,p_ttest_holm,p_wilcoxon\n")
            for r in summary["comparisons"]:
                f.write(f"{r['method']},{r['scenario']},{r['metric']},{r['n_seeds']},{r['reference_mean']:.4f},"
                        f"{r['method_mean']:.4f},{r['diff_mean']:.4f},{r['diff_ci95'][0]:.4f},{r['diff_ci95'][1]:.4f},"
                        f"{r['p_ttest']:.4g},{r['p_ttest_holm']:.4g},{r['p_wilcoxon']:.4g}\n")


# ============================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--network", type=int, choices=[33, 69], required=True)
    ap.add_argument("--methods", nargs="+", help="default: benchmarks + all variants with a checkpoint")
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS_10)
    ap.add_argument("--episodes", type=int, default=20, help="episodes per scenario per seed")
    ap.add_argument("--step", type=int, default=150_000, help="training step of the evaluated checkpoint")
    ap.add_argument("--zero-shot", action="store_true", help="(69-bus) evaluate models trained on the 33-bus feeder")
    ap.add_argument("--train-dir", default=os.path.join(ROOT, "training_results_v5"))
    ap.add_argument("--out", default=os.path.join(ROOT, "evaluation_results_v5"))
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--summarize-only", action="store_true")
    ap.add_argument("--placement", default="base", help="DG/EMES placement (envs/placements.py)")
    ap.add_argument("--scenarios", nargs="+", choices=SCENARIOS, help="evaluate only these scenarios (no summary)")
    ap.add_argument("--force", action="store_true", help="re-evaluate even if the result exists")
    args = ap.parse_args()

    eval_dir = os.path.join(args.out, f"ieee{args.network}")
    if args.summarize_only:
        summarize(eval_dir); print(f"summary in {eval_dir}"); return

    methods = list(args.methods) if args.methods else list(BENCHMARKS)
    if not args.methods:
        for d in sorted(glob.glob(os.path.join(args.train_dir, f"ieee{args.network}", "*"))):
            if glob.glob(os.path.join(d, f"seed*_step{args.step}.pth")):
                methods.append(os.path.basename(d))
        if args.zero_shot and args.network == 69:
            for d in sorted(glob.glob(os.path.join(args.train_dir, "ieee33", "*"))):
                v = os.path.basename(d)
                if v != "mlp_mappo" and glob.glob(os.path.join(d, f"seed*_step{args.step}.pth")):
                    methods.append(f"zs33_{v}")

    jobs = []
    for m in methods:
        for s in args.seeds:
            mb = _split_noise(m)[0]
            if mb not in BENCHMARKS:
                net = 33 if mb.startswith("zs33_") else args.network
                v = mb[len("zs33_"):] if mb.startswith("zs33_") else mb
                if not os.path.exists(os.path.join(args.train_dir, f"ieee{net}", v, f"seed{s}_step{args.step}.pth")):
                    print(f"  (no checkpoint) {m} seed {s} - skipped")
                    continue
            out_path = os.path.join(eval_dir, "raw", f"{m}_seed{s}.json")
            if os.path.exists(out_path) and not args.force:
                continue
            jobs.append(dict(network=args.network, method=m, seed=s, episodes=args.episodes, step=args.step,
                             train_dir=args.train_dir, out_path=out_path, placement=args.placement,
                             scenarios=args.scenarios))
    print(f"methods: {methods}\n{len(jobs)} evaluation jobs (workers={args.workers})")
    t0 = time.time()
    results = []
    if args.workers <= 1:
        for j in jobs:
            r = run_eval_job(j); results.append(r)
            print(f"[{r['status']}] {j['method']} seed {j['seed']} ({r['seconds']:.0f}s)", flush=True)
    else:
        with mp.get_context("spawn").Pool(args.workers) as pool:
            for r in pool.imap_unordered(run_eval_job, jobs):
                results.append(r)
                print(f"[{r['status']}] {r['method']} seed {r['seed']} ({r['seconds']:.0f}s) "
                      f"{len(results)}/{len(jobs)}", flush=True)
    for r in results:
        if r["status"] != "ok":
            print(f"ERRO {r['method']} seed {r['seed']}:\n{r['error']}")
    print(f"evaluation finished in {(time.time()-t0)/60:.1f} min")
    if glob.glob(os.path.join(eval_dir, "raw", "*.json")) and not args.scenarios:
        summarize(eval_dir)
        print(f"summary: {os.path.relpath(eval_dir, ROOT)}/summary.json, table_main.csv/.tex, comparisons.csv")


if __name__ == "__main__":
    main()
