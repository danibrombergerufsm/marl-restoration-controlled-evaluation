"""
analyses/r1_1_noop_v5.py
========================
Availability and use of the DSO no-operation (paper, Section 2.3; reviewer comment R1.1), with
the trained policies (no retraining). "Open tie-line k" is always admissible and leaves the
topology unchanged when tie-line k is already open (no-op). Per DSO decision step it records:
    no_noop      all tie-lines are closed, so no admissible action keeps the topology
    chose_noop   the policy chose an action that kept the topology
Same protocol as the evaluation (env seed 10000+S, deterministic policy, 20 episodes per scenario).
Read-only: writes analyses/r1_1_noop_v5.json.
Usage: python3 analyses/r1_1_noop_v5.py
"""
from __future__ import annotations

import json
import logging
import multiprocessing as mp
import os
import sys

os.environ["MAPPO_OBS_FAILURES"] = "1"
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
SEEDS = [42, 123, 456, 789, 1024, 2048, 3141, 4096, 5555, 7777]
METHODS = ["mappo_gnn_pirl", "greedy_fixed"]
SCEN = ["ALERT", "STORM", "HURRICANE"]


def run(job):
    logging.disable(logging.WARNING)
    import torch
    torch.set_num_threads(1)
    from run_v2_evaluation import _make_method, EVAL_SEED_OFFSET
    from run_v2_campaign import load_patched_module
    from envs.env_v2_patch import evaluate_agent_v2
    mod = load_patched_module(33)
    agent = _make_method(mod, job["method"], job["seed"], os.path.join(ROOT, "training_results_v5"), 150_000)
    env = mod.SimulatedEnvironment(seed=EVAL_SEED_OFFSET + job["seed"], episode_length=24)
    env.eval_seed = EVAL_SEED_OFFSET + job["seed"]
    ties = list(mod.TIE_LINE_INDICES)
    rec = {"steps": 0, "no_noop": 0, "chose_noop": 0}
    apply = env._apply_action_to_network

    def wrapped(action):
        before = env.net.line.in_service.values.copy()
        rec["steps"] += 1
        rec["no_noop"] += int(all(before[t] for t in ties))
        apply(action)
        rec["chose_noop"] += int((before[ties] == env.net.line.in_service.values[ties]).all())
    env._apply_action_to_network = wrapped
    out = {}
    for sc in SCEN:
        for k in rec:
            rec[k] = 0
        evaluate_agent_v2(mod, env, agent, sc, n_episodes=20)
        out[sc] = dict(rec)
    return job, out


def main():
    jobs = [{"method": m, "seed": s} for m in METHODS for s in SEEDS]
    res = {}
    with mp.get_context("spawn").Pool(3) as pool:
        for job, out in pool.imap_unordered(run, jobs):
            res.setdefault(job["method"], {})[str(job["seed"])] = out
            print(job, flush=True)
    summ = {}
    for m, by in res.items():
        for sc in SCEN:
            st = sum(by[s][sc]["steps"] for s in by)
            summ[f"{m}_{sc}"] = {"steps": st,
                                 "pct_no_noop_available": 100 * sum(by[s][sc]["no_noop"] for s in by) / st,
                                 "pct_topology_kept": 100 * sum(by[s][sc]["chose_noop"] for s in by) / st}
    json.dump({"per_seed": res, "summary": summ}, open(os.path.join(ROOT, "analyses", "r1_1_noop_v5.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
