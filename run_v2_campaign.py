"""
run_v2_campaign.py
===================
Training campaign on the v2 environment (envs/env_v2_patch.py) with the agent
and variants of envs/agents_v2.py. Each process loads mappo_core.py (see
core_loader.py) and applies the patches.

Presets (approximate budget on one CPU, ~90 min per 150k-step job):
    main      IEEE 33-bus: mappo_gnn_pirl, joint_ppo, mlp_mappo x 10 seeds   (30 jobs)
    ablation  IEEE 33-bus: no_gnn, no_transformer, no_temporal, no_physics,
              no_uncertainty x 5 seeds                                       (25 jobs)
    bus69     IEEE 69-bus: mappo_gnn_pirl, joint_ppo, mlp_mappo x 10 seeds   (30 jobs)
    smoke     IEEE 33-bus: mappo_gnn_pirl x 1 seed x 960 steps (script test)

The experiments of the paper are run by run_campaign.sh, which calls this
script with the main preset and with the ablation variants
no_island_action, no_action_mask, and no_physics.

Outputs (per job, under --out):
    <out>/ieee<N>/<variant>/seed<S>_step<K>.pth   network weights (~27 MB); intermediate
                                                  checkpoints only for --intermediate-for
                                                  (default: mappo_gnn_pirl), final otherwise
    <out>/ieee<N>/<variant>/seed<S>_curve.json    training curve
    <out>/ieee<N>/<variant>/seed<S>.log           log
    <out>/manifest_<preset>_<timestamp>.json      manifest

Resuming: a job whose final checkpoint exists is skipped. An interrupted job
restarts from scratch (the environment RNG state is not saved).

Usage:
    MAPPO_OBS_FAILURES=1 python3 run_v2_campaign.py --preset smoke
    MAPPO_OBS_FAILURES=1 python3 run_v2_campaign.py --preset main --workers 3 --out training_results_v6
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import multiprocessing as mp
import os
import platform
import sys
import time
import traceback
from datetime import datetime

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(ROOT, "training_results_v6")
SEEDS_10 = [42, 123, 456, 789, 1024, 2048, 3141, 4096, 5555, 7777]
PRESETS = {
    "main": dict(network=33, variants=["mappo_gnn_pirl", "joint_ppo", "mlp_mappo"], seeds=SEEDS_10, steps=150_000),
    "ablation": dict(network=33, variants=["no_gnn", "no_transformer", "no_temporal", "no_physics", "no_uncertainty"],
                     seeds=SEEDS_10[:5], steps=150_000),
    "bus69": dict(network=69, variants=["mappo_gnn_pirl", "joint_ppo", "mlp_mappo"], seeds=SEEDS_10, steps=150_000),
    "smoke": dict(network=33, variants=["mappo_gnn_pirl"], seeds=[42], steps=960, checkpoint_every=480),
}
EPISODE_LENGTH = 24


def load_patched_module(network: int):
    """Loads the core module and applies (optionally) the 69-bus feeder and the v2 environment."""
    sys.path.insert(0, ROOT)
    sys.path.insert(0, os.path.join(ROOT, "tests"))
    from core_loader import load_core_module
    from envs.env_v2_patch import apply_env_v2_patch
    from envs.agents_v2 import make_agent_class
    mod = load_core_module("mappo_core_under_test")
    if network == 69:
        from envs.ieee69bus_env import apply_ieee69_monkeypatch
        apply_ieee69_monkeypatch(mod)
    apply_env_v2_patch(mod)
    make_agent_class(mod)
    return mod


def job_dir(network: int, variant: str) -> str:
    return os.path.join(OUT_DIR, f"ieee{network}", variant)


def ckpt_path(network: int, variant: str, seed: int, step: int) -> str:
    return os.path.join(job_dir(network, variant), f"seed{seed}_step{step}.pth")


def run_job(job: dict) -> dict:
    network, variant, seed = job["network"], job["variant"], job["seed"]
    steps, every = job["steps"], job["checkpoint_every"]
    keep_intermediate = job["keep_intermediate"]
    global OUT_DIR
    OUT_DIR = job["out_dir"]
    os.makedirs(job_dir(network, variant), exist_ok=True)
    log_path = os.path.join(job_dir(network, variant), f"seed{seed}.log")
    logging.disable(logging.WARNING)
    import numpy as np
    import torch
    torch.set_num_threads(1)
    t0 = time.time()
    try:
        mod = load_patched_module(network)
        from envs.agents_v2 import VARIANTS, make_agent
        use_physics = VARIANTS[variant].get("use_physics_loss", True)
        agent = make_agent(mod, variant, seed)
        env = mod.SimulatedEnvironment(seed=seed, episode_length=EPISODE_LENGTH, use_physics_loss=use_physics,
                                       use_curriculum=True)
        curve = {"episode_reward": [], "episode_served_fraction": [], "episode_scenario": [], "updates": []}
        step = 0
        with open(log_path, "w", encoding="utf-8") as log:
            log.write(f"{datetime.now().isoformat()} start ieee{network}/{variant}/seed{seed} steps={steps}\n")
            while step < steps:
                obs, _ = env.reset()
                ep_r, served = 0.0, []
                for _ in range(EPISODE_LENGTH):
                    a = agent.select_action(obs)
                    nobs, r, done, trunc, info = env.step(a)
                    agent.store_transition(obs, a, r, nobs, done)
                    ep_r += r; served.append(info["served_fraction"]); obs = nobs; step += 1
                    if step == steps or (keep_intermediate and step % every == 0):
                        # network weights only (~27 MB); the Adam state (~2x) is not needed for evaluation
                        torch.save({"pipeline": agent.pipeline.state_dict(), "step": step,
                                    "variant": variant, "seed": seed, "network": network},
                                   ckpt_path(network, variant, seed, step))
                    if done or trunc:
                        break
                upd = agent.update()
                curve["episode_reward"].append(ep_r)
                curve["episode_served_fraction"].append(float(np.mean(served)))
                curve["episode_scenario"].append(env.current_scenario_name)
                if upd.get("update_time_s", 0.0) > 0:
                    curve["updates"].append({"step": step, **{k: float(v) for k, v in upd.items()}})
                n_ep = len(curve["episode_reward"])
                if n_ep % 250 == 0:
                    last = curve["episode_reward"][-250:]
                    log.write(f"{datetime.now().isoformat()} step={step} ep={n_ep} "
                              f"reward_mean250={np.mean(last):.2f} elapsed={time.time()-t0:.0f}s\n")
                    log.flush()
            log.write(f"{datetime.now().isoformat()} done in {time.time()-t0:.0f}s\n")
        with open(os.path.join(job_dir(network, variant), f"seed{seed}_curve.json"), "w", encoding="utf-8") as f:
            json.dump({"network": network, "variant": variant, "seed": seed, "steps": steps,
                       "variant_opts": getattr(agent, "variant_opts", {}), **curve}, f)
        return {**job, "status": "ok", "seconds": time.time() - t0}
    except Exception:
        with open(log_path, "a", encoding="utf-8") as log:
            log.write(traceback.format_exc())
        return {**job, "status": "error", "seconds": time.time() - t0, "error": traceback.format_exc()[-800:]}


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(preset: str, jobs: list) -> str:
    import numpy, torch, pandapower
    from envs.env_v2_patch import EnvV2Config
    from envs.agents_v2 import VARIANTS
    from dataclasses import asdict
    files = ["mappo_core.py", "envs/env_v2_patch.py", "envs/agents_v2.py", "envs/optimization_benchmarks.py",
             "envs/ieee69bus_env.py", "run_v2_campaign.py"]
    manifest = {
        "created": datetime.now().isoformat(),
        "preset": preset,
        "jobs": jobs,
        "env_v2_config": asdict(EnvV2Config()),
        "variants": {v: VARIANTS[v] for v in sorted({j["variant"] for j in jobs})},
        "sha256": {f: _sha256(os.path.join(ROOT, f)) for f in files},
        "versions": {"python": platform.python_version(), "numpy": numpy.__version__,
                     "torch": torch.__version__, "pandapower": pandapower.__version__},
        "hardware": {"machine": platform.machine(), "processor": platform.processor(), "cpu_count": os.cpu_count()},
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"manifest_{preset}_{datetime.now():%Y%m%d_%H%M%S}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return path


def main():
    global OUT_DIR
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=sorted(PRESETS))
    ap.add_argument("--network", type=int, choices=[33, 69])
    ap.add_argument("--variants", nargs="+")
    ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--checkpoint-every", type=int, default=30_000)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default=OUT_DIR, help="output directory (default: training_results_v6/)")
    ap.add_argument("--intermediate-for", nargs="*", default=["mappo_gnn_pirl"],
                    help="variants that keep intermediate checkpoints (convergence curve)")
    args = ap.parse_args()

    cfg = dict(PRESETS[args.preset]) if args.preset else {}
    for k in ("network", "variants", "seeds", "steps"):
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    cfg.setdefault("checkpoint_every", args.checkpoint_every)
    OUT_DIR = os.path.abspath(args.out)
    missing = [k for k in ("network", "variants", "seeds", "steps") if k not in cfg]
    if missing:
        ap.error(f"missing: {missing} (use --preset or give the arguments)")

    sys.path.insert(0, ROOT)
    from envs.agents_v2 import VARIANTS
    bad = [v for v in cfg["variants"] if v not in VARIANTS]
    if bad:
        ap.error(f"unknown variants: {bad}; options: {sorted(VARIANTS)}")

    jobs, skipped = [], []
    for v in cfg["variants"]:
        for s in cfg["seeds"]:
            j = dict(network=cfg["network"], variant=v, seed=s, steps=cfg["steps"],
                     checkpoint_every=min(cfg["checkpoint_every"], cfg["steps"]),
                     keep_intermediate=v in args.intermediate_for, out_dir=OUT_DIR)
            (skipped if os.path.exists(ckpt_path(cfg["network"], v, s, cfg["steps"])) else jobs).append(j)
    print(f"{len(jobs)} jobs to run, {len(skipped)} already done (skipped). workers={args.workers}")
    if not jobs:
        return
    manifest = write_manifest(args.preset or "custom", jobs)
    print(f"manifest: {os.path.relpath(manifest, ROOT)}")

    t0 = time.time()
    results = []
    if args.workers <= 1:
        for j in jobs:
            r = run_job(j); results.append(r)
            print(f"[{r['status']}] ieee{j['network']}/{j['variant']}/seed{j['seed']} in {r['seconds']/60:.1f} min")
    else:
        with mp.get_context("spawn").Pool(args.workers) as pool:
            for r in pool.imap_unordered(run_job, jobs):
                results.append(r)
                print(f"[{r['status']}] ieee{r['network']}/{r['variant']}/seed{r['seed']} in {r['seconds']/60:.1f} min "
                      f"({len(results)}/{len(jobs)}, {(time.time()-t0)/3600:.1f} h)", flush=True)
    errors = [r for r in results if r["status"] != "ok"]
    print(f"\nfinished in {(time.time()-t0)/3600:.2f} h: {len(results)-len(errors)} ok, {len(errors)} with errors")
    for e in errors:
        print(f"  ERROR ieee{e['network']}/{e['variant']}/seed{e['seed']}:\n{e['error']}")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
