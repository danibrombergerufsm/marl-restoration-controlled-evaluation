"""
tools/check_reproduction.py
===========================
Compares re-computed evaluation files with the published ones, metric by metric.

Every metric of every scenario (episode means and standard deviations, and the
per-episode values) must be identical, except the decision times, which depend on
the machine and its load.

Usage:
    python3 tools/check_reproduction.py <new raw dir> <published raw dir>
e.g.
    MAPPO_OBS_FAILURES=1 python3 run_v2_evaluation.py --network 33 \\
        --methods mappo_gnn_pirl greedy_fixed --seeds 42 \\
        --train-dir training_results_v5 --out /tmp/repro
    python3 tools/check_reproduction.py /tmp/repro/ieee33/raw evaluation_results_v5/ieee33/raw
"""
from __future__ import annotations

import glob
import json
import os
import sys

TIME_KEYS = {"decision_ms_per_step", "decision_s", "plan_seconds_per_episode", "seconds"}


def flatten(x, prefix=""):
    if isinstance(x, dict):
        for k, v in x.items():
            if k in TIME_KEYS:
                continue
            yield from flatten(v, f"{prefix}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from flatten(v, f"{prefix}[{i}]")
    else:
        yield prefix, x


def main(new_dir: str, ref_dir: str) -> int:
    files = sorted(glob.glob(os.path.join(new_dir, "*.json")))
    if not files:
        print(f"no files in {new_dir}")
        return 1
    n_bad = 0
    for f in files:
        ref = os.path.join(ref_dir, os.path.basename(f))
        if not os.path.exists(ref):
            print(f"MISSING REFERENCE  {os.path.basename(f)}")
            n_bad += 1
            continue
        a = dict(flatten(json.load(open(f))["results"]))
        b = dict(flatten(json.load(open(ref))["results"]))
        diff = [k for k in set(a) | set(b) if a.get(k) != b.get(k)]
        status = "IDENTICAL" if not diff else f"DIFFERENT ({len(diff)} values, e.g. {sorted(diff)[:3]})"
        print(f"{status:12s} {os.path.basename(f)}  ({len(a)} values compared)")
        n_bad += bool(diff)
    print(f"\n{len(files) - n_bad}/{len(files)} files identical")
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
