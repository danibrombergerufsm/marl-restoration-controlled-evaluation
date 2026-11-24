"""
tests/test_island_storage_charging.py
=====================================
Inside an island, storage may only charge from the surplus of the island's own
sources. Before the fix, an islanded storage unit commanded to charge (absolute
action form, used by the no_island_action ablation) raised its state of charge
with no source in the island supplying that energy. Storage connected to the
substation must still charge from the grid.

The case is the one found in the audit: line 29 (bus 30 -> 31, 1-indexed) is
opened, which islands the storage unit at bus 31 together with the DG at bus 33;
all DG commands are at their minimum and all storage units are told to charge.

Run: MAPPO_OBS_FAILURES=1 python3 tests/test_island_storage_charging.py
"""
import logging
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
logging.disable(logging.WARNING)

import numpy as np  # noqa: E402

from run_v2_campaign import load_patched_module  # noqa: E402
from envs.env_v2_patch import _components, _in_service_edges  # noqa: E402


def main() -> int:
    mod = load_patched_module(33)
    env = mod.SimulatedEnvironment(seed=1)
    env.reset()
    env.set_scenario("NORMAL")
    env.net.line.at[29, "in_service"] = False
    env._failed_line_ids.add(29)
    comp = _components(mod.NUM_BUSES, _in_service_edges(env.net))
    em_bus = [int(env.net.sgen.at[i, "bus"]) for i in env.emes_sgen_indices]
    islanded = [comp[b] != comp[0] for b in em_bus]
    soc0 = list(env.emes_soc)
    a = {"dso": np.array([0.0]), "dg": -np.ones(6, np.float32),
         "emes": np.array([1, 0, 1, 0, 1, 0, 1], np.float32)}      # absolute form, mode 1 = charge
    for _ in range(3):
        env.step(a)
    rise = [s1 - s0 for s0, s1 in zip(soc0, env.emes_soc)]
    checks = [
        ("one storage unit is islanded", sum(islanded) == 1),
        ("islanded unit did not charge without a surplus", all(r <= 1e-9 for r, i in zip(rise, islanded) if i)),
        ("grid-connected units still charge", all(r > 0 for r, i in zip(rise, islanded) if not i)),
    ]
    for name, ok in checks:
        print(("ok    " if ok else "FAIL  ") + name)
    print(f"SoC before {np.round(soc0, 1).tolist()} after {np.round(env.emes_soc, 1).tolist()}")
    n_ok = sum(ok for _, ok in checks)
    print(f"=== {n_ok}/{len(checks)} TESTS PASSED ===" if n_ok == len(checks) else "FAILED")
    return 0 if n_ok == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
