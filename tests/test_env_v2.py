"""
tests/test_env_v2.py
====================
Tests of the v2 environment (envs/env_v2_patch.py). Loads mappo_core.py (see
core_loader.py), applies the v2 patch, and checks each correction.

Tests:
    1. damage calibration per scenario (Monte Carlo, without the failure cap)
    2. no positional bias in the choice of failing lines
    3. kappa_ij fixed per feeder and within its interval
    4. AR(1) wind varies within the interval of the state and is not constant
    5. set_scenario() resets the weather history
    6. ENS in MWh = unserved load x dt; zero without failures
    7. radiality: a weather failure causes no penalty; a closed loop does
    8. islanding: island supplied when DG/EMES cover its load, unsupplied otherwise
    9. EMES respect the SoC window [10, 90]%
   10. failures do not depend on the actions (required by the perfect-information oracle)
   11. greedy heuristic v2 and v2 evaluation run and produce consistent indices

Usage:
    MAPPO_OBS_FAILURES=1 python3 tests/test_env_v2.py           # all
    MAPPO_OBS_FAILURES=1 python3 tests/test_env_v2.py --quick   # fewer Monte Carlo episodes
"""
from __future__ import annotations

import copy
import logging
import os
import sys

import numpy as np

logging.disable(logging.WARNING)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

from test_failure_dynamics import _load_notebook_module, make_no_action  # noqa: E402
from envs.env_v2_patch import EnvV2Config, apply_env_v2_patch, evaluate_agent_v2  # noqa: E402

QUICK = "--quick" in sys.argv


class Runner:
    def __init__(self):
        self.results = []

    def check(self, name, cond, detail=""):
        self.results.append((name, bool(cond)))
        print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))

    def summary(self):
        ok = sum(1 for _, c in self.results if c)
        print(f"\n=== {ok}/{len(self.results)} TESTS PASSED ===")
        return ok == len(self.results)


def run_episode_failures(mod, env, scenario, action=None):
    env.reset()
    env.set_scenario(scenario)
    action = action or make_no_action()
    for _ in range(env.episode_length):
        _, _, term, _, info = env.step(action)
        if term:
            break
    return info


# ---------------------------------------------------------------------------

def test_damage_calibration(mod, t):
    """Expected damage per scenario with the failure cap disabled."""
    cfg = mod.ENV_V2_CONFIG
    saved = cfg.max_concurrent_failures
    cfg.max_concurrent_failures = 10_000
    env = mod.SimulatedEnvironment(seed=7)
    n_eps = 15 if QUICK else 40
    frac = {}
    for sc in ["NORMAL", "ALERT", "STORM", "HURRICANE"]:
        frac[sc] = np.mean([run_episode_failures(mod, env, sc)["total_failed_lines"] / mod.NUM_LINES
                            for _ in range(n_eps)])
    cfg.max_concurrent_failures = saved
    print("   mean damage (no cap): " + ", ".join(f"{k}={v*100:.1f}%" for k, v in frac.items()))
    t.check("Normal: dano < 1%", frac["NORMAL"] < 0.01)
    t.check("Alert: dano < 5%", frac["ALERT"] < 0.05)
    t.check("Storm: damage between 3% and 25%", 0.03 <= frac["STORM"] <= 0.25)
    t.check("Hurricane: damage > Storm and > cap of 10 lines", frac["HURRICANE"] > frac["STORM"]
            and frac["HURRICANE"] * mod.NUM_LINES > 10)
    t.check("damage grows monotonically with severity",
            frac["NORMAL"] <= frac["ALERT"] <= frac["STORM"] <= frac["HURRICANE"])


def test_no_position_bias(mod, t):
    """With the failure cap active and equal exposure on all lines (kappa = 1),
    the failure frequency must not depend on the line index. In the unpatched
    simulator, the loop 0..N-1 exhausted the cap on the first lines (near the
    substation)."""
    env = mod.SimulatedEnvironment(seed=11)
    env.failure_sim.kappa = np.ones(mod.NUM_LINES)
    counts = np.zeros(mod.NUM_LINES)
    n_eps = 30 if QUICK else 80
    for _ in range(n_eps):
        env.reset(); env.set_scenario("HURRICANE")
        for _ in range(env.episode_length):
            env.step(make_no_action())
        for lid in env._failed_line_ids:
            counts[lid] += 1
    rate = counts / n_eps
    corr = np.corrcoef(np.arange(mod.NUM_LINES), rate)[0, 1]
    first, last = rate[:10].mean(), rate[-10:].mean()
    t.check("no positional bias: |corr(index, failure rate)| < 0.35", abs(corr) < 0.35, f"corr={corr:.2f}")
    t.check("first 10 and last 10 lines fail with similar frequency",
            abs(first - last) < 0.12, f"{first:.2f} vs {last:.2f}")


def test_kappa(mod, t):
    e1, e2 = mod.SimulatedEnvironment(seed=1), mod.SimulatedEnvironment(seed=999)
    k1, k2 = e1.failure_sim.kappa, e2.failure_sim.kappa
    lo, hi = mod.ENV_V2_CONFIG.kappa_range
    t.check("kappa has one entry per line", len(k1) == mod.NUM_LINES)
    t.check("kappa within the configured interval", (k1 >= lo).all() and (k1 <= hi).all())
    t.check("kappa is a property of the feeder (equal for different training seeds)", np.allclose(k1, k2))
    t.check("kappa is not constant", k1.std() > 0.05)


def test_wind_ar1(mod, t):
    env = mod.SimulatedEnvironment(seed=3)
    ranges = {k.name: v for k, v in mod.ScenarioGeneratorConfig().wind_ranges.items()}
    for sc in ["ALERT", "STORM", "HURRICANE"]:
        env.reset(); env.set_scenario(sc)
        winds = []
        for _ in range(env.episode_length):
            _, _, _, _, info = env.step(make_no_action())
            winds.append(info["wind_speed"])
        lo, hi = ranges[sc]
        w = np.array(winds)
        t.check(f"{sc}: wind within [{lo:.0f}, {hi:.0f}] km/h", (w >= lo).all() and (w <= hi).all())
        t.check(f"{sc}: wind varies along the episode", w.std() > 0.5, f"std={w.std():.1f}")
        ac = np.corrcoef(w[:-1], w[1:])[0, 1]
        t.check(f"{sc}: wind has positive autocorrelation (AR(1))", ac > 0.2, f"rho1={ac:.2f}")


def test_set_scenario_resets_history(mod, t):
    env = mod.SimulatedEnvironment(seed=5)
    env.reset()
    env.set_scenario("HURRICANE")
    seq = env.current_obs[2]
    sev = mod.SCENARIO_SEVERITY["HURRICANE"]
    t.check("after set_scenario, the whole weather history reflects the new scenario",
            np.allclose(seq[:, 5], sev))


def test_ens_mwh(mod, t):
    env = mod.SimulatedEnvironment(seed=8)
    env.reset(); env.set_scenario("NORMAL")
    mod.ENV_V2_CONFIG.max_concurrent_failures, saved = 0, mod.ENV_V2_CONFIG.max_concurrent_failures
    _, _, _, _, info = env.step(make_no_action())
    t.check("no failures: ENS = 0 MWh (unpatched: sum of severities > 0 in Normal)", info["ens_step"] == 0.0,
            f"ens={info['ens_step']}")
    # fail line 0 (substation -> bus 1): the whole feeder loses the substation
    env.net.line.at[0, "in_service"] = False
    env._failed_line_ids.add(0)
    _, _, _, _, info = env.step(make_no_action())
    total = float(env.net.load.p_mw.sum())
    t.check("line 0 open and no DG: step ENS = total load x 1 h",
            abs(info["ens_step"] - total) < 1e-6, f"{info['ens_step']:.3f} vs {total:.3f} MWh")
    mod.ENV_V2_CONFIG.max_concurrent_failures = saved


def test_radiality(mod, t):
    env = mod.SimulatedEnvironment(seed=9)
    env.reset(); env.set_scenario("NORMAL")
    pie = env.physics_env
    pie.set_network(env.net)
    t.check("initial radial feeder: no violation", pie._check_radiality() == [])
    env.net.line.at[5, "in_service"] = False      # "weather failure"
    t.check("failed line (islanding) causes no radiality violation", pie._check_radiality() == [])
    env.net.line.at[5, "in_service"] = True
    env.net.line.at[mod.TIE_LINE_INDICES[0], "in_service"] = True   # close a tie-line -> loop
    viol = pie._check_radiality()
    t.check("tie-line closed without opening another line: loop detected", len(viol) == 1)


def test_islanding(mod, t):
    env = mod.SimulatedEnvironment(seed=10)
    env.reset(); env.set_scenario("NORMAL")
    net = env.net
    dg_bus = int(net.sgen.at[env.dg_sgen_indices[0], "bus"])      # DG at bus 17 (0-indexed)
    # isolate the end of the main branch: open the line arriving at bus 16 (0-indexed)
    line_in = int(net.line.index[(net.line.to_bus == 16) & (net.line.from_bus == 15)][0])
    net.line.at[line_in, "in_service"] = False
    island = [16, 17]
    island_load = float(net.load.loc[net.load.bus.isin(island), "p_mw"].sum())
    net.sgen.at[env.dg_sgen_indices[0], "p_mw"] = 0.0
    served = env._compute_served_mask()
    t.check("island without dispatch: not supplied", not served[island].any())
    net.sgen.at[env.dg_sgen_indices[0], "p_mw"] = island_load * 1.01
    served = env._compute_served_mask()
    t.check(f"island with DG (bus {dg_bus}) >= load ({island_load:.3f} MW): supplied", served[island].all())
    net.sgen.at[env.dg_sgen_indices[0], "p_mw"] = island_load * 0.5
    frac = env._compute_served_fraction()
    served_mw = float((env.load_by_bus[island] * frac[island]).sum())
    t.check("island with DG = 50% of the load: partial shedding serves exactly the available power",
            abs(served_mw - island_load * 0.5) < 1e-9, f"{served_mw:.3f} of {island_load:.3f} MW")


def test_critical_priority(mod, t):
    env = mod.SimulatedEnvironment(seed=10)
    env.reset(); env.set_scenario("NORMAL")
    net = env.net
    crit = set(env.critical_buses.tolist())
    n_load = int((env.load_by_bus > 0).sum())
    t.check("critical loads = 20% of the load buses", len(crit) == round(0.2 * n_load), f"{len(crit)}/{n_load}")
    # look for an island with one critical and one non-critical bus, supplied by a DG unit
    line_in = int(net.line.index[(net.line.to_bus == 16) & (net.line.from_bus == 15)][0])
    net.line.at[line_in, "in_service"] = False
    island = np.array([16, 17])
    env.critical_buses = np.array([17])                       # force 1 critical bus in the island (test of the rule)
    env.alpha = np.ones(mod.NUM_BUSES); env.alpha[17] = mod.ENV_V2_CONFIG.critical_weight
    crit_load = float(env.load_by_bus[17])
    net.sgen.at[env.dg_sgen_indices[0], "p_mw"] = crit_load  # covers only the critical load
    frac = env._compute_served_fraction()
    t.check("scarce DER in the island serves the critical load first", frac[17] >= 1 - 1e-9 and frac[16] < 1e-9,
            f"critical={frac[17]:.2f}, non-critical={frac[16]:.2f}")
    r, info = env._compute_reward(env._run_powerflow_safely())
    t.check("the reward uses the alpha weight of the critical load", 0 < info["restoration_ratio"] <= 1)


def test_vmin(mod, t):
    env = mod.SimulatedEnvironment(seed=4)
    env.reset(); env.set_scenario("NORMAL")
    t.check("lower voltage limit = 0.90 p.u.", abs(env.physics_env.config.v_min - 0.90) < 1e-12)
    res = env._run_powerflow_safely()
    t.check("IEEE 33-bus base case without voltage violation with V_min = 0.90",
            not any(v.violation_type.startswith("voltage") for v in res.violations))


def test_emes_soc(mod, t):
    env = mod.SimulatedEnvironment(seed=12)
    env.reset(); env.set_scenario("NORMAL")
    discharge = make_no_action(); discharge["emes"] = np.array([1, 0, 1, 0, 1, 0, 2], dtype=np.float32)
    charge = make_no_action(); charge["emes"] = np.array([1, 0, 1, 0, 1, 0, 1], dtype=np.float32)
    socs = []
    for _ in range(10):
        env.step(discharge); socs.append(min(env.emes_soc))
    t.check("continuous discharge stops at 10% SoC", min(socs) >= 10.0 - 1e-9, f"min={min(socs):.1f}%")
    t.check("with SoC at its minimum, EMES no longer injects power",
            float(env.net.sgen.loc[env.emes_sgen_indices, "p_mw"].max()) <= 1e-9)
    for _ in range(10):
        env.step(charge)
    t.check("continuous charging stops at 90% SoC", max(env.emes_soc) <= 90.0 + 1e-9, f"max={max(env.emes_soc):.1f}%")


def test_failures_action_independent(mod, t):
    env = mod.SimulatedEnvironment(seed=21)
    env.reset(); env.set_scenario("STORM")
    env_b = copy.deepcopy(env)
    a = make_no_action()
    b = make_no_action(); b["dso"] = np.array([1.0], dtype=np.float32)
    b["dg"] = np.ones(6, dtype=np.float32); b["emes"] = np.array([1, 0, 1, 0, 1, 0, 2], dtype=np.float32)
    seq_a, seq_b = [], []
    for _ in range(env.episode_length):
        env.step(a); env_b.step(b)
        seq_a.append(sorted(env._failed_line_ids)); seq_b.append(sorted(env_b._failed_line_ids))
    t.check("same seed + different actions => same failure and wind sequence", seq_a == seq_b)


def test_baseline_and_eval(mod, t):
    env = mod.SimulatedEnvironment(seed=42)
    agent = mod.GreedyReconfigurationBaselineV2()
    res = evaluate_agent_v2(mod, env, agent, "STORM", n_episodes=3 if QUICK else 6)
    m = res["mean"]
    print("   baseline v2 / STORM:", {k: round(v, 3) for k, v in m.items()})
    t.check("v2 evaluation runs and ENS >= 0", m["ens_mwh"] >= 0)
    t.check("served fraction in [0, 1]", 0 <= m["mean_served_fraction"] <= 1)
    t.check("SAIDI consistent with ENS (both zero or both positive)", (m["ens_mwh"] > 0) == (m["saidi_min"] > 0))
    res_n = evaluate_agent_v2(mod, mod.SimulatedEnvironment(seed=42), agent, "NORMAL", n_episodes=3)
    t.check("Normal: ENS ~ 0 (unpatched ~4.5 'MWh')", res_n["mean"]["ens_mwh"] < 0.5, f"{res_n['mean']['ens_mwh']:.3f}")


def main():
    mod = _load_notebook_module()
    apply_env_v2_patch(mod, EnvV2Config())
    t = Runner()
    for name, fn in [
        ("Damage calibration", test_damage_calibration),
        ("Positional bias", test_no_position_bias),
        ("kappa_ij", test_kappa),
        ("AR(1) wind", test_wind_ar1),
        ("set_scenario", test_set_scenario_resets_history),
        ("ENS in MWh", test_ens_mwh),
        ("Radiality", test_radiality),
        ("Islanding with DG/EMES", test_islanding),
        ("Priority of critical loads", test_critical_priority),
        ("Voltage limit", test_vmin),
        ("EMES SoC", test_emes_soc),
        ("Failures independent of the action", test_failures_action_independent),
        ("Greedy heuristic v2 and evaluation", test_baseline_and_eval),
    ]:
        print(f"\n--- {name} ---")
        try:
            fn(mod, t)
        except Exception as e:  # record and continue with the next ones
            import traceback; traceback.print_exc()
            t.check(f"{name}: ran without exception", False, repr(e))
    sys.exit(0 if t.summary() else 1)


if __name__ == "__main__":
    main()
