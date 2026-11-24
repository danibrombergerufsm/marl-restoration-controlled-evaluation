"""
envs/env_v2_patch.py
=====================
Environment v2: modelling corrections applied to the simulator of mappo_core.py.
Like `envs/ieee69bus_env.py`, it does not modify mappo_core.py:
`apply_env_v2_patch(mod)` replaces methods of the loaded core module. All
results of the paper use the patched environment.

Corrections:
    1. ENS in MWh (unserved load x dt) and SAIDI/SAIFI per event and per
       customer. In the unpatched core, "ENS" was the sum of the severities of
       the physical violations and SAIDI was derived from it.
    2. The fragility curve is an event-level probability, converted into a
       per-step hazard: p_step = 1 - (1 - F(v*kappa))^(1/T_event).
       The unpatched core applied the event-level curve at every step (with an
       extra time_factor), which failed ~24% of the lines even in the Normal
       scenario and saturated the failure cap from Alert on.
    3. The order of the lines is drawn at every step. With the fixed order
       0..N-1 and the concurrent-failure cap, lines near the substation were
       favoured.
    4. Line exposure factor kappa_ij (fixed per feeder, own seed), as described
       in the paper (line stress equation).
    5. AR(1) wind within the interval of the weather state (constant per
       scenario in the unpatched core, so the Transformer input was constant).
    6. Radiality: only loops are penalized (cyclomatic number > 0). Lines
       destroyed by the weather (islanding) do not cause a radiality penalty:
       the agent does not control them, and the lost load is already
       penalized by the restoration term.
    7. Intentional islanding: an island without connection to the substation
       is supplied if the DG dispatch plus EMES discharge inside it covers its
       load. In the unpatched core, DG/EMES could not restore any load.
    8. EMES respect the SoC window [10%, 90%] described in the paper.
    9. set_scenario() resets the wind and the weather history (the controlled
       evaluation previously started with the history of the scenario drawn in
       reset()).
   10. Greedy heuristic v2: same switching logic, but DG/EMES dispatch only
       what is needed to supply islands (previously: maximum output whenever
       buses were isolated, penalized by the DG cost).

Usage:
    from core_loader import load_core_module
    mod = load_core_module()
    # (optional) apply_ieee69_monkeypatch(mod)
    apply_env_v2_patch(mod)                # or apply_env_v2_patch(mod, EnvV2Config(...))
    env = mod.SimulatedEnvironment(seed=42)
    metrics = evaluate_agent_v2(mod, env, agent, "STORM", n_episodes=20)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import os
import time

import numpy as np


# ============================================================================
# Configuration
# ============================================================================

# Voltage below which served load is counted as not served in the undervoltage sensitivity
UV_THRESHOLD_PU = 0.90


@dataclass
class EnvV2Config:
    # Event-level fragility (Weibull), calibrated by Monte Carlo for an expected
    # damage of ~0% (Normal), ~1% (Alert), ~10% (Storm), and saturation of the
    # concurrent-failure cap (Hurricane) on the IEEE 33-bus feeder. See
    # tests/test_env_v2.py::test_damage_calibration.
    fragility_lambda_kmh: float = 110.0
    fragility_k: float = 3.5
    event_steps: int = 24                 # event duration in steps (= episode)
    kappa_range: Tuple[float, float] = (0.5, 1.0)
    kappa_seed: int = 2026                # exposure is a property of the feeder, not of training
    max_concurrent_failures: int = 10
    # AR(1) wind within the interval of the state
    wind_ar_phi: float = 0.8
    # Time step (h): the EMES SoC in mappo_core.py already assumes 1 h per step
    dt_hours: float = 1.0
    emes_capacity_mwh: float = 1.0
    emes_soc_bounds: Tuple[float, float] = (10.0, 90.0)   # %
    # Intentional islanding supplied by DG/EMES
    der_islanding: bool = True
    # Partial load shedding in islands with insufficient DER: the available
    # power serves the critical loads first, then the others
    # proportionally. With False, an island is either fully supplied or not.
    partial_shedding: bool = True
    # Critical loads: the buses with the largest demand (fraction of the load
    # buses), a proxy for hospitals and pumping; weight alpha in the restoration
    # reward (the paper defines alpha_i, which the unpatched core did not use).
    critical_fraction: float = 0.2
    critical_weight: float = 3.0
    # Lower voltage limit: the IEEE 33-bus feeder operates at ~0.91 p.u. in its base case,
    # so 0.95 p.u. caused violations in ~97% of the steps without any failure.
    # 0.90 p.u. is the usual limit in restoration/emergency studies.
    v_min_pu: float = 0.90
    # Observable failures: the observation reports which lines are damaged
    # (5th edge attribute, 1 = damaged), as a utility outage management system informs the
    # operator. Applies to all methods that decide from the observation (learned agents
    # and greedy heuristic). Set MAPPO_OBS_FAILURES=1, as in all results of the paper.
    observe_failures: bool = field(default_factory=lambda: os.environ.get("MAPPO_OBS_FAILURES", "0") == "1")


# ============================================================================
# Graph utilities
# ============================================================================

def _components(n_nodes: int, edges: List[Tuple[int, int]]) -> np.ndarray:
    """Connected-component label of each bus (union-find)."""
    parent = list(range(n_nodes))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for u, v in edges:
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
    return np.array([find(i) for i in range(n_nodes)])


def _in_service_edges(net) -> List[Tuple[int, int]]:
    ls = net.line
    m = ls.in_service.values.astype(bool)
    return list(zip(ls.from_bus.values[m].astype(int), ls.to_bus.values[m].astype(int)))


# ============================================================================
# Patch
# ============================================================================

def apply_env_v2_patch(mod, cfg: Optional[EnvV2Config] = None) -> EnvV2Config:
    if getattr(mod, "ENV_V2_CONFIG", None) is not None:
        raise RuntimeError("apply_env_v2_patch has already been applied to this module")
    cfg = cfg or EnvV2Config()
    Env = mod.SimulatedEnvironment
    FS = mod.FailureSimulator
    PIE = mod.PhysicsInformedEnvironment
    PhysicsViolation = mod.PhysicsViolation
    FailureEvent = mod.FailureEvent
    EquipmentType = mod.EquipmentType
    wind_ranges = {k.name: v for k, v in mod.ScenarioGeneratorConfig().wind_ranges.items()}

    # ---------------------------------------------------------------- (2)(3)(4)
    def simulate_failures_v2(self, n_lines, wind_speed, ice_thickness, current_step,
                             existing_failures=None):
        existing = set(existing_failures or [])
        kappa = getattr(self, "kappa", None)
        if kappa is None or len(kappa) != n_lines:
            kappa = np.ones(n_lines)
        stress = (wind_speed + 10.0 * ice_thickness) * kappa
        F = 1.0 - np.exp(-(stress / cfg.fragility_lambda_kmh) ** cfg.fragility_k)
        p_step = 1.0 - (1.0 - F) ** (1.0 / cfg.event_steps)
        draws = self.rng.random(n_lines)            # one draw per line, always (RNG independent of the actions)
        order = self.rng.permutation(n_lines)
        budget = cfg.max_concurrent_failures - len(existing)
        new = []
        for line_id in order:
            if budget <= 0:
                break
            line_id = int(line_id)
            if line_id in existing:
                continue
            if draws[line_id] < p_step[line_id]:
                ev = FailureEvent(equipment_id=line_id, equipment_type=EquipmentType.LINE,
                                  failure_time=current_step, stress_level=float(stress[line_id]),
                                  probability=float(p_step[line_id]), severity=1.0)
                new.append(ev)
                self.failure_history.append(ev)
                budget -= 1
        return new

    FS.simulate_failures = simulate_failures_v2

    # ---------------------------------------------------------------- (6)
    def check_radiality_v2(self):
        net = self.net
        edges = _in_service_edges(net)
        n = len(net.bus)
        comp = _components(n, edges)
        n_comp = len(set(comp.tolist()))
        cycles = len(edges) - n + n_comp           # cyclomatic number
        if cycles > 0:
            return [PhysicsViolation(violation_type="radiality", severity=min(cycles / 5.0, 1.0),
                                     affected_elements=[], description=f"{cycles} closed loop(s)")]
        return []

    PIE._check_radiality = check_radiality_v2

    # ---------------------------------------------------------------- (4)(5)(9) weather state
    orig_init = Env.__init__
    orig_reset = Env.reset

    def init_v2(self, *a, **kw):
        orig_init(self, *a, **kw)
        self.v2 = cfg
        n_lines = mod.NUM_LINES
        self.failure_sim.kappa = np.random.default_rng(cfg.kappa_seed).uniform(*cfg.kappa_range, n_lines)
        self.physics_env.config.v_min = cfg.v_min_pu
        self._prev_served = None
        self._init_wind()
        self._init_critical()

    def _init_critical(self):
        load_by_bus = np.zeros(mod.NUM_BUSES)
        np.add.at(load_by_bus, self.net.load.bus.values.astype(int), self.net.load.p_mw.values)
        load_buses = np.where(load_by_bus > 0)[0]
        n_crit = max(1, int(round(cfg.critical_fraction * len(load_buses))))
        crit = load_buses[np.argsort(-load_by_bus[load_buses], kind="stable")[:n_crit]]
        self.critical_buses = np.sort(crit)
        self.alpha = np.ones(mod.NUM_BUSES)
        self.alpha[self.critical_buses] = cfg.critical_weight
        self.load_by_bus = load_by_bus

    def _init_wind(self):
        lo, hi = wind_ranges.get(self.current_scenario_name, (0.0, 20.0))
        self.current_wind_speed = float(self.rng.uniform(lo, hi))

    def _step_wind(self):
        lo, hi = wind_ranges.get(self.current_scenario_name, (0.0, 20.0))
        mu, sd, phi = (lo + hi) / 2.0, (hi - lo) / 6.0, cfg.wind_ar_phi
        w = mu + phi * (self.current_wind_speed - mu) + np.sqrt(1 - phi ** 2) * sd * self.rng.normal()
        self.current_wind_speed = float(np.clip(w, lo, hi))

    def _current_weather_features_v2(self):
        sev = mod.SCENARIO_SEVERITY.get(self.current_scenario_name, 0.0)
        kappa = self.failure_sim.kappa
        F = 1.0 - np.exp(-(self.current_wind_speed * kappa / cfg.fragility_lambda_kmh) ** cfg.fragility_k)
        return np.array([
            self.current_wind_speed / 200.0,
            0.5, 0.5, 0.5, 0.0,          # same placeholders as the core module (multi-hazard)
            sev,
            float(F.mean()),             # mean event-level damage probability at the current wind
        ], dtype=np.float32)

    def reset_v2(self):
        out = orig_reset(self)
        self._init_wind()
        self._prev_served = None
        self._reset_histories()
        self.current_obs = self._generate_observation()
        return self.current_obs, out[1]

    def set_scenario_v2(self, scenario_name: str):
        self.current_scenario_name = scenario_name
        if scenario_name in mod.SCENARIO_PARAMS:
            self.current_failure_rate = mod.SCENARIO_PARAMS[scenario_name]["failure_rate"]
        self._init_wind()
        self._reset_histories()
        self.current_obs = self._generate_observation()

    Env.__init__ = init_v2

    # ---------------------------------------------------------------- observable failures
    if cfg.observe_failures:
        orig_build = Env._build_graph_data

        def build_graph_data_v5(self):
            x, edge_attr = orig_build(self)
            damaged = np.zeros(len(self.net.line), dtype=np.float32)
            damaged[list(self._failed_line_ids)] = 1.0
            # edges in the order (2*lid, 2*lid+1), same as EDGE_INDEX
            return x, np.concatenate([edge_attr, np.repeat(damaged, 2)[:, None]], axis=1)

        Env._build_graph_data = build_graph_data_v5
    Env._init_critical = _init_critical
    Env._init_wind = _init_wind
    Env._step_wind = _step_wind
    Env._current_weather_features = _current_weather_features_v2
    Env.reset = reset_v2
    Env.set_scenario = set_scenario_v2

    # ---------------------------------------------------------------- (7) served load
    def compute_served_fraction(self) -> np.ndarray:
        """Served fraction of the load of each bus, in [0, 1].
        Substation component: 1. Islands: the available DER (DG + EMES
        discharge) serves the critical loads first and then the others
        proportionally (or all-or-nothing if partial_shedding=False)."""
        net = self.net
        n = mod.NUM_BUSES
        comp = _components(n, _in_service_edges(net))
        frac = (comp == comp[0]).astype(float)
        if not cfg.der_islanding:
            return frac
        load = self.load_by_bus
        is_crit = np.zeros(n, bool)
        is_crit[self.critical_buses] = True
        der_by_bus = np.zeros(n)
        for idx in list(self.dg_sgen_indices) + list(self.emes_sgen_indices):
            der_by_bus[int(net.sgen.at[idx, "bus"])] += max(float(net.sgen.at[idx, "p_mw"]), 0.0)
        for c in set(comp.tolist()) - {comp[0]}:
            m = comp == c
            avail, need = der_by_bus[m].sum(), load[m].sum()
            if avail <= 0 or need <= 0:
                continue
            if not cfg.partial_shedding:
                if avail + 1e-9 >= need:
                    frac[m] = 1.0
                continue
            crit_need = load[m & is_crit].sum()
            f_crit = min(1.0, avail / crit_need) if crit_need > 0 else 1.0
            rest = max(avail - crit_need, 0.0)
            other_need = load[m & ~is_crit].sum()
            f_other = min(1.0, rest / other_need) if other_need > 0 else 1.0
            frac[m & is_crit] = f_crit
            frac[m & ~is_crit] = f_other
        return frac

    def compute_served_mask(self) -> np.ndarray:
        """Fully served buses (used in the observation and in the core BFS)."""
        return self._compute_served_fraction() >= 1.0 - 1e-9

    Env._compute_served_fraction = compute_served_fraction
    Env._compute_served_mask = compute_served_mask
    Env._compute_energized_mask = compute_served_mask

    def compute_reward_v2(self, physics_result):
        """Same structure as the core reward (paper, reward equation):
        10 * alpha-weighted restoration - physics penalty - 0.5 * sum|P_DG|,
        with the restoration computed on the load actually served."""
        frac = self._compute_served_fraction()
        w = self.alpha * self.load_by_bus
        restoration_ratio = float((w * frac).sum() / max(w.sum(), 1e-9))
        if physics_result is not None:
            violation_penalty = -self.physics_env.compute_physics_loss(physics_result) if self.use_physics_loss else 0.0
        else:
            violation_penalty = -10.0
        dg_usage_cost = -0.5 * float(np.abs(self.net.sgen.loc[self.dg_sgen_indices, "p_mw"]).sum())
        reward = float(np.clip(10.0 * restoration_ratio + violation_penalty + dg_usage_cost, -50.0, 50.0))
        return reward, {"restoration_ratio": restoration_ratio, "violation_penalty": violation_penalty}

    Env._compute_reward = compute_reward_v2

    # ---------------------------------------------------------------- (8) EMES with SoC window
    orig_apply = Env._apply_action_to_network

    def island_fraction_dispatch(self, action_dict):
        """DER action parametrized by the island deficit (der_param="island_fraction").
        Each unit receives phi_k = (a_k + 1)/2 in [0, 1], the fraction of the deficit of its
        island that it offers to cover; the deficit is shared among the units of the
        island in proportion to their ratings. Units connected to the substation inject no P
        (there is no load to restore and DG has a cost); an EMES connected to the substation may
        charge (mode 1) to bring SoC to future islands. Q follows the original action.
        Called after the DSO switching, on the resulting topology."""
        net = self.net
        comp = _components(mod.NUM_BUSES, _in_service_edges(net))
        main_c = comp[0]
        dg_a = np.asarray(action_dict["dg"], dtype=np.float32).reshape(-1)
        em_a = np.asarray(action_dict["emes"], dtype=np.float32).reshape(-1)
        mode = int(round(float(em_a[-1]))) if em_a.size > 2 * len(self.emes_sgen_indices) else 0
        units = [(idx, float(np.clip(dg_a[2 * i], -1, 1)), "dg") for i, idx in enumerate(self.dg_sgen_indices)]
        units += [(idx, float(np.clip(em_a[2 * i], -1, 1)), "emes") for i, idx in enumerate(self.emes_sgen_indices)]
        islands: Dict[int, list] = {}
        for idx, a, kind in units:
            c = comp[int(net.sgen.at[idx, "bus"])]
            if c == main_c:
                if kind == "emes" and mode == 1:
                    net.sgen.at[idx, "p_mw"] = -abs(a) * float(net.sgen.at[idx, "max_p_mw"])
                else:
                    net.sgen.at[idx, "p_mw"] = 0.0
                    if kind == "emes":
                        net.sgen.at[idx, "q_mvar"] = 0.0
            else:
                islands.setdefault(c, []).append((idx, 0.5 * (a + 1.0)))
        for c, members in islands.items():
            deficit = float(self.load_by_bus[comp == c].sum())
            caps = [float(net.sgen.at[idx, "max_p_mw"]) for idx, _ in members]
            for (idx, phi), cap in zip(members, caps):
                net.sgen.at[idx, "p_mw"] = min(cap, phi * deficit * cap / max(sum(caps), 1e-9))

    Env._island_fraction_dispatch = island_fraction_dispatch

    def apply_action_v2(self, action_dict):
        soc_before = list(self.emes_soc)
        orig_apply(self, action_dict)
        if action_dict.get("der_param") == "island_fraction":
            self._island_fraction_dispatch(action_dict)
        lo, hi = cfg.emes_soc_bounds
        ps = []
        for i, idx in enumerate(self.emes_sgen_indices):
            p = float(self.net.sgen.at[idx, "p_mw"])
            e_avail = (soc_before[i] - lo) / 100.0 * cfg.emes_capacity_mwh   # dischargeable MWh
            e_room = (hi - soc_before[i]) / 100.0 * cfg.emes_capacity_mwh    # chargeable MWh
            if p > 0:
                p = min(p, max(e_avail, 0.0) / cfg.dt_hours)
            elif p < 0:
                p = -min(-p, max(e_room, 0.0) / cfg.dt_hours)
            ps.append(p)
        # Inside an island, storage can only charge from the surplus of the island's own
        # sources (injections above the island load); without a surplus the charging
        # command is curtailed. Storage connected to the substation charges from the grid.
        if any(p < 0 for p in ps):
            net = self.net
            comp = _components(mod.NUM_BUSES, _in_service_edges(net))
            em_bus = [int(net.sgen.at[idx, "bus"]) for idx in self.emes_sgen_indices]
            for c in {comp[b] for b, p in zip(em_bus, ps) if p < 0} - {comp[0]}:
                chg = [i for i, b in enumerate(em_bus) if comp[b] == c and ps[i] < 0]
                inj = sum(max(float(net.sgen.at[idx, "p_mw"]), 0.0) for idx in self.dg_sgen_indices
                          if comp[int(net.sgen.at[idx, "bus"])] == c)
                inj += sum(max(ps[i], 0.0) for i, b in enumerate(em_bus) if comp[b] == c)
                surplus = max(inj - float(self.load_by_bus[comp == c].sum()), 0.0)
                demand = -sum(ps[i] for i in chg)
                scale = min(1.0, surplus / demand) if demand > 0 else 1.0
                for i in chg:
                    ps[i] *= scale
        for i, idx in enumerate(self.emes_sgen_indices):
            p = ps[i]
            self.net.sgen.at[idx, "p_mw"] = p
            if p == 0.0:
                self.net.sgen.at[idx, "q_mvar"] = 0.0
            self.emes_soc[i] = float(np.clip(
                soc_before[i] - p * cfg.dt_hours / cfg.emes_capacity_mwh * 100.0, lo, hi))

    Env._apply_action_to_network = apply_action_v2

    # ---------------------------------------------------------------- (1)(5) step
    def step_v2(self, action_dict):
        self.step_count += 1
        self._apply_action_to_network(action_dict)
        self._step_wind()
        new_failures = self.failure_sim.simulate_failures(
            n_lines=mod.NUM_LINES, wind_speed=self.current_wind_speed, ice_thickness=0.0,
            current_step=self.step_count, existing_failures=list(self._failed_line_ids))
        for f in new_failures:
            self.net.line.at[f.equipment_id, "in_service"] = False
            self._failed_line_ids.add(f.equipment_id)

        physics_result = self._run_powerflow_safely()
        reward, reward_info = self._compute_reward(physics_result)
        self._push_temporal_entry(reward, physics_result, action_dict)
        next_obs = self._generate_observation()
        terminated = self.step_count >= self.episode_length

        frac = self._compute_served_fraction()
        load_by_bus = self.load_by_bus
        # Metrics only (observation and reward are unchanged). If the AC power flow of the
        # substation-connected component does not converge (voltage collapse), its load is
        # counted as not served in this step, instead of being inferred from the topology.
        nonconv = physics_result is None or any(
            v.violation_type == "convergence" for v in physics_result.violations) or \
            not bool(getattr(self.net, "converged", False))
        comp = _components(mod.NUM_BUSES, _in_service_edges(self.net))
        sub = comp == comp[0]
        if nonconv:
            frac = frac.copy()
            frac[sub] = 0.0
        # Sensitivity: load of substation-connected buses below 0.90 pu counted as not served
        uv = np.zeros(mod.NUM_BUSES, bool)
        if not nonconv and len(self.net.res_bus) == mod.NUM_BUSES:
            vm = self.net.res_bus.vm_pu.values
            uv = sub & np.isfinite(vm) & (vm < UV_THRESHOLD_PU) & (load_by_bus > 0)
        uv_unserved_mw = float((load_by_bus[uv] * frac[uv]).sum())
        customers = load_by_bus > 0
        unserved_frac = np.where(customers, 1.0 - frac, 0.0)     # fraction of customers without supply per bus
        unserved_mw = float((load_by_bus * (1.0 - frac)).sum())
        crit = self.critical_buses
        if physics_result is not None:
            v_viol = sum(1 for v in physics_result.violations if v.violation_type.startswith("voltage"))
            l_viol = sum(1 for v in physics_result.violations if v.violation_type == "thermal")
            r_viol = sum(1 for v in physics_result.violations if v.violation_type == "radiality")
            physics_valid = physics_result.is_valid
            losses_mw = float(self.net.res_line.pl_mw.sum()) if len(self.net.res_line) == len(self.net.line) else 0.0
        else:
            v_viol = l_viol = r_viol = 0
            physics_valid, losses_mw = False, 0.0
        prev = self._prev_served if self._prev_served is not None else np.zeros(mod.NUM_BUSES)
        # new interruptions = increase of the fraction of customers without supply at each bus
        new_interruptions = float(np.clip(unserved_frac - prev, 0.0, None).sum())
        self._prev_served = unserved_frac.copy()

        info = {
            "scenario": self.current_scenario_name,
            "wind_speed": self.current_wind_speed,
            "isolated_buses": int((frac < 1.0 - 1e-9).sum()),
            "restored": bool((frac >= 1.0 - 1e-9).all()),
            "violations": {"voltage": v_viol, "line": l_viol, "radiality": r_viol},
            "nonconvergence": nonconv,
            "ens_step": unserved_mw * self.v2.dt_hours,           # MWh
            "ens_step_uv090": (unserved_mw + uv_unserved_mw) * self.v2.dt_hours,   # MWh, sensitivity
            "undervoltage_buses": int(uv.sum()),
            "unserved_mw": unserved_mw,
            "served_fraction": 1.0 - unserved_mw / max(load_by_bus.sum(), 1e-9),
            "customer_hours_interrupted": float(unserved_frac.sum()) * self.v2.dt_hours,
            "new_customer_interruptions": new_interruptions,
            "n_customers": int(customers.sum()),
            "dg_energy_mwh": float(np.abs(self.net.sgen.loc[self.dg_sgen_indices, "p_mw"]).sum()) * self.v2.dt_hours,
            "physics_valid": physics_valid,
            "new_failures": len(new_failures),
            "total_failed_lines": len(self._failed_line_ids),
            "losses_mw": losses_mw,
            **reward_info,
        }
        info["critical_served_fraction"] = float(
            (load_by_bus[crit] * frac[crit]).sum() / max(load_by_bus[crit].sum(), 1e-9))
        self.current_obs = next_obs
        return next_obs, reward, terminated, False, info

    Env.step = step_v2

    # Reward: same structure as the core reward, but using the v2 served load
    # (the core already called _compute_energized_mask, now = served mask).

    # ---------------------------------------------------------------- (10) baseline
    mod.GreedyReconfigurationBaselineV2 = _make_greedy_v2(mod)
    mod.ENV_V2_CONFIG = cfg
    return cfg


def _make_greedy_v2(mod):
    base_cls = mod.GreedyReconfigurationBaseline

    class GreedyReconfigurationBaselineV2(base_cls):
        """Same switching as the original heuristic; DG/EMES dispatch only what is
        needed to supply islands without connection to the substation."""

        def select_action(self, obs):
            return self._der_dispatch(obs, super().select_action(obs))

        def _der_dispatch(self, obs, action):
            x, edge_attr, _, _ = obs
            ei = mod.EDGE_INDEX.numpy()
            n = x.shape[0]
            edges = [(int(ei[0, e]), int(ei[1, e])) for e in range(ei.shape[1]) if edge_attr[e, 0] > 0.5]
            # apply the tie-line the heuristic will close, to dispatch on the new topology
            dso = int(action["dso"][0])
            if dso % 2 == 1:
                lid = mod.TIE_LINE_INDICES[dso // 2]
                edges += [(int(ei[0, 2 * lid]), int(ei[1, 2 * lid]))]
            comp = _components(n, edges)
            load = x[:, 1]
            dg_buses, emes_buses = list(mod.DG_BUSES), list(mod.EMES_BUSES)
            dg = np.zeros(2 * len(dg_buses), dtype=np.float32)
            emes = np.zeros(2 * len(emes_buses) + 1, dtype=np.float32)
            any_discharge = False
            for c in set(comp.tolist()) - {comp[0]}:
                need = float(load[comp == c].sum())
                if need <= 0:
                    continue
                for i, b in enumerate(dg_buses):
                    if comp[b] == c and need > 0:
                        p = min(0.5, need); dg[2 * i] = p / 0.5; need -= p
                for i, b in enumerate(emes_buses):
                    if comp[b] == c and need > 0:
                        p = min(0.3, need); emes[2 * i] = p / 0.3; need -= p; any_discharge = True
            emes[-1] = 2.0 if any_discharge else 0.0
            action["dg"], action["emes"] = dg, emes
            return action

    class GreedyReconfigurationBaselineFixed(GreedyReconfigurationBaselineV2):
        """Corrected greedy heuristic (audit of 2026-11-19). Corrects two defects
        of the switching of the original heuristic, keeping the same DG/EMES dispatch:

        (1) Without observable failures, the original heuristic repeatedly requested
            the closure of a failed tie-line (the environment rejects it and the step
            is lost). Here the heuristic remembers, within the episode, every tie-line it asked
            to close that remained out of service in the next observation, and does not try
            it again. It uses only its own observation, without privileged information.
        (2) Without a useful tie-line, the original emitted action 0 ("open tie 0") as if it
            meant doing nothing; if tie 0 was closed, this de-energized buses. Here, without
            gain, it picks the opening action that de-energizes no bus (opening a tie-line
            that is already open, a true no-op) or, if none exists, the one that de-energizes fewest.
        A new episode is detected by the step fraction (node attribute 7) being zero."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._blocked, self._last_close = set(), None

        def select_action(self, obs):
            x, edge_attr, _, _ = obs
            ei = mod.EDGE_INDEX.numpy()
            ties = list(mod.TIE_LINE_INDICES)
            if float(x[0, 7]) == 0.0:                       # start of an episode
                self._blocked, self._last_close = set(), None
            if self._last_close is not None and edge_attr[2 * ties[self._last_close], 0] <= 0.5:
                self._blocked.add(self._last_close)         # closing request rejected
            self._last_close = None
            energized = mod._energized_mask_from_obs(x, ei, edge_attr)
            n_en = int(energized.sum())

            def n_after(pos, closed):
                e2 = edge_attr.copy()
                e2[2 * ties[pos], 0] = e2[2 * ties[pos] + 1, 0] = 1.0 if closed else 0.0
                return int(mod._energized_mask_from_obs(x, ei, e2).sum())

            best_pos, best_gain = 0, 0
            if n_en < x.shape[0]:
                for pos in range(len(ties)):
                    if pos in self._blocked or edge_attr[2 * ties[pos], 0] > 0.5:
                        continue
                    if edge_attr.shape[1] > 4 and edge_attr[2 * ties[pos], 4] > 0.5:
                        continue                            # damaged tie-line, observed
                    gain = n_after(pos, True) - n_en
                    if gain > best_gain:
                        best_pos, best_gain = pos, gain
            if best_gain > 0:
                dso = 2 * best_pos + 1
                self._last_close = best_pos
            else:
                closed = [p for p in range(len(ties)) if edge_attr[2 * ties[p], 0] > 0.5]
                opened = [p for p in range(len(ties)) if p not in closed]
                # true no-op: open a tie-line already open or, if all are closed, "close"
                # a tie-line already closed (in service, hence undamaged: the environment keeps the state)
                dso = 2 * opened[0] if opened else 2 * closed[0] + 1
            # same DG/EMES dispatch as GreedyReconfigurationBaselineV2, on the chosen action
            return self._der_dispatch(obs, {"dso": np.array([dso], dtype=np.float32)})

    mod.GreedyReconfigurationBaselineFixed = GreedyReconfigurationBaselineFixed
    return GreedyReconfigurationBaselineV2


# ============================================================================
# Evaluation with engineering indices
# ============================================================================

def evaluate_agent_v2(mod, env, agent, scenario: str, n_episodes: int = 20) -> Dict:
    """Same protocol as the official evaluation (reset -> set_scenario -> 24 steps),
    aggregating engineering indices per episode and reporting the mean and the
    standard deviation over episodes. SAIDI/SAIFI are indices PER EVENT (episode)."""
    rows = []
    for _ in range(n_episodes):
        obs, _ = env.reset()
        env.set_scenario(scenario)
        obs = env.current_obs
        if hasattr(agent, "on_episode_start"):      # optimization benchmarks
            agent.on_episode_start(env)
        acc = dict(reward=0.0, ens_mwh=0.0, ens_uv=0.0, uv_steps=0, cust_h=0.0, interruptions=0, v_viol=0, l_viol=0,
                   r_viol=0, nonconv=0, dg_mwh=0.0, served=[], crit=[], failed=0, n_cust=1,
                   decision_s=0.0)
        for _t in range(env.episode_length):
            t0 = time.perf_counter()
            action = agent.select_action(obs)
            acc["decision_s"] += time.perf_counter() - t0
            obs, r, term, trunc, info = env.step(action)
            acc["reward"] += r
            acc["ens_mwh"] += info["ens_step"]
            acc["ens_uv"] += info["ens_step_uv090"]
            acc["uv_steps"] += int(info["undervoltage_buses"] > 0)
            acc["cust_h"] += info["customer_hours_interrupted"]
            acc["interruptions"] += info["new_customer_interruptions"]
            acc["v_viol"] += int(info["violations"]["voltage"] > 0)
            acc["l_viol"] += int(info["violations"]["line"] > 0)
            acc["r_viol"] += int(info["violations"]["radiality"] > 0)
            acc["nonconv"] += int(info["nonconvergence"])
            acc["dg_mwh"] += info["dg_energy_mwh"]
            acc["served"].append(info["served_fraction"])
            acc["crit"].append(info["critical_served_fraction"])
            acc["failed"] = info["total_failed_lines"]
            acc["n_cust"] = info["n_customers"]
            if term or trunc:
                break
        T = max(len(acc["served"]), 1)
        rows.append({
            "reward": acc["reward"],
            "ens_mwh": acc["ens_mwh"],
            "ens_mwh_uv090": acc["ens_uv"],
            "steps_undervoltage090_pct": 100.0 * acc["uv_steps"] / T,
            "saidi_min": acc["cust_h"] * 60.0 / acc["n_cust"],
            "saifi": acc["interruptions"] / acc["n_cust"],
            "mean_served_fraction": float(np.mean(acc["served"])),
            "mean_critical_served_fraction": float(np.mean(acc["crit"])),
            "decision_ms_per_step": 1000.0 * acc["decision_s"] / T,
            "steps_with_voltage_violation_pct": 100.0 * acc["v_viol"] / T,
            "steps_with_thermal_violation_pct": 100.0 * acc["l_viol"] / T,
            "steps_with_loop_pct": 100.0 * acc["r_viol"] / T,
            "steps_nonconvergent_pct": 100.0 * acc["nonconv"] / T,
            "dg_energy_mwh": acc["dg_mwh"],
            "failed_lines_end": acc["failed"],
        })
    keys = rows[0].keys()
    return {
        "scenario": scenario,
        "n_episodes": len(rows),
        "mean": {k: float(np.mean([r[k] for r in rows])) for k in keys},
        "std": {k: float(np.std([r[k] for r in rows])) for k in keys},
        "episodes": rows,
    }
