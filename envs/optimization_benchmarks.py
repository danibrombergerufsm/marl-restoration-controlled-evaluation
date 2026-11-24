"""
envs/optimization_benchmarks.py
================================
Optimization benchmarks for the v2 environment (envs/env_v2_patch.py): they
measure the optimality gap and the decision time of the learned agent against
a model-based optimizer.

Instead of a (relaxed) MISOCP/LinDistFlow formulation, the benchmarks
optimize EXACTLY on the same AC simulator (pandapower, Newton-Raphson) on
which the agent is evaluated. This is tractable because:
    - the DSO operates only the 5 tie-lines -> 2^5 = 32 controllable topologies;
    - each step changes at most one tie-line (same action space as the agent);
    - the wind and failure sequences do not depend on the actions
      (tests/test_env_v2.py::test_failures_action_independent), so they can
      be pre-simulated on a copy of the environment.

Benchmarks:
    RollingOptimizer   - causal, one step ahead: at each step it enumerates the 10
                         DSO actions x DG dispatch levels and picks the one
                         with the highest reward in the current state (failures
                         up to t-1). It has the agent's information plus an exact model.
    HindsightOracle    - knows the whole failure sequence of the episode and
                         solves an exact dynamic program over the 32
                         topologies x 24 steps x 3 levels of connected DG
                         (DG in islands: supplies the island load). Storage
                         units are outside the DP (the SoC would couple the steps)
                         and, at execution, cover the remaining island deficit within
                         the actual SoC. It is therefore a benchmark with perfect
                         information on failures, not a strict upper bound.

Both use the hook on_episode_start(env), called by evaluate_agent_v2 after
reset() and set_scenario().
"""
from __future__ import annotations

import copy
import itertools
import time
from typing import Dict, FrozenSet, List, Tuple

import numpy as np

from envs.env_v2_patch import _components

DG_LEVELS_CONNECTED = (0.0, 0.5, 1.0)   # fraction of the rated power of DG units connected to the substation


class _StageEvaluator:
    """Evaluates the reward of one step for (tie-line topology, failed
    lines, DG level) on a clone of the environment, with a cache."""

    def __init__(self, mod, env):
        self.mod = mod
        self.scratch = copy.deepcopy(env)
        self.base_in_service = self.scratch.net.line.in_service.values.copy()
        self.base_in_service[mod.TIE_LINE_INDICES] = False
        self.cache: Dict[Tuple, Tuple[float, Dict, np.ndarray, np.ndarray]] = {}
        self.n_pf = 0

    def _dispatch(self, served_comp, comp, dg_level, emes_caps) -> Tuple[np.ndarray, np.ndarray]:
        mod, net = self.mod, self.scratch.net
        load = np.zeros(mod.NUM_BUSES)
        np.add.at(load, net.load.bus.values.astype(int), net.load.p_mw.values)
        dg = np.zeros(2 * len(mod.DG_BUSES), dtype=np.float32)
        emes = np.zeros(2 * len(mod.EMES_BUSES) + 1, dtype=np.float32)
        for i, b in enumerate(mod.DG_BUSES):
            if comp[b] == served_comp:
                dg[2 * i] = dg_level
        any_dis = False
        for c in set(comp.tolist()) - {served_comp}:
            need = float(load[comp == c].sum())
            for i, b in enumerate(mod.DG_BUSES):
                if comp[b] == c and need > 0:
                    p = min(0.5, need); dg[2 * i] = p / 0.5; need -= p
            for i, b in enumerate(mod.EMES_BUSES):
                if comp[b] == c and need > 0 and emes_caps[i] > 1e-9:
                    p = min(emes_caps[i], need); emes[2 * i] = p / 0.3; need -= p; any_dis = True
        emes[-1] = 2.0 if any_dis else 0.0
        return dg, emes

    def evaluate(self, tie_bits: Tuple[int, ...], failed: FrozenSet[int], dg_level: float,
                 emes_caps: Tuple[float, ...] = (0.0, 0.0, 0.0)):
        """emes_caps: maximum discharge power (MW) of each EMES in this step
        (0 = EMES not dispatched)."""
        emes_caps = tuple(round(float(c), 6) for c in emes_caps)
        key = (tie_bits, failed, dg_level, emes_caps)
        if key in self.cache:
            return self.cache[key]
        mod, env, net = self.mod, self.scratch, self.scratch.net
        ins = self.base_in_service.copy()
        for k, lid in enumerate(mod.TIE_LINE_INDICES):
            ins[lid] = bool(tie_bits[k])
        for lid in failed:
            ins[lid] = False
        net.line["in_service"] = ins
        edges = list(zip(net.line.from_bus.values[ins].astype(int), net.line.to_bus.values[ins].astype(int)))
        comp = _components(mod.NUM_BUSES, edges)
        dg, emes = self._dispatch(comp[0], comp, dg_level, emes_caps)
        # apply the dispatch directly on the scratch copy (bypassing step/SoC)
        for i, idx in enumerate(env.dg_sgen_indices):
            net.sgen.at[idx, "p_mw"] = float(dg[2 * i]) * float(net.sgen.at[idx, "max_p_mw"])
            net.sgen.at[idx, "q_mvar"] = 0.0
        for i, idx in enumerate(env.emes_sgen_indices):
            net.sgen.at[idx, "p_mw"] = float(emes[2 * i]) * float(net.sgen.at[idx, "max_p_mw"]) if emes[-1] == 2 else 0.0
            net.sgen.at[idx, "q_mvar"] = 0.0
        result = env._run_powerflow_safely()
        self.n_pf += 1
        reward, info = env._compute_reward(result)
        out = (reward, info, dg, emes)
        self.cache[key] = out
        return out


def _apply_dso(tie_bits: Tuple[int, ...], action: int, failed: FrozenSet[int], tie_ids) -> Tuple[int, ...]:
    k, close = action // 2, action % 2
    bits = list(tie_bits)
    if not (close and tie_ids[k] in failed):        # closing a failed tie-line is blocked (as in the environment)
        bits[k] = close
    return tuple(bits)


def _post_failure(bits: Tuple[int, ...], failed: FrozenSet[int], tie_ids) -> Tuple[int, ...]:
    return tuple(0 if tie_ids[k] in failed else b for k, b in enumerate(bits))


def _emes_caps(env) -> Tuple[float, ...]:
    """Discharge power available (MW) per EMES in the next step, given the
    SoC window of the v2 environment."""
    cfg = env.v2
    lo = cfg.emes_soc_bounds[0]
    caps = []
    for i, idx in enumerate(env.emes_sgen_indices):
        e = max(env.emes_soc[i] - lo, 0.0) / 100.0 * cfg.emes_capacity_mwh
        caps.append(min(float(env.net.sgen.at[idx, "max_p_mw"]), e / cfg.dt_hours))
    return tuple(caps)


def _current_tie_bits(mod, env) -> Tuple[int, ...]:
    return tuple(int(bool(env.net.line.at[lid, "in_service"])) for lid in mod.TIE_LINE_INDICES)


# ============================================================================

class RollingOptimizer:
    """Causal one-step optimization on the exact AC simulator."""
    name = "rolling_optimizer"

    def __init__(self, mod):
        self.mod = mod
        self.decision_times: List[float] = []

    def on_episode_start(self, env):
        self.env = env
        self.ev = _StageEvaluator(self.mod, env)

    def select_action(self, obs):
        t0 = time.perf_counter()
        mod, env = self.mod, self.env
        tie_ids = mod.TIE_LINE_INDICES
        failed = frozenset(env._failed_line_ids)
        bits0 = _current_tie_bits(mod, env)
        caps = _emes_caps(env)
        best = None
        for a in range(2 * len(tie_ids)):
            bits = _apply_dso(bits0, a, failed, tie_ids)
            for lvl in DG_LEVELS_CONNECTED:
                r, _, dg, emes = self.ev.evaluate(bits, failed, lvl, caps)
                if best is None or r > best[0] + 1e-12:
                    best = (r, a, dg, emes)
        self.decision_times.append(time.perf_counter() - t0)
        _, a, dg, emes = best
        return {"dso": np.array([a], dtype=np.float32), "dg": dg.copy(), "emes": emes.copy()}


class HindsightOracle:
    """Exact dynamic programming over the 32 topologies with the failure
    sequence of the episode known in advance."""
    name = "hindsight_oracle"

    def __init__(self, mod):
        self.mod = mod
        self.plan_times: List[float] = []

    def on_episode_start(self, env):
        t0 = time.perf_counter()
        mod = self.mod
        tie_ids = mod.TIE_LINE_INDICES
        T = env.episode_length
        # 1) pre-simulate the failures (independent of the actions) on a copy
        sim = copy.deepcopy(env)
        noop = {"dso": np.array([0.0], np.float32), "dg": np.zeros(2 * len(mod.DG_BUSES), np.float32),
                "emes": np.zeros(2 * len(mod.EMES_BUSES) + 1, np.float32)}
        failed_seq: List[FrozenSet[int]] = []
        for _ in range(T):
            sim.step(noop)
            failed_seq.append(frozenset(sim._failed_line_ids))
        failed_before = [frozenset(env._failed_line_ids)] + failed_seq[:-1]
        # 2) backward DP
        ev = _StageEvaluator(mod, env)
        states = list(itertools.product((0, 1), repeat=len(tie_ids)))
        n_act = 2 * len(tie_ids)
        V = {s: 0.0 for s in states}
        policy: List[Dict] = [None] * T
        for t in reversed(range(T)):
            V_new, pol_t = {}, {}
            for s in states:
                best = None
                for a in range(n_act):
                    s_act = _apply_dso(s, a, failed_before[t], tie_ids)
                    s_post = _post_failure(s_act, failed_seq[t], tie_ids)
                    stage = max((ev.evaluate(s_post, failed_seq[t], lvl)[0], lvl) for lvl in DG_LEVELS_CONNECTED)
                    val = stage[0] + V[s_post]
                    if best is None or val > best[0] + 1e-12:
                        best = (val, a, stage[1], s_post)
                V_new[s], pol_t[s] = best[0], best
            V, policy[t] = V_new, pol_t
        self.policy, self.failed_seq, self.ev, self.t, self.env = policy, failed_seq, ev, 0, env
        self.state = _current_tie_bits(mod, env)
        self.expected_return = V[self.state]
        self.plan_times.append(time.perf_counter() - t0)

    def select_action(self, obs):
        _, a, lvl, s_post = self.policy[self.t][self.state]
        # DG from the plan (DP without EMES); EMES cover the remaining island deficit,
        # limited by the actual SoC (the DP does not carry the SoC in its state).
        _, _, dg, _ = self.ev.evaluate(s_post, self.failed_seq[self.t], lvl)
        _, _, dg_e, emes = self.ev.evaluate(s_post, self.failed_seq[self.t], lvl, _emes_caps(self.env))
        assert np.allclose(dg, dg_e)
        self.state, self.t = s_post, self.t + 1
        return {"dso": np.array([a], dtype=np.float32), "dg": dg.copy(), "emes": emes.copy()}
