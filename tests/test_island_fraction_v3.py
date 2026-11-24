"""
tests/test_island_fraction_v3.py
================================
Tests of the island-deficit parametrization of the DER actions and of the DSO
no-operation (envs/env_v2_patch.py, envs/agents_v2.py).

Usage:
    MAPPO_OBS_FAILURES=1 python3 tests/test_island_fraction_v3.py
"""
import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from run_v2_campaign import load_patched_module

mod = load_patched_module(33)


def _env_with_island():
    env = mod.SimulatedEnvironment(seed=0, episode_length=24)
    env.reset(); env.set_scenario("NORMAL")
    # cut the line feeding the branch of the farthest DG unit, creating an island that contains it
    dg_bus = int(env.net.sgen.at[env.dg_sgen_indices[-1], "bus"])
    ls = env.net.line
    lid = int(ls.index[(ls.to_bus == dg_bus) & ls.in_service][0])
    env.net.line.at[lid, "in_service"] = False
    env._failed_line_ids.add(lid)
    return env, dg_bus


def _action(dg_level, emes_level=-1.0, mode=0.0, dso=0):
    return {"dso": np.array([dso]), "dg": np.full(6, dg_level, np.float32),
            "emes": np.concatenate([np.full(6, emes_level, np.float32), [mode]]).astype(np.float32),
            "der_param": "island_fraction"}


def test_full_fraction_serves_island_and_main_dg_is_zero():
    env, dg_bus = _env_with_island()
    env._apply_action_to_network(_action(1.0))
    comp = mod_components(env)
    p = env.net.sgen.p_mw.values
    for i, idx in enumerate(env.dg_sgen_indices):
        b = int(env.net.sgen.at[idx, "bus"])
        if comp[b] == comp[0]:
            assert p[idx] == 0.0, "a DG unit connected to the substation must not inject P"
    island = comp == comp[dg_bus]
    deficit = env.load_by_bus[island].sum()
    supplied = sum(max(p[idx], 0) for idx in list(env.dg_sgen_indices) + list(env.emes_sgen_indices)
                   if comp[int(env.net.sgen.at[idx, "bus"])] == comp[dg_bus])
    assert supplied <= deficit + 1e-9
    frac = env._compute_served_fraction()
    assert frac[island].min() > 0.0, "an island with DER at fraction 1 must be (at least partly) supplied"


def test_zero_fraction_dispatches_nothing():
    env, dg_bus = _env_with_island()
    env._apply_action_to_network(_action(-1.0))
    assert np.allclose(env.net.sgen.loc[env.dg_sgen_indices, "p_mw"].values, 0.0)


def test_absolute_mode_unchanged():
    env, _ = _env_with_island()
    a = _action(1.0); a.pop("der_param")
    env._apply_action_to_network(a)
    assert np.allclose(env.net.sgen.loc[env.dg_sgen_indices, "p_mw"].values, 0.5), "modo absoluto: P = max_p"


def test_dso_mask_blocks_loops_and_allows_reconnection():
    from envs.agents_v2 import make_agent_class
    make_agent_class(mod)                                   # registers mod.dso_action_mask
    env = mod.SimulatedEnvironment(seed=0, episode_length=24)
    env.reset(); env.set_scenario("NORMAL"); obs = env.current_obs
    m = mod.dso_action_mask(obs[0], obs[1])
    assert m[0::2].all() and not m[1::2].any(), "intact feeder: opening is always admissible; closing would create a loop"
    env.net.line.at[20, "in_service"] = False; env._failed_line_ids.add(20)
    obs = env._generate_observation()
    m = mod.dso_action_mask(obs[0], obs[1])
    assert m[1::2].any(), "with an isolated section, some tie-line must be able to reconnect it"


def test_dso_noop_exists_when_tie0_closed():
    """Reviewer comment R1.1: with tie-line 0 closed, an admissible action that keeps
    the topology must still exist (opening a tie-line that is already open)."""
    from envs.agents_v2 import make_agent_class
    make_agent_class(mod)
    env = mod.SimulatedEnvironment(seed=0, episode_length=24)
    env.reset(); env.set_scenario("NORMAL")
    ties = list(env.tie_line_indices)
    env.net.line.at[ties[0], "in_service"] = True            # tie-line 0 fechada
    obs = env._generate_observation()
    m = mod.dso_action_mask(obs[0], obs[1])
    before = [bool(env.net.line.at[l, "in_service"]) for l in ties]
    noops = []
    for a in np.where(m)[0]:
        k, close = int(a) // 2, bool(a % 2)
        after = list(before)
        if not (ties[k] in env._failed_line_ids and close):
            after[k] = close
        if after == before:
            noops.append(int(a))
    assert m[0], "opening tie-line 0 (closed) is still admissible"
    assert noops, "an admissible no-op must exist with tie-line 0 closed"
    assert all(a % 2 == 0 and a != 0 for a in noops), "no-ops: opening tie-lines already open"


def mod_components(env):
    from envs.env_v2_patch import _components, _in_service_edges
    return _components(mod.NUM_BUSES, _in_service_edges(env.net))


if __name__ == "__main__":
    import inspect
    fns = [f for n, f in sorted(globals().items()) if n.startswith("test_") and inspect.isfunction(f)]
    for f in fns:
        f(); print("ok", f.__name__)
    print(f"{len(fns)} tests ok")
