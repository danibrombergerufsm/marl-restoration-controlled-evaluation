"""
envs/ieee69bus_env.py
======================
IEEE 69-bus data and network constructor for the zero-shot transfer tests.

Approach: instead of duplicating `SimulatedEnvironment`/`MAPPOAgentWrapper`
(defined in mappo_core.py), this module provides the data, a compatible
network constructor, and `apply_ieee69_monkeypatch(mod)`, which reassigns the
topology globals of the loaded core module (`NUM_BUSES`, `NUM_LINES`,
`EDGE_INDEX`, `TIE_LINE_INDICES`, `DG_BUSES`, `EMES_BUSES`) and replaces
`SimulatedEnvironment._create_ieee33_network` with the 69-bus constructor.
This works because none of these names is used as a default argument value in
mappo_core.py (which would bind it at definition time); all are referenced
inside function or method bodies and resolved at each call. The 69-bus
environment therefore reuses the same energization search, reward,
observation, and action logic as the 33-bus environment, without duplicated
code ("same code, different data").

Data provenance:
    - Radial topology (69 buses, 68 lines) and loads: MATPOWER `case69.m`
      (https://github.com/MATPOWER/matpower/blob/master/data/case69.m),
      cross-checked against
      https://github.com/xiaoniumang/pandapower/blob/master/ieee69bus.txt
      (the values agree; small rounding differences between republished
      versions of this test case are known). Origin: Baran & Wu, "Optimal
      Capacitor Placement on Radial Distribution Systems," IEEE Trans.
      Power Delivery, vol. 4, no. 1, pp. 725-734, Jan. 1989. 12.66 kV,
      total load 3.80 MW / 2.69 MVAr.
    - 5 tie-lines (normally open switches, not included in case69.m, which
      is a pure power-flow file): (11,43), (13,21), (15,46), (50,59), (27,65),
      the configuration commonly used in reconfiguration studies of this
      feeder.
    - Tie-line impedance: not available in the sources. r = x = 2.0 ohm is
      used, the value of the tie-lines of `pandapower.networks.case33bw()`
      (lines 32-34: `case33bw().line.loc[[32, 33, 34]]` = 2.0/2.0 ohm).
    - Thermal limits (`max_i_ka`): the sources do not provide usable values
      (as in `case33bw()`, whose native `max_i_ka` is 99999). 0.4 kA is used
      for all lines, the value applied to case33bw() in
      `_create_ieee33_network` (mappo_core.py).
    - Bus numbering: the source data are 1-indexed (bus 1 = slack); pandapower
      buses are 0-indexed, so every bus number below is converted with `-1`
      when the network is built.

DG/EMES placement (a modelling choice; unlike the tie-lines, there is no
standard placement in the literature): DG at buses 61, 50, 21 (largest load of
each distinct lateral; bus 61 has the largest load of the system, 1244 kW);
EMES at buses 27, 65, 46 (lateral ends, the role used on the 33-bus feeder).
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

# ============================================================================
# Verified IEEE 69-bus data (original 1-indexed numbering)
# ============================================================================

# (bus, Pd_kW, Qd_kVAr) - bus 1 = slack (no load)
BUS_LOADS_1INDEXED: List[Tuple[int, float, float]] = [
    (1, 0, 0), (2, 0, 0), (3, 0, 0), (4, 0, 0), (5, 0, 0),
    (6, 2.6, 2.2), (7, 40.4, 30), (8, 75, 54), (9, 30, 22), (10, 28, 19),
    (11, 145, 104), (12, 145, 104), (13, 8, 5.5), (14, 8, 5.5), (15, 0, 0),
    (16, 45.5, 30), (17, 60, 35), (18, 60, 35), (19, 0, 0), (20, 1, 0.6),
    (21, 114, 81), (22, 5.3, 3.5), (23, 0, 0), (24, 28, 20), (25, 0, 0),
    (26, 14, 10), (27, 14, 10), (28, 26, 18.6), (29, 26, 18.6), (30, 0, 0),
    (31, 0, 0), (32, 0, 0), (33, 14, 10), (34, 19.5, 14), (35, 6, 4),
    (36, 26, 18.6), (37, 26, 18.6), (38, 0, 0), (39, 24, 17), (40, 24, 17),
    (41, 1.2, 1), (42, 0, 0), (43, 6, 4.3), (44, 0, 0), (45, 39.2, 26.3),
    (46, 39.2, 26.3), (47, 0, 0), (48, 79, 56.4), (49, 384.7, 274.5),
    (50, 384.7, 274.5), (51, 40.5, 28.3), (52, 3.6, 2.7), (53, 4.3, 3.5),
    (54, 26.4, 19), (55, 24, 17.2), (56, 0, 0), (57, 0, 0), (58, 0, 0),
    (59, 100, 72), (60, 0, 0), (61, 1244, 888), (62, 32, 23), (63, 0, 0),
    (64, 227, 162), (65, 59, 42), (66, 18, 13), (67, 18, 13), (68, 28, 20),
    (69, 28, 20),
]

# (fbus, tbus, r_ohm, x_ohm) - 68 radial branches, MATPOWER case69.m
BRANCHES_1INDEXED: List[Tuple[int, int, float, float]] = [
    (1, 2, 0.0005, 0.0012), (2, 3, 0.0005, 0.0012), (3, 4, 0.0015, 0.0036),
    (4, 5, 0.0251, 0.0294), (5, 6, 0.366, 0.1864), (6, 7, 0.381, 0.1941),
    (7, 8, 0.0922, 0.047), (8, 9, 0.0493, 0.0251), (9, 10, 0.819, 0.2707),
    (10, 11, 0.1872, 0.0619), (11, 12, 0.7114, 0.2351), (12, 13, 1.03, 0.34),
    (13, 14, 1.044, 0.34), (14, 15, 1.058, 0.3496), (15, 16, 0.1966, 0.065),
    (16, 17, 0.3744, 0.1238), (17, 18, 0.0047, 0.0016), (18, 19, 0.3276, 0.1083),
    (19, 20, 0.2106, 0.069), (20, 21, 0.3416, 0.1129), (21, 22, 0.014, 0.0046),
    (22, 23, 0.1591, 0.0526), (23, 24, 0.3463, 0.1145), (24, 25, 0.7488, 0.2475),
    (25, 26, 0.3089, 0.1021), (26, 27, 0.1732, 0.0572), (3, 28, 0.0044, 0.0108),
    (28, 29, 0.064, 0.1565), (29, 30, 0.3978, 0.1315), (30, 31, 0.0702, 0.0232),
    (31, 32, 0.351, 0.116), (32, 33, 0.839, 0.2816), (33, 34, 1.708, 0.5646),
    (34, 35, 1.474, 0.4873), (3, 36, 0.0044, 0.0108), (36, 37, 0.064, 0.1565),
    (37, 38, 0.1053, 0.123), (38, 39, 0.0304, 0.0355), (39, 40, 0.0018, 0.0021),
    (40, 41, 0.7283, 0.8509), (41, 42, 0.31, 0.3623), (42, 43, 0.041, 0.0478),
    (43, 44, 0.0092, 0.0116), (44, 45, 0.1089, 0.1373), (45, 46, 0.0009, 0.0012),
    (4, 47, 0.0034, 0.0084), (47, 48, 0.0851, 0.2083), (48, 49, 0.2898, 0.7091),
    (49, 50, 0.0822, 0.2011), (8, 51, 0.0928, 0.0473), (51, 52, 0.3319, 0.114),
    (9, 53, 0.174, 0.0886), (53, 54, 0.203, 0.1034), (54, 55, 0.2842, 0.1447),
    (55, 56, 0.2813, 0.1433), (56, 57, 1.59, 0.5337), (57, 58, 0.7837, 0.263),
    (58, 59, 0.3042, 0.1006), (59, 60, 0.3861, 0.1172), (60, 61, 0.5075, 0.2585),
    (61, 62, 0.0974, 0.0496), (62, 63, 0.145, 0.0738), (63, 64, 0.7105, 0.3619),
    (64, 65, 1.041, 0.5302), (11, 66, 0.2012, 0.0611), (66, 67, 0.0047, 0.0014),
    (12, 68, 0.7394, 0.2444), (68, 69, 0.0047, 0.0016),
]

# 5 tie-lines (normally open switches) - impedance: same convention as
# case33bw() (r = x = 2.0 ohm, see the module docstring)
TIE_LINES_1INDEXED: List[Tuple[int, int]] = [(11, 43), (13, 21), (15, 46), (50, 59), (27, 65)]
TIE_LINE_R_X_OHM = 2.0

DG_BUSES_1INDEXED: List[int] = [61, 50, 21]
EMES_BUSES_1INDEXED: List[int] = [27, 65, 46]

MAX_I_KA = 0.4  # same value applied to case33bw() in _create_ieee33_network (mappo_core.py)
VN_KV = 12.66   # same base as case33bw()

# ============================================================================
# Derived constants (0-indexed, ready for pandapower/torch)
# ============================================================================

NUM_BUSES_69 = len(BUS_LOADS_1INDEXED)
assert NUM_BUSES_69 == 69

NUM_RADIAL_LINES_69 = len(BRANCHES_1INDEXED)
assert NUM_RADIAL_LINES_69 == 68

NUM_LINES_69 = NUM_RADIAL_LINES_69 + len(TIE_LINES_1INDEXED)
assert NUM_LINES_69 == 73

DG_BUSES_69: List[int] = [b - 1 for b in DG_BUSES_1INDEXED]
EMES_BUSES_69: List[int] = [b - 1 for b in EMES_BUSES_1INDEXED]

# Line indices of the tie-lines in the final pandapower network: the 68
# radial lines are created first (indices 0-67), the 5 tie-lines next
# (indices 68-72), in the order of `build_ieee69_network` below.
TIE_LINE_INDICES_69: List[int] = list(range(NUM_RADIAL_LINES_69, NUM_LINES_69))


def _build_edge_index_69():
    """Mirrors the construction of EDGE_INDEX in mappo_core.py (edges duplicated
    in both directions, in the order of `_ref_net.line.iterrows()`)."""
    import torch

    edge_list = []
    for fbus, tbus, _r, _x in BRANCHES_1INDEXED:
        u, v = fbus - 1, tbus - 1
        edge_list.append([u, v])
        edge_list.append([v, u])
    for fbus, tbus in TIE_LINES_1INDEXED:
        u, v = fbus - 1, tbus - 1
        edge_list.append([u, v])
        edge_list.append([v, u])
    return torch.tensor(edge_list, dtype=torch.long).t().contiguous()


EDGE_INDEX_69 = _build_edge_index_69()


# ============================================================================
# Network constructor - same signature as `_create_ieee33_network(self)`
# (mappo_core.py), so that it can be assigned directly as a method of
# `SimulatedEnvironment`.
# ============================================================================

def build_ieee69_network(self) -> Any:
    """Builds the IEEE 69-bus network with DG/EMES units (sgen). Same
    structure as `_create_ieee33_network` (mappo_core.py): buses + radial
    lines (in_service=True) + tie-lines (in_service=False) + ext_grid at the
    slack bus (not `gen`, so that `_check_power_balance` accounts for it
    correctly) + loads + DG/EMES sgens."""
    import pandapower as pp

    net = pp.create_empty_network()
    for _ in range(NUM_BUSES_69):
        pp.create_bus(net, vn_kv=VN_KV)
    pp.create_ext_grid(net, bus=0, vm_pu=1.0)

    for fbus, tbus, r, x in BRANCHES_1INDEXED:
        pp.create_line_from_parameters(
            net, from_bus=fbus - 1, to_bus=tbus - 1, length_km=1.0,
            r_ohm_per_km=r, x_ohm_per_km=x, c_nf_per_km=0.0,
            max_i_ka=MAX_I_KA, in_service=True,
        )
    for fbus, tbus in TIE_LINES_1INDEXED:
        pp.create_line_from_parameters(
            net, from_bus=fbus - 1, to_bus=tbus - 1, length_km=1.0,
            r_ohm_per_km=TIE_LINE_R_X_OHM, x_ohm_per_km=TIE_LINE_R_X_OHM, c_nf_per_km=0.0,
            max_i_ka=MAX_I_KA, in_service=False,
        )
    assert len(net.line) == NUM_LINES_69

    for bus_1idx, p_kw, q_kvar in BUS_LOADS_1INDEXED:
        if p_kw == 0 and q_kvar == 0:
            continue
        pp.create_load(net, bus=bus_1idx - 1, p_mw=p_kw / 1000.0, q_mvar=q_kvar / 1000.0)

    for bus in DG_BUSES_69:
        pp.create_sgen(net, bus=bus, p_mw=0.0, q_mvar=0.0, name=f"DG_{bus}",
                        max_p_mw=0.5, min_p_mw=0.0)
    for bus in EMES_BUSES_69:
        pp.create_sgen(net, bus=bus, p_mw=0.0, q_mvar=0.0, name=f"EMES_{bus}",
                        max_p_mw=0.3, min_p_mw=-0.3)

    self.dg_sgen_indices = list(net.sgen.index[:len(DG_BUSES_69)])
    self.emes_sgen_indices = list(net.sgen.index[len(DG_BUSES_69):len(DG_BUSES_69) + len(EMES_BUSES_69)])

    return net


# ============================================================================
# Monkeypatch - applies the 69-bus globals and data to a core module
# already loaded from mappo_core.py.
# ============================================================================

def apply_ieee69_monkeypatch(mod) -> None:
    """Reassigns the topology globals of the loaded module (originally
    derived from case33bw()) to the IEEE 69-bus feeder and replaces the
    network constructor of SimulatedEnvironment. After this call,
    `mod.SimulatedEnvironment`, `mod.MAPPOAgentWrapper`,
    `mod.GreedyReconfigurationBaseline`, `mod.agent_factory`,
    `mod.env_factory` and `mod.ExperimentManager` all operate on the
    69-bus feeder (same code, new data). Do NOT call it on a module that
    will still be used for 33-bus experiments (the globals are module-level
    and affect every instance created afterwards)."""
    mod.NUM_BUSES = NUM_BUSES_69
    mod.NUM_LINES = NUM_LINES_69
    mod.EDGE_INDEX = EDGE_INDEX_69
    mod.TIE_LINE_INDICES = TIE_LINE_INDICES_69
    mod.DG_BUSES = DG_BUSES_69
    mod.EMES_BUSES = EMES_BUSES_69
    mod.SimulatedEnvironment._create_ieee33_network = build_ieee69_network
