"""
envs/placements.py
===================
Alternative DG/EMES placements for the test of robustness to the location
of the resources. The rules were fixed on 2026-10-12, before any
evaluation, and are applied without retraining to the models trained on the
reference placement.

    base      placement of the paper: DG at buses 18, 22, 33; EMES at 11, 26, 31
              (numbering 1..33)
    midpath   each unit is moved to the bus halfway along the electrical path
              between the substation and its original position
    swapped   DG and EMES swap positions
    random    3 DG + 3 EMES drawn without replacement among buses 2..33,
              seed 2027

Internal indices are 0-based (bus 1 = index 0).
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

BASE_DG = [17, 21, 32]
BASE_EMES = [10, 25, 30]


def _path_from_root(mod, bus: int) -> List[int]:
    ei = mod.EDGE_INDEX.numpy()
    tie = set(mod.TIE_LINE_INDICES)
    adj: Dict[int, List[int]] = {}
    for lid in range(mod.NUM_LINES):
        if lid in tie:
            continue
        u, v = int(ei[0, 2 * lid]), int(ei[1, 2 * lid])
        adj.setdefault(u, []).append(v); adj.setdefault(v, []).append(u)
    parent = {0: None}; stack = [0]
    while stack:
        a = stack.pop()
        for b in adj.get(a, []):
            if b not in parent:
                parent[b] = a; stack.append(b)
    path = [bus]
    while parent[path[-1]] is not None:
        path.append(parent[path[-1]])
    return path[::-1]


def placement(mod, name: str) -> Tuple[List[int], List[int]]:
    if name == "base":
        return list(BASE_DG), list(BASE_EMES)
    if name == "swapped":
        return list(BASE_EMES), list(BASE_DG)
    if name == "midpath":
        def mid(b):
            p = _path_from_root(mod, b)
            return p[len(p) // 2]
        dg = [mid(b) for b in BASE_DG]
        emes = [mid(b) for b in BASE_EMES]
        return dg, emes
    if name == "random":
        rng = np.random.default_rng(2027)
        pick = rng.choice(np.arange(1, mod.NUM_BUSES), size=6, replace=False)
        return sorted(int(b) for b in pick[:3]), sorted(int(b) for b in pick[3:])
    raise ValueError(f"unknown placement: {name}")


def apply_placement(mod, name: str) -> Tuple[List[int], List[int]]:
    dg, emes = placement(mod, name)
    if len(set(dg) | set(emes)) != len(dg) + len(emes):
        raise ValueError(f"{name}: DG and EMES at the same bus ({dg}, {emes})")
    mod.DG_BUSES, mod.EMES_BUSES = dg, emes
    return dg, emes
