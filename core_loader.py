"""
core_loader.py
==============
Loads ``mappo_core.py`` into a fresh, isolated module.

``mappo_core.py`` holds the simulator, the MAPPO-GNN-PIRL architecture, and the
original greedy heuristic. It was extracted verbatim from the development
notebook (cells 3-39, concatenated in order, keeping a single
``from __future__ import annotations``). The patches in ``envs/`` modify
module-level globals and classes in place, so every experiment process
loads its own copy instead of importing a shared one.
"""
from __future__ import annotations

import os
import sys
import types

CORE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mappo_core.py")


def load_core_module(name: str = "mappo_core_instance") -> types.ModuleType:
    """Execute mappo_core.py in a new module registered as ``name``."""
    with open(CORE_PATH, "r", encoding="utf-8") as f:
        source = f.read()
    mod = types.ModuleType(name)
    sys.modules[name] = mod
    mod.__file__ = CORE_PATH
    exec(compile(source, CORE_PATH, "exec"), mod.__dict__)
    return mod
