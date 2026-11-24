"""
tests/test_gnn_batch_consistency.py
===================================
The graph encoder must give the same embedding for a graph whether it is processed
alone (rollout and evaluation) or inside a mini-batch of graphs (PPO update).
Before the fix, the graph LayerNorm was called without the batch vector and
normalized over all nodes of all graphs of the mini-batch.

Run: MAPPO_OBS_FAILURES=1 python3 tests/test_gnn_batch_consistency.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch  # noqa: E402
from torch_geometric.data import Batch, Data  # noqa: E402

from core_loader import load_core_module  # noqa: E402


def main() -> int:
    mod = load_core_module("mappo_core_gnn_batch_test")
    torch.manual_seed(0)
    cfg = mod.GraphConfig()
    enc = mod.GraphEncoder(cfg).eval()
    ei = torch.tensor(mod.EDGE_INDEX, dtype=torch.long) if hasattr(mod, "EDGE_INDEX") else None
    n = mod.NUM_BUSES
    if ei is None or ei.dim() != 2:
        src = torch.arange(n - 1)
        ei = torch.cat([torch.stack([src, src + 1]), torch.stack([src + 1, src])], dim=1)
    graphs = []
    for _ in range(8):
        x = torch.randn(n, cfg.node_input_dim)
        ea = torch.randn(ei.size(1), cfg.edge_input_dim)
        graphs.append(Data(x=x, edge_index=ei, edge_attr=ea))
    with torch.no_grad():
        single = torch.cat([enc(g.x, g.edge_index, g.edge_attr)[0] for g in graphs])
        b = Batch.from_data_list(graphs)
        batched = enc(b.x, b.edge_index, b.edge_attr, b.batch)[0]
    err = float((single - batched).abs().max())
    ok = err < 1e-5
    print(f"max |single - batched| = {err:.2e}")
    print("=== 1/1 TESTS PASSED ===" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
