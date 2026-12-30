"""Ablation without the block graph (EVALUATION_PLAN E3): constants are encoded from their local graphs alone. All
entities are in one block with a learned vector and every predicate has its own, so the quotient GNN never runs and
the hubs' rows are grouped by feature only. Their file for a large graph (encoder.local.hub_rows):

    python -m src.local_encoder.neighbourhood_only --graph GRAPH --out hub_rows.npz [--D-min 256] [--workers 4]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.local_encoder.graph import open_graph
from src.local_encoder.hub_rows import R_MAX, write_hub_rows
from src.local_encoder.model import LocalHubEncoder


class NeighbourhoodEncoder(LocalHubEncoder):
    def __init__(self, index_directory, hidden=128, codes=None):
        super().__init__(index_directory, hidden, codes=codes, max_triples=None)
        del self.gnn, self.entity_super
        for name in self._graph_keys:
            if name != "super_x":                       # ConstantTables reads the device from it
                delattr(self, name)
        self.entity_blocks = np.zeros(self.n_entities, dtype=np.int32)
        self.predicate = nn.Embedding(self.n_predicates, hidden)
        self.any_block = nn.Parameter(0.02 * torch.randn(1, hidden))

    def encode_quotient(self):
        return self.any_block, self.predicate.weight


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--D-min", type=int, default=256, help="smallest hub threshold for training")
    parser.add_argument("--r-max", type=int, default=R_MAX)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    g, out = open_graph(args.graph), Path(args.out)
    partial = out.with_name("partial_" + out.name)
    write_hub_rows(g, args.D_min, np.zeros(g.n_entities, dtype=np.int32), partial, args.workers, args.r_max)
    partial.replace(out)


if __name__ == "__main__":
    main()
