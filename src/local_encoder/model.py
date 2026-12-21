"""Local GNN and hub summariser (paper/LOCAL_HUB_ENCODER_SPEC.md, sections 3-4).

No input marks the centre or the distance to it, so a centre's output on its local graph equals the output of the
same two layers on the whole graph with the hubs' layer-1 states fixed to their summaries.
"""
from __future__ import annotations

import torch
from torch import nn

from src.local_encoder.hub_rows import OTHER
from src.local_encoder.inputs import LocalInputs
from src.quotient_encoder.model import EntityReadIn, _block, _mlp, sum_max

MOMENTS = 6


class HubSummariser(nn.Module):
    """s(h): EntityReadIn over the hub's (feature, block) rows, with a learned state for the OTHER block."""

    def __init__(self, hidden):
        super().__init__()
        self.read_in = EntityReadIn(hidden)
        self.other_block = nn.Parameter(0.02 * torch.randn(1, hidden))

    def forward(self, own_block, row_to, row_feat, row_block, row_mom, H_S, H_R):
        blocks = torch.cat([H_S, self.other_block])
        row_block = torch.where(row_block == OTHER, len(H_S), row_block)
        return self.read_in(len(own_block), row_to, row_feat, row_block, row_mom, own_block, blocks, H_R, len(H_R))


class RelationalLayer(nn.Module):
    """Updates receivers from their edges and, given n_features, from their per-feature moments."""

    def __init__(self, hidden, n_features=None):
        super().__init__()
        self.direction = nn.Embedding(2, hidden)
        self.message = _mlp(3 * hidden + 2, hidden)
        self.has_moments = n_features is not None
        if self.has_moments:
            self.feature = nn.Embedding(n_features, hidden)
            self.moment_message = _mlp(hidden + MOMENTS, hidden)
        self.update = _block((4 if self.has_moments else 2) * hidden, hidden)

    def forward(self, h, sent, to, feat, edge_x, H_R, moments=None):
        """h: receiver states; sent: sender state per edge; moments: (receiver, feature, values) of the rows."""
        n_predicates = len(H_R)
        relation = H_R.index_select(0, feat % n_predicates)
        direction = self.direction((feat >= n_predicates).long())
        pooled = [sum_max(self.message(torch.cat([sent, relation, direction, edge_x], 1)), to, len(h))]
        if self.has_moments:
            mom_to, mom_feat, mom = moments
            pooled.append(sum_max(self.moment_message(torch.cat([self.feature(mom_feat), mom], 1)), mom_to, len(h)))
        return h + self.update(torch.cat(pooled, 1))


class LocalEncoder(nn.Module):
    """z(e) of every centre, from its local graph and the quotient embeddings H_S (blocks) and H_R (predicates)."""

    def __init__(self, n_features, hidden=128, hashed_id_dim=0):
        super().__init__()
        self.hashed_id_dim = hashed_id_dim
        self.summariser = HubSummariser(hidden)
        self.node_in = _block(hidden + 1 + hashed_id_dim, hidden)
        self.layer1 = RelationalLayer(hidden, n_features)
        self.layer2 = RelationalLayer(hidden)

    def node_states(self, node_id, block, deg, is_hub, H_S, hash_seed=0):
        x = [H_S.index_select(0, block), deg[:, None]]
        if self.hashed_id_dim:
            x.append(hashed_ids(node_id, self.hashed_id_dim, hash_seed).masked_fill(is_hub[:, None], 0))
        return self.node_in(torch.cat(x, 1))

    def forward(self, x: LocalInputs, H_S, H_R, hash_seed=0):
        h0 = self.node_states(x.node_id, x.node_block, x.node_deg, x.node_is_hub, H_S, hash_seed)
        h1 = self.layer1(h0.index_select(0, x.expanded), h0.index_select(0, x.edge_from), x.edge_to, x.edge_feat,
                         x.edge_x, H_R, (x.mom_to, x.mom_feat, x.mom))
        summaries = self.summariser(x.summary_block, x.row_to, x.row_feat, x.row_block, x.row_mom, H_S, H_R)
        states = torch.cat([h1, summaries])
        return self.layer2(h1.index_select(0, x.centre), states.index_select(0, x.centre_edge_from), x.centre_edge_to,
                           x.edge_feat[x.centre_edge], x.edge_x[x.centre_edge], H_R)


def hashed_ids(ids, k, seed):
    """[n, k] entries +-1/sqrt(k), the first k <= 64 bits of a splitmix64 hash of (id, seed)."""
    if k > 64:
        raise ValueError("hashed_ids gives at most 64 channels")
    x = _splitmix64(ids + _splitmix64(torch.as_tensor(seed, dtype=torch.int64, device=ids.device)))
    bits = (x[:, None] >> torch.arange(k, device=ids.device)) & 1
    return (2.0 * bits - 1.0) / k ** 0.5


def _splitmix64(x):
    x = x - 0x61C8864680B583EB                      # + 0x9E3779B97F4A7C15 as signed int64
    x = (x ^ _shift(x, 30)) * -0x40A7B892E31B1A47   # 0xBF58476D1CE4E5B9
    x = (x ^ _shift(x, 27)) * -0x6B2FB644ECCEEE15   # 0x94D049BB133111EB
    return x ^ _shift(x, 31)


def _shift(x, bits):
    """Logical right shift of int64."""
    return (x >> bits) & ((1 << (64 - bits)) - 1)
