"""The (feature, block) moment rows that the hub summariser reads (paper/LOCAL_HUB_ENCODER_SPEC.md, section 4)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.local_encoder.graph import GraphView, edge_chunks, edges_at, feature_degree, ranges
from src.local_encoder.local_graph import group_moments, hub_mask
from src.local_encoder.passes import log, over_nodes

OTHER = -1      # block of the row that merges a feature's smaller blocks
R_MAX = 4096


@dataclass
class BlockRows:
    """CSR over entities (sorted by id); rows sorted by (entity, feature, block), moments raw as in group_moments."""
    entity: np.ndarray     # [Q]
    ptr: np.ndarray        # [Q + 1]
    feat: np.ndarray       # [R]
    block: np.ndarray      # [R]
    moments: np.ndarray    # [R, 6]

    def save(self, path):
        np.savez(path, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(path) as f:
            return cls(**f)

    def select(self, entities):
        """The rows of the given entities as (position in entities, feature, block, moments)."""
        at = np.searchsorted(self.entity, entities)
        if (at == len(self.entity)).any() or (self.entity[at] != entities).any():
            raise KeyError("entities without stored rows: was the file built for a larger hub threshold?")
        idx, pos = ranges(self.ptr[at], self.ptr[at + 1] - self.ptr[at])
        return pos, self.feat[idx], self.block[idx], self.moments[idx]


def block_rows(g: GraphView, entities, block, r_max=R_MAX, chunk_edges=20_000_000):
    """The rows of the given entities: the r_max largest by count, the rest merged per feature into an OTHER row."""
    entities = np.unique(entities)
    n_blocks = int(np.max(block)) + 1
    counts = np.zeros(len(entities), dtype=np.int64)
    parts = [(np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros((0, 6), np.float32))]
    for a, b in edge_chunks(g.deg[entities], chunk_edges):
        pos, f, v = edges_at(g, entities[a:b])
        drev = feature_degree(g, v, g.reverse(f))
        group = pos * g.n_features + f
        order = np.argsort(group * n_blocks + block[v], kind="stable")
        group, v_block = group[order], block[v[order]]
        first, _, moments = group_moments(group, v_block, drev[order], g.deg[v[order]])
        owner, feat, row_block, moments = _cap(*np.divmod(group[first], g.n_features), v_block[first], moments, r_max)
        counts[a:b] = np.bincount(owner, minlength=b - a)
        parts.append((feat.astype(np.int32), row_block.astype(np.int32), moments.astype(np.float32)))
    feat, row_block, moments = (np.concatenate(column) for column in zip(*parts))
    return BlockRows(entities, np.concatenate([[0], np.cumsum(counts)]), feat, row_block, moments)


def hub_rows(g: GraphView, D, block, r_max=R_MAX):
    """The rows of all hubs at threshold D; they also serve every larger threshold."""
    return block_rows(g, np.flatnonzero(hub_mask(g, D)), block, r_max)


def _hub_rows(g, hubs, block, r_max, _, a, b):
    rows = block_rows(g, hubs[a:b], block, r_max)
    return np.diff(rows.ptr), rows.feat, rows.block, rows.moments


def write_hub_rows(g: GraphView, D, block, path, workers, r_max=R_MAX, **chunk):
    """hub_rows, computed in parallel and saved."""
    hubs = np.flatnonzero(hub_mask(g, D))
    parts = sorted(over_nodes(_hub_rows, (g, hubs, block, r_max), g.deg[hubs], workers, **chunk), key=lambda p: p[0])
    empty = np.zeros(0, np.int64), np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros((0, 6), np.float32)
    counts, *columns = (np.concatenate(c) for c in zip(empty, *(part for _, part in parts)))
    rows = BlockRows(hubs, np.concatenate([[0], np.cumsum(counts)]), *columns)
    rows.save(path)
    log(f"{len(hubs):,} hubs at D = {D}, {len(rows.feat):,} rows")
    return rows


def _cap(owner, feat, block, moments, r_max):
    order = np.lexsort((-moments[:, 0], owner))
    rank = np.empty(len(owner), dtype=np.int64)
    rank[order] = np.arange(len(owner)) - np.searchsorted(owner, owner)
    keep = rank < r_max
    if keep.all():
        return owner, feat, block, moments
    rest_owner, rest_feat, rest = owner[~keep], feat[~keep], moments[~keep]
    first = np.flatnonzero(np.r_[True, (np.diff(rest_owner) != 0) | (np.diff(rest_feat) != 0)])
    merged = np.concatenate([np.add.reduceat(rest[:, :4], first), np.maximum.reduceat(rest[:, 4:], first)], axis=1)
    owner = np.concatenate([owner[keep], rest_owner[first]])
    feat = np.concatenate([feat[keep], rest_feat[first]])
    block = np.concatenate([block[keep], np.full(len(first), OTHER)])
    moments = np.concatenate([moments[keep], merged])
    order = np.lexsort((block, feat, owner))
    return owner[order], feat[order], block[order], moments[order]
