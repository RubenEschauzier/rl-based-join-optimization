"""Tensors of a LocalGraphBatch for the model, built on the CPU (e.g. in a DataLoader worker)."""
from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
import torch

from src.local_encoder.graph import GraphView
from src.local_encoder.hub_rows import R_MAX, BlockRows, block_rows
from src.local_encoder.local_graph import CENTRE, COLLAPSED, HUB, LIGHT, LocalGraphBatch


class TensorFields:
    """Device transfer for dataclasses of tensors, nested ones included."""

    def to(self, device, non_blocking=False):
        return type(self)(**{f.name: getattr(self, f.name).to(device, non_blocking=non_blocking)
                             for f in fields(self)})


@dataclass
class LocalInputs(TensorFields):
    """Layer 1 updates the X expanded nodes. Layer 2 updates the B centres from a table of X + Q states: the layer-1
    states, then the summaries of the Q distinct unexpanded neighbours. Degrees and moments are log1p."""
    node_id: torch.Tensor         # [N]
    node_block: torch.Tensor      # [N]
    node_deg: torch.Tensor        # [N]
    node_is_hub: torch.Tensor     # [N]
    expanded: torch.Tensor        # [X] node index
    edge_to: torch.Tensor         # [E] expanded index
    edge_from: torch.Tensor       # [E] node index
    edge_feat: torch.Tensor       # [E]
    edge_x: torch.Tensor          # [E, 2] d_f(u), d_{rev f}(v)
    mom_to: torch.Tensor          # [R] expanded index
    mom_feat: torch.Tensor        # [R]
    mom: torch.Tensor             # [R, 6]
    centre: torch.Tensor          # [B] expanded index
    centre_edge: torch.Tensor     # [C] edge index
    centre_edge_to: torch.Tensor  # [C] centre index
    centre_edge_from: torch.Tensor  # [C] state index
    summary_block: torch.Tensor   # [Q] own block
    row_to: torch.Tensor          # [H] summary index
    row_feat: torch.Tensor        # [H]
    row_block: torch.Tensor       # [H]
    row_mom: torch.Tensor         # [H, 6]
    hub: torch.Tensor             # [K] summary index of the hubs to encode themselves


def index(a):
    return torch.as_tensor(np.asarray(a, dtype=np.int64))


def log1p(a):
    return torch.as_tensor(np.log1p(a, dtype=np.float64).astype(np.float32))


def local_inputs(g: GraphView, batch: LocalGraphBatch, block, hubs: BlockRows, r_max=R_MAX, hub_entities=()):
    """block: quotient block per entity; hubs: hub_rows at a threshold of at most batch.D; hub_entities: hubs to
    encode besides the centres."""
    hub_entities = np.asarray(hub_entities, dtype=np.int64)
    role, ids = batch.node_role, batch.node_id
    hub_ids, collapsed_ids = np.union1d(ids[role == HUB], hub_entities), np.unique(ids[role == COLLAPSED])
    hub_part = hubs.select(hub_ids)
    collapsed_part = block_rows(g, collapsed_ids, block, r_max).select(collapsed_ids)
    row_to = np.concatenate([hub_part[0], len(hub_ids) + collapsed_part[0]])
    row_feat, row_block, row_mom = (np.concatenate(pair) for pair in zip(hub_part[1:], collapsed_part[1:]))

    expanded = np.flatnonzero((role == CENTRE) | (role == LIGHT))
    state = np.full(len(ids), -1)
    state[expanded] = np.arange(len(expanded))
    state[role == HUB] = len(expanded) + np.searchsorted(hub_ids, ids[role == HUB])
    state[role == COLLAPSED] = len(expanded) + len(hub_ids) + np.searchsorted(collapsed_ids, ids[role == COLLAPSED])
    centre_edge = np.flatnonzero(role[batch.edge_src] == CENTRE)

    return LocalInputs(
        node_id=index(ids), node_block=index(block[ids]), node_deg=log1p(batch.node_deg),
        node_is_hub=torch.as_tensor(batch.node_deg > batch.D), expanded=index(expanded),
        edge_to=index(state[batch.edge_src]), edge_from=index(batch.edge_dst), edge_feat=index(batch.edge_feat),
        edge_x=log1p(np.stack([batch.edge_df, batch.edge_drev], axis=1)),
        mom_to=index(state[batch.mom_node]), mom_feat=index(batch.mom_feat), mom=log1p(batch.mom),
        centre=index(state[batch.centre]), centre_edge=index(centre_edge),
        centre_edge_to=index(np.searchsorted(batch.centre, batch.edge_src[centre_edge])),
        centre_edge_from=index(state[batch.edge_dst[centre_edge]]),
        summary_block=index(block[np.concatenate([hub_ids, collapsed_ids])]),
        row_to=index(row_to), row_feat=index(row_feat), row_block=index(row_block), row_mom=log1p(row_mom),
        hub=index(np.searchsorted(hub_ids, hub_entities)))
