"""Encoder inputs for any set of entities: light ones, hubs and literals (paper/LOCAL_HUB_ENCODER_SPEC.md, section 5)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch_geometric.data import Batch

from src.local_encoder.graph import GraphView, edges_at
from src.local_encoder.hub_rows import R_MAX, BlockRows
from src.local_encoder.inputs import LocalInputs, TensorFields, index, local_inputs, log1p
from src.local_encoder.local_graph import entity_moments, extract_local_graphs


@dataclass
class EntityInputs(TensorFields):
    """States are ordered as the local graphs' centres, the hubs, then the light literals. Moments are log1p."""
    entity: torch.Tensor          # [n] distinct entity ids, sorted
    state: torch.Tensor           # [n] state of every entity
    local: LocalInputs            # light entities and subjects as centres, hubs as local.hub
    subject_to: torch.Tensor      # [S] literal index
    subject: torch.Tensor         # [S] state index
    subject_pred: torch.Tensor    # [S]
    subject_weight: torch.Tensor  # [S] number of subjects each one stands for
    moment_to: torch.Tensor       # [M] position in entity
    moment_feat: torch.Tensor     # [M]
    moment: torch.Tensor          # [M, 6] exact; a hub has one row per (feature, block)


def entity_inputs(g: GraphView, entities, D, block, hubs: BlockRows, n_max=None, max_subjects=None, r_max=R_MAX,
                  rng=None):
    """Inputs of the given entities at hub threshold D.

    n_max and max_subjects bound the training cost: the edges per local graph, and the subjects sampled per literal.
    """
    entities = np.unique(np.asarray(entities, dtype=np.int64))
    is_hub = g.deg[entities] > D
    is_literal = g.is_literal[entities] & ~is_hub
    to, feat, subject = edges_at(g, entities[is_literal])
    weight = np.ones(len(to))
    if max_subjects is not None:
        to, feat, subject, weight = _sample(to, feat, subject, max_subjects, rng)

    needed = np.union1d(entities[~is_literal], subject)
    needed_hub = g.deg[needed] > D
    centres, hub_entities = needed[~needed_hub], needed[needed_hub]
    order = np.concatenate([centres, hub_entities])
    by_id = np.argsort(order)

    def state_of(ids):
        return by_id[np.searchsorted(order, ids, sorter=by_id)]

    state = np.empty(len(entities), dtype=np.int64)
    state[~is_literal] = state_of(entities[~is_literal])
    state[is_literal] = len(order) + np.arange(is_literal.sum())

    local = local_inputs(g, extract_local_graphs(g, centres, D, n_max), block, hubs, r_max, hub_entities)
    light, light_feat, light_mom = entity_moments(g, entities[~is_hub])
    hub_pos, hub_feat, _, hub_mom = hubs.select(entities[is_hub])
    return EntityInputs(
        entity=index(entities), state=index(state), local=local,
        subject_to=index(to), subject=index(state_of(subject)), subject_pred=index(feat % g.n_predicates),
        subject_weight=torch.as_tensor(weight, dtype=torch.float32),
        moment_to=index(np.concatenate([np.searchsorted(entities, light), np.flatnonzero(is_hub)[hub_pos]])),
        moment_feat=index(np.concatenate([light_feat, hub_feat])),
        moment=log1p(np.concatenate([light_mom, hub_mom])))


def _sample(to, feat, subject, k, rng):
    """At most k random edges per literal, each weighted by the number of edges it stands for."""
    order = np.lexsort((rng.random(len(to)), to))
    rank = np.empty(len(to), dtype=np.int64)
    rank[order] = np.arange(len(to)) - np.searchsorted(to, to)
    keep = rank < k
    count = np.bincount(to)
    return to[keep], feat[keep], subject[keep], np.maximum(count[to[keep]] / k, 1.0)


class LocalGraphCollate:
    """Batches query graphs and adds the entity_inputs of their constants.

    D = (low, high) draws the hub threshold of every batch log-uniformly, from torch's (per worker) random state.
    """

    def __init__(self, g: GraphView, block, hubs: BlockRows, D, n_max=None, max_subjects=None, r_max=R_MAX):
        self.g, self.block, self.hubs, self.D = g, block, hubs, D
        self.n_max, self.max_subjects, self.r_max = n_max, max_subjects, r_max

    def __call__(self, examples):
        batch = Batch.from_data_list(examples)
        ids = batch.node_entity_id.numpy()
        rng = np.random.default_rng(int(torch.randint(2 ** 62, (1,))))
        low, high = np.log2(self.D)
        D = int(round(2 ** rng.uniform(low, high)))
        batch.entity_inputs = entity_inputs(self.g, ids[ids >= 0], D, self.block, self.hubs, self.n_max,
                                            self.max_subjects, self.r_max, rng)
        return batch
