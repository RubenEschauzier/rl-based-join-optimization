"""Ablation without a graph encoder (EVALUATION_PLAN E3): the decoder keeps every exact statistic (constant-predicate
moments, predicate pairs), but no GNN runs. Every constant gets the same learned vector, every predicate its own."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch_geometric.data import Batch

from src.local_encoder.graph import GraphView
from src.local_encoder.hub_rows import BlockRows
from src.local_encoder.inputs import TensorFields, index, log1p
from src.local_encoder.local_graph import entity_moments
from src.quotient_encoder.model import QuotientEncoder


@dataclass
class EntityMoments(TensorFields):
    """The moment fields of entities.EntityInputs."""
    entity: torch.Tensor          # [n] distinct entity ids, sorted
    moment_to: torch.Tensor       # [M] position in entity
    moment_feat: torch.Tensor     # [M]
    moment: torch.Tensor          # [M, 6] log1p; a hub has one row per (feature, block)


class MomentsCollate:
    """Batches query graphs and adds the EntityMoments of their constants, for training and validation."""

    def __init__(self, g: GraphView, hubs: BlockRows, D):
        self.g, self.hubs, self.D = g, hubs, D

    def __call__(self, examples):
        batch = Batch.from_data_list(examples)
        ids = batch.node_entity_id.numpy()
        entities = np.unique(ids[ids >= 0])
        is_hub = self.g.deg[entities] > self.D
        light, light_feat, light_moments = entity_moments(self.g, entities[~is_hub])
        hub_pos, hub_feat, _, hub_moments = self.hubs.select(entities[is_hub])
        batch.entity_inputs = EntityMoments(
            entity=index(entities),
            moment_to=index(np.concatenate([np.searchsorted(entities, light), np.flatnonzero(is_hub)[hub_pos]])),
            moment_feat=index(np.concatenate([light_feat, hub_feat])),
            moment=log1p(np.concatenate([light_moments, hub_moments])))
        return batch


class StatisticsOnlyEncoder(QuotientEncoder):
    def __init__(self, index_directory, hidden=128):
        super().__init__(index_directory, hidden)
        del self.gnn
        self.predicate = nn.Embedding(self.n_predicates, hidden)
        self.constant = nn.Parameter(torch.randn(1, hidden))

    def encode_quotient(self):
        return None, self.predicate.weight

    def batch_rows(self, batch, entity_ids):
        x = batch.entity_inputs
        if not torch.equal(x.entity, entity_ids):
            raise ValueError("entity_inputs were built for other entities than the batch's constants")
        return x.moment_to, x.moment_feat, None, x.moment

    def encode_batch(self, batch, entity_ids, H_S, H_R, rows):
        return self.constant.expand(len(entity_ids), -1)
