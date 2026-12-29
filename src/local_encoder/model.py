"""Local GNN, hub summariser and entity heads (paper/LOCAL_HUB_ENCODER_SPEC.md, sections 3-5).

No input marks the centre or the distance to it, so a centre's output on its local graph equals the output of the
same two layers on the whole graph with the hubs' layer-1 states fixed to their summaries.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from src.local_encoder.hub_rows import OTHER
from src.local_encoder.codes import ResidualVQ
from src.local_encoder.entities import EntityInputs
from src.local_encoder.inputs import LocalInputs
from src.quotient_encoder.model import (MAX_TRIPLES, EntityReadIn, QuotientEncoder, ScatterMax, _block, _mlp,
                                        log_sum, owner_chunks, sum_max)

MOMENTS = 6


class HubSummariser(nn.Module):
    """s(h): EntityReadIn over the hub's (feature, block) rows, with a learned state for the OTHER block.
    The rows are sorted by hub. Batches of more than MAX_ROWS rows are read in chunks of whole hubs, in training
    recomputed in the backward pass, which takes about twice as long: WatDiv's batches have about 5M rows (20 GB)."""

    MAX_ROWS = 2_000_000        # about 8 GB of GPU memory in training
    ROW_CHUNK = 500_000         # about 2 GB

    def __init__(self, hidden):
        super().__init__()
        self.read_in = EntityReadIn(hidden)
        self.other_block = nn.Parameter(0.02 * torch.randn(1, hidden))

    def forward(self, own_block, row_to, row_feat, row_block, row_mom, H_S, H_R):
        blocks = torch.cat([H_S, self.other_block])
        row_block = torch.where(row_block == OTHER, len(H_S), row_block)
        rows = row_to, row_feat, row_block, row_mom
        if len(row_to) <= self.MAX_ROWS:
            return self.read_in(len(own_block), *rows, own_block, blocks, H_R, len(H_R))
        parts = []
        for hubs, chunk in owner_chunks(row_to, len(own_block), self.ROW_CHUNK):
            to, *values = (column[chunk] for column in rows)
            args = hubs.stop - hubs.start, to - hubs.start, *values, own_block[hubs], blocks, H_R, len(H_R)
            if self.training and torch.is_grad_enabled():
                parts.append(checkpoint(self.read_in, *args, use_reentrant=False))
            else:
                parts.append(self.read_in(*args))
        return torch.cat(parts)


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
    """z(e) of the centres, from their local graphs and the quotient embeddings H_S (blocks) and H_R (predicates),
    followed by z(h) of the hubs x.hub, a linear head on their summaries."""

    def __init__(self, n_features, hidden=128, hashed_id_dim=0):
        super().__init__()
        self.hashed_id_dim = hashed_id_dim
        self.summariser = HubSummariser(hidden)
        self.node_in = _block(hidden + 1 + hashed_id_dim, hidden)
        self.layer1 = RelationalLayer(hidden, n_features)
        self.layer2 = RelationalLayer(hidden)
        self.hub_head = nn.Linear(hidden, hidden)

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
        z = self.layer2(h1.index_select(0, x.centre), states.index_select(0, x.centre_edge_from), x.centre_edge_to,
                        x.edge_feat[x.centre_edge], x.edge_x[x.centre_edge], H_R)
        return torch.cat([z, self.hub_head(summaries.index_select(0, x.hub))])


class LiteralHead(nn.Module):
    """z(l) of a literal, pooled over its subjects' [z(s), H_R[p]]. Weights rescale the sum of sampled subjects."""

    def __init__(self, hidden):
        super().__init__()
        self.message = _mlp(2 * hidden, hidden)
        self.out = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.LayerNorm(hidden))

    def forward(self, n_literals, to, z_subject, relation, weight):
        m = self.message(torch.cat([z_subject, relation], 1))
        return self.out(torch.cat([log_sum(m * weight[:, None], to, n_literals),
                                   ScatterMax.apply(m, to, n_literals)], 1))


class LocalHubEncoder(QuotientEncoder):
    """Quotient GNN + local graphs. Batches need entity_inputs (entities.LocalGraphCollate).

    codes = {M_train, M_eval, commitment} replaces z by its code: M bytes per entity, drawn per training batch from
    the list M_train, where None means unquantised; literals get one code of literal_codewords entries."""

    def __init__(self, index_directory, hidden=128, layers=3, super_feature_moments=True, checkpoint=False,
                 codes=None, max_triples=MAX_TRIPLES):
        super().__init__(index_directory, hidden, layers, super_feature_moments, checkpoint, max_triples)
        self.local = LocalEncoder(self.n_features, hidden)
        self.literal_head = LiteralHead(hidden)
        self.codes = None
        if codes is not None:
            self.M_train, self.M_eval, self.commitment = codes["M_train"], codes["M_eval"], codes["commitment"]
            sizes = [M for M in [*self.M_train, self.M_eval] if M is not None]
            if min(sizes, default=0) < 1:
                raise ValueError("codes need at least one M >= 1 in M_train or M_eval")
            self.codes = ResidualVQ(hidden, max(sizes))
            self.literal_codes = ResidualVQ(hidden, 1, codes.get("literal_codewords", 65536))

    def batch_rows(self, batch, entity_ids):
        x = batch.entity_inputs
        if not torch.equal(x.entity, entity_ids):
            raise ValueError("entity_inputs were built for other entities than the batch's constants")
        return x.moment_to, x.moment_feat, None, x.moment

    def encode_batch(self, batch, entity_ids, H_S, H_R, rows):
        return self.encode_inputs(batch.entity_inputs, H_S, H_R)

    def encode_inputs(self, x: EntityInputs, H_S, H_R):
        z = self.local(x.local, H_S, H_R)
        z, literals = self.quantise_and_pool(z, int((x.state >= len(z)).sum()), x.subject_to, x.subject,
                                             x.subject_pred, x.subject_weight, H_R)
        return torch.cat([z, literals]).index_select(0, x.state)

    def quantise_and_pool(self, z, n_literals, to, subject, predicate, weight, H_R):
        """The states z after quantisation, and the literals pooled over their subjects among them."""
        M = None
        if self.codes is not None:
            M = self.M_train[int(torch.randint(len(self.M_train), (1,)))] if self.training else self.M_eval
            z, loss = self.codes(z, M)
        literals = self.literal_head(n_literals, to, z.index_select(0, subject), H_R.index_select(0, predicate), weight)
        if self.codes is not None:
            literals, literal_loss = self.literal_codes(literals, None if M is None else 1)
            self.aux_loss = self.commitment * (loss + literal_loss)
        return z, literals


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
