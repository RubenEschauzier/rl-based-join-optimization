"""Encoder + dual-stream TET decoder trained end to end (paper/QUOTIENT_FICE_SPEC.md, Stage 3).

forward(batch): Stage A on the whole quotient graph (once per batch), Stage B for the batch's constants,
then the decoder on the featurised query with its embedding slice (columns embed_slice of x and of
edge_attr) replaced by H_V (0 for variables and non-graph constants) and H_R (mode "replace"), or with
H_V / H_R appended (mode "concat", in which case the decoder's in_channels / edge_dim grow by `hidden`).

use_qc_edge: an edge whose subject (object) is a graph constant e adds qc_subject (qc_object) of the
exact moments of e's rows on (p, out) ((p, in)) to its predicate embedding.
use_pair_stats: every two patterns meeting at a variable k (features f1, f2 at k) initialise the decoder's
pair state at their other ends (a, b) with pred_pairs[f1, f2].

forward(batch, tables=...) uses materialised H_V / H_R instead of the encoder (planning-time path).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.models.model_layers.dual_stream_triple_edge_transformer import DualStreamTripleEdgeTransformer
from src.quotient_encoder.build import INCIDENCE_MOMENTS


def pattern_pairs(edge_index, edge_attr, edge_pred_id, node_entity_id, n_predicates):
    """Ordered pairs of directed edges arriving at the same variable k, as (other end of e1, other end of
    e2, feature of e1 at k, feature of e2 at k). The edge dst -> src with direction +1 runs s -> o."""
    src, dst = edge_index
    forward = edge_attr[:, -1] > 0
    keep = (edge_pred_id >= 0) & (node_entity_id[dst] == -1) & (src != dst)
    src, dst, p, forward = src[keep], dst[keep], edge_pred_id[keep], forward[keep]
    feature = torch.where(forward, n_predicates + p, p)        # k = dst is the object of a forward edge
    empty = edge_index.new_zeros(0)
    if len(dst) == 0:
        return empty, empty, empty, empty
    order = torch.argsort(dst)
    src, dst, feature = src[order], dst[order], feature[order]
    _, counts = torch.unique_consecutive(dst, return_counts=True)
    group_start = torch.repeat_interleave(torch.cumsum(counts, 0) - counts, counts)
    per = torch.repeat_interleave(counts, counts)              # partners of each edge (its group size)
    i1 = torch.repeat_interleave(torch.arange(len(dst), device=dst.device), per)
    offset = torch.arange(len(i1), device=dst.device) - torch.repeat_interleave(torch.cumsum(per, 0) - per, per)
    i2 = torch.repeat_interleave(group_start, per) + offset
    distinct = i1 != i2
    i1, i2 = i1[distinct], i2[distinct]
    return src[i1], src[i2], feature[i1], feature[i2]


class JointQuotientEstimator(nn.Module):
    def __init__(self, encoder, decoder, mode="replace", embed_slice=(8, 136), use_pair_stats=True,
                 use_qc_edge=True, pred_pairs_path=None):
        super().__init__()
        if mode not in ("replace", "concat"):
            raise ValueError(f"mode must be 'replace' or 'concat', got {mode!r}")
        self.encoder, self.decoder, self.mode = encoder, decoder, mode
        self.embed_slice = tuple(embed_slice)
        if mode == "replace" and self.embed_slice[1] - self.embed_slice[0] != encoder.hidden:
            raise ValueError("the replaced slice must be as wide as the encoder")
        self.use_pair_stats, self.use_qc_edge = use_pair_stats, use_qc_edge
        d = encoder.hidden
        if use_qc_edge:
            self.qc_subject = nn.Linear(INCIDENCE_MOMENTS, d)
            self.qc_object = nn.Linear(INCIDENCE_MOMENTS, d)
        self.pair_layer = None
        if use_pair_stats:
            stats = np.load(Path(pred_pairs_path))["stats"]
            self.register_buffer("pred_pairs", torch.as_tensor(stats), persistent=False)
            layers = [m for m in decoder.modules() if isinstance(m, DualStreamTripleEdgeTransformer)]
            if len(layers) != 1 or layers[0].pair_stat_dim != stats.shape[-1]:
                raise ValueError(f"use_pair_stats needs one DualStreamTripleEdgeTransformer with pair_stat_dim "
                                 f"{stats.shape[-1]}")
            self.pair_layer = layers[0]

    def embeddings(self, batch, tables=None):
        """Node and edge embeddings of the batch: (node_emb [n, d], edge_emb [m, d])."""
        dev = batch.x.device
        ids = batch.node_entity_id
        valid = ids >= 0
        uniq, inverse = torch.unique(ids[valid], return_inverse=True)
        rows = self.encoder._rows(uniq) if (tables is None or self.use_qc_edge) else None
        if tables is None:
            H_S, H_R = self.encoder.encode_quotient()
            H_V = self.encoder.encode_entities(uniq, H_S, H_R, rows)
        else:
            H_R = tables["H_R"].to(dev)
            H_V = tables["H_V"][uniq.to(tables["H_V"].device)].to(dev).float()
        d = H_R.shape[1]
        node_emb = H_R.new_zeros(len(ids), d)
        node_emb[valid] = H_V[inverse]
        p = batch.edge_pred_id
        edge_emb = torch.where((p >= 0)[:, None], H_R[p.clamp(min=0)], torch.zeros_like(H_R[p.clamp(min=0)]))
        if self.use_qc_edge:
            P = self.encoder.n_predicates
            src, dst = batch.edge_index
            forward = batch.edge_attr[:, -1] > 0
            subject = torch.where(forward, src, dst)
            obj = torch.where(forward, dst, src)
            local = torch.full_like(ids, -1)
            local[valid] = inverse
            for end, offset, proj in ((subject, 0, self.qc_subject), (obj, P, self.qc_object)):
                has = (local[end] >= 0) & (p >= 0)
                if has.any():
                    m = self.encoder.qc_moments(rows, local[end][has], p[has] + offset)
                    edge_emb[has] = edge_emb[has] + proj(m)
        return node_emb, edge_emb

    def forward(self, batch, tables=None):
        node_emb, edge_emb = self.embeddings(batch, tables)
        a, b = self.embed_slice
        if self.mode == "replace":
            x = torch.cat([batch.x[:, :a], node_emb, batch.x[:, b:]], 1)
            edge_attr = torch.cat([batch.edge_attr[:, :a], edge_emb, batch.edge_attr[:, b:]], 1)
        else:
            x = torch.cat([batch.x, node_emb], 1)
            edge_attr = torch.cat([batch.edge_attr[:, :-1], edge_emb, batch.edge_attr[:, -1:]], 1)
        if self.use_pair_stats:
            pa, pb, f1, f2 = pattern_pairs(batch.edge_index, batch.edge_attr, batch.edge_pred_id,
                                           batch.node_entity_id, self.encoder.n_predicates)
            self.pair_layer.set_pair_context(torch.stack([pa, pb]), self.pred_pairs[f1, f2])
        return self.decoder(x, batch.edge_index, edge_attr, batch.batch)

    def state_dicts(self):
        return {"encoder": self.encoder.state_dict(), "decoder": self.decoder.state_dict(),
                "joint": {k: v for k, v in self.state_dict().items()
                          if not k.startswith(("encoder.", "decoder."))}}
