"""Encoder + dual-stream TET decoder trained end to end (paper/QUOTIENT_FICE_SPEC.md, Stage 3).

forward(batch): Stage A on the whole quotient graph (once per batch), Stage B for the batch's constants,
then the decoder on the featurised query with its embedding slice (columns embed_slice of x and of
edge_attr) replaced by H_V (0 for variables and non-graph constants) and H_R (mode "replace"), or with
H_V / H_R appended (mode "concat", in which case the decoder's in_channels / edge_dim grow by `hidden`).

use_qc_edge: an edge whose subject (object) is a graph constant e adds qc_subject (qc_object) of the
exact moments of e's rows on (p, out) ((p, in)) to its predicate embedding.
use_pair_stats: every two patterns meeting at a variable k (features f1, f2 at k) initialise the decoder's
pair state at their other ends (a, b) with pred_pairs[f1, f2].

overlap_feature ("none" | "hub" | "exact"): a variable ?x pinned by two or more constant patterns can only take
values in X = the intersection of their neighbour sets N_f(c). Its node embedding gets overlap_proj of
[log1p |X|, log1p |X & hubs|, 1] ("exact", an oracle that reads the data graph) or [0, log1p |X & hubs|, 1] ("hub":
what the constants' hub signatures give, hubs = total degree > hub_threshold).

forward(batch, tables=...) uses materialised H_V / H_R instead of the encoder (planning-time path). With
tables["moments"], a function (entities, features) -> [n, 6] log1p moments, the edge readout uses it instead of the
encoder's rows.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.models.model_layers.dual_stream_triple_edge_transformer import DualStreamTripleEdgeTransformer
from src.quotient_encoder.build import INCIDENCE_MOMENTS
from src.quotient_encoder.model import predicate_pairs


def pattern_pairs(edge_index, edge_attr, edge_pred_id, node_entity_id, n_predicates, with_edges=False):
    """Ordered pairs of directed edges arriving at the same variable k, as (other end of e1, other end of
    e2, feature of e1 at k, feature of e2 at k), and with_edges also the edge ids (e1, e2). The edge
    dst -> src with direction +1 runs s -> o."""
    src, dst = edge_index
    forward = edge_attr[:, -1] > 0
    keep = (edge_pred_id >= 0) & (node_entity_id[dst] == -1) & (src != dst)
    eid = torch.nonzero(keep).flatten()
    src, dst, p, forward = src[keep], dst[keep], edge_pred_id[keep], forward[keep]
    feature = torch.where(forward, n_predicates + p, p)        # k = dst is the object of a forward edge
    empty = edge_index.new_zeros(0)
    if len(dst) == 0:
        return (empty,) * (6 if with_edges else 4)
    order = torch.argsort(dst)
    src, dst, feature, eid = src[order], dst[order], feature[order], eid[order]
    _, counts = torch.unique_consecutive(dst, return_counts=True)
    group_start = torch.repeat_interleave(torch.cumsum(counts, 0) - counts, counts)
    per = torch.repeat_interleave(counts, counts)              # partners of each edge (its group size)
    i1 = torch.repeat_interleave(torch.arange(len(dst), device=dst.device), per)
    offset = torch.arange(len(i1), device=dst.device) - torch.repeat_interleave(torch.cumsum(per, 0) - per, per)
    i2 = torch.repeat_interleave(group_start, per) + offset
    distinct = i1 != i2
    i1, i2 = i1[distinct], i2[distinct]
    if with_edges:
        return src[i1], src[i2], feature[i1], feature[i2], eid[i1], eid[i2]
    return src[i1], src[i2], feature[i1], feature[i2]


class PinOverlap:
    """|X| and |X & hubs| of pinned variables, read from the data graph (graph.npz, CSR sorted by (p, neighbour))."""

    def __init__(self, graph_path, hub_threshold):
        g = np.load(graph_path)
        self.out = (g["out_ptr"], g["out_p"], g["out_o"])
        self.inc = (g["in_ptr"], g["in_p"], g["in_s"])
        degree = np.diff(self.out[0]) + np.diff(self.inc[0])
        self.hub = degree > hub_threshold
        self.cache = {}

    def _neighbours(self, c, p, outgoing):
        ptr, ps, vs = self.out if outgoing else self.inc
        a, b = ptr[c], ptr[c + 1]
        row = ps[a:b]
        return vs[a + np.searchsorted(row, p, "left"):a + np.searchsorted(row, p, "right")]

    def sizes(self, pins):
        """pins: sorted tuple of (constant, predicate, outgoing from the constant)."""
        hit = self.cache.get(pins)
        if hit is None:
            sets = sorted((self._neighbours(*pin) for pin in set(pins)), key=len)
            X = sets[0]
            for other in sets[1:]:                       # neighbour slices are sorted
                if len(X) == 0:
                    break
                pos = np.searchsorted(other, X).clip(max=max(len(other) - 1, 0))
                X = X[(other[pos] == X)] if len(other) else X[:0]
            hit = (len(X), int(self.hub[X].sum()))
            self.cache[pins] = hit
        return hit


class JointQuotientEstimator(nn.Module):
    def __init__(self, encoder, decoder, mode="replace", embed_slice=(8, 136), use_pair_stats=True,
                 use_qc_edge=True, pred_pairs_path=None, overlap_feature="none", overlap_graph=None,
                 hub_threshold=1024):
        super().__init__()
        if overlap_feature not in ("none", "hub", "exact"):
            raise ValueError(f"overlap_feature must be 'none', 'hub' or 'exact', got {overlap_feature!r}")
        self.overlap_feature = overlap_feature
        self.pin_overlap = PinOverlap(overlap_graph, hub_threshold) if overlap_feature != "none" else None
        if self.pin_overlap is not None:
            self.overlap_proj = nn.Linear(3, encoder.hidden)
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
            self.pred_pairs = predicate_pairs(Path(pred_pairs_path))
            layers = [m for m in decoder.modules() if isinstance(m, DualStreamTripleEdgeTransformer)]
            if len(layers) != 1 or layers[0].pair_stat_dim != self.pred_pairs.width:
                raise ValueError(f"use_pair_stats needs one DualStreamTripleEdgeTransformer with pair_stat_dim "
                                 f"{self.pred_pairs.width}")
            self.pair_layer = layers[0]

    def embeddings(self, batch, tables=None):
        """Node and edge embeddings of the batch: (node_emb [n, d], edge_emb [m, d])."""
        dev = batch.x.device
        ids = batch.node_entity_id
        valid = ids >= 0
        uniq, inverse = torch.unique(ids[valid], return_inverse=True)
        stored_moments = tables.get("moments") if tables is not None else None
        rows = None
        if tables is None or (self.use_qc_edge and stored_moments is None):
            rows = self.encoder.batch_rows(batch, uniq)
        if tables is None:
            H_S, H_R = self.encoder.encode_quotient()
            H_V = self.encoder.encode_batch(batch, uniq, H_S, H_R, rows)
        else:
            H_R = tables["H_R"].to(dev)
            H_V = tables["H_V"][uniq.to(tables["H_V"].device)].to(dev).float()
        d = H_R.shape[1]
        node_emb = H_R.new_zeros(len(ids), d)
        node_emb[valid] = H_V[inverse]
        if self.pin_overlap is not None:
            node_emb = node_emb + self.overlap_proj(self.pinned_features(batch))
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
                    if stored_moments is not None:
                        m = stored_moments(ids[end][has], p[has] + offset)
                    else:
                        m = self.encoder.qc_moments(rows, local[end][has], p[has] + offset)
                    edge_emb[has] = edge_emb[has] + proj(m)
        return node_emb, edge_emb

    def pinned_features(self, batch):
        """[n_nodes, 3]: per variable pinned by >= 2 constant patterns [log1p |X| (exact mode only),
        log1p |X & hubs|, 1]; zeros elsewhere. Each pattern has an edge from each end, so the edges from a
        constant to a variable list every pin once."""
        src, dst = (t.cpu().numpy() for t in batch.edge_index)
        ent = batch.node_entity_id.cpu().numpy()
        p = batch.edge_pred_id.cpu().numpy()
        forward = (batch.edge_attr[:, -1] > 0).cpu().numpy()       # forward: src is the subject
        keep = (ent[src] >= 0) & (ent[dst] == -1) & (p >= 0)
        pins = {}
        for c, var, pred, out in zip(ent[src[keep]], dst[keep], p[keep], forward[keep]):
            pins.setdefault(int(var), []).append((int(c), int(pred), bool(out)))
        feats = np.zeros((len(ent), 3), dtype=np.float32)
        for var, ps in pins.items():
            if len(ps) < 2:
                continue
            size, hubs = self.pin_overlap.sizes(tuple(sorted(ps)))
            feats[var] = (np.log1p(size) if self.overlap_feature == "exact" else 0.0, np.log1p(hubs), 1.0)
        return torch.as_tensor(feats, device=batch.x.device)

    def decoder_inputs(self, batch, tables=None):
        """The decoder's x and edge_attr: the featurised query with the embeddings put in."""
        node_emb, edge_emb = self.embeddings(batch, tables)
        a, b = self.embed_slice
        if self.mode == "replace":
            x = torch.cat([batch.x[:, :a], node_emb, batch.x[:, b:]], 1)
            edge_attr = torch.cat([batch.edge_attr[:, :a], edge_emb, batch.edge_attr[:, b:]], 1)
        else:
            x = torch.cat([batch.x, node_emb], 1)
            edge_attr = torch.cat([batch.edge_attr[:, :-1], edge_emb, batch.edge_attr[:, -1:]], 1)
        return x, edge_attr

    def forward(self, batch, tables=None):
        x, edge_attr = self.decoder_inputs(batch, tables)
        if self.use_pair_stats:
            pa, pb, f1, f2 = pattern_pairs(batch.edge_index, batch.edge_attr, batch.edge_pred_id,
                                           batch.node_entity_id, self.encoder.n_predicates)
            self.pair_layer.set_pair_context(torch.stack([pa, pb]), self.pred_pairs(f1, f2))
        return self.decoder(x, batch.edge_index, edge_attr, batch.batch)

    def state_dicts(self):
        return {"encoder": self.encoder.state_dict(), "decoder": self.decoder.state_dict(),
                "joint": {k: v for k, v in self.state_dict().items()
                          if not k.startswith(("encoder.", "decoder."))}}
