"""Quotient factor-graph encoder f^E (paper/QUOTIENT_FICE_SPEC.md, Stage 2).

Stage A (QuotientFactorGNN): unsampled, full-batch message passing on the quotient factor graph
(supernodes S and predicates R <-> quotient triples T, build.py), with [sum, max] aggregation so hubs
are not averaged away. Sums are sign-log scaled (a supernode can sit in thousands of quotient triples).
With super_feature_moments every supernode also reads its degree profile on every feature of its
characteristic set (mean d, d^2, d^3, max d per feature).

Stage B (EntityReadIn): an entity is read in from its incidence rows (e, f, s, moments): one message
per row from [H_S[s], H_R[p], direction, moments], pooled by [sum, max], plus its own supernode.

Query-conditioned edge readout (qc_moments): for a pattern edge whose end e is a constant, the exact
moments of e's rows on the pattern's feature f, summed over supernodes (count, sum d_rev, sum d_rev^2,
sum d_rev^3, max d_rev, max total degree). It reads only the index, no parameters.

materialize() writes H_S, H_R and H_V for every entity, so planning needs only table lookups.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from src.quotient_encoder.build import INCIDENCE_MOMENTS


def _block(i, o):
    return nn.Sequential(nn.Linear(i, o), nn.LayerNorm(o), nn.SiLU())


def _mlp(i, o):
    return nn.Sequential(nn.Linear(i, o), nn.SiLU(), nn.Linear(o, o))


class ScatterMax(torch.autograd.Function):
    """Per index and channel, the max of src (0 where nothing arrives). Saves only the argmax row per
    output entry for the backward: autograd through scatter_reduce("amax") keeps src-sized index and mask
    tensors, which on the 570k-row quotient graph is several GB per layer."""
    CHUNK = 1 << 16

    @staticmethod
    def forward(ctx, src, index, n):
        d = src.shape[1]
        expanded = index[:, None].expand(-1, d)
        out = src.new_zeros(n, d).scatter_reduce(0, expanded, src, "amax", include_self=False)
        argmax = torch.full((n, d), len(src), dtype=torch.long, device=src.device)
        for a in range(0, len(src), ScatterMax.CHUNK):      # chunks: the int64 candidates stay small
            b = min(a + ScatterMax.CHUNK, len(src))
            idx = index[a:b]
            rows = torch.arange(a, b, device=src.device)[:, None].expand(-1, d)
            candidate = torch.where(src[a:b] == out[idx], rows, len(src))
            argmax.scatter_reduce_(0, idx[:, None].expand(-1, d), candidate, "amin")
        ctx.save_for_backward(argmax)
        ctx.n_src = len(src)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        (argmax,) = ctx.saved_tensors
        grad = grad_out.new_zeros(ctx.n_src + 1, grad_out.shape[1])        # last row: entries with no source
        grad.scatter_(0, argmax, grad_out)
        return grad[:-1], None, None


def log_sum(src, index, n):
    """Sign-log scaled sum of the rows of src per index."""
    s = src.new_zeros(n, src.shape[1]).index_add_(0, index, src)
    return torch.sign(s) * torch.log1p(s.abs())


def sum_max(src, index, n):
    """[sign-log sum, max] of the rows of src per index; zeros where nothing arrives."""
    return torch.cat([log_sum(src, index, n), ScatterMax.apply(src, index, n)], 1)


def gather_rows(ptr, entity_ids):
    """Row indices of the CSR rows of entity_ids and, per row, the position of its entity in entity_ids."""
    starts = ptr[entity_ids]
    lengths = ptr[entity_ids + 1] - starts
    owner = torch.repeat_interleave(torch.arange(len(entity_ids), device=ptr.device), lengths)
    first = torch.repeat_interleave(torch.cumsum(lengths, 0) - lengths, lengths)
    rows = torch.repeat_interleave(starts, lengths) + torch.arange(len(owner), device=ptr.device) - first
    return rows, owner


class QuotientFactorGNN(nn.Module):
    def __init__(self, n_features, hidden=128, layers=3, super_feature_moments=True, use_checkpoint=False):
        super().__init__()
        d = hidden
        self.use_checkpoint = use_checkpoint
        self.in_S, self.in_R, self.in_T = _block(4, d), _block(5, d), _block(9, d)
        self.super_feature_moments = super_feature_moments
        if super_feature_moments:
            self.feature_emb = nn.Embedding(n_features, d)
            self.sf_msg = _mlp(d + 4, d)
            self.sf_out = _block(2 * d, d)
        self.to_T = nn.ModuleList([_mlp(4 * d, d) for _ in range(layers)])
        self.msg_s = nn.ModuleList([_mlp(d, d) for _ in range(layers)])
        self.msg_o = nn.ModuleList([_mlp(d, d) for _ in range(layers)])
        self.msg_p = nn.ModuleList([_mlp(d, d) for _ in range(layers)])
        self.upd_S = nn.ModuleList([_block(4 * d, d) for _ in range(layers)])
        self.upd_R = nn.ModuleList([_block(2 * d, d) for _ in range(layers)])

    def _layer(self, l, h_S, h_R, h_T, t_s, t_p, t_o):
        h_T = h_T + self.to_T[l](torch.cat([h_T, h_S.index_select(0, t_s), h_R.index_select(0, t_p), h_S.index_select(0, t_o)], 1))
        n_S, n_R = h_S.shape[0], h_R.shape[0]
        agg_S = torch.cat([sum_max(self.msg_s[l](h_T), t_s, n_S), sum_max(self.msg_o[l](h_T), t_o, n_S)], 1)
        h_S = h_S + self.upd_S[l](agg_S)
        h_R = h_R + self.upd_R[l](sum_max(self.msg_p[l](h_T), t_p, n_R))
        return h_S, h_R, h_T

    def forward(self, g):
        h_S, h_R, h_T = self.in_S(g["super_x"]), self.in_R(g["pred_x"]), self.in_T(g["triple_x"])
        if self.super_feature_moments:
            msg = self.sf_msg(torch.cat([self.feature_emb(g["super_feat_f"]), g["super_feat_m"]], 1))
            h_S = h_S + self.sf_out(sum_max(msg, g["super_feat_owner"], h_S.shape[0]))
        t_s, t_p, t_o = g["t_s"], g["t_p"], g["t_o"]
        for l in range(len(self.to_T)):
            if self.use_checkpoint and self.training and torch.is_grad_enabled():
                h_S, h_R, h_T = checkpoint(self._layer, l, h_S, h_R, h_T, t_s, t_p, t_o)
            else:
                h_S, h_R, h_T = self._layer(l, h_S, h_R, h_T, t_s, t_p, t_o)
        return h_S, h_R


class EntityReadIn(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        d = hidden
        self.dir_emb = nn.Embedding(2, d)
        self.msg = _mlp(3 * d + INCIDENCE_MOMENTS, d)
        self.out = nn.Sequential(nn.Linear(3 * d, d), nn.LayerNorm(d))

    def forward(self, n_entities_local, owner, feat, super_id, moments, own_super, H_S, H_R, n_predicates):
        p = feat % n_predicates
        direction = (feat >= n_predicates).long()
        m = self.msg(torch.cat([H_S.index_select(0, super_id), H_R.index_select(0, p), self.dir_emb(direction), moments], 1))
        return self.out(torch.cat([sum_max(m, owner, n_entities_local), H_S.index_select(0, own_super)], 1))


MOMENT_TRANSFORMS = ("none", "count_only", "coarse", "heavy_light")


def _round_log2(linear):
    """Every positive value to the nearest power of two (one log2 step); zeros stay zero."""
    out = np.zeros_like(linear)
    pos = linear > 0
    out[pos] = np.exp2(np.round(np.log2(linear[pos])))
    return out


def transform_moments(ptr, feat, moments, mode, heavy_s1=256.0, hub_degree=1024.0):
    """E-mom (paper/LOCAL_HUB_ENCODER_SPEC.md section 9): the incidence moments [nnz, 6] (log1p of count,
    sum d_rev, sum d_rev^2, sum d_rev^3, max d_rev, max total degree), changed at load time. The count is
    kept in every mode (it is d_f(e), known from the store's statistics).
      count_only:  the other five moments zeroed.
      coarse:      the other five rounded to one log2 step, on every row.
      heavy_light: exact for every row of an (entity, feature) pair that is heavy (sum d_rev over its
                   rows >= heavy_s1, or some neighbour with total degree > hub_degree: a non-zero hub part)
                   or trivial (every neighbour has d_rev = 1, so all moments follow from the count);
                   coarse elsewhere.
    Returns (moments, stats); stats has the share of rows and (entity, feature) pairs changed."""
    if mode == "none":
        return moments, {}
    if mode not in MOMENT_TRANSFORMS:
        raise ValueError(f"moment_transform {mode!r} not in {MOMENT_TRANSFORMS}")
    out = moments.copy()
    if mode == "count_only":
        out[:, 1:] = 0
        return out, {"rows_changed": 1.0}
    linear = np.expm1(moments[:, 1:].astype(np.float64))
    coarse = np.log1p(_round_log2(linear)).astype(moments.dtype)
    if mode == "coarse":
        out[:, 1:] = coarse
        return out, {"rows_changed": 1.0}
    # heavy_light: group the rows by (entity, feature) over their supernodes
    owner = np.repeat(np.arange(len(ptr) - 1, dtype=np.int64), np.diff(ptr))
    key = owner * (int(feat.max()) + 1 if len(feat) else 1) + feat.astype(np.int64)
    order = None if np.all(key[1:] >= key[:-1]) else np.argsort(key, kind="stable")
    k = key if order is None else key[order]
    starts = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
    pick = (lambda a: a) if order is None else (lambda a: a[order])
    s1 = np.add.reduceat(pick(linear[:, 0]), starts)
    max_degree = np.maximum.reduceat(pick(linear[:, 4]), starts)
    trivial_row = moments[:, 1] == moments[:, 0]          # s1 == count: same float64 value before log1p/fp16
    trivial = np.minimum.reduceat(pick(trivial_row).astype(np.int8), starts).astype(bool)
    heavy = (s1 >= heavy_s1) | (max_degree > hub_degree)
    exact_group = heavy | trivial
    exact_row = np.repeat(exact_group, np.diff(np.r_[starts, len(k)]))
    if order is not None:
        exact_row[order] = exact_row.copy()
    out[~exact_row, 1:] = coarse[~exact_row]
    return out, {"pairs": int(len(starts)), "pairs_heavy": float(heavy.mean()),
                 "pairs_trivial": float((trivial & ~heavy).mean()), "pairs_changed": float(1 - exact_group.mean()),
                 "rows_changed": float(1 - exact_row.mean())}


def as_long(a):
    return torch.as_tensor(np.asarray(a, dtype=np.int64))


class QuotientEncoder(nn.Module):
    """The quotient graph (build.py output) as buffers, Stage A, and the exact moments of (entity, feature)
    requests. Subclasses encode the entities: batch_rows gives the moment rows (owner, feature, supernode, moments)
    of a batch's distinct entities, encode_batch their H_V. aux_loss: set by encode_batch, added to the training loss."""

    aux_loss = 0.0

    def __init__(self, index_directory, hidden=128, layers=3, super_feature_moments=True, checkpoint=False):
        super().__init__()
        q = np.load(Path(index_directory) / "quotient_graph.npz")
        self.n_entities, self.n_predicates = int(q["n_entities"]), int(q["n_predicates"])
        self.n_features = 2 * self.n_predicates
        self.hidden = hidden
        self.predicate_iris = q["predicate_iris"]
        self._graph_keys = []
        for name, value in [("super_x", torch.as_tensor(q["super_x"])), ("pred_x", torch.as_tensor(q["pred_x"])),
                            ("triple_x", torch.as_tensor(q["triple_x"])), ("t_s", as_long(q["t_s"])),
                            ("t_p", as_long(q["t_p"])), ("t_o", as_long(q["t_o"])),
                            ("super_feat_f", as_long(q["super_feat_f"])),
                            ("super_feat_m", torch.as_tensor(q["super_feat_m"])),
                            ("super_feat_owner", as_long(np.repeat(np.arange(len(q["super_feat_ptr"]) - 1),
                                                                   np.diff(q["super_feat_ptr"])))),
                            ("entity_super", as_long(q["entity_super"]))]:
            self.register_buffer(name, value, persistent=False)
            self._graph_keys.append(name)
        self.gnn = QuotientFactorGNN(self.n_features, hidden, layers, super_feature_moments, checkpoint)

    def encode_quotient(self):
        return self.gnn({k: getattr(self, k) for k in self._graph_keys})

    def batch_rows(self, batch, entity_ids):
        raise NotImplementedError

    def encode_batch(self, batch, entity_ids, H_S, H_R, rows):
        raise NotImplementedError

    def qc_moments(self, rows, request_local, request_feature):
        """log1p moments of the rows of entity request_local (index into the encoded entities) on feature
        request_feature, aggregated over supernodes; zeros where the entity has no such row."""
        owner, feat, _, moments = rows
        F = self.n_features
        if len(owner) == 0 or len(request_local) == 0:
            return moments.new_zeros(len(request_local), INCIDENCE_MOMENTS)
        keys, inverse = torch.unique(owner * F + feat, return_inverse=True)
        linear = torch.expm1(moments)
        sums = linear.new_zeros(len(keys), 4).index_add_(0, inverse, linear[:, :4])
        maxima = linear.new_zeros(len(keys), 2).scatter_reduce(
            0, inverse[:, None].expand(-1, 2), linear[:, 4:], "amax", include_self=False)
        agg = torch.log1p(torch.cat([sums, maxima], 1))
        want = request_local * F + request_feature
        pos = torch.searchsorted(keys, want).clamp(max=len(keys) - 1)
        hit = keys[pos] == want
        return torch.where(hit[:, None], agg[pos], torch.zeros_like(agg[pos]))


class QuotientFactorEncoder(QuotientEncoder):
    """Entities read in from their incidence rows (Stage B). moment_transform changes the incidence moments at
    load time (transform_moments); qc_moments reads the same rows, so it sees them too."""

    def __init__(self, index_directory, hidden=128, layers=3, super_feature_moments=True, checkpoint=False,
                 moment_transform="none", heavy_s1=256.0, hub_degree=1024.0):
        super().__init__(index_directory, hidden, layers, super_feature_moments, checkpoint)
        inc = np.load(Path(index_directory) / "entity_incidence.npz")
        inc_ptr, inc_feat = inc["ptr"], inc["feat"]
        inc_moments, stats = transform_moments(inc_ptr, inc_feat, inc["moments"], moment_transform,
                                               heavy_s1, hub_degree)
        self.moment_stats = stats
        if stats:
            print(f"[qf] moment_transform {moment_transform}: "
                  + ", ".join(f"{k} {v:.4g}" for k, v in stats.items()), flush=True)
        for name, value in [("inc_ptr", as_long(inc_ptr)), ("inc_feat", torch.as_tensor(inc_feat)),
                            ("inc_super", torch.as_tensor(inc["super_id"])),
                            ("inc_moments", torch.as_tensor(inc_moments))]:
            self.register_buffer(name, value, persistent=False)
        self.read_in = EntityReadIn(hidden)

    def batch_rows(self, batch, entity_ids):
        return self._rows(entity_ids)

    def encode_batch(self, batch, entity_ids, H_S, H_R, rows):
        return self.encode_entities(entity_ids, H_S, H_R, rows)

    def _rows(self, entity_ids):
        """Incidence rows of entity_ids (a tensor on any device), on the encoder's device."""
        dev = self.super_x.device
        ids = entity_ids.to(self.inc_ptr.device)
        rows, owner = gather_rows(self.inc_ptr, ids)
        return (owner.to(dev), self.inc_feat[rows].long().to(dev), self.inc_super[rows].long().to(dev),
                self.inc_moments[rows].float().to(dev))

    def encode_entities(self, entity_ids, H_S, H_R, rows=None):
        owner, feat, super_id, moments = rows if rows is not None else self._rows(entity_ids)
        own_super = self.entity_super[entity_ids.to(self.entity_super.device)].to(H_S.device)
        return self.read_in(len(entity_ids), owner, feat, super_id, moments, own_super, H_S, H_R, self.n_predicates)

    @torch.no_grad()
    def materialize(self, out_directory, chunk_size=100_000, dtype=np.float16):
        out = Path(out_directory)
        out.mkdir(parents=True, exist_ok=True)
        was_training = self.training
        self.eval()
        H_S, H_R = self.encode_quotient()
        np.save(out / "H_S.npy", H_S.cpu().numpy().astype(np.float32))
        np.save(out / "H_R.npy", H_R.cpu().numpy().astype(np.float32))
        H_V = np.lib.format.open_memmap(out / "H_V.npy", mode="w+", dtype=dtype,
                                        shape=(self.n_entities, self.hidden))
        dev = self.super_x.device
        for a in range(0, self.n_entities, chunk_size):
            ids = torch.arange(a, min(a + chunk_size, self.n_entities), device=dev)
            H_V[a:a + len(ids)] = self.encode_entities(ids, H_S, H_R).cpu().numpy().astype(dtype)
        H_V.flush()
        self.train(was_training)
        return out
