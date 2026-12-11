from typing import Optional

import torch
from torch import Tensor
from torch.nn import LayerNorm, Linear, ModuleList, ReLU, Sequential, SiLU
from torch_geometric.utils import to_dense_batch


class DualStreamTripleEdgeTransformer(torch.nn.Module):
    r"""
    Fast dual-stream variant of :class:`TripleEdgeTransformer` for low-latency CPU/GPU inference.

    Keeps the heavy node and directional triple MLPs on an :math:`O(n + m)` wide node stream
    (:math:`h \in \mathbb{R}^{n \times d}`), while maintaining the dense :math:`n \times n`
    2-FWL pairwise state in a narrow bottleneck (:math:`P \in \mathbb{R}^{n \times n \times r}`,
    typically :math:`r \ll d`) with AlphaFold-style sigmoid-gated triangular composition and no
    :math:`d \times d` MLP on the :math:`n^2` pair matrix.

    Each layer couples both streams:
      1. Pair stream (:math:`r`): Pre-LN on :math:`P`, fused sigmoid-gated triangular join
         :math:`m_{ij} = \sum_k L_{ik} \odot R_{kj}` where the wide node state :math:`h_k` drives
         the join-term projections, and count-preserving residual update
         :math:`P \leftarrow P + \gamma\,O(m)` (no post-sum LayerNorm).
      2. Node stream (:math:`d`): directional triple messages on :math:`h` plus the pairwise
         summary :math:`P_{ii} \| \frac{1}{n}\sum_j P_{ij}` projected :math:`2r \to d`, followed
         by a Pre-LN 2-layer MLP residual on the :math:`n` nodes only.

    For mixed-size batches (e.g. DP sub-query lattices), :meth:`forward` automatically buckets
    graphs by node count to avoid padding small sub-queries up to :math:`n_{\max}`.
    """

    def __init__(self, in_channels: int, edge_dim: int, hidden_channels: int = 64,
                 pair_channels: int = 16, out_channels: int = 200, num_layers: int = 3,
                 eps: float = 0., train_eps: bool = True, max_pairs: int = 1 << 20, pair_stat_dim: int = 0):
        super().__init__()
        d, r = hidden_channels, pair_channels
        self.d, self.r, self.num_layers, self.max_pairs = d, r, num_layers, max_pairs

        # Optional pair-stream initialisation from data statistics of node pairs (src/quotient_encoder):
        # set_pair_context(pair_index, pair_stats) before a forward call adds pair_stat_in(stats) to P at
        # (pair_index[0], pair_index[1]) ahead of the triangular updates. Off (0) by default.
        self.pair_stat_dim = pair_stat_dim
        self._pair_context = None
        if pair_stat_dim > 0:
            self.pair_stat_in = Sequential(Linear(pair_stat_dim, r), SiLU(), Linear(r, r))

        self.node_in = Linear(in_channels, d)
        self.pair_u = Linear(d, r)
        self.pair_v = Linear(d, r, bias=False)
        self.triple_in = Linear(2 * in_channels + edge_dim, 2 * r)

        # Narrow dense pairwise stream (width r)
        self.pre_p = ModuleList([LayerNorm(r) for _ in range(num_layers)])
        self.left = ModuleList([Linear(r, 2 * r) for _ in range(num_layers)])
        self.right = ModuleList([Linear(r, 2 * r) for _ in range(num_layers)])
        self.left_k = ModuleList([Linear(d, 2 * r, bias=False) for _ in range(num_layers)])
        self.right_k = ModuleList([Linear(d, 2 * r, bias=False) for _ in range(num_layers)])
        for lin in (*self.left, *self.right):
            torch.nn.init.constant_(lin.bias[r:], -1.0)
        self.join_out = ModuleList([Linear(r, r) for _ in range(num_layers)])
        self.join_scale = torch.nn.Parameter(torch.full((num_layers,), 0.5))

        # Wide node/edge stream (width d)
        self.triple_h = ModuleList([Linear(2 * d + edge_dim, 2 * d) for _ in range(num_layers)])
        self.pair_to_node = ModuleList([Linear(2 * r, d) for _ in range(num_layers)])
        self.node_norm = ModuleList([LayerNorm(d) for _ in range(num_layers)])
        self.node_mlp = ModuleList([Sequential(Linear(d, d), ReLU(), Linear(d, d)) for _ in range(num_layers)])

        self.initial_eps = eps
        if train_eps:
            self.eps = torch.nn.Parameter(torch.full((num_layers,), float(eps)))
        else:
            self.register_buffer('eps', torch.full((num_layers,), float(eps)))

        self.out_norm = LayerNorm(d)
        self.out = Linear(d, out_channels)

    @staticmethod
    def _triple_ends(edge_index, edge_attr):
        dst, src = edge_index[1], edge_index[0]
        reverse = edge_attr[:, -1] == -1
        s = torch.where(reverse, src, dst)
        o = torch.where(reverse, dst, src)
        return s, o, ~reverse

    @staticmethod
    def _triples(lin, xs, xo, e, own_is_subject, width):
        t = lin(torch.cat((xs, e, xo), 1)).relu()
        return torch.where(own_is_subject[:, None], t[:, :width], t[:, width:])

    def set_pair_context(self, pair_index: Tensor, pair_stats: Tensor):
        """Pair statistics for the next forward call only: pair_index [2, K] (global node ids of the
        batch), pair_stats [K, pair_stat_dim]."""
        self._pair_context = (pair_index, pair_stats)

    def _chunk(self, x, edge_index, edge_attr, batch, num_graphs, pair=None):
        X, mask = to_dense_batch(x, batch, batch_size=num_graphs)
        B, n = mask.shape
        pmask = (mask[:, :, None] & mask[:, None, :]).unsqueeze(-1).to(x.dtype)
        kmask = mask.to(x.dtype)[:, :, None]
        counts = torch.bincount(batch, minlength=num_graphs)
        start = torch.cumsum(counts, 0) - counts
        local = torch.arange(x.shape[0], device=x.device) - start[batch]
        s, o, own_subj = self._triple_ends(edge_index, edge_attr)
        own, other = edge_index[1], edge_index[0]
        gid, li, lj = batch[own], local[own], local[other]
        e = edge_attr[:, :-1]
        idx = torch.arange(n, device=x.device)
        inv_n = 1.0 / counts[:, None, None].clamp(min=1).to(x.dtype)

        h = self.node_in(X) * kmask
        P = self.pair_u(h)[:, :, None, :] + self.pair_v(h)[:, None, :, :]
        t0 = self._triples(self.triple_in, x[s], x[o], e, own_subj, self.r)
        T0 = torch.zeros_like(P)
        T0.index_put_((gid, li, lj), t0, accumulate=True)
        if pair is not None and pair[0].shape[1] > 0:
            pa, pb = pair[0]
            T0.index_put_((batch[pa], local[pa], local[pb]), self.pair_stat_in(pair[1]).to(T0.dtype),
                          accumulate=True)
        P = (P + T0) * pmask

        for l in range(self.num_layers):
            Pn = self.pre_p[l](P)
            la, lg = (self.left[l](Pn) + self.left_k[l](h)[:, None, :, :]).chunk(2, -1)
            ra, rg = (self.right[l](Pn) + self.right_k[l](h)[:, :, None, :]).chunk(2, -1)
            L = la * lg.sigmoid() * kmask[:, None, :, :]
            R = ra * rg.sigmoid()
            m = torch.matmul(L.permute(0, 3, 1, 2), R.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
            P = (P + self.join_scale[l] * self.join_out[l](m)) * pmask

            hf = h[mask]
            tm = self._triples(self.triple_h[l], hf[s], hf[o], e, own_subj, self.d)
            agg = torch.zeros_like(hf)
            agg.index_add_(0, own, tm)
            agg_d, _ = to_dense_batch(agg, batch, batch_size=num_graphs, max_num_nodes=n)
            p_sum = torch.cat((P[:, idx, idx], P.sum(2) * inv_n), -1)
            h = ((1 + self.eps[l]) * h + agg_d + self.pair_to_node[l](p_sum)) * kmask
            h = (h + self.node_mlp[l](self.node_norm[l](h))) * kmask

        return self.out(self.out_norm(h))[mask]

    def _run_chunked(self, x, edge_index, edge_attr, batch, num_graphs, counts, pair=None):
        n_max = int(counts.max())
        per = max(1, self.max_pairs // max(n_max * n_max, 1))
        if num_graphs <= per:
            return self._chunk(x, edge_index, edge_attr, batch, num_graphs, pair)
        start = torch.cumsum(counts, 0) - counts
        edge_graph = batch[edge_index[1]]
        outs = []
        for g0 in range(0, num_graphs, per):
            g1 = min(g0 + per, num_graphs)
            a = int(start[g0])
            b = int(start[g1 - 1] + counts[g1 - 1])
            sel = (edge_graph >= g0) & (edge_graph < g1)
            sub_pair = None
            if pair is not None:
                psel = (pair[0][0] >= a) & (pair[0][0] < b)
                sub_pair = (pair[0][:, psel] - a, pair[1][psel])
            outs.append(self._chunk(x[a:b], edge_index[:, sel] - a, edge_attr[sel], batch[a:b] - g0, g1 - g0,
                                    sub_pair))
        return torch.cat(outs)

    def forward(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor, batch: Optional[Tensor] = None) -> Tensor:
        pair, self._pair_context = self._pair_context, None
        if pair is not None and self.pair_stat_dim == 0:
            raise ValueError("pair context given to a DualStreamTripleEdgeTransformer without pair_stat_dim")
        if batch is None:
            batch = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
        if x.shape[0] == 0:
            return x.new_zeros(0, self.out.out_features)
        num_graphs = int(batch.max()) + 1
        counts = torch.bincount(batch, minlength=num_graphs)
        n_min, n_max = int(counts.min()), int(counts.max())

        # Bucket mixed-size batches (e.g. DP sub-queries) so small graphs are not padded to n_max.
        if num_graphs > 32 and n_min * 2 < n_max:
            dev = x.device
            out = x.new_empty(x.shape[0], self.out.out_features)
            edge_graph = batch[edge_index[1]]
            for lo, hi in ((1, 5), (6, 8), (9, 12), (13, n_max + 1)):
                gs = torch.nonzero((counts >= lo) & (counts <= hi)).squeeze(1)
                if gs.numel() == 0:
                    continue
                g_map = torch.full((num_graphs,), -1, dtype=torch.long, device=dev)
                g_map[gs] = torch.arange(gs.numel(), device=dev)
                node_mask = g_map[batch] >= 0
                new_node = torch.full((x.shape[0],), -1, dtype=torch.long, device=dev)
                new_node[node_mask] = torch.arange(int(node_mask.sum()), device=dev)
                edge_mask = g_map[edge_graph] >= 0
                sub_pair = None
                if pair is not None:
                    psel = node_mask[pair[0][0]]
                    sub_pair = (new_node[pair[0][:, psel]], pair[1][psel])
                out[node_mask] = self._run_chunked(
                    x[node_mask], new_node[edge_index[:, edge_mask]], edge_attr[edge_mask],
                    g_map[batch[node_mask]], gs.numel(), counts[gs], sub_pair
                )
            return out

        return self._run_chunked(x, edge_index, edge_attr, batch, num_graphs, counts, pair)

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}(hidden={self.d}, pair={self.r}, '
                f'layers={self.num_layers}, out={self.out.out_features})')
