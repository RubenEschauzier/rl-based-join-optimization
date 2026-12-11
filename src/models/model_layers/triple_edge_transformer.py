from typing import Optional

import torch
from torch import Tensor
from torch.nn import LayerNorm, Linear, ModuleList, Sequential, ReLU
from torch_geometric.utils import to_dense_batch


class TripleEdgeTransformer(torch.nn.Module):
    r"""
    The Edge Transformer (Bergen et al., NeurIPS 2021) with the inductive bias of :class:`TripleGineConv`.

    States live on ordered term pairs :math:`P_{ij}` of each graph (dense, per graph of the batch). The diagonal
    :math:`P_{kk}` is the term's own state.

    Init: :math:`P_{ij} = U h_i + V h_j`, :math:`h = W x`, plus on the diagonal :math:`D h_i`, plus on the pairs of
    a triple pattern the triple message of TripleGineConv, one per orientation (i subject or object):
    :math:`\mathrm{ReLU}(\mathrm{Lin}(x_s \| e_p \| x_o))`, summed over patterns between the same terms.

    Layer: Pre-LN on :math:`P`, then (1) the triple messages again on the normalized term states :math:`\hat P_{ss},
    \hat P_{oo}`, and (2) an AlphaFold-style gated triangular join over every third term :math:`k`, sum aggregated
    without post-sum LayerNorm so path counts are preserved:

    .. math::
        L_{ik} = (A \hat P_{ik} + C \hat P_{kk}) \odot \sigma(A_g \hat P_{ik} + C_g \hat P_{kk}), \quad
        R_{kj} = (B \hat P_{kj} + D \hat P_{kk}) \odot \sigma(B_g \hat P_{kj} + D_g \hat P_{kk}), \quad
        m_{ij} = \sum_k L_{ik} \odot R_{kj}

    the relation i-k joined with k-j on the join term k (whose own state enters both sides, with sigmoid gates so
    non-edges can be suppressed to zero). Then :math:`P \leftarrow (1 + \epsilon) P + T + \gamma\,O(m)` followed by
    a Pre-LN MLP residual :math:`P \leftarrow P + h_\theta(\mathrm{LN}(P))`. Path states compose, so L layers reach
    paths of 2^L patterns, and the layer is 2-FWL expressive.

    Output per term node: :math:`\mathrm{Lin}(P_{ii} \| \frac{1}{n} \sum_j P_{ij})`, so a following SumAggregation
    scales as :math:`O(n)` on both the diagonal and pair-mean branches (matching TripleGineConv).

    Input as TripleGineConv: edge_attr's last column is the direction flag (-1: reverse edge); edge_dim excludes it.
    Graphs are processed in chunks of at most `max_pairs` padded pairs (n_max^2 per graph).
    """

    def __init__(self, in_channels: int, edge_dim: int, hidden_channels: int, out_channels: int,
                 num_layers: int = 3, eps: float = 0., train_eps: bool = True, max_pairs: int = 1 << 20):
        super().__init__()
        d = hidden_channels
        self.d, self.num_layers, self.max_pairs = d, num_layers, max_pairs
        self.node_in = Linear(in_channels, d)
        self.pair_u, self.pair_v, self.diag = Linear(d, d), Linear(d, d, bias=False), Linear(d, d)
        # Triple messages, both orientations at once: [:d] for the subject's row (s, o), [d:] for (o, s).
        self.triple_in = Linear(2 * in_channels + edge_dim, 2 * d)
        self.pre_norm = ModuleList([LayerNorm(d) for _ in range(num_layers)])
        self.triple = ModuleList([Linear(2 * d + edge_dim, 2 * d) for _ in range(num_layers)])
        # Fused [value ; gate] projections; negative gate bias starts non-edges softly suppressed.
        self.left = ModuleList([Linear(d, 2 * d) for _ in range(num_layers)])
        self.left_k = ModuleList([Linear(d, 2 * d, bias=False) for _ in range(num_layers)])
        self.right = ModuleList([Linear(d, 2 * d) for _ in range(num_layers)])
        self.right_k = ModuleList([Linear(d, 2 * d, bias=False) for _ in range(num_layers)])
        for lin in (*self.left, *self.right):
            torch.nn.init.constant_(lin.bias[d:], -1.0)
        self.join_out = ModuleList([Linear(d, d) for _ in range(num_layers)])
        self.join_scale = torch.nn.Parameter(torch.full((num_layers,), 0.5))
        self.norm = ModuleList([LayerNorm(d) for _ in range(num_layers)])
        self.nn = ModuleList([Sequential(Linear(d, d), ReLU(), Linear(d, d)) for _ in range(num_layers)])
        self.initial_eps = eps
        if train_eps:
            self.eps = torch.nn.Parameter(torch.full((num_layers,), float(eps)))
        else:
            self.register_buffer('eps', torch.full((num_layers,), float(eps)))
        self.out_norm = LayerNorm(d)
        self.out = Linear(2 * d, out_channels)

    @staticmethod
    def _triple_ends(edge_index, edge_attr):
        """(subject node, object node, own row is the subject's) per edge, as TripleGineConv orders x_i, x_j."""
        dst, src = edge_index[1], edge_index[0]
        reverse = edge_attr[:, -1] == -1
        s = torch.where(reverse, src, dst)
        o = torch.where(reverse, dst, src)
        return s, o, ~reverse

    def _triples(self, lin, xs, xo, e, own_is_subject):
        t = lin(torch.cat((xs, e, xo), 1)).relu()
        return torch.where(own_is_subject[:, None], t[:, :self.d], t[:, self.d:])

    def _scatter_pairs(self, P, gid, i, j, msg):
        T = torch.zeros_like(P)
        T.index_put_((gid, i, j), msg, accumulate=True)
        return T

    def _chunk(self, x, edge_index, edge_attr, batch, num_graphs):
        X, mask = to_dense_batch(x, batch, batch_size=num_graphs)                 # [B, n, F]
        B, n = mask.shape
        pmask = (mask[:, :, None] & mask[:, None, :]).unsqueeze(-1).to(x.dtype)   # [B, n, n, 1]
        kmask = mask.to(x.dtype)[:, :, None]                                      # [B, n, 1]
        # local node index within its graph
        counts = torch.bincount(batch, minlength=num_graphs)
        start = torch.cumsum(counts, 0) - counts
        local = torch.arange(x.shape[0], device=x.device) - start[batch]
        s, o, own_subj = self._triple_ends(edge_index, edge_attr)
        own = edge_index[1]                                   # the pair (own, other) gets the triple
        other = edge_index[0]
        gid, li, lj = batch[own], local[own], local[other]
        e = edge_attr[:, :-1]

        h = self.node_in(X)
        P = self.pair_u(h)[:, :, None, :] + self.pair_v(h)[:, None, :, :]
        idx = torch.arange(n, device=x.device)
        P[:, idx, idx] = P[:, idx, idx] + self.diag(h)
        P = P + self._scatter_pairs(P, gid, li, lj, self._triples(self.triple_in, x[s], x[o], e, own_subj))
        P = P * pmask

        for l in range(self.num_layers):
            Pn = self.pre_norm[l](P)
            node = Pn[:, idx, idx]                                                # [B, n, d] normalized term states
            flat = node[mask]                                                     # [N, d] in batch order
            T = self._scatter_pairs(P, gid, li, lj, self._triples(self.triple[l], flat[s], flat[o], e, own_subj))
            la, lg = (self.left[l](Pn) + self.left_k[l](node)[:, None, :, :]).chunk(2, -1)
            ra, rg = (self.right[l](Pn) + self.right_k[l](node)[:, :, None, :]).chunk(2, -1)
            L = la * lg.sigmoid() * kmask[:, None, :, :]                          # [B, i, k, d]
            R = ra * rg.sigmoid()                                                 # [B, k, j, d]
            m = torch.matmul(L.permute(0, 3, 1, 2), R.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
            P = ((1 + self.eps[l]) * P + T + self.join_scale[l] * self.join_out[l](m)) * pmask
            P = (P + self.nn[l](self.norm[l](P))) * pmask

        P = self.out_norm(P) * pmask
        pair_mean = P.sum(2) / counts[:, None, None].clamp(min=1).to(P.dtype)
        out = self.out(torch.cat((P[:, idx, idx], pair_mean), -1))                # [B, n, out]
        return out[mask]

    def forward(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor, batch: Optional[Tensor] = None) -> Tensor:
        if batch is None:
            batch = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
        if x.shape[0] == 0:
            return x.new_zeros(0, self.out.out_features)
        num_graphs = int(batch.max()) + 1
        counts = torch.bincount(batch, minlength=num_graphs)
        n_max = int(counts.max())
        per = max(1, self.max_pairs // (n_max * n_max))
        if num_graphs <= per:
            return self._chunk(x, edge_index, edge_attr, batch, num_graphs)
        # Chunks of whole graphs (batch is sorted, as in PyG batches and soft_dp.subset_batch).
        start = torch.cumsum(counts, 0) - counts
        edge_graph = batch[edge_index[1]]
        outs = []
        for g0 in range(0, num_graphs, per):
            g1 = min(g0 + per, num_graphs)
            a = int(start[g0])
            b = int(start[g1 - 1] + counts[g1 - 1])
            sel = (edge_graph >= g0) & (edge_graph < g1)
            outs.append(self._chunk(x[a:b], edge_index[:, sel] - a, edge_attr[sel], batch[a:b] - g0, g1 - g0))
        return torch.cat(outs)

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}(hidden={self.d}, layers={self.num_layers}, '
                f'out={self.out.out_features})')
