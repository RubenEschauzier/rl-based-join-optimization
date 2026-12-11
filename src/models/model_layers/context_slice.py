import torch
from torch import nn


class ContextSlice(nn.Module):
    """LayerNorm and per-query dropout of one slice of the node features (the contextual block of the
    predicate_edge_hll_contextual_concat features).

    norm: the slice is layer-normalised on its own, so its scale is set by the estimator, not by the
    contextualizer's output norm. p: during training, with probability p the slice of every node of a
    query is zeroed together, so the rest of the features (statistics + rdf2vec) must carry the
    estimate alone; per query, not per node, since the readout sums over nodes and a per-node drop would
    leave the other nodes' contextual vectors in the sum. Kept slices are not rescaled (as SliceDropout).
    """

    def __init__(self, start: int, end: int, norm: bool = True, p: float = 0.0):
        super().__init__()
        if not 0.0 <= p < 1.0:
            raise ValueError(f"p must be in [0, 1), got {p}")
        self.start, self.end, self.p = start, end, p
        self.norm = nn.LayerNorm(end - start) if norm else None

    def forward(self, x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        block = x[:, self.start:self.end]
        if self.norm is not None:
            block = self.norm(block)
        if self.training and self.p > 0.0:
            n_graphs = int(batch.max()) + 1 if batch.numel() else 0
            keep = (torch.rand(n_graphs, device=x.device) >= self.p).to(x.dtype)
            block = block * keep[batch][:, None]
        return torch.cat([x[:, :self.start], block, x[:, self.end:]], dim=1)

    def extra_repr(self) -> str:
        return f"start={self.start}, end={self.end}, norm={self.norm is not None}, p={self.p}"
