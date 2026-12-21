"""Entity codes by residual vector quantisation (paper/LOCAL_HUB_ENCODER_SPEC.md, section 5)."""
from __future__ import annotations

import torch
from torch import nn


class ResidualVQ(nn.Module):
    """Approximates a vector by a sum of codewords; each stage encodes what the earlier ones left over, so the first
    M stages are a coarser code. Codebooks are running means of the residuals assigned to them, not trained by
    gradient; codewords that are hardly used restart at a residual of the batch."""

    def __init__(self, hidden, stages, codewords=256, decay=0.99, min_count=1.0):
        super().__init__()
        self.stages, self.codewords, self.decay, self.min_count = stages, codewords, decay, min_count
        self.register_buffer("codebook", torch.zeros(stages, codewords, hidden))
        self.register_buffer("count", torch.zeros(stages, codewords))       # decayed number of assigned residuals
        self.register_buffer("total", torch.zeros(stages, codewords, hidden))   # and their sum

    def forward(self, z, M):
        """(quantised z with straight-through gradient, commitment loss) from the first M stages, or z itself if M
        is None. In training every stage is updated, whatever M is."""
        z_hat = self._update(z.detach(), M) if self.training else self.decode(self.encode(z, M or 0))
        if M is None or len(z) == 0:
            return z, z.new_zeros(())
        return z + (z_hat - z).detach(), (z - z_hat).pow(2).mean()

    @torch.no_grad()
    def encode(self, z, M=None):
        """[n, M] codeword indices."""
        residual, codes = z, []
        for stage in range(self.stages if M is None else M):
            codes.append(self._nearest(residual, stage))
            residual = residual - self.codebook[stage][codes[-1]]
        return torch.stack(codes, 1) if codes else torch.zeros(len(z), 0, dtype=torch.long, device=z.device)

    def decode(self, codes):
        stages = torch.arange(codes.shape[1], device=codes.device)
        return self.codebook[stages, codes].sum(1)

    def _nearest(self, residual, stage):
        return torch.cdist(residual, self.codebook[stage]).argmin(1)

    @torch.no_grad()
    def _update(self, z, M):
        """Moves all codebooks towards z; returns z quantised by the first M stages before the move."""
        residual, z_hat = z, torch.zeros_like(z)
        for stage in range(self.stages):
            code = self._nearest(residual, stage)
            quantised = self.codebook[stage][code]
            if stage < (M or 0):
                z_hat = z_hat + quantised
            self._move(stage, code, residual)
            residual = residual - quantised
        return z_hat

    def _move(self, stage, code, residual):
        count, total = self.count[stage], self.total[stage]
        count.mul_(self.decay).index_add_(0, code, torch.ones_like(residual[:, 0]))
        total.mul_(self.decay).index_add_(0, code, residual)
        rare = torch.nonzero(count < self.min_count).view(-1)
        rare = rare[count[rare].argsort()][:len(residual)]
        restart = residual[torch.randperm(len(residual), device=residual.device)[:len(rare)]]
        count[rare] = 2 * self.min_count
        total[rare] = 2 * self.min_count * restart
        used = count > 0
        self.codebook[stage][used] = total[used] / count[used, None]
