"""Rank-r residual adapter on query embeddings: q' = normalize(q + B(A q)); B is zero-initialised so the adapter
starts as the identity (the frozen retriever's ranking is unchanged at step 0)."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class ResidualAdapter(nn.Module):
    def __init__(self, dim: int = 768, rank: int = 16):
        super().__init__()
        self.A = nn.Linear(dim, rank, bias=False)
        self.B = nn.Linear(rank, dim, bias=False)
        nn.init.normal_(self.A.weight, std=1.0 / dim ** 0.5)
        nn.init.zeros_(self.B.weight)

    def forward(self, q: torch.Tensor) -> torch.Tensor:
        return F.normalize(q + self.B(self.A(q)), p=2, dim=-1)

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
