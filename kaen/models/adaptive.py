"""Adaptive input + tied adaptive softmax over the vocabulary (Baevski & Auli 2019; Grave et al. 2017)."""
from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

# (x [N, d], weight [V, d], target [N], chunk) -> (sum CE, hit per row): the chunked CE in training
PartLoss = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, int], tuple[torch.Tensor, torch.Tensor]]


class AdaptiveVocab(nn.Module):
    """An LM's token embedding and output head in frequency clusters. Token ids are ranked by training frequency
    (`rank`: id -> rank, saved in checkpoints; set_rank() from train.bin's counts). Ranks [0, cutoffs[0]) are the
    head cluster at dim d; tail cluster i (ranks cutoffs[i-1] .. the next cutoff or the vocabulary) has dim
    d // div**i.

    - Input: the token's row of its cluster's table; a tail row is projected up to d.
    - Output: a softmax over the head's tokens plus one logit per tail cluster. A tail token's probability is
      its cluster's times the softmax, within the cluster, of x projected down to the cluster's dim against the
      cluster's table: an exact distribution over every token.
    - Tables and projections serve both input and output (tied).

    In training the head's logits are computed for every token, a tail cluster's only for the tokens whose target
    is in it (one host sync per tail cluster for the row count)."""

    def __init__(self, vocab_size: int, d: int, cutoffs: list[int], div: int = 2):
        super().__init__()
        assert list(cutoffs) == sorted(set(cutoffs)) and 0 < cutoffs[0] and cutoffs[-1] < vocab_size, cutoffs
        self.bounds = [0, *cutoffs, vocab_size]
        dims = [d // div**i for i in range(len(self.bounds) - 1)]
        assert dims[-1] >= 1, f"d {d} // div {div} ** {len(dims) - 1} leaves no dimensions"
        self.tables = nn.ModuleList(nn.Embedding(hi - lo, di)
                                    for lo, hi, di in zip(self.bounds, self.bounds[1:], dims))
        self.projs = nn.ModuleList(nn.Linear(di, d, bias=False) for di in dims[1:])  # weight [d, di]
        self.cluster = nn.Parameter(torch.zeros(len(dims) - 1, d))  # the head's logits of the tail clusters
        self.register_buffer("rank", torch.arange(vocab_size))
        self.register_buffer("cuts", torch.tensor(cutoffs), persistent=False)
        for t in self.tables:
            nn.init.normal_(t.weight, std=0.02)
        for p, di in zip(self.projs, dims[1:]):
            nn.init.normal_(p.weight, std=di**-0.5)  # a tail row comes out at the head rows' std 0.02

    @torch.no_grad()
    def set_rank(self, counts: torch.Tensor) -> None:
        """Rank token ids by count, most frequent first (ties: lower id first)."""
        order = torch.sort(counts.to(self.rank.device), descending=True, stable=True).indices
        self.rank[order] = torch.arange(len(order), device=self.rank.device)

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        r, out = self.rank[ids], 0
        for i, (lo, hi) in enumerate(zip(self.bounds, self.bounds[1:])):  # every cluster for every token: no sync
            e = self.tables[i]((r - lo).clamp(0, hi - lo - 1))
            if i:
                e = self.projs[i - 1](e)
            out = out + e * ((r >= lo) & (r < hi)).unsqueeze(-1).to(e.dtype)
        return out

    def _head_weight(self) -> torch.Tensor:
        return torch.cat([self.tables[0].weight, self.cluster])

    def _down(self, x: torch.Tensor, i: int) -> torch.Tensor:
        return x @ self.projs[i - 1].weight  # [.., d] -> [.., d_i], the input projection's transpose

    def loss(self, x: torch.Tensor, target: torch.Tensor, chunk: int,
             part: PartLoss) -> tuple[torch.Tensor, torch.Tensor]:
        """(sum CE, hit per row) of x [N, d] (after the final norm) vs token ids [N]. A hit: the head's argmax is
        the target or its cluster, and for a tail target the cluster's argmax is the target (greedy two-level)."""
        r = self.rank[target]
        which = torch.bucketize(r, self.cuts, right=True)  # 0 = head, i = tail cluster i
        c0 = self.bounds[1]
        loss, hits = part(x, self._head_weight(), torch.where(which == 0, r, c0 + which - 1), chunk)
        for i in range(1, len(self.tables)):
            sel = (which == i).nonzero().squeeze(1)
            li, hi = part(self._down(x[sel], i), self.tables[i].weight, r[sel] - self.bounds[i], chunk)
            loss = loss + li
            hits = hits.index_put((sel,), hits[sel] & hi)
        return loss, hits

    def log_probs(self, x: torch.Tensor) -> torch.Tensor:
        """Log-probabilities [.., V] of every token, in token-id order (fp32)."""
        head = torch.log_softmax(F.linear(x, self._head_weight()).float(), -1)
        c0, parts = self.bounds[1], [head[..., : self.bounds[1]]]
        for i in range(1, len(self.tables)):
            tail = F.linear(self._down(x, i), self.tables[i].weight).float()
            parts.append(head[..., c0 + i - 1 : c0 + i] + torch.log_softmax(tail, -1))
        return torch.cat(parts, -1)[..., self.rank]
