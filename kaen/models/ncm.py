"""Hierarchical next-concept model (NCM): H-Net style dynamic chunking (Hwang, Wang, Gu 2025) over Kaen's tokens.

One model, one stage, the plain next-token loss (docs/superpowers/specs/2026-12-30-hierarchical-ncm-design.md):
  encoder blocks over tokens -> x^ [B, T, d]
  router: p_t = (1 - cos(q_t, k_{t-1})) / 2 (p_0 = 1); a chunk (concept) starts where p_t >= 1/2
  main blocks over the chunks' first vectors only (chunk sequence, RoPE position = chunk index)
  smoothing: z_j <- P_j z_j + (1 - P_j) z_{j-1} (P_j = p at chunk j's start), one [n, n] matrix per row
  each token takes its chunk's z (which has seen tokens up to the chunk's first one), times a straight-through
  confidence (forward 1, gradient into the router), plus x^ -> decoder blocks -> norm -> tied head.
Training adds the ratio loss that pulls the boundary rate to 1 / chunk. Every output at position t depends on
tokens <= t only, so its CE is an exact NLL, comparable with an AR model's.

DEV round 27 (T4 x2 fp16, kaen-data-v2, 7161 steps of 32 x 256, seed 1338, qk_norm / lr 4e-3 / decay 0.4): AR
d384 x 6 (22.0M) 3.8170 in 951 s (0.133 s/step, 1.61 GB) vs this, enc 2 + main 8 + dec 2, chunk 4 (31.8M) 3.9208 in
1,174 s (0.164 s/step, 2.67 GB): +0.104, val_v2 +0.025 bits per byte (thai +0.017, python +0.051). The gap by step:
1500 +0.228, 3000 +0.151, 4500 +0.129, 6000 +0.112, 7161 +0.104, so it closes slowly. Tokens per chunk held 3.2-5.9
in training. A token inside a chunk sees the main blocks' context only up to its chunk's first token.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .blocks import RMSNorm, TransformerBlock
from .mtp import _part_loss


def ratio_loss(f: torch.Tensor, g: torch.Tensor, n: float) -> torch.Tensor:
    """H-Net's ratio loss: f = fraction of positions that start a chunk, g = mean boundary probability; its
    minimum over f = g is at 1 / n."""
    return n / (n - 1) * ((n - 1) * f * g + (1 - f) * (1 - g))


class HierarchicalNCM(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, n_heads: int, n_kv_heads: int, enc_layers: int,
                 main_layers: int, dec_layers: int, chunk: float = 4.0, ratio_weight: float = 0.03,
                 max_seq_len: int = 1024, qk_norm: bool = True, ce_chunk: int = 2048):
        super().__init__()
        blocks = lambda n: nn.ModuleList(TransformerBlock(d_model, n_heads, 0.0, max_seq_len, n_kv_heads, qk_norm)  # noqa: E731
                                         for _ in range(n))
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        # under "layers.": make_optimizer puts their matrices on Muon, as MTPLM's blocks
        self.layers = nn.ModuleDict({"enc": blocks(enc_layers), "main": blocks(main_layers), "dec": blocks(dec_layers),
                                     "router": nn.Linear(d_model, 2 * d_model, bias=False)})  # [q | k]
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
        self.lm_head.weight = self.tok_emb.weight
        with torch.no_grad():  # q = k = x^ at init (H-Net): p_t starts from how much x^ changes between neighbours
            self.layers["router"].weight.copy_(torch.eye(d_model).repeat(2, 1))
        self.chunk, self.ratio_weight, self.ce_chunk, self.last, self.stats = chunk, ratio_weight, ce_chunk, {}, {}

    def _trunk(self, x: torch.Tensor, boundary: torch.Tensor | None = None):
        """x [B, T] -> (normed decoder output [B, T, d], p [B, T] fp32, boundaries [B, T] bool). boundary: forced
        chunk starts (tests); position 0 always starts one."""
        B, T = x.shape
        pos = torch.arange(T, device=x.device)
        h = self.tok_emb(x)
        for blk in self.layers["enc"]:
            h = blk(h, is_causal=True, position_ids=pos)
        xh, d = h, h.shape[-1]
        qk = nn.functional.normalize(self.layers["router"](xh).float().unflatten(-1, (2, d)), dim=-1)
        cos = (qk[:, 1:, 0] * qk[:, :-1, 1]).sum(-1)
        p = torch.cat([cos.new_ones(B, 1), ((1 - cos) / 2).clamp(0, 1)], 1)
        b = (p >= 0.5) if boundary is None else boundary.clone()
        b[:, 0] = True
        cid = b.long().cumsum(1) - 1  # each position's chunk
        rows, cols = b.nonzero(as_tuple=True)  # chunk starts, row-major: in chunk order within a row
        n = int(cid[:, -1].max()) + 1  # the one host sync (with nonzero's)
        z = xh.new_zeros(B, n, d).index_put((rows, cid[rows, cols]), xh[rows, cols])
        P = p.new_ones(B, n).index_put((rows, cid[rows, cols]), p[rows, cols])  # padding chunks: P = 1, after all real ones
        cpos = torch.arange(n, device=x.device)
        for blk in self.layers["main"]:
            z = blk(z, is_causal=True, position_ids=cpos)  # causal: padding at the end never reaches a real chunk
        # smoothing as A @ z, A[j, i] = P_i prod_{k = i+1..j} (1 - P_k) for i <= j: cumsums of logs, in fp32
        S = torch.log((1 - P).clamp_min(1e-6)).cumsum(1)
        tri = torch.ones(n, n, dtype=torch.bool, device=x.device).tril()
        A = P[:, None, :] * torch.exp((S[:, :, None] - S[:, None, :]).masked_fill(~tri, float("-inf")))
        z = torch.bmm(A, z.float()).to(z.dtype)
        up = z.gather(1, cid[..., None].expand(-1, -1, d))
        c = torch.where(b, p, 1 - p)
        h = up * (c + (1 - c).detach())[..., None].to(up.dtype) + xh  # straight-through: x 1, grad into p
        for blk in self.layers["dec"]:
            h = blk(h, is_causal=True, position_ids=pos)
        return self.norm(h), p, b

    def hidden(self, x: torch.Tensor, boundary: torch.Tensor | None = None) -> torch.Tensor:
        return self._trunk(x, boundary)[0]

    def forward(self, ids: torch.Tensor, boundary: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """ids [B, T + 1] -> (CE + ratio_weight * ratio loss in training, the CE alone in eval; accuracy).
        As MTPLM: self.last = {"main": (CE, accuracy)} (the trainer's evaluate); self.stats = {"tokens_per_chunk"}."""
        target = ids[:, 1:].flatten()
        h, p, b = self._trunk(ids[:, :-1], boundary)
        loss, hits = _part_loss(h.flatten(0, 1), self.lm_head.weight, target, self.ce_chunk)
        ce, ratio = loss / len(target), ratio_loss(b.float().mean(), p.mean(), self.chunk)
        acc = hits.float().mean()
        self.last, self.stats = {"main": (ce.detach(), acc.detach())}, {"tokens_per_chunk": b.numel() / b.sum()}
        return (ce + self.ratio_weight * ratio if self.training else ce), acc
