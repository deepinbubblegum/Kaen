"""Hierarchical next-concept model (NCM): H-Net style dynamic chunking (Hwang, Wang, Gu 2025) over Kaen's tokens.

One model, one stage, the plain next-token loss (docs/superpowers/specs/2026-12-30-hierarchical-ncm-design.md):
  encoder blocks over tokens -> x^ [B, T, d]
  router, no weights of its own: p_t = (1 - cos(x^_t, x^_{t-1})) / 2 (p_0 = 1); a chunk (concept) starts where
  p_t >= 1/2, at most K chunks a row (K = cap * T / chunk rounded up to 8: later boundaries are dropped, which is
  causal; fixed shapes, no host sync)
  main blocks over the chunks' first vectors only ([B, K], causal, RoPE position = chunk index), then RMSNorm and
  z_scale (per channel, from 0.1: main's output enters the decoder small); no EMA smoothing (H-Net's: no loss change
  here without it, and 0.3 ms less)
  each token takes its chunk's z (which has seen tokens up to the chunk's first one), times a straight-through
  confidence (forward 1, gradient into p, so into the encoder), plus x^ -> decoder blocks -> norm -> tied head.
Training adds the ratio loss that pulls the boundary rate to 1 / chunk. Every output at position t depends on
tokens <= t only, so its CE is an exact NLL, comparable with an AR model's.

DEV round 27 (T4 x2 fp16, kaen-data-v2, 7161 steps of 32 x 256, seed 1338, qk_norm / lr 4e-3 / decay 0.4): AR
d384 x 6 (22.0M) 3.8170 in 951 s (0.133 s/step, 1.61 GB) vs enc 2 + main 8 + dec 2, chunk 4, no value residual, a
router Linear, main's output added as it came (31.8M) 3.9208 in 1,174 s (0.164 s/step, 2.67 GB): +0.104 (+0.228 at
step 1500).
Local RTX 3060 probes (kaen-data-v1, 1500 steps of 32 x 256, the same recipe, fp16; val at 1500; AR 6 blocks 4.1586,
AR 5 blocks 4.1853; noise about +-0.005): that NCM 4.3643; + value residual 4.2532; enc 1 + dec 3 4.2241; + RMSNorm
and a 0.1 scale on main's output 4.1954; main 8 -> 2 4.1993, -> 1 4.2123 (main's worth saturates at 1-2 blocks);
enc 1 + main 1 + dec 4 4.1704-4.1744; the router without weights 4.1689 (22.03M, as AR 6); main 0 4.1836 (main's
one block is worth ~0.015, about 0.6 of a token block, at 0.4 of its time). Within noise: chunk 2 / 3 or ~20 tokens
per chunk (ratio weight 0.01), lr 6e-3, z_scale from 0.3, main's output into every decoder block, main mixing in the
encoder's values, RoPE at main = token positions, + the previous chunk's mean at main's input. Worse: encoder 0
(4.1969). 3000 steps: AR 3.9405, this 3.9582 (+0.018), main 4 3.9568. Wall time per step of 32 x 256 (3060, fp16,
Muon): AR 99.7 ms, 1.61 GB; this 97.3 ms, 1.58 GB.
Later probes (the same setup): fixed chunks of 4 (no router) 4.1802, so the dynamic boundaries are worth ~0.011; no
smoothing 4.1678; enc 2 + dec 3 4.1739; a second main after decoder block 2 4.1848 (its own weights) / 4.1699 (main's);
enc 1 + main + dec 5 (6 token blocks) 4.1571, 4.1576 with main = encoder block 0's weights (22.03M): AR's loss and
params at 105.0 ms per step vs AR's 99.3. Main's worth shrinks as the token blocks deepen: at 22M over BPE tokens
this NCM sits on AR's loss-vs-time line, not below it. And not by its chunks: ratio weight 0 left one chunk a row
(main sees token 0 only, its output a vector for the whole row) at 4.1659, as good as any chunking; chunk 2 4.1659,
chunk 3 4.1686. Decoding (ncm_greedy, batch 1, fp16, 3060, 1500-step checkpoints): 132.5 tok/s and 642 KiB of KV at
255 tokens vs AR's 118.8 tok/s and 765 KiB (scripts/bench_ncm_decode.py).
K depends on T: train and evaluate at the same T (a prefix of a row can cap differently from the row).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils.kv_cache import KVCache
from .adaptive import AdaptiveVocab
from .blocks import RMSNorm, TransformerBlock
from .mtp import _part_loss


def ratio_loss(f: torch.Tensor, g: torch.Tensor, n: float) -> torch.Tensor:
    """H-Net's ratio loss: f = fraction of positions that start a chunk, g = mean boundary probability; its
    minimum over f = g is at 1 / n."""
    return n / (n - 1) * ((n - 1) * f * g + (1 - f) * (1 - g))


class HierarchicalNCM(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, n_heads: int, n_kv_heads: int, enc_layers: int,
                 main_layers: int, dec_layers: int, chunk: float = 4.0, ratio_weight: float = 0.03,
                 max_seq_len: int = 1024, qk_norm: bool = True, ce_chunk: int = 2048, value_residual: bool = False,
                 cap: float = 1.25, plan_weight: float = 0.0, plan_window: int = 4, plan_dim: int = 128,
                 window: int = 0, pool: bool = False, adaptive_cutoffs: list[int] | None = None, adaptive_div: int = 2,
                 moe_experts: int = 0, moe_top_k: int = 2, concept_route: bool = False):
        super().__init__()
        # value_residual (as MTPLM's): the encoder's blocks 1.. and every decoder block mix in encoder block 0's
        # values of the same tokens; main blocks 1.. mix in main block 0's values of the same chunks
        blocks = lambda n, first, moe=None: nn.ModuleList(TransformerBlock(  # noqa: E731
            d_model, n_heads, 0.0, max_seq_len, n_kv_heads, qk_norm, value_residual and (l > 0 or not first), moe)
            for l in range(n))
        self.tok_emb = None if adaptive_cutoffs else nn.Embedding(vocab_size, d_model)
        # under "layers.": make_optimizer puts their matrices on Muon, as MTPLM's blocks
        self.layers = nn.ModuleDict({"enc": blocks(enc_layers, True), "main": blocks(main_layers, True),
                                     "dec": blocks(dec_layers, enc_layers == 0,
                                                   (moe_experts, moe_top_k, 0) if moe_experts else None)})
        self.norm = RMSNorm(d_model)
        self.z_scale = nn.Parameter(torch.full((d_model,), 0.1))
        self.lm_head = None if adaptive_cutoffs else nn.Linear(d_model, vocab_size, bias=False)
        # plan_weight > 0: training adds plan_weight * InfoNCE between each chunk's main output and the mean embedding
        # of the plan_window tokens after the chunk's start, against every other chunk of the batch (plan_targets)
        self.plan = nn.ModuleDict({"q": nn.Linear(d_model, plan_dim, bias=False),
                                   "t": nn.Linear(d_model, plan_dim, bias=False)}) if plan_weight else None
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
        if adaptive_cutoffs:  # a two-level output (kaen/models/adaptive.py), made after the init above keeps its own
            self.vocab = AdaptiveVocab(vocab_size, d_model, adaptive_cutoffs, adaptive_div)
        else:
            self.vocab, self.lm_head.weight = None, self.tok_emb.weight
        self.chunk, self.cap, self.ratio_weight, self.ce_chunk = chunk, cap, ratio_weight, ce_chunk
        self.plan_weight, self.plan_window = plan_weight, plan_window
        self.window = window  # > 0: encoder and decoder blocks attend to the last `window` tokens only; main sees all
        self.pool = pool  # main's input for chunk k also gets the mean encoder output over chunk k - 1 (causal)
        # concept_route (decoder MoE): the routers read the token's chunk's main output (unit RMS), not the token
        assert not concept_route or moe_experts, "concept_route needs moe_experts"
        self.concept_route = concept_route
        self.last, self.stats = {}, {}

    @staticmethod
    def _run(blocks, h: torch.Tensor, v1: torch.Tensor | None = None, **kw):
        """blocks over h -> (h, v1): v1 = the first block's values unless given (value_residual)."""
        for blk in blocks:
            h, kv = blk(h, return_kv=True, **kw, **({"v1": v1} if blk.attn.v_lambda is not None else {}))
            v1 = kv[1] if v1 is None else v1
        return h, v1

    def _trunk(self, x: torch.Tensor, boundary: torch.Tensor | None = None):
        """x [B, T] -> (normed decoder output [B, T, d], p [B, T] fp32, boundaries [B, T] bool, after the cap,
        main's output [B, K, d] (unit RMS), each chunk's start position [B, K] (-1: no chunk in that slot)).
        boundary: forced chunk starts (tests); position 0 always starts one."""
        B, T = x.shape
        pos = torch.arange(T, device=x.device)
        tok = {"is_causal": True, "position_ids": pos}
        if self.window:
            tok["attn_mask"] = (pos[:, None] >= pos) & (pos[:, None] - pos < self.window)
        xh, v1 = self._run(self.layers["enc"], self.embed(x), **tok)
        d = xh.shape[-1]
        xn = F.rms_norm(xh, (d,), eps=1e-6)  # unit RMS, in xh's dtype
        cos = (xn[:, 1:] * xn[:, :-1]).sum(-1, dtype=torch.float32) / d
        p = torch.cat([cos.new_ones(B, 1), ((1 - cos) / 2).clamp(0, 1)], 1)
        b = (p >= 0.5) if boundary is None else boundary.clone()
        b[:, 0] = True
        K = min(T, math.ceil(T * self.cap / self.chunk / 8) * 8)
        cid = b.long().cumsum(1) - 1
        b, cid = b & (cid < K), cid.clamp_max(K - 1)  # each position's chunk; boundaries past the K-th dropped
        put = torch.where(b, cid + torch.arange(B, device=x.device)[:, None] * K, B * K).flatten()  # B * K: a spare
        z = xh.new_zeros(B * K + 1, d).index_copy(0, put, xh.flatten(0, 1))[:-1].view(B, K, d)
        if self.pool:  # per-chunk sums over its positions, then chunk k takes chunk k - 1's mean
            seg = (cid + torch.arange(B, device=x.device)[:, None] * K).flatten()
            tot = xh.new_zeros(B * K, d, dtype=torch.float32).index_add_(0, seg, xh.flatten(0, 1).float())
            cnt = torch.zeros(B * K, device=x.device).index_add_(0, seg, torch.ones_like(seg, dtype=torch.float32))
            mean = (tot / cnt.clamp_min(1)[:, None]).view(B, K, d)
            z = z + F.pad(mean[:, :-1], (0, 0, 1, 0)).to(z.dtype)
        starts = torch.full((B * K + 1,), -1, device=x.device).index_copy(0, put, pos.repeat(B))[:-1].view(B, K)
        z = self._run(self.layers["main"], z, is_causal=True, position_ids=torch.arange(K, device=x.device))[0]
        zn = F.rms_norm(z, (d,), eps=1e-6)
        z = zn * self.z_scale.to(z.dtype)
        up = z.gather(1, cid[..., None].expand(-1, -1, d))
        c = torch.where(b, p, 1 - p)
        h = up * (c + (1 - c).detach())[..., None].to(up.dtype) + xh  # straight-through: x 1, grad into p
        if self.concept_route:
            tok["route"] = zn.gather(1, cid[..., None].expand(-1, -1, d))
        h = self._run(self.layers["dec"], h, v1, **tok)[0]
        return self.norm(h), p, b, zn, starts

    @staticmethod
    def plan_targets(emb, ids: torch.Tensor, starts: torch.Tensor, W: int) -> torch.Tensor:
        """ids [B, T + 1], starts [B, K] -> [B, K, d]: the mean embedding of ids[s + 1 .. s + W] (those that exist)
        for each chunk start s; 0 for an empty slot (s = -1)."""
        T = ids.shape[1] - 1
        idx = starts[..., None] + 1 + torch.arange(W, device=ids.device)  # [B, K, W]
        ok = (starts[..., None] >= 0) & (idx <= T)
        e = emb(ids.gather(1, idx.clamp(0, T).flatten(1)).view(idx.shape)) * ok[..., None]
        return e.sum(2) / ok.sum(2, keepdim=True).clamp_min(1)

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        return self.vocab.embed(ids) if self.vocab is not None else self.tok_emb(ids)

    def hidden(self, x: torch.Tensor, boundary: torch.Tensor | None = None) -> torch.Tensor:
        return self._trunk(x, boundary)[0]

    def forward(self, ids: torch.Tensor, boundary: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """ids [B, T + 1] -> (CE + ratio_weight * ratio loss in training, the CE alone in eval; accuracy).
        As MTPLM: self.last = {"main": (CE, accuracy)} (the trainer's evaluate); self.stats = {"tokens_per_chunk"}."""
        target = ids[:, 1:].flatten()
        h, p, b, zn, starts = self._trunk(ids[:, :-1], boundary)
        if self.vocab is not None:
            loss, hits = self.vocab.loss(h.flatten(0, 1), target, self.ce_chunk, _part_loss)
        else:
            loss, hits = _part_loss(h.flatten(0, 1), self.lm_head.weight, target, self.ce_chunk)
        ce, ratio = loss / len(target), ratio_loss(b.float().mean(), p.mean(), self.chunk)
        acc = hits.float().mean()
        self.last, self.stats = {"main": (ce.detach(), acc.detach())}, {"tokens_per_chunk": b.numel() / b.sum()}
        if not self.training:
            return ce, acc
        loss = ce + self.ratio_weight * ratio
        if self.plan is not None:  # InfoNCE: log N - nce is a lower bound on I(chunk state; its next tokens)
            ok = starts >= 0
            tgt = self.plan_targets(self.embed, ids, starts, self.plan_window).detach()
            q = F.normalize(self.plan["q"](zn[ok]).float(), dim=-1)
            k = F.normalize(self.plan["t"](tgt[ok].to(zn.dtype)).float(), dim=-1)
            nce = F.cross_entropy(q @ k.T / 0.1, torch.arange(len(q), device=q.device))
            self.stats.update(plan_nce=nce.detach(), plan_mi=math.log(len(q)) - nce.detach())
            loss = loss + self.plan_weight * nce
        return loss, acc


def _step(blocks, x: torch.Tensor, start: int, cache: KVCache, v1: torch.Tensor | None = None):
    """blocks over x at positions start.. (cache: exactly 0 .. start-1, appended to) -> (x, v1): v1 = the first
    block's values of these tokens unless given (value_residual)."""
    T = x.shape[1]
    pos = torch.arange(start, start + T, device=x.device)
    mask = torch.ones(T, start + T, dtype=torch.bool, device=x.device).tril(start) if start and T > 1 else None
    for l, blk in enumerate(blocks):
        x, kv = blk(x, attn_mask=mask, is_causal=start == 0, position_ids=pos, past_kv=cache.get(l) if start else None,
                    return_kv=True, **({"v1": v1} if blk.attn.v_lambda is not None else {}))
        cache.append(l, kv)
        v1 = kv[1] if v1 is None else v1
    return x, v1


@torch.no_grad()
def _greedy(model: HierarchicalNCM, h: torch.Tensor) -> torch.Tensor:
    x = model.norm(h)
    return (model.vocab.log_probs(x) if model.vocab is not None else model.lm_head(x)).argmax(-1)


def ncm_greedy(model: HierarchicalNCM, prompt: torch.Tensor, max_new: int) -> tuple[torch.Tensor, dict]:
    """prompt [1, P] -> ([1, max_new] greedy tokens, stats). Per new token: the encoder and decoder blocks on it,
    the main blocks only when it starts a chunk. The outputs equal model.hidden's argmax over the final sequence
    (prompt + output[:-1], its K from that length)."""
    assert not model.window and not model.pool and not model.concept_route, "ncm_greedy: no window / pool / concept_route"
    P = prompt.shape[1]
    L = P + max_new - 1
    K = min(L, math.ceil(L * model.cap / model.chunk / 8) * 8)
    d = model.z_scale.shape[0]
    caches = {k: KVCache(len(model.layers[k])) for k in ("enc", "main", "dec")}
    xh, v1 = _step(model.layers["enc"], model.embed(prompt), 0, caches["enc"])
    xn = F.rms_norm(xh, (d,), eps=1e-6)
    cos = (xn[:, 1:] * xn[:, :-1]).sum(-1, dtype=torch.float32) / d
    p = torch.cat([cos.new_ones(1, 1), ((1 - cos) / 2).clamp(0, 1)], 1)
    b = p >= 0.5
    b[:, 0] = True
    cid = b.long().cumsum(1) - 1
    b, cid = b & (cid < K), cid.clamp_max(K - 1)
    n = int(b.sum())
    z = _step(model.layers["main"], xh[b][None], 0, caches["main"])[0]
    z = F.rms_norm(z, (d,), eps=1e-6) * model.z_scale.to(z.dtype)
    up = z.gather(1, cid[..., None].expand(-1, -1, d))
    c = torch.where(b, p, 1 - p)
    h = _step(model.layers["dec"], up * (c + (1 - c))[..., None].to(up.dtype) + xh, 0, caches["dec"], v1)[0]
    zcur, xprev = z[:, -1:], xn[:, -1:]
    out = [_greedy(model, h[:, -1:])]
    for t in range(P, L):
        xh, v1 = _step(model.layers["enc"], model.embed(out[-1]), t, caches["enc"])
        xn = F.rms_norm(xh, (d,), eps=1e-6)
        p = ((1 - (xn * xprev).sum(-1, dtype=torch.float32) / d) / 2).clamp(0, 1)
        new = bool(p >= 0.5) and n < K
        if new:  # one host sync per token: the branch
            z = _step(model.layers["main"], xh, n, caches["main"])[0]
            zcur, n = F.rms_norm(z, (d,), eps=1e-6) * model.z_scale.to(z.dtype), n + 1
        c = p if new else 1 - p
        h = _step(model.layers["dec"], zcur * (c + (1 - c))[..., None].to(zcur.dtype) + xh, t, caches["dec"], v1)[0]
        out.append(_greedy(model, h))
        xprev = xn
    kv = sum(t.numel() * t.element_size() for c in caches.values() for kvl in c.layers if kvl for t in kvl)
    return torch.cat(out, 1), {"chunks": n, "kv_bytes": kv, "K": K}
