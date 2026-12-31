"""Static-shape greedy decoding for HierarchicalNCM, replayed as CUDA graphs with StaticDecoder's pieces (_block,
_ctx, _attend, the 16-bit weight copies): the tokens of ncm_greedy without the per-kernel launch cost that dominates
batch-1 decoding of a small model, so it compares with StaticDecoder's AR on the same footing.

Pieces: "enc" (embedding, encoder blocks, the router: does the token start a chunk), "main" (the main blocks on it,
its chunk's output) and "dec" (decoder blocks, head, argmax). Whether "main" runs is the one data-dependent choice,
and eager PyTorch captures no conditional graph nodes, so the host reads the flag: "enc" itself copies 2 * position +
flag (one int64) to pinned host memory and the host spins on it (no event, no stream sync). One graph per token, as
StaticDecoder's AR step: "de" = dec of this token + enc of the next, with "main" before it on a chunk start.

Batch-1 decoding of a small model is bound by kernel count (a block is 26 small kernels; 3060: ~2 us each), so a
token's step keeps only what changes the tokens:
- one RoPE / attention-bias context per token, as AR's step (enc and dec of a token share its position);
- the router's straight-through factor c + (1 - c) is exactly 1 in fp32 for c in [0, 1] (1 - c is exact for
  c >= 1/2, Sterbenz; else within 2^-25 of 1 - c, and the sum rounds to 1), so the chunk output enters as is;
- the flag test is one comparison (THR).
3060, 22M checkpoints at 1500 steps, 64 + 192 tokens: 152 kernels per token (+ main's 36 on ~12% of tokens) vs AR's
172; the decode loop 392 vs 420 us per token (scripts/bench_ncm_decode.py for tok/s with the prefill).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mtp_graph import StaticDecoder
from .ncm import HierarchicalNCM

THR = 2.0 ** -25  # ncm_greedy's chunk start p = ((1 - cos) / 2).clamp(0, 1) >= 0.5, in fp32, is exactly cos <= THR


class NCMStaticDecoder(StaticDecoder):
    """Greedy decoder of a HierarchicalNCM; call it with a prompt [1, P] -> ([1, max_new] tokens, {"chunks", "K"}),
    as ncm_greedy. dtype / cuda_graph / max_len: as StaticDecoder's (max_len: KV slots, default the RoPE table)."""

    def __init__(self, model: HierarchicalNCM, max_new: int, *, dtype: torch.dtype | None = None,
                 cuda_graph: bool | None = None, max_len: int | None = None):
        assert not model.window and not model.pool and model.vocab is None, "NCMStaticDecoder: no window / pool / adaptive"
        self.m, self.N = model, max_new
        dev = self.dev = model.lm_head.weight.device
        self.graph = dev.type == "cuda" if cuda_graph is None else cuda_graph
        assert not self.graph or dev.type == "cuda", "CUDA graphs need the model on CUDA"
        self.cd = cd = dtype or model.lm_head.weight.dtype
        self.hdt = model.tok_emb.weight.dtype
        self.lin_w = {m: m.weight.to(cd) for m in model.modules() if isinstance(m, nn.Linear)}
        self.stacks = {k: list(model.layers[k]) for k in ("enc", "main", "dec")}
        blocks = [b for s in self.stacks.values() for b in s]
        a0 = blocks[0].attn
        rope, half = a0.rope, a0.head_dim // 2
        assert all(torch.equal(b.attn.rope.cos, rope.cos) for b in blocks), "one RoPE table for every block"
        self.S = min(max_len or rope.cos.shape[0], rope.cos.shape[0])
        self.G = a0.n_heads // a0.n_kv_heads
        self.arS = torch.arange(self.S, device=dev)
        self.cos = rope.cos.to(cd)
        self.sin = torch.cat([-rope.sin[:, :half], rope.sin[:, half:]], -1).to(cd)
        self._prep_blocks(blocks)
        # main caches one slot per chunk: at most K of any length <= S
        self.slots = {"enc": self.S, "main": min(self.S, math.ceil(self.S * model.cap / model.chunk / 8) * 8),
                      "dec": self.S}
        kv = lambda k: tuple(torch.zeros(1, a0.n_kv_heads, self.slots[k], a0.head_dim, dtype=cd, device=dev)  # noqa: E731
                             for _ in range(2))
        self.kv = {k: [kv(k) for _ in s] for k, s in self.stacks.items()}
        d = model.tok_emb.embedding_dim
        L = lambda: torch.zeros(1, dtype=torch.long, device=dev)  # noqa: E731
        self.tok, self.pos, self.n, self.K = L(), L(), L(), L()  # next input / its position / chunks so far / cap
        self.outs = torch.zeros(self.S, dtype=torch.long, device=dev)  # outs[t]: the token after position t
        h = lambda: torch.zeros(1, 1, d, dtype=self.hdt, device=dev)  # noqa: E731
        self.xh, self.xprev, self.zcur = h(), h(), h()  # this token's encoding, the last one's normed, chunk output
        self.thr = torch.full((1,), THR, device=dev)  # the router's threshold on cos; -inf once n reaches K
        self.dec_v1 = bool(self.stacks["enc"]) and bool(self.lam1)  # the decoder mixes in the encoder's v1
        self.w_head = self.lin_w[model.lm_head]
        self.box = torch.zeros(1, dtype=torch.long, pin_memory=dev.type == "cuda")  # 2 * pos + chunk start
        self.rope_cs = torch.zeros(2, 1, 1, a0.head_dim, dtype=cd, device=dev)  # this token's _ctx: cos | sin, bias
        self.bias = torch.zeros(self.G, self.S, dtype=torch.float32, device=dev)
        self.tok_ctx = (self.rope_cs[0], self.rope_cs[1], self.bias)
        self.graphs = None

    def _stack(self, k: str, x: torch.Tensor, pos: torch.Tensor, v1: torch.Tensor | None = None, ctx=None):
        """Stack k's blocks at positions pos; v1: the values its blocks mix in (value residual), its first block's
        unless given; ctx: _ctx(pos) unless given."""
        ctx = self._ctx(pos, self.slots[k]) if ctx is None else ctx
        for i, (blk, kv) in enumerate(zip(self.stacks[k], self.kv[k])):
            if i == 1 and v1 is None and self.lam1:  # read once a block needs it (a 1-block stack never does)
                v1 = self.kv[k][0][1].index_select(2, pos)
            x = self._block(blk, x, pos, kv, ctx, v1)
        return x

    def _enc_v1(self, pos: torch.Tensor) -> torch.Tensor | None:
        """The values the decoder mixes in: encoder block 0's at pos (its cache holds them as computed)."""
        return self.kv["enc"][0][1].index_select(2, pos) if self.dec_v1 else None

    def _chunk_out(self, z: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(z, (z.shape[-1],), eps=1e-6) * self.m.z_scale.to(z.dtype)

    # ------------------------------------------------------------------ steps
    def _enc_step(self):
        """The token at pos: its context (tok_ctx, for dec too), embedding, encoder blocks, router; 2 * pos + (starts
        a chunk) to the host."""
        torch.index_select(self.cos, 0, self.pos, out=self.rope_cs[0].view(1, -1))  # _ctx(pos), in place
        torch.index_select(self.sin, 0, self.pos, out=self.rope_cs[1].view(1, -1))
        self.bias.zero_().masked_fill_(self.arS > self.pos, float("-inf"))
        xh = self._stack("enc", self.m.tok_emb(self.tok)[None], self.pos, ctx=self.tok_ctx)
        d = xh.shape[-1]
        xn = F.rms_norm(xh, (d,), eps=1e-6)
        cos = (xn * self.xprev).sum(-1, dtype=torch.float32) / d  # ncm_greedy's, bit for bit
        # p >= 0.5 is fl(1 - cos) >= 1 (x 0.5 and the clamp are exact there): cos <= 2^-25 in round-to-nearest-even
        self.box.copy_(torch.add(cos.view(1) <= self.thr, self.pos, alpha=2), non_blocking=True)  # captured D2H
        self.xh.copy_(xh)
        self.xprev.copy_(xn)

    def _main_step(self):
        self.zcur.copy_(self._chunk_out(self._stack("main", self.xh, self.n)))
        self.n.add_(1)
        self.thr.masked_fill_(self.n >= self.K, -math.inf)

    def _dec_step(self):
        """Decoder blocks at pos over the token's encoding + its chunk's output, head, argmax; pos + 1."""
        h = self._stack("dec", self.zcur + self.xh, self.pos, self._enc_v1(self.pos), self.tok_ctx)
        torch.argmax(self._main_logits(h)[0], -1, out=self.tok)
        self.outs.index_copy_(0, self.pos, self.tok)
        self.pos.add_(1)

    def _build(self):
        self.n.zero_()  # the warm-up runs main whatever the flag: slot 0, never past the cap (the next prefill resets)
        super()._build()

    def _segments(self) -> dict:
        return {"enc": [self._enc_step], "main": [self._main_step], "dec": [self._dec_step],
                "de": [self._dec_step, self._enc_step]}

    # ------------------------------------------------------------------ decoding
    def _prefill(self, prompt: torch.Tensor):
        """The prompt as ncm_greedy reads it, and the first new token."""
        P, m = prompt.shape[1], self.m
        L = P + self.N - 1
        assert max(L, P + 3) <= self.S, "max_len too short for prompt + max_new (or the capture's warm-up steps)"
        K = min(L, math.ceil(L * m.cap / m.chunk / 8) * 8)
        pos = torch.arange(P, device=self.dev)
        ctx = self._ctx(pos)
        xh = self._stack("enc", m.tok_emb(prompt[0])[None], pos, ctx=ctx)
        d = xh.shape[-1]
        xn = F.rms_norm(xh, (d,), eps=1e-6)
        cos = (xn[:, 1:] * xn[:, :-1]).sum(-1, dtype=torch.float32) / d
        b = F.pad(cos <= THR, (1, 0), value=True)  # a chunk starts at 0
        cid = b.long().cumsum(1) - 1
        b, cid = b & (cid < K), cid.clamp_max(K - 1)
        n = int(b.sum())
        z = self._chunk_out(self._stack("main", xh[b][None], torch.arange(n, device=self.dev)))
        up = z.gather(1, cid[..., None].expand(-1, -1, d))  # x the straight-through factor: exactly 1
        h = self._stack("dec", up + xh, pos, self._enc_v1(pos), ctx)
        self.outs[P - 1:P] = self._main_logits(h[:, -1:])[0].argmax(-1)
        self.tok.copy_(self.outs[P - 1:P])
        self.pos.fill_(P)
        self.n.fill_(n)
        self.K.fill_(K)
        self.thr.fill_(THR if n < K else -math.inf)
        self.xprev.copy_(xn[:, -1:])
        self.zcur.copy_(z[:, -1:])
        self.box.zero_()  # no copy in flight: int(b.sum()) synced the stream
        self.P = P

    def _flag(self, i: int) -> bool:
        """Whether decode step i's token (position P + i - 1) starts a chunk, once its enc piece has reported it."""
        want, spins = self.P + i - 1, 0
        while (v := int(self.box[0])) >> 1 != want:
            spins += 1
            if spins % 100_000 == 0:  # the copy cannot still be in flight after a sync: a lost step is a bug
                torch.cuda.synchronize(self.dev)
                assert int(self.box[0]) >> 1 == want, f"enc of position {want} never reported (box {int(self.box[0])})"
        return bool(v & 1)

    def _decode(self):
        g = self.graphs
        g["enc"]()
        for i in range(1, self.N):
            if self._flag(i):  # this token starts a chunk: its main step before its decoder
                g["main"]()
            g["de" if i < self.N - 1 else "dec"]()
        return self.outs[self.P - 1:self.P - 1 + self.N].clone()[None], {"chunks": int(self.n), "K": int(self.K)}
