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
        assert not model.window and not model.pool and not model.concept_route, \
            "NCMStaticDecoder: no window / pool / concept_route support"
        self.m, self.N, v = model, max_new, model.vocab
        emb_w = v.tables[0].weight if v is not None else model.tok_emb.weight
        dev = self.dev = emb_w.device
        self.graph = dev.type == "cuda" if cuda_graph is None else cuda_graph
        assert not self.graph or dev.type == "cuda", "CUDA graphs need the model on CUDA"
        self.cd = cd = dtype or emb_w.dtype
        self.hdt = emb_w.dtype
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
        d = model.z_scale.shape[0]
        L = lambda: torch.zeros(1, dtype=torch.long, device=dev)  # noqa: E731
        self.tok, self.pos, self.n, self.K = L(), L(), L(), L()  # next input / its position / chunks so far / cap
        self.outs = torch.zeros(self.S, dtype=torch.long, device=dev)  # outs[t]: the token after position t
        h = lambda: torch.zeros(1, 1, d, dtype=self.hdt, device=dev)  # noqa: E731
        self.xh, self.xprev, self.zcur = h(), h(), h()  # this token's encoding, the last one's normed, chunk output
        self.thr = torch.full((1,), THR, device=dev)  # the router's threshold on cos; -inf once n reaches K
        self.dec_v1 = bool(self.stacks["enc"]) and bool(self.lam1)  # the decoder mixes in the encoder's v1
        if v is None:
            self.w_head, self.emb = self.lin_w[model.lm_head], model.tok_emb
        else:  # the two-level head: its head cluster in one graph, the tails the host picks in the next
            self.w_head = v._head_weight().to(cd)
            self.w_down = [p.weight.to(cd) for p in v.projs]
            self.w_tail = [t.weight.to(cd) for t in v.tables[1:]]
            self.c0, self.lo, self.nt = v.bounds[1], v.bounds[1:-1], len(v.projs)
            self.id_of = torch.empty_like(v.rank).index_copy_(0, v.rank, torch.arange(len(v.rank), device=dev))
            with torch.no_grad():  # one gather per token, not a lookup in every cluster
                table = model.embed(torch.arange(len(v.rank), device=dev))
            self.emb = lambda ids: table[ids]  # noqa: E731
            self.hx = torch.zeros(1, d, dtype=cd, device=dev)  # the normed state the tails read
            self.hb, self.hr = torch.zeros(1, device=dev), torch.zeros(1, dtype=torch.long, device=dev)  # best so far
            self.hc = torch.zeros(self.nt, device=dev)  # the tail clusters' log-probabilities
            self.pow2 = 2 ** torch.arange(self.nt, device=dev)
            self.reads = torch.zeros(self.nt, dtype=torch.long, device=dev)
            self.hbox = torch.zeros(1, dtype=torch.long, pin_memory=dev.type == "cuda")  # pos << nt + tails to read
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
        xh = self._stack("enc", self.emb(self.tok)[None], self.pos, ctx=self.tok_ctx)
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

    def _head(self, h: torch.Tensor) -> torch.Tensor:
        """Head cluster of the two-level head on h [1, 1, d]: its best token and the tail clusters' log-probabilities
        to hx / hb / hr / hc; -> the bits of the tails that could beat that token (log p(cluster) > its)."""
        x = self.m.norm(h).to(self.cd)[0]
        lp = torch.log_softmax(F.linear(x, self.w_head).float(), -1)[0]
        b, r = lp[: self.c0].max(-1, keepdim=True)
        self.hx.copy_(x), self.hb.copy_(b), self.hr.copy_(r), self.hc.copy_(lp[self.c0:])
        return ((lp[self.c0:] > b) * self.pow2).sum()

    def _pick(self, mask: int) -> torch.Tensor:
        """The greedy token [1] given the tails in mask (any skipped tail's tokens are <= its cluster's
        log-probability <= the best head token's)."""
        best, r = self.hb, self.hr
        for i in range(self.nt):
            if mask >> i & 1:
                v, j = torch.log_softmax(F.linear(self.hx @ self.w_down[i], self.w_tail[i]).float(), -1).max(-1)
                v = self.hc[i] + v
                take = v > best
                best, r = torch.where(take, v, best), torch.where(take, j + self.lo[i], r)
                self.reads[i] += 1
        return self.id_of[r]

    def _dec_head(self):
        h = self._stack("dec", self.zcur + self.xh, self.pos, self._enc_v1(self.pos), self.tok_ctx)
        self.hbox.copy_((self.pos << self.nt) + self._head(h), non_blocking=True)  # captured D2H

    def _tail_step(self, mask: int):
        self.tok.copy_(self._pick(mask))
        self.outs.index_copy_(0, self.pos, self.tok)
        self.pos.add_(1)

    def _build(self):
        self.n.zero_()  # the warm-up runs main whatever the flag: slot 0, never past the cap (the next prefill resets)
        super()._build()

    def _segments(self) -> dict:
        if self.m.vocab is None:
            return {"enc": [self._enc_step], "main": [self._main_step], "dec": [self._dec_step],
                    "de": [self._dec_step, self._enc_step]}
        segs = {"enc": [self._enc_step], "main": [self._main_step], "dh": [self._dec_head]}
        for k in range(2**self.nt):  # t: the tails, then the next token's enc; f: the last token's tails
            segs[f"t{k}"] = [lambda k=k: self._tail_step(k), self._enc_step]
            segs[f"f{k}"] = [lambda k=k: self._tail_step(k)]
        return segs

    # ------------------------------------------------------------------ decoding
    def _prefill(self, prompt: torch.Tensor):
        """The prompt as ncm_greedy reads it, and the first new token."""
        P, m = prompt.shape[1], self.m
        L = P + self.N - 1
        warm = 2 if m.vocab is None else 2 ** (self.nt + 1)  # the steps the capture's warm-up takes
        assert max(L, P + 1 + warm) <= self.S, "max_len too short for prompt + max_new (or the capture's warm-up steps)"
        K = min(L, math.ceil(L * m.cap / m.chunk / 8) * 8)
        pos = torch.arange(P, device=self.dev)
        ctx = self._ctx(pos)
        xh = self._stack("enc", self.emb(prompt[0])[None], pos, ctx=ctx)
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
        if m.vocab is None:
            self.outs[P - 1:P] = self._main_logits(h[:, -1:])[0].argmax(-1)
        else:
            self._head(h[:, -1:])
            self.outs[P - 1:P] = self._pick(2**self.nt - 1)
            self.reads.zero_()
            self.hbox.zero_()
        self.tok.copy_(self.outs[P - 1:P])
        self.pos.fill_(P)
        self.n.fill_(n)
        self.K.fill_(K)
        self.thr.fill_(THR if n < K else -math.inf)
        self.xprev.copy_(xn[:, -1:])
        self.zcur.copy_(z[:, -1:])
        self.box.zero_()  # no copy in flight: int(b.sum()) synced the stream
        self.P = P

    def _read(self, box: torch.Tensor, want: int, bits: int) -> int:
        """The low bits of box, once a piece has reported position want in the rest (spin on pinned memory)."""
        spins = 0
        while (v := int(box[0])) >> bits != want:
            spins += 1
            if spins % 100_000 == 0:  # the copy cannot still be in flight after a sync: a lost step is a bug
                torch.cuda.synchronize(self.dev)
                assert int(box[0]) >> bits == want, f"position {want} never reported (box {int(box[0])})"
        return v & ((1 << bits) - 1)

    def _flag(self, i: int) -> bool:
        """Whether decode step i's token (position P + i - 1) starts a chunk, once its enc piece has reported it."""
        return bool(self._read(self.box, self.P + i - 1, 1))

    def _decode(self):
        g, two = self.graphs, self.m.vocab is not None
        g["enc"]()
        for i in range(1, self.N):
            if self._flag(i):  # this token starts a chunk: its main step before its decoder
                g["main"]()
            if not two:
                g["de" if i < self.N - 1 else "dec"]()
                continue
            g["dh"]()
            g[("t" if i < self.N - 1 else "f") + str(self._read(self.hbox, self.P + i - 1, self.nt))]()
        out = self.outs[self.P - 1:self.P - 1 + self.N].clone()[None]
        st = {"chunks": int(self.n), "K": int(self.K)}
        return (out, {**st, "tail_reads": self.reads.tolist()}) if two else (out, st)
