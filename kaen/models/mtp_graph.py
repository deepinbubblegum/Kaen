"""Static-shape decoding for MTPLM, replayed as CUDA graphs: the same greedy outputs as ar_greedy /
speculative_greedy, without the per-kernel Python launch cost that dominates batch-1 decoding of a small model.
AR and speculative use the same engine, so the speed-up between them is a fair one.

Static shapes:
- KV caches are preallocated [1, H_kv, S, Dh] buffers (S = max_len, default model.max_seq_len). Each step writes its keys / values
  at their absolute positions and attends over all S slots with an additive bias "0 where slot <= query position,
  -inf elsewhere", so stale slots (rejected drafts, an earlier prompt) are never read and the step's shapes never
  change.
- Per forward, not per block: the bias and the RoPE cos / sin at the forward's positions are built once and shared
  by all its blocks. RMSNorm runs as one fused F.rms_norm; q_norm and k_norm run as one call over the q and k heads.
- GQA without repeat_interleave: the G query heads that share a KV head are folded into the query length
  ([1, H_kv, G*T, Dh] against [1, H_kv, S, Dh]), which any SDPA backend runs (T4 has no Flash for enable_gqa).
- Speculative step: MTP module k recomputes a fixed window of the last D + k positions every step (D = draft
  depth). That covers every position whose inputs changed since its last step (at most D + 1 new tokens, plus
  the k - 1 positions that read drafts), so no data-dependent lengths are left. The verify forward checks D + 1 tokens.
- Every count the host would need (position n, accepted a) lives on the device; the host reads back only to see
  whether max_new is reached.

Precision: dtype=None runs in the weights' dtype (fp32). dtype=fp16 / bf16 reproduces autocast's precision
(16-bit linear / attention, fp32 residual stream and norms in the trunk) with 16-bit weight copies made once,
instead of autocast casting every weight inside every step. The fused norms reduce in another order than RMSNorm, so
the results are not bit-equal to the eager model's (fp32: ~1e-5 apart; 16-bit: as far from fp32 as autocast is).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import Attention, RMSNorm
from .mtp import MTPLM, DraftHead, _pick


class StaticDecoder:
    """Greedy decoder for one configuration; call it with a prompt [1, P].

    speculative=False: plain AR, returns tokens [1, max_new] (= ar_greedy).
    speculative=True: self-speculative with the first draft_k MTP modules, returns (tokens, stats) like
    speculative_greedy (stats: "accepted" and "draft_tokens" per verify forward).
    cuda_graph: replay captured CUDA graphs (default: on CUDA); False runs the same static steps eagerly.
    """

    def __init__(self, model: MTPLM, max_new: int, *, speculative: bool = False, draft_k: int | None = None,
                 repetition_penalty: float = 1.0, draft_vocab: torch.Tensor | None = None,
                 dtype: torch.dtype | None = None, cuda_graph: bool | None = None, max_len: int | None = None):
        self.m, self.N, self.pen = model, max_new, repetition_penalty
        dev = self.dev = model.lm_head.weight.device
        self.graph = dev.type == "cuda" if cuda_graph is None else cuda_graph
        assert not self.graph or dev.type == "cuda", "CUDA graphs need the model on CUDA"
        self.mods = model.mtp[: len(model.mtp) if draft_k is None else draft_k] if speculative else []
        self.spec, self.D = speculative, len(self.mods)
        assert not speculative or self.D >= 1, "speculative decoding needs at least one MTP module"
        wdt = model.lm_head.weight.dtype
        self.cd = cd = dtype or wdt  # compute dtype of linear layers / attention / KV
        self.hdt = model.tok_emb.weight.dtype  # trunk residual stream
        self.lin_w = {m: m.weight.to(cd) for m in model.modules() if isinstance(m, nn.Linear)}
        self.V, self.S = model.lm_head.out_features, min(max_len or model.max_seq_len, model.max_seq_len)
        a0 = model.layers[0].attn
        self.G = a0.n_heads // a0.n_kv_heads
        self.Sp = -(-self.S // 16) * 16  # bias row stride: mem-efficient SDPA pads (copies) a bias that isn't 16-aligned
        self.arSp = torch.arange(self.Sp, device=dev)
        blocks = [*model.layers, *(m.block for m in model.mtp)]
        rope, half = a0.rope, a0.head_dim // 2
        assert all(torch.equal(b.attn.rope.cos, rope.cos) for b in blocks), "one RoPE table for every block"
        # RoPE runs in q / k's dtype there: fp32 after the qk_norm weight (fp32 parameter), else the compute dtype
        rdt = torch.promote_types(cd, a0.q_norm.weight.dtype) if a0.q_norm is not None else cd
        self.cos = rope.cos.to(rdt)
        self.sin = torch.cat([-rope.sin[:, :half], rope.sin[:, half:]], -1).to(rdt)  # rotate_half's sign, for roll
        self.qk_w = {b.attn: torch.cat([b.attn.q_norm.weight.expand(b.attn.n_heads, -1),
                                        b.attn.k_norm.weight.expand(b.attn.n_kv_heads, -1)])
                     for b in blocks if b.attn.q_norm is not None}
        assert all(b.attn.q_norm.eps == b.attn.k_norm.eps for b in blocks if b.attn.q_norm is not None)
        kv = lambda: (torch.zeros(1, a0.n_kv_heads, self.S, a0.head_dim, dtype=cd, device=dev),  # noqa: E731
                      torch.zeros(1, a0.n_kv_heads, self.S, a0.head_dim, dtype=cd, device=dev))
        self.kv = [kv() for _ in model.layers]
        self.kv_m = [kv() for _ in self.mods]
        L = lambda *x: torch.zeros(*x, dtype=torch.long, device=dev)  # noqa: E731
        self.n, self.o, self.s = L(1), L(1), L(1)  # last real position / index of the pending token in out / step
        self.seen = torch.zeros(self.V, dtype=torch.bool, device=dev)
        self.out = L(max_new + 2 * self.D + 2)
        if speculative:
            d = model.tok_emb.embedding_dim
            self.head = DraftHead(model, draft_vocab, dev, cd)
            self.H = [torch.zeros(1, self.S, d, dtype=self.hdt, device=dev)] + \
                     [torch.zeros(1, self.S, d, dtype=cd if dtype else self.hdt, device=dev) for _ in self.mods]
            self.toks = L(self.S + self.D + 2)  # t_0 .. t_{n+1}, then the drafts
            self.seen_d = torch.zeros(self.head.K + 1, dtype=torch.bool, device=dev)
            self.dseen = torch.zeros_like(self.seen_d)
            self.win = [torch.arange(self.D + k, device=dev) for k in range(1, self.D + 1)]
            self.arD1 = torch.arange(self.D + 1, device=dev)
            logs = max_new + self.D + 2  # every step commits >= 1 token (+ the warm-up steps before the first decode)
            self.acc_log, self.draft_log = L(logs), L(logs, self.D)
        else:
            self.tok = L(1)
        self.w_head = self.lin_w[model.lm_head]
        self.graphs = None

    # ------------------------------------------------------------------ static forward pieces
    def _lin(self, mod: nn.Linear, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x.to(self.cd), self.lin_w[mod])

    @staticmethod
    def _norm(n: RMSNorm, x: torch.Tensor) -> torch.Tensor:
        """RMSNorm.forward as one fused kernel. A 16-bit x is normalized in fp32, rounded to its dtype, then scaled by
        the fp32 weight (two kernels): RMSNorm's rounding points under autocast."""
        if x.dtype == n.weight.dtype:
            return F.rms_norm(x, (x.shape[-1],), n.weight, n.eps)
        return F.rms_norm(x, (x.shape[-1],), eps=n.eps) * n.weight

    def _qk_norm(self, a: Attention, qk: torch.Tensor) -> torch.Tensor:
        """q_norm on the H query heads and k_norm on the H_kv key heads of qk [B, T, H + H_kv, Dh], in one call."""
        return F.rms_norm(qk, (a.head_dim,), eps=a.q_norm.eps) * self.qk_w[a]

    @staticmethod
    def _rope(qk: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """RoPE.rotate on [B, T, heads, Dh]: roll by Dh / 2 = rotate_half up to its sign, which sin carries."""
        return qk * cos + qk.roll(qk.shape[-1] // 2, -1) * sin

    def _ctx(self, pos: torch.Tensor):
        """What every block of one forward at positions pos [T] shares: RoPE cos / sin [T, 1, Dh] and the attention
        bias [G*T, S] (rows g*T + t: the GQA fold of _block)."""
        bias = torch.zeros(self.G * pos.shape[0], self.Sp, dtype=self.cd, device=self.dev)
        bias.masked_fill_(self.arSp > pos.repeat(self.G)[:, None], float("-inf"))
        return self.cos.index_select(0, pos)[:, None], self.sin.index_select(0, pos)[:, None], bias[:, : self.S]

    def _block(self, blk, x: torch.Tensor, pos: torch.Tensor, kv, ctx) -> torch.Tensor:
        """TransformerBlock at absolute positions pos [T] over the static cache kv; ctx = _ctx(pos)."""
        a, (cos, sin, bias) = blk.attn, ctx
        B, T, C = x.shape
        H, Hkv, Dh = a.n_heads, a.n_kv_heads, a.head_dim
        qkv = self._lin(a.qkv, self._norm(blk.norm1, x)).view(B, T, H + 2 * Hkv, Dh)
        qk, v = qkv[:, :, : H + Hkv], qkv[:, :, H + Hkv :]
        if a.q_norm is not None:
            qk = self._qk_norm(a, qk)
        q, k = self._rope(qk, cos, sin).transpose(1, 2).split([H, Hkv], 1)
        kv[0].index_copy_(2, pos, k.to(self.cd))
        kv[1].index_copy_(2, pos, v.transpose(1, 2))
        # query heads j*G .. j*G+G-1 share KV head j (as repeat_interleave): fold them into rows; one cast + layout copy
        q = q.to(self.cd, memory_format=torch.contiguous_format).reshape(B, Hkv, self.G * T, Dh)
        y = F.scaled_dot_product_attention(q, kv[0], kv[1], attn_mask=bias)
        y = y.reshape(B, Hkv, self.G, T, Dh).reshape(B, H, T, Dh).transpose(1, 2).reshape(B, T, C)
        x = x + self._lin(a.out, y)
        h, mlp = self._norm(blk.norm2, x), blk.mlp
        return x + self._lin(mlp.w_down, F.silu(self._lin(mlp.w_gate, h)) * self._lin(mlp.w_up, h))

    def _trunk(self, ids: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        x, ctx = self.m.tok_emb(ids)[None], self._ctx(pos)
        for blk, kv in zip(self.m.layers, self.kv):
            x = self._block(blk, x, pos, kv, ctx)
        return x

    def _main_logits(self, h: torch.Tensor) -> torch.Tensor:
        return F.linear(self._norm(self.m.norm, h).to(self.cd), self.w_head)

    def _module(self, k: int, pos: torch.Tensor) -> torch.Tensor:
        """h^k at positions pos from h^{k-1} there and tokens t_{pos+k}; writes H[k] and module k's cache."""
        m = self.mods[k - 1]
        e = self.m.tok_emb(self.toks.index_select(0, pos + k))[None]
        x = self._lin(m.proj, torch.cat([self._norm(m.h_norm, self.H[k - 1].index_select(1, pos)), self._norm(m.e_norm, e)], -1))
        h = self._block(m.block, x, pos, self.kv_m[k - 1], self._ctx(pos))
        self.H[k].index_copy_(1, pos, h.to(self.H[k].dtype))
        return h

    # ------------------------------------------------------------------ AR
    def _ar_step(self):
        self.seen.index_fill_(0, self.tok, True)
        pos = self.n + 1
        nxt = _pick(self._main_logits(self._trunk(self.tok, pos))[0], self.seen, self.pen)  # [1]
        self.o.add_(1)
        self.out.index_copy_(0, self.o, nxt)
        self.tok.copy_(nxt)
        self.n.add_(1)

    # ------------------------------------------------------------------ speculative step pieces
    def _begin(self):
        self.dseen.copy_(self.seen_d)
        self.dseen.index_fill_(0, self.head.slots(self.toks.index_select(0, self.n + 1)), True)

    def _window(self, k: int):
        self._module(k, (self.n + 1 - self.D - k + self.win[k - 1]).clamp_min(0))  # last D + k positions .. n

    def _draft(self, k: int):
        h = self._norm(self.mods[k - 1].out_norm, self.H[k].index_select(1, self.n))
        tok, slot = self.head.pick(h, self.dseen, self.pen)
        self.toks.index_copy_(0, self.n + 1 + k, tok.view(1))
        self.dseen.index_fill_(0, slot.view(-1), True)

    def _verify(self):
        """Check t_{n+1} and the drafts in one forward. Commits on the device."""
        D, V, K = self.D, self.V, self.head.K
        vpos = self.n + 1 + self.arD1
        v_in = self.toks.index_select(0, vpos)  # t_{n+1}, drafts
        hv = self._trunk(v_in, vpos)
        self.H[0].index_copy_(1, vpos, hv.to(self.hdt))
        onehot = torch.zeros(D + 1, V, dtype=torch.int32, device=self.dev).scatter_(1, v_in[:, None], 1)
        seen_j = self.seen | (onehot.cumsum(0) > 0)  # [D+1, V]: history of each checked position
        g = _pick(self._main_logits(hv)[0], seen_j, self.pen)  # main's choice for t_{n+2} .. t_{n+2+D}
        a = (g[:D] == v_in[1:]).int().cumprod(0).sum().view(1)
        self.out.index_copy_(0, self.o + self.arD1, v_in)
        self.seen.copy_(seen_j.index_select(0, a)[0])
        self.seen_d.index_fill_(0, torch.where(self.arD1 <= a, self.head.slots(v_in), K), True)
        self.acc_log.index_copy_(0, self.s, a)
        self.draft_log.index_copy_(0, self.s, v_in[None, 1:])
        p = g.index_select(0, a)
        self.o.add_(a + 1)
        self.n.add_(a + 1)
        self.s.add_(1)
        self.toks.index_copy_(0, self.n + 1, p)
        self.out.index_copy_(0, self.o, p)

    def _segments(self) -> dict:
        """The step's pieces, captured as one CUDA graph."""
        if not self.spec:
            return {"ar": [self._ar_step]}
        draft = [f for k in range(1, self.D + 1) for f in (lambda k=k: self._window(k), lambda k=k: self._draft(k))]
        return {"step": [self._begin, *draft, self._verify]}

    def _build(self):
        segs = self._segments()
        if not self.graph:
            self.graphs = {name: (lambda fns=fns: [f() for f in fns]) for name, fns in segs.items()}
            return
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):  # warm up the kernels (and cuBLAS workspaces) off the capture
            for fns in segs.values():
                for f in fns:
                    f()
        torch.cuda.current_stream().wait_stream(side)
        self.graphs = {}
        for name, fns in segs.items():
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for f in fns:
                    f()
            self.graphs[name] = g.replay

    # ------------------------------------------------------------------ decoding
    def _prefill(self, prompt: torch.Tensor):
        P = prompt.shape[1]
        assert P + self.N + 2 * self.D + 1 <= self.S, "max_seq_len too short for prompt + max_new + drafts"
        ids = prompt[0]
        pos = torch.arange(P, device=self.dev)
        self.seen.zero_().index_fill_(0, ids, True)
        h0 = self._trunk(ids, pos)
        first = _pick(self._main_logits(h0[:, -1:])[0], self.seen, self.pen)  # [1]
        self.n.fill_(P - 1)
        self.o.zero_()
        self.out.index_copy_(0, self.o, first)
        if not self.spec:
            self.tok.copy_(first)
            return
        self.H[0][:, :P] = h0.to(self.hdt)
        self.toks[:P] = ids
        self.toks[P : P + 1] = first
        for k in range(1, self.D + 1):  # module caches over the prompt (positions past n+1-k get redone)
            self._module(k, pos)
        self.seen_d.zero_().index_fill_(0, self.head.slots(ids), True)
        self.s.zero_()

    @torch.no_grad()
    def __call__(self, prompt: torch.Tensor):
        with torch.autocast(self.dev.type, enabled=False):  # precision is explicit (self.cd)
            if self.graphs is None:
                self._prefill(prompt)  # any state will do for the warm-up / capture
                self._build()
            self._prefill(prompt)
            return self._decode()

    def _decode(self):
        """The step loop after _prefill (graph replays; autocast off)."""
        if not self.spec:
            for _ in range(self.N - 1):
                self.graphs["ar"]()
            return self.out[: self.N].clone()[None]
        done = 1
        while done < self.N:  # each step commits 1 .. D+1 tokens: read o back only when it may be done
            # ceil(left / (D+1)) steps cannot reach max_new before their last one starts
            for _ in range(-(-(self.N - done) // (self.D + 1))):
                self.graphs["step"]()
            done = int(self.o) + 1
        n = int(self.s)
        stats = {"accepted": self.acc_log[:n].tolist(), "draft_tokens": self.draft_log[:n].tolist()}
        return self.out[: self.N].clone()[None], stats
