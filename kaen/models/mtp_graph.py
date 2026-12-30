"""Static-shape decoding for MTPLM, replayed as CUDA graphs: the same greedy outputs as ar_greedy /
speculative_greedy, without the per-kernel Python launch cost that dominates batch-1 decoding of a small model.
AR and speculative use the same engine, so the speed-up between them is a fair one.

Static shapes:
- KV caches are preallocated [1, H_kv, S, Dh] buffers (S = max_len, default model.max_seq_len). Each step writes its keys / values
  at their absolute positions and attends over all S slots with an additive bias "0 where slot <= query position,
  -inf elsewhere", so stale slots (rejected drafts, an earlier prompt) are never read and the step's shapes never
  change.
- Per forward, not per block: the bias and the RoPE cos / sin at the forward's positions are built once and shared
  by all its blocks. q_norm and k_norm run as one F.rms_norm call, RoPE as one call, over every head of the qkv
  output (v's results unused): contiguous at any T, so neither copies (a q / k slice is strided once T > 1).
- GQA without repeat_interleave: the G query heads that share a KV head are folded into the query length
  ([1, H_kv, T*G, Dh] against [1, H_kv, S, Dh], rows t*G + g). Attention is baddbmm + softmax + bmm on that fold
  (_attend: fp32 scores, as SDPA's kernels keep them; ~40% faster than memory-efficient SDPA on a T4 at 1-4 query
  tokens, round 11). The decoder's copies of qkv / out store the query heads in (g, j) order (head j*G + g at
  g*H_kv + j), so the folded q is a view of the qkv output's layout, and _attend writes its output [T*G, H_kv, Dh] in
  memory, the out projection's input as it is: no layout copy on either side, at any T. The trunk blocks and the
  MTP modules' windows share _block, so both attend this way.
- SwiGLU's gate and up projections run as one matmul (their weights stacked once).
- value_residual (trunk blocks 1..): v = l0 v + l1 v1 at the H_kv heads, before the cache, as in the eager blocks.
  l0 is folded into the v rows of the block's qkv copy (in fp32, before the cast); l1 v1 is one addcmul, with l1 in
  the compute dtype. v1 = block 0's values at the forward's positions, read back once per forward from block 0's
  static cache (a buffer only block 0 writes) into a tensor of its own.
- Speculative step: MTP module k recomputes a fixed window of the last D + k positions every step (D = draft
  depth). That covers every position whose inputs changed since its last step (at most D + 1 new tokens, plus
  the k - 1 positions that read drafts), so no data-dependent lengths are left. The verify forward checks D + 1 tokens.
- Every count the host would need (position n, accepted a) lives on the device; the host reads back only to see
  whether max_new is reached.

Precision: dtype=None runs in the weights' dtype (fp32). dtype=fp16 / bf16 reproduces autocast's precision
(16-bit linear / attention, fp32 residual stream and norms in the trunk) with 16-bit weight copies made once,
instead of autocast casting every weight inside every step. The joint q / k norm, RoPE by roll and the folded GQA
reduce or round in other places than the eager model, so the results are not bit-equal to it (fp32: ~1e-5 apart;
16-bit: as far from fp32 as autocast is).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import Attention, MoE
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
        assert model.vocab is None, "no AdaptiveVocab path here yet: decode adaptive_cutoffs models eagerly (ar_greedy)"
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
        self.arS = torch.arange(self.S, device=dev)
        blocks = [*model.layers, *(m.block for m in model.mtp)]
        assert not any(isinstance(b.mlp, MoE) for b in blocks), "no MoE path here yet: decode MoE models eagerly"
        rope, half = a0.rope, a0.head_dim // 2
        assert all(torch.equal(b.attn.rope.cos, rope.cos) for b in blocks), "one RoPE table for every block"
        # RoPE runs in q / k's dtype there: the compute dtype (blocks._head_norm keeps qk_norm's output in it)
        self.cos = rope.cos.to(cd)
        self.sin = torch.cat([-rope.sin[:, :half], rope.sin[:, half:]], -1).to(cd)  # rotate_half's sign, for roll
        self._prep_blocks(blocks)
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
            # window k: positions n + 1 - D - k .. n, as n + win[k - 1]
            self.win = [torch.arange(1 - self.D - k, 1, device=dev) for k in range(1, self.D + 1)]
            self.arD1 = torch.arange(self.D + 1, device=dev)
            self.arD1p1 = self.arD1 + 1
            self.true = torch.ones((), dtype=torch.bool, device=dev)
            self.tri = torch.tril_indices(self.D + 1, self.D + 1, device=dev)  # (row j, token i <= j) of seen_j
            self.miss = torch.ones(self.D + 1, dtype=torch.uint8, device=dev)  # [D] = 1: a stop after the drafts
            logs = max_new + self.D + 2  # every step commits >= 1 token (+ the warm-up steps before the first decode)
            self.acc_log, self.draft_log = L(logs), L(logs, self.D)
        else:
            self.tok = L(1)
        self.w_head = self.lin_w[model.lm_head]
        self.graphs = None

    def _prep_blocks(self, blocks: list):
        """_block's copies of each block's weights (self.lin_w: the model's Linear weights in the compute dtype; self.G):
        qkv / out with the query heads in (g, j) order (value_residual's l0 folded into the v rows, l1 kept in lam1),
        SwiGLU's gate | up stacked, qk_norm's weights joined."""
        a0 = blocks[0].attn
        H, Hkv, Dh = a0.n_heads, a0.n_kv_heads, a0.head_dim
        heads = torch.cat([torch.arange(H).view(Hkv, self.G).t().reshape(-1), torch.arange(H, H + 2 * Hkv)]).to(self.dev)
        self.qk_w, self.gate_up, self.lam1 = {}, {}, {}
        for b in blocks:  # query heads in (g, j) order: see the module docstring
            a, w, wo = b.attn, self.lin_w[b.attn.qkv], self.lin_w[b.attn.out]
            if a.v_lambda is not None:  # value residual: l0 into the v rows, l1 for _block's addcmul
                lam = a.v_lambda.detach()
                w = torch.cat([a.qkv.weight[: (H + Hkv) * Dh], lam[0] * a.qkv.weight[(H + Hkv) * Dh :]]).detach().to(self.cd)
                self.lam1[a] = lam[1].to(self.cd)
            self.lin_w[a.qkv] = w.view(H + 2 * Hkv, Dh, -1)[heads].reshape(w.shape)
            self.lin_w[a.out] = wo.view(-1, H, Dh)[:, heads[:H]].reshape(wo.shape)
            self.gate_up[b] = torch.cat([self.lin_w.pop(b.mlp.w_gate), self.lin_w.pop(b.mlp.w_up)])
            if a.q_norm is not None:  # v's heads: weight 1 (their norm is computed, never used)
                assert a.q_norm.eps == a.k_norm.eps
                self.qk_w[a] = torch.cat([a.q_norm.weight.expand(H, -1), a.k_norm.weight.expand(Hkv, -1),
                                          torch.ones_like(a.k_norm.weight).expand(Hkv, -1)]).detach().to(self.cd)

    # ------------------------------------------------------------------ static forward pieces
    def _lin(self, mod: nn.Linear, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x.to(self.cd), self.lin_w[mod])

    def _qk_norm(self, a: Attention, qkv: torch.Tensor) -> torch.Tensor:
        """q_norm on the H query heads and k_norm on the H_kv key heads of qkv [B, T, H + 2 H_kv, Dh], in one call
        (on v's heads too: unused); blocks._head_norm's rounding, weight in the compute dtype."""
        return F.rms_norm(qkv, (a.head_dim,), eps=a.q_norm.eps) * self.qk_w[a]

    @staticmethod
    def _rope(qk: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """RoPE.rotate on [B, T, heads, Dh]: roll by Dh / 2 = rotate_half up to its sign, which sin carries."""
        return qk * cos + qk.roll(qk.shape[-1] // 2, -1) * sin

    def _ctx(self, pos: torch.Tensor, S: int | None = None):
        """What every block of one forward at positions pos [T] shares: RoPE cos / sin [T, 1, Dh] and the attention
        bias [T*G, S] in fp32, _attend's score dtype (rows t*G + g: the GQA fold of _block); S: the cache's slots,
        default self.S."""
        S = S or self.S
        bias = torch.zeros(pos.shape[0], self.G, S, dtype=torch.float32, device=self.dev)
        bias.masked_fill_(self.arS[:S] > pos[:, None, None], float("-inf"))
        return self.cos.index_select(0, pos)[:, None], self.sin.index_select(0, pos)[:, None], bias.view(-1, S)

    def _fold_q(self, q: torch.Tensor) -> torch.Tensor:
        """q [B, T, H, Dh] (heads in (g, j) order) -> [B, H_kv, T*G, Dh], rows t*G + g of KV head j. q is in the
        compute dtype already (qk_norm too: blocks._head_norm), so the one copy is the reshape of the strided slice at
        T > 1; at T = 1, views."""
        B, T, H, Dh = q.shape
        q = q.to(self.cd, memory_format=torch.contiguous_format).view(B, T, self.G, H // self.G, Dh)
        return q.permute(0, 3, 1, 2, 4).reshape(B, H // self.G, T * self.G, Dh)

    @staticmethod
    def _attend(qa: torch.Tensor, kv, bias: torch.Tensor) -> torch.Tensor:
        """Attention of the folded queries qa [1, H_kv, M = T*G, Dh] over the static cache kv (k, v [1, H_kv, S, Dh],
        read as they are: k^T is a strided view) with bias [M, S] shared by the KV heads: baddbmm + softmax + bmm,
        scores and softmax in bias's dtype (fp32 from _ctx: SDPA's kernels' precision), the probabilities in v's dtype
        for p v. Returns [1, H_kv, M, Dh] laid out [M, H_kv, Dh] in memory (bmm writes through the transposed view),
        so _unfold_y is a view."""
        (k, v), (_, Hkv, M, Dh) = kv, qa.shape
        kw = {"out_dtype": bias.dtype} if bias.dtype != qa.dtype else {}  # CPU has no baddbmm out_dtype: fp32 needs none
        s = torch.baddbmm(bias, qa[0], k[0].mT, alpha=Dh ** -0.5, **kw)
        y = qa.new_empty(M, Hkv, Dh).transpose(0, 1)
        torch.bmm(torch.softmax(s, -1).to(v.dtype), v[0], out=y)
        return y[None]

    @staticmethod
    def _unfold_y(y: torch.Tensor, T: int) -> torch.Tensor:
        """_attend's output [B, H_kv, T*G, Dh] -> [B, T, C] in the (g, j) head order: a view (it is laid out
        [B, T*G, H_kv, Dh]); a copy from anything that lays it out as its shape."""
        return y.transpose(1, 2).reshape(y.shape[0], T, -1)

    def _block(self, blk, x: torch.Tensor, pos: torch.Tensor, kv, ctx, v1=None) -> torch.Tensor:
        """TransformerBlock at absolute positions pos [T] over the static cache kv; ctx = _ctx(pos); v1: block 0's
        values there [1, H_kv, T, Dh] (value_residual blocks)."""
        a, (cos, sin, bias) = blk.attn, ctx
        B, T, C = x.shape
        H, Hkv, Dh = a.n_heads, a.n_kv_heads, a.head_dim
        qkv = self._lin(a.qkv, blk.norm1(x)).view(B, T, H + 2 * Hkv, Dh)
        r = self._rope(self._qk_norm(a, qkv) if a.q_norm is not None else qkv, cos, sin)  # v's heads: unused
        kv[0].index_copy_(2, pos, r[:, :, H : H + Hkv].transpose(1, 2).to(self.cd))
        v = qkv[:, :, H + Hkv :].transpose(1, 2)
        kv[1].index_copy_(2, pos, torch.addcmul(v, self.lam1[a], v1) if a in self.lam1 else v)  # l0 v: in the qkv copy
        y = self._attend(self._fold_q(r[:, :, :H]), kv, bias)
        x = x + self._lin(a.out, self._unfold_y(y, T))
        gu = F.linear(blk.norm2(x).to(self.cd), self.gate_up[blk])  # [.., gate | up]
        hid = gu.shape[-1] // 2
        return x + self._lin(blk.mlp.w_down, F.silu(gu[..., :hid]) * gu[..., hid:])

    def _trunk(self, ids: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        x, ctx, v1 = self.m.tok_emb(ids)[None], self._ctx(pos), None
        for l, (blk, kv) in enumerate(zip(self.m.layers, self.kv)):
            x = self._block(blk, x, pos, kv, ctx, v1)
            if l == 0 and self.lam1:  # value residual: block 0's values, a copy of its own (no buffer a later block writes)
                v1 = kv[1].index_select(2, pos)
        return x

    def _main_logits(self, h: torch.Tensor) -> torch.Tensor:
        return F.linear(self.m.norm(h).to(self.cd), self.w_head)

    def _module(self, k: int, pos: torch.Tensor) -> torch.Tensor:
        """h^k at positions pos from h^{k-1} there and tokens t_{pos+k}; writes H[k] and module k's cache."""
        m = self.mods[k - 1]
        e = self.m.tok_emb(self.toks.index_select(0, pos + k))[None]
        x = self._lin(m.proj, torch.cat([m.h_norm(self.H[k - 1].index_select(1, pos)), m.e_norm(e)], -1))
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
        self._module(k, (self.n + self.win[k - 1]).clamp_min(0))  # last D + k positions .. n

    def _draft(self, k: int):
        h = self.mods[k - 1].out_norm(self.H[k].index_select(1, self.n))
        tok, slot = self.head.pick(h, self.dseen, self.pen)
        self.toks.index_copy_(0, self.n + (1 + k), tok.view(1))
        self.dseen.index_fill_(0, slot.view(-1), True)

    def _verify(self):
        """Check t_{n+1} and the drafts in one forward. Commits on the device."""
        D, K = self.D, self.head.K
        vpos = self.n + self.arD1p1
        v_in = self.toks.index_select(0, vpos)  # t_{n+1}, drafts
        hv = self._trunk(v_in, vpos)
        self.H[0].index_copy_(1, vpos, hv.to(self.hdt))
        seen_j = self.seen.expand(D + 1, -1).clone()  # [D+1, V]: history of each checked position
        seen_j.index_put_((self.tri[0], v_in.index_select(0, self.tri[1])), self.true)
        g = _pick(self._main_logits(hv)[0], seen_j, self.pen)  # main's choice for t_{n+2} .. t_{n+2+D}
        self.miss[:D] = g[:D] != v_in[1:]
        a = self.miss.argmax().view(1)  # the first miss (D: none) = the accepted drafts
        self.out.index_copy_(0, self.o + self.arD1, v_in)
        torch.index_select(seen_j, 0, a, out=self.seen.view(1, -1))
        self.seen_d.index_fill_(0, torch.where(self.arD1 <= a, self.head.slots(v_in), K), True)
        self.acc_log.index_copy_(0, self.s, a)
        self.draft_log.index_copy_(0, self.s, v_in[None, 1:])
        p = g.index_select(0, a)
        a1 = a + 1
        self.o.add_(a1)
        self.n.add_(a1)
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
