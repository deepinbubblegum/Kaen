"""Static-shape decoding for MTPLM, replayed as CUDA graphs: the same greedy outputs as ar_greedy /
speculative_greedy, without the per-kernel Python launch cost that dominates batch-1 decoding of a small model.
AR and speculative use the same engine, so the speed-up between them is a fair one.

Static shapes:
- KV caches are preallocated [1, H_kv, S, Dh] buffers (S = max_len, default model.max_seq_len). Each step writes its keys / values
  at their absolute positions and attends over all S slots with a mask "slot <= query position", so stale slots
  (rejected drafts, an earlier prompt) are never read and the step's shapes never change.
- GQA without repeat_interleave: the G query heads that share a KV head are folded into the query length
  ([1, H_kv, G*T, Dh] against [1, H_kv, S, Dh]), which any SDPA backend runs (T4 has no Flash for enable_gqa).
- Speculative step: MTP module k recomputes a fixed window of the last D + k positions every step (D = draft
  depth). That covers every position whose inputs changed since its last step (at most D + 1 new tokens, plus
  the k - 1 positions that read drafts), so no data-dependent lengths are left. The verify forward always checks
  D + 1 tokens; with dynamic depth the drafts not made are masked out of the acceptance.
- Every count the host would need (position n, accepted a) lives on the device. Without dynamic depth the host
  reads back only to see whether max_new is reached; with it, once per draft check.

Precision: dtype=None runs in the weights' dtype (fp32). dtype=fp16 / bf16 reproduces autocast's precision
(16-bit linear / attention, fp32 residual stream and norms in the trunk) with 16-bit weight copies made once,
instead of autocast casting every weight inside every step.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mtp import MTPLM, DraftHead, _pick


class StaticDecoder:
    """Greedy decoder for one configuration; call it with a prompt [1, P].

    speculative=False: plain AR, returns tokens [1, max_new] (= ar_greedy).
    speculative=True: self-speculative with the first draft_k MTP modules, returns (tokens, stats) like
    speculative_greedy (stats: "accepted" and "drafted" per verify forward).
    cuda_graph: replay captured CUDA graphs (default: on CUDA); False runs the same static steps eagerly.
    """

    def __init__(self, model: MTPLM, max_new: int, *, speculative: bool = False, draft_k: int | None = None,
                 repetition_penalty: float = 1.0, draft_vocab: torch.Tensor | None = None,
                 min_draft_prob: float | None = None, min_draft_margin: float | None = None,
                 dtype: torch.dtype | None = None, cuda_graph: bool | None = None, max_len: int | None = None):
        self.m, self.N, self.pen = model, max_new, repetition_penalty
        dev = self.dev = model.lm_head.weight.device
        self.graph = dev.type == "cuda" if cuda_graph is None else cuda_graph
        assert not self.graph or dev.type == "cuda", "CUDA graphs need the model on CUDA"
        self.mods = model.mtp[: len(model.mtp) if draft_k is None else draft_k] if speculative else []
        self.spec, self.D = speculative, len(self.mods)
        assert not speculative or self.D >= 1, "speculative decoding needs at least one MTP module"
        self.stop = {"min_prob": min_draft_prob, "min_margin": min_draft_margin}
        self.dynamic = speculative and self.D > 1 and (min_draft_prob is not None or min_draft_margin is not None)
        wdt = model.lm_head.weight.dtype
        self.cd = cd = dtype or wdt  # compute dtype of linear layers / attention / KV
        self.hdt = model.tok_emb.weight.dtype  # trunk residual stream
        self.lin_w = {m: m.weight.to(cd) for m in model.modules() if isinstance(m, nn.Linear)}
        self.V, self.S = model.lm_head.out_features, min(max_len or model.max_seq_len, model.max_seq_len)
        a0 = model.layers[0].attn
        kv = lambda: (torch.zeros(1, a0.n_kv_heads, self.S, a0.head_dim, dtype=cd, device=dev),  # noqa: E731
                      torch.zeros(1, a0.n_kv_heads, self.S, a0.head_dim, dtype=cd, device=dev))
        self.kv = [kv() for _ in model.layers]
        self.kv_m = [kv() for _ in self.mods]
        L = lambda *x: torch.zeros(*x, dtype=torch.long, device=dev)  # noqa: E731
        self.arS = torch.arange(self.S, device=dev)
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
            self.arD1, self.arD = torch.arange(self.D + 1, device=dev), torch.arange(self.D, device=dev)
            self.ctrl = L(2)  # [low-confidence flag, o]
            logs = max_new + self.D + 2  # every step commits >= 1 token (+ the warm-up steps before the first decode)
            self.acc_log, self.nd_log, self.draft_log = L(logs), L(logs), L(logs, max(self.D, 1))
        else:
            self.tok = L(1)
        self.w_head = self.lin_w[model.lm_head]
        self.graphs = None

    # ------------------------------------------------------------------ static forward pieces
    def _lin(self, mod: nn.Linear, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x.to(self.cd), self.lin_w[mod])

    def _block(self, blk, x: torch.Tensor, pos: torch.Tensor, kv, mask: torch.Tensor) -> torch.Tensor:
        """TransformerBlock at absolute positions pos [T] over the static cache kv; mask [T, S] bool."""
        a = blk.attn
        B, T, C = x.shape
        H, Hkv, Dh = a.n_heads, a.n_kv_heads, a.head_dim
        q, k, v = self._lin(a.qkv, blk.norm1(x)).split([H * Dh, Hkv * Dh, Hkv * Dh], dim=-1)
        q = q.view(B, T, H, Dh).transpose(1, 2)
        k = k.view(B, T, Hkv, Dh).transpose(1, 2)
        v = v.view(B, T, Hkv, Dh).transpose(1, 2)
        if a.q_norm is not None:
            q, k = a.q_norm(q), a.k_norm(k)
        q, k = a.rope.rotate(q, pos), a.rope.rotate(k, pos)
        kv[0].index_copy_(2, pos, k.to(self.cd))
        kv[1].index_copy_(2, pos, v.to(self.cd))
        G = H // Hkv  # query heads j*G .. j*G+G-1 share KV head j (as repeat_interleave): fold them into rows
        y = F.scaled_dot_product_attention(q.to(self.cd).reshape(B, Hkv, G * T, Dh), kv[0], kv[1],
                                           attn_mask=mask.repeat(G, 1))
        y = y.reshape(B, Hkv, G, T, Dh).reshape(B, H, T, Dh).transpose(1, 2).reshape(B, T, C)
        x = x + self._lin(a.out, y)
        h, mlp = blk.norm2(x), blk.mlp
        return x + self._lin(mlp.w_down, F.silu(self._lin(mlp.w_gate, h)) * self._lin(mlp.w_up, h))

    def _mask(self, pos: torch.Tensor) -> torch.Tensor:
        return self.arS[None, :] <= pos[:, None]

    def _trunk(self, ids: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        x, mask = self.m.tok_emb(ids)[None], self._mask(pos)
        for blk, kv in zip(self.m.layers, self.kv):
            x = self._block(blk, x, pos, kv, mask)
        return x

    def _main_logits(self, h: torch.Tensor) -> torch.Tensor:
        return F.linear(self.m.norm(h).to(self.cd), self.w_head)

    def _module(self, k: int, pos: torch.Tensor) -> torch.Tensor:
        """h^k at positions pos from h^{k-1} there and tokens t_{pos+k}; writes H[k] and module k's cache."""
        m = self.mods[k - 1]
        e = self.m.tok_emb(self.toks.index_select(0, pos + k))[None]
        x = self._lin(m.proj, torch.cat([m.h_norm(self.H[k - 1].index_select(1, pos)), m.e_norm(e)], -1))
        h = self._block(m.block, x, pos, self.kv_m[k - 1], self._mask(pos))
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
        self.ctrl[1:].copy_(self.o)

    def _window(self, k: int):
        self._module(k, (self.n + 1 - self.D - k + self.win[k - 1]).clamp_min(0))  # last D + k positions .. n

    def _draft(self, k: int, flag: bool):
        h = self.mods[k - 1].out_norm(self.H[k].index_select(1, self.n))
        tok, slot, logits = self.head.pick(h, self.dseen, self.pen)
        self.toks.index_copy_(0, self.n + 1 + k, tok.view(1))
        self.dseen.index_fill_(0, slot.view(-1), True)
        if flag:
            self.ctrl[:1].copy_(DraftHead.low_confidence_t(logits, **self.stop).view(1))

    def _verify(self, nd: int):
        """Check t_{n+1} and the drafts in one forward; the first nd drafts count. Commits on the device."""
        D, V, K = self.D, self.V, self.head.K
        vpos = self.n + 1 + self.arD1
        v_in = self.toks.index_select(0, vpos)  # t_{n+1}, drafts
        hv = self._trunk(v_in, vpos)
        self.H[0].index_copy_(1, vpos, hv.to(self.hdt))
        onehot = torch.zeros(D + 1, V, dtype=torch.int32, device=self.dev).scatter_(1, v_in[:, None], 1)
        seen_j = self.seen | (onehot.cumsum(0) > 0)  # [D+1, V]: history of each checked position
        g = _pick(self._main_logits(hv)[0], seen_j, self.pen)  # main's choice for t_{n+2} .. t_{n+2+D}
        a = ((g[:D] == v_in[1:]) & (self.arD < nd)).int().cumprod(0).sum().view(1)
        self.out.index_copy_(0, self.o + self.arD1, v_in)
        self.seen.copy_(seen_j.index_select(0, a)[0])
        self.seen_d.index_fill_(0, torch.where(self.arD1 <= a, self.head.slots(v_in), K), True)
        self.acc_log.index_copy_(0, self.s, a)
        self.nd_log.index_fill_(0, self.s, nd)
        self.draft_log.index_copy_(0, self.s, v_in[None, 1:])
        p = g.index_select(0, a)
        self.o.add_(a + 1)
        self.n.add_(a + 1)
        self.s.add_(1)
        self.toks.index_copy_(0, self.n + 1, p)
        self.out.index_copy_(0, self.o, p)

    def _segments(self) -> dict:
        """Step pieces as segments (each one CUDA graph). Without dynamic depth one segment is the whole step."""
        D = self.D
        cont = lambda k, flag: [lambda: self._window(k), lambda: self._draft(k, flag)]  # noqa: E731
        if not self.spec:
            return {"ar": [self._ar_step]}
        if not self.dynamic:
            return {"step": [self._begin] + [f for k in range(1, D + 1) for f in cont(k, False)] + [lambda: self._verify(D)]}
        seg = {"cont1": [self._begin] + cont(1, True), "final": [lambda: self._verify(D)]}
        for k in range(2, D + 1):
            seg[f"cont{k}"] = cont(k, k < D)
        for j in range(1, D):  # stop after draft j: the later modules still update their windows (cheap, no lm_head)
            seg[f"stop{j}"] = [(lambda k=k: self._window(k)) for k in range(j + 1, D + 1)] + [lambda j=j: self._verify(j)]
        return seg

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
            if not self.spec:
                for _ in range(self.N - 1):
                    self.graphs["ar"]()
                return self.out[: self.N].clone()[None]
            if not self.dynamic:
                done = 1
                while done < self.N:  # each step commits 1 .. D+1 tokens: read o back only when it may be done
                    # ceil(left / (D+1)) steps cannot reach max_new before their last one starts
                    for _ in range(-(-(self.N - done) // (self.D + 1))):
                        self.graphs["step"]()
                    done = int(self.o) + 1
            else:
                while True:
                    self.graphs["cont1"]()
                    low, o = self.ctrl.tolist()
                    if o + 1 >= self.N:
                        break
                    k = 1
                    while not low and k < self.D:
                        k += 1
                        self.graphs[f"cont{k}"]()
                        low = bool(self.ctrl[0]) if k < self.D else False
                    self.graphs["final" if k == self.D and not low else f"stop{k}"]()
            n = int(self.s)
            acc, nd, drafts = (t[:n].tolist() for t in (self.acc_log, self.nd_log, self.draft_log))
            stats = {"accepted": acc, "drafted": nd, "draft_tokens": [d[:j] for d, j in zip(drafts, nd)]}
            return self.out[: self.N].clone()[None], stats
