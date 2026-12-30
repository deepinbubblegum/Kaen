"""Lossless greedy decoding of an AR MTPLM with prompt-lookup drafts (no draft model), one CUDA graph per step.

Each step drafts K tokens from the tokens so far: the latest earlier occurrence of the last 2 tokens (else of the
last one), copied forward with its period, so a loop repeats itself past the end; with no match, the last token K
times. One forward over [last token, drafts] at positions cur-1 .. cur-1+K checks them: the leading drafts equal to
the model's argmax are kept, plus the model's own next token, so a step commits 1 .. K+1 tokens and the output is
ar_greedy's (fp32; 16-bit: up to near-ties, as StaticDecoder). Rejected drafts' KV slots are overwritten later.
Ks: one graph per draft length; the host reads (cur, kept) after every step and takes Ks[-1] after a step that kept
>= thr drafts, else Ks[0] (a long verify costs more: on a 3060 a step is ~600 us at K=8, ~760 at K=64, AR's 447).

Batch 1 is bound by kernel count, so a T=K+1 forward costs little more than T=1, and the speed-up is the tokens kept
per step. 3060, the 22M AR at 1500 steps, 20 val prompts of 64 + 192 tokens, fp16, Ks (8, 96): 17.45 tokens per step
(median; min 5.65), decode loop 11.1x StaticDecoder's AR, 10.2x with the prefill (both as CUDA graphs), the same text
as AR on 20/20 (scripts/bench_lookup_decode.py). The tokens kept come from greedy's loops at this size: text that does
not repeat (sampling, a repetition penalty, larger models) keeps far fewer drafts.
"""
from __future__ import annotations

import torch

from .mtp import MTPLM
from .mtp_graph import StaticDecoder


class LookupDecoder(StaticDecoder):
    """Greedy decoder; call it with a prompt [1, P] -> ([1, max_new] tokens, {"steps": verify forwards}).
    dtype / cuda_graph / max_len: as StaticDecoder's (max_len >= P + max_new + max(Ks) + 1)."""

    def __init__(self, model: MTPLM, max_new: int, *, Ks: tuple[int, ...] = (8, 96), thr: int = 8,
                 dtype: torch.dtype | None = None, cuda_graph: bool | None = None, max_len: int | None = None):
        super().__init__(model, max_new, dtype=dtype, cuda_graph=cuda_graph, max_len=max_len)
        self.Ks, self.thr, Km = tuple(Ks), thr, max(Ks)
        L = lambda *x: torch.zeros(*x, dtype=torch.long, device=self.dev)  # noqa: E731
        self.cur, self.steps, self.info, self.toks = L(1), L(1), L(2), L(self.S + Km + 1)
        self.arK1 = torch.arange(Km + 1, device=self.dev)
        self.miss = {K: torch.ones(K + 1, dtype=torch.uint8, device=self.dev) for K in self.Ks}  # [K] = 1: all kept

    def _draft(self, K: int) -> torch.Tensor:
        c, S, i = self.cur, self.S, self.arS
        t = self.toks[:S]
        last, prev = self.toks.index_select(0, c - 1), self.toks.index_select(0, (c - 2).clamp_min(0))
        e1 = (t == last) & (i < c - 1)  # earlier copies of the last token
        key = e1 * (i + 1)
        key[1:] += (e1[1:] & (t[:-1] == prev)) * S  # ... after a copy of the last-but-one: a 2-gram, ranked first
        j = key.argmax().view(1)  # end of the latest 2-gram match, else of the latest 1-gram one
        idx = j + 1 + self.arK1[:K] % (c - j - 1).clamp_min(1)  # copy forward with the period c - (j + 1)
        return torch.where(key.index_select(0, j) > 0, self.toks.index_select(0, idx), last)

    def _step(self, K: int):
        c, miss = self.cur, self.miss[K]
        draft = self._draft(K)
        ids = torch.cat([self.toks.index_select(0, c - 1), draft])
        g = self._main_logits(self._trunk(ids, c - 1 + self.arK1[: K + 1]))[0].argmax(-1)  # tokens at cur .. cur+K
        miss[:K] = draft != g[:K]
        a = miss.argmax().view(1)  # leading drafts kept
        self.toks.index_copy_(0, c + self.arK1[: K + 1], g)  # past a: overwritten by later steps
        self.cur.add_(a + 1)
        self.steps.add_(1)
        self.info.copy_(torch.cat([self.cur, a]))

    def _segments(self) -> dict:
        return {K: [lambda K=K: self._step(K)] for K in self.Ks}

    def _prefill(self, prompt: torch.Tensor):
        P = self.P = prompt.shape[1]
        assert P + self.N + max(self.Ks) + 1 <= self.S, "max_len too short for prompt + max_new + max(Ks) + 1"
        ids = prompt[0]
        if P > 1:  # the last prompt token goes through the first step
            self._trunk(ids[: P - 1], torch.arange(P - 1, device=self.dev))
        self.toks.zero_()
        self.toks[:P] = ids
        self.cur.fill_(P)
        self.steps.zero_()

    def _decode(self):
        end, K = self.P + self.N, self.Ks[0]
        while True:
            self.graphs[K]()
            c, a = self.info.tolist()
            if c >= end:
                return self.toks[self.P : end].clone()[None], {"steps": int(self.steps)}
            K = self.Ks[-1] if a >= self.thr else self.Ks[0]
