"""Kaen-MTP: a causal LM with DeepSeek-V3 style sequential multi-token prediction (MTP), plus lossless
self-speculative greedy decoding that uses the MTP modules as the drafter.

Main model:  t_i -> trunk -> h^0_i -> lm_head(norm(h^0_i)) predicts t_{i+1}.
MTP module k = 1..D, chained:
    h'^k_i = W_k [RMSNorm(h^{k-1}_i); RMSNorm(Emb(t_{i+k}))] -> one causal TransformerBlock -> h^k_i
    lm_head(norm_k(h^k_i)) predicts t_{i+k+1}
Embedding and output head are shared with the main model. Loss = L_main + mtp_lambda * mean_k L_k.

Self-speculative greedy decoding: at the last committed position n the main model has already chosen t_{n+1};
the MTP chain at position n drafts t_{n+2} .. t_{n+1+D}; one main forward over [t_{n+1}, drafts] checks
them. The longest draft prefix equal to the main model's own greedy choice is kept, plus the main model's
next token, so the output is token for token the plain AR greedy output.
"""
from __future__ import annotations

import functools
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..utils.kv_cache import KVCache
from .blocks import RMSNorm, TransformerBlock


def causal_step(blocks, x: torch.Tensor, start: int = 0, cache: KVCache | None = None,
                grad_checkpoint: bool = False) -> torch.Tensor:
    """Run `blocks` causally over positions start .. start+T-1. With a cache (holding exactly positions
    0 .. start-1) the new positions also attend to it, and their keys / values are appended to it.
    grad_checkpoint: keep only each block's input for backward and recompute the block there."""
    T = x.shape[1]
    assert (cache is None and start == 0) or (cache is not None and len(cache) == start)
    pos = torch.arange(start, start + T, device=x.device)
    mask = torch.ones(T, start + T, dtype=torch.bool, device=x.device).tril(start) if start and T > 1 else None
    for l, blk in enumerate(blocks):
        kw = dict(attn_mask=mask, is_causal=start == 0, position_ids=pos, past_kv=cache.get(l) if start else None,
                  return_kv=True)
        x, kv = checkpoint(blk, x, use_reentrant=False, **kw) if grad_checkpoint else blk(x, **kw)
        if cache is not None:
            cache.append(l, kv)
    return x


def _init_weights(module: nn.Module) -> None:
    for m in module.modules():
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)


@functools.cache
def mm_out_dtype_ok(dtype: torch.dtype = torch.float16) -> bool:
    """CUDA torch.mm / addmm take out_dtype=fp32 for `dtype` operands: PyTorch 2.8+, and bf16 only on sm_80+
    (a T4 raises for bf16). Probed once per dtype on tiny tensors."""
    a = torch.ones(2, 2, dtype=dtype, device="cuda")
    try:
        torch.mm(a, a, out_dtype=torch.float32)
        torch.addmm(torch.zeros(2, 2, device="cuda"), a, a, out_dtype=torch.float32)
        return True
    except (TypeError, RuntimeError):
        return False


def _matmul_fallback(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a @ b without out_dtype (CPU, CUDA torch < 2.8, bf16 before sm_80). fp16 multiplies in fp32: the CE gradients here are
    unscaled, so a fp16 product (max 65504) can overflow on a same-sign activation and GradScaler can't help."""
    return a.float() @ b.float() if a.dtype == torch.float16 else a @ b


def _mm_f32(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    """out (fp32) = a @ b. On CUDA cuBLAS writes the fp32 result of 16-bit operands directly (no bf16 rounding)."""
    if a.is_cuda and mm_out_dtype_ok(a.dtype):
        torch.mm(a, b, out_dtype=torch.float32, out=out)
    else:
        out.copy_(_matmul_fallback(a, b))


def _addmm_f32(acc: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> None:
    """acc (fp32) += a @ b, summed in fp32."""
    if a.is_cuda and mm_out_dtype_ok(a.dtype):
        torch.addmm(acc, a, b, out_dtype=torch.float32, out=acc)
    else:
        acc.add_(_matmul_fallback(a, b))


class _LinearCrossEntropy(torch.autograd.Function):
    """Sum CE of F.linear(x, weight) vs target (+ count of correct argmaxes) whose gradients for x and weight
    are computed chunk by chunk inside forward: VRAM holds one [chunk, V] logits block at a time, nothing is
    kept or rebuilt for backward, and backward only rescales the stored gradients.

    Under 16-bit autocast all three matmuls (logits, dX, dW) take 16-bit operands, with x and weight cast once
    per call; log-softmax, the loss and the target's p - 1 are fp32, and dX / dW leave the matmul in fp32 (dW
    summed over chunks in fp32). Without autocast everything stays in x's dtype.

    ignore: targets of -100 add no loss, no correct count and no gradient (the caller divides by the rest)."""

    @staticmethod
    def forward(ctx, x, weight, target, chunk: int, ignore: bool = False):
        dev, N, V = x.device, len(target), weight.shape[0]
        cd = torch.get_autocast_dtype(dev.type) if torch.is_autocast_enabled(dev.type) else x.dtype
        with torch.autocast(dev.type, enabled=False):  # dtypes below are explicit
            xs, ws = x.to(cd), weight.to(cd)
            grad_x = torch.empty(x.shape, dtype=torch.float32, device=dev)
            grad_w = torch.zeros(weight.shape, dtype=torch.float32, device=dev)
            buf = torch.empty(min(chunk, N), V, dtype=cd, device=dev)
            loss = torch.zeros((), dtype=torch.float32, device=dev)
            correct = torch.zeros((), dtype=torch.long, device=dev)
            for i in range(0, N, chunk):
                xc, tc = xs[i : i + chunk], target[i : i + chunk]
                logits = xc @ ws.T
                correct += (logits.argmax(-1) == tc).sum()  # an ignored -100 never matches
                if ignore:
                    valid, tc = tc >= 0, tc.clamp_min(0)
                logp = torch.log_softmax(logits, -1, dtype=torch.float32)
                logp_t = logp.gather(1, tc[:, None]).squeeze(1)
                if ignore:
                    logp_t = logp_t * valid
                loss -= logp_t.sum()
                grad = torch.exp(logp, out=buf[: len(tc)])  # softmax, written in the matmul dtype
                # d(sum CE) / d logits = softmax - onehot; the target entry p_t - 1 = expm1(log p_t), in fp32
                grad[torch.arange(len(tc), device=dev), tc] = torch.expm1(logp_t).to(cd)
                if ignore:
                    grad.masked_fill_(~valid[:, None], 0)
                _mm_f32(grad, ws, grad_x[i : i + chunk])
                _addmm_f32(grad_w, grad.T, xc)
        ctx.save_for_backward(grad_x, grad_w)
        ctx.dtypes = x.dtype, weight.dtype
        ctx.mark_non_differentiable(correct)
        return loss, correct

    @staticmethod
    def backward(ctx, grad_loss, _grad_correct):
        grad_x, grad_w = ctx.saved_tensors
        x_dtype, w_dtype = ctx.dtypes
        return (grad_x * grad_loss).to(x_dtype), (grad_w * grad_loss).to(w_dtype), None, None, None


class _LinearKL(torch.autograd.Function):
    """Sum over rows of KL(softmax(t W^T) || softmax(x W^T)): an MTP head's hidden x distilled toward the main
    head's t (the main hidden at the position that predicts the same token). t and weight are the teacher: they
    get no gradient. The gradient for x, (p_x - p_t) W, is computed chunk by chunk inside forward like
    _LinearCrossEntropy: one [chunk, V] block at a time, fp32 softmaxes, 16-bit matmuls under autocast."""

    @staticmethod
    def forward(ctx, x, t, weight, chunk: int):
        dev = x.device
        cd = torch.get_autocast_dtype(dev.type) if torch.is_autocast_enabled(dev.type) else x.dtype
        with torch.autocast(dev.type, enabled=False):
            xs, ts, ws = x.to(cd), t.to(cd), weight.to(cd)
            grad_x = torch.empty(x.shape, dtype=torch.float32, device=dev)
            loss = torch.zeros((), dtype=torch.float32, device=dev)
            for i in range(0, len(x), chunk):
                lt = torch.log_softmax(ts[i : i + chunk] @ ws.T, -1, dtype=torch.float32)
                lx = torch.log_softmax(xs[i : i + chunk] @ ws.T, -1, dtype=torch.float32)
                pt = lt.exp()
                loss += lt.sub_(lx).mul_(pt).sum()  # sum p_t (log p_t - log p_x)
                _mm_f32(lx.exp_().sub_(pt).to(cd), ws, grad_x[i : i + chunk])  # d KL / d logits_x = p_x - p_t
        ctx.save_for_backward(grad_x)
        ctx.x_dtype = x.dtype
        return loss

    @staticmethod
    def backward(ctx, grad_loss):
        (grad_x,) = ctx.saved_tensors
        return (grad_x * grad_loss).to(ctx.x_dtype), None, None, None


@functools.cache
def liger_ce():
    """Liger's fused linear + CE (Triton) returning loss and token accuracy, or None if it cannot run here."""
    if sys.platform != "linux" or not torch.cuda.is_available():
        return None
    try:
        from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
    except ImportError:
        return None
    return LigerFusedLinearCrossEntropyLoss(return_token_accuracy=True)


# Dynamo can't trace liger's autograd Function (fake-tensor error on addmm(out_dtype=), torch 2.11 / liger 0.8.7).
# Its Triton kernels are fused already, so under torch.compile it runs eagerly between the compiled graphs.
@torch.compiler.disable
def _liger_loss_acc(weight: torch.Tensor, x: torch.Tensor, target: torch.Tensor):
    out = liger_ce()(weight, x, target)
    return out.loss, out.token_accuracy


CE_BACKENDS = ("auto", "liger", "custom_chunked", "plain")


@torch.compiler.disable  # traced by torch.compile (torch 2.11) its gradients came out all zero: keep it eager
def _custom_loss_correct(x: torch.Tensor, weight: torch.Tensor, target: torch.Tensor, chunk: int,
                         ignore: bool = False):
    return _LinearCrossEntropy.apply(x, weight, target, chunk, ignore)


@torch.compiler.disable  # like _custom_loss_correct: a hand-written backward, kept eager
def _custom_kl(x: torch.Tensor, t: torch.Tensor, weight: torch.Tensor, chunk: int):
    return _LinearKL.apply(x, t, weight, chunk)


class MTPModule(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, max_seq_len: int, qk_norm: bool = False):
        super().__init__()
        self.h_norm, self.e_norm, self.out_norm = RMSNorm(d_model), RMSNorm(d_model), RMSNorm(d_model)
        self.proj = nn.Linear(2 * d_model, d_model, bias=False)
        self.block = TransformerBlock(d_model, n_heads, 0.0, max_seq_len, n_kv_heads, qk_norm)

    def forward(self, h: torch.Tensor, e: torch.Tensor, start: int = 0, cache: KVCache | None = None):
        """h = h^{k-1}, e = Emb(t_{i+k}), both [B, T, d] for positions start.. -> h^k [B, T, d]."""
        return causal_step([self.block], self.proj(torch.cat([self.h_norm(h), self.e_norm(e)], -1)), start, cache)


class MTPLM(nn.Module):
    """Causal LM + mtp_depth chained MTP modules. mtp_depth = 0 is the plain AR baseline."""

    def __init__(self, vocab_size: int, d_model: int, n_layers: int, n_heads: int, n_kv_heads: int,
                 max_seq_len: int = 1024, tie_weights: bool = True, mtp_depth: int = 0, mtp_lambda: float = 0.3,
                 ce_chunk: int = 2048, qk_norm: bool = False, grad_checkpoint: bool = False,
                 ce_backend: str = "auto", mtp_ce_frac: float = 1.0, scaled_residual_init: bool = False,
                 mtp_vocab: int = 0, mtp_kl_alpha: float = 0.0):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(TransformerBlock(d_model, n_heads, 0.0, max_seq_len, n_kv_heads, qk_norm)
                                    for _ in range(n_layers))
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        _init_weights(self)
        if tie_weights:
            self.lm_head.weight = self.tok_emb.weight
        # Built after the trunk's init, so with the same seed the trunk starts identical to the AR baseline.
        self.mtp = nn.ModuleList(MTPModule(d_model, n_heads, n_kv_heads, max_seq_len, qk_norm)
                                 for _ in range(mtp_depth))
        _init_weights(self.mtp)
        if scaled_residual_init:  # GPT-2: residual projections start at std 0.02 / sqrt(2 n_layers); a rescale, no RNG
            with torch.no_grad():
                for blk in [*self.layers, *(m.block for m in self.mtp)]:
                    blk.attn.out.weight.mul_((2 * n_layers) ** -0.5)
                    blk.mlp.w_down.weight.mul_((2 * n_layers) ** -0.5)
        self.mtp_lambda = mtp_lambda
        self.max_seq_len = max_seq_len
        self.ce_chunk = ce_chunk  # 0 = plain CE (keeps every head's [B*T, V] fp32 logits for backward)
        # training CE: liger (Linux + CUDA + liger-kernel) | custom_chunked (_LinearCrossEntropy) | plain;
        # auto = liger when it can run on the input's device, else custom_chunked
        assert ce_backend in CE_BACKENDS, f"ce_backend must be one of {CE_BACKENDS}, got {ce_backend!r}"
        if ce_backend == "liger" and liger_ce() is None:
            raise RuntimeError("ce_backend='liger' needs Linux, CUDA and the liger-kernel package")
        self.ce_backend = ce_backend
        self.mtp_active = True  # False: train / eval the main head only (AR phase of AR-then-MTP)
        # training only: each MTP head's CE uses a random mtp_ce_frac of its positions (the MTP blocks still run
        # on all of them); the main head and eval always use every position
        assert 0.0 < mtp_ce_frac <= 1.0
        self.mtp_ce_frac = mtp_ce_frac
        # training only: mtp_vocab > 0 = each MTP head's CE over the set_shortlist() logits (the decode draft
        # shortlist), targets outside it skipped; mtp_kl_alpha = a: head loss (1 - a) CE + a KL(main || head)
        assert 0.0 <= mtp_kl_alpha <= 1.0
        self.mtp_vocab, self.mtp_kl_alpha = mtp_vocab, mtp_kl_alpha
        self.register_buffer("vocab_ids", None, persistent=False)  # set_shortlist(); not in checkpoints
        self.register_buffer("vocab_remap", None, persistent=False)
        self.grad_checkpoint = grad_checkpoint  # recompute trunk blocks in backward (training only)
        assert self.lm_head.bias is None
        self.last: dict = {}  # per-head (loss, acc) of the last forward, detached

    def trunk(self, ids: torch.Tensor, start: int = 0, cache: KVCache | None = None) -> torch.Tensor:
        """Main-model hidden h^0 (before the final norm) for ids at positions start.."""
        ckpt = self.grad_checkpoint and self.training and torch.is_grad_enabled()
        return causal_step(self.layers, self.tok_emb(ids), start, cache, ckpt)

    def mtp_hiddens(self, h0: torch.Tensor, ids: torch.Tensor) -> list[torch.Tensor]:
        """Chain the MTP modules over whole sequences from position 0: h^k_i uses h^{k-1}_i and token
        ids[i + k], at every i where both exist. Returns [h^1, .., h^D]."""
        hs, h = [], h0
        for k, m in enumerate(self.mtp, 1):
            L = min(h.shape[1], ids.shape[1] - k)
            h = m(h[:, :L], self.tok_emb(ids[:, k : k + L]))
            hs.append(h)
        return hs

    def set_shortlist(self, ids: torch.Tensor) -> None:
        """MTP head shortlist (kaen.utils.shortlist.frequency_shortlist of train.bin, as bench_mtp_decode builds
        it): the heads' CE in training when mtp_vocab > 0, and in eval val/mtp{k}_sl_* (CE and accuracy over these
        logits, on the targets inside it: the head as a shortlist drafter)."""
        remap = torch.full((self.lm_head.out_features,), -100, dtype=torch.long, device=ids.device)
        remap[ids] = torch.arange(len(ids), device=ids.device)
        self.vocab_ids, self.vocab_remap = ids, remap

    def ce_kind(self, x: torch.Tensor) -> str:
        kind = self.ce_backend
        if kind == "auto":
            kind = "liger" if x.is_cuda and liger_ce() is not None else "custom_chunked"
        return "plain" if kind == "custom_chunked" and not self.ce_chunk else kind  # ce_chunk 0 = plain CE

    def head_loss(self, h: torch.Tensor, norm: nn.Module, target: torch.Tensor, frac: float = 1.0,
                  teacher: torch.Tensor | None = None, shortlist: bool = False):
        """(mean CE, accuracy, mean KL or None) of lm_head(norm(h)) [B, T, d] vs target [B, T], over a random
        `frac` of the positions (a fixed count, so no sync). In training liger and _LinearCrossEntropy take the
        logits' gradients chunk by chunk on the spot; without grad (eval, decoding) the logits exist ce_chunk
        tokens at a time. teacher [B, T, d]: normed main hiddens (detached) for KL(main || head) at the same
        positions. shortlist: CE over the set_shortlist() logits; targets outside it are skipped, and CE and
        accuracy are over the rest (a tensor count: no sync)."""
        h, target = h.flatten(0, 1), target.flatten()
        teacher = None if teacher is None else teacher.flatten(0, 1)
        if frac < 1.0:
            keep = torch.randperm(len(target), device=h.device)[: max(1, round(len(target) * frac))]
            h, target = h[keep], target[keep]
            teacher = None if teacher is None else teacher[keep]
        x = norm(h)
        weight, n = self.lm_head.weight, len(target)
        if shortlist:  # weight[ids]: index_select, whose backward adds each row's gradient into lm_head.weight
            weight, target = weight[self.vocab_ids], self.vocab_remap[target]
            n = (target >= 0).sum().clamp_min(1)
        kl = None if teacher is None else \
            _custom_kl(x, teacher, self.lm_head.weight.detach(), self.ce_chunk or len(x)) / len(x)
        kind = self.ce_kind(x)
        if kind == "liger" and torch.is_grad_enabled():
            return (*_liger_loss_acc(weight, x, target), kl)  # liger skips -100 targets (its ignore_index)
        if kind == "custom_chunked" and torch.is_grad_enabled():
            loss, correct = _custom_loss_correct(x, weight, target, self.ce_chunk, shortlist)
        else:
            step, loss, correct = (self.ce_chunk if kind != "plain" else 0) or len(target), 0, 0
            for i in range(0, len(target), step):
                logits, tc = F.linear(x[i : i + step], weight).float(), target[i : i + step]
                loss = loss + F.cross_entropy(logits, tc, reduction="sum")  # skips -100
                correct = correct + (logits.argmax(-1) == tc).sum()
        return loss / n, correct / n, kl

    def forward(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """ids [B, T + 1] -> (L_main + mtp_lambda * mean_k L_k, main next-token accuracy)."""
        T = ids.shape[1] - 1
        h0 = self.trunk(ids[:, :-1])
        heads = [(h0, self.norm)]
        for k, (m, h) in enumerate(zip(self.mtp, self.mtp_hiddens(h0, ids) if self.mtp_active else []), 1):
            heads.append((h[:, : T - k], m.out_norm))  # position i predicts t_{i+k+1}
        losses, self.last = [], {}
        a = self.mtp_kl_alpha if self.training else 0.0
        assert not (self.training and self.mtp_vocab and self.vocab_ids is None), "mtp_vocab: call set_shortlist()"
        for k, (h, norm) in enumerate(heads):
            name, frac = ("main", 1.0) if k == 0 else (f"mtp{k}", self.mtp_ce_frac if self.training else 1.0)
            # teacher: the main head at i + k predicts head k's target at i; detached (no gradient into the trunk)
            teacher = self.norm(h0[:, k : k + h.shape[1]]).detach() if k and a else None
            loss, acc, kl = self.head_loss(h, norm, ids[:, k + 1 :], frac, teacher,
                                           bool(k and self.training and self.mtp_vocab))
            self.last[name] = (loss.detach(), acc.detach())
            if kl is not None:
                self.last[f"{name}_kl"] = (kl.detach(), acc.detach())
                loss = (1 - a) * loss + a * kl
            if k and not self.training and self.vocab_ids is not None:  # eval: the head as a shortlist drafter
                self.last[f"{name}_sl"] = self.head_loss(h, norm, ids[:, k + 1 :], shortlist=True)[:2]
            losses.append(loss)
        total = losses[0] + self.mtp_lambda * torch.stack(losses[1:]).mean() if len(losses) > 1 else losses[0]
        return total, self.last["main"][1]


def _pick(logits: torch.Tensor, seen: torch.Tensor, penalty: float) -> torch.Tensor:
    """Greedy choice after a CTRL-style repetition penalty on seen tokens (as generator.apply_repetition_penalty).
    logits [..., V], seen bool broadcastable to it."""
    if penalty != 1.0:
        logits = torch.where(seen, torch.where(logits > 0, logits / penalty, logits * penalty), logits)
    return logits.argmax(-1)


def _seen(tokens: torch.Tensor, vocab: int) -> torch.Tensor:
    return torch.zeros(vocab, dtype=torch.bool, device=tokens.device).index_fill(0, tokens.flatten(), True)


@torch.no_grad()
def ar_greedy(model: MTPLM, prompt: torch.Tensor, max_new: int, repetition_penalty: float = 1.0) -> torch.Tensor:
    """Plain KV-cached greedy decoding with the main model. prompt [1, P] -> [1, max_new] (no EOS stop).
    repetition_penalty != 1 penalizes every token already in the prompt or the output."""
    V = model.lm_head.out_features
    cache, seen = KVCache(len(model.layers)), _seen(prompt, V)
    h = model.trunk(prompt, 0, cache)
    out = [_pick(model.lm_head(model.norm(h[:, -1:])), seen, repetition_penalty)]
    for _ in range(max_new - 1):
        seen = seen.index_fill(0, out[-1].flatten(), True)
        out.append(_pick(model.lm_head(model.norm(model.trunk(out[-1], len(cache), cache))), seen,
                         repetition_penalty))
    return torch.cat(out, dim=1)


class DraftHead:
    """lm_head for drafting: every row (ids None) or only the shortlist `ids` [K] (FR-Spec style: the most
    frequent tokens). Its weight is sliced, and cast to the autocast dtype, once per decode; the seen mask for the
    repetition penalty lives in its slots (slot K stands for every token outside the list), so the penalty on
    the K logits is exactly the full-vocabulary one and no [V] mask is sliced per step. Verification always uses
    the full lm_head, so a shortlist only changes which drafts are proposed, never the output."""

    def __init__(self, model: MTPLM, ids: torch.Tensor | None, device: torch.device, dtype: torch.dtype | None = None):
        """dtype: of the sliced weight (default: the autocast dtype if autocast is on, else lm_head's)."""
        w = model.lm_head.weight
        assert ids is None or len(ids) >= 2, "a draft shortlist needs at least 2 tokens"
        dt = dtype or (torch.get_autocast_dtype(device.type) if torch.is_autocast_enabled(device.type) else w.dtype)
        self.K = w.shape[0] if ids is None else len(ids)
        self.ids = None if ids is None else ids.to(device=device, dtype=torch.long)
        self.w = (w if ids is None else w[self.ids]).to(dt).contiguous()
        self.inv = None if ids is None else torch.full((w.shape[0],), self.K, dtype=torch.long, device=device
                                                       ).index_copy_(0, self.ids, torch.arange(self.K, device=device))

    def slots(self, tokens: torch.Tensor) -> torch.Tensor:
        return tokens.flatten() if self.inv is None else self.inv[tokens.flatten()]

    def seen(self, tokens: torch.Tensor) -> torch.Tensor:
        return torch.zeros(self.K + 1, dtype=torch.bool, device=self.w.device).index_fill(0, self.slots(tokens), True)

    def pick(self, h: torch.Tensor, seen: torch.Tensor, penalty: float):
        """h [1, 1, d] (already normed) -> (token [1, 1], slot [1, 1], penalized draft logits [1, 1, K])."""
        logits = F.linear(h.to(self.w.dtype), self.w)
        if penalty != 1.0:
            logits = torch.where(seen[: self.K], torch.where(logits > 0, logits / penalty, logits * penalty), logits)
        slot = logits.argmax(-1)
        return (slot if self.ids is None else self.ids[slot]), slot, logits

    @staticmethod
    def low_confidence_t(logits: torch.Tensor, min_prob: float | None, min_margin: float | None) -> torch.Tensor:
        """Device bool: the top-1 prob < min_prob or the top-1 - top-2 logit margin < min_margin (None = unused).
        The prob is over the K draft tokens only, so with a shortlist it runs high (the mass outside the list is
        missing); the margin does not depend on the normalization."""
        logits = logits.flatten().float()
        top = logits.topk(2).values
        low = torch.zeros((), dtype=torch.bool, device=logits.device)
        if min_prob is not None:
            low = low | (torch.exp(top[0] - torch.logsumexp(logits, 0)) < min_prob)
        if min_margin is not None:
            low = low | (top[0] - top[1] < min_margin)
        return low

    @staticmethod
    def low_confidence(logits: torch.Tensor, min_prob: float | None, min_margin: float | None) -> bool:
        """low_confidence_t read back to the host (one sync)."""
        return bool(DraftHead.low_confidence_t(logits, min_prob, min_margin))


@torch.no_grad()
def speculative_greedy(model: MTPLM, prompt: torch.Tensor, max_new: int, draft_k: int | None = None,
                       repetition_penalty: float = 1.0, draft_vocab: torch.Tensor | None = None,
                       min_draft_prob: float | None = None, min_draft_margin: float | None = None
                       ) -> tuple[torch.Tensor, dict]:
    """Greedy decoding where the first draft_k MTP modules (default: all) draft draft_k tokens and one main
    forward verifies them. Same repetition_penalty rule as ar_greedy, applied to drafts and checks alike.

    draft_vocab: token ids [K] the drafts are picked from (DraftHead); None = the full vocabulary.
    Dynamic draft depth: after draft k < draft_k, stop drafting if its top-1 prob < min_draft_prob or its logit
    margin (top-1 - top-2) < min_draft_margin; the verify forward then checks only the drafts made. Each check
    reads one scalar back to the host. Later modules catch their caches up the next time they run.

    Returns ([1, max_new] tokens, equal to ar_greedy, and stats): stats["accepted"][s] = drafts kept by
    main forward s (tokens committed by it = that + 1); stats["drafts"][s] = (known tokens, drafts made);
    stats["drafted"][s] = number of drafts it checked.
    """
    mods = model.mtp[: len(model.mtp) if draft_k is None else draft_k]
    D, P, V, pen = len(mods), prompt.shape[1], model.lm_head.out_features, repetition_penalty
    assert P + max_new + D <= model.max_seq_len, "RoPE table too short for prompt + max_new + drafts"
    head = DraftHead(model, draft_vocab, prompt.device)
    dynamic = min_draft_prob is not None or min_draft_margin is not None
    main, caches = KVCache(len(model.layers)), [KVCache(1) for _ in range(D)]
    h0 = model.trunk(prompt, 0, main)
    # hid[k] = h^k at the positions whose inputs are all real tokens (cached), so no draft can change them
    hid = [h0] + [h0[:, :0]] * D
    seen, seen_d = _seen(prompt, V), head.seen(prompt)  # tokens of prompt + committed output (full / draft slots)
    seq, p = prompt, _pick(model.lm_head(model.norm(h0[:, -1:])), seen, pen)  # p = t_{n+1}, main's choice
    stats = {"accepted": [], "drafts": [], "drafted": []}
    while seq.shape[1] - P + 1 < max_new:
        n = seq.shape[1] - 1
        toks, drafts, prev = torch.cat([seq, p], 1), [], hid[0]  # prev = h^{k-1} at positions 0..n
        dseen = seen_d.index_fill(0, head.slots(p), True)
        for k, (m, cache) in enumerate(zip(mods, caches), 1):
            c = len(cache)
            ext = torch.cat([toks, *drafts], 1)  # t_0 .. t_{n+k}
            hk = m(prev[:, c:], model.tok_emb(ext[:, c + k : n + 1 + k]), c, cache)  # h^k at positions c..n
            keep = max(n + 2 - k - c, 0)  # positions <= n+1-k read only real tokens: keep those cached
            cache.crop(c + keep)
            hid[k] = torch.cat([hid[k], hk[:, :keep]], 1)
            prev = torch.cat([hid[k], hk[:, keep:]], 1)
            d, slot, logits = head.pick(m.out_norm(hk[:, -1:]), dseen, pen)  # draft for t_{n+1+k}
            drafts.append(d)
            dseen = dseen.index_fill(0, slot.flatten(), True)
            if dynamic and k < D and head.low_confidence(logits, min_draft_prob, min_draft_margin):
                break
        j = len(drafts)
        v_in = torch.cat([p, *drafts], 1)  # t_{n+1}, drafts for t_{n+2} .. t_{n+1+j}
        hv = model.trunk(v_in, n + 1, main)
        seen_j = seen | (F.one_hot(v_in[0], V).cumsum(0) > 0)  # [j+1, V]: history of each checked position
        g = _pick(model.lm_head(model.norm(hv))[0], seen_j, pen)[None]  # main's choice for t_{n+2} .. t_{n+2+j}
        a = int((g[:, :j] == v_in[:, 1:]).int().cumprod(1).sum())
        seq, seen = torch.cat([seq, v_in[:, : a + 1]], 1), seen_j[a]
        seen_d = seen_d.index_fill(0, head.slots(v_in[:, : a + 1]), True)
        main.crop(n + 2 + a)
        hid[0] = torch.cat([hid[0], hv[:, : a + 1]], 1)
        p = g[:, a : a + 1]
        stats["accepted"].append(a)
        stats["drafts"].append((toks, v_in[:, 1:]))
        stats["drafted"].append(j)
    return torch.cat([seq[:, P:], p], 1)[:, :max_new], stats
