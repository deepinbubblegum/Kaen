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
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..utils.kv_cache import KVCache
from .adaptive import AdaptiveVocab
from .blocks import RMSNorm, TransformerBlock


def causal_step(blocks, x: torch.Tensor, start: int = 0, cache: KVCache | None = None,
                grad_checkpoint: bool = False) -> torch.Tensor:
    """Run `blocks` causally over positions start .. start+T-1. With a cache (holding exactly positions
    0 .. start-1) the new positions also attend to it, and their keys / values are appended to it.
    grad_checkpoint: keep only each block's input for backward and recompute the block there. Blocks with
    value_residual mix in blocks[0]'s values of these tokens (its new kv: unmixed, as it has none)."""
    T = x.shape[1]
    assert (cache is None and start == 0) or (cache is not None and len(cache) == start)
    pos = torch.arange(start, start + T, device=x.device)
    mask = torch.ones(T, start + T, dtype=torch.bool, device=x.device).tril(start) if start and T > 1 else None
    v1 = None
    for l, blk in enumerate(blocks):
        kw = dict(attn_mask=mask, is_causal=start == 0, position_ids=pos, past_kv=cache.get(l) if start else None,
                  return_kv=True, **({"v1": v1} if blk.attn.v_lambda is not None else {}))
        x, kv = checkpoint(blk, x, use_reentrant=False, **kw) if grad_checkpoint else blk(x, **kw)
        if cache is not None:
            cache.append(l, kv)
        if l == 0:
            v1 = kv[1]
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
    """Sum CE of F.linear(x, weight) vs target (+ whether each row's argmax is its target) whose gradients for x and
    weight are computed chunk by chunk inside forward: VRAM holds one [chunk, V] logits block at a time, nothing is
    kept or rebuilt for backward, and backward only rescales the stored gradients.

    Under 16-bit autocast all three matmuls (logits, dX, dW) take 16-bit operands, with x and weight cast once
    per call; the softmax is written in that dtype (one kernel, fp32 inside), the loss and the target's p - 1 come
    from it in fp32, and dX / dW leave the matmul in fp32 (dW summed over chunks in fp32). Without autocast
    everything stays in x's dtype.

    ignore: targets of -100 add no loss, no hit and no gradient (the caller divides by the rest).
    A weight that needs no gradient (a frozen lm_head) skips the dW matmul."""

    @staticmethod
    def forward(ctx, x, weight, target, chunk: int, ignore: bool = False):
        dev, N, V = x.device, len(target), weight.shape[0]
        need_w = ctx.needs_input_grad[1]
        cd = torch.get_autocast_dtype(dev.type) if torch.is_autocast_enabled(dev.type) else x.dtype
        with torch.autocast(dev.type, enabled=False):  # dtypes below are explicit
            xs, ws = x.to(cd), weight.to(cd)
            grad_x = torch.empty(x.shape, dtype=torch.float32, device=dev)
            grad_w = torch.zeros(weight.shape if need_w else 0, dtype=torch.float32, device=dev)
            loss = torch.zeros((), dtype=torch.float32, device=dev)
            hits = torch.empty(N, dtype=torch.bool, device=dev)
            for i in range(0, N, chunk):
                xc, tc = xs[i : i + chunk], target[i : i + chunk]
                rows = torch.arange(len(tc), device=dev)
                logits = xc @ ws.T
                top, top_id = logits.max(-1)
                hits[i : i + chunk] = top_id == tc  # an ignored -100 never matches
                if ignore:
                    valid, tc = tc >= 0, tc.clamp_min(0)
                logit_t = logits.gather(1, tc[:, None]).squeeze(1).float()
                # One pass in place of an fp32 log-softmax plus exp (~1.6x less memory traffic, ~6% of a 22M step)
                grad = torch.softmax(logits, -1)
                del logits
                # p of the top logit = 1 / sum(exp(logit - top)) >= 1 / V: the log-normalizer is top - log p_top
                log_p_top = grad.gather(1, top_id[:, None]).squeeze(1).float().log()
                # d(sum CE) / d logits = softmax - onehot. The target entry p_t - 1 = -(the other entries' sum),
                # summed in fp32: as exact as each entry even for p_t near 1, where rounding p_t would not be.
                grad[rows, tc] = 0
                rest = grad.sum(-1, dtype=torch.float32)
                grad[rows, tc] = (-rest).to(cd)
                # log p_t: log1p(-rest) for p_t > 1/2 (exact as rest), else logit_t minus the log-normalizer
                logp_t = torch.where(rest < 0.5, torch.log1p(-rest), logit_t - top.float() + log_p_top)
                if ignore:
                    logp_t = logp_t * valid
                    grad.masked_fill_(~valid[:, None], 0)
                loss -= logp_t.sum()
                _mm_f32(grad, ws, grad_x[i : i + chunk])
                if need_w:
                    _addmm_f32(grad_w, grad.T, xc)
        ctx.save_for_backward(grad_x, grad_w)
        ctx.dtypes = x.dtype, weight.dtype
        ctx.mark_non_differentiable(hits)
        return loss, hits

    @staticmethod
    def backward(ctx, grad_loss, _grad_hits):
        grad_x, grad_w = ctx.saved_tensors
        x_dtype, w_dtype = ctx.dtypes
        grad_w = (grad_w * grad_loss).to(w_dtype) if ctx.needs_input_grad[1] else None
        return (grad_x * grad_loss).to(x_dtype), grad_w, None, None, None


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
def _custom_loss_hits(x: torch.Tensor, weight: torch.Tensor, target: torch.Tensor, chunk: int,
                      ignore: bool = False):
    """(sum CE, hit per row) with the chunked CE's gradients."""
    return _LinearCrossEntropy.apply(x, weight, target, chunk, ignore)


def _custom_loss_correct(x: torch.Tensor, weight: torch.Tensor, target: torch.Tensor, chunk: int,
                         ignore: bool = False):
    loss, hits = _custom_loss_hits(x, weight, target, chunk, ignore)
    return loss, hits.sum()


def _part_loss(x: torch.Tensor, weight: torch.Tensor, target: torch.Tensor, chunk: int):
    """(sum CE, hit per row): the chunked CE with grad, else plain CE `chunk` rows at a time (AdaptiveVocab)."""
    if torch.is_grad_enabled() and chunk:
        return _custom_loss_hits(x, weight, target, chunk)
    loss, hits, step = 0, [], chunk or len(target) or 1
    for i in range(0, len(target), step):
        logits, tc = F.linear(x[i : i + step], weight).float(), target[i : i + step]
        loss = loss + F.cross_entropy(logits, tc, reduction="sum")
        hits.append(logits.argmax(-1) == tc)
    return loss, torch.cat(hits) if hits else target.new_zeros(0, dtype=torch.bool)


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
                 mtp_vocab: int = 0, value_residual: bool = False, moe_experts: int = 0, moe_top_k: int = 2,
                 moe_hidden: int = 0, adaptive_cutoffs: list[int] | None = None, adaptive_div: int = 2,
                 ncm_chunk: int = 0, ncm_enc: int = 2, ncm_dec: int = 2, moe_dense_first: int = 0):
        super().__init__()
        # ncm_*: the trainer's switch to kaen/models/ncm.py, in every config's model section (MTPLM(**config) works)
        assert not ncm_chunk, "model.ncm_chunk > 0 is a HierarchicalNCM: build it with train_ar_baseline.build_model"
        # adaptive_cutoffs: AdaptiveVocab (frequency clusters, tied) in place of tok_emb / lm_head. AR only for now:
        # the MTP heads, the shortlist and StaticDecoder read lm_head.
        assert not adaptive_cutoffs or (tie_weights and not mtp_depth), "adaptive_cutoffs: tied weights, mtp_depth 0"
        self.vocab_size = vocab_size
        self.tok_emb = None if adaptive_cutoffs else nn.Embedding(vocab_size, d_model)
        # value_residual: trunk blocks 1.. mix block 0's values in (learned v_lambda per block); MTP modules don't.
        # moe_experts > 0: trunk blocks use blocks.MoE (moe_top_k experts per token, hidden moe_hidden; 0 = the dense
        # hidden // moe_top_k, the dense FLOPs per token); MTP modules stay dense; the first moe_dense_first blocks too
        moe = (moe_experts, moe_top_k, moe_hidden) if moe_experts else None
        self.layers = nn.ModuleList(TransformerBlock(d_model, n_heads, 0.0, max_seq_len, n_kv_heads, qk_norm,
                                                     value_residual and l > 0, moe if l >= moe_dense_first else None)
                                    for l in range(n_layers))
        self.norm = RMSNorm(d_model)
        self.lm_head = None if adaptive_cutoffs else nn.Linear(d_model, vocab_size, bias=False)
        _init_weights(self)
        if tie_weights and not adaptive_cutoffs:
            self.lm_head.weight = self.tok_emb.weight
        self.vocab = AdaptiveVocab(vocab_size, d_model, adaptive_cutoffs, adaptive_div) if adaptive_cutoffs else None
        # Built after the trunk's init, so with the same seed the trunk starts identical to the AR baseline.
        self.mtp = nn.ModuleList(MTPModule(d_model, n_heads, n_kv_heads, max_seq_len, qk_norm)
                                 for _ in range(mtp_depth))
        _init_weights(self.mtp)
        if scaled_residual_init:  # GPT-2: residual projections start at std 0.02 / sqrt(2 n_layers); a rescale, no RNG
            with torch.no_grad():
                for blk in [*self.layers, *(m.block for m in self.mtp)]:
                    blk.attn.out.weight.mul_((2 * n_layers) ** -0.5)
                    d = blk.mlp.w_down  # the SwiGLU's nn.Linear, or MoE's stacked experts
                    (d.weight if isinstance(d, nn.Linear) else d).mul_((2 * n_layers) ** -0.5)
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
        self.trunk_frozen = False  # freeze_trunk(): train the MTP modules only
        # training only: each MTP head's CE uses a random mtp_ce_frac of its positions (the MTP blocks still run
        # on all of them); the main head and eval always use every position
        assert 0.0 < mtp_ce_frac <= 1.0
        self.mtp_ce_frac = mtp_ce_frac
        # training only: mtp_vocab > 0 = each MTP head's CE over the set_shortlist() logits (the decode draft
        # shortlist), targets outside it skipped
        self.mtp_vocab = mtp_vocab
        self.register_buffer("vocab_ids", None, persistent=False)  # set_shortlist(); not in checkpoints
        self.register_buffer("vocab_remap", None, persistent=False)
        self.grad_checkpoint = grad_checkpoint  # recompute trunk blocks in backward (training only)
        assert self.lm_head is None or self.lm_head.bias is None
        self.last: dict = {}  # per-head (loss, acc) of the last forward, detached

    def trunk(self, ids: torch.Tensor, start: int = 0, cache: KVCache | None = None) -> torch.Tensor:
        """Main-model hidden h^0 (before the final norm) for ids at positions start.."""
        ckpt = self.grad_checkpoint and self.training and torch.is_grad_enabled()
        return causal_step(self.layers, self.embed(ids), start, cache, ckpt)

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        return self.vocab.embed(ids) if self.vocab is not None else self.tok_emb(ids)

    def out_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Next-token scores [.., V] of x after the final norm: lm_head's logits, or AdaptiveVocab's log-probabilities
        (the same argmax / softmax)."""
        return self.vocab.log_probs(x) if self.vocab is not None else self.lm_head(x)

    def freeze_trunk(self) -> None:
        """Train only the MTP modules on a trained trunk (AR-then-MTP from an AR checkpoint). Every other parameter
        (tok_emb = the tied lm_head, layers, norm) stops requiring grad; training then runs the trunk without grad
        and skips the main CE (it cannot change). Eval still reports every head."""
        assert len(self.mtp), "freeze_trunk needs MTP modules (mtp_depth > 0)"
        for name, p in self.named_parameters():  # tied lm_head.weight is tok_emb.weight: listed once, frozen
            p.requires_grad_(name.startswith("mtp."))
        self.trunk_frozen = True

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
                  shortlist: bool = False):
        """(mean CE, accuracy) of lm_head(norm(h)) [B, T, d] vs target [B, T], over a random
        `frac` of the positions (a fixed count, so no sync). In training liger and _LinearCrossEntropy take the
        logits' gradients chunk by chunk on the spot; without grad (eval, decoding) the logits exist ce_chunk
        tokens at a time. shortlist: CE over the set_shortlist() logits; targets outside it are skipped, and CE and
        accuracy are over the rest (a tensor count: no sync)."""
        h, target = h.flatten(0, 1), target.flatten()
        if frac < 1.0:
            keep = torch.randperm(len(target), device=h.device)[: max(1, round(len(target) * frac))]
            h, target = h[keep], target[keep]
        x = norm(h)
        if self.vocab is not None:  # its own CE: the head for every row, a tail cluster for its rows only
            loss, hits = self.vocab.loss(x, target, self.ce_chunk, _part_loss)
            return loss / len(target), hits.float().mean()
        weight, n = self.lm_head.weight, len(target)
        if shortlist:  # weight[ids]: index_select, whose backward adds each row's gradient into lm_head.weight
            weight, target = weight[self.vocab_ids], self.vocab_remap[target]
            n = (target >= 0).sum().clamp_min(1)
        kind = self.ce_kind(x)
        if kind == "liger" and torch.is_grad_enabled():
            return _liger_loss_acc(weight, x, target)  # liger skips -100 targets (its ignore_index)
        if kind == "custom_chunked" and torch.is_grad_enabled():
            loss, correct = _custom_loss_correct(x, weight, target, self.ce_chunk, shortlist)
        else:
            step, loss, correct = (self.ce_chunk if kind != "plain" else 0) or len(target), 0, 0
            for i in range(0, len(target), step):
                logits, tc = F.linear(x[i : i + step], weight).float(), target[i : i + step]
                loss = loss + F.cross_entropy(logits, tc, reduction="sum")  # skips -100
                correct = correct + (logits.argmax(-1) == tc).sum()
        return loss / n, correct / n

    def forward(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """ids [B, T + 1] -> (L_main + mtp_lambda * mean_k L_k, main next-token accuracy). Training with the trunk
        frozen: (mean_k L_k, MTP head 1 accuracy), the trunk run without grad and no main CE."""
        T = ids.shape[1] - 1
        frozen = self.trunk_frozen and self.training
        with torch.no_grad() if frozen else nullcontext():  # frozen: h0 carries no graph into the trunk
            h0 = self.trunk(ids[:, :-1])
        heads = [] if frozen else [(0, h0, self.norm)]
        for k, (m, h) in enumerate(zip(self.mtp, self.mtp_hiddens(h0, ids) if self.mtp_active else []), 1):
            heads.append((k, h[:, : T - k], m.out_norm))  # position i predicts t_{i+k+1}
        losses, self.last = [], {}
        assert not (self.training and self.mtp_vocab and self.vocab_ids is None), "mtp_vocab: call set_shortlist()"
        for k, h, norm in heads:
            name, frac = ("main", 1.0) if k == 0 else (f"mtp{k}", self.mtp_ce_frac if self.training else 1.0)
            loss, acc = self.head_loss(h, norm, ids[:, k + 1 :], frac, bool(k and self.training and self.mtp_vocab))
            self.last[name] = (loss.detach(), acc.detach())
            if k and not self.training and self.vocab_ids is not None:  # eval: the head as a shortlist drafter
                self.last[f"{name}_sl"] = self.head_loss(h, norm, ids[:, k + 1 :], shortlist=True)
            losses.append(loss)
        if frozen:
            return torch.stack(losses).mean(), self.last["mtp1"][1]
        total = losses[0] + self.mtp_lambda * torch.stack(losses[1:]).mean() if len(losses) > 1 else losses[0]
        return total, self.last["main"][1]


def _pick(logits: torch.Tensor, seen: torch.Tensor, penalty: float) -> torch.Tensor:
    """Greedy choice after a CTRL-style repetition penalty on seen tokens (CTRL: seen logits / penalty if > 0, else * penalty).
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
    V = model.vocab_size
    cache, seen = KVCache(len(model.layers)), _seen(prompt, V)
    h = model.trunk(prompt, 0, cache)
    out = [_pick(model.out_logits(model.norm(h[:, -1:])), seen, repetition_penalty)]
    for _ in range(max_new - 1):
        seen = seen.index_fill(0, out[-1].flatten(), True)
        out.append(_pick(model.out_logits(model.norm(model.trunk(out[-1], len(cache), cache))), seen,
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
        """h [1, 1, d] (already normed) -> (token [1, 1], slot [1, 1])."""
        logits = F.linear(h.to(self.w.dtype), self.w)
        if penalty != 1.0:
            logits = torch.where(seen[: self.K], torch.where(logits > 0, logits / penalty, logits * penalty), logits)
        slot = logits.argmax(-1)
        return (slot if self.ids is None else self.ids[slot]), slot


@torch.no_grad()
def speculative_greedy(model: MTPLM, prompt: torch.Tensor, max_new: int, draft_k: int | None = None,
                       repetition_penalty: float = 1.0, draft_vocab: torch.Tensor | None = None
                       ) -> tuple[torch.Tensor, dict]:
    """Greedy decoding where the first draft_k MTP modules (default: all) draft draft_k tokens and one main
    forward verifies them. Same repetition_penalty rule as ar_greedy, applied to drafts and checks alike.

    draft_vocab: token ids [K] the drafts are picked from (DraftHead); None = the full vocabulary.

    Returns ([1, max_new] tokens, equal to ar_greedy, and stats): stats["accepted"][s] = drafts kept by
    main forward s (tokens committed by it = that + 1); stats["drafts"][s] = (known tokens, drafts made).
    """
    mods = model.mtp[: len(model.mtp) if draft_k is None else draft_k]
    D, P, V, pen = len(mods), prompt.shape[1], model.lm_head.out_features, repetition_penalty
    assert P + max_new + D <= model.max_seq_len, "RoPE table too short for prompt + max_new + drafts"
    head = DraftHead(model, draft_vocab, prompt.device)
    main, caches = KVCache(len(model.layers)), [KVCache(1) for _ in range(D)]
    h0 = model.trunk(prompt, 0, main)
    # hid[k] = h^k at the positions whose inputs are all real tokens (cached), so no draft can change them
    hid = [h0] + [h0[:, :0]] * D
    seen, seen_d = _seen(prompt, V), head.seen(prompt)  # tokens of prompt + committed output (full / draft slots)
    seq, p = prompt, _pick(model.lm_head(model.norm(h0[:, -1:])), seen, pen)  # p = t_{n+1}, main's choice
    stats = {"accepted": [], "drafts": []}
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
            d, slot = head.pick(m.out_norm(hk[:, -1:]), dseen, pen)  # draft for t_{n+1+k}
            drafts.append(d)
            dseen = dseen.index_fill(0, slot.flatten(), True)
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
    return torch.cat([seq[:, P:], p], 1)[:, :max_new], stats
