"""Shared Transformer building blocks: RMSNorm, RoPE, SwiGLU, MoE, GQA attention, TransformerBlock."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

KV = tuple[torch.Tensor, torch.Tensor]  # (k, v), each [B, H_kv, T, Dh], RoPE already applied to k


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x * rsqrt(mean(x^2) + eps) * weight in fused kernels (fp32 accumulation inside, forward and backward). A
        16-bit x (q / k under autocast) is normalized in fp32, rounded to its dtype, then scaled by the fp32 weight
        (an output of the weight's dtype), as x.float() ... .type_as(x) * weight did: F.rms_norm with a weight of
        another dtype would fall back to unfused ops and round once more."""
        if x.dtype == self.weight.dtype:
            return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)
        return F.rms_norm(x, (x.shape[-1],), eps=self.eps) * self.weight


class RotaryEmbedding(nn.Module):
    """Rotary position embedding (rotate-half form), cached up to max_seq_len."""

    def __init__(self, head_dim: int, max_seq_len: int = 4096, base: float = 10000.0):
        super().__init__()
        assert head_dim % 2 == 0, "head_dim must be even for RoPE"
        self.max_seq_len = max_seq_len
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_seq_len).float()
        freqs = torch.outer(t, inv_freq)  # [T, head_dim/2]
        emb = torch.cat([freqs, freqs], dim=-1)  # [T, head_dim]
        self.register_buffer("cos", emb.cos(), persistent=False)
        self.register_buffer("sin", emb.sin(), persistent=False)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([-x2, x1], dim=-1)

    def rotate(self, x: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        """x: [B, H, T, Dh]; position_ids: [T] (shared across the batch)."""
        cos = self.cos[position_ids].to(x.dtype)
        sin = self.sin[position_ids].to(x.dtype)
        return x * cos + self._rotate_half(x) * sin


def swiglu_hidden(dim: int, multiple_of: int = 64) -> int:
    """The dense SwiGLU's hidden size: 8 / 3 of dim, rounded up to a multiple of `multiple_of`."""
    return multiple_of * ((int(8 * dim / 3) + multiple_of - 1) // multiple_of)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int | None = None, multiple_of: int = 64):
        super().__init__()
        hidden_dim = hidden_dim or swiglu_hidden(dim, multiple_of)
        self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


def _expert_weights(w_gate: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor, dt: torch.dtype):
    """The experts' weights in the compute dtype: gate | up as one [E, 2h, d] (one matmul per expert), down."""
    return torch.cat([w_gate.to(dt), w_up.to(dt)], 1), w_down.to(dt)


class _Experts(torch.autograd.Function):
    """SwiGLU experts over rows grouped by expert (counts[e] rows each, in expert order), in x's dtype. The 16-bit
    weights are made in forward and again in backward, never kept in between: autograd through .to() kept them from
    forward to backward, ~1.9 GB at 1B params. Kept: the rows, gate | up, silu(gate) and the hidden. Every expert's
    weights get a gradient, zero with no rows. Weight grads are computed in x's dtype and cast once, as through .to()."""

    @staticmethod
    def forward(ctx, x, w_gate, w_up, w_down, counts):
        gu, wd = _expert_weights(w_gate, w_up, w_down, x.dtype)
        h, n_rows = w_gate.shape[1], x.shape[0]
        ab, s, hid, y = x.new_empty(n_rows, 2 * h), x.new_empty(n_rows, h), x.new_empty(n_rows, h), x.new_empty(x.shape)
        off = 0
        for e, n in enumerate(counts):
            r = slice(off, off + n)
            off += n
            torch.mm(x[r], gu[e].T, out=ab[r])
            torch.ops.aten.silu.out(ab[r, :h], out=s[r])
            torch.mul(s[r], ab[r, h:], out=hid[r])
            torch.mm(hid[r], wd[e].T, out=y[r])
        ctx.save_for_backward(x, ab, s, hid, w_gate, w_up, w_down)
        ctx.counts = counts
        return y

    @staticmethod
    def backward(ctx, gy):
        x, ab, s, hid, w_gate, w_up, w_down = ctx.saved_tensors
        gu, wd = _expert_weights(w_gate, w_up, w_down, x.dtype)
        h, gy = w_gate.shape[1], gy.contiguous()
        gx, gab = torch.empty_like(x), torch.empty_like(ab)
        ggu, gwd = gu.new_zeros(gu.shape), wd.new_zeros(wd.shape)
        off = 0
        for e, n in enumerate(ctx.counts):
            r = slice(off, off + n)
            off += n
            torch.mm(gy[r].T, hid[r], out=gwd[e])
            ghid = gy[r] @ wd[e]
            torch.mul(ghid, s[r], out=gab[r, h:])
            torch.ops.aten.silu_backward.grad_input(ghid * ab[r, h:], ab[r, :h], grad_input=gab[r, :h])
            torch.mm(gab[r], gu[e], out=gx[r])
            torch.mm(gab[r].T, x[r], out=ggu[e])
        ggu = ggu.to(w_gate.dtype)
        return gx, ggu[:, :h], ggu[:, h:], gwd.to(w_down.dtype), None


class MoE(nn.Module):
    """Mixture of SwiGLU experts in place of the dense SwiGLU. Each token goes to its top_k experts (DeepSeek-V3
    routing: sigmoid affinities; the chosen ones, renormalized, weight the experts' outputs). Load balance without an
    aux loss: a per-expert `bias` steers only the choice, and update_bias() (after each optimizer step) moves it
    toward the experts that got fewer tokens. hidden_dim 0 = the dense hidden // top_k: a token then costs the dense
    SwiGLU's FLOPs while the layer holds n_experts / top_k times its weights.
    The experts' weights are stacked [n_experts, out, in] (Muon orthogonalizes each expert's matrix on its own). The
    (token, expert) pairs are sorted by expert and each expert runs on its contiguous slice: no token is dropped and
    nothing is padded (a batch's topic skews its loads: padding every expert to the busiest one's rows, as one bmm
    would, cost ~2.5x the expert FLOPs on 22M runs); one host sync per layer reads the slice sizes."""

    def __init__(self, dim: int, n_experts: int, top_k: int = 2, hidden_dim: int = 0):
        super().__init__()
        assert 2 <= top_k <= n_experts, "top_k >= 2 (one expert's renormalized weight is 1: no router gradient)"
        self.n_experts, self.top_k = n_experts, top_k
        h = hidden_dim or swiglu_hidden(dim) // top_k
        self.router = nn.Linear(dim, n_experts, bias=False)
        self.w_gate = nn.Parameter(torch.randn(n_experts, h, dim) * 0.02)  # nn.Linear's [out, in], per expert
        self.w_up = nn.Parameter(torch.randn(n_experts, h, dim) * 0.02)
        self.w_down = nn.Parameter(torch.randn(n_experts, dim, h) * 0.02)
        self.register_buffer("bias", torch.zeros(n_experts))  # in checkpoints: the routing depends on it
        self.register_buffer("load", torch.zeros(n_experts), persistent=False)  # tokens per expert since update_bias

    def forward(self, x: torch.Tensor, route: torch.Tensor | None = None) -> torch.Tensor:
        """route: what the router reads in x's place (same shape), e.g. a chunk's concept for all its tokens."""
        flat = x.reshape(-1, x.shape[-1])
        E, k = self.n_experts, self.top_k
        s = torch.sigmoid(self.router(flat if route is None else route.reshape(flat.shape)).float())  # [N, E]
        idx = (s + self.bias).topk(k, dim=-1).indices  # [N, k]
        w = s.gather(1, idx)
        w = (w / w.sum(-1, keepdim=True)).flatten()
        e = idx.flatten()  # (token, slot) pairs, token by token
        counts = torch.bincount(e, minlength=E)
        if self.training:
            self.load += counts
        order = e.argsort(stable=True)  # pairs grouped by expert
        # Rows and weights cast to autocast's dtype once per layer (_Experts), gate | up as one matmul per expert: no
        # per-expert casts, and x's grad from gate and up sums inside that matmul. -2.2 ms of 25 per layer's fwd+bwd
        # at 64 x 256 tokens (MoE ~150M); the parameters stay w_gate / w_up (Muon: separate matrices)
        dt = torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else flat.dtype
        ys = _Experts.apply(flat[order // k].to(dt), self.w_gate, self.w_up, self.w_down,
                            counts.tolist())  # the one host sync
        y = ys.new_empty(ys.shape).index_copy(0, order, ys)  # back to (token, slot) order
        return (y * w[:, None]).view(-1, k, flat.shape[-1]).sum(1).view(x.shape)

    def idle_params(self) -> int:
        """Expert weights a token does not run through: (n_experts - top_k) of the n_experts."""
        n = self.w_gate.numel() + self.w_up.numel() + self.w_down.numel()
        return n * (self.n_experts - self.top_k) // self.n_experts

    @torch.no_grad()
    def update_bias(self, rate: float = 1e-3) -> None:
        """DeepSeek-V3's bias step: +rate for experts below the mean load since the last call, -rate above."""
        if self.load.sum() > 0:
            self.bias += rate * torch.sign(self.load.mean() - self.load)
            self.load.zero_()


def _head_norm(norm: RMSNorm, x: torch.Tensor) -> torch.Tensor:
    """qk_norm's RMSNorm in x's dtype: the fp32 weight cast down, so q / k (and RoPE on them) stay 16-bit under
    autocast. With the fp32 weight they came out fp32 (+1.8 ms per block of 32 x 256 tokens on a 3060, vs +0.8)."""
    return F.rms_norm(x, (x.shape[-1],), eps=norm.eps) * norm.weight.to(x.dtype)


class Attention(nn.Module):
    """Multi-head / grouped-query attention with RoPE, optional explicit positions and past KV."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0, max_seq_len: int = 4096,
                 n_kv_heads: int | None = None, qk_norm: bool = False, value_residual: bool = False):
        super().__init__()
        n_kv_heads = n_kv_heads or n_heads
        assert d_model % n_heads == 0 and n_heads % n_kv_heads == 0
        self.n_heads, self.n_kv_heads = n_heads, n_kv_heads
        self.head_dim = d_model // n_heads
        # Fused [q | k | v] projection (same layout as plain MHA when n_kv_heads == n_heads).
        self.qkv = nn.Linear(d_model, (n_heads + 2 * n_kv_heads) * self.head_dim, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.rope = RotaryEmbedding(self.head_dim, max_seq_len)
        self.dropout = dropout
        # qk_norm: per-head RMSNorm on q and k before RoPE (bounds attention logits). Off = no extra weights,
        # so checkpoints saved without it load unchanged.
        self.q_norm = RMSNorm(self.head_dim) if qk_norm else None
        self.k_norm = RMSNorm(self.head_dim) if qk_norm else None
        # value_residual (ResFormer): v = v_lambda[0] * v + v_lambda[1] * v1, v1 = the first block's values of the
        # same tokens. 1D: AdamW without weight decay. Off = no extra weights (checkpoints load unchanged).
        self.v_lambda = nn.Parameter(torch.tensor([0.5, 0.5])) if value_residual else None

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None, is_causal: bool = False,
                position_ids: torch.Tensor | None = None, past_kv: KV | None = None, v1: torch.Tensor | None = None):
        """attn_mask: bool [Tq, Tk] (True = may attend), Tk = past + Tq. v1: [B, H_kv, T, Dh], the first block's
        values of these tokens (value_residual), mixed in at H_kv heads, before the GQA repeat and the cache.

        Returns (output [B, T, C], new_kv) where new_kv holds only this call's keys/values (values mixed).
        """
        B, T, C = x.shape
        H, Hkv, Dh = self.n_heads, self.n_kv_heads, self.head_dim
        q, k, v = self.qkv(x).split([H * Dh, Hkv * Dh, Hkv * Dh], dim=-1)
        q, k = q.view(B, T, H, Dh), k.view(B, T, Hkv, Dh)
        if self.q_norm is not None:  # before the head transpose: rows contiguous, no copy
            q, k = _head_norm(self.q_norm, q), _head_norm(self.k_norm, k)
        q, k = q.transpose(1, 2), k.transpose(1, 2)
        v = v.view(B, T, Hkv, Dh).transpose(1, 2)
        if self.v_lambda is not None:
            v = self.v_lambda[0] * v + self.v_lambda[1] * v1  # 0-dim fp32 x fp16: stays fp16 under autocast
        if position_ids is None:
            position_ids = torch.arange(T, device=x.device)
        q, k = self.rope.rotate(q, position_ids), self.rope.rotate(k, position_ids)
        new_kv = (k, v)
        if past_kv is not None:
            k = torch.cat([past_kv[0].to(k.dtype), k], dim=2)
            v = torch.cat([past_kv[1].to(v.dtype), v], dim=2)
            assert not is_causal or attn_mask is not None, "is_causal with past_kv needs an explicit mask"
        if Hkv != H:
            k = k.repeat_interleave(H // Hkv, dim=1)
            v = v.repeat_interleave(H // Hkv, dim=1)
        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal and attn_mask is None,
        )
        return self.out(y.transpose(1, 2).reshape(B, T, C)), new_kv


class TransformerBlock(nn.Module):
    """Pre-norm block. Bidirectional by default (is_causal=False)."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0, max_seq_len: int = 4096,
                 n_kv_heads: int | None = None, qk_norm: bool = False, value_residual: bool = False,
                 moe: tuple[int, int, int] | None = None):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = Attention(d_model, n_heads, dropout, max_seq_len, n_kv_heads, qk_norm, value_residual)
        self.norm2 = RMSNorm(d_model)
        self.mlp = MoE(d_model, *moe) if moe else SwiGLU(d_model)  # moe: (n_experts, top_k, hidden_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None, is_causal: bool = False,
                position_ids: torch.Tensor | None = None, past_kv: KV | None = None, return_kv: bool = False,
                v1: torch.Tensor | None = None, route: torch.Tensor | None = None):
        h, new_kv = self.attn(self.norm1(x), attn_mask, is_causal, position_ids, past_kv, v1)
        x = x + self.drop(h)
        x = x + self.drop(self.mlp(self.norm2(x)) if route is None else self.mlp(self.norm2(x), route))
        return (x, new_kv) if return_kv else x
