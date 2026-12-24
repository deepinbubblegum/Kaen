"""Shared Transformer building blocks: RMSNorm, RoPE, SwiGLU, GQA attention, TransformerBlock."""
from __future__ import annotations

import importlib.util
import sys
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

KV = tuple[torch.Tensor, torch.Tensor]  # (k, v), each [B, H_kv, T, Dh], RoPE already applied to k

try:
    from torch.nn.attention.flex_attention import BlockMask, create_block_mask, flex_attention
except ImportError:  # torch < 2.5
    BlockMask = create_block_mask = flex_attention = None


# ----------------------------------------------------------------------------- attention backends

def flex_unavailable_reason() -> str | None:
    """None if the fused flex_attention path can run here, else why not."""
    if flex_attention is None:
        return "torch.nn.attention.flex_attention not found (needs torch>=2.5)"
    if sys.platform == "win32":
        return "native Windows has no Triton"
    if not torch.cuda.is_available():
        return "no CUDA device"
    if importlib.util.find_spec("triton") is None:
        return "triton is not installed"
    return None


def resolve_attn_backend(requested: str) -> str:
    if requested not in ("sdpa", "flex"):
        raise ValueError(f"attn_backend must be 'sdpa' or 'flex', got {requested!r}")
    if requested == "flex" and (why := flex_unavailable_reason()):
        warnings.warn(f"attn_backend='flex' unavailable ({why}); falling back to 'sdpa'", stacklevel=2)
        return "sdpa"
    return requested


_compiled_flex = None


def _flex(q, k, v, block_mask, enable_gqa: bool):
    """Compiled (fused Triton kernel) on CUDA; eager reference implementation elsewhere (tests)."""
    global _compiled_flex
    fn = flex_attention
    if q.is_cuda:
        if _compiled_flex is None:
            _compiled_flex = torch.compile(flex_attention, dynamic=False)
        fn = _compiled_flex
    return fn(q, k, v, block_mask=block_mask, enable_gqa=enable_gqa)


def flex_block_mask(mask_mod, seq_len: int, device, batch: int | None = None):
    return create_block_mask(mask_mod, B=batch, H=None, Q_LEN=seq_len, KV_LEN=seq_len, device=device)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Normalize in fp32 for stability under bf16 autocast.
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return xf.type_as(x) * self.weight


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


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int | None = None, multiple_of: int = 64):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = int(8 * dim / 3)
            hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)
        self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class Attention(nn.Module):
    """Multi-head / grouped-query attention with RoPE, optional explicit positions and past KV."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0, max_seq_len: int = 4096,
                 n_kv_heads: int | None = None, qk_norm: bool = False):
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

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None, is_causal: bool = False,
                position_ids: torch.Tensor | None = None, past_kv: KV | None = None):
        """attn_mask: bool [Tq, Tk] (True = may attend), Tk = past + Tq; or a flex BlockMask (no past_kv).

        Returns (output [B, T, C], new_kv) where new_kv holds only this call's keys/values.
        """
        B, T, C = x.shape
        H, Hkv, Dh = self.n_heads, self.n_kv_heads, self.head_dim
        q, k, v = self.qkv(x).split([H * Dh, Hkv * Dh, Hkv * Dh], dim=-1)
        q = q.view(B, T, H, Dh).transpose(1, 2)
        k = k.view(B, T, Hkv, Dh).transpose(1, 2)
        v = v.view(B, T, Hkv, Dh).transpose(1, 2)
        if self.q_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        if position_ids is None:
            position_ids = torch.arange(T, device=x.device)
        q, k = self.rope.rotate(q, position_ids), self.rope.rotate(k, position_ids)
        new_kv = (k, v)
        if past_kv is not None:
            k = torch.cat([past_kv[0].to(k.dtype), k], dim=2)
            v = torch.cat([past_kv[1].to(v.dtype), v], dim=2)
            assert not is_causal or attn_mask is not None, "is_causal with past_kv needs an explicit mask"
        if BlockMask is not None and isinstance(attn_mask, BlockMask):
            assert past_kv is None and (self.dropout == 0 or not self.training), "flex path: no past_kv/dropout"
            y = _flex(q, k, v, attn_mask, enable_gqa=Hkv != H)
            return self.out(y.transpose(1, 2).reshape(B, T, C)), new_kv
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
                 n_kv_heads: int | None = None, qk_norm: bool = False):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = Attention(d_model, n_heads, dropout, max_seq_len, n_kv_heads, qk_norm)
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None, is_causal: bool = False,
                position_ids: torch.Tensor | None = None, past_kv: KV | None = None, return_kv: bool = False):
        h, new_kv = self.attn(self.norm1(x), attn_mask, is_causal, position_ids, past_kv)
        x = x + self.drop(h)
        x = x + self.drop(self.mlp(self.norm2(x)))
        return (x, new_kv) if return_kv else x
