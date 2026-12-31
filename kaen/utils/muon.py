"""Muon (https://kellerjordan.github.io/posts/muon/) for the 2D weights of the blocks; the trainer keeps the
embedding (= the tied lm_head) and the norms on AdamW (make_optimizer).

torch.optim.Muon's update with adjust_lr_fn="match_rms_adamw" (Moonshot: lr x 0.2 sqrt(max(rows, cols)), so AdamW's
lr and weight decay carry over), with two changes:
- Newton-Schulz in bf16 only where the GPU runs it natively; else fp32 (ns_dtype_for), or fp16 when asked
  (train.muon_ns_dtype: a T4's tensor cores run fp16, not fp32 or bf16). torch.optim.Muon always casts to bf16, which
  a T4 (sm_75) only emulates. The normalization runs in fp32 before the cast, whatever the iterations' dtype: a raw
  gradient's scale (|G|_F^2) overflows or underflows fp16, while the normalized matrix (|X|_F = 1) fits it.
- Newton-Schulz batched over the matrices of one shape: one chain of baddbmm per shape, not per matrix. torch's
  Muon has no foreach path, and at 22M params the 80 small matrices make the step launch-bound.
- A 3D weight [n, rows, cols] (blocks.MoE's stacked experts) is n matrices, each orthogonalized and scaled on its own.
- momentum_dtype bf16 keeps the momentum buffers in half the bytes (2 GB less at 1B params); each step's momentum
  and Nesterov update are still computed in fp32, one tensor at a time.
"""
from __future__ import annotations

import math

import torch
from torch.optim._muon import DEFAULT_A, DEFAULT_B, DEFAULT_C, EPS  # torch's (Keller Jordan's) quintic

STACK_CAP = 2**26  # elements one Newton-Schulz call stacks at most (a shape with more params is split)


def newton_schulz(g: torch.Tensor, steps: int = 5, dtype: torch.dtype | None = None) -> torch.Tensor:
    """torch.optim.Muon's orthogonalization of each matrix of g [n, rows, cols]: about U V^T of its SVD (singular
    values land near 1, not exactly on it). g / |g|_F in fp32 (fp64 stays fp64), then the iterations and the result
    in dtype (default g's)."""
    tall = g.size(-2) > g.size(-1)
    x = (g.mT if tall else g).to(torch.promote_types(g.dtype, torch.float32))
    x = (x / x.norm(dim=(-2, -1), keepdim=True).clamp(min=EPS)).to(dtype or g.dtype)  # spectral norm <= 1
    for _ in range(steps):
        a = x @ x.mT
        x = torch.baddbmm(x, torch.baddbmm(a, a, a, beta=DEFAULT_B, alpha=DEFAULT_C), x, beta=DEFAULT_A)
    return x.mT if tall else x


def ns_dtype_for(device: torch.device) -> torch.dtype:
    """The default: bf16 where the GPU runs it natively (Ampere and newer), else fp32 (CPU, T4). fp16 is opt-in."""
    native = device.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
    return torch.bfloat16 if native else torch.float32


class Muon(torch.optim.Optimizer):
    """Nesterov momentum, Newton-Schulz, decoupled weight decay lr x weight_decay (as AdamW's), and the update
    scaled by lr x 0.2 sqrt(max(rows, cols)). Params with no grad are left alone (no momentum, no decay).
    step() overwrites each p.grad with its Nesterov update: no fp32 copy of every grad (2 GB at 497M params)."""

    def __init__(self, params, lr: float = 1e-3, weight_decay: float = 0.1, momentum: float = 0.95,
                 nesterov: bool = True, ns_steps: int = 5, ns_dtype: torch.dtype | None = None,
                 momentum_dtype: torch.dtype | None = None):
        super().__init__(params, {"lr": lr, "weight_decay": weight_decay, "momentum": momentum,
                                  "nesterov": nesterov, "ns_steps": ns_steps})
        ps = [p for g in self.param_groups for p in g["params"]]
        assert all(p.ndim in (2, 3) for p in ps), "Muon takes 2D (or stacked 3D) weights (embeddings and norms: AdamW)"
        self.ns_dtype = ns_dtype or ns_dtype_for(ps[0].device)
        self.momentum_dtype = momentum_dtype  # None: the params' dtype

    def load_state_dict(self, state_dict: dict) -> None:
        super().load_state_dict(state_dict)  # casts every buffer to its param's dtype: back to momentum_dtype
        if self.momentum_dtype is not None:
            for st in self.state.values():
                st["momentum_buffer"] = st["momentum_buffer"].to(self.momentum_dtype)

    @torch.no_grad()
    def step(self, closure=None):
        assert closure is None
        for group in self.param_groups:
            ps = [p for p in group["params"] if p.grad is not None]
            if not ps:
                continue
            lr, m, grads = group["lr"], group["momentum"], [p.grad for p in ps]
            bufs = [self.state[p].setdefault("momentum_buffer", torch.zeros_like(p, dtype=self.momentum_dtype))
                    for p in ps]
            same = bufs[0].dtype == grads[0].dtype
            if same:
                torch._foreach_lerp_(bufs, grads, 1 - m)
                if group["nesterov"]:
                    torch._foreach_lerp_(grads, bufs, m)  # in place: the trainer drops the grads after the step
            else:  # 16-bit buffers: the grads' fp32 math, one tensor's copy at a time, the update written into the grad
                for b, g in zip(bufs, grads):
                    f = b.to(g.dtype).lerp_(g, 1 - m)
                    b.copy_(f)
                    if group["nesterov"]:
                        g.lerp_(f, m)
                    else:
                        g.copy_(f)
            ups = bufs if same and not group["nesterov"] else grads
            torch._foreach_mul_(ps, 1 - lr * group["weight_decay"])
            by_shape: dict = {}
            for p, u in zip(ps, ups):
                by_shape.setdefault(p.shape, []).append((p, u))
            for shape, pu in by_shape.items():
                per = max(1, STACK_CAP // math.prod(shape))
                for i in range(0, len(pu), per):
                    pp, uu = zip(*pu[i : i + per])
                    g = torch.stack(uu)
                    o = newton_schulz(g.flatten(0, -3), group["ns_steps"], self.ns_dtype).view(g.shape)
                    del g
                    torch._foreach_add_(list(pp), list(o.to(pp[0].dtype).unbind()),
                                        alpha=-lr * 0.2 * math.sqrt(max(shape[-2:])))
