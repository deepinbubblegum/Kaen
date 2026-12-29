"""Masked diffusion LM (MDLM: Sahoo et al. 2024; LLaDA: Nie et al. 2025) on the AR model's blocks.

The trunk is MTPLM's (TransformerBlock, RMSNorm, tied head) with bidirectional attention. A sequence x of L tokens
is noised at a time t ~ U(0, 1) by masking each token with probability t (linear schedule); the model predicts every
masked token from the unmasked ones. With this schedule the negative ELBO per token is
    E_t [ (1/t) * sum over masked i of -log p(x_i | x_unmasked) ] / L  =  integral over t in (0, 1) of the mean CE
of a masked token at mask rate t,
an upper bound on -log p(x) / L, so it is compared with an AR model's exact NLL per token on the same tokens.
The vocabulary has no free id, so a masked position's input is a learned vector (mask_emb), not a token.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import RMSNorm, TransformerBlock


class MaskedDiffusionLM(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, n_layers: int, n_heads: int, n_kv_heads: int,
                 max_seq_len: int = 1024, qk_norm: bool = False, value_residual: bool = False):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(TransformerBlock(d_model, n_heads, 0.0, max_seq_len, n_kv_heads, qk_norm,
                                                     value_residual and l > 0) for l in range(n_layers))
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
        self.lm_head.weight = self.tok_emb.weight
        self.mask_emb = nn.Parameter(torch.randn(d_model) * 0.02)  # 1D: AdamW, no weight decay (make_optimizer)

    def hidden(self, ids: torch.Tensor, masked: torch.Tensor) -> torch.Tensor:
        """ids [B, L], masked bool [B, L] -> normed hidden [B, L, d]; masked positions see mask_emb, not their id."""
        e = self.tok_emb(ids)
        x = torch.where(masked[..., None], self.mask_emb.to(e.dtype), e)
        pos, v1 = torch.arange(ids.shape[1], device=ids.device), None
        for l, blk in enumerate(self.layers):
            kw = {"v1": v1} if blk.attn.v_lambda is not None else {}
            x, kv = blk(x, is_causal=False, position_ids=pos, return_kv=True, **kw)
            if l == 0:
                v1 = kv[1]
        return self.norm(x)

    def forward(self, ids: torch.Tensor, t: torch.Tensor | None = None,
                generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """ids [B, L] -> (the negative ELBO per token of this batch, accuracy on the masked tokens). t [B]: each
        row's mask rate (default: stratified over the batch, one random offset, so every batch spans (0, 1))."""
        B, L = ids.shape
        dev = ids.device
        if t is None:
            t = (torch.arange(B, device=dev) + torch.rand((), device=dev, generator=generator)) / B
        t = t.clamp_min(1e-3)
        masked = torch.rand(B, L, device=dev, generator=generator) < t[:, None]
        h = self.hidden(ids, masked)
        rows, cols = masked.nonzero(as_tuple=True)
        logits = self.lm_head(h[rows, cols]).float()  # only the masked positions reach the head
        target = ids[rows, cols]
        ce = F.cross_entropy(logits, target, reduction="none")
        loss = (ce / t[rows]).sum() / (B * L)
        acc = (logits.argmax(-1) == target).float().mean() if len(target) else ce.new_zeros(())
        return loss, acc

    @torch.no_grad()
    def nelbo(self, ids: torch.Tensor, k: int = 16, seed: int = 0) -> torch.Tensor:
        """Negative ELBO per token of ids [B, L], summed over the rows: the integral over t of the mean masked CE by
        the midpoint rule at k mask rates (k forwards), masks from `seed` (the same masks at every call)."""
        g = torch.Generator(device=ids.device).manual_seed(seed)
        total = 0.0
        for j in range(k):
            t = torch.full((ids.shape[0],), (j + 0.5) / k, device=ids.device)
            loss, _ = self(ids, t, g)
            total = total + loss * ids.shape[0] / k
        return total
