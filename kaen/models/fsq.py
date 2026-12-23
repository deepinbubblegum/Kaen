"""Finite Scalar Quantization (FSQ) and a multiscale residual variant.

FSQ: Mentzer et al., 2023, "Finite Scalar Quantization: VQ-VAE Made Simple".
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def round_ste(x: torch.Tensor) -> torch.Tensor:
    """Round with a straight-through gradient."""
    return x + (x.round() - x).detach()


class FSQ(nn.Module):
    """Parameter-free scalar quantizer. Codes live in [-1, 1] per dimension.

    levels=[8, 8, 8, 5] -> latent dim 4, codebook size 2560.
    """

    def __init__(self, levels: list[int] = (8, 8, 8, 5), eps: float = 1e-3):
        super().__init__()
        levels_t = torch.tensor(list(levels), dtype=torch.long)
        basis = torch.cumprod(torch.tensor([1] + list(levels[:-1]), dtype=torch.long), dim=0)
        self.register_buffer("_levels", levels_t, persistent=False)
        self.register_buffer("_basis", basis, persistent=False)
        self.eps = eps
        self.dim = len(levels)
        self.codebook_size = int(levels_t.prod())

    @property
    def _half_width(self) -> torch.Tensor:
        return (self._levels // 2).float()

    def bound(self, z: torch.Tensor) -> torch.Tensor:
        """Squash z so that rounding yields exactly L distinct integer values per dim."""
        levels = self._levels.float()
        half_l = (levels - 1) * (1 + self.eps) / 2
        offset = torch.where(self._levels % 2 == 0, 0.5, 0.0)
        shift = torch.atanh(offset / half_l)
        return torch.tanh(z + shift) * half_l - offset

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """z: [..., dim] -> (codes [..., dim] in [-1, 1] with STE grads, indices [...])."""
        assert z.shape[-1] == self.dim, f"expected last dim {self.dim}, got {z.shape[-1]}"
        z = z.float()  # quantize in fp32 even under autocast
        codes = round_ste(self.bound(z)) / self._half_width
        return codes, self.codes_to_indices(codes)

    def codes_to_indices(self, codes: torch.Tensor) -> torch.Tensor:
        digits = (codes.float() * self._half_width + self._half_width).round().long()
        return (digits * self._basis).sum(dim=-1)

    def indices_to_codes(self, indices: torch.Tensor) -> torch.Tensor:
        digits = (indices.long().unsqueeze(-1) // self._basis) % self._levels
        return (digits.float() - self._half_width) / self._half_width


class MultiscaleResidualFSQ(nn.Module):
    """Coarse-to-fine residual FSQ over a block of `block_size` positions.

    Level k quantizes the current residual at r_k positions (r = level_schedule),
    upsamples back to block_size, adds to z_hat and subtracts from the residual.
    """

    def __init__(
        self,
        d_model: int = 512,
        level_schedule: list[int] = (1, 2, 4, 8, 16),
        fsq_levels: list[int] = (8, 8, 8, 5),
        block_size: int = 32,
        level_dropout_p: float = 0.0,
    ):
        super().__init__()
        assert all(block_size % r == 0 for r in level_schedule), "each level must divide block_size"
        self.level_schedule = list(level_schedule)
        self.block_size = block_size
        self.level_dropout_p = level_dropout_p
        self.fsq = FSQ(fsq_levels)
        n = len(self.level_schedule)
        self.proj_in = nn.ModuleList(nn.Linear(d_model, self.fsq.dim) for _ in range(n))
        self.proj_out = nn.ModuleList(nn.Linear(self.fsq.dim, d_model) for _ in range(n))
        # Lightweight depthwise conv smooths the nearest-neighbour upsampling.
        self.refine = nn.ModuleList(
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model) for _ in range(n)
        )

    @property
    def num_levels(self) -> int:
        return len(self.level_schedule)

    def _decode_level(self, k: int, codes: torch.Tensor) -> torch.Tensor:
        """codes [B, r_k, fsq_dim] -> contribution [B, block_size, d_model]."""
        h = self.proj_out[k](codes.to(self.proj_out[k].weight.dtype)).transpose(1, 2)  # [B, d, r_k]
        h = F.interpolate(h, size=self.block_size, mode="nearest")
        h = h + self.refine[k](h)
        return h.transpose(1, 2)

    def forward(self, z: torch.Tensor, active_levels: int | None = None):
        """z: [B, block_size, d_model].

        active_levels: use only the first k levels in z_hat. If None, all levels are used,
        except in training with level_dropout_p > 0, where each sample gets a random
        cutoff k ~ U{1..K} with probability level_dropout_p.

        Returns (z_hat [B, T, d], indices: list of K tensors [B, r_k]). Indices are always
        computed for every level so Stage 2 targets are complete.
        """
        B, T, _ = z.shape
        assert T == self.block_size, f"expected block_size {self.block_size}, got {T}"
        K = self.num_levels
        if active_levels is not None:
            cutoff = torch.full((B,), active_levels, device=z.device)
        elif self.training and self.level_dropout_p > 0:
            rand_k = torch.randint(1, K + 1, (B,), device=z.device)
            use_rand = torch.rand(B, device=z.device) < self.level_dropout_p
            cutoff = torch.where(use_rand, rand_k, torch.full_like(rand_k, K))
        else:
            cutoff = torch.full((B,), K, device=z.device)

        residual = z
        z_hat = torch.zeros_like(z)
        indices = []
        for k, r in enumerate(self.level_schedule):
            down = F.adaptive_avg_pool1d(residual.transpose(1, 2), r).transpose(1, 2)  # [B, r, d]
            codes, idx = self.fsq(self.proj_in[k](down))
            up = self._decode_level(k, codes).to(z.dtype)
            keep = (cutoff > k).to(z.dtype).view(B, 1, 1)
            z_hat = z_hat + keep * up
            residual = residual - up
            indices.append(idx)
        return z_hat, indices

    def reconstruct_from_indices(self, indices_list: list[torch.Tensor]) -> torch.Tensor:
        """Rebuild z_hat from a prefix of levels: list of [B, r_k] index tensors (len 1..K)."""
        assert 1 <= len(indices_list) <= self.num_levels
        z_hat = None
        for k, idx in enumerate(indices_list):
            assert idx.shape[-1] == self.level_schedule[k], f"level {k}: bad shape {tuple(idx.shape)}"
            up = self._decode_level(k, self.fsq.indices_to_codes(idx))
            z_hat = up if z_hat is None else z_hat + up
        return z_hat
