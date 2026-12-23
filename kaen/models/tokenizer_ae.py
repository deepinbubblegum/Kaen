"""Stage 1: BlockConceptAutoencoder (token block -> multiscale FSQ codes -> token block)."""
from __future__ import annotations

from dataclasses import dataclass, field, fields

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import RMSNorm, TransformerBlock
from .fsq import MultiscaleResidualFSQ


@dataclass
class AEConfig:
    vocab_size: int = 32768
    d_model: int = 512
    n_heads: int = 8
    n_enc_layers: int = 4
    n_dec_layers: int = 4
    block_size: int = 32
    level_schedule: list[int] = field(default_factory=lambda: [1, 2, 4, 8, 16])
    fsq_levels: list[int] = field(default_factory=lambda: [8, 8, 8, 5])
    tie_weights: bool = True
    pad_token_id: int = 0
    dropout: float = 0.0
    level_dropout_p: float = 0.5

    @classmethod
    def from_dict(cls, d: dict) -> "AEConfig":
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown model config keys: {sorted(unknown)}")
        return cls(**d)


@dataclass
class AEOutput:
    logits: torch.Tensor  # [B, T, V]
    loss: torch.Tensor | None
    indices: list[torch.Tensor]  # K tensors [B, r_k]
    token_acc: torch.Tensor | None


class BlockConceptAutoencoder(nn.Module):
    def __init__(self, cfg: AEConfig):
        super().__init__()
        self.cfg = cfg
        T, d = cfg.block_size, cfg.d_model
        self.embed = nn.Embedding(cfg.vocab_size, d)
        self.encoder = nn.ModuleList(
            TransformerBlock(d, cfg.n_heads, cfg.dropout, max_seq_len=T) for _ in range(cfg.n_enc_layers)
        )
        self.enc_norm = RMSNorm(d)
        self.bottleneck = MultiscaleResidualFSQ(
            d, cfg.level_schedule, cfg.fsq_levels, T, cfg.level_dropout_p
        )
        # Absolute positions for the decoder: upsampled codes are piecewise constant, so RoPE alone
        # cannot tell apart positions that share a code.
        self.dec_pos = nn.Parameter(torch.zeros(1, T, d))
        self.decoder = nn.ModuleList(
            TransformerBlock(d, cfg.n_heads, cfg.dropout, max_seq_len=T) for _ in range(cfg.n_dec_layers)
        )
        self.dec_norm = RMSNorm(d)
        self.lm_head = nn.Linear(d, cfg.vocab_size, bias=False)
        self.apply(self._init_weights)
        if cfg.tie_weights:
            self.lm_head.weight = self.embed.weight

    @staticmethod
    def _init_weights(m: nn.Module):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())  # tied weights counted once

    def encode(self, input_ids: torch.Tensor) -> torch.Tensor:
        assert input_ids.shape[-1] == self.cfg.block_size
        x = self.embed(input_ids)
        for blk in self.encoder:
            x = blk(x)
        return self.enc_norm(x)

    def decode(self, z_hat: torch.Tensor) -> torch.Tensor:
        x = z_hat + self.dec_pos
        for blk in self.decoder:
            x = blk(x)
        return self.lm_head(self.dec_norm(x))

    def forward(self, input_ids: torch.Tensor, active_levels: int | None = None) -> AEOutput:
        z = self.encode(input_ids)
        z_hat, indices = self.bottleneck(z, active_levels=active_levels)
        logits = self.decode(z_hat)
        pad = self.cfg.pad_token_id
        loss = F.cross_entropy(
            logits.float().view(-1, logits.size(-1)), input_ids.view(-1), ignore_index=pad
        )
        with torch.no_grad():
            mask = input_ids != pad
            correct = (logits.argmax(-1) == input_ids) & mask
            token_acc = correct.sum().float() / mask.sum().clamp(min=1)
        return AEOutput(logits=logits, loss=loss, indices=indices, token_acc=token_acc)

    @torch.no_grad()
    def encode_to_indices(self, input_ids: torch.Tensor) -> list[torch.Tensor]:
        """[B, block_size] token ids -> list of K tensors [B, r_k] (deterministic, all levels)."""
        _, indices = self.bottleneck(self.encode(input_ids), active_levels=self.bottleneck.num_levels)
        return indices

    @torch.no_grad()
    def decode_from_indices(self, indices_list: list[torch.Tensor]) -> torch.Tensor:
        """Prefix of level indices -> logits [B, block_size, V]."""
        return self.decode(self.bottleneck.reconstruct_from_indices(indices_list))
