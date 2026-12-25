"""KV-cache for Kaen's eager decoders (kaen/models/mtp.py)."""
from __future__ import annotations

import torch

KV = tuple[torch.Tensor, torch.Tensor]


class KVCache:
    """Per-layer (k, v) tensors [B, H_kv, T, Dh], grown by concatenation along T.

    shortcut: torch.cat on every append is O(T) per step; preallocate fixed buffers if long-context
    generation speed matters.
    """

    def __init__(self, n_layers: int):
        self.layers: list[KV | None] = [None] * n_layers

    def __len__(self) -> int:
        kv = self.layers[0]
        return 0 if kv is None else kv[0].shape[2]

    def get(self, layer: int) -> KV | None:
        return self.layers[layer]

    def append(self, layer: int, kv: KV) -> None:
        old = self.layers[layer]
        self.layers[layer] = kv if old is None else (torch.cat([old[0], kv[0]], 2), torch.cat([old[1], kv[1]], 2))

    def clear(self) -> None:
        self.layers = [None] * len(self.layers)

    def crop(self, n: int) -> None:
        """Keep only the first n positions (drops rejected speculative tokens)."""
        self.layers = [None if kv is None else (kv[0][:, :, :n], kv[1][:, :, :n]) for kv in self.layers]

