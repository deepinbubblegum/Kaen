"""Draft-vocabulary shortlists (FR-Spec style): the most frequent token ids of the training stream."""
from __future__ import annotations

import os

import torch


def token_counts(bin_path: str, vocab_size: int, chunk: int = 1 << 22) -> torch.Tensor:
    """Count of each token id in a flat uint16 token file (stored as int16, like BlockData), read in chunks."""
    n = os.path.getsize(bin_path) // 2
    stream = torch.from_file(bin_path, size=n, dtype=torch.int16)
    counts = torch.zeros(vocab_size, dtype=torch.long)
    for i in range(0, n, chunk):
        counts += torch.bincount(stream[i : i + chunk].long() & 0xFFFF, minlength=vocab_size)[:vocab_size]
    return counts


def frequency_shortlist(counts: torch.Tensor, k: int) -> torch.Tensor:
    """The k most frequent ids, most frequent first (ties: lower id first)."""
    return torch.sort(counts, descending=True, stable=True).indices[:k]
