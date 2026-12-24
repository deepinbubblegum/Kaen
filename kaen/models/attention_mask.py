"""Hybrid block-causal attention for Kaen Stage 2 training.

Sequence layout for an unaligned prefix of P tokens (0 <= P < block_size) and N blocks:
    [ Clean stream: P + block_size * N tokens | Active stream: S * N slots ]
The prefix lives in the Clean stream only (no Active slots), so training sees histories whose
length is not a multiple of block_size, exactly like arbitrary-length prompts at inference.
where S = sum(level_schedule) + block_size (63 for [1,2,4,8,16] + 32), stored block-major and,
within a block, level-major (L1 slot, L2 slots, ..., L6 slots).

Rules (True = may attend):
    clean  -> clean : causal (k <= q)
    clean  -> active: never
    active(b, k) -> clean : prefix + tokens of blocks 0..b-1 (never its own block: no leakage)
    active(b, k) -> active: same block b, level <= k (causal across levels, bidirectional within)

Token-causal option (token_causal=True, option A: concepts plan, tokens are written left to right):
    token slot (b, j) -> clean : also tokens 0..j-1 of its own block b
    token slot (b, j) -> token slots of block b: offsets <= j only (concept slots unchanged)

Concept cutoff (l6_cutoff_drop): when Level 6 of block b may only use its first c concept levels,
its slots also stop attending to same-block concept slots of level >= c (their inputs carry z_hat).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class HybridLayout:
    n_blocks: int
    block_size: int
    prefix_len: int
    level_sizes: list[int]          # slots per level incl. Level 6 (= block_size)
    is_active: torch.Tensor         # [L] bool
    block_id: torch.Tensor          # [L] long (-1 for prefix tokens)
    level_id: torch.Tensor          # [L] long, -1 for clean
    slot_id: torch.Tensor           # [L] long, 0..S-1 within a block, -1 for clean
    position_ids: torch.Tensor      # [L] long, RoPE positions
    token_causal: bool = False      # token level writes left to right within its block (see module doc)

    @property
    def in_block(self) -> torch.Tensor:
        """[L] offset of each clean token / slot position inside its block (meaningless for the prefix)."""
        return self.position_ids - self.prefix_len - self.block_id * self.block_size

    @property
    def n_clean(self) -> int:
        return self.prefix_len + self.n_blocks * self.block_size

    @property
    def slots_per_block(self) -> int:
        return sum(self.level_sizes)


def level_sizes_for(level_schedule: list[int], block_size: int) -> list[int]:
    return list(level_schedule) + [block_size]


def active_block_layout(level_sizes: list[int], block_size: int, device=None):
    """Per-slot (level_id, slot_id, offset_in_block) for one active block."""
    level_id = torch.cat([torch.full((r,), k, dtype=torch.long) for k, r in enumerate(level_sizes)])
    offset = torch.cat([torch.arange(r) * (block_size // r) for r in level_sizes])
    slot_id = torch.arange(len(level_id))
    return level_id.to(device), slot_id.to(device), offset.to(device)


def build_layout(n_blocks: int, level_schedule: list[int], block_size: int = 32, device=None,
                 prefix_len: int = 0, token_causal: bool = False) -> HybridLayout:
    sizes = level_sizes_for(level_schedule, block_size)
    assert all(block_size % r == 0 for r in sizes)
    assert 0 <= prefix_len < block_size, "prefix_len must be in [0, block_size)"
    S = sum(sizes)
    n_clean = prefix_len + n_blocks * block_size
    lvl, slot, off = active_block_layout(sizes, block_size)

    clean_pos = torch.arange(n_clean)
    act_block = torch.arange(n_blocks).repeat_interleave(S)
    act_level = lvl.repeat(n_blocks)
    act_slot = slot.repeat(n_blocks)
    act_pos = prefix_len + act_block * block_size + off.repeat(n_blocks)

    layout = HybridLayout(
        n_blocks=n_blocks, block_size=block_size, prefix_len=prefix_len, level_sizes=sizes,
        is_active=torch.cat([torch.zeros(n_clean, dtype=torch.bool), torch.ones(S * n_blocks, dtype=torch.bool)]),
        block_id=torch.cat([(clean_pos - prefix_len).div(block_size, rounding_mode="floor"), act_block]),
        level_id=torch.cat([torch.full((n_clean,), -1, dtype=torch.long), act_level]),
        slot_id=torch.cat([torch.full((n_clean,), -1, dtype=torch.long), act_slot]),
        position_ids=torch.cat([clean_pos, act_pos]),
        token_causal=token_causal,
    )
    if device is not None:
        for name in ("is_active", "block_id", "level_id", "slot_id", "position_ids"):
            setattr(layout, name, getattr(layout, name).to(device))
    return layout


def build_hybrid_mask(layout: HybridLayout) -> torch.Tensor:
    """Bool mask [L, L] (row = query, col = key, True = may attend)."""
    act, blk, lvl = layout.is_active, layout.block_id, layout.level_id
    idx = torch.arange(len(act), device=act.device)
    qa, ka = act[:, None], act[None, :]
    clean_clean = ~qa & ~ka & (idx[None, :] <= idx[:, None])
    act_clean = qa & ~ka & (blk[None, :] < blk[:, None])
    act_act = qa & ka & (blk[None, :] == blk[:, None]) & (lvl[None, :] <= lvl[:, None])
    if layout.token_causal:
        top, off = len(layout.level_sizes) - 1, layout.in_block
        q_tok, k_tok = (act & (lvl == top))[:, None], (act & (lvl == top))[None, :]
        before = off[None, :] < off[:, None]
        same = blk[None, :] == blk[:, None]
        act_clean = act_clean | (q_tok & ~ka & same & before)
        act_act = act_act & ~(q_tok & k_tok & (off[None, :] > off[:, None]))
    return clean_clean | act_clean | act_act


def l6_cutoff_drop(layout: HybridLayout, cut: torch.Tensor) -> torch.Tensor:
    """[B, L, L] bool, True = remove: Level 6 queries of block n vs same-block concept slots of level >= cut[:, n].

    cut: [B, N] number of concept levels (0..K) Level 6 may use per block.
    """
    act, blk, lvl = layout.is_active, layout.block_id, layout.level_id
    top = len(layout.level_sizes) - 1  # Level 6 id
    q_l6 = act & (lvl == top)
    k_concept = act & (lvl < top)
    pair = q_l6[:, None] & k_concept[None, :] & (blk[:, None] == blk[None, :])  # [L, L]
    cut_q = cut[:, blk.clamp(min=0)]  # [B, L]; only Level 6 rows matter
    return pair[None] & (lvl[None, None, :] >= cut_q[:, :, None])


def assert_no_leakage(mask: torch.Tensor, layout: HybridLayout) -> None:
    """Independent check of the invariants above; raises AssertionError on any violation."""
    L = len(layout.is_active)
    assert mask.shape == (L, L) and mask.dtype == torch.bool
    act, blk, lvl = layout.is_active.cpu(), layout.block_id.cpu(), layout.level_id.cpu()
    off, top = layout.in_block.cpu(), len(layout.level_sizes) - 1
    m = mask.cpu()
    assert m.any(dim=1).all(), "some query attends to nothing"
    # clean never sees active
    assert not m[~act][:, act].any(), "clean -> active leak"
    # clean is exactly causal over clean
    cc = m[~act][:, ~act]
    assert torch.equal(cc, torch.tril(torch.ones_like(cc))), "clean stream not causal"
    for b in range(layout.n_blocks):
        q = act & (blk == b)
        # active block b sees clean tokens of earlier blocks only, and all of them
        seen_clean = m[q][:, ~act]
        assert not seen_clean[:, (blk[~act] > b)].any(), f"active block {b} sees its own/future clean tokens"
        own = blk[~act] == b
        allowed_own = torch.zeros(int(q.sum()), int(own.sum()), dtype=torch.bool)
        if layout.token_causal:  # token slot j may read tokens 0..j-1 of its block, nothing else may
            allowed_own = (lvl[q] == top)[:, None] & (off[~act][own][None, :] < off[q][:, None])
        assert torch.equal(seen_clean[:, own], allowed_own), f"active block {b} sees its own/future clean tokens"
        assert seen_clean[:, (blk[~act] < b)].all(), f"active block {b} misses history"
        # active block b never sees other blocks' active slots, nor higher levels
        seen_act = m[q][:, act]
        assert not seen_act[:, blk[act] != b].any(), f"active block {b} sees another block's slots"
        q_lvl, k_lvl = lvl[q][:, None], lvl[act][None, :]
        same_b = (blk[act] == b)[None, :]
        expected = (k_lvl <= q_lvl) & same_b
        if layout.token_causal:
            later_tok = (q_lvl == top) & (k_lvl == top) & (off[act][None, :] > off[q][:, None])
            expected = expected & ~later_tok
        assert torch.equal(seen_act & same_b, expected), f"block {b}: level causality broken"


def causal_mask_with_past(n_past: int, n_new: int, device=None) -> torch.Tensor:
    """[n_new, n_past + n_new] bool mask: new token i sees all past and new tokens <= i."""
    k = torch.arange(n_past + n_new, device=device)
    q = torch.arange(n_new, device=device) + n_past
    return k[None, :] <= q[:, None]


def hybrid_mask_mod(layout: HybridLayout):
    """Same rules as build_hybrid_mask, as a flex_attention mask_mod (index-based, no dense [L, L])."""
    act, blk, lvl = layout.is_active, layout.block_id, layout.level_id
    top, off, causal = len(layout.level_sizes) - 1, layout.in_block, layout.token_causal

    def mask_mod(b, h, q, kv):
        qa, ka = act[q], act[kv]
        clean_clean = ~qa & ~ka & (kv <= q)
        act_clean = qa & ~ka & (blk[kv] < blk[q])
        act_act = qa & ka & (blk[kv] == blk[q]) & (lvl[kv] <= lvl[q])
        if causal:
            q_tok = qa & (lvl[q] == top)
            act_clean = act_clean | (q_tok & ~ka & (blk[kv] == blk[q]) & (off[kv] < off[q]))
            act_act = act_act & ~(q_tok & ka & (lvl[kv] == top) & (off[kv] > off[q]))
        return clean_clean | act_clean | act_act

    return mask_mod
