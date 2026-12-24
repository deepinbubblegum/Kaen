"""Stage 2: KaenGenerator — clean autoregressive history + coarse-to-fine active block."""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils.kv_cache import HybridKVCache
from .attention_mask import (active_block_layout, build_hybrid_mask, build_layout, causal_mask_with_past,
                             hybrid_mask_mod, l6_cutoff_drop, level_sizes_for)
from .blocks import flex_block_mask, resolve_attn_backend
from .blocks import RMSNorm, TransformerBlock
from .tokenizer_ae import BlockConceptAutoencoder


@dataclass
class GenConfig:
    vocab_size: int = 32768
    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 12
    n_kv_heads: int = 4
    block_size: int = 32
    level_schedule: list[int] = field(default_factory=lambda: [1, 2, 4, 8, 16])
    max_seq_len: int = 4096
    dropout: float = 0.0
    attn_backend: str = "sdpa"  # "flex": block-sparse flex_attention (Linux + Triton), else falls back to sdpa
    tie_weights: bool = True
    pad_token_id: int = 0
    level_loss_weights: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0, 1.0, 1.0, 2.0])
    # Concept level dropout (training): per block, P(Level 6 uses only concept levels 1..k), k = 0..K.
    # None = Level 6 always uses all K levels. Concept levels themselves always train teacher-forced.
    concept_dropout_probs: list[float] | None = None
    # Scheduled sampling (training): per block, P(the block's concept inputs are the model's own greedy
    # predictions from a no-grad teacher-forced pass instead of the Stage 1 codes). Targets stay Stage 1 codes.
    concept_sample_prob: float = 0.0
    # Option A: the token level writes left to right inside its block (slot j also sees tokens 0..j-1 of the
    # block); concepts still plan the block first. False = all tokens of a block predicted at once.
    token_ar: bool = False

    @classmethod
    def from_dict(cls, d: dict) -> "GenConfig":
        unknown = set(d) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown model config keys: {sorted(unknown)}")
        return cls(**d)


@dataclass
class GenOutput:
    loss: torch.Tensor
    level_losses: list[torch.Tensor]       # 6 scalars (L1..L5 concepts, L6 tokens)
    level_accs: list[torch.Tensor]         # 6 scalars
    concept_logits: list[torch.Tensor]     # 5 x [B, N, r_k, codebook]
    token_logits: torch.Tensor             # [B, N, block_size, vocab]


@dataclass
class SamplingConfig:
    temperature: float = 0.8
    top_p: float = 0.95
    repetition_penalty: float = 1.0
    concept_temperature: float = 1.0
    concept_top_k: int = 0  # 0 = no top-k


class KaenGenerator(nn.Module):
    def __init__(self, cfg: GenConfig, stage1: BlockConceptAutoencoder):
        super().__init__()
        s1 = stage1.cfg
        assert s1.vocab_size == cfg.vocab_size, "Stage 1 / Stage 2 vocab mismatch"
        assert s1.block_size == cfg.block_size and list(s1.level_schedule) == list(cfg.level_schedule)
        self.cfg = cfg
        self.attn_backend = resolve_attn_backend(cfg.attn_backend)  # training path only; inference uses sdpa
        self.level_sizes = level_sizes_for(cfg.level_schedule, cfg.block_size)  # [1,2,4,8,16,32]
        self.n_concept_levels = len(cfg.level_schedule)
        assert len(cfg.level_loss_weights) == len(self.level_sizes)
        assert cfg.concept_dropout_probs is None or len(cfg.concept_dropout_probs) == self.n_concept_levels + 1, \
            "concept_dropout_probs needs one probability per k = 0..n_concept_levels"
        S, d = sum(self.level_sizes), cfg.d_model

        self.stage1 = stage1
        self.stage1.requires_grad_(False)
        self.stage1.eval()

        self.tok_emb = nn.Embedding(cfg.vocab_size, d)
        self.stage1_to_gen = nn.Linear(s1.d_model, d)
        self.block_start_emb = nn.Parameter(torch.zeros(1, 1, d))
        self.level_emb = nn.Embedding(len(self.level_sizes), d)
        self.slot_pos_emb = nn.Embedding(S, d)
        self.layers = nn.ModuleList(
            TransformerBlock(d, cfg.n_heads, cfg.dropout, cfg.max_seq_len, cfg.n_kv_heads)
            for _ in range(cfg.n_layers)
        )
        self.norm = RMSNorm(d)
        self.concept_head = nn.Linear(d, stage1.bottleneck.fsq.codebook_size, bias=False)
        self.lm_head = nn.Linear(d, cfg.vocab_size, bias=False)
        for name, m in self.named_modules():
            if not name.startswith("stage1") and isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)
        nn.init.normal_(self.block_start_emb, std=0.02)
        if cfg.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

        lvl, slot, off = active_block_layout(self.level_sizes, cfg.block_size)
        self.register_buffer("_slot_level", lvl, persistent=False)
        self.register_buffer("_slot_offset", off, persistent=False)
        self.register_buffer("_slot_id", slot, persistent=False)
        self._mask_cache: dict = {}

    # ------------------------------------------------------------------ helpers

    def train(self, mode: bool = True):
        super().train(mode)
        self.stage1.eval()  # frozen: never use Stage 1 dropout / level dropout
        return self

    def num_params(self, trainable_only: bool = True) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad or not trainable_only)

    def _level_slice(self, k: int) -> slice:
        start = sum(self.level_sizes[:k])
        return slice(start, start + self.level_sizes[k])

    def _embed_level(self, k: int, x: torch.Tensor) -> torch.Tensor:
        sl = self._level_slice(k)
        return x + self.level_emb.weight[k] + self.slot_pos_emb(self._slot_id[sl])

    def _level_input(self, k: int, z_hat: torch.Tensor | None, batch: int) -> torch.Tensor:
        """Raw input for level k (0-based) given z_hat from levels < k: [M, r_k, d]."""
        if k == 0:
            return self.block_start_emb.expand(batch, 1, -1)
        pooled = F.adaptive_avg_pool1d(z_hat.transpose(1, 2), self.level_sizes[k]).transpose(1, 2)
        return self.stage1_to_gen(pooled.to(self.stage1_to_gen.weight.dtype))

    @torch.no_grad()
    def _z_increment(self, k: int, idx: torch.Tensor) -> torch.Tensor:
        """Stage 1 contribution of concept level k from its indices [M, r_k] -> [M, block_size, d1]."""
        bn = self.stage1.bottleneck
        return bn._decode_level(k, bn.fsq.indices_to_codes(idx)).float()

    def _active_inputs(self, indices: list[torch.Tensor], l6_cut: torch.Tensor | None = None) -> torch.Tensor:
        """Active slots for M blocks built from the given concept indices: [M, S, d].

        l6_cut: [M] number of concept levels (0..K) whose z_hat feeds Level 6 (0 = zeros); None = all K.
        """
        M, K = indices[0].shape[0], self.n_concept_levels
        parts, z_hat, cum = [], None, []
        for k in range(K):
            parts.append(self._embed_level(k, self._level_input(k, z_hat, M)))
            inc = self._z_increment(k, indices[k])
            z_hat = inc if z_hat is None else z_hat + inc
            cum.append(z_hat)
        if l6_cut is not None:
            cum = torch.stack([torch.zeros_like(z_hat)] + cum)  # [K + 1, M, bs, d1]
            z_hat = cum[l6_cut, torch.arange(M, device=l6_cut.device)]
        parts.append(self._embed_level(K, self._level_input(K, z_hat, M)))
        return torch.cat(parts, dim=1)

    def _hybrid_mask(self, n_blocks: int, prefix_len: int, device, l6_cut: torch.Tensor | None = None):
        """(mask, position_ids). l6_cut [B, N] adds the per-block Level 6 concept cutoff (not cached)."""
        key = (n_blocks, prefix_len, str(device), self.attn_backend)
        if key not in self._mask_cache:
            layout = build_layout(n_blocks, self.cfg.level_schedule, self.cfg.block_size, device, prefix_len,
                                  token_causal=self.cfg.token_ar)
            if self.attn_backend == "flex":
                L = len(layout.is_active)
                mask = flex_block_mask(hybrid_mask_mod(layout), L, device)
            else:
                mask = build_hybrid_mask(layout)
            self._mask_cache[key] = (mask, layout.position_ids, layout)
        mask, pos, layout = self._mask_cache[key]
        if l6_cut is None:
            return mask, pos
        drop = l6_cutoff_drop(layout, l6_cut)  # [B, L, L]
        if self.attn_backend == "flex":
            base = hybrid_mask_mod(layout)
            keep = ~drop
            L = len(layout.is_active)
            return flex_block_mask(lambda b, h, q, kv: base(b, h, q, kv) & keep[b, q, kv], L, device,
                                   batch=len(l6_cut)), pos
        return (mask & ~drop)[:, None], pos  # [B, 1, L, L], broadcast over heads

    # ------------------------------------------------------------------ training

    def _trunk(self, full_ids: torch.Tensor, indices: list[torch.Tensor], N: int, prefix_len: int,
               l6_cut: torch.Tensor | None = None) -> torch.Tensor:
        """Run clean + active streams; returns normed active hidden states [B, N, S, d]."""
        B, T = full_ids.shape
        flat_cut = None if l6_cut is None else l6_cut.reshape(-1)
        active = self._active_inputs(indices, flat_cut).view(B, -1, self.cfg.d_model)
        x = torch.cat([self.tok_emb(full_ids), active.to(self.tok_emb.weight.dtype)], dim=1)
        mask, pos = self._hybrid_mask(N, prefix_len, full_ids.device, l6_cut)
        for blk in self.layers:
            x = blk(x, attn_mask=mask, position_ids=pos)
        return self.norm(x[:, T:]).view(B, N, -1, self.cfg.d_model)

    def forward(self, input_ids: torch.Tensor, loss_mask: torch.Tensor | None = None,
                prefix_len: int = 0, concepts: str = "teacher",
                l6_levels: int | torch.Tensor | None = None,
                concept_indices: list[torch.Tensor] | None = None) -> GenOutput:
        """input_ids: [B, prefix_len + block_size * N]. loss_mask: same shape (1 = train on token).

        The first `prefix_len` (< block_size) tokens are clean-only history (no active slots, no loss),
        so the aligned blocks follow an unaligned history, as with arbitrary prompts at inference.
        Concept levels of a block are trained iff any token of that block is in the loss mask.

        concepts (what the active slots are built from; losses always target the Stage 1 codes):
          "teacher": Stage 1 codes of the true block (training).
          "self":    the model's own greedy predictions, level by level (eval: what generation sees,
                     with argmax concepts). Costs (levels Level 6 uses) + 1 passes.
        l6_levels: how many concept levels (0..K) Level 6 uses, int or [B, N] per block: its z_hat input
          and its attention to same-block concept slots stop at that level (0 = clean history only).
          None = sampled from cfg.concept_dropout_probs while training, else all K.
        concept_indices: precomputed Stage 1 codes of the N aligned blocks, K x [B * N, r_k]
          (scripts/encode_concepts.py); None = encode the blocks with Stage 1 here.
        """
        assert concepts in ("teacher", "self"), f"unknown concepts mode: {concepts}"
        B, T = input_ids.shape
        bs, pad = self.cfg.block_size, self.cfg.pad_token_id
        assert (T - prefix_len) % bs == 0, f"length {T} - prefix {prefix_len} must be a multiple of {bs}"
        N = (T - prefix_len) // bs
        assert N >= 1 and T <= self.cfg.max_seq_len
        full_ids = input_ids
        input_ids = input_ids[:, prefix_len:]
        if loss_mask is not None:
            loss_mask = loss_mask[:, prefix_len:]
        blocks = input_ids.reshape(B * N, bs)
        indices = concept_indices if concept_indices is not None else self.stage1.encode_to_indices(blocks)
        assert [tuple(i.shape) for i in indices] == [(B * N, r) for r in self.level_sizes[:-1]], "bad concept shapes"
        K = self.n_concept_levels
        if l6_levels is None and self.training and self.cfg.concept_dropout_probs:
            probs = torch.tensor(self.cfg.concept_dropout_probs, dtype=torch.float, device=input_ids.device)
            l6_levels = torch.multinomial(probs, B * N, replacement=True).view(B, N)
        cut = None
        if l6_levels is not None:
            cut = torch.as_tensor(l6_levels, dtype=torch.long, device=input_ids.device).expand(B, N)
            assert 0 <= int(cut.min()) and int(cut.max()) <= K, f"l6_levels must be in 0..{K}"
            if bool((cut == K).all()):
                cut = None  # all levels: the cached static mask
        inputs = list(indices)
        if concepts == "teacher" and self.training and self.cfg.concept_sample_prob > 0:
            # One extra pass: level k's prediction is conditioned on the true levels < k (exact for level 1).
            with torch.no_grad():
                h0 = self._trunk(full_ids, inputs, N, prefix_len)
                pred = [self.concept_head(h0[:, :, self._level_slice(k)]).argmax(-1).reshape_as(indices[k])
                        for k in range(K)]
            use = torch.rand(B * N, 1, device=input_ids.device) < self.cfg.concept_sample_prob
            inputs = [torch.where(use, p, t) for p, t in zip(pred, inputs)]
        if concepts == "self":
            # Level k only sees levels <= k of its block, so pass k fixes level k from predicted levels < k.
            # Levels Level 6 cannot see keep their (unused by Level 6) teacher codes.
            with torch.no_grad():
                for k in range(K if cut is None else int(cut.max())):
                    hk = self._trunk(full_ids, inputs, N, prefix_len)[:, :, self._level_slice(k)]
                    inputs[k] = self.concept_head(hk).argmax(-1).reshape_as(indices[k])
        h = self._trunk(full_ids, inputs, N, prefix_len, cut)

        if loss_mask is None:
            loss_mask = torch.ones_like(input_ids, dtype=torch.bool)
        tok_mask = loss_mask.bool().view(B, N, bs) & (input_ids.view(B, N, bs) != pad)
        block_mask = loss_mask.bool().view(B, N, bs).any(-1)  # [B, N]

        concept_logits, losses, accs = [], [], []
        for k in range(self.n_concept_levels):
            logits = self.concept_head(h[:, :, self._level_slice(k)])  # [B, N, r_k, C]
            target = indices[k].view(B, N, -1)
            m = block_mask[..., None].expand_as(target)
            concept_logits.append(logits)
            losses.append(self._masked_ce(logits, target, m))
            accs.append(self._masked_acc(logits, target, m))
        token_logits = self.lm_head(h[:, :, self._level_slice(self.n_concept_levels)])  # [B, N, bs, V]
        target = input_ids.view(B, N, bs)
        losses.append(self._masked_ce(token_logits, target, tok_mask))
        accs.append(self._masked_acc(token_logits, target, tok_mask))

        w = torch.tensor(self.cfg.level_loss_weights, device=input_ids.device)
        loss = (torch.stack(losses) * w).sum() / w.sum()
        return GenOutput(loss, losses, accs, concept_logits, token_logits)

    @staticmethod
    def _masked_ce(logits, target, mask):
        ce = F.cross_entropy(logits.float().flatten(0, -2), target.flatten(), reduction="none")
        m = mask.flatten().float()
        return (ce * m).sum() / m.sum().clamp(min=1)

    @staticmethod
    @torch.no_grad()
    def _masked_acc(logits, target, mask):
        m = mask.float()
        return ((logits.argmax(-1) == target).float() * m).sum() / m.sum().clamp(min=1)

    # ------------------------------------------------------------------ inference

    def new_cache(self) -> HybridKVCache:
        return HybridKVCache(self.cfg.n_layers)

    @torch.no_grad()
    def extend_clean(self, ids: torch.Tensor, cache: HybridKVCache) -> None:
        """Causal forward of `ids` [B, T] after the cached history; appends to the Clean cache."""
        P, T = cache.n_clean, ids.shape[1]
        assert P + T <= self.cfg.max_seq_len, "context exceeds max_seq_len"
        pos = torch.arange(P, P + T, device=ids.device)
        mask = causal_mask_with_past(P, T, ids.device)
        x = self.tok_emb(ids)
        for l, blk in enumerate(self.layers):
            x, kv = blk(x, attn_mask=mask, position_ids=pos, past_kv=cache.past(l, include_active=False),
                        return_kv=True)
            cache.clean.append(l, kv)

    @torch.no_grad()
    def _active_step(self, k: int, x: torch.Tensor, cache: HybridKVCache) -> torch.Tensor:
        """Run level-k slots against [clean, active levels < k, self]; append their KV to the Active cache."""
        pos = cache.n_clean + self._slot_offset[self._level_slice(k)]
        for l, blk in enumerate(self.layers):
            x, kv = blk(x, position_ids=pos, past_kv=cache.past(l, include_active=True), return_kv=True)
            cache.active.append(l, kv)
        return self.norm(x)

    @torch.no_grad()
    def decode_block(self, cache: HybridKVCache, sampling: SamplingConfig | None = None,
                     history: torch.Tensor | None = None, forced_indices: list[torch.Tensor] | None = None,
                     forced_tokens: torch.Tensor | None = None, concept_levels: int | None = None) -> dict:
        """Generate one block coarse-to-fine; leaves the Active cache cleared. The Clean cache is unchanged,
        except with cfg.token_ar, where each token is committed to it as it is written (left to right).

        forced_indices / forced_tokens: teacher forcing (used to check train/infer equivalence).
        concept_levels: decode only concept levels 1..k before Level 6 (0 = tokens from history only);
          matches forward(l6_levels=k). None = all.
        Returns dict(indices=[k x [B, r_k]], tokens=[B, bs], concept_logits=[...], token_logits=[B, bs, V]).
        """
        sampling = sampling or SamplingConfig()
        n_levels = self.n_concept_levels if concept_levels is None else concept_levels
        assert 0 <= n_levels <= self.n_concept_levels
        B = 1 if cache.clean.get(0) is None else cache.clean.get(0)[0].shape[0]
        assert cache.n_clean + self.cfg.block_size <= self.cfg.max_seq_len, "context exceeds max_seq_len"
        cache.reset_active()
        dtype = self.tok_emb.weight.dtype
        indices, concept_logits, z_hat = [], [], None
        for k in range(n_levels):
            x = self._embed_level(k, self._level_input(k, z_hat, B)).to(dtype)
            logits = self.concept_head(self._active_step(k, x, cache)).float()
            idx = forced_indices[k] if forced_indices is not None else sample_top_k(
                logits, sampling.concept_temperature, sampling.concept_top_k)
            indices.append(idx)
            concept_logits.append(logits)
            inc = self._z_increment(k, idx)
            z_hat = inc if z_hat is None else z_hat + inc
        k = self.n_concept_levels
        if z_hat is None:  # no concept levels: zero z_hat, as in training with cutoff 0
            z_hat = torch.zeros(B, self.cfg.block_size, self.stage1.cfg.d_model, device=self.tok_emb.weight.device)
        x = self._embed_level(k, self._level_input(k, z_hat, B)).to(dtype)
        if not self.cfg.token_ar:
            token_logits = self.lm_head(self._active_step(k, x, cache)).float()
            cache.reset_active()
            if forced_tokens is not None:
                tokens = forced_tokens
            else:
                logits = apply_repetition_penalty(token_logits, history, sampling.repetition_penalty)
                tokens = sample_top_p(logits, sampling.temperature, sampling.top_p)
            return dict(indices=indices, tokens=tokens, concept_logits=concept_logits, token_logits=token_logits)

        # Token-causal: slot j sees [clean history + tokens 0..j-1 of this block, concept slots, slots < j].
        start, steps, toks = cache.n_clean, [], []
        offsets = self._slot_offset[self._level_slice(k)]
        for j in range(self.cfg.block_size):
            h = x[:, j : j + 1]
            for l, blk in enumerate(self.layers):
                h, kv = blk(h, position_ids=start + offsets[j : j + 1],
                            past_kv=cache.past(l, include_active=True), return_kv=True)
                cache.active.append(l, kv)
            logits = self.lm_head(self.norm(h)).float()  # [B, 1, V]
            if forced_tokens is not None:
                t = forced_tokens[:, j : j + 1]
            else:
                parts = ([history] if history is not None else []) + toks
                seen = torch.cat(parts, dim=1) if parts else None
                t = sample_top_p(apply_repetition_penalty(logits, seen, sampling.repetition_penalty),
                                 sampling.temperature, sampling.top_p)
            steps.append(logits)
            toks.append(t)
            self.extend_clean(t, cache)  # commit token j: later slots and later blocks read it as history
        cache.reset_active()
        return dict(indices=indices, tokens=torch.cat(toks, dim=1), concept_logits=concept_logits,
                    token_logits=torch.cat(steps, dim=1))

    @torch.no_grad()
    def generate(self, prompt_ids: torch.Tensor, max_new_blocks: int = 16, eos_token_id: int | None = None,
                 sampling: SamplingConfig | None = None, concept_levels: int | None = None) -> Iterator[dict]:
        """Stream blocks for a single prompt [1, P] (P >= 1). Yields each block's dict (tokens cut at EOS).

        concept_levels: concept levels decoded per block before the tokens (None = all), see decode_block.
        """
        assert prompt_ids.dim() == 2 and prompt_ids.shape[0] == 1, "batch size 1 only"
        cache = self.new_cache()
        self.extend_clean(prompt_ids, cache)
        history = prompt_ids
        for _ in range(max_new_blocks):
            if cache.n_clean + self.cfg.block_size > self.cfg.max_seq_len:
                break
            out = self.decode_block(cache, sampling, history, concept_levels=concept_levels)
            tokens = out["tokens"]
            hit_eos = eos_token_id is not None and (tokens == eos_token_id).any()
            if hit_eos:
                cut = int((tokens[0] == eos_token_id).nonzero()[0])
                out["tokens"] = tokens[:, :cut]
            out["eos"] = bool(hit_eos)
            yield out
            if hit_eos:
                break
            if not self.cfg.token_ar:  # token_ar: decode_block already committed the tokens
                self.extend_clean(tokens, cache)  # commit the block to the Clean cache
            history = torch.cat([history, tokens], dim=1)


# ---------------------------------------------------------------------- sampling

def sample_top_k(logits: torch.Tensor, temperature: float = 1.0, top_k: int = 0) -> torch.Tensor:
    if temperature <= 0:
        return logits.argmax(-1)
    logits = logits / temperature
    if top_k > 0:
        kth = logits.topk(min(top_k, logits.shape[-1]), dim=-1).values[..., -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = logits.softmax(-1)
    return torch.multinomial(probs.flatten(0, -2), 1).view(probs.shape[:-1])


def sample_top_p(logits: torch.Tensor, temperature: float = 1.0, top_p: float = 1.0) -> torch.Tensor:
    if temperature <= 0:
        return logits.argmax(-1)
    probs = (logits / temperature).softmax(-1)
    if top_p < 1.0:
        sorted_p, order = probs.sort(-1, descending=True)
        drop = sorted_p.cumsum(-1) - sorted_p > top_p  # keep the smallest prefix with mass >= top_p
        sorted_p = sorted_p.masked_fill(drop, 0.0)
        probs = torch.zeros_like(probs).scatter(-1, order, sorted_p)
    return torch.multinomial(probs.flatten(0, -2), 1).view(probs.shape[:-1])


def apply_repetition_penalty(logits: torch.Tensor, history: torch.Tensor | None, penalty: float) -> torch.Tensor:
    """logits [B, T, V]; history [B, H] token ids. CTRL-style penalty on previously seen tokens."""
    if history is None or penalty == 1.0:
        return logits
    seen = torch.zeros(logits.shape[0], logits.shape[-1], dtype=torch.bool, device=logits.device)
    seen.scatter_(1, history, True)
    seen = seen[:, None, :].expand_as(logits)
    penalized = torch.where(logits > 0, logits / penalty, logits * penalty)
    return torch.where(seen, penalized, logits)
