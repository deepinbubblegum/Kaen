# Hierarchical NCM (next-concept model), first probe: design

Approved by the user on 2026-12-30 ("ใช่ ลุยแบบ hierarchical ที่คุณเสนอเลย").

## Intent

The user believes concept-level models will replace today's LLMs, and wants Kaen's NCM line reopened. Kaen's
yardstick is unchanged: beat AR on less, measured by loss (BPB) against compute (`goal-beat-llms-on-less`).

The old NCM (Stage 1 FSQ autoencoder of 32-token blocks, Stage 2 predicting the codes coarse to fine, then the
tokens; code at commit 13dfc78) never beat AR once it had to use its own predicted concepts (val 5.87 at 500
steps). Our reading: codes trained to reconstruct are hard to predict, and teacher-forced codes leak the block's
future tokens, so training looked better than generation.

## Goals

- A hierarchical model trained end to end in one stage, with the plain next-token loss:
  1. a small encoder reads tokens;
  2. a router decides where each concept (chunk) ends;
  3. the main network (most of the layers) runs on chunk vectors only;
  4. a small decoder turns them back into next-token predictions.
- Exact NLL per token, so it compares directly with AR on the same rows and tokenizer (32k, locked).
- A first answer at 22M on the local RTX 3060 (a few minutes per run): NCM vs AR (qk_norm + lr 4e-3 + decay 0.4)
  at equal tokens. Report val loss, train time, chunk length, params.

## Non-goals (for this probe)

- Generation / KV-cache decoding, Kaggle runs, the main trainer (`train_ar_baseline.py`), MoE inside NCM, bytes
  instead of tokens.

## Anti-goals

- Any leak of future tokens: a position's prediction may depend only on tokens up to it. A test must prove it.
- A loss that is not the exact NLL (it could not be compared with AR).

## Approaches considered

1. **Old FSQ two-stage, discrete codes:** failed four times; predicting reconstruction codes is the problem.
2. **Fixed-size continuous chunks with a generative head** (CALM-style next-vector prediction): fewer steps, but
   no exact likelihood and fixed chunk sizes that ignore Thai word lengths.
3. **Sentence-embedding concepts** (Meta's LCM): needs a pretrained multilingual sentence encoder, and it lost to
   LLMs at equal compute.
4. **Hierarchical, end-to-end dynamic chunking (H-Net style) over tokens: chosen.** It keeps the token loss, its
   concepts are learned for prediction, and the main network's cost per token falls by the chunk length.

## Design

Module `kaen/models/ncm.py`, `HierarchicalNCM(vocab, d, heads, kv_heads, enc_layers, main_layers, dec_layers,
chunk=4, ratio_weight=0.03, qk_norm=True)`. It reuses `TransformerBlock` (causal), `RMSNorm` and the tied head;
training CE goes through MTPLM's chunked CE.

For ids [B, T+1], the inputs are x = ids[:, :-1] and the targets ids[:, 1:].

1. **Encoder:** `enc_layers` causal blocks over token embeddings give x̂ [B, T, d].
2. **Router:**
   - p_t = ½ (1 − cos(W_q x̂_t, W_k x̂_{t−1})), with p_0 = 1.
   - Boundary b_t = p_t ≥ ½; a chunk starts at each boundary.
   - chunk_id = cumsum(b) − 1.
3. **Downsample:** the chunk vectors are x̂ at the boundaries, padded per row to the batch's largest chunk count
   (one host sync).
4. **Main:** `main_layers` causal blocks over the chunk sequence, with RoPE positions = chunk index. Padding sits at
   the end, so causal attention keeps it from the real chunks.
5. **Smoothing (H-Net):** z̄_j = P_j ẑ_j + (1 − P_j) z̄_{j−1}, where P_j = p at chunk j's boundary. Computed as one
   lower-triangular [n, n] matrix per row in fp32, A[j,i] = P_i ∏_{k=i+1..j}(1 − P_k), with no Python loop.
6. **Upsample:**
   - Each position t takes z̄ of its chunk, which has seen only tokens ≤ the chunk's first token ≤ t.
   - Multiply by the straight-through confidence: c_t = p_t if b_t else 1 − p_t; the forward value is 1, and the
     gradient reaches the router.
   - Add x̂_t (residual).
7. **Decoder:** `dec_layers` causal blocks, then the norm and the tied head; CE on the targets.
8. **Ratio loss (H-Net):** with F = mean(b) and G = mean(p),
   L_ratio = N/(N−1) · ((N−1)·F·G + (1−F)(1−G)), where N = chunk.
   - Training loss = CE + ratio_weight · L_ratio.
   - Eval reports CE only.

**Probe:** `scripts/probe_data_constrained.py --objective ncm` (same rows, recipe, optimizer and val as AR).

- Shapes: AR d384×6. NCM d384 with enc 2 + main 8 + dec 2. The main network at ¼ length makes ~6 layer-equivalents
  per token, about AR's compute with more params.
- Report params beside loss and time.

## Tests

- **Causality:** changing tokens after t leaves the decoder output at ≤ t unchanged.
- **Gradients:** every parameter gets a gradient, the router included.
- **Ratio loss:** it is minimal when the boundary rate is 1/N.

## Left to the builder

- Init details.
- How the probe prints chunk length.
- The exact run lengths. Start with 1,500 steps × 32 rows, under one epoch of fresh rows.
