# Hierarchical NCM Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A one-stage hierarchical next-concept model (H-Net style dynamic chunking over tokens) and a local 22M probe
of it against AR at equal tokens.

**Architecture:** encoder blocks → cosine router → chunk vectors → main blocks → EMA smoothing → upsample with a
straight-through confidence + residual → decoder blocks → tied head. The model is trained with next-token CE plus
a ratio loss; it reuses TransformerBlock, RMSNorm and MTPLM's chunked CE.

**Tech Stack:** PyTorch eager (no Triton), pytest.

**Spec:** docs/superpowers/specs/2026-12-30-hierarchical-ncm-design.md

## Global Constraints

- The loss reported in eval is the exact next-token CE (no ratio term), so it compares with AR's.
- No leak: a position's output depends only on tokens ≤ it.
- Vocab 32,768 (locked); local runs stay small (a few minutes each).
- Main-only git workflow: commit and push to main after fast pytest passes.

## Review Focus

- A row with a single chunk (the router places no boundary after position 0): the main network sees 1 chunk; no
  crash, finite loss. The test is in Task 1.
- A row whose every position is a boundary (chunk length 1): the output equals a plain 3-stack. The test is in
  Task 1, as a forced-boundary forward.
- Rows of one batch with very different chunk counts (padding): the shorter row's output is unchanged by the other
  row. The causality test covers it per row.
- fp16 autocast: the smoothing matrix is built in fp32 (exp of cumsums), so there is no inf/NaN. The fp16 forward
  is in Task 2's probe smoke run.
- Eval mode: the forward returns the CE only.

---

### Task 1: HierarchicalNCM model

**Files:**
- Create: `kaen/models/ncm.py`
- Test: `tests/test_ncm.py`

**Interfaces:**
- Produces:
  - `HierarchicalNCM(vocab_size: int, d_model: int, n_heads: int, n_kv_heads: int, enc_layers: int,
    main_layers: int, dec_layers: int, chunk: float = 4.0, ratio_weight: float = 0.03, max_seq_len: int = 1024,
    qk_norm: bool = True)`.
  - `.hidden(x: LongTensor[B, T], boundary: BoolTensor[B, T] | None = None) -> FloatTensor[B, T, d]`: the
    decoder's normed output. `boundary` forces the boundaries, for tests.
  - `.forward(ids: LongTensor[B, T+1]) -> (loss, acc)`. In training the loss is CE + ratio_weight · L_ratio; in eval
    it is the CE.
  - `.last: dict`, with `"ce"`, `"ratio"` and `"chunk_len"` (mean tokens per chunk) as detached tensors.

- [ ] **Step 1: Write the failing tests** in `tests/test_ncm.py` (tiny model: V 64, d 32, 4 heads / 2 kv, enc 1,
  main 2, dec 1, T 16, CPU):
  - `test_causal`: for t in {3, 9}, change x[:, t+1:] at random. Then `hidden(x)[:, :t+1]` stays allclose
    (atol 1e-5) to the original.
  - `test_every_param_gets_grad`: `forward(ids)[0].backward()`; every parameter's grad is finite and nonzero
    somewhere, the router's W_q / W_k included.
  - `test_extreme_chunkings`:
    - `hidden(x, boundary=all True)` and `hidden(x, boundary=only position 0)` are finite;
    - `forward` in eval equals the CE from `last["ce"]`;
    - `last["chunk_len"]` is 1.0 and 16.0 in those two cases. To check this, call a helper that `forward` uses with
      the same boundary override, or check through `hidden` + `last`.
  - `test_ratio_loss_min_at_target`: `ratio_loss(F, G, N=4)` over a grid with F = G is minimal at F = 0.25.
- [ ] **Step 2: Run them:** `.venv/Scripts/python.exe -m pytest tests/test_ncm.py -q`. They fail on the import.
- [ ] **Step 3: Implement** per the spec's Design.
  - Write a module-level `ratio_loss(F, G, N) = N/(N-1) * ((N-1)*F*G + (1-F)*(1-G))`.
  - Build the smoothing matrix in fp32: `S = cumsum(log((1-P).clamp_min(1e-6)))`, and
    `A[j,i] = P_i · exp(S_j − S_i)` for i ≤ j, else 0. Padded chunks get P = 1.
  - Downsample by index_put into zeros [B, nmax, d]; upsample by gather with chunk_id.
  - The main blocks' RoPE positions are `arange(nmax)`.
  - For the training CE, use `kaen.models.mtp._custom_loss_correct(x, weight, target, chunk=4096?, False)`. Use
    MTPLM's default `ce_chunk`; look it up. Eval uses plain CE.
- [ ] **Step 4: Run the tests until they pass.**
- [ ] **Step 5: Commit** with Task 2.

### Task 2: Probe objective `ncm`

**Files:**
- Modify: `scripts/probe_data_constrained.py`

**Interfaces:**
- Consumes: `HierarchicalNCM` and `.last` from Task 1.

- [ ] **Step 1:** Add `--objective ncm` with `--enc 2 --main 8 --dec 2 --chunk 4`. NCM is called like AR
  (`model(xb)` on rows of T+1) and scored like AR (`loss` in eval = CE). Print `last["chunk_len"]` in the eval line.
  Print the param count at the start.
- [ ] **Step 2:** Run a smoke test under fp16 autocast: `--objective ncm --rows 2000 --steps 60 --eval-every 60`. It
  must finish with a finite val and chunk_len printed.
- [ ] **Step 3:** Run fast pytest (`.venv/Scripts/python.exe -m pytest -q -x`), then commit and push the model,
  the test and the probe.

### Task 3: 22M runs and report

- [ ] **Step 1:** Run `--objective ar` and `--objective ncm` with `--rows 48000 --steps 1500 --eval-every 1500`
  (one epoch of fresh rows, 12.3M tokens), seed 1338. Each run takes a few minutes.
- [ ] **Step 2:** Compare val loss and wall time, and look at chunk_len. If NCM is close, try main 6 / chunk 3 or 6
  as one more pair.
- [ ] **Step 3:** Put the results in the probe's docstring and memory, commit, push, and report in Thai.
