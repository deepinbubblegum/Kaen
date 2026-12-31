# Kaen MoE 1B on Kaggle T4 x2: design

Set by the user on 2026-12-31 (/goal "ทำ model ขนาด 1B"). The 1B is the user's first real target
(`goal-beat-llms-on-less`); the 500M (round 31) is the step before it.

## Intent

A 1B-parameter Kaen trained on kaen-data-v2 on Kaggle T4 x2, then scored on the scoreboard against Pythia,
SmolLM2, Qwen2.5-0.5B and Qwen3-0.6B. The yardstick stays bits per byte against compute.

## Approaches considered

| | 500M trunk, 34 experts (picked) | d1024 x 16, 16 experts | dense 1B (d2048 x 20) |
|---|---|---|---|
| params / per token | 1,007.0M / 101.0M | 1.16B / 211M | ~1B / ~1B |
| train GFLOP per token | 0.61 | 1.27 | ~6 |
| for | the 500M's recipe and per-token cost; the 1B vs 500M comparison changes only the expert count | more per-token capacity | the same kind of model as the market's 1B |
| against | more experts per layer: smaller matmuls per expert, more kernels | ~2x the time per token on a T4 | ~10x the time per token; does not fit a T4 without sharding |

Picked: the 500M's trunk (d768 x 12, 6 heads / 2 KV heads, qk_norm, value residual, tied 32k head) with 34
experts per block in place of 16, top 2. 34 is the smallest count that reaches 1.0B on that trunk.

## Memory per T4 (GiB, every GPU holds every weight)

| | 500M, round 31 | 1B with round 31's code | 1B now |
|---|---|---|---|
| fp32 weights | 1.85 | 3.75 | 3.75 |
| fp32 grads | 1.85 | 3.75 | 3.75 |
| DDP buckets (a second copy of the grads) | 1.85 | 3.75 | 0 |
| Muon momentum | 1.76 (fp32) | 3.66 (fp32) | 1.83 (bf16) |
| AdamW (embedding) | 0.19 | 0.19 | 0.19 |
| fp16 expert copies kept for backward | 0.84 | 1.79 | 0 |
| activations and transients | 2.79 at 16 rows | ~1.4 at 8 rows | ~1.4 at 8 rows |
| peak | 11.13 (measured) | ~18.3 | ~10.9-11.3 |

The T4 has 14.56 GiB. Three changes make the 1B fit:
- `train.muon_momentum_dtype: bf16` (`kaen/utils/muon.py`): the buffers in bf16, each step's momentum and Nesterov
  update in fp32, one tensor at a time. A checkpoint's bf16 buffers load back as bf16. 3 steps on random grads move
  the weights within 1.3e-3 (relative) of fp32 momentum.
- The trainer all-reduces the grads itself, in place, once a step (`all_reduce_grads`) instead of wrapping the model
  in DDP: no buckets. Rank 0's weights and buffers are broadcast at the start. Before `update_bias` the ranks add up
  their expert loads, so every rank keeps the one-process bias (DDP broadcast rank 0's: half the rows). A
  checkpoint now loads on the CPU on resume (on the GPU, its copy of the weights stayed there beside the model's).
- `blocks._Experts`: the MoE experts' own autograd function casts the weights to fp16 in forward and again in
  backward, and keeps no copy in between. Same math as before; the same kernels per expert, plus one weight cast per
  layer in backward.

8 rows per forward (`train.batch_size=8`, grad_accum 16 per GPU = 256 rows a step) keeps ~3 GiB free. If session 1's
peak is at most ~11.3 GiB, 16 rows (grad_accum 8) should fit at ~12.7 and cut the kernel count per row.

## Estimates (to be measured in session 1)

- 256 rows of 256 tokens a step, 37,300 steps (~2.44B tokens, ~4 epochs): the 500M's tokens, lr 4e-3, WSD with
  decay over the last 40%.
- Per step: forward + backward ~3.1-3.6 s per GPU (the 500M's ~2.4 s, plus smaller per-expert matmuls at 8 rows), Muon
  ~1.5 s (twice the 500M's matrices), the 4 GiB all-reduce ~0.7 s: ~5.3-5.8 s/step, ~55-60 h of training, ~6
  sessions of DEV_STOP_H 10.
- Rolling ckpt.pt with optimizer state: ~6.3 GB (+ its .tmp while saving) of /kaggle/working's 20 GB.

## Round 33: the 1B main run (notebooks/kaen_moe1b_kaggle.ipynb, not run yet)

Import `notebooks/kaen_moe1b_kaggle.ipynb` (round 31's notebook with these Settings) as its own Kaggle notebook, so
round 31's stays as it is. It shares round 31's weekly GPU quota. Session 1 inputs: kaen-data-v2 only. Each later
session: New Dataset from the previous session's output, Add Input it (remove the one before), Save & Run All as it
is. Settings:

```
PHASE = "DEV"
GIT_REF = {"P0": "fe48a09", "P1": "fe48a09", "DEV": "5d73876"}.get(PHASE, "a26a0c7")
DATA = "v2"; DEV_MODE = "ddp"; DEV_CFG = "configs/kaen_moe1b_t4x2.yaml"; DEV_N = 37300; DEV_SEC_PER_STEP = 12
DEV_STOP_H = 10; RESUME_FROM = "/kaggle/input"
MAIN1B = ["model.mtp_depth=0", "train.seed=1338", "train.warmup_steps=500", "train.decay_frac=0.4",
          "train.eval_every=2500", "train.save_every=500", "train.batch_size=8", "train.grad_accum=16"]
DEV_GPU0_ARGS = MAIN1B; DEV_GPU1_ARGS = []; DEV_NCM_DECODE = (); DEV_DATA, DEV_CONTROL = {}, {}
```

Per session, read: s/step, `peak` (allocated / reserved, GiB), fp16 steps skipped, and the val loss where it stopped.
Compare with the 500M at equal steps (round 31: 3.0811 at step 10,300).

## Local smoke test (RTX 3060, 1 rank, bf16, 5d73876)

6 steps of `configs/kaen_moe1b_t4x2.yaml` on kaen-data-v1, grad_accum 2, no checkpoint:

| rows per forward | peak allocated / reserved (GiB) | s/step |
|---|---|---|
| 2 | 10.49 / 10.72 | 1.30 |
| 4 | 10.75 / 10.86 | 1.33 |

The loss falls from 10.5 to 8.4-8.8 in 6 steps, and the MoE bias moves on every block. ~0.13 GiB per row, so 8 rows
come to ~11.3 GiB (the estimate above) and 16 rows to ~12.3 GiB, of the T4's 14.56. The CUDA-only tests of
test_moe.py and test_muon.py pass on the 3060 too (32 passed).

## Not checked

- The T4 itself: fp16 autocast and the two-rank all-reduce ran only on CPU ranks (gloo) in the tests. Session 1's
  `peak` line is the real number.
- Whether 34 experts beat 16 at equal tokens on this data: that is what the 1B vs 500M comparison answers.
- Decoding: StaticDecoder refuses MoE.
