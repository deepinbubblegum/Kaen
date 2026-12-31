# Concepts in time or concepts at the output: a formula for NCM's limits

Status: probes done on 2026-12-31. The user's /goal: "a new formula that fixes NCM's limits", and "maybe it was wrong
from the start: I mean the mathematics".

Outcome in brief:

- Concepts in time fail at the token level. That covers a latent per chunk (NCM-Z, below) and compute by difficulty
  (early exit), and a bound explains why.
- Concepts at the output hold: p(x | h) = p(class | h) * p(x | class, h), with full-width tables.
  - It is exact.
  - At 22M it beats AR at equal training time on two seeds.
  - At decode it reads 2.1x (exact greedy) to 4.7x (sampling) fewer head rows.
- NCM itself (fixes 1-6 below): no formula made its concepts useful, as information or as a choice of experts.
  NCM v2 is a 5-block AR in loss, and slower than one to train and to decode. With MoE decoders it ties an AR of the
  same layout.

## What the measured limits say about the mathematics

Every model Kaen has trained, AR and NCM alike, uses the same three assumptions:

1. **One token per network evaluation.** The step is p(x_t | x_<t) = softmax(W h_t)[x_t]. Its cost is a whole pass
   plus a 32k softmax, and decoding reads every weight once per token.
2. **Future tokens are joined only by the chain rule.** To condition on token t the network must run again after it.
3. **The output is a log-linear softmax over atomic tokens.**

NCM v2 (enc 1 + main 1 + dec 4) changed the network but kept all three. The measurements follow from that:

- It sits on AR's loss-vs-time line, never below it.
- Its CUDA-graph decode is 1.06x AR, against a ceiling of ~1.07x: one token per step means one read of the per-token
  weights and the 25 MB head per token.
- Its main path helps only as a row-wide vector. Collapsing to one chunk per row scores the same, so the "concepts"
  carry no measurable information.

The chunk-emit probe (2026-12-30) broke assumption 1 but replaced the chain rule with independent marginals,
p(x_1..x_K | h) = prod_j p(x_j | h). That is a rank-1 approximation of a chunk's joint distribution. Tokens inside a
chunk are strongly dependent, so it lost +1.45 nats per token at K = 4 (+2.4 at K = 16) and wrote incoherent text.
The idea of emitting a chunk was not the error. The factorisation was.

## The formula

A chain rule over chunks of K tokens, with a continuous latent concept z_c per chunk carrying the dependencies:

    p(x) = prod_c  integral  p(z_c | h_c) * prod_{j=1..K} p(x_{c,j} | z_c, h_c, j)  dz_c

- h_c: the network's state after the chunk's context. The network runs once per chunk.
- p(z_c | h_c): the prior, the model's belief about the next concept.
- Given z_c, the K tokens are independent, so one step emits all of them: one weight read per K tokens.
- **Training** maximises the ELBO, E_q[log p(x_c | z, h)] - KL(q(z | x_c, h) || p(z | h)). Here q is a posterior that
  reads the chunk.
- **Evaluation** uses the importance-weighted bound with S samples of q. It is an upper bound on the NLL, so bits per
  byte compare directly with AR's exact NLL on the scoreboard, conservatively for this model.
- **The KL is the information the concept carries beyond the context, in nats.** For the first time, a concept has a
  measured content.

Why this fixes each limit:

| NCM limit | Cause in the maths | NCM-Z |
|---|---|---|
| decode <= 1.07x AR | one token per weight read | K tokens per weight read |
| chunk-emit +1.45 nats | rank-1 joint | the latent makes the joint full rank |
| concepts carry nothing | no term asks them to | the KL measures, and pays for, what z carries |
| KV and trunk compute per token | trunk runs per token | trunk runs per chunk: T / K positions |

### Relation to other work

CALM (Shao et al. 2025, arXiv 2510.27688) also predicts one continuous vector per K tokens. It differs in two ways:

- CALM trains an autoencoder first, then a language model on its vectors (two stages).
- CALM's head is trained with the energy score, which is likelihood-free. It has no NLL, so it is evaluated with
  BrierLM.

NCM-Z is one end-to-end latent-variable model with a likelihood bound. That bound is what lets it sit on Kaen's
bits-per-byte scoreboard next to Pythia, SmolLM2 and Qwen.

## Probe 1: does the latent recover the loss of independent marginals?

The probe isolates the mathematics from the architecture. The trunk is the AR trunk (v1 shape + qk_norm + value
residual, 22M), run on every token as AR does. Only the output distribution changes:

- Positions 0, K, 2K, ... each predict the next K tokens.
- The targets are the same tokens AR predicts.
- Setup: 1500 steps x 32 rows, kaen-data-v1, seed 1338, Muon fp16, WSD lr 4e-3 / decay 0.4.

Code: kaen/models/clm.py (ChunkLatentLM), with `scripts/probe_data_constrained.py --objective clm`.

Results (local RTX 3060, 2026-12-31). Val is the loss per target token on 512 val rows, best at step 1500. AR's
is its exact NLL; the latent arms' is the importance-weighted bound with 8 samples.

| arm | params | val | vs AR | KL / token |
|---|---|---|---|---|
| AR | 22.0M | 4.184 | | |
| K=2, z 64 | 25.4M | 4.820 | +0.64 | 0.47 |
| K=4, independent (no z) | 24.4M | 5.784 | +1.60 | |
| K=4, z 64 | 26.0M | 5.372 | +1.19 | 0.60 |
| K=4, z 64, KL warm-up 750 | 26.0M | 5.339 | +1.16 | 0.74 |
| K=4, z 64, warm-up, 16-Gaussian prior | 26.8M | 5.425 | +1.24 | 0.71 |
| K=4, z 256, warm-up, 16 Gaussians, 4 decoder MLPs | 31.9M | 5.781 | +1.60 | 0.70 |

What this shows:

- The latent does carry the chunk's dependencies. At K=4 it recovers 0.41-0.45 of the 1.60 nats the independent
  head loses.
- It recovers too little. The KL settles at 0.6-0.75 nats per token (2.4-3.0 per chunk). The joint needs about 1.6
  per token. Larger latents, richer priors and deeper decoders do not raise it; they only learn slower.
- A Gaussian z read by a factorised decoder is the bottleneck. This is the familiar weak-latent regime of text VAEs:
  the decoder cannot make use of more than a few nats of z per chunk.

Decision: the gap is far above the 0.3 nats that would justify probe 2, so the chunk-latent line stops here. What
would still be worth testing is a decoder that is autoregressive inside the chunk: a small AR head over K tokens,
fed by one trunk state per chunk. But that design is NCM v2 (main over chunks plus 4 decoder blocks over tokens),
which already sits within +0.01-0.02 of AR and cannot decode much faster than it. So this line leads back to NCM.

## Cheaper arithmetic per step: the adaptive softmax head

The user also asked whether cheaper mathematics could make the model faster. Per token, Kaen MoE 500M's work splits
as follows (hand count, 100.8M active parameters):

- experts: 56%
- output head: 25%
- attention projections: 19%
- attention scores at seq 256: ~2%

Linear attention would remove at most ~2%. The head is the largest piece one formula can change, so the adaptive
softmax (AdaptiveVocab, model.adaptive_cutoffs) was retested with today's recipe. Its NLL is exact, so the
comparison is like for like. Numbers are in scripts/probe_data_constrained.py's docstring.

- At 22M it is 1.33x faster per step. At equal time it wins by 0.032 at ~160 s but loses by 0.026 at ~320 s.
- At 500M's shape it saves only 6.4% of a real step: 5.06 vs 4.74 s/step on the 3060. A step there is 256 rows
  as 16 micro-batches of 16. With 32-row micro-batches the dense head sits at 11.4 of 12 GB and spills into host
  memory (8.9 s/step), so that measurement is invalid.

With div 2 (the tail clusters at d/2 and d/4) it is off for Kaen MoE 500M. A 37,300-step run is far past the point
where the lead turns into a loss. The next section removes that cause.

## The formula that holds: concept classes at the output, at full width

    p(x | h) = p(c | h) * p(x | c, h),    c = the frequency cluster of x

- Head cluster: tokens of rank < 2048, plus one logit per tail cluster.
- Tail clusters: ranks 2048-8191 and 8192-32767, each with its own softmax.
- Every table keeps d_model, so div = 1: no token loses capacity. That loss of capacity was the suspected cause of
  div 2's late reversal.
- The NLL stays exact, so the comparison with AR is like for like.
- Training computes a tail cluster's logits only for the tokens whose target is in it.

22M, today's recipe, 100,000 rows, val at the run's end. The local 3060 ran alone.

| run | AR | two-level, div 1 | delta |
|---|---|---|---|
| equal steps, 1500 (seed 1338) | 4.1838 (160 s) | 4.2152 (127 s) | +0.031, 1.26x faster per step |
| equal time ~320 s, seed 1338 | 3.9645 (3000 steps) | 3.9433 (3780 steps) | -0.021 |
| equal time ~320 s, seed 1339 | 3.9596 (3000 steps) | 3.9460 (3780 steps) | -0.014 |

At ~320 s, div 2 was +0.026 and div 1 is -0.014 to -0.021. Both div 1 runs went 1.2 epochs over the 100,000 rows,
against AR's 0.96, which counts against them.

Decode, from the seed-1339 model on the val positions:

- An exact greedy decoder must read tail cluster i only when p(c_i | h) beats the best head token's probability; no
  token inside can win otherwise. It reads tail clusters 1 and 2 at 47% and 45% of steps: 15,898 rows per token
  against the dense head's 32,768.
- A sampler draws c first, then reads only that cluster: 7,012 rows per token.

One-token head time on the 3060 (fp16 matvec, eager, CUDA events), using those read rates:

| d_model | dense head | exact greedy | sampling |
|---|---|---|---|
| 384 (22M) | 82 us | 68 us (1.2x) | 42 us (2.0x) |
| 768 (500M's width) | 158 us | 95 us (1.7x) | 51 us (3.1x) |

At 500M's shape a training step is 5.0% faster (4.81 vs 5.06 s, the same 16 x 16 setup as above). The head is only
25% of that model's work, so the training gain there is small. The decode gain is not.

How it fixes NCM's measured limits:

- **Below AR's loss-vs-time line.** It is, at 22M, on two seeds. NCM never was.
- **The head-read ceiling.** NCM's decode was capped at ~1.07x AR, with the head read alone at 77 us. The two-level
  head cuts that read 1.2-3.1x.
- **No loss gap by construction.** Concepts at the output do not commit future tokens, so there is no total
  correlation to lose. The token-level pass (and its fresh context) stays.

What it does not fix:

- KV size, which is unchanged.
- A training speed-up at 500M worth more than ~5%.
- In a CUDA-graph decoder the conditional tail read needs a host sync, or equal-size clusters picked by a gathered
  index. Not built yet.
- Seeds: two, at one length. A 500M check is still owed.

## Compute by difficulty: the early-exit ceiling

NCM's router was meant to spend the deep path only where it is needed. The cleanest test of that idea needs no
chunks: let each token stop at the first layer where its own prediction is confident.

Setup:

- A tuned lens per inner layer: a d x d map, starting as the identity, then the final norm and the tied head. It is
  trained on a frozen checkpoint.
- 512 val rows, teacher forced. This is optimistic, because deeper layers still see every token.
- A token exits at the first layer whose exit distribution has entropy below tau.

Results on checkpoints/ar_2700 (22M, 6 layers):

- Exit CE by layer: 7.85, 7.59, 6.87, 6.66, 6.47, then 4.53 for the full model. A 2000-step lens matches a 300-step
  lens, so the lens is not undertrained.
- At +0.017 nats, only 2.9% of the layers are saved (5.9% of tokens exit early).
- At +0.06 nats, only 6.8% of the layers are saved.

Few tokens are easy at the token level. That fits the chunk results: the tokens inside a chunk depend strongly on
each other (1.6 nats per token at K=4), yet each still carries a lot of new information. BPE has already done the
easy compression, which is H-Net's byte-to-word chunking.

## Why NCM cannot beat AR at the token level

Suppose a model commits K tokens per network evaluation, without a token-by-token pass, from a latent z and a
decoder that is factorised given z. With the true posterior and an ideal decoder, its loss per token exceeds AR's
by

    (1/K) * E[ TC(x_1..x_K | z, h) ]

where TC(x | z, h) = sum_j H(x_j | z, h) - H(x | z, h) is the dependence left between the chunk's tokens once z is
known. A training ELBO adds its own slack on top.

- With no z this is TC(x | h). Measured (independent head minus AR): about 1.6 nats per token at K=4.
- A z rich enough to name the chunk drives it to 0. But the learned latent carried only 0.6-0.75 nats per token,
  and cut the excess to 1.16 at best.

(TC(x | z) >= TC(x) - I(z; x) does not hold in general: if all K tokens copy one bit, one bit of z removes K - 1
bits of TC.)

There are two ways out:

- Do not commit, and keep a token-level pass. That is NCM v2: +0.01-0.02, but no saving.
- Commit only what is verified, i.e. speculative decoding. Its loss is AR's exactly. Kaen measured this at length
  with MTP heads on frozen trunks: 1.58x on v2-B, but on v1 the tokens per forward sit at break-even (rounds 13-21).

## Fixes inside NCM itself

Two formulas aimed at NCM's own limits. Both were tested with NCM v2's shape (enc 1 + dec 4, chunk 4, value
residual), 1500 steps, seed 1338, 100,000 rows. AR (6 blocks) scores 4.1838 here.

**1. Give the concepts an information term.** Training adds

    plan_weight * InfoNCE(main's chunk state, mean embedding of the 4 tokens after the chunk start)

against every other chunk in the batch. log N - L_NCE is a lower bound on I(concept; its next tokens). The model
option is plan_weight.

| run | val | concept MI bound |
|---|---|---|
| NCM v2 | 4.2019 | |
| + plan 0.1 | 4.2049 | >= 2.44 nats per chunk |
| + plan 0.3 | 4.2267 | >= 2.26 nats per chunk |

The concepts now carry information, but the decoder does not use it.

**2. Window the token blocks, and let the concepts carry the long range.** Encoder and decoder blocks attend to the
last W tokens only, while main still sees every chunk. If concepts carried long-range context, the token blocks'
KV would be bounded by W. The model option is window.

| main blocks | W = 64 | W = 32 | full attention |
|---|---|---|---|
| 0 | 4.3023 | 4.4439 | 4.2037 |
| 1 | 4.3049 | 4.4418 | 4.2019 |
| 2 | 4.2984 | | |
| 4 | 4.3115 | | |

- Cutting the token blocks to 64 tokens costs 0.10. The long range matters.
- The main path wins none of it back, at any depth, and is worth +0.002 with full attention.
- The long-range information the tokens need is specific, such as an identifier to copy. A concept compressed ~9:1
  from chunk-start vectors does not hold it.

**3. Feed main a summary, not one token.** Main's input for chunk k also gets the mean encoder output over chunk
k - 1, which is causal. The model option is pool.

| main blocks | W = 64 | full attention |
|---|---|---|
| 1 | 4.3061 (no pool: 4.3049) | 4.2045 (no pool: 4.2019) |
| 2 | 4.2903 (no pool: 4.2984) | |

**4. NCM with the two-level head** (adaptive_cutoffs [2048, 8192], div 1). At equal time, ~320 s:

| | seed 1338 | seed 1339 |
|---|---|---|
| AR, dense head | 3.9645 (3000 steps) | 3.9596 |
| AR, two-level head | 3.9433 (3780 steps) | 3.9460 |
| NCM v2, two-level head | 3.9612 (3930 steps) | 3.9662 |

- At 1500 steps NCM v2 with the two-level head scores 4.2292, at 81 ms per step.
- Its decode reads are those of AR's two-level head: 15,867 rows per token for exact greedy, 6,981 for sampling.
- It ties the dense-head AR (-0.003 / +0.007).
- It still trails AR with the same head by 0.018-0.020, NCM's old gap. The head lifts both models alike; the concept
  path adds nothing.

**5. Decode with the two-level head, and NCM against a shallower AR.**

NCMStaticDecoder now runs the two-level head as exact greedy:
- One graph runs the decoder blocks and the head cluster. It reports which tail clusters could beat the head's best
  token, through pinned memory as the chunk flag.
- The host replays the graph for those tails plus the next token's encoder.
- The embedding comes from one precomputed table.

Setup: 22M probe checkpoints at 1500 steps, 100,000 rows, seed 1338. Batch-1 greedy, CUDA graphs, fp16, 3060.
20 prompts of 64 + 192 tokens.

| model | val loss | train time | decode loop | tok/s vs AR 6 |
|---|---|---|---|---|
| AR, 6 blocks | 4.1851 | 159 s | 449.4 us/token | 1.000 |
| AR, 5 blocks | 4.2050 | 142 s | 394.1 us/token | 1.142 |
| NCM v2 | 4.2002 | 153 s | 420.7 us/token | 1.050 |
| NCM v2, two-level head | 4.2352 | 121 s | 421.3 us/token | 1.040 |

- The two-level head saves NCM no decode time. Its tails are read on 26% and 25% of tokens, but the second host
  round trip per token (~25 us measured) and the extra small kernels cost what the smaller reads save. A component
  bench had predicted -21 us per token; end to end it is +0.6 us.
- A plain 5-block AR matches NCM v2's loss (+0.005), trains 7% faster and decodes 9% faster.
- So NCM v2 is not below the AR frontier at this size. It is a point on it, the 5-block one, paid for with a router,
  a main stack and a host sync per token.

**6. Concepts that pick parameters, not information.** The decoder's MLPs become MoE: 8 experts, top 2, half-width,
so a token costs the dense FLOPs.

- concept_route: the routers read the token's chunk's main output (unit RMS) instead of the token, so a chunk has
  one routing.
- The baselines route per token.

1500 steps, seed 1338:

| model | val | time |
|---|---|---|
| AR 6, MoE in every block | 4.1564 | 228 s |
| AR 5, block 0 dense, 4 MoE (moe_dense_first 1) | 4.1787 | 191 s |
| NCM v2, MoE decoder, token-routed | 4.1555 | 201 s |
| NCM v2, MoE decoder, concept-routed | 4.5113 | 198 s |
| NCM v2 without main, MoE decoder | 4.1742 | 195 s |

Equal time, ~228 s:

| model | seed 1338 | seed 1339 |
|---|---|---|
| AR 6, MoE in every block (1500 steps) | 4.1564 | 4.1458 |
| AR 5, block 0 dense + 4 MoE (1790) | 4.1056 | 4.1026 |
| NCM v2, MoE decoder (1700) | 4.1060 | 4.1169 |
| NCM v2 without main, MoE decoder (1750) | 4.1063 | 4.1183 |

- Routing by concept fails, by +0.36.
- At equal steps main looks worth 0.019 with an MoE decoder. At equal time that is gone (0.000 / 0.001).
- NCM's MoE layout beats AR 6 with MoE everywhere by 0.03-0.05. A plain AR with the same layout does as well or
  better (-0.000 / -0.014). The gain is the layout, not the concepts.
- The layout gain is fewer MoE layers, each with its host sync, and a dense block 0. That is an AR finding at 22M on
  a 3060, unchecked at 500M on T4.

Conclusion for NCM over BPE tokens at 22M:

- The concept path carries no usable information. NCM v2 is in effect a 5-block AR model, and its gap to the
  6-block AR (+0.018) is that missing block.
- Neither forcing information into the concepts nor taking context away from the token blocks makes the decoder use
  them.
- Decode at this size is bound by kernel latency: graph AR v1 takes 0.72 ms per token, of which the head is 77 us.
  No formula moves that ceiling much.

## Round 32 (prepared, not run): NCM against AR at 500M

At 22M every fair control put NCM on an AR of the same token blocks. Round 32 asks whether that still holds at
Kaen's 500M scale, where main's 2 blocks over chunks are cheap next to 11 token blocks.

Two lanes, one T4 each, same data (kaen-data-v2), seed and steps:
- GPU0: AR, 11 blocks. Block 0 is dense and 10 are MoE (16 experts, top 2). 424.8M params, 94.5M per token.
- GPU1: NCM. 1 dense encoder block, 2 dense main blocks over chunks of ~4 tokens, and 10 MoE decoder blocks.
  437.4M params, 107.1M per token.

The two lanes differ only by NCM's concept path. They train 4,000 steps of 256 rows (262M tokens). Round 30 took
~5.7 s/step on a T4, so a lane takes ~6.5 h. The verdict compares val loss at equal steps and at the lanes' own
train time (the trainer's [time] lines).

Decode is not measured: neither graph decoder runs MoE. The fast bench after training may fail on these lanes.

Run it after round 31's last session, in a fresh notebook version (inputs: kaen-data-v2 only). Settings:

    PHASE = "DEV"
    GIT_REF = {"P0": "fe48a09", "P1": "fe48a09", "DEV": "8c8a3e5"}.get(PHASE, "a26a0c7")
    DATA = "v2"
    DEV_MODE = "2lane"
    DEV_CFG = "configs/kaen_moe500m_t4x2.yaml"
    DEV_N = 4000
    DEV_SEC_PER_STEP = 10      # a lane's timeout: 4000 x 10 s = 11.1 h
    R32 = ["model.mtp_depth=0", "train.seed=1338", "train.warmup_steps=200", "train.decay_frac=0.4",
           "train.eval_every=1000", "train.save_every=0"]
    DEV_GPU0_ARGS = R32 + ["model.n_layers=11", "model.moe_dense_first=1"]
    DEV_GPU1_ARGS = R32 + ["model.ncm_chunk=4", "model.ncm_enc=1", "model.n_layers=2", "model.ncm_dec=10"]
    DEV_NCM_DECODE = ()
    DEV_DATA, DEV_CONTROL = {}, {}

Reading the result:
- NCM below AR by more than ~0.01 at equal time: the concept path pays at this scale, and NCM deserves its decode
  work (an MoE graph decoder).
- Within ~0.01: the 22M verdict holds at 500M. Close the token-level NCM line.

## Probe 2 (not run): the trunk over chunks

Each group of K input tokens is compressed into one trunk position (concat of the K embeddings, then a linear map).
The trunk then runs on T / K positions. Compare against AR at equal training time and on decode tok/s.
