# NCM-Z: a chain rule over concepts, with a latent per concept

Status: proposal + first probe (2026-12-31). The user's /goal: "a new formula that fixes NCM's limits", and "maybe it
was wrong from the start: I mean the mathematics".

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
- At 500M's shape it saves only 4.5% of the step: 0.934 vs 0.892 s/step on the 3060.

Off for Kaen MoE 500M: a 37,300-step run is far past the point where the lead turns into a loss.

## Probe 2 (not run): the trunk over chunks

Each group of K input tokens is compressed into one trunk position (concat of the K embeddings, then a linear map).
The trunk then runs on T / K positions. Compare against AR at equal training time and on decode tok/s.
