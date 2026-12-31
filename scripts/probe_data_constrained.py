"""Data-constrained probe: AR (MTPLM) against masked diffusion (MaskedDiffusionLM) on the same few unique rows of
train.bin, repeated for many epochs, with the same trunk, optimizer and schedule (v1 shape + qk_norm, Muon fp16 NS,
WSD lr 4e-3 / decay 0.4, fp16 + GradScaler). Every --eval-every steps both are scored on the same val rows, on the
256 tokens after each row's first: AR by its exact NLL per token (given the row's first token), MDLM by its negative
ELBO per token (an upper bound on its NLL; midpoint rule over --k mask rates, the same masks at every eval).
--objective ncm: the hierarchical next-concept model (kaen/models/ncm.py), scored like AR (its exact NLL); with
--rows past the steps x batch it is a plain one-epoch run (2026-12-30: NCM vs AR at equal tokens).

    python scripts/probe_data_constrained.py --objective mdlm --rows 2000 --steps 2000 --out probe_mdlm.json

Local RTX 3060, 2026-12-29 (val: AR NLL / MDLM NELBO per token, best over the run):
  2,000 rows (0.51M tokens, ~44 params per token), 32 epochs: AR 6.145 (epoch 4, then 12.1 by epoch 32),
      MDLM 6.618 (epoch 12, 7.06 by epoch 32). MDLM shrugs off repetition, AR's best is still lower.
  50,000 rows (12.85M tokens, ~0.6 tokens per param as Kaen 1B on 0.6B tokens), 16 epochs: AR 3.885,
      MDLM 4.581, both at epoch 16 and still improving. AR leads by 0.70 (0.99 at epoch 10).
NCM vs AR, 2026-12-30, 48,000 rows (12.3M tokens), 1500 steps = one epoch, val at steps 500 / 1000 / 1500:
  AR (22.0M)                              4.9011 / 4.5416 / 4.1801
  NCM enc 2 + main 8 + dec 2, chunk 4     5.5256 / 4.8134 / 4.3822, val tokens per chunk 4.00 / 6.02 / 3.92
      (31.8M): 0.20 behind at the end (0.62 at 500, 0.27 at 1000). Times not comparable: a game shared the GPU.
--objective clm (kaen/models/clm.py), 2026-12-31: the next K tokens jointly through a latent per chunk; results in
docs/superpowers/specs/2026-12-31-concept-latent-design.md (K=4: +1.16 over AR at best, line stopped).
--adaptive-cutoffs 2048,8192 vs the dense head, 2026-12-31, 100,000 rows, val at the run's end, same GPU alone:
  equal steps, 1500:            AR 4.1838 (160 s)  adaptive 4.2485 (120 s, 13.88M params): 1.33x faster per step
  equal time, ~160 s:           AR 4.1838 (1500)   adaptive 4.1519 (2000 steps)  -0.032
  equal time, ~320 s:           AR 3.9645 (3000)   adaptive 3.9902 (3990 steps)  +0.026 (1.3 epochs: some rows twice)
  The equal-time lead turns into a loss by ~320 s, as on 2026-12-29 (0.108 at 100 s, 0.040 at 200 s). At Kaen MoE
  500M's shape the head is ~25% of the per-token FLOPs, not ~57%: 5.06 -> 4.74 s/step (-6.4%) on this 3060
  (256 rows a step as 16 x 16; 32-row micro-batches spill the dense head's 11.4 GB into host memory).
--adaptive-div 1 (full-width clusters, 22.32M params), same rows: 1500 steps 4.2152 (127 s, 1.26x faster per step);
  equal time ~320 s, 3780 steps: 3.9433 vs AR 3.9645 (seed 1338), 3.9460 vs 3.9596 (seed 1339): -0.021 / -0.014.
  Decode reads (seed 1339): exact greedy 15,898 rows per token, sampling 7,012, dense 32,768. 500M: -5.0% per step.
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path[:0] = [os.path.join(os.path.dirname(__file__), ".."), os.path.dirname(__file__)]
from kaen.models.clm import ChunkLatentLM  # noqa: E402
from kaen.models.mdlm import MaskedDiffusionLM  # noqa: E402
from kaen.models.mtp import MTPLM  # noqa: E402
from kaen.models.ncm import HierarchicalNCM  # noqa: E402
from kaen.utils.shortlist import token_counts  # noqa: E402
from kaen.models.blocks import MoE, SwiGLU  # noqa: E402
from train_ar_baseline import lr_lambda, make_optimizer, optimizer_step  # noqa: E402


def rows_of(path: str, n: int, row: int, seed: int | None) -> torch.Tensor:
    """n rows of `row` tokens from a flat uint16 file as int64: random ones (seed), or n evenly spaced (seed None)."""
    tokens = torch.from_file(path, size=os.path.getsize(path) // 2, dtype=torch.int16)
    blocks = tokens[: len(tokens) // row * row].view(-1, row)
    assert n <= len(blocks), f"{path}: {len(blocks)} rows of {row}, asked for {n}"
    if seed is None:
        pick = torch.linspace(0, len(blocks) - 1, n).long()
    else:
        pick = torch.randperm(len(blocks), generator=torch.Generator().manual_seed(seed))[:n]
    return blocks[pick].long() & 0xFFFF


@torch.no_grad()
def val_per_token(model, objective: str, val: torch.Tensor, batch: int, k: int) -> float:
    model.eval()
    total = 0.0
    with torch.autocast("cuda", torch.float16):
        for i in range(0, len(val), batch):
            vb = val[i : i + batch]
            if objective != "mdlm":
                loss, _ = model(vb)
                total += loss.item() * len(vb)  # mean over this chunk's rows x 256 targets
            else:
                total += model.nelbo(vb[:, 1:], k, seed=i).item()  # per-token NELBO summed over the rows
    model.train()
    return total / len(val)


@torch.no_grad()
def head_reads(model, val: torch.Tensor, batch: int) -> str:
    """AdaptiveVocab at decode, on val's positions: a sampler reads tail cluster i when it samples it (prob p_i); an
    exact greedy decoder must read it only when p_i beats the best head token's prob (no token in it can win
    otherwise). Rows read per step against the dense head's vocabulary."""
    model.eval()
    v, mass, need, n = model.vocab, 0, 0, 0
    with torch.autocast("cuda", torch.float16):
        for i in range(0, len(val), batch):
            vb = val[i : i + batch, :-1]
            x = model.hidden(vb) if isinstance(model, HierarchicalNCM) else model.norm(model.trunk(vb))
            p = torch.softmax(torch.nn.functional.linear(x, v._head_weight()).float(), -1).flatten(0, 1)
            c0 = v.bounds[1]
            mass, need, n = mass + p[:, c0:].sum(0), need + (p[:, c0:] > p[:, :c0].max(-1, keepdim=True).values).sum(0), n + len(p)
    model.train()
    sizes = torch.tensor([hi - lo for lo, hi in zip(v.bounds[1:], v.bounds[2:])], device=mass.device, dtype=torch.float)
    base = v.bounds[1] + len(sizes)
    greedy, sample = base + (need / n * sizes).sum().item(), base + (mass / n * sizes).sum().item()
    return (f"tail clusters greedy {[round(x, 3) for x in (need / n).tolist()]} sampled {[round(x, 3) for x in (mass / n).tolist()]}"
            f" | rows per step: greedy {greedy:,.0f}, sampling {sample:,.0f}, dense {v.bounds[-1]:,}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--objective", choices=["ar", "mdlm", "ncm", "clm"], required=True)
    ap.add_argument("--rows", type=int, default=2000, help="unique train rows (of seq_len + 1 tokens)")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--val-rows", type=int, default=512)
    ap.add_argument("--k", type=int, default=16, help="MDLM eval: mask rates of the midpoint rule")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--enc", type=int, default=2, help="NCM: encoder blocks (over tokens)")
    ap.add_argument("--main", type=int, default=8, help="NCM: main blocks (over chunks)")
    ap.add_argument("--dec", type=int, default=2, help="NCM: decoder blocks (over tokens)")
    ap.add_argument("--chunk", type=float, default=4.0, help="NCM: target tokens per chunk (ratio loss)")
    ap.add_argument("--ncm-vr", action="store_true", help="NCM: value residual (as the AR shape has)")
    ap.add_argument("--plan-weight", type=float, default=0.0, help="NCM: InfoNCE of chunk states on their next tokens")
    ap.add_argument("--window", type=int, default=0, help="NCM: token blocks attend to the last N tokens only")
    ap.add_argument("--pool", action="store_true", help="NCM: main's input adds the previous chunk's mean")
    ap.add_argument("--chunk-k", type=int, default=4, help="CLM: tokens per step (one joint chunk)")
    ap.add_argument("--dz", type=int, default=64, help="CLM: latent size per chunk")
    ap.add_argument("--no-latent", action="store_true", help="CLM: independent marginals (no z)")
    ap.add_argument("--dec-layers", type=int, default=2, help="CLM: residual MLPs of the chunk decoder")
    ap.add_argument("--kl-warm", type=int, default=0, help="CLM: training KL weight 0 -> 1 over these steps (eval: 1)")
    ap.add_argument("--prior-mix", type=int, default=1, help="CLM: Gaussians in the prior p(z | h)")
    ap.add_argument("--adaptive-cutoffs", default="", help="AR: AdaptiveVocab head, e.g. 2048,8192")
    ap.add_argument("--adaptive-div", type=int, default=2, help="AR: tail cluster i has dim d_model // div**i")
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--n-layers", type=int, default=6, help="AR / MDLM / CLM: blocks")
    ap.add_argument("--moe-experts", type=int, default=0, help="AR: every block's MLP; NCM: the decoder's (top 2)")
    ap.add_argument("--concept-route", action="store_true", help="NCM: the decoder's routers read the chunk's concept")
    ap.add_argument("--moe-dense-first", type=int, default=0, help="AR: the first N blocks keep a dense MLP")
    ap.add_argument("--lr", type=float, default=4e-3)
    ap.add_argument("--decay-frac", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=1338)
    ap.add_argument("--train-bin", default="data/train.bin")
    ap.add_argument("--val-bin", default="data/val.bin")
    ap.add_argument("--out", default="")
    ap.add_argument("--save", default="", help="the trained model's state_dict here (for decode benchmarks)")
    args = ap.parse_args()

    dev, row = torch.device("cuda"), args.seq_len + 1
    train = rows_of(args.train_bin, args.rows, row, args.seed).to(dev)
    val = rows_of(args.val_bin, args.val_rows, row, None).to(dev)
    torch.manual_seed(args.seed)
    shape = dict(vocab_size=32768, d_model=384, n_layers=args.n_layers, n_heads=6, n_kv_heads=2, max_seq_len=1024,
                 qk_norm=True, value_residual=True)
    cuts = [int(c) for c in args.adaptive_cutoffs.split(",")] if args.adaptive_cutoffs else None
    if args.objective == "clm":
        model = ChunkLatentLM(args.chunk_k, args.dz, not args.no_latent, args.dec_layers, kl_warm=args.kl_warm,
                              prior_mix=args.prior_mix, **shape)
    elif args.objective == "ncm":
        model = HierarchicalNCM(32768, 384, 6, 2, args.enc, args.main, args.dec, args.chunk, max_seq_len=1024,
                                value_residual=args.ncm_vr, plan_weight=args.plan_weight, window=args.window,
                                pool=args.pool, adaptive_cutoffs=cuts, adaptive_div=args.adaptive_div,
                                moe_experts=args.moe_experts, concept_route=args.concept_route)
    else:
        assert not cuts or args.objective == "ar", "--adaptive-cutoffs: AR or NCM only"
        model = (MTPLM(**shape, ce_backend="custom_chunked", adaptive_cutoffs=cuts,
                       adaptive_div=args.adaptive_div, moe_experts=args.moe_experts) if args.objective == "ar"
                 else MaskedDiffusionLM(**shape))
    for blk in list(model.layers)[: args.moe_dense_first] if args.objective == "ar" else []:
        blk.mlp = SwiGLU(shape["d_model"])  # as NCM's dense encoder block in front of its MoE decoder
    if cuts:
        model.vocab.set_rank(token_counts(args.train_bin, 32768))
    model = model.to(dev)
    tc = {"lr": args.lr, "min_lr": args.lr / 10, "warmup_steps": min(150, args.steps // 10), "max_steps": args.steps,
          "schedule": "wsd", "decay_frac": args.decay_frac, "weight_decay": 0.1, "betas": [0.9, 0.95],
          "optimizer": "muon", "muon_ns_dtype": "fp16", "fused_adamw": True}
    opts = make_optimizer(model, tc)
    scheds = [torch.optim.lr_scheduler.LambdaLR(o, lr_lambda(tc)) for o in opts]
    scaler = torch.amp.GradScaler("cuda")
    order = torch.Generator().manual_seed(args.seed + 1)
    perm, pos, run, n_run, t0, log = torch.randperm(len(train), generator=order), 0, 0.0, 0, time.perf_counter(), []
    print(f"[probe] {args.objective} | {args.rows} unique rows ({args.rows * row / 1e6:.2f}M tokens) | {args.steps} "
          f"steps x {args.batch} rows = {args.steps * args.batch / args.rows:.1f} epochs | val {len(val)} rows | "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params", flush=True)
    moes = [m for m in model.modules() if isinstance(m, MoE)]
    for step in range(1, args.steps + 1):
        idx = []
        while len(idx) < args.batch:  # epochs of shuffled rows, without replacement inside an epoch
            take = perm[pos : pos + args.batch - len(idx)].tolist()
            idx, pos = idx + take, pos + len(take)
            if pos == len(perm):
                perm, pos = torch.randperm(len(train), generator=order), 0
        xb = train[idx]
        with torch.autocast("cuda", torch.float16):
            loss, _ = model(xb[:, 1:]) if args.objective == "mdlm" else model(xb)
        scaler.scale(loss).backward()
        optimizer_step(model, opts, scheds, scaler, 1.0)
        for m in moes:  # load balancing, as train_ar_baseline.py
            m.update_bias()
        for o in opts:
            o.zero_grad(set_to_none=True)
        run, n_run = run + loss.item(), n_run + 1
        mi = model.stats.get("plan_mi") if args.objective == "ncm" else None  # the last training step's bound
        if step % args.eval_every == 0 or step == args.steps:
            v = val_per_token(model, args.objective, val, args.batch, args.k)
            rec = {"step": step, "epoch": step * args.batch / args.rows, "val": v, "train": run / n_run,
                   "time": time.perf_counter() - t0}
            log.append(rec)
            run, n_run = 0.0, 0
            print(f"step {step:5d} | epoch {rec['epoch']:6.1f} | train {rec['train']:.4f} | val {v:.4f} "
                  f"({math.exp(v):,.0f} ppl) | {rec['time']:.0f}s"
                  + (f" | val tokens per chunk {model.stats['tokens_per_chunk']:.2f}" if args.objective == "ncm" else "")
                  + (f" | plan MI >= {mi:.2f} nats" if mi is not None else "")
                  + ("".join(f" | {k} {v:.4f}" for k, v in model.stats.items()) if args.objective == "clm" else ""),
                  flush=True)
    if args.adaptive_cutoffs:
        print(f"[probe] decode reads of the two-level head: {head_reads(model, val, args.batch)}")
    best = min(log, key=lambda r: r["val"])
    print(f"[probe] {args.objective}: best val {best['val']:.4f} at step {best['step']} (epoch {best['epoch']:.1f})")
    if args.save:
        torch.save(model.state_dict(), args.save)
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"args": vars(args), "log": log}, f, indent=1)


if __name__ == "__main__":
    main()
