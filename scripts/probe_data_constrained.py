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
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path[:0] = [os.path.join(os.path.dirname(__file__), ".."), os.path.dirname(__file__)]
from kaen.models.mdlm import MaskedDiffusionLM  # noqa: E402
from kaen.models.mtp import MTPLM  # noqa: E402
from kaen.models.ncm import HierarchicalNCM  # noqa: E402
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--objective", choices=["ar", "mdlm", "ncm"], required=True)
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
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--lr", type=float, default=4e-3)
    ap.add_argument("--decay-frac", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=1338)
    ap.add_argument("--train-bin", default="data/train.bin")
    ap.add_argument("--val-bin", default="data/val.bin")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    dev, row = torch.device("cuda"), args.seq_len + 1
    train = rows_of(args.train_bin, args.rows, row, args.seed).to(dev)
    val = rows_of(args.val_bin, args.val_rows, row, None).to(dev)
    torch.manual_seed(args.seed)
    shape = dict(vocab_size=32768, d_model=384, n_layers=6, n_heads=6, n_kv_heads=2, max_seq_len=1024,
                 qk_norm=True, value_residual=True)
    if args.objective == "ncm":
        model = HierarchicalNCM(32768, 384, 6, 2, args.enc, args.main, args.dec, args.chunk, max_seq_len=1024)
    else:
        model = MTPLM(**shape, ce_backend="custom_chunked") if args.objective == "ar" else MaskedDiffusionLM(**shape)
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
        for o in opts:
            o.zero_grad(set_to_none=True)
        run, n_run = run + loss.item(), n_run + 1
        if step % args.eval_every == 0 or step == args.steps:
            v = val_per_token(model, args.objective, val, args.batch, args.k)
            rec = {"step": step, "epoch": step * args.batch / args.rows, "val": v, "train": run / n_run,
                   "time": time.perf_counter() - t0}
            log.append(rec)
            run, n_run = 0.0, 0
            print(f"step {step:5d} | epoch {rec['epoch']:6.1f} | train {rec['train']:.4f} | val {v:.4f} "
                  f"({math.exp(v):,.0f} ppl) | {rec['time']:.0f}s"
                  + (f" | val tokens per chunk {model.stats['tokens_per_chunk']:.2f}" if args.objective == "ncm" else ""),
                  flush=True)
    best = min(log, key=lambda r: r["val"])
    print(f"[probe] {args.objective}: best val {best['val']:.4f} at step {best['step']} (epoch {best['epoch']:.1f})")
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"args": vars(args), "log": log}, f, indent=1)


if __name__ == "__main__":
    main()
