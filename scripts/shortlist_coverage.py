"""How much of the val text a draft shortlist can still guess: tokens are ranked by frequency in --train-bin only
(val.bin is never counted, so no leakage), then the share of val tokens inside the top K is reported per val row
kind (thai / latin / code, as bench_mtp_decode.kind_of). A draft outside the list cannot be proposed, so this is
an upper bound on the drafts a shortlist keeps (the model's greedy picks lean to frequent tokens, so the real
loss is usually smaller). CPU only.

    python scripts/shortlist_coverage.py --k 4096 8192 16384
"""
from __future__ import annotations

import argparse
import os
import sys

import torch
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_mtp_decode import kind_of  # noqa: E402
from kaen.utils.shortlist import frequency_shortlist, token_counts  # noqa: E402

KINDS = ("thai", "latin", "code", "all")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-bin", default="data/train.bin")
    ap.add_argument("--val-bin", default="data/val.bin")
    ap.add_argument("--tokenizer", default="tokenizer")
    ap.add_argument("--k", type=int, nargs="+", default=[4096, 8192, 16384])
    ap.add_argument("--row", type=int, default=257, help="val row length in tokens (seq_len + 1), as in training")
    args = ap.parse_args()

    tok = Tokenizer.from_file(os.path.join(args.tokenizer, "tokenizer.json"))
    V = len(tok)
    counts = token_counts(args.train_bin, V)
    val = torch.from_file(args.val_bin, size=os.path.getsize(args.val_bin) // 2, dtype=torch.int16).long() & 0xFFFF
    rows = val[: len(val) // args.row * args.row].view(-1, args.row)
    kinds = [kind_of(tok.decode(r.tolist(), skip_special_tokens=False)) for r in rows]
    print(f"[coverage] ranked on {args.train_bin} ({int(counts.sum()):,} tokens, {int((counts > 0).sum()):,} of "
          f"{V:,} ids seen) | {args.val_bin}: {len(rows):,} rows of {args.row} = "
          + " | ".join(f"{k} {kinds.count(k)}" for k in KINDS[:3]))
    print(f"{'top K':>7} | " + " | ".join(f"{k:>6}" for k in KINDS) + " | share of train tokens")
    for k in args.k:
        listed = torch.zeros(V, dtype=torch.bool)
        listed[frequency_shortlist(counts, k)] = True
        cov = {}
        for kind in KINDS:
            sel = rows[[kind == "all" or kd == kind for kd in kinds]]
            cov[kind] = listed[sel].float().mean().item() if len(sel) else float("nan")
        train_share = counts[listed].sum().item() / counts.sum().item()
        print(f"{k:7d} | " + " | ".join(f"{cov[kind]:6.1%}" for kind in KINDS) + f" | {train_share:.1%}")


if __name__ == "__main__":
    main()
