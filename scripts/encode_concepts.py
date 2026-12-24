"""Precompute Stage 1 concept codes of every aligned 32-token block of a token stream.

Stage 2 then reads the codes instead of running the frozen Stage 1 encoder on every batch
(set data.concepts_train / data.concepts_val). Stage 2 samples are always aligned to the 32-token
grid of the file (the random prefix only takes tokens from the block before), so one pass is enough.

Usage:
    python scripts/encode_concepts.py --stage1 checkpoints/stage1_small/ckpt.pt --bin data/train.bin --out data/train.s1small.concepts.pt
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from contextlib import nullcontext

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kaen.models import AEConfig, BlockConceptAutoencoder  # noqa: E402


def stage1_fingerprint(stage1: BlockConceptAutoencoder) -> float:
    """Order-independent checksum of the weights (CPU float64), to catch codes from another Stage 1."""
    return float(sum(p.detach().cpu().double().sum() for p in stage1.parameters()))


@torch.no_grad()
def encode_stream(stage1: BlockConceptAutoencoder, path: str, batch_blocks: int, device, amp) -> torch.Tensor:
    """[n_blocks, sum(level_schedule)] codes (uint8 if the codebook fits, else int16), levels concatenated."""
    bs = stage1.cfg.block_size
    n = os.path.getsize(path) // 2
    stream = torch.from_file(path, shared=False, size=n, dtype=torch.int16)
    blocks = stream[: (n // bs) * bs].view(-1, bs)
    dtype = torch.uint8 if stage1.bottleneck.fsq.codebook_size <= 256 else torch.int16
    out = torch.empty(len(blocks), sum(stage1.cfg.level_schedule), dtype=dtype)
    for i in range(0, len(blocks), batch_blocks):
        x = (blocks[i : i + batch_blocks].to(torch.long) & 0xFFFF).to(device)
        with amp():
            idx = stage1.encode_to_indices(x)
        out[i : i + len(x)] = torch.cat(idx, dim=1).to(dtype).cpu()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage1", required=True, help="Stage 1 checkpoint")
    ap.add_argument("--bin", required=True, nargs="+", help="token stream(s) (uint16 .bin)")
    ap.add_argument("--out", required=True, nargs="+", help="one output .pt per --bin")
    ap.add_argument("--batch-blocks", type=int, default=4096)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    assert len(args.bin) == len(args.out), "give one --out per --bin"

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    # Same precision as Stage 2 training (bf16 autocast on CUDA), so the codes equal on-the-fly encoding.
    amp = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if device.type == "cuda" else nullcontext
    ckpt = torch.load(args.stage1, map_location="cpu")
    stage1 = BlockConceptAutoencoder(AEConfig.from_dict(ckpt["config"]["model"]))
    stage1.load_state_dict(ckpt["model"])
    fingerprint = stage1_fingerprint(stage1)
    stage1 = stage1.to(device).eval()
    for path, out_path in zip(args.bin, args.out):
        t0 = time.time()
        codes = encode_stream(stage1, path, args.batch_blocks, device, amp)
        torch.save({"codes": codes, "level_schedule": list(stage1.cfg.level_schedule),
                    "block_size": stage1.cfg.block_size, "stage1_checkpoint": args.stage1,
                    "stage1_step": ckpt.get("step"), "stage1_fingerprint": fingerprint}, out_path)
        print(f"[concepts] {path}: {len(codes):,} blocks x {codes.shape[1]} codes ({codes.dtype}) -> {out_path} "
              f"| {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
