"""Val loss / acc of trainer checkpoints (MTPLM, or HierarchicalNCM: build_model) on every val row (no sampling
noise), for the main head and each MTP head: the same evaluate() train_ar_baseline.py runs during training. Also
bits per byte of the main head (comparable across tokenizers): loss x target tokens / (their bytes of text x ln 2),
bytes from --tokenizer. With --sources also each source's text bytes (all its tokens): the same for one text in
any tokenizer, so two lanes' val_v2.bin can be checked.

    python scripts/eval_full_val.py checkpoints/mtp_mini_1500/ckpt.pt checkpoints/ar_mini_1500/ckpt.pt
    python scripts/eval_full_val.py ckpt.pt --sources /kaggle/input/kaen-data-v2 --json sources.json  # per source
    python scripts/eval_full_val.py --bpb-from results_DEV.json --sources DIR  # a DEV run's logged losses, no model
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kaen.utils.amp import AMP_DTYPES, autocast_dtype  # noqa: E402
from inspect_tokenizer import token_lengths  # noqa: E402
from train_ar_baseline import BlockData, build_model, evaluate, source_rows, strip_prefix  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def target_bytes(rows: torch.Tensor, lens: torch.Tensor) -> int:
    """Bytes of text that the targets of rows stand for (every token after a row's first; special tokens 0)."""
    return int(lens[rows[:, 1:].to("cpu", torch.long) & 0xFFFF].sum())


def text_bytes(path: str, lens: torch.Tensor) -> dict:
    """{source: bytes of text of all its tokens} of a kaen-data-v2 token file (the targets' bytes leave out each row's
    first token and the tail past a source's last full row)."""
    return {s: int(lens[seg.reshape(-1).to(torch.long) & 0xFFFF].sum()) for s, seg in source_rows(path, 1).items()}


def bpb(loss: float, targets: int, nbytes: int) -> float:
    return loss * targets / (nbytes * math.log(2))


def total(by: dict) -> dict:
    """Over sources {name: {val/loss, targets, bytes}}: the token-weighted loss and the bits per byte of it all."""
    n, b = sum(r["targets"] for r in by.values()), sum(r["bytes"] for r in by.values())
    loss = sum(r["val/loss"] * r["targets"] for r in by.values()) / n
    return {"val/loss": loss, "targets": n, "bytes": b, "val/bpb": bpb(loss, n, b)}


def bpb_from(results: str, sources: str, lens: torch.Tensor, seq_len: int) -> dict:
    """A results_DEV.json's per-source losses (eval_full_val --sources at the end of each lane) as bits per byte."""
    with open(results) as f:
        res = json.load(f)
    sets = source_rows(os.path.join(sources, "val_v2.bin"), seq_len + 1)
    nb = {s: target_bytes(rows, lens) for s, rows in sets.items()}
    print(f"{results}: commit {res.get('commit')} | val_v2 bytes per target token: " +
          ", ".join(f"{s} {nb[s] / (len(rows) * seq_len):.3f}" for s, rows in sets.items()))
    out = {}
    for lane, by in res["sources"].items():
        rows = {}
        for s, m in by.items():
            assert m["rows"] == len(sets[s]), f"{lane} {s}: {m['rows']} rows logged, {len(sets[s])} at {seq_len}"
            t = len(sets[s]) * seq_len
            rows[s] = {"val/loss": m["val/loss"], "targets": t, "bytes": nb[s], "val/bpb": bpb(m["val/loss"], t, nb[s])}
        out[lane] = {"sources": rows, "total": total(rows)}
        print(f"{lane}: loss -> bits per byte | " + " | ".join(
            f"{s} {r['val/loss']:.4f} -> {r['val/bpb']:.4f}" for s, r in {**rows, "total": total(rows)}.items()))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpts", nargs="*")
    ap.add_argument("--sources", help="a kaen-data-v2 directory: evaluate its val_v2.bin one source at a time "
                                      "instead of the checkpoint's data.val_bin")
    ap.add_argument("--json", help="write {ckpt: {source (or 'val'): {rows, val/loss, val/acc, val/bpb, ...}}} here")
    ap.add_argument("--tokenizer", default=os.path.join(ROOT, "tokenizer", "tokenizer.json"),
                    help="the checkpoints' tokenizer: bytes per token, for bits per byte")
    ap.add_argument("--bpb-from", help="a results_DEV.json: its per-source losses as bits per byte (needs --sources)")
    ap.add_argument("--seq-len", type=int, default=256, help="--bpb-from: the runs' train.seq_len")
    ap.add_argument("--amp-dtype", default="auto", choices=AMP_DTYPES,
                    help="auto = bf16 where native (Ampere+), fp16 on T4 / Turing; fp32 on CPU")
    args = ap.parse_args()
    lens = torch.tensor(token_lengths(args.tokenizer))
    with open(args.tokenizer, "rb") as f:
        print(f"tokenizer {args.tokenizer}: sha256 {hashlib.sha256(f.read()).hexdigest()[:12]}, {len(lens):,} tokens")
    if args.bpb_from:
        if not args.sources or args.ckpts:
            ap.error("--bpb-from needs --sources and no checkpoints")
        out = bpb_from(args.bpb_from, args.sources, lens, args.seq_len)
        if args.json:
            with open(args.json, "w") as f:
                json.dump(out, f, indent=1)
        return
    if not args.ckpts:
        ap.error("give checkpoints, or --bpb-from")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = autocast_dtype(args.amp_dtype, device)
    amp = lambda: torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None)  # noqa: E731
    out, tb = {}, text_bytes(os.path.join(args.sources, "val_v2.bin"), lens) if args.sources else {}
    for path in args.ckpts:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        cfg, tc = ck["config"], ck["config"]["train"]
        model = build_model(cfg["model"])
        model.load_state_dict(strip_prefix(ck["model"]))
        model.to(device).eval()
        sets = (source_rows(os.path.join(args.sources, "val_v2.bin"), tc["seq_len"] + 1) if args.sources else
                {"val": BlockData(cfg["data"], tc["seq_len"] + 1, cfg["model"]["vocab_size"], "val", device,
                                  tc["seed"]).blocks})
        out[path] = {}
        for name, rows in sets.items():
            m = evaluate(model, SimpleNamespace(blocks=rows, device=device), tc, amp)
            t, nb = len(rows) * (rows.shape[1] - 1), target_bytes(rows, lens)
            out[path][name] = {"rows": len(rows), **m, "targets": t, "bytes": nb, "val/bpb": bpb(m["val/loss"], t, nb),
                               **({"text_bytes": tb[name]} if name in tb else {})}
            heads = " | ".join(f"{k[4:-5] or 'main'} {v:.4f}/{m[k[:-4] + 'acc']:.3f}" for k, v in m.items()
                               if k.endswith("loss"))
            print(f"{path} | {name if args.sources else 'full val'} ({len(rows)} rows): {heads} | "
                  f"{out[path][name]['val/bpb']:.4f} bits/byte | {nb:,} bytes as targets ({nb / t:.3f} per token)"
                  + (f" of {tb[name]:,}" if name in tb else ""))
        if args.sources:
            tot = total(out[path])
            print(f"{path} | all sources: loss {tot['val/loss']:.4f} (token-weighted), {tot['val/bpb']:.4f} bits/byte")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
