"""Val loss / acc of MTPLM checkpoints on every val row (no sampling noise), for the main head and each MTP head:
the same evaluate() train_ar_baseline.py runs during training.

    python scripts/eval_full_val.py checkpoints/mtp_mini_1500/ckpt.pt checkpoints/ar_mini_1500/ckpt.pt
    python scripts/eval_full_val.py ckpt.pt --sources /kaggle/input/kaen-data-v2 --json sources.json  # per source
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kaen.models.mtp import MTPLM  # noqa: E402
from kaen.utils.amp import AMP_DTYPES, autocast_dtype  # noqa: E402
from train_ar_baseline import BlockData, evaluate, strip_prefix  # noqa: E402


def source_rows(data_dir: str, row_len: int) -> dict:
    """{source: its rows of <data_dir>/val_v2.bin} for a kaen-data-v2 directory: val_v2.bin is the sources' val
    files encoded one after the other, in manifest.json's train_order, each sources[name]["val_tokens"] long."""
    with open(os.path.join(data_dir, "manifest.json")) as f:
        m = json.load(f)
    path = os.path.join(data_dir, "val_v2.bin")
    n, sizes = os.path.getsize(path) // 2, [m["sources"][s]["val_tokens"] for s in m["train_order"]]
    assert sum(sizes) == n, f"{path}: {n:,} tokens, its manifest's sources {sum(sizes):,}"
    stream = torch.from_file(path, shared=False, size=n, dtype=torch.int16)  # uint16 ids: evaluate() masks & 0xFFFF
    return {s: seg[: len(seg) // row_len * row_len].view(-1, row_len)
            for s, seg in zip(m["train_order"], torch.split(stream, sizes))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--sources", help="a kaen-data-v2 directory: evaluate its val_v2.bin one source at a time "
                                      "instead of the checkpoint's data.val_bin")
    ap.add_argument("--json", help="write {ckpt: {source (or 'val'): {rows, val/loss, val/acc, ...}}} here")
    ap.add_argument("--amp-dtype", default="auto", choices=AMP_DTYPES,
                    help="auto = bf16 where native (Ampere+), fp16 on T4 / Turing; fp32 on CPU")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = autocast_dtype(args.amp_dtype, device)
    amp = lambda: torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None)  # noqa: E731
    out = {}
    for path in args.ckpts:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        cfg, tc = ck["config"], ck["config"]["train"]
        model = MTPLM(**cfg["model"])
        model.load_state_dict(strip_prefix(ck["model"]))
        model.to(device).eval()
        sets = ({"val": BlockData(cfg["data"], tc["seq_len"] + 1, cfg["model"]["vocab_size"], "val", device,
                                  tc["seed"]).blocks} if not args.sources else source_rows(args.sources, tc["seq_len"] + 1))
        out[path] = {}
        for name, rows in sets.items():
            m = evaluate(model, SimpleNamespace(blocks=rows, device=device), tc, amp)
            out[path][name] = {"rows": len(rows), **m}
            heads = " | ".join(f"{k[4:-5] or 'main'} {v:.4f}/{m[k[:-4] + 'acc']:.3f}" for k, v in m.items() if k.endswith("loss"))
            print(f"{path} | {name if args.sources else 'full val'} ({len(rows)} rows): {heads}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
