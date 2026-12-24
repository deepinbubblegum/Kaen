"""Val loss / acc of MTPLM checkpoints on every val row (no sampling noise), for the main head and each MTP head:
the same evaluate() train_ar_baseline.py now runs during training.

Runs before 2026-12-25 evaluated 20 random batches of 32 rows, drawn afresh at every eval call, so two evals of
one model could differ by ~0.1. --draws N replays the first N such calls (draw k = the k-th eval of those runs,
e.g. draw 3 = step 1500 with eval_every 500) to show that spread.

    python scripts/eval_full_val.py checkpoints/mtp_mini_1500/ckpt.pt checkpoints/ar_mini_1500/ckpt.pt --draws 6
"""
from __future__ import annotations

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kaen.models.mtp import MTPLM  # noqa: E402
from kaen.utils.amp import AMP_DTYPES, autocast_dtype  # noqa: E402
from train_ar_baseline import evaluate  # noqa: E402
from train_stage1 import BlockData, strip_prefix  # noqa: E402


@torch.no_grad()
def heads_on(model: MTPLM, batches, amp) -> dict:
    """Mean over batches of each head's (loss, acc), as the in-training evaluate() averages them."""
    sums, n = {}, 0
    for ids in batches:
        with amp():
            model(ids)
        for name, (l, a) in model.last.items():
            s = sums.setdefault(name, [0.0, 0.0])
            s[0], s[1] = s[0] + l.item(), s[1] + a.item()
        n += 1
    return {k: (l / n, a / n) for k, (l, a) in sums.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--draws", type=int, default=0, help="also replay the first N in-training eval calls")
    ap.add_argument("--amp-dtype", default="auto", choices=AMP_DTYPES,
                    help="auto = bf16 where native (Ampere+), fp16 on T4 / Turing; fp32 on CPU")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = autocast_dtype(args.amp_dtype, device)
    amp = lambda: torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None)  # noqa: E731
    for path in args.ckpts:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        cfg, tc = ck["config"], ck["config"]["train"]
        model = MTPLM(**{k: v for k, v in cfg["model"].items() if k != "block_size"})
        model.load_state_dict(strip_prefix(ck["model"]))
        model.to(device).eval()
        val = BlockData(cfg["data"], tc["seq_len"] + 1, cfg["model"]["vocab_size"], "val", device, tc["seed"])
        m = evaluate(model, val, tc, amp)
        model.eval()  # evaluate() leaves the model in train mode
        heads = " | ".join(f"{k[4:-5] or 'main'} {v:.4f}/{m[k[:-4] + 'acc']:.3f}" for k, v in m.items() if k.endswith("loss"))
        print(f"{path} | full val ({len(val.blocks)} rows): {heads}")
        for d in range(1, args.draws + 1):  # the val generator stream the old sampled eval used
            m = heads_on(model, [val.batch(tc["batch_size"]) for _ in range(tc["eval_batches"])], amp)
            print(f"    draw {d}: main {m['main'][0]:.4f}/{m['main'][1]:.3f}")


if __name__ == "__main__":
    main()
