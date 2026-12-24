"""Wall-clock decoding with one Kaen-MTP checkpoint: plain AR vs MTP self-speculative at each --draft-k.

Both decoders are greedy with the same CTRL-style --rep-penalty (1.0 = pure greedy, which loops on a small
model and inflates acceptance), so the speculative output must equal the AR output token for token.
Prompts: 3 fixed (Thai / English / Python) + --real random contexts (32..256 tokens) from --val-bin,
grouped by a rough script / code heuristic. Reports per prompt set: lossless (prompts whose speculative output
equals AR, of n: all in fp32; under --amp-dtype fp16 a near-tie may flip a token), tokens committed per main
forward (accepted drafts + 1; AR = 1), tok/s (batch 1, KV cache, median of --repeats) and distinct-4 (unique /
total 4-grams of the output: near 1 = not looping).

    python scripts/bench_mtp_decode.py --ckpt checkpoints/mtp_mini_1500/ckpt.pt --draft-k 1 2 3 [--amp-dtype fp16]
"""
from __future__ import annotations

import argparse
import contextlib
import os
import statistics
import sys
import time

import torch
from transformers import PreTrainedTokenizerFast

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kaen.models.mtp import MTPLM, ar_greedy, speculative_greedy  # noqa: E402
from kaen.utils.amp import AMP_DTYPES, autocast_dtype  # noqa: E402

PROMPTS = {
    "thai": "กรุงเทพมหานครเป็นเมืองหลวงของประเทศไทย และ",
    "english": "The history of the Roman Empire begins with",
    "python": "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
}


def timed(fn, device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    out = fn()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return out, time.perf_counter() - t


def kind_of(text: str) -> str:
    thai = sum("\u0e00" <= ch <= "\u0e7f" for ch in text) / max(len(text), 1)
    code = any(w in text for w in ("def ", "import ", "return ", "self.", "):\n", " = ", "==", "{"))
    return "thai" if thai > 0.3 else "code" if code else "latin"


def distinct4(ids: list[int]) -> float:
    grams = [tuple(ids[i : i + 4]) for i in range(len(ids) - 3)]
    return len(set(grams)) / max(len(grams), 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="checkpoints/mtp_mini_1500/ckpt.pt")
    ap.add_argument("--tokenizer", default="tokenizer")
    ap.add_argument("--draft-k", type=int, nargs="+", default=[1, 2, 3], help="MTP modules used as drafter")
    ap.add_argument("--rep-penalty", type=float, default=1.3)
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--real", type=int, default=24, help="random real-text contexts from --val-bin (0 = none)")
    ap.add_argument("--val-bin", default="data/val.bin")
    ap.add_argument("--repeats", type=int, default=3, help="timed runs per prompt and decoder; median kept")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--amp-dtype", default="fp32", choices=AMP_DTYPES,
                    help="decode under autocast: fp16 (T4) / bf16 / auto; fp32 = no autocast (CPU: always fp32)")
    args = ap.parse_args()

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    torch.backends.cuda.matmul.allow_tf32 = False  # plain fp32 so both decoders take the same greedy path
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = MTPLM(**{k: v for k, v in ck["config"]["model"].items() if k != "block_size"})
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    tok = PreTrainedTokenizerFast.from_pretrained(args.tokenizer)
    ks = [k for k in args.draft_k if 1 <= k <= len(model.mtp)]
    amp = autocast_dtype(args.amp_dtype, device)
    amp_ctx = torch.autocast(device.type, dtype=amp) if amp else contextlib.nullcontext()
    N, pen = args.max_new, args.rep_penalty
    print(f"[bench] {args.ckpt} | MTP depth {len(model.mtp)} | {device} {str(amp or torch.float32)[6:]} | "
          f"{N} new tokens, greedy, "
          f"repetition penalty {pen}, no EOS stop")

    prompts = [(name, tok.encode(text, add_special_tokens=False)) for name, text in PROMPTS.items()]
    if args.real:
        stream = torch.from_file(args.val_bin, size=os.path.getsize(args.val_bin) // 2, dtype=torch.int16).long()
        g = torch.Generator().manual_seed(0)
        for _ in range(args.real):
            L = int(torch.randint(32, 257, (1,), generator=g))
            s = int(torch.randint(0, len(stream) - L, (1,), generator=g))
            ctx = stream[s : s + L].tolist()
            prompts.append(("real:" + kind_of(tok.decode(ctx[-48:])), ctx))

    decoders = {"AR": lambda p: (ar_greedy(model, p, N, pen), None)}
    for k in ks:
        decoders[f"k={k}"] = lambda p, k=k: speculative_greedy(model, p, N, draft_k=k, repetition_penalty=pen)
    warm = torch.tensor([prompts[0][1]], device=device)
    with amp_ctx:
        for fn in decoders.values():
            fn(warm)

    res: dict = {}  # (set, decoder) -> totals
    for set_name, ids in prompts:
        prompt = torch.tensor([ids], device=device)
        ref = None
        for dec, fn in decoders.items():
            times = []
            for _ in range(args.repeats):
                with amp_ctx:
                    (out, st), dt = timed(lambda: fn(prompt), device)
                times.append(dt)
            if ref is None:
                ref = out
            for key in ((set_name, dec), ("real:all", dec)) if set_name.startswith("real:") else ((set_name, dec),):
                r = res.setdefault(key, {"n": 0, "time": 0.0, "acc": 0, "steps": 0, "same": 0, "d4": 0.0})
                r["n"] += 1
                r["time"] += statistics.median(times)
                r["d4"] += distinct4(out[0].tolist())
                r["same"] += torch.equal(out, ref)
                if st is not None:
                    r["acc"] += sum(st["accepted"])
                    r["steps"] += len(st["accepted"])
        if set_name in PROMPTS:
            print(f"  {set_name}: " + repr(tok.decode(ref[0].tolist(), skip_special_tokens=False)[:160]))

    print(f"\n{'set':11} {'decoder':7} | {'n':>2} | distinct-4 | lossless | tokens/fwd | {'tok/s':>6} | speed-up")
    sets = list(dict.fromkeys(s for s, _ in res))
    for set_name in [s for s in sets if s != "real:all"] + ["real:all"] * ("real:all" in sets):
        ar_tps = res[(set_name, "AR")]["n"] * N / res[(set_name, "AR")]["time"]
        for dec in decoders:
            r = res[(set_name, dec)]
            tps = r["n"] * N / r["time"]
            tau = 1 + r["acc"] / r["steps"] if r["steps"] else 1.0
            same = f"{r['same']}/{r['n']}"  # (no nested f-string: Python 3.11 on Kaggle)
            print(f"{set_name:11} {dec:7} | {r['n']:2d} | {r['d4'] / r['n']:10.2f} | {same:>8} | "
                  f"{tau:10.2f} | {tps:6.1f} | {tps / ar_tps:6.2f}x")


if __name__ == "__main__":
    main()
