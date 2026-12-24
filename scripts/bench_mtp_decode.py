"""Wall-clock decoding with one Kaen-MTP checkpoint: plain AR vs MTP self-speculative at each --draft-k.

Both decoders are greedy with the same CTRL-style --rep-penalty (1.0 = pure greedy, which loops on a small
model and inflates acceptance), so the speculative output must equal the AR output token for token.
Prompts: 3 fixed (Thai / English / Python) + --real random contexts (32..256 tokens) from --val-bin,
grouped by a rough script / code heuristic. Reports per prompt set: lossless (prompts whose speculative output
equals AR, of n: all in fp32; under --amp-dtype fp16 a near-tie may flip a token), tokens committed per main
forward (accepted drafts + 1; AR = 1), tok/s (batch 1, KV cache, median of --repeats) and distinct-4 (unique /
total 4-grams of the output: near 1 = not looping), and drafts per verify forward (< k with dynamic depth).

Speculative variants: --draft-vocab K drafts from the K most frequent tokens of --train-bin only (FR-Spec style;
verification keeps the full vocabulary); --stop sets dynamic draft depth (stop drafting after a draft whose top-1
prob or top-1 - top-2 logit margin is below the rule). Every combination of --draft-k x --draft-vocab x --stop runs.

--engine: eager (ar_greedy / speculative_greedy), static (StaticDecoder: static KV, fixed shapes, run eagerly) and
graph (the same steps replayed as CUDA graphs). Each engine's speculative decoders are compared with that engine's
own AR (lossless column, speed-up), so the speed-up is never one engine's spec against another engine's AR.

    python scripts/bench_mtp_decode.py --ckpt checkpoints/mtp_mini_1500/ckpt.pt --draft-k 1 2 3 [--amp-dtype fp16]
    python scripts/bench_mtp_decode.py --ckpt ... --draft-k 2 --draft-vocab 0 8192 --stop none margin:2 prob:0.4
    python scripts/bench_mtp_decode.py --ckpt ... --engine eager graph --amp-dtype fp16 --draft-k 2 --draft-vocab 0 8192
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import statistics
import sys
import time

import torch
from transformers import PreTrainedTokenizerFast

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kaen.models.mtp import MTPLM, ar_greedy, speculative_greedy  # noqa: E402
from kaen.models.mtp_graph import StaticDecoder  # noqa: E402
from kaen.utils.amp import AMP_DTYPES, autocast_dtype  # noqa: E402
from kaen.utils.shortlist import frequency_shortlist, token_counts  # noqa: E402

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


def parse_stop(rule: str) -> dict:
    """'none' | 'prob:P' | 'margin:M' | 'prob:P,margin:M' -> speculative_greedy keyword arguments."""
    names = {"prob": "min_draft_prob", "margin": "min_draft_margin"}
    return {} if rule == "none" else {names[k]: float(v) for k, v in (part.split(":") for part in rule.split(","))}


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
    ap.add_argument("--prompts", type=int, default=0, help="use only the first N prompts (0 = all; smoke checks)")
    ap.add_argument("--val-bin", default="data/val.bin")
    ap.add_argument("--repeats", type=int, default=3, help="timed runs per prompt and decoder; median kept")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--amp-dtype", default="fp32", choices=AMP_DTYPES,
                    help="decode under autocast: fp16 (T4) / bf16 / auto; fp32 = no autocast (CPU: always fp32)")
    ap.add_argument("--draft-vocab", type=int, nargs="+", default=[0],
                    help="draft shortlist sizes K: the K most frequent tokens of --train-bin (0 = full vocabulary)")
    ap.add_argument("--train-bin", default="data/train.bin", help="token counts for --draft-vocab (never val)")
    ap.add_argument("--stop", nargs="+", default=["none"],
                    help="dynamic draft depth: none | prob:P | margin:M | prob:P,margin:M (k >= 2 only)")
    ap.add_argument("--engine", nargs="+", default=["eager"], choices=["eager", "static", "graph"],
                    help="eager decoders, StaticDecoder run eagerly (static) or as CUDA graphs (graph, CUDA only)")
    ap.add_argument("--only", nargs="+", default=[],
                    help="keep only these speculative decoders (table names, e.g. 'graph k=2 v8192'); ARs always run")
    ap.add_argument("--json", default="", help="also write every table row (and its decoder settings) here")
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
    prompts = prompts[: args.prompts or None]

    counts = token_counts(args.train_bin, model.lm_head.out_features) if any(args.draft_vocab) else None
    lists = {K: frequency_shortlist(counts, K).to(device) for K in args.draft_vocab if K}
    if lists:
        print("[draft vocab] " + " | ".join(f"top {K}: {counts[ids.cpu()].sum() / counts.sum():.1%} of train tokens"
                                            for K, ids in lists.items()))
    engines = [e for e in args.engine if e != "graph" or device.type == "cuda"]
    if engines != args.engine:
        print("[engine] graph skipped: CUDA graphs need a CUDA device")
    # name -> {"ar": name of its engine's AR, "fn", settings}; each engine's AR comes before its speculative decoders
    S = max(len(ids) for _, ids in prompts) + N + 2 * len(model.mtp) + 1  # static KV length: no unused slots read
    decoders = {}
    for e in engines:
        pre = "" if e == "eager" else e + " "
        ar, static = pre + "AR", dict(dtype=amp, cuda_graph=e == "graph", max_len=S)
        sd = None if e == "eager" else StaticDecoder(model, N, repetition_penalty=pen, **static)
        decoders[ar] = dict(ar=ar, engine=e, k=0, vocab=0, stop="none",
                            fn=(lambda p: (ar_greedy(model, p, N, pen), None)) if sd is None else
                               (lambda p, sd=sd: (sd(p), None)))
        for k in ks:
            for K in args.draft_vocab:
                for rule in args.stop if k > 1 else ["none"]:
                    name = pre + f"k={k}" + (f" v{K}" if K else "") + ("" if rule == "none" else f" {rule}")
                    if args.only and name not in args.only:
                        continue
                    kw = dict(draft_k=k, repetition_penalty=pen, draft_vocab=lists.get(K), **parse_stop(rule))
                    fn = ((lambda p, kw=kw: speculative_greedy(model, p, N, **kw)) if e == "eager" else
                          (lambda p, sd=StaticDecoder(model, N, speculative=True, **static, **kw): sd(p)))
                    decoders[name] = dict(ar=ar, engine=e, k=k, vocab=K, stop=rule, fn=fn)
    warm = torch.tensor([prompts[0][1]], device=device)
    with amp_ctx:  # also builds the static decoders' buffers and captures their graphs
        for d in decoders.values():
            d["fn"](warm)

    res: dict = {}  # (set, decoder) -> totals
    for set_name, ids in prompts:
        prompt = torch.tensor([ids], device=device)
        refs = {}
        for dec, d in decoders.items():
            times = []
            for _ in range(args.repeats):
                with amp_ctx:
                    (out, st), dt = timed(lambda: d["fn"](prompt), device)
                times.append(dt)
            refs.setdefault(d["ar"], out)  # this engine's AR output
            for key in ((set_name, dec), ("real:all", dec)) if set_name.startswith("real:") else ((set_name, dec),):
                r = res.setdefault(key, {"n": 0, "time": 0.0, "acc": 0, "steps": 0, "drafted": 0, "early": 0,
                                         "same": 0, "d4": 0.0})
                r["n"] += 1
                r["time"] += statistics.median(times)
                r["d4"] += distinct4(out[0].tolist())
                r["same"] += torch.equal(out, refs[d["ar"]])
                if st is not None:
                    r["acc"] += sum(st["accepted"])
                    r["steps"] += len(st["accepted"])
                    r["drafted"] += sum(st["drafted"])
                    r["early"] += sum(j < d["k"] for j in st["drafted"])  # verify steps cut short by --stop
        if set_name in PROMPTS:
            print(f"  {set_name}: " + repr(tok.decode(refs[next(iter(decoders))][0].tolist(),
                                                      skip_special_tokens=False)[:160]))

    w = max(map(len, decoders))
    print(f"\n{'set':11} {'decoder':{w}} | {'n':>2} | distinct-4 | lossless | tokens/fwd | drafts/fwd | early stop | "
          f"{'tok/s':>6} | speed-up")
    sets = list(dict.fromkeys(s for s, _ in res))
    rows = []
    for set_name in [s for s in sets if s != "real:all"] + ["real:all"] * ("real:all" in sets):
        for dec, d in decoders.items():
            a, r = res[(set_name, d["ar"])], res[(set_name, dec)]
            tps, ar_tps = r["n"] * N / r["time"], a["n"] * N / a["time"]
            tau = 1 + r["acc"] / r["steps"] if r["steps"] else 1.0
            dpf = r["drafted"] / r["steps"] if r["steps"] else 0.0
            early = r["early"] / r["steps"] if r["steps"] and d["stop"] != "none" else None
            same = f"{r['same']}/{r['n']}"  # (no nested f-string: Python 3.11 on Kaggle)
            early_s = "-" if early is None else f"{early:.1%}"
            print(f"{set_name:11} {dec:{w}} | {r['n']:2d} | {r['d4'] / r['n']:10.2f} | {same:>8} | "
                  f"{tau:10.2f} | {dpf:10.2f} | {early_s:>10} | {tps:6.1f} | {tps / ar_tps:6.2f}x")
            rows.append({"set": set_name, "decoder": dec, **{k: d[k] for k in ("engine", "k", "vocab", "stop")},
                         "n": r["n"], "same": r["same"], "distinct4": r["d4"] / r["n"], "tok_fwd": tau,
                         "drafts_fwd": dpf, "early_stop": early, "tok_s": tps, "speedup": tps / ar_tps})
    if len(engines) > 1:
        last = [s for s in sets if s != "real:all"][-1] if "real:all" not in sets else "real:all"
        tps = {e: res[(last, ("" if e == "eager" else e + " ") + "AR")] for e in engines}
        tps = {e: r["n"] * N / r["time"] for e, r in tps.items()}
        base = tps[engines[0]]
        print(f"\n{last} AR tok/s by engine: " + " | ".join(f"{e} {v:.1f} ({v / base:.2f}x)" for e, v in tps.items()))
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"ckpt": args.ckpt, "amp": str(amp or torch.float32)[6:], "max_new": N, "rep_penalty": pen,
                       "engines": engines, "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
