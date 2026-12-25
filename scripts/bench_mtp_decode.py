"""Wall-clock decoding with one Kaen-MTP checkpoint: plain AR vs MTP self-speculative at each --draft-k.

Both decoders are greedy with the same CTRL-style --rep-penalty (1.0 = pure greedy, which loops on a small
model and inflates acceptance), so the speculative output must equal the AR output token for token.
Prompts: 3 fixed (Thai / English / Python) + --real random contexts (32..256 tokens) from --val-bin,
grouped by a rough script / code heuristic. Reports per prompt set: lossless (prompts whose speculative output
equals AR, of n: all in fp32; under --amp-dtype fp16 a near-tie may flip a token), tokens committed per main
forward (accepted drafts + 1; AR = 1), tok/s (batch 1, KV cache, median of --repeats) and distinct-4 (unique /
total 4-grams of the output: near 1 = not looping).

Speculative variants: --draft-vocab K drafts from the K most frequent tokens of --train-bin only (FR-Spec style;
verification keeps the full vocabulary). Every combination of --draft-k x --draft-vocab runs.

--engine: eager (ar_greedy / speculative_greedy), static (StaticDecoder: static KV, fixed shapes, run eagerly) and
graph (the same steps replayed as CUDA graphs). Each engine's speculative decoders are compared with that engine's
own AR (lossless column, speed-up), so the speed-up is never one engine's spec against another engine's AR.

    python scripts/bench_mtp_decode.py --ckpt checkpoints/mtp_mini_1500/ckpt.pt --draft-k 1 2 3 [--amp-dtype fp16]
    python scripts/bench_mtp_decode.py --ckpt ... --engine eager graph --amp-dtype fp16 --draft-k 2 --draft-vocab 0 8192

--profile-step (instead of the table): microseconds per piece of one StaticDecoder step (AR step; begin, window(j),
draft(j), verify of each --draft-k) and of the trunk at T = 1..3 tokens split into its parts (matmuls, attention,
the GQA reshape copies, RMSNorm, RoPE, the rest), each piece in its own CUDA graph; then where each k's extra time
over the AR step goes. About a minute on a T4.

    python scripts/bench_mtp_decode.py --ckpt ... --amp-dtype fp16 --draft-k 1 2 --draft-vocab 8192 --profile-step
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
import torch.nn.functional as F
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kaen.models.mtp import MTPLM, _pick, ar_greedy, speculative_greedy  # noqa: E402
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


def distinct4(ids: list[int]) -> float:
    grams = [tuple(ids[i : i + 4]) for i in range(len(ids) - 3)]
    return len(set(grams)) / max(len(grams), 1)


@torch.no_grad()
def profile_step(model: MTPLM, N: int, ks: list[int], draft_ids: torch.Tensor | None, pen: float,
                 amp: torch.dtype | None, prompt: torch.Tensor, S: int, reps: int = 30, inner: int = 10) -> dict:
    """--profile-step: microseconds per call of each piece of a StaticDecoder step and of the trunk's parts at
    T = 1..3 tokens. Each piece is timed alone: on CUDA `inner` calls captured in one CUDA graph and replayed `reps`
    times between CUDA events (the GPU never waits for the host); on CPU eagerly (a smoke check only). The
    decoder's n / o / s are reset after every call, so every call sees the same state; the reset is subtracted."""
    dev = prompt.device

    def us(fn) -> float:
        if dev.type != "cuda":
            fn()
            t = time.perf_counter()
            for _ in range(reps * inner):
                fn()
            return (time.perf_counter() - t) * 1e6 / (reps * inner)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):  # warm-up off the capture, as StaticDecoder._build
            fn()
        torch.cuda.current_stream().wait_stream(side)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(inner):
                fn()
        g.replay()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(reps):
            g.replay()
        e1.record()
        torch.cuda.synchronize()
        return e0.elapsed_time(e1) * 1e3 / (reps * inner)

    with torch.autocast(dev.type, enabled=False):  # StaticDecoder's precision is explicit
        static = dict(repetition_penalty=pen, dtype=amp, cuda_graph=False, max_len=S)
        decs = {"AR": StaticDecoder(model, N, **static)}
        decs.update({f"k={k}": StaticDecoder(model, N, speculative=True, draft_k=k, draft_vocab=draft_ids, **static)
                     for k in ks})
        step, reset_us = {}, {}  # piece -> {decoder: us}
        for col, dec in decs.items():
            dec._prefill(prompt)
            saved = [(t, t.clone()) for t in (dec.n, dec.o, dec.s)]
            reset = lambda saved=saved: [t.copy_(v) for t, v in saved]  # noqa: E731
            reset_us[col] = us(reset)
            fns = dec._segments()["ar" if col == "AR" else "step"]
            names = ["AR step"] if col == "AR" else \
                ["begin", *[f"{p}({j})" for j in range(1, dec.D + 1) for p in ("window", "draft")], "verify"]
            pieces = dict(zip(names, ([f] for f in fns)))
            if col != "AR":
                pieces["step (one graph)"] = fns
            for name, fs in pieces.items():
                step.setdefault(name, {})[col] = us(lambda fs=fs, reset=reset: ([f() for f in fs], reset())) - reset_us[col]
            if col != "AR":
                step.setdefault("sum of pieces", {})[col] = sum(step[n][col] for n in names)

        # the trunk at T tokens (verify of draft_k = T - 1), and its parts on tensors laid out as _block makes them
        ar, L = decs["AR"], model.layers
        a0, cd, V = L[0].attn, ar.cd, ar.V
        H, Hkv, Dh = a0.n_heads, a0.n_kv_heads, a0.head_dim
        G, C, hid = H // Hkv, H * Dh, L[0].mlp.w_gate.out_features
        qk = a0.q_norm is not None
        gen = torch.Generator().manual_seed(0)
        rnd = lambda *shape, dtype: torch.randn(*shape, generator=gen).to(dev, dtype)  # noqa: E731
        rms_w = [(b.norm1.weight, b.norm2.weight, *((b.attn.q_norm.weight.to(cd), b.attn.k_norm.weight.to(cd)) if qk
                                                     else ())) for b in L]
        trunk = {}
        for T in (1, 2, 3):
            pos = ar.n + 1 + torch.arange(T, device=dev)
            ids = torch.randint(1, V, (T,), generator=gen).to(dev)
            x, xc, hc, h = rnd(1, T, C, dtype=ar.hdt), rnd(1, T, C, dtype=cd), rnd(1, T, hid, dtype=cd), rnd(1, T, C, dtype=ar.hdt)
            q, k, _ = F.linear(xc, ar.lin_w[a0.qkv]).split([H * Dh, Hkv * Dh, Hkv * Dh], -1)
            q, k = q.view(1, T, H, Dh).transpose(1, 2), k.view(1, T, Hkv, Dh).transpose(1, 2)
            qn, kn = (a0.q_norm(q), a0.k_norm(k)) if qk else (q, k)
            qc = a0.rope.rotate(qn, pos).to(cd)
            qa, mask = qc.reshape(1, Hkv, G * T, Dh), ar._mask(pos)
            y = F.scaled_dot_product_attention(qa, *ar.kv[0], attn_mask=mask.repeat(G, 1))
            gqa = lambda qc=qc, y=y, T=T: (qc.reshape(1, Hkv, G * T, Dh),  # noqa: E731  (_block's two reshapes)
                                           y.reshape(1, Hkv, G, T, Dh).reshape(1, H, T, Dh).transpose(1, 2).reshape(1, T, C))
            copies = sum(o.data_ptr() not in (qc.data_ptr(), y.data_ptr()) for o in gqa())  # 0 = both views
            seen = torch.zeros(T, V, dtype=torch.bool, device=dev)
            eps = L[0].norm1.eps
            parts = {
                "trunk (all blocks)": lambda: ar._trunk(ids, pos),
                "matmuls": lambda: [F.linear(i, ar.lin_w[m]) for b in L for m, i in (
                    (b.attn.qkv, xc), (b.attn.out, xc), (b.mlp.w_gate, xc), (b.mlp.w_up, xc), (b.mlp.w_down, hc))],
                "attention (mask repeat + SDPA)": lambda: [
                    F.scaled_dot_product_attention(qa, *kv, attn_mask=mask.repeat(G, 1)) for kv in ar.kv],
                "GQA reshape copies": (lambda: [gqa() for _ in L]) if copies else None,
                "RMSNorm": lambda: [(b.norm1(x), b.norm2(x), *((b.attn.q_norm(q), b.attn.k_norm(k)) if qk else ()))
                                    for b in L],
                "RoPE": lambda: [(b.attn.rope.rotate(qn, pos), b.attn.rope.rotate(kn, pos)) for b in L],
            }
            col = f"T={T}"
            for name, fn in parts.items():
                trunk.setdefault(name, {})[col] = us(fn) if fn else 0.0
            trunk.setdefault("other (casts, residual, SwiGLU, KV writes)", {})[col] = \
                trunk["trunk (all blocks)"][col] - sum(trunk[n][col] for n in list(parts)[1:])
            trunk.setdefault("lm_head + penalty + argmax", {})[col] = us(lambda: _pick(ar._main_logits(h)[0], seen, pen))
            trunk.setdefault("RMSNorm as F.rms_norm (fused?)", {})[col] = us(lambda: [
                (F.rms_norm(x, (C,), w[0], eps), F.rms_norm(x, (C,), w[1], eps),
                 *((F.rms_norm(q, (Dh,), w[2], eps), F.rms_norm(k, (Dh,), w[3], eps)) if qk else ())) for w in rms_w])
    return {"timer": "CUDA graphs" if dev.type == "cuda" else "eager (CPU: smoke only)", "dtype": str(ar.cd)[6:],
            "reps": reps, "inner": inner, "S": S, "reset_us": reset_us, "step": step, "trunk": trunk}


def print_profile(p: dict, ks: list[int]) -> None:
    cols, Ts = ["AR", *(f"k={k}" for k in ks)], ["T=1", "T=2", "T=3"]
    st, tr = p["step"], p["trunk"]
    print(f"\n[profile] {p['dtype']} {p['timer']}: us per call, each piece timed alone ({p['inner']} calls per graph x "
          f"{p['reps']} replays), n / o / s reset after each call ({p['reset_us']['AR']:.1f} us, subtracted) | "
          f"static KV {p['S']} slots")
    order = ["AR step", "begin", *[f"{w}({j})" for j in range(1, max(ks, default=0) + 1) for w in ("window", "draft")],
             "verify", "step (one graph)", "sum of pieces"]
    print(f"{'step piece':20} | " + " | ".join(f"{c:>8}" for c in cols))
    for name in [n for n in order if n in st]:
        print(f"{name:20} | " + " | ".join(f"{st[name][c]:8.1f}" if c in st[name] else f"{'-':>8}" for c in cols))
    print(f"\n{'trunk part':42} | " + " | ".join(f"{c:>8}" for c in Ts))
    for name, d in tr.items():
        print(f"{name:42} | " + " | ".join(f"{d[c]:8.1f}" for c in Ts))
    ar = st["AR step"]["AR"]
    for k in ks:
        c, T = f"k={k}", f"T={k + 1}"
        dt = {n: tr[n][T] - tr[n]["T=1"] for n in tr}
        verify = st["verify"][c] - ar
        print(f"\n{c}: step - AR step = {st['step (one graph)'][c] - ar:+.0f} us ({st['step (one graph)'][c] / ar:.2f}x) = "
              f"windows {sum(st[f'window({j})'][c] for j in range(1, k + 1)):.0f} + drafts "
              f"{sum(st[f'draft({j})'][c] for j in range(1, k + 1)):.0f} + begin {st['begin'][c]:.0f} + verify - AR step "
              f"{verify:+.0f}\n  verify - AR step = trunk {T} - T=1 {dt['trunk (all blocks)']:+.0f} (GQA copies "
              f"{dt['GQA reshape copies']:+.0f}, matmuls {dt['matmuls']:+.0f}, attention "
              f"{dt['attention (mask repeat + SDPA)']:+.0f}, RMSNorm {dt['RMSNorm']:+.0f}, RoPE {dt['RoPE']:+.0f}, other "
              f"{dt['other (casts, residual, SwiGLU, KV writes)']:+.0f}) + lm_head / pick {dt['lm_head + penalty + argmax']:+.0f} "
              f"+ bookkeeping {verify - dt['trunk (all blocks)'] - dt['lm_head + penalty + argmax']:+.0f}")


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
    ap.add_argument("--engine", nargs="+", default=["eager"], choices=["eager", "static", "graph"],
                    help="eager decoders, StaticDecoder run eagerly (static) or as CUDA graphs (graph, CUDA only)")
    ap.add_argument("--only", nargs="+", default=[],
                    help="keep only these speculative decoders (table names, e.g. 'graph k=2 v8192'); ARs always run")
    ap.add_argument("--json", default="", help="also write every table row (and its decoder settings) here")
    ap.add_argument("--profile-step", action="store_true",
                    help="instead of the table: us per piece of one decode step and of the trunk at T = 1..3 (CUDA "
                         "graphs); uses --draft-k, the last --draft-vocab, --amp-dtype, --rep-penalty")
    args = ap.parse_args()

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    torch.backends.cuda.matmul.allow_tf32 = False  # plain fp32 so both decoders take the same greedy path
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = MTPLM(**ck["config"]["model"])
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    tok = Tokenizer.from_file(os.path.join(args.tokenizer, "tokenizer.json"))
    ks = [k for k in args.draft_k if 1 <= k <= len(model.mtp)]
    amp = autocast_dtype(args.amp_dtype, device)
    amp_ctx = torch.autocast(device.type, dtype=amp) if amp else contextlib.nullcontext()
    N, pen = args.max_new, args.rep_penalty
    print(f"[bench] {args.ckpt} | MTP depth {len(model.mtp)} | {device} {str(amp or torch.float32)[6:]} | "
          f"{N} new tokens, greedy, "
          f"repetition penalty {pen}, no EOS stop")

    prompts = [(name, tok.encode(text, add_special_tokens=False).ids) for name, text in PROMPTS.items()]
    if args.real:
        stream = torch.from_file(args.val_bin, size=os.path.getsize(args.val_bin) // 2, dtype=torch.int16).long()
        g = torch.Generator().manual_seed(0)
        for _ in range(args.real):
            L = int(torch.randint(32, 257, (1,), generator=g))
            s = int(torch.randint(0, len(stream) - L, (1,), generator=g))
            ctx = stream[s : s + L].tolist()
            prompts.append(("real:" + kind_of(tok.decode(ctx[-48:], skip_special_tokens=False)), ctx))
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
    if args.profile_step:
        K = args.draft_vocab[-1]
        prof = profile_step(model, N, ks, lists.get(K), pen, amp, torch.tensor([prompts[0][1]], device=device), S)
        print_profile(prof, ks)
        if args.json:
            with open(args.json, "w") as f:
                json.dump({"ckpt": args.ckpt, "amp": str(amp or torch.float32)[6:], "rep_penalty": pen,
                           "draft_vocab": K, "profile": prof}, f, indent=1)
        return
    decoders = {}
    for e in engines:
        pre = "" if e == "eager" else e + " "
        ar, static = pre + "AR", dict(dtype=amp, cuda_graph=e == "graph", max_len=S)
        sd = None if e == "eager" else StaticDecoder(model, N, repetition_penalty=pen, **static)
        decoders[ar] = dict(ar=ar, engine=e, k=0, vocab=0,
                            fn=(lambda p: (ar_greedy(model, p, N, pen), None)) if sd is None else
                               (lambda p, sd=sd: (sd(p), None)))
        for k in ks:
            for K in args.draft_vocab:
                name = pre + f"k={k}" + (f" v{K}" if K else "")
                if args.only and name not in args.only:
                    continue
                kw = dict(draft_k=k, repetition_penalty=pen, draft_vocab=lists.get(K))
                fn = ((lambda p, kw=kw: speculative_greedy(model, p, N, **kw)) if e == "eager" else
                      (lambda p, sd=StaticDecoder(model, N, speculative=True, **static, **kw): sd(p)))
                decoders[name] = dict(ar=ar, engine=e, k=k, vocab=K, fn=fn)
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
                r = res.setdefault(key, {"n": 0, "time": 0.0, "acc": 0, "steps": 0, "same": 0, "d4": 0.0})
                r["n"] += 1
                r["time"] += statistics.median(times)
                r["d4"] += distinct4(out[0].tolist())
                r["same"] += torch.equal(out, refs[d["ar"]])
                if st is not None:
                    r["acc"] += sum(st["accepted"])
                    r["steps"] += len(st["accepted"])
        if set_name in PROMPTS:
            print(f"  {set_name}: " + repr(tok.decode(refs[next(iter(decoders))][0].tolist(),
                                                      skip_special_tokens=False)[:160]))

    w = max(map(len, decoders))
    print(f"\n{'set':11} {'decoder':{w}} | {'n':>2} | distinct-4 | lossless | tokens/fwd | {'tok/s':>6} | speed-up")
    sets = list(dict.fromkeys(s for s, _ in res))
    rows = []
    for set_name in [s for s in sets if s != "real:all"] + ["real:all"] * ("real:all" in sets):
        for dec, d in decoders.items():
            a, r = res[(set_name, d["ar"])], res[(set_name, dec)]
            tps, ar_tps = r["n"] * N / r["time"], a["n"] * N / a["time"]
            tau = 1 + r["acc"] / r["steps"] if r["steps"] else 1.0
            same = f"{r['same']}/{r['n']}"  # (no nested f-string: Python 3.11 on Kaggle)
            print(f"{set_name:11} {dec:{w}} | {r['n']:2d} | {r['d4'] / r['n']:10.2f} | {same:>8} | "
                  f"{tau:10.2f} | {tps:6.1f} | {tps / ar_tps:6.2f}x")
            rows.append({"set": set_name, "decoder": dec, **{k: d[k] for k in ("engine", "k", "vocab")},
                         "n": r["n"], "same": r["same"], "distinct4": r["d4"] / r["n"], "tok_fwd": tau,
                         "tok_s": tps, "speedup": tps / ar_tps})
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
