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
q cast + GQA layout copies, RMSNorm, RoPE, the rest; plus the code before and forced SDPA backends), each piece in
its own CUDA graph; where each k's extra time over the AR step goes; then end to end over the prompts, the eager
prefill and the step loop timed apart (loop time per step vs the step alone). About two minutes on a T4.

    python scripts/bench_mtp_decode.py --ckpt ... --amp-dtype fp16 --draft-k 1 2 --draft-vocab 8192 --profile-step

--tree-probe (instead of the table): how often main's greedy token is each MTP head's #1 or #2 draft, and the
tokens per main forward of draft trees that also try the #2s, simulated on each context's own greedy decode
(see tree_probe), per prompt set. The k=2 chain is also decoded, as a check on the simulation.

    python scripts/bench_mtp_decode.py --ckpt ... --amp-dtype fp16 --draft-vocab 8192 --real 40 --tree-probe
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
from torch.nn.attention import SDPBackend, sdpa_kernel  # noqa: E402

PROMPTS = {
    "thai": "กรุงเทพมหานครเป็นเมืองหลวงของประเทศไทย และ",
    "english": "The history of the Roman Empire begins with",
    "python": "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
}


# --profile-step trunk parts that add up to the trunk ("other" = the rest), then the head
PARTS = ["trunk (all blocks)", "per-forward RoPE cos / sin + bias", "matmuls", "attention (SDPA, shared bias)",
         "q cast + GQA fold / unfold", "RMSNorm (F.rms_norm)", "RoPE", "other (casts, residual, SwiGLU, KV writes)",
         "lm_head + penalty + argmax"]


def bmm_attention(qa: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """--profile-step's matmul attention on StaticDecoder's GQA fold: qa [1, H_kv, T*G, Dh] (rows t*G+g), the
    static k / v [1, H_kv, S, Dh] as they are (no expand, no copy: q k^T reads k transposed), bias [T*G, S] shared
    by the kv heads. Scores and softmax in bias's dtype (fp32 = SDPA's kernels' precision), then the probabilities
    cast to v's dtype for p v. CUDA: copy bias, q k^T, softmax, (cast,) p v = 4-5 kernels vs SDPA's one."""
    kw = {"out_dtype": bias.dtype} if bias.dtype != qa.dtype else {}  # CPU has no baddbmm out_dtype
    s = torch.baddbmm(bias, qa.flatten(0, 1), k.flatten(0, 1).transpose(1, 2), alpha=qa.shape[-1] ** -0.5, **kw)
    return torch.bmm(torch.softmax(s, -1).to(v.dtype), v.flatten(0, 1)).view(qa.shape)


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
                 amp: torch.dtype | None, prompts: list[torch.Tensor], S: int, reps: int = 30, inner: int = 10) -> dict:
    """--profile-step: microseconds per call of each piece of a StaticDecoder step and of the trunk's parts at
    T = 1..max(ks) + 1 tokens (at least 3), plus alternatives to them (the matmul attention also against fp64). Each piece is timed alone: on CUDA `inner` calls captured in one CUDA graph and replayed `reps`
    times between CUDA events (the GPU never waits for the host); on CPU eagerly (a smoke check only). The
    decoder's n / o / s are reset after every call, so every call sees the same state; the reset is subtracted.
    On CUDA the AR step, timed first, is timed once more after ~1 s of AR steps: "AR step (cold)" is the first
    timing (the GPU may still be at idle clocks), every other number comes after the warm-up.
    Then end to end over `prompts` (the first one sets the state above): the eager prefill and the step loop apart."""
    prompt = prompts[0]
    dev = prompt.device

    def us(fn, reps: int = reps) -> float:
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
            fns = dec._segments()["ar" if col == "AR" else "step"]
            if col == "AR" and dev.type == "cuda":  # the first timing: then ~1 s of AR steps before all the others
                run = lambda fs=fns, reset=reset: ([f() for f in fs], reset())  # noqa: E731
                cold = us(run) - us(reset)
                step["AR step (cold)"] = {"AR": cold}
                us(run, max(reps, round(1e6 / (max(cold, 1.0) * inner))))
            reset_us[col] = us(reset)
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
        qkn = a0.q_norm is not None
        gen = torch.Generator().manual_seed(0)
        rnd = lambda *shape, dtype: torch.randn(*shape, generator=gen).to(dev, dtype)  # noqa: E731
        trunk, alt, err = {}, {}, {}
        for T in range(1, max([2, *ks]) + 2):
            pos = ar.n + 1 + torch.arange(T, device=dev)
            ids = torch.randint(1, V, (T,), generator=gen).to(dev)
            x, xc, hc, h = rnd(1, T, C, dtype=ar.hdt), rnd(1, T, C, dtype=cd), rnd(1, T, hid, dtype=cd), rnd(1, T, C, dtype=ar.hdt)
            cos, sin, bias = ar._ctx(pos)
            qkv = F.linear(xc, ar.lin_w[a0.qkv]).view(1, T, H + 2 * Hkv, Dh)
            qkn_t = ar._qk_norm(a0, qkv) if qkn else qkv
            q = ar._rope(qkn_t, cos, sin)[:, :, :H]
            qa = ar._fold_q(q)
            y = F.scaled_dot_product_attention(qa, *ar.kv[0], attn_mask=bias)
            layout = lambda q=q, y=y, T=T: (ar._fold_q(q), ar._unfold_y(y, T))  # noqa: E731
            copies = sum(o.data_ptr() not in (q.data_ptr(), y.data_ptr()) for o in layout())  # 0 = both views
            seen = torch.zeros(T, V, dtype=torch.bool, device=dev)
            parts = {
                "trunk (all blocks)": lambda: ar._trunk(ids, pos),
                "per-forward RoPE cos / sin + bias": lambda: ar._ctx(pos),
                "matmuls": lambda: [F.linear(i, w) for b in L for w, i in (
                    (ar.lin_w[b.attn.qkv], xc), (ar.lin_w[b.attn.out], xc), (ar.gate_up[b], xc), (ar.lin_w[b.mlp.w_down], hc))],
                "attention (SDPA, shared bias)": lambda: [
                    F.scaled_dot_product_attention(qa, *kv, attn_mask=bias) for kv in ar.kv],
                "q cast + GQA fold / unfold": (lambda: [layout() for _ in L]) if copies else None,
                "RMSNorm (F.rms_norm)": lambda: [(b.norm1(x), b.norm2(x),
                                                  *((ar._qk_norm(b.attn, qkv),) if qkn else ())) for b in L],
                "RoPE": lambda: [ar._rope(qkn_t, cos, sin) for _ in L],
            }
            col = f"T={T}"
            for name, fn in parts.items():
                trunk.setdefault(name, {})[col] = us(fn) if fn else 0.0
            trunk.setdefault(PARTS[-2], {})[col] = trunk["trunk (all blocks)"][col] - sum(trunk[n][col] for n in list(parts)[1:])
            trunk.setdefault(PARTS[-1], {})[col] = us(lambda: _pick(ar._main_logits(h)[0], seen, pen))

            # not in the sum: the code before (a bool mask repeated, RoPE per block) and forced backends
            mask = torch.arange(ar.S, device=dev)[None] <= pos[:, None]
            qh, kh = qkv[:, :, :H].transpose(1, 2), qkv[:, :, H : H + Hkv].transpose(1, 2)
            qhn, khn = (a0.q_norm(qh), a0.k_norm(kh)) if qkn else (qh, kh)  # what the old RoPE got

            def backend(b, qa=qa, bias=bias):
                def fn():
                    with sdpa_kernel(b):
                        return [F.scaled_dot_product_attention(qa, *kv, attn_mask=bias) for kv in ar.kv]
                return fn
            # the matmul attention with fp32 scores (SDPA's precision) and, in fp16, with fp16 ones (one kernel less);
            # its bias in the scores' dtype once per forward, as the decoder's shared bias
            scores = {f"baddbmm + softmax + bmm, {str(d)[6:]} scores": bias.to(d) for d in dict.fromkeys((torch.float32, cd))}
            alts = {
                "SDPA, bool mask repeated per block (before)": lambda: [
                    F.scaled_dot_product_attention(qa, *kv, attn_mask=mask.repeat_interleave(G, 0)) for kv in ar.kv],
                "SDPA forced mem-efficient": backend(SDPBackend.EFFICIENT_ATTENTION),
                "SDPA forced math": backend(SDPBackend.MATH),
                **{n: (lambda b=b, qa=qa: [bmm_attention(qa, *kv, b) for kv in ar.kv]) for n, b in scores.items()},
                "RoPE per block (before)": lambda: [(b.attn.rope.rotate(qhn, pos), b.attn.rope.rotate(khn, pos)) for b in L],
            }
            for name, fn in alts.items():
                try:
                    alt.setdefault(name, {})[col] = us(fn)
                except RuntimeError:  # a backend this device / dtype doesn't have
                    alt.setdefault(name, {})[col] = None
            k0, v0 = (t.double() for t in ar.kv[0])  # block 0's keys / values (the prompt's, then zeros)
            ref = torch.softmax(qa.double() @ k0.transpose(-1, -2) * Dh ** -0.5 + bias.double(), -1) @ v0
            outs = {"SDPA (as the decoder runs it)": lambda: F.scaled_dot_product_attention(qa, *ar.kv[0], attn_mask=bias),
                    **{n: (lambda b=b, qa=qa: bmm_attention(qa, *ar.kv[0], b)) for n, b in scores.items()}}
            for name, fn in outs.items():
                try:
                    err.setdefault(name, {})[col] = (fn().double() - ref).abs().max().item()
                except RuntimeError:  # as above: no baddbmm out_dtype here
                    err.setdefault(name, {})[col] = None

        # end to end as the bench decodes (graph replays on CUDA): the eager _prefill, then the step loop
        e2e = {}
        for col, kw in [("AR", {}), *((f"k={k}", dict(speculative=True, draft_k=k, draft_vocab=draft_ids)) for k in ks)]:
            dec = StaticDecoder(model, N, repetition_penalty=pen, dtype=amp, max_len=S, **kw)
            dec(prompts[0])  # captures the graphs
            r = e2e[col] = {"prefill_ms": 0.0, "loop_ms": 0.0, "steps": 0.0, "accepted": 0.0}
            for p in prompts:
                r["prefill_ms"] += timed(lambda: dec._prefill(p), dev)[1] * 1e3 / len(prompts)
                out, t = timed(dec._decode, dev)
                r["loop_ms"] += t * 1e3 / len(prompts)
                r["steps"] += (N - 1 if col == "AR" else int(dec.s)) / len(prompts)
                r["accepted"] += (0 if col == "AR" else sum(out[1]["accepted"])) / len(prompts)
    return {"timer": "CUDA graphs" if dev.type == "cuda" else "eager (CPU: smoke only)", "dtype": str(ar.cd)[6:],
            "reps": reps, "inner": inner, "S": S, "reset_us": reset_us, "step": step, "trunk": trunk, "alt": alt,
            "attn_err": err, "N": N, "prompts": len(prompts), "e2e": e2e}


def print_profile(p: dict, ks: list[int]) -> None:
    st, tr = p["step"], p["trunk"]
    cols, Ts = ["AR", *(f"k={k}" for k in ks)], list(tr[PARTS[0]])
    f = lambda v: f"{v:8.1f}" if v is not None else f"{'-':>8}"  # noqa: E731
    print(f"\n[profile] {p['dtype']} {p['timer']}: us per call, each piece timed alone ({p['inner']} calls per graph x "
          f"{p['reps']} replays), n / o / s reset after each call ({p['reset_us']['AR']:.1f} us, subtracted) | "
          f"static KV {p['S']} slots" + (" | AR step (cold): timed first, before ~1 s of warm-up" if "AR step (cold)" in st else ""))
    order = ["AR step", "AR step (cold)", "begin", *[f"{w}({j})" for j in range(1, max(ks, default=0) + 1) for w in ("window", "draft")],
             "verify", "step (one graph)", "sum of pieces"]
    print(f"{'step piece':20} | " + " | ".join(f"{c:>8}" for c in cols))
    for name in [n for n in order if n in st]:
        print(f"{name:20} | " + " | ".join(f(st[name][c]) if c in st[name] else f"{'-':>8}" for c in cols))
    print(f"\n{'trunk part':44} | " + " | ".join(f"{c:>8}" for c in Ts))
    for name in PARTS:
        print(f"{name:44} | " + " | ".join(f(tr[name][c]) for c in Ts))
    print("alternatives (not in the sum above):")
    for name, d in p["alt"].items():
        print(f"  {name:42} | " + " | ".join(f(d[c]) for c in Ts))
    print("attention vs fp64 on block 0's keys / values, max |y - y_fp64|:")
    for name, d in p["attn_err"].items():
        print(f"  {name:42} | " + " | ".join(f"{d[c]:8.1e}" if d[c] is not None else f"{'-':>8}" for c in Ts))
    ar = st["AR step"]["AR"]
    for k in ks:
        c, T = f"k={k}", f"T={k + 1}"
        dt = {n: tr[n][T] - tr[n]["T=1"] for n in tr}
        verify = st["verify"][c] - ar
        print(f"\n{c}: step - AR step = {st['step (one graph)'][c] - ar:+.0f} us ({st['step (one graph)'][c] / ar:.2f}x) = "
              f"windows {sum(st[f'window({j})'][c] for j in range(1, k + 1)):.0f} + drafts "
              f"{sum(st[f'draft({j})'][c] for j in range(1, k + 1)):.0f} + begin {st['begin'][c]:.0f} + verify - AR step "
              f"{verify:+.0f}\n  verify - AR step = trunk {T} - T=1 {dt[PARTS[0]]:+.0f} ("
              + ", ".join(f"{n.split(' (')[0].split(',')[0]} {dt[n]:+.0f}" for n in PARTS[1:-1])
              + f") + lm_head / pick {dt[PARTS[-1]]:+.0f} + bookkeeping {verify - dt[PARTS[0]] - dt[PARTS[-1]]:+.0f}")
    e = p["e2e"]
    print(f"\nend to end, {p['prompts']} prompts x {p['N']} tokens, as the bench decodes (eager prefill, then the step "
          f"loop of graph replays; the host reads o back between batches of steps) | per prompt:")
    print(f"{'decoder':7} | prefill ms | loop ms | steps | loop us/step | alone us/step | tok/fwd | tok/s  | speed-up")
    total = {c: r["prefill_ms"] + r["loop_ms"] for c, r in e.items()}
    for c, r in e.items():
        alone = ar if c == "AR" else st["step (one graph)"][c]
        print(f"{c:7} | {r['prefill_ms']:10.1f} | {r['loop_ms']:7.1f} | {r['steps']:5.1f} | "
              f"{r['loop_ms'] * 1e3 / r['steps']:12.0f} | {alone:13.0f} | {1 + r['accepted'] / r['steps']:7.2f} | "
              f"{p['N'] / total[c] * 1e3:6.1f} | {total['AR'] / total[c]:7.2f}x")
    loop_ar = e["AR"]["loop_ms"] / e["AR"]["steps"]
    for k in ks:
        c, r = f"k={k}", e[f"k={k}"]
        loop = r["loop_ms"] / r["steps"]
        print(f"{c}: loop step = {loop / loop_ar:.2f}x AR's (alone {st['step (one graph)'][c] / ar:.2f}x) | loop - alone "
              f"per step: {c} {loop * 1e3 - st['step (one graph)'][c]:+.0f} us, AR {loop_ar * 1e3 - ar:+.0f} us | prefill "
              f"{r['prefill_ms'] - e['AR']['prefill_ms']:+.1f} ms over AR's ({r['prefill_ms'] / total[c]:.1%} of {c}'s time)")


WALKS = {  # draft tree -> tokens accepted at a step from (rank of main's token in head 1's drafts, in head 2's)
    "k=1": lambda r1, r2: int(r1 == 1),
    "k=1 top-2": lambda r1, r2: int(r1 > 0),  # t_{n+1}, {d1#1, d1#2}
    "k=2": lambda r1, r2: (r1 == 1) * (1 + (r2 == 1)),
    "tree 5": lambda r1, r2: 1 + (r2 > 0) if r1 == 1 else int(r1 == 2),  # t_{n+1}, {d1#1, d1#2}, {d2#1, d2#2} under d1#1
}


@torch.no_grad()
def tree_probe(model: MTPLM, N: int, draft_ids: torch.Tensor | None, pen: float, amp: torch.dtype | None,
               prompts: list[tuple[str, list[int]]], S: int) -> dict:
    """--tree-probe, per prompt set: where main's greedy token falls among each MTP head's two best drafts, and the
    tokens per main forward of each draft tree in WALKS. Per context:

    1. its greedy decode y (StaticDecoder AR, N + 3 tokens), which every lossless decoder reproduces;
    2. one teacher-forced pass over prompt + y: at each step position n (t_{n+1} committed), head 1's two best
       drafts for t_{n+2} and head 2's for t_{n+3} given t_{n+2} = y's (where a kept d1#1 leads), ranked as the
       decoder ranks them: over the draft shortlist, repetition penalty on every token up to the head's input;
    3. each tree's decode walk over those ranks, as the decoder steps: commit accepted + 1 tokens, until N. The #2
       drafts are the same head outputs' second choices, so the trees need no extra MTP work.
    The k=2 chain is also decoded (StaticDecoder): "decoded" checks the simulation (equal in fp32; 16-bit paths
    may differ at near-ties). Rank shares: t+2 over every step position, t+3 where t+2's #1 is right."""
    assert len(model.mtp) >= 2, "--tree-probe needs MTP depth >= 2"
    dev = model.lm_head.weight.device
    V = model.lm_head.out_features
    sl = torch.arange(V, device=dev) if draft_ids is None else draft_ids.to(dev)
    K = len(sl)
    inv = torch.full((V,), K, dtype=torch.long, device=dev).index_copy_(0, sl, torch.arange(K, device=dev))
    w = model.lm_head.weight[sl]
    amp_ctx = torch.autocast(dev.type, dtype=amp) if amp else contextlib.nullcontext()
    ar = StaticDecoder(model, N + 3, repetition_penalty=pen, dtype=amp, max_len=S + 3)
    spec = StaticDecoder(model, N, speculative=True, draft_k=2, draft_vocab=draft_ids, repetition_penalty=pen,
                         dtype=amp, max_len=S)
    sets: dict = {}
    for name, p in prompts:
        prompt = torch.tensor([p], device=dev)
        y = ar(prompt)[0]
        out, st = spec(prompt)
        ids = torch.cat([prompt[0], y])
        L, n = len(ids), torch.arange(len(p) - 1, len(p) - 1 + N, device=dev)  # step positions
        first = torch.full((K + 1,), L, dtype=torch.long, device=dev).scatter_reduce_(
            0, inv[ids], torch.arange(L, device=dev), "amin")[:K]  # where each shortlist token first appears
        with amp_ctx:
            hs = model.mtp_hiddens(model.trunk(ids[None]), ids[None])  # h^k_i reads t_{i+k}
        r = []
        for k in (1, 2):
            with amp_ctx:
                logits = F.linear(model.mtp[k - 1].out_norm(hs[k - 1][0, n]), w).float()  # [N, K]
            if pen != 1.0:  # head k at n has seen t_0 .. t_{n+k}, its input token
                logits = torch.where(first <= (n + k)[:, None], torch.where(logits > 0, logits / pen, logits * pen), logits)
            top, tgt = sl[logits.topk(2, -1).indices], ids[n + k + 1]
            r.append(((top[:, 0] == tgt).long() + 2 * (top[:, 1] == tgt).long()).tolist())  # 1, 2 or 0 (neither)
        r1, r2 = r
        walk = {}
        for t, f in WALKS.items():
            i = steps = acc = 0
            while i < N - 1:  # i + 1 tokens out (the prefill's first one included)
                a = f(r1[i], r2[i])
                steps, acc, i = steps + 1, acc + a, i + a + 1
            walk[t] = (steps, acc)
        for key in (name, "real:all") if name.startswith("real:") else (name,):
            s = sets.setdefault(key, {"n": 0, "pos": 0, "t2": [0, 0], "t3": [0, 0], "walk": {t: [0, 0] for t in WALKS},
                                      "decoded": [0, 0], "same": 0})
            s["n"] += 1
            s["pos"] += N
            for j in (1, 2):
                s["t2"][j - 1] += r1.count(j)
                s["t3"][j - 1] += sum(a == 1 and b == j for a, b in zip(r1, r2))
            for t, (steps, acc) in walk.items():
                s["walk"][t][0] += steps
                s["walk"][t][1] += acc
            s["decoded"][0] += len(st["accepted"])
            s["decoded"][1] += sum(st["accepted"])
            s["same"] += torch.equal(out[0], y[:N])
    order = [k for k in sets if k != "real:all"] + ["real:all"] * ("real:all" in sets)
    res = {}
    for key in order:
        s = sets[key]
        kept1 = max(s["t2"][0], 1)
        res[key] = {"n": s["n"], "positions": s["pos"], "t2_r1": s["t2"][0] / s["pos"], "t2_r2": s["t2"][1] / s["pos"],
                    "t3_r1": s["t3"][0] / kept1, "t3_r2": s["t3"][1] / kept1,
                    "tok_fwd": {t: 1 + acc / steps for t, (steps, acc) in s["walk"].items()},
                    "decoded": 1 + s["decoded"][1] / s["decoded"][0], "same": s["same"]}
    return res


def print_tree_probe(res: dict, N: int, K: int, pen: float, dtype: str) -> None:
    print(f"\n[tree probe] {dtype} | {N} tokens per context | drafts from "
          f"{f'the top {K}' if K else 'the full vocabulary'} | repetition penalty {pen}")
    print("main's greedy token as each head's #1 / #2 draft (t+2: every step position; t+3: where t+2's #1 is right), "
          "and tokens per main forward simulated on each context's decode (tree 5 = t+1, {d1#1, d1#2}, {d2#1, d2#2} "
          "under d1#1; decoded k=2 checks the simulation)")
    print(f"{'set':11} | {'n':>2} | t+2 #1 | t+2 #2 | t+3 #1 | t+3 #2 | " + " | ".join(f"{t:>9}" for t in WALKS)
          + " | tree 5 / k=2 | decoded k=2 | lossless")
    for key, r in res.items():
        tf = r["tok_fwd"]
        print(f"{key:11} | {r['n']:2d} | {r['t2_r1']:6.1%} | {r['t2_r2']:6.1%} | {r['t3_r1']:6.1%} | {r['t3_r2']:6.1%} | "
              + " | ".join(f"{tf[t]:9.2f}" for t in WALKS) + f" | {tf['tree 5'] / tf['k=2'] - 1:+12.1%} | "
              f"{r['decoded']:11.2f} | {r['same']:>4}/{r['n']:<3}")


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
    ap.add_argument("--tree-probe", action="store_true",
                    help="instead of the table: main's greedy token as each MTP head's #1 / #2 draft, and tokens/fwd "
                         "of draft trees simulated on each context's decode; uses the last --draft-vocab, "
                         "--amp-dtype, --rep-penalty")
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
        prof = profile_step(model, N, ks, lists.get(K), pen, amp, [torch.tensor([ids], device=device) for _, ids in prompts], S)
        print_profile(prof, ks)
        if args.json:
            with open(args.json, "w") as f:
                json.dump({"ckpt": args.ckpt, "amp": str(amp or torch.float32)[6:], "rep_penalty": pen,
                           "draft_vocab": K, "profile": prof}, f, indent=1)
        return
    if args.tree_probe:
        K = args.draft_vocab[-1]
        probe = tree_probe(model, N, lists.get(K), pen, amp, prompts, S)
        print_tree_probe(probe, N, K, pen, str(amp or torch.float32)[6:])
        if args.json:
            with open(args.json, "w") as f:
                json.dump({"ckpt": args.ckpt, "amp": str(amp or torch.float32)[6:], "rep_penalty": pen,
                           "draft_vocab": K, "probe": probe}, f, indent=1)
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
