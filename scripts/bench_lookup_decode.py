"""Batch-1 greedy decoding on CUDA, fp16: StaticDecoder's AR vs LookupDecoder (prompt-lookup drafts) on one AR
checkpoint of the trainer, on random contexts of a val.bin. Prints fp32 agreement with AR, then tok/s (median over
the prompts) three ways: eager prefill + graph loop, the loop only, and prefill also as a CUDA graph (one graph per
prompt length, the same for both decoders), plus tokens per verify forward and fp16 agreement with AR.

    python scripts/bench_lookup_decode.py AR_CKPT [VAL_BIN] [N_PROMPTS] [PROMPT_LEN] [NEW]

Local 3060, the 22M AR at 1500 steps, data/val.bin, 20 prompts of 64 + 192 tokens, Ks (8, 96), two runs: AR
2,218-2,270 tok/s with graph prefill vs lookup 22,693-23,265 (10.2x); loop only 10.9-11.2x; eager prefill 6.3-6.8x;
17.45 tokens per forward (median, min 5.65); fp32 20/20 equal, fp16 20/20 the same text."""
import os
import statistics
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from train_ar_baseline import build_model, strip_prefix  # noqa: E402
from kaen.models.lookup_graph import LookupDecoder  # noqa: E402
from kaen.models.mtp_graph import StaticDecoder  # noqa: E402

ar_path = sys.argv[1]
val_bin = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "data", "val.bin")
n, plen, new = (int(a) for a in (sys.argv[3:] + ["20", "64", "192"][max(len(sys.argv) - 3, 0):]))
dev = torch.device("cuda")
ck = torch.load(ar_path, map_location="cpu", weights_only=False)
model = build_model(ck["config"]["model"])
model.load_state_dict(strip_prefix(ck["model"]))
model = model.to(dev).eval()
val = np.memmap(val_bin, dtype=np.uint16, mode="r")
rng = np.random.default_rng(0)
prompts = [torch.from_numpy(val[s:s + plen].astype(np.int64))[None].to(dev) for s in rng.integers(0, len(val) - plen, n)]
S = plen + new + 96 + 1  # LookupDecoder's slots: prompt + new + max(Ks) + 1


def first(o):
    return o[0] if isinstance(o, tuple) else o


ref, lk = StaticDecoder(model, new, dtype=torch.float32, max_len=S), LookupDecoder(model, new, dtype=torch.float32, max_len=S)
print(f"fp32: lookup == AR on {sum(torch.equal(first(lk(p)), ref(p)) for p in prompts)}/{n}")
decs = {"ar": StaticDecoder(model, new, dtype=torch.float16, max_len=S),
        "lookup": LookupDecoder(model, new, dtype=torch.float16, max_len=S)}


def graph_prefill(d):
    """d's prefill captured once for this prompt length, then its decode loop: prompt -> output."""
    buf = torch.zeros(1, plen, dtype=torch.long, device=dev)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        d._prefill(buf)
    torch.cuda.current_stream().wait_stream(side)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        d._prefill(buf)
    return lambda p: (buf.copy_(p), g.replay(), d._decode())[-1]


def loop_only(d):
    def run(p):
        d._prefill(p)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        o = d._decode()
        torch.cuda.synchronize()
        return o, time.perf_counter() - t0
    return run


res, outs, steps = {}, {}, []
with torch.no_grad():
    for d in decs.values():
        d(prompts[0])  # capture the step graphs
    with torch.autocast("cuda", enabled=False):  # precision is explicit in the decoders
        ways = {"eager prefill": {k: d for k, d in decs.items()}, "graph prefill": {k: graph_prefill(d) for k, d in decs.items()}}
        for f in ways["graph prefill"].values():
            f(prompts[0])
        for p in prompts:
            for way, fs in ways.items():
                for name, f in fs.items():
                    torch.cuda.synchronize(); t0 = time.perf_counter()
                    o = f(p)
                    torch.cuda.synchronize(); res.setdefault((way, name), []).append(new / (time.perf_counter() - t0))
                    outs.setdefault((way, name), []).append(first(o))
                    if (way, name) == ("graph prefill", "lookup"):
                        steps.append(o[1]["steps"])
            for name, d in decs.items():
                _, dt = loop_only(d)(p)
                res.setdefault(("loop only", name), []).append(new / dt)
for way in ("eager prefill", "loop only", "graph prefill"):
    a, b = (statistics.median(res[way, k]) for k in ("ar", "lookup"))
    print(f"{way:13s} | AR {a:8.1f} tok/s | lookup {b:8.1f} tok/s | x{b / a:.2f}  (median of {n}, {plen} + {new} tokens)")
tf = [new / s for s in steps]
same = sum(torch.equal(a, b) for a, b in zip(outs["graph prefill", "lookup"], outs["graph prefill", "ar"]))
print(f"lookup: {statistics.median(tf):.2f} tokens per forward (median, min {min(tf):.2f}); fp16 same text as AR {same}/{n}")
