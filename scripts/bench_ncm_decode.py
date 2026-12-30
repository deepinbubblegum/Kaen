"""Batch-1 greedy decoding on CUDA, fp16: an AR checkpoint vs an NCM checkpoint of the trainer, on random contexts
of a val.bin, two ways each: eager with KV caches (ar_greedy / ncm_greedy under autocast) and as CUDA graphs
(StaticDecoder / NCMStaticDecoder: the way to deploy, as no Python launch cost is left). Prints tok/s (median over
the prompts, prefill included), the KV caches (eager: at the end; graphs: their static slots), the NCM's chunks.

    python scripts/bench_ncm_decode.py AR_CKPT NCM_CKPT [VAL_BIN] [N_PROMPTS] [PROMPT_LEN] [NEW]

Local 3060, 1500-step 22M checkpoints (NCM: enc 1 + main 1 + dec 4), data/val.bin, 20 prompts of 64 + 192 new tokens:
eager AR 117.3, NCM 133.0 tok/s; graphs AR 2,143, NCM 2,276 (x 1.062); KV 765 vs 642 KiB at 255 tokens, the graphs'
static 771 vs 686 KiB (main caches one slot per chunk); 10.9 tokens per chunk (greedy repeats)."""
import os
import statistics
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from train_ar_baseline import build_model, strip_prefix  # noqa: E402
from kaen.models.mtp import ar_greedy  # noqa: E402
from kaen.models.mtp_graph import StaticDecoder  # noqa: E402
from kaen.models.ncm import ncm_greedy  # noqa: E402
from kaen.models.ncm_graph import NCMStaticDecoder  # noqa: E402

ar_path, ncm_path = sys.argv[1], sys.argv[2]
val_bin = sys.argv[3] if len(sys.argv) > 3 else os.path.join(ROOT, "data", "val.bin")
n, plen, new = (int(a) for a in (sys.argv[4:] + ["20", "64", "192"][max(len(sys.argv) - 4, 0):]))
dev = torch.device("cuda")


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = build_model(ck["config"]["model"])
    m.load_state_dict(strip_prefix(ck["model"]))
    return m.to(dev).eval()


val = np.memmap(val_bin, dtype=np.uint16, mode="r")
rng = np.random.default_rng(0)
prompts = [torch.from_numpy(val[s:s + plen].astype(np.int64))[None].to(dev) for s in rng.integers(0, len(val) - plen, n)]
models = {"ar": load(ar_path), "ncm": load(ncm_path)}
for name, m in models.items():
    print(name, f"{sum(p.numel() for p in m.parameters()) / 1e6:.2f}M")
S = plen + new + 1  # KV slots of the graph decoders: AR's needs P + N + 1
eager = {"ar": lambda p: ar_greedy(models["ar"], p, new), "ncm": lambda p: ncm_greedy(models["ncm"], p, new)}
graph = {"ar": StaticDecoder(models["ar"], new, dtype=torch.float16, max_len=S),
         "ncm": NCMStaticDecoder(models["ncm"], new, dtype=torch.float16, max_len=S)}
res, chunks, kv = {}, [], {}
static_kv = {k: sum(t.numel() * t.element_size() for s in (d.kv.values() if isinstance(d.kv, dict) else [d.kv])
                    for pair in s for t in pair) for k, d in graph.items()}
for way, decs in (("eager", eager), ("graph", graph)):
    with torch.autocast("cuda", torch.float16, enabled=way == "eager"):
        for name, f in decs.items():  # warm-up (graphs: capture)
            f(prompts[0])
        for p in prompts:
            for name, f in decs.items():
                torch.cuda.synchronize(); t0 = time.perf_counter()
                out = f(p)
                torch.cuda.synchronize(); res.setdefault((way, name), []).append(new / (time.perf_counter() - t0))
                if (way, name) == ("eager", "ncm"):
                    chunks.append(out[1]["chunks"]); kv["ncm"] = out[1]["kv_bytes"]
L = plen + new - 1
a = models["ar"]
kv["ar"] = len(a.layers) * 2 * a.layers[0].attn.n_kv_heads * a.layers[0].attn.head_dim * L * 2  # fp16 k and v
for name in models:
    e, g = (statistics.median(res[w, name]) for w in ("eager", "graph"))
    print(f"{name:4s} | eager {e:7.1f} tok/s | graph {g:7.1f} tok/s (median of {n}, batch 1, {plen} + {new} tokens) | "
          f"KV {kv[name] / 1024:.0f} KiB at {L} tokens, graph {static_kv[name] / 1024:.0f} KiB static ({S} slots)")
print(f"ncm chunks over {L} tokens: median {statistics.median(chunks)} ({L / statistics.median(chunks):.2f} tokens per chunk)")
g = {k: statistics.median(res["graph", k]) for k in models}
print(f"graph: ncm / ar = {g['ncm'] / g['ar']:.3f}")
