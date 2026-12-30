"""Batch-1 greedy decoding, KV-cached, fp16 autocast on CUDA: an AR checkpoint (ar_greedy) vs an NCM checkpoint
(ncm_greedy) of the trainer, on random contexts of a val.bin. Prints tok/s (median over the prompts), the KV cache
size at the end, and the NCM's chunks.

    python scripts/bench_ncm_decode.py AR_CKPT NCM_CKPT [VAL_BIN] [N_PROMPTS] [PROMPT_LEN] [NEW]

Local 3060, 1500-step checkpoints of the 22M AR and NCM (enc 1 + main 1 + dec 4), data/val.bin, 20 prompts of 64 +
192 new tokens: AR 118.8 tok/s, 765 KiB KV; NCM 132.5 tok/s, 642 KiB KV (10.9 tokens per chunk: greedy repeats)."""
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
from kaen.models.ncm import ncm_greedy  # noqa: E402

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
res = {k: [] for k in models}
chunks, kv = [], {}
with torch.autocast("cuda", torch.float16):
    for name, m in models.items():  # warmup
        (ar_greedy if name == "ar" else ncm_greedy)(m, prompts[0], 16)
    for p in prompts:
        for name, m in models.items():
            torch.cuda.synchronize(); t0 = time.perf_counter()
            if name == "ar":
                out = ar_greedy(m, p, new)
            else:
                out, st = ncm_greedy(m, p, new)
                chunks.append(st["chunks"]); kv["ncm"] = st["kv_bytes"]
            torch.cuda.synchronize(); res[name].append(new / (time.perf_counter() - t0))
L = plen + new - 1
a = models["ar"]
kv["ar"] = len(a.layers) * 2 * a.layers[0].attn.n_kv_heads * a.layers[0].attn.head_dim * L * 2  # fp16 k and v
for name in models:
    print(f"{name:4s} | {statistics.median(res[name]):7.1f} tok/s (median of {n}, batch 1, {plen} + {new} tokens) | "
          f"KV {kv[name] / 1024:.0f} KiB at {L} tokens")
print(f"ncm chunks over {L} tokens: median {statistics.median(chunks)} ({L / statistics.median(chunks):.2f} tokens per chunk)")
