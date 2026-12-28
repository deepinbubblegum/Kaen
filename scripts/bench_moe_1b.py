"""Small GPU microbench: forward+backward time per token, dense ~1B (d2048 x 20) vs MoE 1.16B (d1024 x 16, 16 experts,
top 2). Each shape is timed at 2 and 4 layers; per layer = (t4 - t2) / 2, the rest (embedding, head, CE) = t2 - 2 x
per layer; the full model = layers x per layer + rest. No optimizer step. MoE: 300 no-grad batches with the bias step
first, as training balances the experts (a random router alone sends ~2x the mean load to its busiest expert)."""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kaen.models.blocks import MoE  # noqa: E402
from kaen.models.mtp import MTPLM  # noqa: E402

dev, B, T = "cuda", 4, 1024
amp = torch.autocast("cuda", torch.bfloat16)


def step_ms(d, L, h, kv, **kw):
    torch.manual_seed(0)
    m = MTPLM(32768, d, L, h, kv, max_seq_len=T, value_residual=True, **kw).to(dev)
    ids = torch.randint(0, 32768, (B, T + 1), device=dev)
    moes = [x for x in m.modules() if isinstance(x, MoE)]
    with torch.no_grad(), amp:
        for _ in range(300 if moes else 0):
            m(torch.randint(0, 32768, (B, T + 1), device=dev))
            for x in moes:
                x.update_bias(1e-3)
    for i in range(13):
        if i == 3:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        with amp:
            loss = m(ids)[0]
        loss.backward()
        m.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / 10 * 1e3
    imb = max(((x.load.max() / x.load.mean()).item() for x in moes), default=1.0)  # over the 13 timed batches
    del m
    torch.cuda.empty_cache()
    return ms, imb


for name, (d, L, h, kv, kw) in {"dense 953M d2048x20": (2048, 20, 16, 4, {}),
                                "MoE 1158M d1024x16 E16 top2": (1024, 16, 16, 4, {"moe_experts": 16})}.items():
    (t2, i2), (t4, i4) = step_ms(d, 2, h, kv, **kw), step_ms(d, 4, h, kv, **kw)
    per, rest = (t4 - t2) / 2, t2 - (t4 - t2)
    full = L * per + rest
    print(f"{name}: per layer {per:.1f} ms, rest {rest:.1f} ms -> {L} layers {full:.0f} ms per {B * T} tokens "
          f"= {B * T / full * 1e3:,.0f} tok/s (fwd+bwd, bf16) | busiest expert / mean load {max(i2, i4):.2f}", flush=True)
