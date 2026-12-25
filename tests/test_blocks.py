"""blocks.RMSNorm (fused F.rms_norm) against the unfused form it replaced, in every training precision."""
import os

import pytest
import torch

from kaen.models.blocks import RMSNorm
from kaen.models.mtp import MTPLM
from test_mtp import CKPT_22M, V, needs_cuda, tiny

DEVS = ["cpu", pytest.param("cuda", marks=needs_cuda)]


def unfused(self, x: torch.Tensor) -> torch.Tensor:
    """RMSNorm.forward up to 1cb7f73."""
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
    return xf.type_as(x) * self.weight


def close(a: torch.Tensor, b: torch.Tensor, rtol: float) -> None:
    """Elementwise within rtol of the reference, or within rtol of its largest value (rounding near zero)."""
    torch.testing.assert_close(a.float(), b.float(), rtol=rtol, atol=rtol * b.float().abs().max().item())


@pytest.mark.parametrize("dev", DEVS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("scale", [1e-3, 1.0, 3e4])  # 3e4: x^2 is far past fp16's max (65504)
def test_rms_norm_matches_the_unfused_form_forward_and_backward(dev, dtype, scale):
    """Same output dtype (the fp32 weight's), output and gradients (x and weight) as the unfused form, all finite:
    the fused kernels accumulate in fp32, so 16-bit inputs whose squares overflow 16 bits normalize fine."""
    g = torch.Generator().manual_seed(0)
    norm = RMSNorm(64).to(dev)
    with torch.no_grad():
        norm.weight.copy_(torch.rand(64, generator=g) + 0.5)
    x0 = (torch.randn(3, 5, 64, generator=g) * scale).clamp(-6e4, 6e4).to(dev, dtype)
    up = torch.randn(3, 5, 64, generator=g).to(dev)
    res = []
    for fwd in (RMSNorm.forward, unfused):
        x = x0.clone().requires_grad_()
        norm.weight.grad = None
        y = fwd(norm, x)
        (y.float() * up).sum().backward()
        res.append((y, x.grad, norm.weight.grad))
    (y, gx, gw), (y0, gx0, gw0) = res
    assert y.dtype == y0.dtype == torch.float32 and gx.dtype == gx0.dtype == dtype
    assert all(t.isfinite().all() for t in (y, gx, gw))
    rtol = {torch.float32: 1e-5, torch.float16: 2e-3, torch.bfloat16: 1.6e-2}[dtype]  # ~2 units in the last place
    close(y, y0, rtol)
    close(gx, gx0, rtol)
    close(gw, gw0, rtol)


@pytest.mark.parametrize("dev", DEVS)
@pytest.mark.parametrize("big", [1.0, 300.0])
def test_mixed_precision_training_step_matches_the_unfused_norms(dev, big, monkeypatch):
    """A tiny qk_norm MTPLM under autocast (fp16 on CUDA, bf16 on CPU), the loss scaled as GradScaler does: from
    2**16, halved while any gradient is inf / NaN. 16-bit q / k whose squares overflow fp16 go into the norms;
    big = 300 also makes the residual (and, tied, the logits) 300x, so some fp16 gradients overflow at 2**16. The
    fused norms overflow exactly where the unfused ones do, back off to the same scale, and there give the same
    loss and gradients."""
    dt = torch.float16 if dev == "cuda" else torch.bfloat16
    model = tiny(2, qk_norm=True, mtp_ce_frac=1.0).to(dev)
    with torch.no_grad():
        model.tok_emb.weight.mul_(big)
        model.layers[0].attn.qkv.weight.mul_(1e4)
    ids = torch.randint(1, V, (2, 33), generator=torch.Generator().manual_seed(1)).to(dev)
    with torch.no_grad(), torch.autocast(dev, dtype=dt):
        q = model.layers[0].attn.qkv(model.layers[0].norm1(model.tok_emb(ids)))
    assert q.dtype == dt and q.isfinite().all() and q.float().pow(2).max() > 65504  # fp16 squares would overflow
    res = []
    for fwd in (RMSNorm.forward, unfused):
        monkeypatch.setattr(RMSNorm, "forward", fwd)
        scale, overflow = 2.0**16, None
        while True:
            model.zero_grad(set_to_none=True)
            with torch.autocast(dev, dtype=dt):
                loss, _ = model(ids)
            (loss * scale).backward()
            bad = {n for n, p in model.named_parameters() if not p.grad.isfinite().all()}
            overflow = bad if overflow is None else overflow  # at 2**16
            if not bad:
                break
            scale /= 2
        res.append((loss.detach(), {n: p.grad / scale for n, p in model.named_parameters()}, scale, overflow))
    (loss, grads, scale, overflow), (loss0, grads0, scale0, overflow0) = res
    assert overflow == overflow0 and scale == scale0, (overflow, overflow0, scale, scale0)
    assert (scale < 2.0**16) == (big > 1 and dt == torch.float16)  # bf16 has fp32's range: no overflow
    close(loss, loss0, 1e-3)
    for n, g in grads.items():
        close(g, grads0[n], 5e-2 if dt == torch.bfloat16 else 1e-2)


def test_rms_norm_keeps_its_parameter_names():
    """Only forward changed: one parameter "weight", no buffers, so every checkpoint (v1, v2-B's q_norm / k_norm,
    the MTP modules' norms) loads under the same names."""
    m = MTPLM(V, 32, 2, 4, 2, max_seq_len=64, mtp_depth=2, qk_norm=True)
    norms = [(n, mod) for n, mod in m.named_modules() if isinstance(mod, RMSNorm)]
    assert len(norms) == 2 * 4 + 2 * (3 + 4) + 1  # trunk blocks (norm1/2, q/k), modules (h/e/out + a block), final
    assert all(list(mod.state_dict()) == ["weight"] and not list(mod.buffers()) for _, mod in norms)


@pytest.mark.skipif(not os.path.exists(CKPT_22M), reason="needs checkpoints/mtp_mini_1500")
def test_an_old_checkpoint_loads_strictly_and_evaluates_as_before(monkeypatch):
    ck = torch.load(CKPT_22M, map_location="cpu", weights_only=False)
    model = MTPLM(**ck["config"]["model"])
    model.load_state_dict(ck["model"])  # strict
    model.eval()
    ids = torch.randint(1, ck["config"]["model"]["vocab_size"], (2, 65), generator=torch.Generator().manual_seed(2))
    losses = []
    for fwd in (RMSNorm.forward, unfused):
        monkeypatch.setattr(RMSNorm, "forward", fwd)
        with torch.no_grad():
            model(ids)
        losses.append({k: v[0].item() for k, v in model.last.items()})
    assert losses[0].keys() == losses[1].keys()
    for k in losses[0]:
        assert losses[0][k] == pytest.approx(losses[1][k], rel=1e-5), k
