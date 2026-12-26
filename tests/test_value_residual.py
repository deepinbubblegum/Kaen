"""model.value_residual (ResFormer): trunk blocks 1.. mix block 0's values of the same tokens in, at H_kv heads and
before the GQA repeat and the KV cache, with a learned v_lambda per block on AdamW without weight decay."""
import os
import sys

import pytest
import torch

from kaen.models.mtp import ar_greedy
from kaen.models.mtp_graph import StaticDecoder
from kaen.utils.kv_cache import KVCache

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from test_mtp import V, _train, needs_cuda, tiny  # noqa: E402
from train_ar_baseline import make_optimizer  # noqa: E402

TC = {"weight_decay": 0.1, "lr": 1e-2, "betas": [0.9, 0.95], "fused_adamw": False, "muon_ns_dtype": "fp32"}


def vr(depth=2, **kw):
    """A tiny value_residual model with lambdas away from their 0.5 / 0.5 start (seed 1)."""
    model = tiny(depth, qk_norm=True, value_residual=True, **kw)
    with torch.no_grad():
        for b in model.layers[1:]:
            b.attn.v_lambda.copy_(torch.rand(2, generator=torch.Generator().manual_seed(1)) + 0.25)
    return model


def test_off_is_unchanged_and_on_adds_only_the_lambdas():
    """Off: no new weight. On, at the same seed: the same weights (v_lambda takes no RNG), plus a [0.5, 0.5]
    v_lambda on trunk blocks 1.. only (block 0 is v1's source; the MTP modules have no v1); with v_lambda = [1, 0]
    it is the plain model, bit for bit."""
    off, on = tiny(2, qk_norm=True), tiny(2, qk_norm=True, value_residual=True)
    lam = {n for n, _ in on.named_parameters()} - {n for n, _ in off.named_parameters()}
    assert lam == {f"layers.{l}.attn.v_lambda" for l in range(1, len(on.layers))}, lam
    assert all(torch.equal(p, on.get_parameter(n)) for n, p in off.named_parameters())
    assert all(on.get_parameter(n).tolist() == [0.5, 0.5] for n in lam)
    with torch.no_grad():
        for n in lam:
            on.get_parameter(n).copy_(torch.tensor([1.0, 0.0]))
    ids = torch.randint(0, V, (2, 20), generator=torch.Generator().manual_seed(0))
    assert all(torch.equal(a, b) for a, b in zip(off(ids)[:1], on(ids)[:1]))  # loss
    assert torch.equal(off.trunk(ids), on.trunk(ids))


def test_values_are_mixed_at_kv_heads_before_the_cache():
    """Block l's cached values = v_lambda[0] * its own values + v_lambda[1] * block 0's values of the same tokens,
    [B, H_kv, T, Dh] (GQA: 2 KV heads under 4 query heads); block 0's cache holds its own, unmixed."""
    model = vr().eval()
    ids = torch.randint(0, V, (2, 12), generator=torch.Generator().manual_seed(0))
    xs = []
    hooks = [b.register_forward_pre_hook(lambda m, a: xs.append(a[0])) for b in model.layers]
    cache = KVCache(len(model.layers))
    with torch.no_grad():
        model.trunk(ids, 0, cache)
    for h in hooks:
        h.remove()
    H, Hkv, Dh = (model.layers[0].attn.n_heads, model.layers[0].attn.n_kv_heads, model.layers[0].attn.head_dim)
    own = [b.attn.qkv(b.norm1(x))[..., (H + Hkv) * Dh :].view(2, 12, Hkv, Dh).transpose(1, 2)
           for b, x in zip(model.layers, xs)]
    assert Hkv < H and cache.get(0)[1].shape == (2, Hkv, 12, Dh) and torch.allclose(cache.get(0)[1], own[0], atol=1e-6)
    for l, b in enumerate(model.layers[1:], 1):
        a, c = b.attn.v_lambda.tolist()
        assert torch.allclose(cache.get(l)[1], a * own[l] + c * own[0], atol=1e-6), l


def test_cached_decode_matches_the_full_forward():
    """The trunk over a prompt, then one token and three tokens at a time on the KV cache = one full forward
    (past positions' mixed values come from the cache, new ones mix in block 0's new values); greedy decode works."""
    model = vr().eval()
    ids = torch.randint(0, V, (1, 14), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        full = model.trunk(ids)
        cache = KVCache(len(model.layers))
        parts = [model.trunk(ids[:, :10], 0, cache), model.trunk(ids[:, 10:11], 10, cache),
                 model.trunk(ids[:, 11:14], 11, cache)]
    assert torch.allclose(torch.cat(parts, 1), full, atol=1e-5), (torch.cat(parts, 1) - full).abs().max()
    seq = ids[:, :6]  # greedy without a cache: the whole sequence each step
    with torch.no_grad():
        for _ in range(8):
            seq = torch.cat([seq, model.lm_head(model.norm(model.trunk(seq)[:, -1:])).argmax(-1)], 1)
        assert torch.equal(ar_greedy(model, ids[:, :6], 8), seq[:, 6:])  # KV-cached greedy: the same tokens


def test_grad_checkpoint_gives_the_same_gradients():
    """grad_checkpoint recomputes each block in backward: v1 (block 0's values, a later block's input) still gets
    its gradient, so every weight, v_lambda included, gets the same gradient as without it."""
    grads = []
    for ckpt in (False, True):
        model = vr(depth=0)
        model.grad_checkpoint = ckpt
        ids = torch.randint(0, V, (2, 16), generator=torch.Generator().manual_seed(0))
        model(ids)[0].backward()
        grads.append({n: p.grad for n, p in model.named_parameters()})
    assert grads[0].keys() == grads[1].keys() and all(grads[0][n] is not None for n in grads[0])
    assert grads[0]["layers.1.attn.v_lambda"].abs().sum() > 0 and grads[0]["layers.0.attn.qkv.weight"].abs().sum() > 0
    assert all(torch.allclose(grads[0][n], grads[1][n], atol=1e-6) for n in grads[0]), \
        max((grads[0][n] - grads[1][n]).abs().max().item() for n in grads[0])


@pytest.mark.parametrize("opt", ["adamw", "muon"])
def test_lambdas_are_on_adamw_without_weight_decay(opt):
    """v_lambda is 1D: AdamW's no-decay group (weight_decay 0, wd0 0, so set_mtp_phase restores 0), never Muon; a
    step with a zero gradient and weight decay 0.1 elsewhere leaves it exactly where it is."""
    model = vr()
    opts = make_optimizer(model, {**TC, "optimizer": opt})
    lam = {id(b.attn.v_lambda) for b in model.layers[1:]}
    groups = [(g, o) for o in opts for g in o.param_groups if lam & {id(p) for p in g["params"]}]
    assert len(groups) == 1 and type(groups[0][1]) is torch.optim.AdamW, groups
    g = groups[0][0]
    assert g["weight_decay"] == 0.0 and g["wd0"] == 0.0 and not g["mtp"] and lam <= {id(p) for p in g["params"]}
    assert all(p.dim() == 1 for p in g["params"])  # with the norms, no matrix
    before = [b.attn.v_lambda.detach().clone() for b in model.layers[1:]]
    for p in model.parameters():
        p.grad = torch.zeros_like(p)
    for o in opts:
        o.step()
    assert all(torch.equal(b.attn.v_lambda, a) for b, a in zip(model.layers[1:], before))


@needs_cuda
def test_fp16_autocast_keeps_the_mixed_values_in_fp16():
    """Under fp16 autocast (the T4's training) the 0-dim fp32 lambdas don't promote the values: the cache stays
    fp16, as without value_residual; the loss and every gradient, v_lambda's (fp32) included, are finite."""
    model = vr().cuda()
    ids = torch.randint(0, V, (2, 16), generator=torch.Generator().manual_seed(0)).cuda()
    cache = KVCache(len(model.layers))
    with torch.autocast("cuda", torch.float16):
        with torch.no_grad():
            model.trunk(ids, 0, cache)
        loss = model(ids)[0]
    assert all(cache.get(l)[1].dtype == torch.float16 for l in range(len(model.layers)))
    loss.backward()
    g = model.layers[1].attn.v_lambda.grad
    assert torch.isfinite(loss) and g.dtype == torch.float32 and torch.isfinite(g).all() and g.abs().sum() > 0
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_static_decoder_refuses_value_residual():
    with pytest.raises(AssertionError, match="value_residual is not supported"):
        StaticDecoder(vr().eval(), 4, cuda_graph=False)


@pytest.mark.slow  # trains in a subprocess (~15 s): pytest -m slow, or the Kaggle CPU notebook
def test_trainer_takes_value_residual_and_prints_the_lambdas(tmp_path):
    """--set model.value_residual=true reaches the model (the checkpoint holds v_lambda) and the run ends with
    each block's v_lambda printed, for the notebook to show."""
    ck, _, log = _train(tmp_path, "vr", 1, 4, "model.value_residual=true", "model.mtp_depth=0")
    assert sorted(k for k in ck["model"] if "v_lambda" in k) == ["layers.1.attn.v_lambda"]
    a, b = ck["model"]["layers.1.attn.v_lambda"].tolist()
    assert f"[value residual] v_lambda (own v / v1) per block: 1 {a:.3f}/{b:.3f}\n" in log, log
    assert (a, b) != (0.5, 0.5)  # it learned
