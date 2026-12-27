"""model.value_residual (ResFormer): trunk blocks 1.. mix block 0's values of the same tokens in, at H_kv heads and
before the GQA repeat and the KV cache, with a learned v_lambda per block on AdamW without weight decay."""
import copy
import json
import os
import sys

import pytest
import torch

from kaen.models.mtp import MTPLM, ar_greedy
from kaen.models.mtp_graph import StaticDecoder
from kaen.utils.kv_cache import KVCache

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from test_mtp import V, _train, needs_cuda, periodic_model, tiny  # noqa: E402
from train_ar_baseline import load_config, make_optimizer  # noqa: E402

N = 60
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


@pytest.fixture(scope="module")
def trained_vr():
    """The periodic model (drafts mostly accepted) with value_residual: its trained lambdas mix v1 in."""
    model = periodic_model(3, qk_norm=True, value_residual=True)
    assert all(b.attn.v_lambda[1] > 0.2 for b in model.layers[1:])
    return model


@pytest.fixture(scope="module")
def trained_v1():
    """v1's shape (6 query heads over 2 KV heads: G = 3, no qk_norm) with value_residual and 3 MTP heads, trained on
    the period-7 sequences: DEV round 21 decodes v1 speculatively."""
    torch.manual_seed(0)
    model = periodic_model(model=MTPLM(V, 48, 3, 6, 2, max_seq_len=256, mtp_depth=3, value_residual=True))
    assert model.layers[0].attn.q_norm is None and len(model.mtp) == 3
    return model


def assert_trunk_cache_is_real(dec: StaticDecoder, model, prompt: torch.Tensor) -> None:
    """Every trunk block's static keys / mixed values at the real positions 0 .. n = the eager trunk's KV cache
    over the real sequence: a v1 read from a buffer a later block (or step) had overwritten would show here."""
    n = int(dec.n)
    seq = (dec.toks[: n + 1] if dec.spec else torch.cat([prompt[0], dec.out[: int(dec.o)]]))[None]  # AR: out[o] pending
    assert seq.shape[1] == n + 1
    cache = KVCache(len(model.layers))
    with torch.no_grad():
        model.trunk(seq, 0, cache)
    for l in range(len(model.layers)):
        for i in (0, 1):
            torch.testing.assert_close(dec.kv[l][i][:, :, : n + 1], cache.get(l)[i], atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("dev", ["cpu", pytest.param("cuda", marks=needs_cuda)])
@pytest.mark.parametrize("draft_k", [0, 1, 2, 3])  # 0: AR (prefill, then T = 1); k: verify forwards of T = k + 1
@pytest.mark.parametrize("shape", ["trained_vr", "trained_v1"])  # qk_norm, G = 2 | v1: no qk_norm, G = 3
def test_static_decoder_with_value_residual_is_lossless(dev, draft_k, shape, request):
    """fp32 StaticDecoder (CUDA graphs on CUDA) on a value_residual model: prompts of 1 to 30 tokens through one
    decoder give ar_greedy's tokens, drafts accepted (the pattern prompt) and rejected (the random ones), and the
    trunk's cache holds the eager keys / mixed values at every real position; l1 in the compute dtype."""
    trained = request.getfixturevalue(shape)
    model = copy.deepcopy(trained).to(dev)
    prompts = [trained.pattern[torch.arange(12) % 7][None]] + [
        torch.randint(1, V, (1, n), generator=torch.Generator().manual_seed(n)) for n in (1, 5, 30)]
    dec = StaticDecoder(model, N, speculative=draft_k > 0, draft_k=draft_k or None, repetition_penalty=1.3,
                        max_len=30 + N + 2 * draft_k + 1)
    assert len(dec.lam1) == len(model.layers) - 1 and all(l.dtype == torch.float32 for l in dec.lam1.values())
    accepted = []
    for p in prompts:
        p = p.to(dev)
        r = dec(p)
        out, st = r if draft_k else (r, {"accepted": []})
        assert torch.equal(out, ar_greedy(model, p, N, repetition_penalty=1.3)), (draft_k, p.shape)
        assert_trunk_cache_is_real(dec, model, p)
        accepted += st["accepted"]
    assert not draft_k or (max(accepted) == draft_k and min(accepted) == 0)


@pytest.mark.parametrize("dev", ["cpu", pytest.param("cuda", marks=needs_cuda)])
def test_static_decoder_with_value_residual_on_v1s_shape(dev):
    """v1's shape, as DEV round 20 decodes it: AR only (mtp_depth 0), no qk_norm, 6 query heads over 2 KV heads
    (G = 3), lambdas away from 0.5 / 0.5: fp32 StaticDecoder = ar_greedy, trunk cache = eager, for 1-30 token prompts."""
    torch.manual_seed(0)
    model = MTPLM(V, 48, 3, 6, 2, max_seq_len=256, value_residual=True).to(dev).eval()
    with torch.no_grad():
        model.tok_emb.weight.mul_(8)  # random init is too flat: no near-tie argmax
        for l, b in enumerate(model.layers[1:], 1):
            b.attn.v_lambda.copy_(torch.tensor([0.3 * l, 3.2 / l]))
    dec = StaticDecoder(model, N, repetition_penalty=1.3, max_len=30 + N + 1)
    assert not model.mtp and model.layers[0].attn.q_norm is None and len(dec.lam1) == 2
    for n in (1, 5, 30):
        p = torch.randint(1, V, (1, n), generator=torch.Generator().manual_seed(n)).to(dev)
        assert torch.equal(dec(p), ar_greedy(model, p, N, repetition_penalty=1.3)), n
        assert_trunk_cache_is_real(dec, model, p)


def test_bench_decodes_an_ar_only_value_residual_checkpoint(tmp_path, monkeypatch):
    """DEV round 20's same-GPU A/B benches AR checkpoints (v1 and v2-B, value_residual, mtp_depth 0) with the
    notebook's --draft-k 1 2 3 --draft-vocab 8192: AR rows only, every prompt decoded (static engine: no CUDA here)."""
    from bench_mtp_decode import main
    torch.manual_seed(0)
    mc = dict(vocab_size=32768, d_model=48, n_layers=3, n_heads=6, n_kv_heads=2, max_seq_len=1024, value_residual=True)
    torch.save({"model": MTPLM(**mc).state_dict(), "config": {"model": mc}, "step": 1}, tmp_path / "ckpt.pt")
    ids = torch.randint(0, 32768, (5000,), generator=torch.Generator().manual_seed(0)).to(torch.int16).numpy()
    for f in ("val.bin", "train.bin"):
        ids.tofile(tmp_path / f)
    root = os.path.join(os.path.dirname(__file__), "..")
    monkeypatch.setattr(sys, "argv", ["bench", "--ckpt", str(tmp_path / "ckpt.pt"), "--cpu", "--engine", "static",
                                      "--draft-k", "1", "2", "3", "--draft-vocab", "8192", "--real", "2", "--repeats", "1",
                                      "--max-new", "8", "--tokenizer", os.path.join(root, "tokenizer"), "--val-bin",
                                      str(tmp_path / "val.bin"), "--train-bin", str(tmp_path / "train.bin"),
                                      "--json", str(tmp_path / "b.json")])
    main()
    rows = json.load(open(tmp_path / "b.json"))["rows"]
    assert {r["decoder"] for r in rows} == {"static AR"} and all(r["same"] == r["n"] for r in rows), rows
    assert [r["n"] for r in rows if r["set"] == "real:all"] == [2], rows


def test_static_decoder_lambda_1_0_is_the_plain_decoder(trained_vr):
    """v_lambda = [1, 0]: the decoder's value residual path (l0 folded into the qkv copy, + 0 * v1) is the plain
    model's decoder bit for bit, AR and speculative, caches included."""
    on = copy.deepcopy(trained_vr)
    off = tiny(3, qk_norm=True)
    off.load_state_dict({k: v for k, v in on.state_dict().items() if "v_lambda" not in k})
    with torch.no_grad():
        for b in on.layers[1:]:
            b.attn.v_lambda.copy_(torch.tensor([1.0, 0.0]))
    p = trained_vr.pattern[torch.arange(9) % 7][None]
    for spec in (False, True):
        d_on, d_off = (StaticDecoder(m, N, speculative=spec, repetition_penalty=1.3, cuda_graph=False) for m in (on, off))
        a, b = d_on(p), d_off(p)
        assert torch.equal(a if not spec else a[0], b if not spec else b[0])
        assert all(torch.equal(x, y) for c, e in zip(d_on.kv, d_off.kv) for x, y in zip(c, e))


@needs_cuda
def test_fp16_static_decoder_with_large_lambdas_drifts_no_more_than_autocast():
    """fp16 StaticDecoder with v_lambda's v1 weight at 3.2 (round 18's block 15) on every block: l1 and the cache in
    fp16, no inf, and the trunk's logits as close to fp32 as autocast's (l0 folded into the 16-bit qkv weights)."""
    torch.manual_seed(0)
    m = MTPLM(512, 128, 4, 4, 2, max_seq_len=256, mtp_depth=1, qk_norm=True, value_residual=True).cuda().eval()
    with torch.no_grad():
        m.tok_emb.weight.mul_(8)  # random init is too flat: give the logits a real spread
        for b in m.layers[1:]:
            b.attn.v_lambda.copy_(torch.tensor([0.73, 3.21]))
    ids = torch.randint(1, 512, (100,), generator=torch.Generator().manual_seed(0)).cuda()
    with torch.no_grad():
        ref = m.lm_head(m.norm(m.trunk(ids[None])))
        with torch.autocast("cuda", dtype=torch.float16):
            ac = (m.lm_head(m.norm(m.trunk(ids[None]))).float() - ref).abs()
        d = StaticDecoder(m, 8, dtype=torch.float16, cuda_graph=False, max_len=120)
        dec = (d._main_logits(d._trunk(ids, torch.arange(100, device="cuda"))).float() - ref).abs()
    assert all(l.dtype == torch.float16 for l in d.lam1.values()) and all(c.dtype == torch.float16 for kv in d.kv for c in kv)
    assert all(torch.isfinite(c[:, :, :100]).all() for kv in d.kv for c in kv)
    assert dec.max() <= 1.25 * ac.max() and dec.mean() <= 1.05 * ac.mean(), (dec.max(), ac.max(), dec.mean(), ac.mean())
    out, _ = StaticDecoder(m, 20, speculative=True, dtype=torch.float16, max_len=120)(ids[None, :30])  # graphs, T = 2
    with torch.autocast("cuda", dtype=torch.float16):
        assert (out == ar_greedy(m, ids[None, :30], 20)).float().mean() > 0.9  # fp16 rounding may flip a near tie


def test_v2b_config_defaults_to_value_residual():
    """configs/mtp_v2b_kaggle_t4x2.yaml (the 22M recipe) builds the value_residual model unless told otherwise (rounds
    18-19): v_lambda on trunk blocks 1..15 only; --set model.value_residual=false gives the plain model.
    configs/mtp_mini_fast.yaml (the CPU tests' trainer config) stays off."""
    cfg = lambda name, *sets: load_config(os.path.join(os.path.dirname(__file__), "..", "configs", name), list(sets))  # noqa: E731
    mc = cfg("mtp_v2b_kaggle_t4x2.yaml")["model"]
    assert mc["value_residual"] is True and mc["n_layers"] == 16, mc
    lam = [n for n, _ in MTPLM(**mc).named_parameters() if "v_lambda" in n]
    assert lam == [f"layers.{l}.attn.v_lambda" for l in range(1, 16)], lam
    off = MTPLM(**cfg("mtp_v2b_kaggle_t4x2.yaml", "model.value_residual=false")["model"])
    assert not any("v_lambda" in n for n, _ in off.named_parameters())
    assert cfg("mtp_mini_fast.yaml")["model"]["value_residual"] is False


def test_v1_config_takes_round_20s_sets():
    """configs/mtp_mini_kaggle_t4x2.yaml (v1, d384 x 6) holds every key DEV round 20 sets (load_config refuses a key
    the file lacks): AR on Muon with fp16 NS + value_residual (v_lambda on blocks 1..5). Without them it is the old
    v1: 22.03M params, no qk_norm, no v_lambda, AdamW only."""
    path = os.path.join(os.path.dirname(__file__), "..", "configs", "mtp_mini_kaggle_t4x2.yaml")
    old = load_config(path, ["model.mtp_depth=0"])
    m = MTPLM(**old["model"])
    assert sum(p.numel() for p in m.parameters()) == 22_025_088 and m.layers[0].attn.q_norm is None
    assert not any("v_lambda" in n for n, _ in m.named_parameters())
    assert [type(o).__name__ for o in make_optimizer(m, {**old["train"], "fused_adamw": False})] == ["AdamW"]
    new = load_config(path, ["model.mtp_depth=0", "train.seed=1338", "train.optimizer=muon", "train.muon_ns_dtype=fp16",
                             "model.value_residual=true", "train.eval_every=500", "train.max_steps=6000",
                             "train.warmup_steps=100", "train.schedule=wsd", "train.decay_frac=0.2", "train.eval_steps=[]",
                             "train.save_every=0", "train.eval_vocab=8192"])  # + the notebook's DEVSET
    m = MTPLM(**new["model"])
    assert [n for n, _ in m.named_parameters() if "v_lambda" in n] == [f"layers.{l}.attn.v_lambda" for l in range(1, 6)]
    opts = make_optimizer(m, {**new["train"], "fused_adamw": False})
    assert [type(o).__name__ for o in opts] == ["AdamW", "Muon"] and opts[1].ns_dtype == torch.float16


@pytest.mark.slow  # trains in subprocesses (~30 s): pytest -m slow, or the Kaggle CPU notebook
def test_trainer_takes_value_residual_and_prints_the_lambdas(tmp_path):
    """--set model.value_residual=true reaches the model (the checkpoint holds v_lambda) and the run ends with
    each block's v_lambda printed, for the notebook to show; MTP heads then train on that frozen trunk."""
    ck, _, log = _train(tmp_path, "vr", 1, 4, "model.value_residual=true", "model.mtp_depth=0")
    assert sorted(k for k in ck["model"] if "v_lambda" in k) == ["layers.1.attn.v_lambda"]
    a, b = ck["model"]["layers.1.attn.v_lambda"].tolist()
    assert f"[value residual] v_lambda (own v / v1) per block: 1 {a:.3f}/{b:.3f}\n" in log, log
    assert (a, b) != (0.5, 0.5)  # it learned
    # round 19: Muon MTP heads on that frozen value_residual trunk (init_from needs model.value_residual=true)
    heads = ["model.value_residual=true", "model.mtp_depth=2", "model.mtp_vocab=16", "train.freeze_trunk=true",
             "train.optimizer=muon", f"train.init_from={tmp_path / 'vr' / 'ckpt.pt'}"]
    hk, _, log = _train(tmp_path, "heads", 1, 4, *heads)
    assert "every trunk weight loaded, MTP heads 1, 2 fresh" in log and "trunk frozen" in log, log
    assert all(torch.equal(hk["model"][k], v) for k, v in ck["model"].items())  # v_lambda included: frozen
    assert f"[value residual] v_lambda (own v / v1) per block: 1 {a:.3f}/{b:.3f}\n" in log, log
