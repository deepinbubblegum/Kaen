"""Muon (kaen/utils/muon.py) and the trainer's AdamW + Muon pair: make_optimizer's split, optimizer_step under
GradScaler, one schedule, checkpoints."""
import math
import os
import sys

import pytest
import torch
from torch.optim._muon import DEFAULT_A, DEFAULT_B, DEFAULT_C, EPS, _zeropower_via_newtonschulz

from kaen.utils import muon
from kaen.utils.muon import Muon, newton_schulz, ns_dtype_for

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from test_mtp import V, _train, needs_cuda, tiny  # noqa: E402
from train_ar_baseline import (load_config, load_optimizers, lr_lambda, make_optimizer, optimizer_step,  # noqa: E402
                                save_checkpoint)

SHAPES = [(64, 32), (64, 32), (32, 32), (32, 128), (128, 32)]  # two of one shape share a batched Newton-Schulz
TC = {"weight_decay": 0.1, "lr": 1e-2, "betas": [0.9, 0.95], "fused_adamw": False, "optimizer": "muon",
      "muon_lr": 2e-2, "warmup_steps": 2, "max_steps": 6, "min_lr": 1e-3, "schedule": "cosine"}


def moves(make, dtype=torch.float32, steps=3):
    """Param moves after `steps` steps of make(params) on SHAPES under fixed random grads."""
    g = torch.Generator().manual_seed(0)
    ws = [torch.nn.Parameter(torch.randn(s, generator=g, dtype=torch.float64).to(dtype)) for s in SHAPES]
    w0 = [w.detach().clone() for w in ws]
    opt = make(ws)
    for _ in range(steps):
        for w in ws:
            w.grad = torch.randn(w.shape, generator=g, dtype=torch.float64).to(dtype)
        opt.step()
    return [(w.detach() - a).double() for w, a in zip(ws, w0)]


def rel(a, b) -> float:
    return max(((x - y).abs().max() / y.abs().max()).item() for x, y in zip(a, b))


def test_muon_is_torch_muon_with_its_newton_schulz_dtype_chosen(monkeypatch):
    """With every dtype fp64 (torch's bf16 cast patched out), torch.optim.Muon(adjust_lr_fn="match_rms_adamw") and
    ours agree to rounding: momentum, Nesterov, decoupled weight decay, lr x 0.2 sqrt(max(rows, cols)), the quintic,
    and batching same-shape matrices. fp32 Newton-Schulz (CPU, T4) lands within 1e-4 of that; torch's bf16 is 1e-2
    off."""
    kw = {"lr": 1e-2, "weight_decay": 0.1}
    bf16 = moves(lambda ws: torch.optim.Muon(ws, adjust_lr_fn="match_rms_adamw", **kw), torch.float64)
    ours = moves(lambda ws: Muon(ws, ns_dtype=torch.float64, **kw), torch.float64)
    with monkeypatch.context() as m:
        m.setattr(torch.Tensor, "bfloat16", torch.Tensor.double)
        ref = moves(lambda ws: torch.optim.Muon(ws, adjust_lr_fn="match_rms_adamw", **kw), torch.float64)
    assert rel(ours, ref) < 1e-10 and rel(bf16, ref) > 1e-3
    assert rel(moves(lambda ws: Muon(ws, **kw)), ref) < 1e-4  # CPU default: fp32
    assert rel(moves(lambda ws: Muon(ws, ns_dtype=torch.float16, **kw)), ref) < rel(bf16, ref) / 4  # opt-in fp16
    s = torch.linalg.svdvals(newton_schulz(torch.randn(3, 64, 200, dtype=torch.float64)))
    assert 0.6 < s.min() and s.max() < 1.2  # near-orthogonal, as torch's quintic leaves it


def test_newton_schulz_runs_in_fp32_without_native_bf16(monkeypatch):
    """T4 (sm_75) runs bf16 only emulated: fp32 there and on CPU, bf16 where the GPU has it natively; fp16 only when
    train.muon_ns_dtype asks for it."""
    assert ns_dtype_for(torch.device("cpu")) == torch.float32
    model = tiny(depth=0)
    assert make_optimizer(model, TC)[1].ns_dtype == torch.float32
    assert make_optimizer(model, {**TC, "muon_ns_dtype": "fp16"})[1].ns_dtype == torch.float16
    with pytest.raises(AssertionError, match="muon_ns_dtype"):
        make_optimizer(model, {**TC, "muon_ns_dtype": "half"})
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: including_emulation)  # T4
    assert ns_dtype_for(torch.device("cuda", 0)) == torch.float32
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: True)  # Ampere and newer
    assert ns_dtype_for(torch.device("cuda", 0)) == torch.bfloat16


def matrices(kind: str, rows: int, cols: int, gen: torch.Generator, n: int = 3) -> torch.Tensor:
    """n fp64 matrices: Gaussian, ill-conditioned (singular values 1 .. 1e-6, log-spaced) or rank 1."""
    rnd = lambda *s: torch.randn(n, *s, generator=gen, dtype=torch.float64)  # noqa: E731
    if kind == "gauss":
        return rnd(rows, cols)
    if kind == "rank1":
        return rnd(rows, 1) @ rnd(1, cols)
    r = min(rows, cols)
    u, v = torch.linalg.qr(rnd(rows, r))[0], torch.linalg.qr(rnd(cols, r))[0]
    return u * torch.logspace(0, -6, r, dtype=torch.float64) @ v.mT


# CPU: ~15 s (fp16 baddbmm has no fast CPU kernel), so slow; the fast suite's CPU check of fp16 is Muon's step above
@pytest.mark.parametrize("dev", [pytest.param("cpu", marks=pytest.mark.slow), pytest.param("cuda", marks=needs_cuda)])
def test_fp16_newton_schulz_normalizes_in_fp32_and_beats_bf16(dev):
    """fp16 Newton-Schulz (train.muon_ns_dtype fp16: a T4's tensor cores) on fp32 momentum, entries scaled 1e-5 ..
    1e4: finite, and at least 4x closer to fp64 than torch.optim.Muon's bf16 (measured ~8x) on v2-B's shapes, wide
    and tall: qkv 512x256, out 256x256, gate / up 704x256, down 256x704 (and 688 = 256 x 8/3 unrounded), for Gaussian,
    ill-conditioned and rank-1 matrices (Newton-Schulz grows rounding noise in the null space: rank 1 is the worst).
    Error: max over the matrices of |o - o_fp64|_F / |o_fp64|_F. Normalizing after the fp16 cast instead fails:
    |G|_F overflows at 1e4 (the update comes out 0), and 1e-5 entries of an ill-conditioned G are fp16 subnormals.
    CPU: the two 688 shapes, one matrix each (its fp16 / bf16 baddbmm is ~200x slower than fp32's)."""
    gen = torch.Generator().manual_seed(0)
    shapes = [(256, 688), (688, 256)] + [(256, 704), (704, 256), (512, 256), (256, 256)] * (dev == "cuda")
    err = lambda o, ref: ((o.double() - ref).flatten(1).norm(dim=1) / ref.flatten(1).norm(dim=1)).max().item()  # noqa: E731
    torch_bf16 = lambda g: torch.stack([_zeropower_via_newtonschulz(m, (DEFAULT_A, DEFAULT_B, DEFAULT_C), 5, EPS)
                                        for m in g])  # noqa: E731
    bound = {"gauss": 3e-3, "ill": 3e-2, "rank1": 0.3}  # measured 1.4e-3 / 1.2e-2 / 0.15 (bf16: 1.2e-2 / 9.5e-2 / 1.2)
    for kind in bound:
        for shape in shapes:
            g64 = matrices(kind, *shape, gen, n=3 if dev == "cuda" else 1).to(dev)
            ref = newton_schulz(g64)
            ebf = err(torch_bf16(g64.float()), ref)  # bf16 has fp32's exponent range: the scale doesn't change it
            for scale in (1e-5, 1.0, 1e4):
                g = (g64 * scale).float()  # Muon's momentum: fp32
                o = newton_schulz(g, dtype=torch.float16)
                assert o.dtype == torch.float16 and o.shape == g.shape and torch.isfinite(o).all(), (kind, shape, scale)
                e16 = err(o, ref)
                assert e16 < bound[kind] and e16 < ebf / 4, (kind, shape, scale, e16, ebf)
                assert err(newton_schulz(g), ref) < 1e-3  # fp32, as before
                if (kind, scale) in (("gauss", 1e4), ("ill", 1e-5)):
                    g16 = g.half()  # the other order: normalized in fp16, after the cast
                    naive = err(newton_schulz(g16 / g16.norm(dim=(-2, -1), keepdim=True).clamp(min=EPS)), ref)
                    assert naive > 0.5, (kind, shape, scale, naive)


@torch.no_grad()
def reference_step(opt: Muon):
    """Muon.step before the memory-lean change (the Nesterov update as a copy of the grads, one stack per shape)."""
    for group in opt.param_groups:
        ps = [p for p in group["params"] if p.grad is not None]
        lr, m, grads = group["lr"], group["momentum"], [p.grad for p in ps]
        bufs = [opt.state[p].setdefault("momentum_buffer", torch.zeros_like(p)) for p in ps]
        torch._foreach_lerp_(bufs, grads, 1 - m)
        ups = torch._foreach_lerp(grads, bufs, m) if group["nesterov"] else bufs
        torch._foreach_mul_(ps, 1 - lr * group["weight_decay"])
        by_shape: dict = {}
        for p, u in zip(ps, ups):
            by_shape.setdefault(p.shape, []).append((p, u))
        for shape, pu in by_shape.items():
            pp, uu = zip(*pu)
            g = torch.stack(uu)
            o = newton_schulz(g.flatten(0, -3), group["ns_steps"], opt.ns_dtype).view(g.shape).to(pp[0].dtype)
            torch._foreach_add_(list(pp), list(o.unbind()), alpha=-lr * 0.2 * math.sqrt(max(shape[-2:])))


@pytest.mark.parametrize("nesterov", [True, False])
@pytest.mark.parametrize("cap", [2**26, 1000, 1])
def test_lean_step_matches_the_stacked_reference(monkeypatch, cap, nesterov):
    monkeypatch.setattr(muon, "STACK_CAP", cap)  # 1000 splits each shape's stack; 1: one param per Newton-Schulz call
    g = torch.Generator().manual_seed(0)
    shapes = [(16, 24, 32)] * 5 + [(24, 24)] * 3 + [(40, 24)]
    a = [torch.nn.Parameter(torch.randn(s, generator=g)) for s in shapes]
    b = [torch.nn.Parameter(p.detach().clone()) for p in a]
    oa, ob = (Muon(x, lr=0.02, ns_steps=3, nesterov=nesterov) for x in (a, b))
    for _ in range(3):
        for x, y in zip(a, b):
            x.grad = torch.randn(x.shape, generator=g)
            y.grad = x.grad.clone()
        oa.step()
        reference_step(ob)
    assert all(torch.allclose(x, y, atol=1e-6, rtol=0) for x, y in zip(a, b))


def test_bf16_momentum_moves_like_fp32_and_stays_bf16_through_a_checkpoint():
    """momentum_dtype bf16 (train.muon_momentum_dtype): the buffers take half the bytes (2 GB less at 1B params) and
    the steps stay close to fp32 momentum's. A checkpoint's bf16 buffers load back as bf16, not as the params' fp32."""
    fp32 = moves(lambda ws: Muon(ws, lr=0.02))
    bf16 = moves(lambda ws: Muon(ws, lr=0.02, momentum_dtype=torch.bfloat16))
    assert rel(bf16, fp32) < 5e-3, rel(bf16, fp32)  # 1.3e-3 measured
    g = torch.Generator().manual_seed(1)
    ws = [torch.nn.Parameter(torch.randn(s, generator=g)) for s in [(8, 6), (3, 8, 6)]]
    a = Muon(ws, lr=0.02, momentum_dtype=torch.bfloat16)
    for w in ws:
        w.grad = torch.randn(w.shape, generator=g)
    a.step()
    b = Muon(ws, lr=0.02, momentum_dtype=torch.bfloat16)
    b.load_state_dict(a.state_dict())
    for o in (a, b):
        assert [o.state[w]["momentum_buffer"].dtype for w in ws] == [torch.bfloat16] * 2
    assert all(torch.equal(a.state[w]["momentum_buffer"], b.state[w]["momentum_buffer"]) for w in ws)
    tc = {**TC, "muon_ns_dtype": "fp32"}
    assert make_optimizer(tiny(depth=0), {**tc, "muon_momentum_dtype": "bf16"})[1].momentum_dtype == torch.bfloat16
    assert make_optimizer(tiny(depth=0), tc)[1].momentum_dtype is None  # the params' dtype


@needs_cuda
def test_step_peak_memory_is_not_a_copy_of_the_grads(monkeypatch):
    """At 497M the old step's fp32 copy of every grad (+ one stack per shape) took it from 6 to 10.5 GB."""
    monkeypatch.setattr(muon, "STACK_CAP", 2**20)
    ps = [torch.nn.Parameter(torch.randn(16, 512, 512, device="cuda")) for _ in range(8)]  # 128 MB of fp32
    opt = Muon(ps, lr=0.02, ns_steps=3, ns_dtype=torch.float16)
    for _ in range(2):  # the first step allocates the momentum buffers
        for p in ps:
            p.grad = torch.randn_like(p)
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        opt.step()
        torch.cuda.synchronize()
    param_bytes = sum(p.numel() * 4 for p in ps)
    assert torch.cuda.max_memory_allocated() - before < 0.5 * param_bytes


def test_make_optimizer_puts_only_the_block_matrices_on_muon():
    """Muon: every 2D weight under layers.* / mtp.* at muon_lr; AdamW: tok_emb (= the tied lm_head) and every 1D
    param. Each trainable param in exactly one optimizer; the mtp groups stay marked for set_mtp_phase."""
    model = tiny(depth=2)
    names = {id(p): n for n, p in model.named_parameters()}  # dedups the tied lm_head
    ids = lambda o: [id(p) for g in o.param_groups for p in g["params"]]  # noqa: E731
    adamw, muon = make_optimizer(model, TC)
    assert type(adamw) is torch.optim.AdamW and type(muon) is Muon
    assert {names[i] for i in ids(muon)} == {n for n, p in model.named_parameters()
                                            if p.dim() == 2 and n.startswith(("layers.", "mtp."))}
    assert sorted(ids(adamw) + ids(muon)) == sorted(names)  # every param once
    assert model.lm_head.weight is model.tok_emb.weight and id(model.tok_emb.weight) not in ids(muon)
    assert {names[i] for i in ids(adamw) if model.get_parameter(names[i]).dim() == 2} == {"tok_emb.weight"}
    assert sorted((g["mtp"], g["wd0"], g["lr"]) for g in muon.param_groups) == [(False, 0.1, 2e-2), (True, 0.1, 2e-2)]
    assert [type(o) for o in make_optimizer(model, {**TC, "optimizer": "adamw"})] == [torch.optim.AdamW]
    model.freeze_trunk()
    adamw, muon = make_optimizer(model, TC)
    assert ids(muon) and all(names[i].startswith("mtp.") for i in ids(adamw) + ids(muon))


def test_frozen_trunk_heads_on_muon_keep_the_output_head_and_norms_off_it():
    """Round 17 (D=3 heads on a frozen trunk, train.optimizer muon, model.mtp_vocab): the MTP heads have no output
    projection of their own: every head scores with the trunk's lm_head (= tok_emb), and the shortlist only indexes
    its rows (no new param). So after freeze_trunk, Muon gets exactly the heads' hidden matrices (proj = the
    [h, e] input fuse, the block's attention / MLP), AdamW exactly their 1D norm weights (no bias anywhere), and
    the output head none: one step leaves tok_emb / lm_head and the trunk as they were and moves every head param."""
    K = 16
    model = tiny(depth=3, qk_norm=True, mtp_vocab=K)
    assert [n for n, _ in model.named_parameters()] == [n for n, _ in tiny(depth=3, qk_norm=True).named_parameters()]
    assert model.lm_head.weight is model.tok_emb.weight  # tied: one [V, d] matrix for every head's logits
    mtp = {n: p for n, p in model.named_parameters() if n.startswith("mtp.")}
    mat = {n for n, p in mtp.items() if p.dim() == 2}
    assert {n.split(".", 2)[2] for n in mat} == {"proj.weight", "block.attn.qkv.weight", "block.attn.out.weight",
                                                 "block.mlp.w_gate.weight", "block.mlp.w_up.weight",
                                                 "block.mlp.w_down.weight"}, mat  # no output head among them
    assert all(p.dim() == 1 and "norm" in n for n, p in mtp.items() if n not in mat), sorted(mtp)  # norms, no bias
    model.freeze_trunk()
    model.set_shortlist(torch.arange(K))
    names = {id(p): n for n, p in model.named_parameters()}
    ids = lambda o: {names[id(p)] for g in o.param_groups for p in g["params"]}  # noqa: E731
    adamw, muon = make_optimizer(model, {**TC, "muon_ns_dtype": "fp32"})
    assert ids(muon) == mat and ids(adamw) == set(mtp) - mat, (ids(muon), ids(adamw))
    assert all(g["mtp"] for o in (adamw, muon) for g in o.param_groups)  # every group a head group
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    x = torch.randint(0, V, (2, 24), generator=torch.Generator().manual_seed(0))
    model(x)[0].backward()
    for o in (adamw, muon):
        o.step()
    moved = {n for n, p in model.named_parameters() if not torch.equal(p, before[n])}
    assert moved == set(mtp), (sorted(moved ^ set(mtp)))  # tok_emb (= lm_head), layers, norm: untouched


def test_v2b_config_defaults_to_muon_with_fp16_newton_schulz():
    """configs/mtp_v2b_kaggle_t4x2.yaml (the 22M recipe: DEV, P2c_fast) trains on Muon with fp16 Newton-Schulz at
    muon_lr = train.lr unless told otherwise (rounds 12-17); --set train.optimizer=adamw still gives the AdamW-only
    baseline. configs/mtp_mini_fast.yaml (the CPU tests' trainer config) stays on AdamW."""
    cfg = lambda name, *sets: load_config(os.path.join(os.path.dirname(__file__), "..", "configs", name), list(sets))  # noqa: E731
    tc = cfg("mtp_v2b_kaggle_t4x2.yaml")["train"]
    assert (tc["optimizer"], tc["muon_ns_dtype"], tc["muon_lr"]) == ("muon", "fp16", None), tc
    model = tiny(depth=2)
    adamw, muon = make_optimizer(model, {**tc, "fused_adamw": False})  # fused AdamW needs CUDA params
    assert type(muon) is Muon and muon.ns_dtype == torch.float16 and {g["lr"] for g in muon.param_groups} == {tc["lr"]}
    base = cfg("mtp_v2b_kaggle_t4x2.yaml", "train.optimizer=adamw")["train"]
    assert [type(o) for o in make_optimizer(model, {**base, "fused_adamw": False})] == [torch.optim.AdamW]
    assert cfg("mtp_mini_fast.yaml")["train"]["optimizer"] == "adamw"


def train_step(model, opts, scheds, scaler, ids, inf: bool = False) -> tuple[torch.Tensor, bool]:
    for o in opts:
        o.zero_grad(set_to_none=True)
    scaler.scale(model(ids)[0]).backward()
    if inf:
        model.tok_emb.weight.grad[0, 0] = float("inf")  # fp16 overflow in one AdamW tensor only
    return optimizer_step(model, opts, scheds, scaler, 1.0)


def test_an_inf_grad_skips_both_optimizers_and_both_follow_one_schedule():
    """GradScaler skips only the optimizer holding the inf; optimizer_step drops every grad then, so Muon takes no
    momentum / weight-decay step either, and the scale halves. Both schedules stay at one multiplier."""
    model = tiny(depth=0)
    opts = make_optimizer(model, TC)
    scheds = [torch.optim.lr_scheduler.LambdaLR(o, lr_lambda(TC)) for o in opts]
    scaler = torch.amp.GradScaler("cpu", init_scale=2.0 ** 10)
    ids = torch.randint(1, V, (4, 33), generator=torch.Generator().manual_seed(8))
    assert not train_step(model, opts, scheds, scaler, ids)[1]
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    bufs = {id(p): s["momentum_buffer"].clone() for p, s in opts[1].state.items()}
    gnorm, skipped = train_step(model, opts, scheds, scaler, ids, inf=True)
    assert not torch.isfinite(gnorm) and skipped and scaler.get_scale() == 2.0 ** 9
    assert all(torch.equal(p, before[n]) for n, p in model.named_parameters())
    assert all(torch.equal(s["momentum_buffer"], bufs[id(p)]) for p, s in opts[1].state.items())
    train_step(model, opts, scheds, scaler, ids)
    assert all(not torch.equal(p, before[n]) for n, p in model.named_parameters())
    assert [s.last_epoch for s in scheds] == [3, 3]
    mult = [g["lr"] / g["initial_lr"] for o in opts for g in o.param_groups]
    assert mult == pytest.approx([lr_lambda(TC)(3)] * len(mult)) and lr_lambda(TC)(3) != lr_lambda(TC)(2)


def test_checkpoint_round_trips_both_optimizers(tmp_path):
    """save_checkpoint keeps AdamW's state where AdamW-only runs keep it and Muon's under "muon"; load_optimizers
    restores both (moments, momentum buffers, schedule position): the next step is bit-identical."""
    def build():
        model = tiny(depth=0)
        opts = make_optimizer(model, TC)
        return model, opts, [torch.optim.lr_scheduler.LambdaLR(o, lr_lambda(TC)) for o in opts]

    scaler = torch.amp.GradScaler("cpu", enabled=False)
    g = torch.Generator().manual_seed(3)
    batches = [torch.randint(1, V, (4, 33), generator=g) for _ in range(3)]
    a = build()
    for ids in batches[:2]:
        train_step(*a, scaler, ids)
    save_checkpoint(str(tmp_path / "ck.pt"), *a, 2, {})
    ck = torch.load(tmp_path / "ck.pt", weights_only=False)
    assert ck["scheduler"]["last_epoch"] == ck["muon"]["scheduler"]["last_epoch"] == 2
    assert len(ck["muon"]["optimizer"]["state"]) == len(list(a[1][1].state)) > 0
    b = build()
    b[0].load_state_dict(ck["model"])
    load_optimizers(ck, b[1], b[2])
    train_step(*a, scaler, batches[2])
    train_step(*b, scaler, batches[2])
    assert all(torch.equal(p, q) for p, q in zip(a[0].parameters(), b[0].parameters()))


@pytest.mark.slow  # trains in subprocesses (~30 s): pytest -m slow, or the Kaggle CPU notebook
def test_trainer_trains_and_resumes_with_muon(tmp_path):
    """train.optimizer=muon: both optimizers logged with their param counts, both states in ckpt.pt, --resume
    continues them; resuming a Muon checkpoint as AdamW is refused."""
    muon = ["train.optimizer=muon", "model.mtp_depth=0"]
    ck, _, log = _train(tmp_path, "muon", 1, 4, *muon, "--resume")
    assert "[optim] AdamW fused=False | trunk wd 0.1: 1 tensors" in log
    assert "[optim] Muon lr 1.50e-03 x 0.2 sqrt(max(rows, cols)), Newton-Schulz in float32 | trunk wd 0.1: 10 tensors" in log
    assert ck["step"] == 4 and ck["muon"]["scheduler"]["last_epoch"] == 4 and len(ck["muon"]["optimizer"]["state"]) == 10
    ck2, _, log2 = _train(tmp_path, "muon", 1, 4, *muon, "--resume", "--set", "train.max_steps=6", "train.muon_ns_dtype=fp16")
    assert "at step 4" in log2 and ck2["step"] == 6 and ck2["muon"]["scheduler"]["last_epoch"] == 6
    assert "Newton-Schulz in float16" in log2  # the dtype is not state: a resume may change it
    err = _train(tmp_path, "muon", 1, 4, "model.mtp_depth=0", "--resume", "--set", "train.max_steps=8", ok=False)
    assert "trained with another train.optimizer" in err, err
