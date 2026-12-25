"""Muon (kaen/utils/muon.py) and the trainer's AdamW + Muon pair: make_optimizer's split, optimizer_step under
GradScaler, one schedule, checkpoints."""
import os
import sys

import pytest
import torch

from kaen.utils.muon import Muon, newton_schulz, ns_dtype_for

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from test_mtp import V, _train, tiny  # noqa: E402
from train_ar_baseline import load_optimizers, lr_lambda, make_optimizer, optimizer_step, save_checkpoint  # noqa: E402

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
    s = torch.linalg.svdvals(newton_schulz(torch.randn(3, 64, 200, dtype=torch.float64)))
    assert 0.6 < s.min() and s.max() < 1.2  # near-orthogonal, as torch's quintic leaves it


def test_newton_schulz_runs_in_fp32_without_native_bf16(monkeypatch):
    """T4 (sm_75) runs bf16 only emulated: fp32 there and on CPU, bf16 where the GPU has it natively."""
    assert ns_dtype_for(torch.device("cpu")) == torch.float32
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: including_emulation)  # T4
    assert ns_dtype_for(torch.device("cuda", 0)) == torch.float32
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: True)  # Ampere and newer
    assert ns_dtype_for(torch.device("cuda", 0)) == torch.bfloat16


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
    ck2, _, log2 = _train(tmp_path, "muon", 1, 4, *muon, "--resume", "--set", "train.max_steps=6")
    assert "at step 4" in log2 and ck2["step"] == 6 and ck2["muon"]["scheduler"]["last_epoch"] == 6
    err = _train(tmp_path, "muon", 1, 4, "model.mtp_depth=0", "--resume", "--set", "train.max_steps=8", ok=False)
    assert "trained with another train.optimizer" in err, err
