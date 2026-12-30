import json
import os
import socket
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

from kaen.models import mtp
from kaen.models.blocks import Attention
from kaen.models.mtp import MTPLM, ar_greedy, liger_ce, speculative_greedy

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from kaen.utils.amp import autocast_dtype  # noqa: E402
from train_ar_baseline import (BlockData, ddp_setup, evaluate, load_init, lr_lambda, make_optimizer,  # noqa: E402
                               set_mtp_phase, strip_prefix)

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

V, D = 64, 3
CKPT_22M = os.path.join(os.path.dirname(__file__), "..", "checkpoints", "mtp_mini_1500", "ckpt.pt")


def tiny(depth: int = D, seed: int = 0, **kw) -> MTPLM:
    torch.manual_seed(seed)
    return MTPLM(V, 32, 2, 4, 2, max_seq_len=256, mtp_depth=depth, **kw)


def head_logits(model: MTPLM, ids: torch.Tensor) -> list[torch.Tensor]:
    """Per-position logits of the main head and every MTP head (MTP head k at i predicts t_{i+k+1})."""
    h0 = model.trunk(ids)
    return [model.lm_head(model.norm(h0))] + [model.lm_head(m.out_norm(h))
                                              for m, h in zip(model.mtp, model.mtp_hiddens(h0, ids))]


def periodic_model(depth: int = D, model: MTPLM | None = None, **kw) -> MTPLM:
    """Tiny MTP model (or `model`, vocab V) trained on period-7 sequences, so its drafts are mostly accepted."""
    model = model if model is not None else tiny(depth, **kw)
    pattern = torch.randint(1, V, (7,), generator=torch.Generator().manual_seed(1))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(150):
        off = torch.randint(0, 7, (16, 1))
        ids = pattern[(off + torch.arange(49)) % 7]
        loss, _ = model(ids)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.pattern = pattern
    return model.eval()


@pytest.fixture(scope="module")
def trained():
    return periodic_model()


def test_trunk_init_matches_ar_baseline():
    ar, mtp = tiny(depth=0).state_dict(), tiny().state_dict()
    for k, v in ar.items():
        torch.testing.assert_close(mtp[k], v, rtol=0, atol=0)


def test_scaled_residual_init():
    """Only attn.out / mlp.w_down (trunk and MTP blocks) shrink by 1/sqrt(2 n_layers); same seed, same draws, so the
    AR and MTP trunks still start identical."""
    base, scaled, ar = tiny(), tiny(scaled_residual_init=True), tiny(0, scaled_residual_init=True)
    f = (2 * len(base.layers)) ** -0.5
    for (name, a), (_, b) in zip(base.named_parameters(), scaled.named_parameters()):
        torch.testing.assert_close(b, a * f if name.endswith(("attn.out.weight", "mlp.w_down.weight")) else a,
                                   rtol=0, atol=0)
    assert any(n.startswith("mtp.") and n.endswith("mlp.w_down.weight") for n, _ in scaled.named_parameters())
    for (_, a), (_, b) in zip(ar.named_parameters(), scaled.named_parameters()):
        assert torch.equal(a, b)


@pytest.mark.parametrize("depth", [1, 2, D])
def test_mtp_heads_are_causal(depth):
    model = tiny(depth).eval()
    x = torch.randint(1, V, (2, 40))
    y = x.clone()
    m = 25
    y[:, m:] = torch.randint(1, V, (2, 40 - m))
    with torch.no_grad():
        lx, ly = head_logits(model, x), head_logits(model, y)
    assert len(lx) == depth + 1
    for k in range(depth + 1):  # head k at position i reads tokens 0 .. i+k only
        torch.testing.assert_close(lx[k][:, : m - k], ly[k][:, : m - k])
        assert not torch.allclose(lx[k][:, m - k], ly[k][:, m - k])


def test_mtp_loss_reports_every_head_and_learns(trained):
    model = tiny()
    ids = torch.randint(1, V, (4, 33))
    total, _ = model(ids)
    assert set(model.last) == {"main", "mtp1", "mtp2", "mtp3"}
    main = model.last["main"][0]
    mtp = torch.stack([model.last[f"mtp{k}"][0] for k in (1, 2, 3)]).mean()
    torch.testing.assert_close(total.detach(), main + 0.3 * mtp)
    ids = trained.pattern[(torch.randint(0, 7, (8, 1)) + torch.arange(49)) % 7]
    with torch.no_grad():
        trained(ids)
    assert all(acc > 0.9 for _, acc in trained.last.values())


def apply_repetition_penalty(logits: torch.Tensor, history: torch.Tensor, penalty: float) -> torch.Tensor:
    """Reference CTRL penalty: logits [B, T, V], history [B, H] ids; seen tokens' logits / penalty if > 0, else *."""
    seen = torch.zeros(logits.shape[0], logits.shape[-1], dtype=torch.bool, device=logits.device).scatter_(1, history, True)[:, None]
    return torch.where(seen.expand_as(logits), torch.where(logits > 0, logits / penalty, logits * penalty), logits)


def reference_drafts(model: MTPLM, toks: torch.Tensor, penalty: float = 1.0,
                     ids: torch.Tensor | None = None) -> torch.Tensor:
    """Drafts from full recomputation (the training-time path): toks = committed tokens + pending t_{n+1}.
    penalty: on every token of toks and the earlier drafts (apply_repetition_penalty); ids: the
    draft shortlist (the best listed token after the penalty)."""
    n, drafts = toks.shape[1] - 2, []
    h0 = model.trunk(toks[:, : n + 1])
    for k in range(1, len(model.mtp) + 1):
        ext = torch.cat([toks, *drafts], 1)
        hk = model.mtp_hiddens(h0, ext)[k - 1]
        logits = apply_repetition_penalty(model.lm_head(model.mtp[k - 1].out_norm(hk[:, -1:])), ext, penalty)
        if ids is not None:
            listed = torch.zeros(logits.shape[-1], dtype=torch.bool)
            listed[ids] = True
            logits = logits.masked_fill(~listed, float("-inf"))
        drafts.append(logits.argmax(-1))
    return torch.cat(drafts, 1)


@pytest.mark.parametrize("which", ["random", "trained", "qk_norm"])
@pytest.mark.parametrize("prompt_len", [1, 2, 9])
def test_speculative_greedy_is_lossless(which, prompt_len, trained):
    model = {"random": lambda: tiny().eval(), "trained": lambda: trained,
             "qk_norm": lambda: tiny(qk_norm=True).eval()}[which]()
    gen = torch.Generator().manual_seed(prompt_len)
    prompt = (torch.randint(1, V, (1, prompt_len), generator=gen) if which != "trained"
              else trained.pattern[torch.arange(prompt_len) % 7][None])
    ref = ar_greedy(model, prompt, 60)
    out, stats = speculative_greedy(model, prompt, 60)
    assert torch.equal(out, ref)
    assert len(stats["accepted"]) + 1 + sum(stats["accepted"]) >= 60
    with torch.no_grad():  # the cached incremental drafter equals the training-time computation
        for toks, drafts in stats["drafts"]:
            assert torch.equal(drafts, reference_drafts(model, toks))
    if which == "trained":
        assert max(stats["accepted"]) == D and sum(stats["accepted"]) / len(stats["accepted"]) > 2


@needs_cuda
def test_speculative_greedy_runs_under_fp16_autocast(trained):
    """bench_mtp_decode --amp-dtype fp16 (T4): both decoders run under fp16 autocast with their KV caches; on the
    periodic model's decisive logits the speculative output still equals AR and the drafts are accepted."""
    import copy
    model = copy.deepcopy(trained).cuda()
    prompt = trained.pattern[torch.arange(9) % 7][None].cuda()
    with torch.autocast("cuda", dtype=torch.float16):
        ref = ar_greedy(model, prompt, 60)
        out, stats = speculative_greedy(model, prompt, 60)
    assert torch.equal(out, ref)
    assert sum(stats["accepted"]) / len(stats["accepted"]) > 2


def test_depth_zero_speculative_is_plain_ar():
    model = tiny(depth=0).eval()
    prompt = torch.randint(1, V, (1, 5))
    out, stats = speculative_greedy(model, prompt, 20)
    assert torch.equal(out, ar_greedy(model, prompt, 20)) and set(stats["accepted"]) == {0}


def ce_run(model: MTPLM, ids: torch.Tensor, bf16: bool = False, dtype: torch.dtype | None = None,
           scaler: torch.amp.GradScaler | None = None):
    """(loss, acc, per-head losses, every parameter's gradient) after one forward + backward under autocast
    (dtype, or bf16 if bf16), with the loss scaled by `scaler` and the gradients unscaled again if given."""
    dtype = dtype or (torch.bfloat16 if bf16 else None)
    with torch.autocast(ids.device.type, dtype=dtype, enabled=dtype is not None):
        loss, acc = model(ids)
    if scaler is None:
        loss.backward()
    else:
        scaler.scale(loss).backward()
        scaler.unscale_(torch.optim.SGD(model.parameters(), lr=0.0))
    assert model.lm_head.weight is model.tok_emb.weight and model.lm_head.weight.grad is not None
    return (loss.detach(), acc, {k: v[0] for k, v in model.last.items()},
            {n: p.grad.clone() for n, p in model.named_parameters()})


def assert_same_ce(runs: list, half: bool):
    """Every run equals runs[0] (plain CE); half: 16-bit autocast tolerances. The tied embedding / lm_head
    weight is one parameter, so its gradient checks the head's share and the embedding's share together."""
    l0, a0, h0, g0 = runs[0]
    assert len(g0) == sum(1 for _ in tiny().parameters())  # every parameter has a gradient to compare
    for l1, a1, h1, g1 in runs[1:]:
        assert h1.keys() == h0.keys() and g1.keys() == g0.keys()
        assert all(torch.isfinite(g).all() for g in g1.values())
        if not half:
            torch.testing.assert_close(l1, l0)
            torch.testing.assert_close(a1.float(), a0.float())
            for k in h0:
                torch.testing.assert_close(h1[k], h0[k])
            for n in g0:
                torch.testing.assert_close(g1[n], g0[n], atol=1e-6, rtol=1e-4, msg=n)
        else:  # 16-bit matmuls: compare relative error per parameter
            torch.testing.assert_close(l1, l0, atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(a1.float(), a0.float(), atol=0.03, rtol=0)  # a tie may flip an argmax
            for k in h0:
                torch.testing.assert_close(h1[k], h0[k], atol=1e-2, rtol=1e-2)
            for n in g0:
                rel = ((g1[n] - g0[n]).norm() / g0[n].norm().clamp_min(1e-12)).item()
                assert rel < 2e-2, (n, rel)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=needs_cuda)])
@pytest.mark.parametrize("bf16", [False, True])
def test_fused_chunked_ce_matches_plain_ce(bf16, device):
    """Loss, accuracy, per-head losses and the gradient of every parameter equal plain CE (CUDA: the bf16
    operand / fp32-output cuBLAS path)."""
    torch.backends.cuda.matmul.allow_tf32 = False
    ids = torch.randint(1, V, (3, 30)).to(device)
    runs = []
    for chunk in (0, 7, 4096):  # 0 = plain CE; 7 divides no head's token count; 4096 = one chunk
        model = tiny(ce_backend="custom_chunked").to(device)
        model.ce_chunk = chunk
        runs.append(ce_run(model, ids, bf16))
    assert_same_ce(runs, half=bf16)


@needs_cuda
@pytest.mark.parametrize("out_dtype", [True, False])
def test_fused_chunked_ce_fp16_with_grad_scaler_matches_plain_ce(out_dtype, monkeypatch):
    """T4 path: fp16 autocast + GradScaler (65536, its default start scale). The chunked CE's gradients are made
    unscaled inside forward and multiplied by the scaled upstream gradient in fp32 in backward, so after
    unscale_ loss, accuracy and every parameter's gradient (the tied tok_emb / lm_head weight included) equal
    plain CE under the same fp16 autocast and scaler, with nothing inf / NaN. out_dtype=False: the fallback for
    a torch without mm(out_dtype=) (fp16 operands multiplied in fp32)."""
    if not out_dtype:
        monkeypatch.setattr(mtp, "mm_out_dtype_ok", lambda dtype=None: False)
    torch.backends.cuda.matmul.allow_tf32 = False
    ids = torch.randint(1, V, (3, 30), generator=torch.Generator().manual_seed(5)).cuda()
    runs = []
    for chunk in (0, 7, 4096):  # 0 = plain CE
        model = tiny(ce_backend="custom_chunked").cuda()
        model.ce_chunk = chunk
        runs.append(ce_run(model, ids, dtype=torch.float16, scaler=torch.amp.GradScaler("cuda", init_scale=2.0**16)))
    assert_same_ce(runs, half=True)


def test_matmul_fallback_keeps_fp16_products_finite():
    """dW of one chunk with a same-sign activation of 40 over 2048 rows sums to ~-8.2e4: past fp16's 65504.
    The fallback multiplies fp16 in fp32 (finite, exact); bf16 keeps its 16-bit product (no overflow)."""
    grad = torch.full((4, 2048), -1.0, dtype=torch.float16)  # p - 1 of a frequent target, transposed
    x = torch.full((2048, 3), 40.0, dtype=torch.float16)
    assert not torch.isfinite(grad @ x).all()  # what a fp16-output fallback would hand back
    acc = torch.zeros(4, 3)
    mtp._addmm_f32(acc, grad, x)  # CPU tensors take the fallback
    assert torch.equal(acc, torch.full((4, 3), -81920.0))
    out = torch.empty(4, 3)
    mtp._mm_f32(grad.bfloat16(), x.bfloat16(), out)
    assert torch.isfinite(out).all()


@pytest.mark.skipif(liger_ce() is None, reason="liger needs Linux, CUDA and liger-kernel")
@pytest.mark.parametrize("bf16", [False, True])
def test_liger_ce_matches_plain_ce(bf16):
    torch.backends.cuda.matmul.allow_tf32 = False
    ids = torch.randint(1, V, (3, 30), generator=torch.Generator().manual_seed(7)).cuda()
    runs = [ce_run(tiny(ce_backend=b).cuda(), ids, bf16) for b in ("plain", "liger", "custom_chunked", "auto")]
    assert tiny(ce_backend="auto").ce_kind(ids.float()) == "liger"
    assert_same_ce(runs, half=bf16)


def test_ce_backend_resolution():
    x = torch.zeros(2, 32)
    assert tiny(ce_backend="auto").ce_kind(x) == "custom_chunked"  # CPU input: never liger
    assert tiny(ce_backend="plain").ce_kind(x) == "plain"
    model = tiny(ce_backend="custom_chunked")
    model.ce_chunk = 0
    assert model.ce_kind(x) == "plain"  # ce_chunk 0 keeps its old meaning
    with pytest.raises(AssertionError):
        tiny(ce_backend="fused")


@pytest.mark.parametrize("draft_k", [1, 2, 3])
@pytest.mark.parametrize("penalty", [1.0, 1.3, 3.0])
@pytest.mark.parametrize("which", ["random", "trained"])
def test_speculative_greedy_with_draft_k_and_penalty_is_lossless(draft_k, penalty, which, trained):
    model = tiny().eval() if which == "random" else trained
    prompt = (torch.randint(1, V, (1, 6), generator=torch.Generator().manual_seed(3)) if which == "random"
              else trained.pattern[torch.arange(6) % 7][None])
    out, stats = speculative_greedy(model, prompt, 50, draft_k=draft_k, repetition_penalty=penalty)
    assert torch.equal(out, ar_greedy(model, prompt, 50, repetition_penalty=penalty))
    assert max(stats["accepted"]) <= draft_k
    if which == "trained" and penalty == 1.0:
        assert max(stats["accepted"]) == draft_k


def draft_ids(kind: str, model: MTPLM) -> torch.Tensor | None:
    """Draft shortlists for the tests: None (full head), every id in a random order, a random half, or the half
    of the vocabulary that misses the periodic model's pattern (its drafts can then never be accepted)."""
    perm = torch.randperm(V, generator=torch.Generator().manual_seed(5))
    if kind == "permuted":
        return perm
    if kind == "half":
        return perm[: V // 2]
    if kind == "no_pattern":
        return torch.tensor([t for t in perm.tolist() if t not in set(model.pattern.tolist())][: V // 2])
    return None


@pytest.mark.parametrize("vocab", ["full", "permuted", "half", "no_pattern"])
@pytest.mark.parametrize("penalty", [1.0, 1.3])
@pytest.mark.parametrize("which", ["random", "trained"])
def test_shortlist_is_lossless(vocab, penalty, which, trained):
    model = tiny().eval() if which == "random" else trained
    prompt = (torch.randint(1, V, (1, 6), generator=torch.Generator().manual_seed(3)) if which == "random"
              else trained.pattern[torch.arange(6) % 7][None])
    ids = draft_ids(vocab, trained)
    out, stats = speculative_greedy(model, prompt, 50, repetition_penalty=penalty, draft_vocab=ids)
    assert torch.equal(out, ar_greedy(model, prompt, 50, repetition_penalty=penalty))
    for a, (_, drafts) in zip(stats["accepted"], stats["drafts"]):
        assert drafts.shape[1] == D and a <= D
        if ids is not None:
            assert set(drafts.flatten().tolist()) <= set(ids.tolist())
    mean = sum(stats["accepted"]) / len(stats["accepted"])
    if which == "trained" and penalty == 1.0 and vocab in ("full", "permuted"):
        assert mean > 2
    if which == "trained" and vocab == "no_pattern":
        assert mean == 0


@pytest.mark.parametrize("penalty", [1.0, 1.3, 3.0])
@pytest.mark.parametrize("which", ["random", "trained"])
def test_shortlist_of_every_id_drafts_like_the_full_head(penalty, which, trained):
    """The slot mapping and the slot-space seen mask: all V ids in a random order give the full head's drafts."""
    model = tiny().eval() if which == "random" else trained
    prompt = torch.randint(1, V, (1, 6), generator=torch.Generator().manual_seed(7))
    _, ref = speculative_greedy(model, prompt, 50, repetition_penalty=penalty)
    _, got = speculative_greedy(model, prompt, 50, repetition_penalty=penalty, draft_vocab=draft_ids("permuted", model))
    assert ref["accepted"] == got["accepted"]
    assert all(torch.equal(a[1], b[1]) for a, b in zip(ref["drafts"], got["drafts"]))


@pytest.mark.parametrize("vocab", ["full", "permuted", "half"])
@pytest.mark.parametrize("penalty", [1.0, 1.3, 3.0])
def test_drafts_match_full_recompute_with_penalty_and_shortlist(vocab, penalty, trained):
    """Each draft is the best listed token after the penalty on prompt + output + p + earlier drafts."""
    model = tiny().eval()
    ids = draft_ids(vocab, trained)
    prompt = torch.randint(1, V, (1, 6), generator=torch.Generator().manual_seed(8))
    _, stats = speculative_greedy(model, prompt, 50, repetition_penalty=penalty, draft_vocab=ids)
    with torch.no_grad():
        for toks, drafts in stats["drafts"]:
            assert torch.equal(drafts, reference_drafts(model, toks, penalty, ids))


def test_token_counts_and_frequency_shortlist(tmp_path):
    from kaen.utils.shortlist import frequency_shortlist, token_counts
    toks = torch.tensor([7, 3, 39999, 3, 7, 3, 39999, 0, 12], dtype=torch.int32)  # 39999 > int16 max
    path = tmp_path / "t.bin"
    path.write_bytes(b"".join(int(t).to_bytes(2, "little") for t in toks))  # uint16, as the data pipeline writes
    counts = token_counts(str(path), 40000, chunk=4)  # chunks split the stream
    assert counts.sum() == len(toks) and counts[3] == 3 and counts[39999] == 2 and counts[12] == 1
    assert frequency_shortlist(counts, 5).tolist() == [3, 7, 39999, 0, 12]  # ties: lower id first


@needs_cuda
def test_shortlist_under_fp16_autocast(trained):
    import copy
    model = copy.deepcopy(trained).cuda()
    prompt = trained.pattern[torch.arange(9) % 7][None].cuda()
    with torch.autocast("cuda", dtype=torch.float16):
        ref = ar_greedy(model, prompt, 60, repetition_penalty=1.3)
        out, stats = speculative_greedy(model, prompt, 60, repetition_penalty=1.3, draft_vocab=draft_ids("half", trained))
    assert torch.equal(out, ref)


@pytest.mark.parametrize("qk_norm", [False, True])
@pytest.mark.parametrize("penalty", [1.0, 3.0])  # 3.0: strong enough to change a random model's output
def test_ar_greedy_matches_naive_full_recompute(penalty, qk_norm):
    model = tiny(qk_norm=qk_norm).eval()
    ids = torch.randint(1, V, (1, 6), generator=torch.Generator().manual_seed(4))
    out = ar_greedy(model, ids, 30, repetition_penalty=penalty)
    with torch.no_grad():
        for _ in range(30):
            logits = model.lm_head(model.norm(model.trunk(ids)))[:, -1:]
            ids = torch.cat([ids, apply_repetition_penalty(logits, ids, penalty).argmax(-1)], 1)
    assert torch.equal(out, ids[:, 6:])
    if penalty != 1.0:
        assert not torch.equal(out, ar_greedy(model, ids[:, :6], 30))  # the penalty changes the output


def test_qk_norm_off_adds_no_weights_on_adds_one_pair_per_attention():
    off, on = tiny().state_dict(), tiny(qk_norm=True).state_dict()
    assert not any("q_norm" in k or "k_norm" in k for k in off)
    assert set(off) <= set(on) and len(set(on) - set(off)) == 2 * (2 + D)  # 2 trunk layers + D MTP blocks


@pytest.mark.skipif(not os.path.exists(CKPT_22M), reason="22M MTP checkpoint not present")
def test_old_22m_checkpoint_still_loads_strictly():
    ck = torch.load(CKPT_22M, map_location="cpu", weights_only=False)
    model = MTPLM(**ck["config"]["model"])
    model.load_state_dict(ck["model"])  # strict: no missing / unexpected keys


def test_qk_norm_makes_attention_invariant_to_q_k_scale():
    x = torch.randn(2, 10, 32)
    for qk_norm in (False, True):
        torch.manual_seed(0)
        attn = Attention(32, 4, n_kv_heads=2, qk_norm=qk_norm)
        y, _ = attn(x, is_causal=True)
        with torch.no_grad():
            attn.qkv.weight[: (4 + 2) * 8] *= 8  # rows of q (4 heads) and k (2 kv heads), head_dim 8; v untouched
        y2, _ = attn(x, is_causal=True)
        assert torch.allclose(y, y2, atol=1e-5) == qk_norm


@pytest.mark.parametrize("qk_norm", [False, True])
def test_grad_checkpoint_matches_plain_backward_and_drops_trunk_activations(qk_norm):
    ids = torch.randint(1, V, (3, 30), generator=torch.Generator().manual_seed(6))

    def run(depth, ckpt):
        model = tiny(depth, qk_norm=qk_norm, grad_checkpoint=ckpt)
        saved = []  # numel of every tensor autograd keeps for backward
        with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t.numel()) or t, lambda t: t):
            loss, _ = model(ids)
        loss.backward()
        return loss.detach(), {n: p.grad for n, p in model.named_parameters()}, sum(saved)

    kept = {}
    for depth in (0, D):
        (l0, g0, s0), (l1, g1, s1) = run(depth, False), run(depth, True)
        torch.testing.assert_close(l1, l0, rtol=0, atol=0)
        assert g0.keys() == g1.keys() and all(g is not None for g in g0.values())
        for n in g0:
            torch.testing.assert_close(g1[n], g0[n], msg=n)
        kept[depth] = (s0, s1)
    assert kept[0][1] < 0.2 * kept[0][0], kept  # trunk only: its activations are not kept
    assert kept[0][0] - kept[0][1] == kept[D][0] - kept[D][1], kept  # same saving with MTP: only the trunk is checkpointed


def test_depth_one_learns_and_decodes_losslessly():
    model = periodic_model(depth=1)
    ids = model.pattern[(torch.randint(0, 7, (8, 1)) + torch.arange(49)) % 7]
    with torch.no_grad():
        model(ids)
    assert set(model.last) == {"main", "mtp1"} and all(acc > 0.9 for _, acc in model.last.values())
    prompt = model.pattern[torch.arange(5) % 7][None]
    out, stats = speculative_greedy(model, prompt, 40)
    assert torch.equal(out, ar_greedy(model, prompt, 40)) and max(stats["accepted"]) == 1


@pytest.mark.parametrize("fused", [False, pytest.param(True, marks=needs_cuda)])
def test_ar_then_mtp_freezes_mtp_params_until_switch(fused):
    """AR phase: set_mtp_phase gives the MTP param groups lr 0 / weight decay 0 after the scheduler's update, so
    the MTP params stay bit-identical even with a stray zero grad (which AdamW would otherwise decay). After the
    switch they get gradients, the scheduled lr and their weight decay, and move."""
    dev = "cuda" if fused else "cpu"
    model = tiny(depth=1).to(dev)
    tc = {"weight_decay": 0.1, "lr": 1e-2, "betas": [0.9, 0.95], "fused_adamw": fused}
    opt, = make_optimizer(model, tc)
    assert opt.defaults["fused"] == fused
    assert {id(p) for g in opt.param_groups if g["mtp"] for p in g["params"]} == {id(p) for p in model.mtp.parameters()}
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 + 0.1 * s)
    mtp0 = {n: p.detach().clone() for n, p in model.mtp.named_parameters()}
    trunk0 = model.layers[0].attn.qkv.weight.detach().clone()
    ids = torch.randint(1, V, (4, 33), generator=torch.Generator().manual_seed(8)).to(dev)

    def step(active: bool):
        set_mtp_phase(model, opt, active)
        opt.zero_grad(set_to_none=True)
        loss, _ = model(ids)
        loss.backward()
        if not active:
            assert all(p.grad is None for p in model.mtp.parameters())  # heads skipped in forward
            for p in model.mtp.parameters():
                p.grad = torch.zeros_like(p)  # stray zero grad: weight decay alone would move these
        opt.step()
        sched.step()

    for _ in range(3):
        step(False)
    assert set(model.last) == {"main"}
    for n, p in model.mtp.named_parameters():
        assert torch.equal(p, mtp0[n]), n  # no update, no weight decay
    assert not torch.equal(model.layers[0].attn.qkv.weight, trunk0)
    step(True)
    assert set(model.last) == {"main", "mtp1"}
    for g in opt.param_groups:
        assert g["lr"] == pytest.approx(1e-2 * (0.5 + 0.1 * 4)) and g["weight_decay"] == g["wd0"]
    for n, p in model.mtp.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, n
        assert not torch.equal(p, mtp0[n]), n


@pytest.mark.parametrize("dev", ["cpu", pytest.param("cuda", marks=needs_cuda)])
def test_frozen_trunk_trains_only_the_mtp_heads(dev, monkeypatch):
    """AR-then-MTP from an AR checkpoint: after freeze_trunk, training steps leave tok_emb (= the tied lm_head), the
    layers and the final norm bit-identical (the optimizer holds only MTP params; the trunk runs without grad), skip
    the main CE and the shortlist CE's dW matmul, and eval still reports the main head exactly as the AR model."""
    ar = tiny(depth=0).to(dev).eval()
    model = tiny(depth=2, mtp_vocab=16).to(dev)
    missing, unexpected = model.load_state_dict(ar.state_dict(), strict=False)
    assert not unexpected and missing and all(k.startswith("mtp.") for k in missing)
    model.set_shortlist(torch.arange(1, 17, device=dev))
    model.freeze_trunk()
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    opt, = make_optimizer(model, {"weight_decay": 0.1, "lr": 1e-2, "betas": [0.9, 0.95], "fused_adamw": dev == "cuda"})
    assert {id(p) for g in opt.param_groups for p in g["params"]} == {id(p) for p in model.mtp.parameters()}
    grad_on, dw, trunk = [], [], model.trunk
    monkeypatch.setattr(model, "trunk", lambda *a: (grad_on.append(torch.is_grad_enabled()), trunk(*a))[1])
    monkeypatch.setattr(mtp, "_addmm_f32", lambda *a: dw.append(1))  # the dW matmul of _LinearCrossEntropy
    ids = torch.randint(1, V, (4, 33), generator=torch.Generator().manual_seed(8)).to(dev)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        loss, acc = model(ids)
        loss.backward()
        opt.step()
    assert set(model.last) == {"mtp1", "mtp2"} and acc == model.last["mtp1"][1]  # no main CE
    assert grad_on == [False] * 3 and not dw
    for n, p in model.named_parameters():
        assert (p.grad is not None) == n.startswith("mtp."), n
        assert torch.equal(p, before[n]) != n.startswith("mtp."), n  # trunk unchanged, every MTP param moved
    assert model.lm_head.weight is model.tok_emb.weight
    model.eval()
    val = torch.randint(1, V, (4, 33), generator=torch.Generator().manual_seed(9)).to(dev)
    with torch.no_grad():
        model(val)
        ar(val)
    assert torch.equal(model.last["main"][0], ar.last["main"][0]) and "mtp2_sl" in model.last


@pytest.mark.parametrize("src_depth", [0, 2])
def test_init_from_loads_the_trunk_and_the_heads_it_has(src_depth, tmp_path):
    """train.init_from into a depth-3 model with freeze_trunk (round 10: D=3 heads on round 9's frozen D=2 run):
    the trunk and heads 1..src_depth load bit for bit, the other heads keep their own random init, and training
    steps move every MTP param and no trunk param (100% of the AR weights locked)."""
    src = tiny(depth=src_depth, seed=1)
    torch.save({"model": src.state_dict()}, tmp_path / "src.pt")
    model, init = tiny(depth=3, seed=2), tiny(depth=3, seed=2).state_dict()  # init: model's own random weights
    model.freeze_trunk()
    msg = load_init(model, str(tmp_path / "src.pt"), "cpu")
    assert msg.endswith({0: "loaded, MTP heads 1, 2, 3 fresh", 2: "loaded, MTP heads 1, 2 loaded, 3 fresh"}[src_depth])
    got, want = model.state_dict(), src.state_dict()
    assert all(torch.equal(got[k], v) for k, v in want.items())
    fresh = {k for k in got if k.startswith("mtp.") and int(k.split(".")[1]) >= src_depth}
    assert got.keys() - want.keys() == fresh and all(torch.equal(got[k], init[k]) for k in fresh)  # own random init
    assert not torch.equal(got["mtp.2.proj.weight"], got["mtp.1.proj.weight"])
    trunk = [n for n, _ in model.named_parameters() if not n.startswith("mtp.")]
    assert trunk and all(not p.requires_grad for n, p in model.named_parameters() if n in trunk)
    assert all(p.requires_grad for n, p in model.named_parameters() if n.startswith("mtp."))
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    opt, = make_optimizer(model, {"weight_decay": 0.1, "lr": 1e-2, "betas": [0.9, 0.95], "fused_adamw": False})
    ids = torch.randint(1, V, (4, 33), generator=torch.Generator().manual_seed(8))
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        model(ids)[0].backward()
        opt.step()
    assert set(model.last) == {"mtp1", "mtp2", "mtp3"}
    for n, p in model.named_parameters():
        assert torch.equal(p, before[n]) == (n in trunk), n
    if src_depth:  # a head the checkpoint has only part of: refused, not silently half random
        torch.save({"model": {k: v for k, v in want.items() if k != "mtp.1.proj.weight"}}, tmp_path / "bad.pt")
        with pytest.raises(AssertionError, match="not this model"):
            load_init(tiny(depth=3), str(tmp_path / "bad.pt"), "cpu")


def test_chunked_ce_with_a_frozen_weight_gives_the_same_input_gradient():
    """_LinearCrossEntropy skips dW for a weight that needs no grad; dX is unchanged, bit for bit."""
    g = torch.Generator().manual_seed(3)
    x0, w, t = torch.randn(10, 8, generator=g), torch.randn(16, 8, generator=g), torch.randint(0, 16, (10,), generator=g)
    t[3] = -100
    grads = []
    for frozen in (False, True):
        x, wt = x0.clone().requires_grad_(), w.clone().requires_grad_(not frozen)
        loss, _ = mtp._custom_loss_correct(x, wt, t, 4, True)
        loss.backward()
        grads.append(x.grad)
        assert (wt.grad is None) == frozen
    assert torch.equal(*grads)


@pytest.mark.parametrize("device, dtype", [("cpu", torch.bfloat16),
                                           pytest.param("cuda", torch.float16, marks=needs_cuda)])
def test_chunked_ce_keeps_the_target_gradient_exact_for_confident_tokens(device, dtype):
    """Under 16-bit autocast the softmax is rounded to 16 bits, but the target's p_t - 1 keeps its relative
    precision even for p_t near 1 (~1 - 7e-4 here, where rounding p_t itself would lose up to a third of it), and
    the loss matches fp64. weight = I: the logits are x and dX is the logits' gradient, all exact in 16 bits."""
    n = 16
    x = torch.zeros(6, n)
    t = torch.tensor([0, 1, 2, 3, 4, 5])
    for i, margin in enumerate([10.0, 8.0, 5.0, 2.0, 0.0, -3.0]):  # target logit over the 15 others at 0
        x[i, t[i]] = margin
    ref = torch.log_softmax(x.double(), -1)
    ref_grad = ref.exp() - F.one_hot(t, n).double()
    xg, w = x.to(device).requires_grad_(), torch.eye(n, device=device).requires_grad_()
    with torch.autocast(device, dtype):
        loss, correct = mtp._custom_loss_correct(xg, w, t.to(device), 4, False)
    loss.backward()
    assert correct.item() == 4  # margin 0: a 16-way tie, top is index 0, not 4
    torch.testing.assert_close(loss.double().cpu(), -ref.gather(1, t[:, None]).sum(), rtol=1e-3, atol=1e-3)
    got_t, ref_t = xg.grad.cpu().double().gather(1, t[:, None]), ref_grad.gather(1, t[:, None])
    torch.testing.assert_close(got_t, ref_t, rtol=1e-2, atol=0)
    torch.testing.assert_close(xg.grad.cpu().double(), ref_grad, rtol=1e-2, atol=1e-6)


def test_adaptive_vocab_is_an_exact_distribution_with_exact_gradients():
    """AdaptiveVocab (3 clusters, ids ranked by a shuffled count): log_probs sums to 1 over every token; the model's
    training loss (chunked CE, grads in forward), its eval loss and the mean -log_probs[target] agree, and so do
    the gradients of every parameter (training loss vs autograd through log_probs)."""
    g = torch.Generator().manual_seed(21)
    kw = dict(vocab_size=V, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, max_seq_len=64, ce_chunk=16,
              adaptive_cutoffs=[8, 24], adaptive_div=2, ce_backend="custom_chunked")
    torch.manual_seed(0)
    model = MTPLM(**kw)
    model.vocab.set_rank(torch.randperm(V, generator=g))
    assert sorted(model.vocab.rank.tolist()) == list(range(V))
    assert [t.weight.shape for t in model.vocab.tables] == [(8, 32), (16, 16), (V - 24, 8)]
    ids = torch.randint(0, V, (3, 21), generator=g)
    loss, acc = model(ids)
    loss.backward()
    got = {n: p.grad.clone() for n, p in model.named_parameters()}
    assert all(v.abs().sum() > 0 for v in got.values()), [n for n, v in got.items() if not v.abs().sum()]
    model.zero_grad()
    with torch.no_grad():
        model.eval()
        ev_loss, ev_acc = model(ids)
    lp = model.vocab.log_probs(model.norm(model.trunk(ids[:, :-1])))
    torch.testing.assert_close(lp.exp().sum(-1), torch.ones(3, 20))
    ref = -lp.gather(-1, ids[:, 1:, None]).mean()
    ref.backward()
    torch.testing.assert_close(loss, ref.detach())
    torch.testing.assert_close(ev_loss, ref.detach())
    assert acc == ev_acc
    for n, p in model.named_parameters():
        torch.testing.assert_close(got[n], p.grad, rtol=1e-4, atol=1e-6, msg=n)
    seq = ar_greedy(model, ids[:1, :5], 4)  # decoding reads the same distribution
    assert seq.shape == (1, 4) and 0 <= seq.min() and seq.max() < V


@pytest.mark.parametrize("depth", [1, 2])
def test_every_param_gets_a_gradient(depth):
    model = tiny(depth)
    loss, _ = model(torch.randint(1, V, (2, 20)))
    loss.backward()
    assert set(model.last) == {"main", *(f"mtp{k}" for k in range(1, depth + 1))}
    for n, p in model.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, n


def test_mtp_ce_frac_subsamples_mtp_heads_in_training_only(monkeypatch):
    import kaen.models.mtp as mtp_mod
    sizes = []
    real = mtp_mod._custom_loss_correct
    monkeypatch.setattr(mtp_mod, "_custom_loss_correct", lambda x, *a: sizes.append(len(x)) or real(x, *a))
    B, T = 4, 32
    ids = torch.randint(1, V, (B, T + 1), generator=torch.Generator().manual_seed(10))
    model = tiny(2, ce_backend="custom_chunked", mtp_ce_frac=0.5)
    loss, _ = model(ids)
    full = [B * T, B * (T - 1), B * (T - 2)]  # main, mtp1, mtp2 positions
    assert sizes == [full[0], round(full[1] * 0.5), round(full[2] * 0.5)]  # main never subsampled
    loss.backward()
    for n, p in model.named_parameters():  # gradients still reach every MTP param
        assert p.grad is not None and p.grad.abs().sum() > 0, n
    sizes.clear()
    model.eval()
    model(ids)
    assert sizes == full  # eval: every position, so val loss / acc compare across configs
    sizes.clear()
    model.train()
    model.mtp_ce_frac = 1.0
    model(ids)
    assert sizes == full


def shortlist_ids(k: int = 24) -> torch.Tensor:
    """k of the V ids in a fixed random order (not sorted, not 0..k-1), so some targets fall outside."""
    return torch.randperm(V - 1, generator=torch.Generator().manual_seed(3))[:k] + 1


def masked_head_ce(logits: torch.Tensor, target: torch.Tensor, ids: torch.Tensor):
    """Reference shortlist CE without slicing: every logit outside ids at -inf, targets outside ids skipped.
    Returns (mean CE, accuracy over the kept targets, kept mask)."""
    mask = torch.full((logits.shape[-1],), float("-inf"))
    mask[ids] = 0
    inside = torch.isin(target, ids)
    masked = logits + mask
    ce = F.cross_entropy(masked, torch.where(inside, target, -100))
    return ce, (masked.argmax(-1) == target)[inside].float().mean(), inside


@pytest.mark.parametrize("backend", ["custom_chunked", "plain"])
def test_mtp_shortlist_ce_matches_masked_full_vocab_reference(backend):
    """mtp_vocab: the head's CE over lm_head.weight[ids] equals full-vocab CE with the other logits at -inf,
    targets outside the shortlist skipped (mean over the rest). Every gradient, the tied weight's included,
    matches a reference that never slices: index_select's backward adds each row back into lm_head.weight."""
    ids = torch.randint(1, V, (3, 21), generator=torch.Generator().manual_seed(11))
    sl, T = shortlist_ids(), ids.shape[1] - 1
    model = tiny(1, ce_backend=backend, ce_chunk=7, mtp_vocab=len(sl))
    model.set_shortlist(sl)
    loss, _ = model(ids)
    loss.backward()
    got = {n: p.grad.clone() for n, p in model.named_parameters()}
    ref = tiny(1, ce_chunk=7)  # same seed, same weights
    h0 = ref.trunk(ids[:, :-1])
    main = F.cross_entropy(ref.lm_head(ref.norm(h0)).flatten(0, 1), ids[:, 1:].flatten())
    (h1,) = ref.mtp_hiddens(h0, ids)
    head, acc, inside = masked_head_ce(ref.lm_head(ref.mtp[0].out_norm(h1[:, : T - 1])).flatten(0, 1),
                                       ids[:, 2:].flatten(), sl)
    assert 0 < inside.sum() < len(inside)  # both kinds of target occur
    (main + ref.mtp_lambda * head).backward()
    torch.testing.assert_close(loss, main + ref.mtp_lambda * head)
    torch.testing.assert_close(model.last["mtp1"][0], head)
    torch.testing.assert_close(model.last["mtp1"][1].float(), acc)
    for n, p in ref.named_parameters():
        torch.testing.assert_close(got[n], p.grad, atol=1e-6, rtol=1e-4, msg=n)
    with pytest.raises(AssertionError, match="set_shortlist"):  # never a silent full-vocab run
        tiny(1, mtp_vocab=8)(ids)


def test_eval_reports_the_head_on_the_shortlist_and_keeps_the_full_vocab_metric():
    ids = torch.randint(1, V, (3, 21), generator=torch.Generator().manual_seed(12))
    sl, T = shortlist_ids(), ids.shape[1] - 1
    model = tiny(1, ce_chunk=7).eval()
    with torch.no_grad():
        model(ids)
        full = dict(model.last)
        model.set_shortlist(sl)
        model(ids)
        (h1,) = model.mtp_hiddens(model.trunk(ids[:, :-1]), ids)
        ce, acc, _ = masked_head_ce(model.lm_head(model.mtp[0].out_norm(h1[:, : T - 1])).flatten(0, 1),
                                    ids[:, 2:].flatten(), sl)
    assert full.keys() == {"main", "mtp1"} and model.last.keys() == {"main", "mtp1", "mtp1_sl"}
    for k in full:  # val/loss and val/mtp1_* stay the full-vocabulary numbers
        torch.testing.assert_close(model.last[k][0], full[k][0])
    torch.testing.assert_close(model.last["mtp1_sl"][0], ce)
    torch.testing.assert_close(model.last["mtp1_sl"][1].float(), acc)


@needs_cuda
def test_shortlist_ce_under_fp16_autocast_matches_fp32():
    """The Kaggle T4 path: fp16 autocast, 16-bit matmuls with fp32 softmaxes, for the shortlist head CE."""
    torch.backends.cuda.matmul.allow_tf32 = False
    ids = torch.randint(1, V, (3, 30), generator=torch.Generator().manual_seed(16)).cuda()
    sl, runs = shortlist_ids().cuda(), []
    for dtype in (None, torch.float16):
        model = tiny(1, ce_backend="custom_chunked", ce_chunk=16, mtp_vocab=len(sl)).cuda()
        model.set_shortlist(sl)
        runs.append(ce_run(model, ids, dtype=dtype))
    (l0, _, h0, g0), (l1, _, h1, g1) = runs
    torch.testing.assert_close(l1, l0, atol=1e-2, rtol=1e-2)
    assert h1.keys() == h0.keys() == {"main", "mtp1"}
    for k in h0:
        torch.testing.assert_close(h1[k], h0[k], atol=1e-2, rtol=1e-2)
    for n in g0:
        rel = ((g1[n] - g0[n]).norm() / g0[n].norm().clamp_min(1e-12)).item()
        assert torch.isfinite(g1[n]).all() and rel < 2e-2, (n, rel)


@pytest.mark.skipif(liger_ce() is None, reason="torch.compile on CUDA needs Linux + Triton (liger present)")
@pytest.mark.parametrize("backend", ["custom_chunked", "liger", "plain"])
def test_compiled_training_step_matches_eager(backend):
    """torch.compile must keep the loss and every gradient (a traced CE Function once gave all-zero grads)."""
    torch.backends.cuda.matmul.allow_tf32 = False
    ids = torch.randint(1, V, (3, 30), generator=torch.Generator().manual_seed(9)).cuda()
    runs = []
    for compiled in (False, True):
        model = tiny(ce_backend=backend).cuda()
        fwd = torch.compile(model) if compiled else model
        loss, acc = fwd(ids)
        loss.backward()
        runs.append((loss.detach(), acc, {k: v[0] for k, v in model.last.items()},
                     {n: p.grad.clone() for n, p in model.named_parameters()}))
    assert all(g.abs().sum() > 0 for g in runs[1][3].values())
    assert_same_ce(runs, half=False)


def test_wsd_schedule_and_default_cosine():
    tc = {"warmup_steps": 10, "max_steps": 100, "lr": 1.0, "min_lr": 0.1}
    wsd = lr_lambda({**tc, "schedule": "wsd", "decay_frac": 0.2})
    assert wsd(0) == pytest.approx(0.1) and wsd(9) == pytest.approx(1.0)
    assert all(wsd(s) == 1.0 for s in range(10, 81))  # constant until the last 20%
    assert wsd(90) == pytest.approx(0.55) and wsd(100) == pytest.approx(0.1)
    assert all(wsd(s) > wsd(s + 1) for s in range(80, 100))
    cos = lr_lambda(tc)  # default unchanged: cosine from 1 at the end of warmup to min_lr at max_steps
    assert cos(10) == pytest.approx(1.0) and cos(55) == pytest.approx(0.55) and cos(100) == pytest.approx(0.1)


def test_evaluate_uses_every_val_row_weighted_by_rows():
    model = tiny(2)
    data = BlockData({"synthetic": True}, 33, V, "val", torch.device("cpu"), 0)
    tc = {"batch_size": 7}  # 4096 rows: the last batch has 1 row
    amp = lambda: torch.autocast("cpu", enabled=False)  # noqa: E731
    m1, m2 = evaluate(model, data, tc, amp), evaluate(model, data, tc, amp)
    assert m1 == m2 and model.training  # deterministic; evaluate() restores train mode
    model.eval()
    with torch.no_grad():
        model(data.blocks.long())  # one forward over all rows
    for name, (loss, acc) in model.last.items():
        pre = "val/" if name == "main" else f"val/{name}_"
        assert m1[pre + "loss"] == pytest.approx(loss.item(), rel=1e-5) and m1[pre + "acc"] == pytest.approx(acc.item())


def test_amp_dtype_auto_is_native_bf16_else_fp16(monkeypatch):
    cuda, cpu = torch.device("cuda"), torch.device("cpu")
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: including_emulation)
    assert autocast_dtype("auto", cuda) == torch.float16  # T4 / Turing: bf16 only emulated
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: True)
    assert autocast_dtype("auto", cuda) == torch.bfloat16  # Ampere and newer
    assert autocast_dtype("fp16", cuda) == torch.float16 and autocast_dtype("bf16", cuda) == torch.bfloat16
    assert autocast_dtype("fp32", cuda) is None and autocast_dtype("auto", cpu) is None
    with pytest.raises(AssertionError):
        autocast_dtype("float16", cuda)


def test_strip_prefix_and_single_process_ddp_setup(monkeypatch):
    t = torch.zeros(1)
    assert strip_prefix({"module.tok_emb.weight": t, "_orig_mod.module.norm.weight": t, "mtp.0.proj.weight": t}) \
        == {"tok_emb.weight": t, "norm.weight": t, "mtp.0.proj.weight": t}
    monkeypatch.delenv("RANK", raising=False)
    assert ddp_setup() == (0, 1, 0)  # no torchrun env: plain single process, no process group
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    assert ddp_setup() == (0, 1, 0) and not torch.distributed.is_initialized()


def test_blockdata_ranks_split_the_single_process_batch():
    def draws(rank, world, bs):
        d = BlockData({"synthetic": True}, 17, V, "train", torch.device("cpu"), 3)
        d.rank, d.world = rank, world
        return [d.batch(bs) for _ in range(3)]
    one = draws(0, 1, 6)
    for world in (2, 3):
        parts = [draws(r, world, 6 // world) for r in range(world)]
        for i in range(3):
            assert torch.equal(torch.cat([p[i] for p in parts]), one[i])


def test_blockdata_reads_every_row_once_per_epoch_and_resumes_mid_stream(tmp_path):
    """Rows without replacement: each epoch is one permutation of every row, the next epoch another; a reader
    started at pos = rows already drawn continues the same stream (resume). uint16 ids above int16 survive."""
    import numpy as np
    R, L = 50, 4
    (np.arange(R * L, dtype=np.uint16) + 40000).tofile(tmp_path / "t.bin")  # row r = tokens 40000 + 4r ..
    cfg = {"train_bin": str(tmp_path / "t.bin"), "val_bin": str(tmp_path / "t.bin")}
    rows = lambda d, n: [(int(r[0]) - 40000) // L for _ in range(n) for r in d.batch(7)]  # noqa: E731
    got = rows(BlockData(cfg, L, 65536, "train", torch.device("cpu"), 3), 15)  # 105 rows: 2 epochs + 5
    assert sorted(got[:R]) == sorted(got[R : 2 * R]) == list(range(R)) and got[:R] != got[R : 2 * R]
    resumed = BlockData(cfg, L, 65536, "train", torch.device("cpu"), 3)
    resumed.pos = 6 * 7  # 6 steps of 7 rows done
    assert rows(resumed, 9) == got[42:]


def test_two_lanes_of_one_seed_draw_every_source_from_step_1_and_match_until_the_shorter_decays(tmp_path):
    """DEV round 22 on kaen-data-v2, whose train.bin holds its sources one after the other (english, python, thai,
    thai_web): one permutation of every row from the first step, so 10% of the run already draws each source at its
    share; two lanes of one seed (7161 / 28644 steps) read the same rows at the same LR until the shorter one decays."""
    import numpy as np
    L, share = 4, {1: 3910, 2: 2530, 3: 1650, 4: 1900}  # rows per source, as v2's 39.1 / 25.3 / 16.5 / 19.0%
    np.concatenate([np.full(n * L, s, dtype=np.uint16) for s, n in share.items()]).tofile(tmp_path / "t.bin")
    cfg = {"train_bin": str(tmp_path / "t.bin"), "val_bin": str(tmp_path / "t.bin")}
    lane = lambda: BlockData(cfg, L, 65536, "train", torch.device("cpu"), 1338)  # noqa: E731
    a, b = lane(), lane()
    first = [a.batch(32) for _ in range(31)]  # 992 rows: ~10% of the file, as gpu0's 7161 steps of v2's 74,329
    assert all(torch.equal(x, b.batch(32)) for x in first)
    src = torch.cat(first)[:, 0].tolist()
    assert len(set(src[:32])) == 4  # the first step already mixes every source
    for s, n in share.items():
        assert abs(src.count(s) / len(src) - n / sum(share.values())) < 0.04, (s, src.count(s))
    tc = {"warmup_steps": 100, "lr": 1.5e-3, "min_lr": 1.5e-4, "schedule": "wsd", "decay_frac": 0.2}
    f0, f1 = lr_lambda({**tc, "max_steps": 7161}), lr_lambda({**tc, "max_steps": 28644})
    assert all(f0(s) == f1(s) for s in range(5730)) and f0(5730) < f1(5730) == 1.0  # gpu0 decays from 7161 - 1432


def test_train_rows_in_ram_as_round_22_and_train_sources_cut_by_the_manifest(tmp_path):
    """DEV round 23: the train rows are a copy in RAM at 2 bytes a token (not a mapping of the file), the whole
    file cut exactly as in round 22; data.train_sources keeps some sources of a kaen-data-v2 train.bin, each cut into
    rows on its own by manifest.json, so no row spans two sources; val ignores it."""
    import numpy as np
    L, sizes = 4, {"english": 41, "python": 30, "thai": 17, "thai_web": 26}  # no source a whole number of rows
    tokens = np.concatenate([np.full(n, i + 1, dtype=np.uint16) for i, n in enumerate(sizes.values())])
    tokens.tofile(tmp_path / "train.bin")
    with open(tmp_path / "manifest.json", "w") as f:
        json.dump({"train_order": list(sizes), "sources": {s: {"train_tokens": n} for s, n in sizes.items()}}, f)
    cfg, cpu = {"train_bin": str(tmp_path / "train.bin"), "val_bin": str(tmp_path / "train.bin")}, torch.device("cpu")
    whole = BlockData(cfg, L, 65536, "train", cpu, 1338)
    pick = BlockData({**cfg, "train_sources": ["thai", "english"]}, L, 65536, "train", cpu, 1338)
    val = BlockData({**cfg, "train_sources": ["thai"]}, L, 65536, "val", cpu, 1338)
    (tmp_path / "train.bin").write_bytes(bytes(2 * 114))  # zeros: rows still mapped to the file would read them
    ref = torch.from_numpy(tokens.astype(np.int16))[: 114 // L * L].view(-1, L)  # round 22's rows, across sources
    assert whole.blocks.dtype == torch.int16 and torch.equal(whole.blocks, ref) and torch.equal(val.blocks, ref)
    assert whole.batch(32).dtype == torch.long  # cast per batch
    assert pick.blocks.dtype == torch.int16 and bool((pick.blocks == pick.blocks[:, :1]).all())  # one source a row
    assert pick.blocks[:, 0].tolist() == [1] * (41 // L) + [3] * (17 // L)  # manifest order, whole rows only
    assert sorted(pick.batch(len(pick.blocks))[:, 0].tolist()) == [1] * 10 + [3] * 4  # an epoch draws just those
    tokens.tofile(tmp_path / "train.bin")
    with pytest.raises(AssertionError, match=r"data.train_sources \['thai', 'web'\]"):
        BlockData({**cfg, "train_sources": ["thai", "web"]}, L, 65536, "train", cpu, 1338)


def _free_port() -> int:
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        return sk.getsockname()[1]


def _train(tmp_path, name: str, world: int, batch: int, *extra: str, ok: bool = True, script: str = ""):
    """Run scripts/train_ar_baseline.py (or `script`, which takes its arguments) on CPU (CUDA hidden) as `world`
    torchrun-style ranks over gloo; tiny MTPLM on synthetic data, 4 steps. Returns (final checkpoint,
    metrics.jsonl records, rank 0's log); with ok=False the run must fail: returns rank 0's stderr."""
    out = tmp_path / name
    root = os.path.join(os.path.dirname(__file__), "..")
    cmd = [sys.executable, script or os.path.join(root, "scripts", "train_ar_baseline.py"), "--config",
           os.path.join(root, "configs", "mtp_mini_fast.yaml"), "--set", "data.synthetic=true",
           "model.vocab_size=64", "model.d_model=32", "model.n_layers=2", "model.n_heads=4", "model.n_kv_heads=2",
           "model.max_seq_len=64", "model.ce_chunk=16", "model.mtp_ce_frac=1.0", "train.seq_len=16",
           f"train.batch_size={batch}", "train.max_steps=4", "train.warmup_steps=1", "train.log_every=1",
           "train.eval_every=2", f"train.out_dir={out}", *extra]  # extra --set items come last: they win
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONIOENCODING": "utf-8", "USE_LIBUV": "0",
           "KAEN_DDP_BACKEND": "gloo", "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(_free_port())}
    procs = [subprocess.Popen(cmd, env={**env, "RANK": str(r), "LOCAL_RANK": str(r), "WORLD_SIZE": str(world)}
                              if world > 1 else env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                              encoding="utf-8") for r in range(world)]
    outs = [pr.communicate(timeout=300) for pr in procs]
    if not ok:
        assert all(pr.returncode != 0 for pr in procs), outs
        return outs[0][1]
    assert all(pr.returncode == 0 for pr in procs), outs
    logs = [o for o, _ in outs]
    assert logs[1:] == [""] * (world - 1), outs  # only rank 0 prints (stderr: c10d warnings are fine)
    with open(out / "metrics.jsonl", encoding="utf-8") as f:
        return torch.load(out / "ckpt.pt", weights_only=False), [json.loads(line) for line in f], logs[0]


@pytest.mark.slow  # trains in subprocesses (~30 s): pytest -m slow, or the Kaggle CPU notebook
@pytest.mark.parametrize("extra", [(), ("model.mtp_depth=0", "model.adaptive_cutoffs=[8, 24]")], ids=["mtp", "adaptive"])
def test_ddp_two_ranks_equal_one_process_with_the_global_batch(tmp_path, extra):
    """2 gloo ranks x 2 rows = 1 process x 4 rows: same rows per step (BlockData slices), averaged gradients,
    the same losses, eval (sharded over ranks, all-reduced) and weights; one metrics file, a checkpoint
    without DDP's module. prefix. adaptive: a tail cluster with no target on a rank still syncs (zero grads)."""
    ck1, rec1, _ = _train(tmp_path, "single", 1, 4, *extra)
    ck2, rec2, log2 = _train(tmp_path, "ddp", 2, 2, *extra)
    assert "x 2 rank(s)" in log2 and "8 tokens/step" not in log2
    assert [r.keys() for r in rec1] == [r.keys() for r in rec2]  # same records, written once
    for r1, r2 in zip(rec1, rec2):
        for k in r1:
            if k not in ("step", "train_time"):
                assert r2[k] == pytest.approx(r1[k], rel=1e-4, abs=1e-6), (r1["step"], k)
    assert ck2["model"].keys() == ck1["model"].keys() and not any(k.startswith("module.") for k in ck2["model"])
    for k, v in ck1["model"].items():
        torch.testing.assert_close(ck2["model"][k], v, atol=1e-4, rtol=1e-3, msg=k)


BATCH_LOG = """import json, os, sys
sys.path.insert(0, {scripts!r})
import train_ar_baseline as t
rows, init, batch = [], t.BlockData.__init__, t.BlockData.batch
def _init(self, cfg, row_len, vocab_size, split, *a):
    init(self, cfg, row_len, vocab_size, split, *a)
    self.split = split
def _batch(self, n):
    x = batch(self, n)
    if self.split == "train":
        rows.append(x.tolist())
    return x
t.BlockData.__init__, t.BlockData.batch = _init, _batch
t.main()
out = next(a.split("=", 1)[1] for a in sys.argv if a.startswith("train.out_dir="))
json.dump(rows, open(os.path.join(out, "batches.json"), "w"))
"""


@pytest.mark.slow  # trains in subprocesses (~30 s): pytest -m slow, or the Kaggle CPU notebook
def test_ar_and_mtp_runs_of_one_seed_train_on_the_same_batches(tmp_path):
    """DEV compares an AR lane with an MTP lane of the same seed: both must read the same rows in the same order.
    The sampler's permutation has its own generator, so MTP's extra global RNG use (its modules' init, the
    mtp_ce_frac randperm) cannot move the data; a second seed must."""
    driver = tmp_path / "batch_log.py"
    driver.write_text(BATCH_LOG.format(scripts=os.path.join(os.path.dirname(__file__), "..", "scripts")))
    g = torch.Generator().manual_seed(17)
    for split in ("train", "val"):
        torch.randint(1, 64, (4000,), generator=g).to(torch.int16).numpy().tofile(tmp_path / f"{split}.bin")
    data = ["data.synthetic=false", f"data.train_bin={tmp_path / 'train.bin'}", f"data.val_bin={tmp_path / 'val.bin'}",
            "train.max_steps=6"]
    runs = {"ar": ["model.mtp_depth=0"], "mtp": ["model.mtp_depth=2", "model.mtp_vocab=16"],
            "mtp_f05": ["model.mtp_depth=2", "model.mtp_ce_frac=0.5"], "seed2": ["model.mtp_depth=0", "train.seed=7"]}
    got = {}
    for name, extra in runs.items():
        _train(tmp_path, name, 1, 4, *data, *extra, script=str(driver))
        got[name] = json.loads((tmp_path / name / "batches.json").read_text())
    assert len(got["ar"]) == 6 and got["mtp"] == got["ar"] and got["mtp_f05"] == got["ar"]
    assert got["seed2"] != got["ar"]


@pytest.mark.slow  # trains in subprocesses (~30 s): pytest -m slow, or the Kaggle CPU notebook
def test_resume_continues_from_the_rolling_checkpoint(tmp_path):
    ck, _, _ = _train(tmp_path, "run", 1, 4, "--resume")  # no checkpoint yet: starts at step 1
    assert ck["step"] == 4 and "scaler" in ck and ck["train_time"] > 0
    ck2, rec, log = _train(tmp_path, "run", 1, 4, "--resume", "--set", "train.max_steps=6")
    assert "[resume]" in log and "at step 4" in log and ck2["step"] == 6
    assert [r["step"] for r in rec if "val/loss" in r] == [2, 4, 6]  # appended to the same metrics file
    ck3, _, _ = _train(tmp_path, "steps", 1, 4, "train.save_steps=[3]")
    small = torch.load(tmp_path / "steps" / "ckpt_3.pt", weights_only=False)  # extra checkpoints: weights only
    assert small["step"] == 3 and "optimizer" not in small and small["model"].keys() == ck3["model"].keys()
    # --resume refuses a checkpoint it would misuse: another model config (here only the loss) or weights only
    err = _train(tmp_path, "run", 1, 4, "--resume", "--set", "train.max_steps=6", "model.mtp_lambda=0.5", ok=False)
    assert "weights-only or has another model config" in err, err
    (tmp_path / "w").mkdir()
    torch.save(small, tmp_path / "w" / "ckpt.pt")
    assert "weights-only or has another model config" in _train(tmp_path, "w", 1, 4, "--resume", ok=False)


@pytest.mark.slow  # trains in subprocesses (~30 s): pytest -m slow, or the Kaggle CPU notebook
def test_stop_at_ends_every_rank_at_one_step_and_resume_finishes(tmp_path):
    """--stop-at UNIX_TIME (a Kaggle session's end): at the first log step past it every rank stops, rank 0 saves a
    resumable ckpt.pt there after a val eval, and the next session's --resume runs on to max_steps."""
    ck, rec, log = _train(tmp_path, "run", 2, 2, "--resume", "--set", "train.max_steps=6", "--stop-at", "1")
    assert "[stop]" in log and ck["step"] == 1 and "optimizer" in ck and "scaler" in ck, log
    assert [r["step"] for r in rec if "val/loss" in r] == [1]
    ck2, rec2, log2 = _train(tmp_path, "run", 2, 2, "--resume", "--set", "train.max_steps=6")
    assert "at step 1" in log2 and "[stop]" not in log2 and ck2["step"] == 6
    assert [r["step"] for r in rec2 if "val/loss" in r] == [1, 2, 4, 6]  # appended to the same metrics file


@pytest.mark.slow  # trains in subprocesses (~30 s): pytest -m slow, or the Kaggle CPU notebook
def test_trainer_trains_mtp_heads_on_a_frozen_ar_checkpoint(tmp_path):
    """train.init_from (an AR checkpoint) + train.freeze_trunk: the run's checkpoint keeps every AR weight bit for
    bit, adds MTP modules, its optimizer holds only them, and every eval reports the AR model's own val loss."""
    g = torch.Generator().manual_seed(15)
    for split in ("train", "val"):
        torch.randint(1, 64, (4000,), generator=g).to(torch.int16).numpy().tofile(tmp_path / f"{split}.bin")
    data = ["data.synthetic=false", f"data.train_bin={tmp_path / 'train.bin'}", f"data.val_bin={tmp_path / 'val.bin'}"]
    ar, rec_ar, _ = _train(tmp_path, "ar", 1, 4, *data, "model.mtp_depth=0")
    heads = ["model.mtp_depth=2", "model.mtp_vocab=16", "train.freeze_trunk=true"]
    ck, rec, log = _train(tmp_path, "heads", 1, 4, *data, *heads, f"train.init_from={tmp_path / 'ar' / 'ckpt.pt'}")
    assert "[init]" in log and "trunk frozen" in log and "every trunk weight loaded, MTP heads 1, 2 fresh" in log
    assert all(torch.equal(ck["model"][k], v) for k, v in ar["model"].items())
    assert {k.split(".")[1] for k in ck["model"].keys() - ar["model"].keys()} == {"0", "1"}  # mtp.0.*, mtp.1.*
    assert all(g["mtp"] for g in ck["optimizer"]["param_groups"])
    ar_val = [r["val/loss"] for r in rec_ar if "val/loss" in r][-1]
    evs = [r for r in rec if "val/loss" in r]
    assert [r["step"] for r in evs] == [2, 4] and all(r["val/loss"] == ar_val and "val/mtp2_sl_loss" in r for r in evs)
    assert all("train/loss" in r for r in rec if "val/loss" not in r)
    err = _train(tmp_path, "bad", 1, 4, *data, *heads, ok=False)
    assert "train.freeze_trunk needs train.init_from" in err, err


@pytest.mark.slow  # trains in subprocesses (~20 s): pytest -m slow, or the Kaggle CPU notebook
def test_trainer_builds_the_decode_shortlist_for_mtp_vocab_and_eval_vocab(tmp_path):
    """The trainer's shortlist is frequency_shortlist(token_counts(train.bin)), the one bench_mtp_decode.py
    --draft-vocab builds; mtp_vocab trains the head on it, eval_vocab only adds val/mtp1_sl_*. The checkpoints
    rebuild the way the bench does (MTPLM(**config), strict load)."""
    from kaen.utils.shortlist import frequency_shortlist, token_counts
    g = torch.Generator().manual_seed(15)
    for split in ("train", "val"):  # skewed ids, so the top 16 cover a clear share
        (torch.randint(1, 64, (4000,), generator=g) % torch.randint(8, 64, (4000,), generator=g) + 1).to(
            torch.int16).numpy().tofile(tmp_path / f"{split}.bin")
    counts = token_counts(str(tmp_path / "train.bin"), 64)
    share = f"{counts[frequency_shortlist(counts, 16)].sum() / counts.sum():.1%}"
    data = ["data.synthetic=false", f"data.train_bin={tmp_path / 'train.bin'}", f"data.val_bin={tmp_path / 'val.bin'}",
            "model.mtp_depth=1"]
    for name, extra, note in [("sl", ["model.mtp_vocab=16"], "MTP head CE on it"),
                              ("ev", ["train.eval_vocab=16"], "eval only")]:
        ck, rec, log = _train(tmp_path, name, 1, 4, *data, *extra)
        assert f"[mtp] shortlist top 16: {share} of train tokens | {note}" in log, log
        assert "top-16 loss" in log
        ev = [r for r in rec if "val/loss" in r]
        assert ev and all({"val/mtp1_loss", "val/mtp1_sl_loss", "val/mtp1_sl_acc"} <= r.keys() for r in ev)
        model = MTPLM(**ck["config"]["model"])
        model.load_state_dict(strip_prefix(ck["model"]))  # strict: the shortlist buffers aren't saved
    err = _train(tmp_path, "two", 1, 4, *data, "model.mtp_vocab=16", "train.eval_vocab=8", ok=False)
    assert "mtp_vocab and train.eval_vocab differ" in err, err
