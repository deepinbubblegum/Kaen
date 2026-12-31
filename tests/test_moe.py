"""model.moe_experts: trunk blocks swap the dense SwiGLU for blocks.MoE (top_k of n_experts SwiGLU experts per
token, DeepSeek-V3 routing with a bias-only load balance), so a token costs the dense FLOPs while the layer holds
n_experts / top_k times the weights."""
import os
import sys

import pytest
import torch

import torch.nn.functional as F

from kaen.models.blocks import MoE, SwiGLU, swiglu_hidden
from kaen.models.mtp_graph import StaticDecoder
from kaen.utils.muon import Muon

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import scoreboard as sb  # noqa: E402
from test_mtp import V, _train, needs_cuda, tiny  # noqa: E402
from train_ar_baseline import make_optimizer  # noqa: E402

TC = {"weight_decay": 0.1, "lr": 1e-2, "betas": [0.9, 0.95], "fused_adamw": False, "muon_ns_dtype": "fp32"}


def expert(m, e, x):
    """Expert e of MoE m on x: a SwiGLU with the e-th of the stacked weights."""
    return m.w_down[e] @ (F.silu(m.w_gate[e] @ x) * (m.w_up[e] @ x))


def moe(dim=16, E=4, k=2, bias=None):
    torch.manual_seed(0)
    m = MoE(dim, E, k)
    if bias is not None:
        m.bias.copy_(torch.tensor(bias))
    return m


def test_matches_a_per_token_reference():
    """Each token: its top_k experts by sigmoid affinity + bias, outputs weighted by the chosen affinities (without
    the bias) renormalized to sum 1. The bias changes which experts run, never their weights."""
    m = moe(bias=[0.0, 0.3, -0.2, 0.1])
    x = torch.randn(2, 5, 16)
    out = m(x)
    ref = torch.zeros_like(x)
    for i in range(2):
        for j in range(5):
            s = torch.sigmoid(m.router(x[i, j]))
            top = (s + m.bias).topk(2).indices
            for e in top:
                ref[i, j] += s[e] / s[top].sum() * expert(m, e, x[i, j])
    torch.testing.assert_close(out, ref)
    plain = moe()  # same seed, same weights, bias 0: another choice of experts somewhere
    assert not torch.allclose(plain(x), out)


def test_default_hidden_keeps_the_dense_flops_per_token():
    """hidden_dim 0: dense hidden // top_k (d384: 1024 // 2 = 512), so top_k experts hold the dense SwiGLU's
    weights; idle_params is the rest, (E - k) / E of the experts."""
    m = MoE(384, 8, 2)
    dense = sum(p.numel() for p in SwiGLU(384).parameters())
    assert swiglu_hidden(384) == 1024 and m.w_up.shape == (8, 512, 384) and m.w_down.shape == (8, 384, 512)
    experts = m.w_gate.numel() + m.w_up.numel() + m.w_down.numel()
    assert experts == 4 * dense and m.idle_params() == experts * 6 // 8 == 3 * dense


def test_every_expert_gets_a_gradient_even_with_no_tokens():
    """A bias that sends every token to experts 0 and 1: experts 2 and 3 run on 0 rows, so their weights get a zero
    gradient rather than none (every rank all-reduces every expert's grad); the router learns through the weights."""
    m = moe(bias=[10.0, 10.0, 0.0, 0.0])
    m(torch.randn(3, 4, 16)).square().sum().backward()
    assert all(p.grad is not None for p in m.parameters())
    stacked = (m.w_gate, m.w_up, m.w_down)
    assert all(p.grad[2:].abs().sum() == 0 and p.grad[e].abs().sum() > 0 for p in stacked for e in (0, 1))
    assert m.router.weight.grad.abs().sum() > 0


def test_gradients_match_the_per_token_reference():
    """The experts' own backward (weights cast again there, not kept from forward) against autograd through the
    per-token reference, in fp64: the input, the router and each stacked weight."""
    m = moe(bias=[0.0, 0.3, -0.2, 0.1]).double()
    x = torch.randn(2, 5, 16, dtype=torch.float64, requires_grad=True)
    c = torch.randn(2, 5, 16, dtype=torch.float64)
    (m(x) * c).sum().backward()
    got = [x.grad] + [p.grad for p in m.parameters()]
    x.grad = None
    m.zero_grad(set_to_none=True)
    ref = 0
    for i in range(2):
        for j in range(5):
            s = torch.sigmoid(m.router(x[i, j]))
            top = (s + m.bias).topk(2).indices
            ref = ref + sum(s[e] / s[top].sum() * expert(m, e, x[i, j]) @ c[i, j] for e in top)
    ref.backward()
    for g, r in zip(got, [x.grad] + [p.grad for p in m.parameters()]):
        torch.testing.assert_close(g, r)


def test_experts_keep_no_16bit_copy_of_their_weights_for_backward():
    """Under autocast the experts multiply 16-bit copies of their weights. Backward makes them again, so forward
    keeps none of them: at 1B params the copies held ~1.9 GB of a T4's 15 GB from forward to backward."""
    m = moe(dim=32, E=8)
    x = torch.randn(2, 3, 32, requires_grad=True)
    saved = {}

    def pack(t):
        if t.dtype == torch.bfloat16:
            saved[t.untyped_storage().data_ptr()] = t.untyped_storage().nbytes()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t), torch.autocast("cpu", torch.bfloat16):
        y = m(x)
    weights = 2 * sum(p.numel() for p in (m.w_gate, m.w_up, m.w_down))
    assert sum(saved.values()) < weights / 4, (sum(saved.values()), weights)
    y.float().sum().backward()
    assert all(p.grad is not None and p.grad.dtype == torch.float32 for p in m.parameters())


def test_update_bias_moves_toward_the_less_loaded_experts():
    """Training forwards count tokens per expert; update_bias adds rate to experts below the mean load, takes it
    from those above, and starts a new count. Eval forwards count nothing."""
    m = moe(bias=[1.0, 1.0, 0.0, 0.0])
    m.eval()
    m(torch.randn(2, 8, 16))
    assert m.load.sum() == 0
    m.train()
    m(torch.randn(2, 8, 16))
    assert m.load.tolist() == [16, 16, 0, 0]
    m.update_bias(0.01)
    torch.testing.assert_close(m.bias, torch.tensor([0.99, 0.99, 0.01, 0.01]))
    assert m.load.sum() == 0
    m.update_bias(0.01)  # nothing counted since: no step
    torch.testing.assert_close(m.bias, torch.tensor([0.99, 0.99, 0.01, 0.01]))


def test_mtplm_moe_trunk_dense_mtp_heads_and_checkpointing():
    """moe_experts: every trunk block's mlp is a MoE, the MTP modules stay dense; the bias is saved (routing depends
    on it), the load is not; grad_checkpoint recomputes the same routing, so every gradient matches."""
    model = tiny(2, moe_experts=4)
    assert all(isinstance(b.mlp, MoE) for b in model.layers)
    assert all(isinstance(m.block.mlp, SwiGLU) for m in model.mtp)
    sd = model.state_dict()
    assert "layers.0.mlp.bias" in sd and "layers.0.mlp.load" not in sd
    grads = []
    for ckpt in (False, True):
        model = tiny(0, moe_experts=4)
        model.grad_checkpoint = ckpt
        ids = torch.randint(0, V, (2, 16), generator=torch.Generator().manual_seed(0))
        model(ids)[0].backward()
        grads.append({n: p.grad for n, p in model.named_parameters()})
    assert all(torch.allclose(grads[0][n], grads[1][n], atol=1e-6) for n in grads[0])
    assert grads[0]["layers.1.mlp.router.weight"].abs().sum() > 0


def test_scaled_residual_init_scales_every_expert():
    plain, scaled = tiny(0, moe_experts=4), tiny(0, moe_experts=4, scaled_residual_init=True)
    a, b = plain.layers[0].mlp, scaled.layers[0].mlp
    torch.testing.assert_close(b.w_down, a.w_down * 4 ** -0.5)
    torch.testing.assert_close(b.w_up, a.w_up)


def test_experts_and_router_on_muon_bias_not_a_parameter():
    model = tiny(0, moe_experts=4)
    adamw, muon = make_optimizer(model, {**TC, "optimizer": "muon"})
    on_muon = {id(p) for g in muon.param_groups for p in g["params"]}
    blk = model.layers[0].mlp
    assert {id(p) for p in blk.parameters()} <= on_muon
    assert all(b is not blk.bias for b in model.parameters())
    _, muon3 = make_optimizer(model, {**TC, "optimizer": "muon", "muon_expert_ns_steps": 3})
    steps = {id(p): g["ns_steps"] for g in muon3.param_groups for p in g["params"]}
    assert steps.keys() == on_muon and all(steps[id(p)] == (3 if p.dim() == 3 else 5) for p in model.parameters()
                                           if id(p) in steps)
    assert steps[id(blk.w_gate)] == 3 and steps[id(blk.router.weight)] == 5
    assert {g["ns_steps"] for g in muon.param_groups} == {5}  # the default


def test_muon_steps_each_stacked_expert_as_its_own_matrix():
    """A 3D [E, rows, cols] weight on Muon gets exactly the update of E separate 2D weights with the same grads."""
    torch.manual_seed(0)
    w3 = torch.nn.Parameter(torch.randn(3, 8, 5))
    w0, w2 = w3.detach().clone(), [torch.nn.Parameter(w3.detach()[i].clone()) for i in range(3)]
    g = torch.randn(3, 8, 5)
    w3.grad = g.clone()
    for i, p in enumerate(w2):
        p.grad = g[i].clone()
    for ps in ([w3], w2):
        Muon(ps, lr=0.02, ns_dtype=torch.float32).step()
    torch.testing.assert_close(w3.detach(), torch.stack([p.detach() for p in w2]))
    assert not torch.allclose(w3.detach(), w0)  # it moved


def test_scoreboard_counts_only_the_routed_experts():
    """With the default hidden, a MoE model multiplies a token by the dense model's weights plus the routers."""
    dense, m = tiny(0), tiny(0, moe_experts=4)
    used_dense = sb.compute_params(dense, dense.lm_head.weight)[1]
    total, used = sb.compute_params(m, m.lm_head.weight)
    assert used == used_dense + sum(b.mlp.router.weight.numel() for b in m.layers)
    assert total > sum(p.numel() for p in dense.parameters())


def test_moe500m_config_is_497m_at_100m_per_token():
    """configs/kaen_moe500m_t4x2.yaml: the user's 500M model (MoE, 2026-12-31), 256 rows of 256 tokens a step."""
    from train_ar_baseline import build_model, load_config
    cfg = load_config(os.path.join(sb.ROOT, "configs", "kaen_moe500m_t4x2.yaml"), [])
    with torch.device("meta"):
        m = build_model(cfg["model"])
    total, used = sb.compute_params(m, m.lm_head.weight)
    assert (round(total / 1e6, 1), round(used / 1e6, 1)) == (497.2, 100.8)
    tc = cfg["train"]
    assert tc["batch_size"] * tc["grad_accum"] * tc["seq_len"] == 65536 and tc["seq_len"] == 256
    assert tc["amp_dtype"] == "auto"


def test_moe1b_config_is_1b_at_the_500m_per_token():
    """configs/kaen_moe1b_t4x2.yaml: the user's 1B (2026-12-31). The 500M's trunk with 34 experts per block in place
    of 16: 1.007B params, and a token costs what it costs in the 500M. 8 rows per forward and bf16 Muon momentum
    keep it inside a T4's 15 GB."""
    from train_ar_baseline import build_model, load_config
    cfg = load_config(os.path.join(sb.ROOT, "configs", "kaen_moe1b_t4x2.yaml"), [])
    with torch.device("meta"):
        m = build_model(cfg["model"])
    total, used = sb.compute_params(m, m.lm_head.weight)
    assert (round(total / 1e6, 1), round(used / 1e6, 1)) == (1007.0, 101.0)
    m500 = load_config(os.path.join(sb.ROOT, "configs", "kaen_moe500m_t4x2.yaml"), [])["model"]
    assert {**cfg["model"], "moe_experts": 16} == m500
    tc = cfg["train"]
    assert tc["batch_size"] == 8 and tc["batch_size"] * tc["grad_accum"] * tc["seq_len"] == 65536
    assert tc["muon_momentum_dtype"] == "bf16" and tc["optimizer"] == "muon"


@pytest.mark.slow  # trains in subprocesses (~30 s): pytest -m slow, or the Kaggle CPU notebook
def test_two_ranks_balance_the_experts_on_the_global_load(tmp_path):
    """2 ranks x 2 rows = 1 process x 4 rows with MoE too: the ranks add up their expert loads before update_bias,
    so every rank keeps the one process's bias and routing (DDP broadcast rank 0's buffers: half the rows)."""
    moe_ = ["model.moe_experts=4", "model.mtp_depth=0", "train.max_steps=6"]
    ck1, rec1, _ = _train(tmp_path, "one", 1, 4, *moe_)
    ck2, rec2, _ = _train(tmp_path, "two", 2, 2, *moe_)
    for l in range(2):
        torch.testing.assert_close(ck2["model"][f"layers.{l}.mlp.bias"], ck1["model"][f"layers.{l}.mlp.bias"])
    assert [r["train/loss"] for r in rec2 if "train/loss" in r] == pytest.approx(
        [r["train/loss"] for r in rec1 if "train/loss" in r], rel=1e-4)


def test_round32_lanes_share_their_token_blocks():
    """Round 32's two lanes on the 500M config: AR with 11 blocks, block 0 dense (moe_dense_first 1), vs NCM with a
    dense encoder block, 2 dense main blocks over chunks and 10 MoE decoder blocks. Same token blocks; NCM adds the
    concept path only."""
    from train_ar_baseline import build_model, load_config
    path = os.path.join(sb.ROOT, "configs", "kaen_moe500m_t4x2.yaml")
    ar = load_config(path, ["model.n_layers=11", "model.moe_dense_first=1"])["model"]
    ncm = load_config(path, ["model.ncm_chunk=4", "model.ncm_enc=1", "model.n_layers=2", "model.ncm_dec=10"])["model"]
    with torch.device("meta"):
        a, n = build_model(ar), build_model(ncm)
    kinds = lambda blocks: ["moe" if isinstance(b.mlp, MoE) else "dense" for b in blocks]  # noqa: E731
    assert kinds(a.layers) == ["dense"] + ["moe"] * 10
    assert kinds(n.layers["enc"]) + kinds(n.layers["dec"]) == kinds(a.layers)
    assert kinds(n.layers["main"]) == ["dense"] * 2
    assert {b.mlp.n_experts for b in n.layers["dec"]} == {16} and n.layers["dec"][0].mlp.top_k == 2
    with pytest.raises(AssertionError, match="moe_dense_first"):
        build_model({**ncm, "moe_dense_first": 1})


def test_static_decoder_refuses_moe():
    with pytest.raises(AssertionError, match="MoE"):
        StaticDecoder(tiny(0, moe_experts=4).eval(), 8, cuda_graph=False)


@needs_cuda
def test_fp16_autocast_output_is_fp32_and_close():
    """Under fp16 autocast the experts run in fp16, the mixing in fp32, and the output keeps the residual's fp32."""
    m = moe().cuda()
    x = torch.randn(4, 8, 16, device="cuda")
    with torch.autocast("cuda", torch.float16):
        y = m(x)
    assert y.dtype == torch.float32
    torch.testing.assert_close(y, m(x), atol=2e-3, rtol=2e-2)


@pytest.mark.slow  # trains in subprocesses (~30 s): pytest -m slow, or the Kaggle CPU notebook
def test_trainer_moe_on_two_ranks(tmp_path):
    """--set model.moe_experts=4 on 2 CPU ranks: the run ends (no rank waits on an unused expert), logs
    the per-token params and the bias spread, and the checkpoint's bias has moved off zero."""
    ck, _, log = _train(tmp_path, "moe", 2, 2, "model.moe_experts=4", "model.mtp_depth=0")
    assert "per token (MoE: 4 experts, top 2)" in log and "[moe] routing bias max - min per block: 0 " in log, log
    assert any(ck["model"][f"layers.{l}.mlp.bias"].abs().sum() > 0 for l in range(2))
