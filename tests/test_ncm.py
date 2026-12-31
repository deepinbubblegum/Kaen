"""kaen.models.ncm.HierarchicalNCM: no leak of later tokens or of other rows, gradients everywhere (z_scale
included), extreme chunkings (the cap on chunks per row), and the ratio loss's minimum at 1 / chunk."""
import json
import os
import sys

import pytest
import torch
import torch.nn.functional as F

sys.path[:0] = [os.path.join(os.path.dirname(__file__), ".."), os.path.join(os.path.dirname(__file__), "..", "scripts"),
                os.path.dirname(__file__)]
import eval_full_val  # noqa: E402
from kaen.models.ncm import HierarchicalNCM, ncm_greedy, ratio_loss  # noqa: E402
from kaen.models.ncm_graph import NCMStaticDecoder  # noqa: E402
from test_mtp import _train  # noqa: E402

V, T = 64, 16


def tiny(seed: int = 0, vr: bool = False) -> HierarchicalNCM:
    torch.manual_seed(seed)
    return HierarchicalNCM(V, 32, 4, 2, enc_layers=1, main_layers=2, dec_layers=1, max_seq_len=64, value_residual=vr)


@pytest.mark.parametrize("vr", [False, True])
def test_causal(vr):
    """The output at positions <= t ignores the tokens after t: boundaries, the cap, main and decoder."""
    model = tiny(vr=vr).eval()
    g = torch.Generator().manual_seed(1)
    x = torch.randint(0, V, (3, T), generator=g)
    h = model.hidden(x)
    for t in (3, 9):
        y = x.clone()
        y[:, t + 1 :] = torch.randint(0, V, (3, T - t - 1), generator=g)
        torch.testing.assert_close(model.hidden(y)[:, : t + 1], h[:, : t + 1], atol=1e-5, rtol=1e-5)


def test_rows_independent():
    """A row's outputs are the same alone as in a batch, one row of which has a chunk at every position."""
    model = tiny(vr=True).eval()
    g = torch.Generator().manual_seed(4)
    x = torch.randint(0, V, (5, T), generator=g)
    b = torch.rand(5, T, generator=g) < 0.2
    b[2] = True
    h = model.hidden(x, boundary=b)
    for r in range(5):
        torch.testing.assert_close(model.hidden(x[r : r + 1], boundary=b[r : r + 1]), h[r : r + 1], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("vr", [False, True])
def test_every_param_gets_grad(vr):
    model = tiny(vr=vr)
    ids = torch.randint(0, V, (4, T + 1), generator=torch.Generator().manual_seed(2))
    loss, acc = model(ids)
    loss.backward()
    assert torch.isfinite(loss) and 0 <= acc <= 1
    for n, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, n
    assert set(model.last) == {"main"} and set(model.stats) == {"tokens_per_chunk"}


@pytest.mark.parametrize("cap, k", [(1.25, 8), (4.0, T)])  # K = cap * T / chunk (4) rounded up to 8, at most T
def test_extreme_chunkings(cap, k):
    """Every position a boundary (the first K kept: chunks of 1, then one of T - K + 1) and only position 0 (one
    chunk per row): finite outputs, and in eval the loss is the CE alone."""
    model = tiny().eval()
    model.cap = cap
    ids = torch.randint(0, V, (2, T + 1), generator=torch.Generator().manual_seed(3))
    x = ids[:, :-1]
    for b, length in ((torch.ones(2, T, dtype=torch.bool), T / k), (torch.arange(T).expand(2, T) == 0, float(T))):
        assert torch.isfinite(model.hidden(x, boundary=b)).all()
        loss, _ = model(ids, boundary=b)
        assert torch.isfinite(loss) and loss == model.last["main"][0] and model.stats["tokens_per_chunk"] == length
        assert model._trunk(x, boundary=b)[2].sum(1).tolist() == [min(k, int(T / length))] * 2


def test_ratio_loss_min_at_target():
    f = torch.linspace(0.05, 0.95, 19)
    assert abs(f[ratio_loss(f, f, 4.0).argmin()].item() - 0.25) < 1e-6


@pytest.mark.parametrize("enc_identity, cap", [(False, 1.25), (True, 0.5), (True, 4.0)])
def test_greedy_matches_forward(enc_identity, cap):
    """ncm_greedy (KV caches, main only at new chunks) = the argmax of a full forward over prompt + output[:-1], with
    as many chunks. enc_identity: the encoder adds nothing, so neighbours' cos ~ 0 and a random prompt has many chunks
    (cap 0.5: more than K = 8, the cap drops some)."""
    torch.manual_seed(0)
    model = HierarchicalNCM(V, 32, 4, 2, enc_layers=1, main_layers=1, dec_layers=2, max_seq_len=64,
                            value_residual=True).eval()
    model.cap = cap
    if enc_identity:
        with torch.no_grad():
            for n, w in model.layers["enc"].named_parameters():
                if "norm" not in n and "lambda" not in n:
                    w.zero_()
    prompt = torch.randint(0, V, (1, 30), generator=torch.Generator().manual_seed(4))
    out, st = ncm_greedy(model, prompt, 20)
    seq = torch.cat([prompt, out[:, :-1]], 1)
    assert torch.equal(model.lm_head(model.hidden(seq)).argmax(-1)[:, 29:], out)
    assert st["chunks"] == int(model._trunk(seq)[2].sum()) > (st["K"] == 8) * 7, st


@pytest.mark.parametrize("graph", [False, pytest.param(True, marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA graphs need CUDA"))])
@pytest.mark.parametrize("enc_identity, cap, vr", [(False, 1.25, True), (True, 0.5, True), (True, 4.0, False)])
def test_static_decoder_equals_ncm_greedy(graph, enc_identity, cap, vr):
    """NCMStaticDecoder (fp32; on CUDA as captured graphs, the chunk flag read back per token) gives ncm_greedy's
    tokens and chunk count, at the chunkings of test_greedy_matches_forward (the cap too); one decoder, two prompts
    (the second reuses the graphs)."""
    torch.manual_seed(0)
    dev = "cuda" if graph else "cpu"
    model = HierarchicalNCM(V, 32, 4, 2, enc_layers=1, main_layers=1, dec_layers=2, max_seq_len=64,
                            value_residual=vr).eval()
    model.cap = cap
    if enc_identity:
        with torch.no_grad():
            for n, w in model.layers["enc"].named_parameters():
                if "norm" not in n and "lambda" not in n:
                    w.zero_()
    model = model.to(dev)
    dec = NCMStaticDecoder(model, 20, cuda_graph=graph)
    for seed in (4, 5):
        prompt = torch.randint(0, V, (1, 30), generator=torch.Generator().manual_seed(seed)).to(dev)
        ref, st_ref = ncm_greedy(model, prompt, 20)
        out, st = dec(prompt)
        assert torch.equal(out, ref) and st == {"chunks": st_ref["chunks"], "K": st_ref["K"]}, (out, ref, st, st_ref)


@pytest.mark.slow  # trains in a subprocess (~20 s): pytest -m slow, or the Kaggle CPU notebook
def test_trainer_and_eval_full_val(tmp_path, monkeypatch):
    """model.ncm_chunk > 0 through train_ar_baseline.py (Muon on its blocks), then eval_full_val.py on its
    checkpoint: build_model rebuilds it, and the full-val loss matches the trainer's last eval."""
    ck, recs, log = _train(tmp_path, "ncm", 1, 2, "model.ncm_chunk=2", "model.ncm_enc=1", "model.ncm_dec=1",
                           "model.mtp_depth=0", "train.optimizer=muon", "model.value_residual=true")
    assert "[model] NCM (1 encoder + 2 main blocks over chunks of ~2 tokens + 1 decoder)" in log, log
    assert "[value residual] v_lambda (own v / v1) per block: 2 " in log and " | 3 " in log, log  # enc 0, main 0: none
    assert " | tokens_per_chunk " in log and " | tokens per chunk " in log, log
    final = [r for r in recs if "val/loss" in r][-1]
    assert final["step"] == 4 and "val/tokens_per_chunk" in final, final
    path = str(tmp_path / "ncm" / "ckpt.pt")
    monkeypatch.setattr(sys, "argv", ["eval_full_val.py", path, "--amp-dtype", "fp32", "--json", str(tmp_path / "e.json")])
    eval_full_val.main()
    got = json.load(open(tmp_path / "e.json"))[path]["val"]
    assert abs(got["val/loss"] - final["val/loss"]) < 1e-5, (got, final)


def test_plan_targets_are_the_mean_embedding_of_the_tokens_after_each_chunk_start():
    emb = torch.nn.Embedding(T + 1, 1)
    emb.weight.data = torch.arange(T + 1.0)[:, None]  # token i embeds as i
    ids = torch.arange(T + 1)[None]
    starts = torch.tensor([[0, 4, 12, 14, -1]])  # -1: a padded chunk slot
    got = HierarchicalNCM.plan_targets(emb, ids, starts, 4)[0, :, 0]
    torch.testing.assert_close(got, torch.tensor([2.5, 6.5, 14.5, 15.5, 0.0]))  # 14: only 15 and 16 exist


def test_plan_loss_adds_infonce_over_the_batch_chunks_and_leaves_eval_alone():
    torch.manual_seed(0)
    model = HierarchicalNCM(V, 32, 4, 2, enc_layers=1, main_layers=1, dec_layers=1, max_seq_len=64, plan_weight=0.5)
    ids = torch.randint(0, V, (4, T + 1), generator=torch.Generator().manual_seed(2))
    b = torch.zeros(4, T, dtype=torch.bool)
    b[:, ::4] = True  # 4 chunks a row: 16 candidates
    loss, _ = model(ids, boundary=b)
    nce, mi = model.stats["plan_nce"], model.stats["plan_mi"]
    loss.backward()
    assert model.plan["q"].weight.grad.abs().sum() > 0 and model.plan["t"].weight.grad.abs().sum() > 0
    model.plan_weight = 0.0
    base, _ = model(ids, boundary=b)
    torch.testing.assert_close(loss - base, 0.5 * nce)
    assert 0 < nce and torch.isclose(mi, torch.log(torch.tensor(16.0)) - nce)
    model.eval()
    ce, _ = model(ids, boundary=b)
    assert torch.isclose(ce, model.last["main"][0]) and "plan_nce" not in model.stats


def test_window_limits_the_token_blocks_to_recent_tokens():
    torch.manual_seed(0)
    m = HierarchicalNCM(V, 32, 4, 2, enc_layers=1, main_layers=1, dec_layers=1, max_seq_len=64, window=3).eval()
    m.z_scale.data.zero_()  # main's path off: only the windowed token blocks remain
    x = torch.randint(0, V, (2, T), generator=torch.Generator().manual_seed(1))
    y = x.clone()
    y[:, :8] = (y[:, :8] + 1) % V
    h, g = m.hidden(x), m.hidden(y)
    torch.testing.assert_close(g[:, 12:], h[:, 12:])  # 2 blocks of window 3 reach 4 tokens back: 8 + 4 = 12
    assert not torch.allclose(g[:, 11], h[:, 11])  # 11 still sees token 7
    with pytest.raises(AssertionError, match="window / pool"):
        ncm_greedy(m, x[:1, :4], 2)
    m.z_scale.data.fill_(0.1)  # main back on: still causal
    h = m.hidden(x)
    y = x.clone()
    y[:, 9:] = (y[:, 9:] + 1) % V
    torch.testing.assert_close(m.hidden(y)[:, :9], h[:, :9])


def test_pool_feeds_main_the_previous_chunks_mean_causally():
    torch.manual_seed(0)
    m = HierarchicalNCM(V, 32, 4, 2, enc_layers=1, main_layers=1, dec_layers=1, max_seq_len=64, pool=True).eval()
    x = torch.randint(0, V, (2, T), generator=torch.Generator().manual_seed(1))
    b = torch.zeros(2, T, dtype=torch.bool)
    b[:, ::4] = True
    h = m.hidden(x, boundary=b)
    y = x.clone()
    y[:, 9:] = (y[:, 9:] + 1) % V
    torch.testing.assert_close(m.hidden(y, boundary=b)[:, :9], h[:, :9])  # causal
    m.pool = False
    assert not torch.allclose(m.hidden(x, boundary=b)[:, 4:], h[:, 4:])  # chunk 1 on takes chunk 0's mean
    torch.testing.assert_close(m.hidden(x, boundary=b)[:, :4], h[:, :4])  # chunk 0 has no previous chunk


def test_adaptive_head_gives_the_exact_nll():
    torch.manual_seed(0)
    m = HierarchicalNCM(V, 32, 4, 2, 1, 1, 1, max_seq_len=64, adaptive_cutoffs=[8, 24], adaptive_div=1).eval()
    ids = torch.randint(0, V, (2, T + 1), generator=torch.Generator().manual_seed(3))
    ce, _ = m(ids)
    lp = m.vocab.log_probs(m.hidden(ids[:, :-1]))  # an exact distribution over all V tokens
    torch.testing.assert_close(lp.exp().sum(-1), torch.ones(2, T))
    torch.testing.assert_close(ce, -lp.gather(-1, ids[:, 1:, None]).mean())


@pytest.mark.parametrize("graph", [False, pytest.param(True, marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA graphs need CUDA"))])
def test_static_decoder_two_level_head_equals_ncm_greedy(graph):
    """With the two-level head the decoder reads a tail cluster only when its probability beats the head's best
    token (the host reads which, as the chunk flag), and still gives the full distribution's argmax: on random
    states (every set of tails read, reads that lose), and as ncm_greedy's tokens (exact greedy). The projections
    are permutations, so the decoder's precomputed embedding table is bit-exact."""
    torch.manual_seed(0)
    dev = "cuda" if graph else "cpu"
    m = HierarchicalNCM(V, 32, 4, 2, 1, 1, 2, max_seq_len=64, value_residual=True, adaptive_cutoffs=[8, 24],
                        adaptive_div=1).eval()
    g = torch.Generator().manual_seed(17)  # its greedy runs: one reads no tail, one both at every step
    with torch.no_grad():
        m.vocab.set_rank(torch.randint(0, 100, (V,), generator=g).float())
        for t, std in zip(m.vocab.tables, (0.3, 1, 1)):  # flat head, peaked tails
            t.weight.normal_(0, std, generator=g)
        m.vocab.cluster.normal_(0, 0.5, generator=g)
        for p in m.vocab.projs:
            p.weight.copy_(torch.eye(32)[torch.randperm(32, generator=g)])
    m = m.to(dev)
    dec = NCMStaticDecoder(m, 20, cuda_graph=graph)
    masks, lost = set(), 0
    with torch.no_grad():
        for h in (torch.randn(300, 1, 1, 32, generator=g) * 3).to(dev):
            mask = int(dec._head(h))
            tok = dec._pick(mask)
            assert int(tok) == int(m.vocab.log_probs(m.norm(h)).argmax(-1)), mask
            masks.add(mask)
            lost += mask > 0 and int(m.vocab.rank[tok]) < 8
    assert masks == {0, 1, 2, 3} and lost > 0, (masks, lost)
    reads = tails = 0
    for seed in (4, 5):
        prompt = torch.randint(0, V, (1, 30), generator=torch.Generator().manual_seed(seed)).to(dev)
        ref, st_ref = ncm_greedy(m, prompt, 20)
        out, st = dec(prompt)
        assert torch.equal(out, ref) and (st["chunks"], st["K"]) == (st_ref["chunks"], st_ref["K"]), (out, ref)
        reads += sum(st["tail_reads"])
        tails += int((m.vocab.rank[out] >= 8).sum())
    assert 0 < reads < 2 * 2 * 19 and tails > 0, (reads, tails)  # tails read on one run, not on the other


def test_moe_route_picks_the_experts_from_the_route_not_the_input():
    from kaen.models.blocks import MoE
    torch.manual_seed(0)
    m = MoE(16, 4, 2)
    x, r = torch.randn(2, 5, 16), torch.randn(2, 5, 16)
    y = m(x, route=r)
    s = torch.sigmoid(m.router(r))
    idx = s.topk(2, -1).indices
    w = s.gather(-1, idx) / s.gather(-1, idx).sum(-1, keepdim=True)
    ex = lambda e, v: F.linear(F.silu(F.linear(v, m.w_gate[e])) * F.linear(v, m.w_up[e]), m.w_down[e])  # noqa: E731
    ref = torch.stack([sum(w[b, t, j] * ex(idx[b, t, j], x[b, t]) for j in range(2))
                       for b in range(2) for t in range(5)]).view(2, 5, 16)
    torch.testing.assert_close(y, ref)


def test_concept_route_gives_a_chunk_one_routing_and_stays_causal():
    torch.manual_seed(0)
    m = HierarchicalNCM(V, 32, 4, 2, 1, 1, 2, max_seq_len=64, moe_experts=4, concept_route=True).eval()
    x = torch.randint(0, V, (2, T), generator=torch.Generator().manual_seed(1))
    b = torch.zeros(2, T, dtype=torch.bool)
    b[:, ::4] = True
    seen = []
    hook = m.layers["dec"][1].mlp.router.register_forward_hook(lambda mod, i, o: seen.append(i[0]))
    h = m.hidden(x, boundary=b)
    hook.remove()
    r = seen[0].view(2, T // 4, 4, -1)
    torch.testing.assert_close(r, r[:, :, :1].expand_as(r))  # one router input per chunk
    assert not torch.allclose(r[:, 0, 0], r[:, 1, 0])
    y = x.clone()
    y[:, 9:] = (y[:, 9:] + 1) % V
    torch.testing.assert_close(m.hidden(y, boundary=b)[:, :9], h[:, :9])
    with pytest.raises(AssertionError, match="concept_route"):
        ncm_greedy(m, x[:1, :4], 2)
