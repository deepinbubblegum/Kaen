"""StaticDecoder (static KV + fixed-window MTP steps, replayed as CUDA graphs) against the eager decoders."""
import copy

import pytest
import torch

from kaen.models.mtp import MTPLM, ar_greedy, speculative_greedy
from kaen.models.mtp_graph import StaticDecoder
from test_mtp import V, D, draft_ids, needs_cuda, tiny, trained  # noqa: F401  (trained: fixture)

N = 60


def shortlist(kind: str, trained) -> torch.Tensor | None:
    """draft_ids, plus every id but pattern token j ("drop0" / "drop1"): the periodic model then accepts
    {0, 2, 3} / {0, 1, 3} drafts per step, so the fixed windows run after every kind of step."""
    if kind.startswith("drop"):
        return torch.tensor([t for t in range(V) if t != int(trained.pattern[int(kind[4:])])])
    return draft_ids(kind, trained)


def eager_drafts(stats: dict) -> list[list[int]]:
    return [d[0].tolist() for _, d in stats["drafts"]]


def assert_state_is_real(dec: StaticDecoder, model) -> None:
    """After a decode, every cached position whose inputs are all real tokens (h^k at i <= n+1-k) holds what a
    full recomputation over the real sequence gives: hidden states and module keys / values. A window that
    misses a position leaves an old value there, which robust drafts alone would not reveal. Runs the next
    step's window pass first (module windows are computed at the start of a step)."""
    n = int(dec.n)
    seq = dec.toks[: n + 2][None]  # t_0 .. t_{n+1}
    with torch.no_grad():
        dec._begin()  # the module windows run at the start of a step: bring them to the final n first
        for k in range(1, dec.D + 1):
            dec._window(k)
            dec._draft(k)
        h0 = model.trunk(seq[:, :-1])
        hs = [h0] + model.mtp_hiddens(h0, seq)
        torch.testing.assert_close(dec.H[0][:, : n + 1], h0, atol=1e-5, rtol=1e-4)
        for k in range(1, dec.D + 1):
            torch.testing.assert_close(dec.H[k][:, : n + 2 - k], hs[k][:, : n + 2 - k], atol=1e-5, rtol=1e-4)
            m, x = model.mtp[k - 1], hs[k - 1][:, : n + 2 - k]
            u = m.proj(torch.cat([m.h_norm(x), m.e_norm(model.tok_emb(seq[:, k : n + 2]))], -1))
            a = m.block.attn
            _, kv = a(m.block.norm1(u), is_causal=True)  # keys / values of the module's block (RoPE applied)
            torch.testing.assert_close(dec.kv_m[k - 1][0][:, :, : n + 2 - k], kv[0], atol=1e-5, rtol=1e-4)
            torch.testing.assert_close(dec.kv_m[k - 1][1][:, :, : n + 2 - k], kv[1], atol=1e-5, rtol=1e-4)


def model_and_prompt(which: str, trained, prompt_len: int = 9):
    model = {"random": lambda: tiny().eval(), "trained": lambda: trained,
             "qk_norm": lambda: tiny(qk_norm=True).eval()}[which]()
    prompt = (trained.pattern[torch.arange(prompt_len) % 7][None] if which == "trained"
              else torch.randint(1, V, (1, prompt_len), generator=torch.Generator().manual_seed(prompt_len)))
    return model, prompt


@pytest.mark.parametrize("which", ["random", "trained", "qk_norm"])
@pytest.mark.parametrize("prompt_len", [1, 2, 9])
@pytest.mark.parametrize("penalty", [1.0, 1.3])
def test_static_decoders_equal_eager(which, prompt_len, penalty, trained):
    model, prompt = model_and_prompt(which, trained, prompt_len)
    ref = ar_greedy(model, prompt, N, repetition_penalty=penalty)
    assert torch.equal(StaticDecoder(model, N, repetition_penalty=penalty, cuda_graph=False)(prompt), ref)
    dec = StaticDecoder(model, N, speculative=True, repetition_penalty=penalty, cuda_graph=False)
    out, st = dec(prompt)
    _, est = speculative_greedy(model, prompt, N, repetition_penalty=penalty)
    assert torch.equal(out, ref)
    assert st["accepted"] == est["accepted"] and st["draft_tokens"] == eager_drafts(est)
    assert_state_is_real(dec, model)


@pytest.mark.parametrize("vocab", ["full", "no_pattern", "drop0", "drop1"])
@pytest.mark.parametrize("penalty", [1.0, 1.3])
@pytest.mark.parametrize("which", ["random", "trained"])
def test_static_shortlist_equal_eager(vocab, penalty, which, trained):
    """Same drafts as speculative_greedy, so the same accepted drafts per step."""
    model, prompt = model_and_prompt(which, trained)
    kw = dict(repetition_penalty=penalty, draft_vocab=shortlist(vocab, trained))
    dec = StaticDecoder(model, N, speculative=True, cuda_graph=False, **kw)
    out, st = dec(prompt)
    _, est = speculative_greedy(model, prompt, N, **kw)
    assert torch.equal(out, ar_greedy(model, prompt, N, repetition_penalty=penalty))
    assert st["accepted"] == est["accepted"] and st["draft_tokens"] == eager_drafts(est)
    assert_state_is_real(dec, model)


def test_mixed_acceptance_is_exercised(trained):
    seen = set()
    for kind in ("drop0", "drop1"):
        _, st = StaticDecoder(trained, N, speculative=True, draft_vocab=shortlist(kind, trained),
                              cuda_graph=False)(trained.pattern[torch.arange(9) % 7][None])
        seen |= set(st["accepted"])
    assert seen == set(range(D + 1))


@pytest.mark.parametrize("graph", [False, pytest.param(True, marks=needs_cuda)])
def test_one_decoder_serves_many_prompts(graph, trained):
    """State left by a longer prompt (KV slots, hidden states, drafts) never leaks into the next decode."""
    dev = "cuda" if graph else "cpu"
    model = copy.deepcopy(trained).to(dev)
    prompts = [torch.randint(1, V, (1, n), generator=torch.Generator().manual_seed(n)).to(dev) for n in (30, 3, 17)]
    prompts.append(trained.pattern[torch.arange(12) % 7][None].to(dev))
    for kw in ({}, {"speculative": True, "draft_vocab": shortlist("drop1", trained)}, {"speculative": True}):
        D = 0 if not kw else len(model.mtp)  # max_len: just enough for the longest prompt (30 tokens)
        dec = StaticDecoder(model, N, repetition_penalty=1.3, cuda_graph=graph, max_len=30 + N + 2 * D + 1, **kw)
        for prompt in prompts + prompts[:1]:
            out = dec(prompt)
            out = out[0] if isinstance(out, tuple) else out
            assert torch.equal(out, ar_greedy(model, prompt, N, repetition_penalty=1.3))


@needs_cuda
@pytest.mark.parametrize("which", ["random", "trained", "qk_norm"])
@pytest.mark.parametrize("cfg", ["full", "drop0", "drop1"])
def test_cuda_graph_decoders_equal_eager(which, cfg, trained):
    model, prompt = model_and_prompt(which, trained)
    model, prompt = copy.deepcopy(model).cuda(), prompt.cuda()
    kw = {"full": {}, "drop0": {"draft_vocab": shortlist("drop0", trained)},
          "drop1": {"draft_vocab": shortlist("drop1", trained)}}[cfg]
    ref = ar_greedy(model, prompt, N, repetition_penalty=1.3)
    assert torch.equal(StaticDecoder(model, N, repetition_penalty=1.3)(prompt), ref)
    out, st = StaticDecoder(model, N, speculative=True, repetition_penalty=1.3, **kw)(prompt)
    _, est = StaticDecoder(model, N, speculative=True, repetition_penalty=1.3, cuda_graph=False, **kw)(prompt)
    assert torch.equal(out, ref)
    assert st == est  # the graphs replay exactly the eager static steps
    _, eager = speculative_greedy(model, prompt, N, repetition_penalty=1.3, **kw)
    assert st["accepted"] == eager["accepted"] and st["draft_tokens"] == eager_drafts(eager)


@needs_cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cuda_graph_16bit_matches_autocast_eager(dtype, trained):
    """dtype reproduces autocast precision: the graph AR equals eager AR under autocast, and speculative = AR."""
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("no bf16")
    model = copy.deepcopy(trained).cuda()
    prompt = trained.pattern[torch.arange(9) % 7][None].cuda()
    with torch.autocast("cuda", dtype=dtype):
        ref = ar_greedy(model, prompt, N, repetition_penalty=1.3)
    ar = StaticDecoder(model, N, repetition_penalty=1.3, dtype=dtype)(prompt)
    out, st = StaticDecoder(model, N, speculative=True, repetition_penalty=1.3, dtype=dtype)(prompt)
    assert torch.equal(ar, ref) and torch.equal(out, ar)
    assert sum(st["accepted"]) / len(st["accepted"]) > 2


@needs_cuda
@pytest.mark.parametrize("qk_norm", [False, True])
def test_16bit_static_trunk_drifts_no_more_than_autocast(qk_norm):
    """Fused norms and the shared RoPE / bias change fp16's rounding (no longer bit-equal to eager autocast), not its
    size: the error to fp32 stays within 5% of autocast's on average (norms in fp16 would add ~13%, an fp16 residual
    stream ~50%; the max is noisier)."""
    torch.manual_seed(0)
    m = MTPLM(512, 128, 4, 4, 2, max_seq_len=256, mtp_depth=1, qk_norm=qk_norm).cuda().eval()
    with torch.no_grad():
        m.tok_emb.weight.mul_(8)  # random init is too flat: give the logits a real spread
    ids = torch.randint(1, 512, (100,), generator=torch.Generator().manual_seed(0)).cuda()
    with torch.no_grad():
        ref = m.lm_head(m.norm(m.trunk(ids[None])))
        with torch.autocast("cuda", dtype=torch.float16):
            ac = (m.lm_head(m.norm(m.trunk(ids[None]))).float() - ref).abs()
        d = StaticDecoder(m, 8, dtype=torch.float16, cuda_graph=False, max_len=120)
        dec = (d._main_logits(d._trunk(ids, torch.arange(100, device="cuda"))).float() - ref).abs()
    assert dec.max() <= 1.25 * ac.max() and dec.mean() <= 1.05 * ac.mean(), (dec.max(), ac.max(), dec.mean(), ac.mean())


@pytest.mark.parametrize("dev", ["cpu", pytest.param("cuda", marks=needs_cuda)])
@pytest.mark.parametrize("T", [1, 3])
def test_block_layouts_are_views(dev, T):
    """What makes _block copy-free: q / k norm and RoPE run on the contiguous qkv output; the folded q is its cast,
    then a view; _attend's output is the out projection's input as it is (bmm writes it [T*G, H_kv, Dh] in memory).
    And the (g, j) head order changes nothing: the decoder's block equals the eager TransformerBlock's attention over
    the same positions."""
    torch.manual_seed(0)
    model = tiny(1, qk_norm=True).to(dev).eval()
    dt = torch.float16 if dev == "cuda" else None
    dec = StaticDecoder(model, 4, dtype=dt, cuda_graph=False, max_len=16)
    blk, a = model.layers[0], model.layers[0].attn
    H, Hkv, Dh = a.n_heads, a.n_kv_heads, a.head_dim
    x = torch.randn(1, T, H * Dh, device=dev)
    pos = torch.arange(T, device=dev)
    cos, sin, bias = dec._ctx(pos)
    qkv = dec._lin(a.qkv, blk.norm1(x)).view(1, T, H + 2 * Hkv, Dh)
    r = dec._rope(dec._qk_norm(a, qkv), cos, sin)
    assert r.is_contiguous()
    q = r[:, :, :H].to(dec.cd).contiguous()  # fp32: .to(memory_format=contiguous) keeps a strided slice as it is
    qa = dec._fold_q(q)
    assert qa.data_ptr() == q.data_ptr() and qa.shape == (1, Hkv, T * dec.G, Dh)
    with torch.no_grad():  # as the decoder runs (bmm's out= has no autograd)
        y = dec._attend(qa, dec.kv[0], bias)
    assert dec._unfold_y(y, T).data_ptr() == y.data_ptr()
    kv = [t.clone() for t in dec.kv[0]]
    with torch.no_grad(), torch.autocast(dev, dtype=dt, enabled=dt is not None):
        ref = blk(x, is_causal=True)
        _, ref_kv = a(blk.norm1(x), is_causal=True)  # key heads keep their order: the cache holds eager's keys / values
    with torch.no_grad():
        out = dec._block(blk, x, pos, kv, (cos, sin, bias))
    tol = dict(atol=2e-2, rtol=2e-2) if dt else dict(atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(out, ref.float(), **tol)
    for got, want in zip(kv, ref_kv):
        torch.testing.assert_close(got[:, :, :T].float(), want.float(), **tol)


@pytest.mark.parametrize("dev", ["cpu", pytest.param("cuda", marks=needs_cuda)])
def test_attend_is_as_close_to_fp64_as_sdpa(dev):
    """_attend (baddbmm + softmax + bmm on the GQA fold, fp32 bias = fp32 scores) for T = 1..4 query tokens whose
    last one sits at the start, the middle or the end of the cache: within 2x of SDPA's error to fp64 on the same
    bias (fp32 decoding and fp16), slots past each query never read (garbage there changes nothing, bit for bit), and
    the output a view for _unfold_y."""
    torch.manual_seed(0)
    model = tiny(1, qk_norm=True).to(dev).eval()
    a = model.layers[0].attn
    for dt in [None] + ([torch.float16] if dev == "cuda" else []):
        dec = StaticDecoder(model, 4, dtype=dt, cuda_graph=False, max_len=40)
        k, v = (torch.randn(1, a.n_kv_heads, dec.S, a.head_dim, device=dev).to(dec.cd) for _ in range(2))
        for T in (1, 2, 3, 4):
            for last in (T - 1, 20, dec.S - 1):  # the last query token's position
                pos = torch.arange(last + 1 - T, last + 1, device=dev)
                bias = dec._ctx(pos)[2]
                qa = dec._fold_q(torch.randn(1, T, a.n_heads, a.head_dim, device=dev))
                y = dec._attend(qa, (k, v), bias)
                assert bias.dtype == torch.float32 and y.shape == qa.shape and y.dtype == dec.cd
                assert dec._unfold_y(y, T).data_ptr() == y.data_ptr()
                ref = torch.softmax(qa.double() @ k.double().mT * a.head_dim ** -0.5 + bias.double(), -1) @ v.double()
                sdpa = torch.nn.functional.scaled_dot_product_attention(qa, k, v, attn_mask=bias.to(dec.cd))
                err, err_sdpa = ((o.double() - ref).abs().max().item() for o in (y, sdpa))
                assert err <= 2 * err_sdpa + (1e-6 if dt is None else 1e-4), (dt, T, last, err, err_sdpa)
                junk = [t.clone() for t in (k, v)]
                for t in junk:
                    t[:, :, last + 1 :] = 1e4  # finite: 0 x inf would be NaN in any attention
                assert torch.equal(dec._attend(qa, junk, bias), y)


@pytest.mark.parametrize("dev", ["cpu", pytest.param("cuda", marks=needs_cuda)])
@pytest.mark.parametrize("draft_k", [1, 2, 3])
def test_fp32_speculative_is_lossless_for_every_draft_k(dev, draft_k, trained):
    """fp32 StaticDecoder (CUDA graphs on CUDA) at draft_k 1..3: verify forwards of 2..4 tokens, module windows of
    draft_k + k positions, prompts of 1 to 30 tokens through one decoder: the same tokens as ar_greedy, with drafts
    accepted (the pattern prompt) and rejected (the random ones)."""
    model = copy.deepcopy(trained).to(dev)
    prompts = [trained.pattern[torch.arange(12) % 7][None]] + [
        torch.randint(1, V, (1, n), generator=torch.Generator().manual_seed(n)) for n in (1, 5, 30)]
    dec = StaticDecoder(model, N, speculative=True, draft_k=draft_k, repetition_penalty=1.3,
                        max_len=30 + N + 2 * draft_k + 1)
    accepted = []
    for p in prompts:
        p = p.to(dev)
        out, st = dec(p)
        assert torch.equal(out, ar_greedy(model, p, N, repetition_penalty=1.3)), (draft_k, p.shape)
        accepted += st["accepted"]
    assert max(accepted) == draft_k and min(accepted) == 0


@pytest.mark.parametrize("dev,dt", [("cpu", None), pytest.param("cuda", torch.float16, marks=needs_cuda),
                                    pytest.param("cuda", None, marks=needs_cuda)])  # CUDA fp32: DEV_PROFILE_FP32
def test_profile_step_times_every_piece(dev, dt, trained, capsys):
    """bench_mtp_decode --profile-step: every step piece of every draft_k and every trunk part at T = 1..4 (k=3's
    verify) gets a time (on CUDA each piece captured and replayed as its own graph, in fp16 or fp32), the decoder's
    attention its error to fp64 next to SDPA's (the attention before), and the end-to-end decode its prefill and loop."""
    from bench_mtp_decode import PARTS, print_profile, profile_step
    model = copy.deepcopy(tiny(3, qk_norm=True)).to(dev).eval()
    prompts = [torch.randint(1, V, (1, n), generator=torch.Generator().manual_seed(n)).to(dev) for n in (9, 5)]
    p = profile_step(model, 20, [1, 2, 3], draft_ids("half", trained).to(dev), 1.3,
                     dt, prompts, 9 + 20 + 2 * 3 + 1, reps=2, inner=2)
    assert p["dtype"] == ("float16" if dt else "float32") and p["timer"].startswith("CUDA graphs" if dev == "cuda" else "eager")
    assert set(p["step"]) == {"AR step", "begin", *(f"{w}({j})" for j in (1, 2, 3) for w in ("window", "draft")), "verify",
                              "step (one graph)", "sum of pieces", *(["AR step (cold)"] if dev == "cuda" else [])}
    assert set(p["step"]["window(3)"]) == {"k=3"} and set(p["step"]["verify"]) == {"k=1", "k=2", "k=3"}
    Ts = {"T=1", "T=2", "T=3", "T=4"}
    assert list(p["trunk"]) == PARTS and all(set(d) == Ts for d in p["trunk"].values())
    copies = p["trunk"]["q cast + GQA fold / unfold"]  # timed when it copies: q's cast (fp16), q's slice (T > 1)
    assert all(copies[f"T={T}"] > 0 for T in (2, 3, 4)) and (copies["T=1"] > 0) == (dt is not None), copies
    assert all(p["trunk"]["attention (baddbmm + softmax + bmm)"][T] > 0 for T in Ts)
    alt, low = p["alt"], ["baddbmm + softmax + bmm, float16 scores"] if dt else []
    assert list(alt) == ["SDPA, shared bias (before)", *low, "RoPE per block (before)"]
    assert all(set(d) == Ts for d in alt.values()) and all(v > 0 for d in alt.values() for v in d.values())
    err = p["attn_err"]  # fp32 scores (the decoder's): SDPA's precision; fp16 scores round the logits once more
    f32 = "baddbmm + softmax + bmm, float32 scores"
    assert list(err) == ["SDPA, shared bias (before)", f32, *low] and all(set(d) == Ts for d in err.values())
    sdpa, f32 = err["SDPA, shared bias (before)"], err[f32]
    assert all(f32[T] <= 2 * sdpa[T] + (1e-6 if dt is None else 2e-5) for T in Ts), err
    assert all(v < (1e-5 if dt is None else 5e-3) for d in err.values() for v in d.values()), err
    assert set(p["e2e"]) == {"AR", "k=1", "k=2", "k=3"} and p["e2e"]["AR"]["steps"] == 19 and p["prompts"] == 2
    assert all(r["prefill_ms"] > 0 and r["loop_ms"] > 0 and 0 < r["steps"] <= 19 for r in p["e2e"].values())
    assert all(r["steps"] + r["accepted"] >= 19 for r in p["e2e"].values())  # each step commits accepted + 1 tokens
    nums = [v for d in [*p["step"].values(), *p["trunk"].values(), *alt.values()] for v in d.values() if v is not None]
    assert all(torch.isfinite(torch.tensor(nums)))
    print_profile(p, [1, 2, 3])
    out = capsys.readouterr().out
    assert all(f"k={k}: step - AR step" in out for k in (1, 2, 3)) and "q cast + GQA fold" in out
    assert "verify - AR step = trunk T=4 - T=1" in out and "attention vs fp64" in out and list(err)[-1] in out
    assert "end to end, 2 prompts" in out and "k=2: loop step =" in out
    assert ("AR step (cold)" in out) == (dev == "cuda")  # CUDA: timed first, then ~1 s of warm-up


@pytest.mark.parametrize("kind", ["none", "drop0", "half"])
def test_tree_probe_simulates_the_decoders_walk(kind, trained, capsys):
    """bench_mtp_decode --tree-probe: its k=2 walk over the teacher-forced ranks is the decoder's own (fp32: the
    same tokens per forward as StaticDecoder's k=2), the trees that add #2 drafts never commit fewer per forward
    here, and the rank shares add up."""
    from bench_mtp_decode import WALKS, print_tree_probe, tree_probe
    ids = shortlist(kind, trained)
    prompts = [("real:thai", trained.pattern[torch.arange(9) % 7].tolist()),
               ("real:code", trained.pattern[(torch.arange(5) + 3) % 7].tolist()),
               ("python", torch.randint(1, V, (6,), generator=torch.Generator().manual_seed(6)).tolist())]
    res = tree_probe(trained, 40, ids, 1.3, None, prompts, 9 + 40 + 2 * D + 1)
    assert list(res) == ["real:thai", "real:code", "python", "real:all"] and res["real:all"]["n"] == 2
    for key, r in res.items():
        tf = r["tok_fwd"]
        assert r["same"] == r["n"] and tf["k=2"] == pytest.approx(r["decoded"], abs=1e-12), (key, r)
        assert set(tf) == set(WALKS) and tf["k=1 top-2"] >= tf["k=1"] and tf["tree 5"] >= tf["k=2"], (key, tf)
        assert 0 <= r["t2_r1"] + r["t2_r2"] <= 1 and 0 <= r["t3_r1"] + r["t3_r2"] <= 1
    real = res["real:all"]
    if kind == "none":  # the periodic model's #1 drafts are right: nothing left for the #2s
        assert real["t2_r1"] > 0.9 and real["tok_fwd"]["tree 5"] == real["tok_fwd"]["k=2"] > 2.5
    if kind == "drop0":  # pattern token 0 is never drafted: its steps reject, so the k=2 walk has every outcome
        assert real["t2_r2"] == 0 and 1.5 < real["tok_fwd"]["k=2"] < 2.9
    print_tree_probe(res, 40, 0 if ids is None else len(ids), 1.3, "float32")
    out = capsys.readouterr().out
    assert "[tree probe] float32" in out and "tree 5 / k=2" in out and "real:all" in out
