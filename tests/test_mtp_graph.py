"""StaticDecoder (static KV + fixed-window MTP steps, replayed as CUDA graphs) against the eager decoders."""
import copy

import pytest
import torch

from kaen.models import mtp
from kaen.models.mtp import ar_greedy, speculative_greedy
from kaen.models.mtp_graph import StaticDecoder
from test_mtp import STOPS, V, D, draft_ids, needs_cuda, tiny, trained  # noqa: F401  (trained: fixture)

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
            dec._draft(k, False)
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
@pytest.mark.parametrize("stop", ["none", "prob", "both"])
@pytest.mark.parametrize("penalty", [1.0, 1.3])
@pytest.mark.parametrize("which", ["random", "trained"])
def test_static_shortlist_and_dynamic_depth_equal_eager(vocab, stop, penalty, which, trained):
    """Same drafts as speculative_greedy, so the same accepted / drafted per step."""
    model, prompt = model_and_prompt(which, trained)
    kw = dict(repetition_penalty=penalty, draft_vocab=shortlist(vocab, trained), **STOPS[stop])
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


@pytest.mark.parametrize("which", ["random", "trained", "qk_norm"])
@pytest.mark.parametrize("seed", [0, 1])
def test_forced_random_stops_equal_eager(which, seed, trained, monkeypatch):
    """Both decoders draw the stop decisions from the same seeded stream, in the same order."""
    model, prompt = model_and_prompt(which, trained)
    real = mtp.DraftHead.low_confidence_t

    def run(fn):
        gen = torch.Generator().manual_seed(seed)
        monkeypatch.setattr(mtp.DraftHead, "low_confidence_t", staticmethod(
            lambda logits, *_a, **_k: (torch.rand(1, generator=gen) < 0.4).to(logits.device)[0]))
        try:
            return fn()
        finally:
            monkeypatch.setattr(mtp.DraftHead, "low_confidence_t", real)

    dec = StaticDecoder(model, N, speculative=True, min_draft_prob=0.5, repetition_penalty=1.3, cuda_graph=False)
    _, est = run(lambda: speculative_greedy(model, prompt, N, min_draft_prob=0.5, repetition_penalty=1.3))
    ref = ar_greedy(model, prompt, N, repetition_penalty=1.3)
    for _ in range(2):  # the second decode of the same prompt finds the real continuation in the stale slots
        out, st = run(lambda: dec(prompt))
        assert torch.equal(out, ref)
        assert st["drafted"] == est["drafted"] and len(set(st["drafted"])) == D
        assert st["accepted"] == est["accepted"] and st["draft_tokens"] == eager_drafts(est)
        assert all(a <= j for a, j in zip(st["accepted"], st["drafted"]))
        assert_state_is_real(dec, model)


@pytest.mark.parametrize("graph", [False, pytest.param(True, marks=needs_cuda)])
def test_one_decoder_serves_many_prompts(graph, trained):
    """State left by a longer prompt (KV slots, hidden states, drafts) never leaks into the next decode."""
    dev = "cuda" if graph else "cpu"
    model = copy.deepcopy(trained).to(dev)
    prompts = [torch.randint(1, V, (1, n), generator=torch.Generator().manual_seed(n)).to(dev) for n in (30, 3, 17)]
    prompts.append(trained.pattern[torch.arange(12) % 7][None].to(dev))
    for kw in ({}, {"speculative": True, "draft_vocab": shortlist("drop1", trained)},
               {"speculative": True, "min_draft_margin": 1.0}):
        D = 0 if not kw else len(model.mtp)  # max_len: just enough for the longest prompt (30 tokens)
        dec = StaticDecoder(model, N, repetition_penalty=1.3, cuda_graph=graph, max_len=30 + N + 2 * D + 1, **kw)
        for prompt in prompts + prompts[:1]:
            out = dec(prompt)
            out = out[0] if isinstance(out, tuple) else out
            assert torch.equal(out, ar_greedy(model, prompt, N, repetition_penalty=1.3))


@needs_cuda
@pytest.mark.parametrize("which", ["random", "trained", "qk_norm"])
@pytest.mark.parametrize("cfg", ["full", "drop0", "drop1", "margin", "drop1_prob"])
def test_cuda_graph_decoders_equal_eager(which, cfg, trained):
    model, prompt = model_and_prompt(which, trained)
    model, prompt = copy.deepcopy(model).cuda(), prompt.cuda()
    kw = {"full": {}, "drop0": {"draft_vocab": shortlist("drop0", trained)},
          "drop1": {"draft_vocab": shortlist("drop1", trained)}, "margin": {"min_draft_margin": 2.0},
          "drop1_prob": {"draft_vocab": shortlist("drop1", trained), "min_draft_prob": 0.9}}[cfg]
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
