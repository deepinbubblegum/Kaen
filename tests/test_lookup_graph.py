"""LookupDecoder (prompt-lookup drafts, verified in one forward) gives ar_greedy's tokens."""
import copy

import pytest
import torch

from kaen.models.lookup_graph import LookupDecoder
from kaen.models.mtp import ar_greedy
from test_mtp import V, needs_cuda, tiny, trained  # noqa: F401  (trained: fixture)

N = 60


def model_for(which: str, trained):
    return {"random": lambda: tiny(depth=0).eval(), "trained": lambda: trained,
            "qk_norm_vr": lambda: tiny(depth=0, qk_norm=True, value_residual=True).eval()}[which]()


@pytest.mark.parametrize("graph", [False, pytest.param(True, marks=needs_cuda)])
@pytest.mark.parametrize("Ks", [(1,), (4,), (2, 16)])
@pytest.mark.parametrize("which", ["random", "trained", "qk_norm_vr"])
def test_lookup_equals_ar_greedy(which, Ks, graph, trained):
    """Every prompt length (1: no 2-gram yet) and draft-length switch; one decoder reused across prompts, so state
    left by a longer prompt never leaks. The periodic model loops, so most of its drafts are kept."""
    dev = "cuda" if graph else "cpu"
    model = copy.deepcopy(model_for(which, trained)).to(dev)
    dec = LookupDecoder(model, N, Ks=Ks, thr=2, cuda_graph=graph, max_len=30 + N + max(Ks) + 1)
    prompts = [torch.randint(1, V, (1, n), generator=torch.Generator().manual_seed(n)).to(dev) for n in (30, 1, 2, 9)]
    prompts.append(trained.pattern[torch.arange(12) % 7][None].to(dev))
    for prompt in prompts:
        out, st = dec(prompt)
        assert torch.equal(out, ar_greedy(model, prompt, N))
        if which == "trained" and max(Ks) >= 4:
            assert st["steps"] < N / 2  # drafts were kept, so the multi-token commit path ran
