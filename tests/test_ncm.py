"""kaen.models.ncm.HierarchicalNCM: no leak of later tokens, gradients everywhere (router included), extreme
chunkings, and the ratio loss's minimum at 1 / chunk."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kaen.models.ncm import HierarchicalNCM, ratio_loss  # noqa: E402

V, T = 64, 16


def tiny(seed: int = 0) -> HierarchicalNCM:
    torch.manual_seed(seed)
    return HierarchicalNCM(V, 32, 4, 2, enc_layers=1, main_layers=2, dec_layers=1, max_seq_len=64)


def test_causal():
    """The output at positions <= t ignores the tokens after t: boundaries, chunk padding, main and decoder."""
    model = tiny().eval()
    g = torch.Generator().manual_seed(1)
    x = torch.randint(0, V, (3, T), generator=g)
    h = model.hidden(x)
    for t in (3, 9):
        y = x.clone()
        y[:, t + 1 :] = torch.randint(0, V, (3, T - t - 1), generator=g)
        torch.testing.assert_close(model.hidden(y)[:, : t + 1], h[:, : t + 1], atol=1e-5, rtol=1e-5)


def test_every_param_gets_grad():
    model = tiny()
    ids = torch.randint(0, V, (4, T + 1), generator=torch.Generator().manual_seed(2))
    loss, acc = model(ids)
    loss.backward()
    assert torch.isfinite(loss) and 0 <= acc <= 1
    for n, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, n
    assert set(model.last) >= {"ce", "ratio", "chunk_len"}


def test_extreme_chunkings():
    """Every position a boundary (chunk length 1) and only position 0 (one chunk per row): finite outputs, and in
    eval the loss is the CE alone."""
    model = tiny().eval()
    ids = torch.randint(0, V, (2, T + 1), generator=torch.Generator().manual_seed(3))
    x = ids[:, :-1]
    for b, length in ((torch.ones(2, T, dtype=torch.bool), 1.0), (torch.arange(T).expand(2, T) == 0, float(T))):
        assert torch.isfinite(model.hidden(x, boundary=b)).all()
        loss, _ = model(ids, boundary=b)
        assert torch.isfinite(loss) and loss == model.last["ce"] and model.last["chunk_len"] == length


def test_ratio_loss_min_at_target():
    f = torch.linspace(0.05, 0.95, 19)
    assert abs(f[ratio_loss(f, f, 4.0).argmin()].item() - 0.25) < 1e-6
