"""kaen.models.ncm.HierarchicalNCM: no leak of later tokens, gradients everywhere (router included), extreme
chunkings, and the ratio loss's minimum at 1 / chunk."""
import json
import os
import sys

import pytest
import torch

sys.path[:0] = [os.path.join(os.path.dirname(__file__), ".."), os.path.join(os.path.dirname(__file__), "..", "scripts"),
                os.path.dirname(__file__)]
import eval_full_val  # noqa: E402
from kaen.models.ncm import HierarchicalNCM, ratio_loss  # noqa: E402
from test_mtp import _train  # noqa: E402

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
    assert set(model.last) == {"main"} and set(model.stats) == {"tokens_per_chunk"}


def test_extreme_chunkings():
    """Every position a boundary (chunk length 1) and only position 0 (one chunk per row): finite outputs, and in
    eval the loss is the CE alone."""
    model = tiny().eval()
    ids = torch.randint(0, V, (2, T + 1), generator=torch.Generator().manual_seed(3))
    x = ids[:, :-1]
    for b, length in ((torch.ones(2, T, dtype=torch.bool), 1.0), (torch.arange(T).expand(2, T) == 0, float(T))):
        assert torch.isfinite(model.hidden(x, boundary=b)).all()
        loss, _ = model(ids, boundary=b)
        assert torch.isfinite(loss) and loss == model.last["main"][0] and model.stats["tokens_per_chunk"] == length


def test_ratio_loss_min_at_target():
    f = torch.linspace(0.05, 0.95, 19)
    assert abs(f[ratio_loss(f, f, 4.0).argmin()].item() - 0.25) < 1e-6


@pytest.mark.slow  # trains in a subprocess (~20 s): pytest -m slow, or the Kaggle CPU notebook
def test_trainer_and_eval_full_val(tmp_path, monkeypatch):
    """model.ncm_chunk > 0 through train_ar_baseline.py (Muon on its blocks and router), then eval_full_val.py on its
    checkpoint: build_model rebuilds it, and the full-val loss matches the trainer's last eval."""
    ck, recs, log = _train(tmp_path, "ncm", 1, 2, "model.ncm_chunk=2", "model.ncm_enc=1", "model.ncm_dec=1",
                           "model.mtp_depth=0", "train.optimizer=muon")
    assert "[model] NCM (1 encoder + 2 main blocks over chunks of ~2 tokens + 1 decoder)" in log, log
    assert " | tokens_per_chunk " in log and " | tokens per chunk " in log, log
    final = [r for r in recs if "val/loss" in r][-1]
    assert final["step"] == 4 and "val/tokens_per_chunk" in final, final
    path = str(tmp_path / "ncm" / "ckpt.pt")
    monkeypatch.setattr(sys, "argv", ["eval_full_val.py", path, "--amp-dtype", "fp32", "--json", str(tmp_path / "e.json")])
    eval_full_val.main()
    got = json.load(open(tmp_path / "e.json"))[path]["val"]
    assert abs(got["val/loss"] - final["val/loss"]) < 1e-5, (got, final)
