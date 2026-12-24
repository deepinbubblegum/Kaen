import os
import sys

import pytest
import torch

from kaen.models import FSQ, AEConfig, BlockConceptAutoencoder, MultiscaleResidualFSQ

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "scripts"))


def tiny_cfg(**kw) -> AEConfig:
    base = dict(vocab_size=128, d_model=64, n_heads=4, n_enc_layers=2, n_dec_layers=2, level_dropout_p=0.0)
    base.update(kw)
    return AEConfig(**base)


# ----------------------------------------------------------------------------- FSQ

def test_fsq_codebook_size():
    fsq = FSQ([8, 8, 8, 5])
    assert fsq.dim == 4 and fsq.codebook_size == 2560


def test_fsq_indices_codes_roundtrip_exact():
    fsq = FSQ([8, 8, 8, 5])
    idx = torch.arange(fsq.codebook_size)
    codes = fsq.indices_to_codes(idx)
    assert torch.equal(fsq.codes_to_indices(codes), idx)
    assert codes.min() >= -1 and codes.max() <= 1
    assert len({tuple(c.tolist()) for c in codes}) == fsq.codebook_size  # bijective


def test_fsq_forward_codes_roundtrip():
    torch.manual_seed(0)
    fsq = FSQ([8, 8, 8, 5])
    codes, idx = fsq(torch.randn(16, 7, 4) * 3)
    assert idx.shape == (16, 7) and idx.min() >= 0 and idx.max() < 2560
    torch.testing.assert_close(fsq.indices_to_codes(idx), codes, atol=1e-6, rtol=0)
    # every level value is reachable
    digits = (codes * fsq._half_width + fsq._half_width).round()
    for d, L in enumerate([8, 8, 8, 5]):
        assert set(digits[..., d].unique().long().tolist()) <= set(range(L))


def test_fsq_ste_gradient_flows():
    fsq = FSQ([8, 8, 8, 5])
    z = torch.randn(32, 4, requires_grad=True)
    codes, _ = fsq(z)
    (codes * torch.randn_like(codes)).sum().backward()
    assert z.grad is not None and torch.isfinite(z.grad).all() and z.grad.abs().sum() > 0


# ----------------------------------------------------------------------------- multiscale

def test_multiscale_shapes_and_reconstruction():
    torch.manual_seed(0)
    m = MultiscaleResidualFSQ(d_model=64).eval()
    z = torch.randn(3, 32, 64)
    z_hat, indices = m(z)
    assert z_hat.shape == z.shape
    assert [tuple(i.shape) for i in indices] == [(3, r) for r in (1, 2, 4, 8, 16)]
    torch.testing.assert_close(m.reconstruct_from_indices(indices), z_hat, atol=1e-5, rtol=1e-5)
    for k in range(1, 6):  # prefix of levels == active_levels=k
        z_hat_k, idx_k = m(z, active_levels=k)
        assert all(torch.equal(a, b) for a, b in zip(idx_k, indices))
        torch.testing.assert_close(m.reconstruct_from_indices(indices[:k]), z_hat_k, atol=1e-5, rtol=1e-5)


def test_level_dropout_only_in_training():
    torch.manual_seed(0)
    m = MultiscaleResidualFSQ(d_model=64, level_dropout_p=1.0)
    z = torch.randn(64, 32, 64)
    full = m.eval()(z)[0]
    dropped = m.train()(z)[0]
    per_sample_equal = torch.isclose(full, dropped, atol=1e-6).flatten(1).all(1)
    assert not per_sample_equal.all()  # some samples were truncated
    torch.testing.assert_close(m.eval()(z)[0], full)


# ----------------------------------------------------------------------------- autoencoder

def test_autoencoder_forward_backward_shapes():
    torch.manual_seed(0)
    model = BlockConceptAutoencoder(tiny_cfg(level_dropout_p=0.5))
    x = torch.randint(1, 128, (4, 32))
    x[0, -5:] = 0  # padding is ignored
    out = model(x)
    assert out.logits.shape == (4, 32, 128)
    assert out.loss.ndim == 0 and torch.isfinite(out.loss)
    assert [tuple(i.shape) for i in out.indices] == [(4, r) for r in (1, 2, 4, 8, 16)]
    assert 0.0 <= out.token_acc.item() <= 1.0
    out.loss.backward()
    assert model.embed.weight.grad is not None
    for k in range(5):
        assert model.bottleneck.proj_in[k].weight.grad.abs().sum() > 0, f"no grad reaches level {k}"


def test_default_config_builds_and_ties_weights():
    model = BlockConceptAutoencoder(AEConfig())
    assert model.lm_head.weight is model.embed.weight
    n = model.num_params()
    assert 30e6 < n < 60e6, n
    out = model(torch.randint(1, 32768, (2, 32)))
    assert out.logits.shape == (2, 32, 32768)


def test_encode_to_indices_matches_decode():
    torch.manual_seed(0)
    model = BlockConceptAutoencoder(tiny_cfg()).eval()
    x = torch.randint(1, 128, (3, 32))
    out = model(x)
    indices = model.encode_to_indices(x)
    assert all(torch.equal(a, b) for a, b in zip(indices, out.indices))
    torch.testing.assert_close(model.decode_from_indices(indices), out.logits, atol=1e-4, rtol=1e-4)


def test_tiny_overfit_50_steps():
    torch.manual_seed(0)
    model = BlockConceptAutoencoder(tiny_cfg(vocab_size=64))
    x = torch.randint(1, 64, (8, 32))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(50):
        out = model(x)
        opt.zero_grad()
        out.loss.backward()
        opt.step()
        losses.append(out.loss.item())
    assert all(map(lambda v: v == v, losses)), "NaN loss"
    assert losses[-1] < 0.5 * losses[0], f"{losses[0]:.3f} -> {losses[-1]:.3f}"


# ----------------------------------------------------------------------------- tokenizer

def test_tokenizer_trains_and_roundtrips():
    pytest.importorskip("transformers")
    import train_tokenizer as tt

    corpus = list(tt.SAMPLES.values()) * 50
    tok = tt.train(corpus, vocab_size=400, min_frequency=1)
    ratios = tt.sanity_check(tok)
    assert set(ratios) == set(tt.SAMPLES)
    # pre-tokenizer isolates digits, Thai runs and indentation
    pieces = [p for p, _ in tok.backend_tokenizer.pre_tokenizer.pre_tokenize_str("x = 123")]
    assert "1" in pieces[-3] and "3" in pieces[-1]


def test_streaming_encode_is_lossless(tmp_path):
    pytest.importorskip("transformers")
    from array import array

    import train_tokenizer as tt

    tok = tt.train(list(tt.SAMPLES.values()) * 50, vocab_size=400, min_frequency=1)
    text = "".join(f"{v}\n" for v in tt.SAMPLES.values()) * 20
    src = tmp_path / "corpus.txt"
    src.write_text(text, encoding="utf-8", newline="")
    out = tmp_path / "train.bin"
    n = tt.encode_to_bin(tok, [str(src)], str(out), chunk_chars=300, batch_chunks=3)  # many small chunks
    ids = array("H")
    ids.frombytes(out.read_bytes())
    assert len(ids) == n and ids[-1] == tok.eos_token_id
    decoded = tok.decode(list(ids[:-1]), skip_special_tokens=False, clean_up_tokenization_spaces=False)
    assert decoded == text
