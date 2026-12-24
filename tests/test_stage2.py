import pytest
import torch
import torch.nn.functional as F

from kaen.models import (AEConfig, BlockConceptAutoencoder, GenConfig, KaenGenerator, SamplingConfig,
                         assert_no_leakage, build_hybrid_mask, build_layout)

V = 96


def tiny_models(seed: int = 0) -> KaenGenerator:
    torch.manual_seed(seed)
    s1 = BlockConceptAutoencoder(AEConfig(vocab_size=V, d_model=32, n_heads=4, n_enc_layers=1, n_dec_layers=1,
                                          level_dropout_p=0.0))
    cfg = GenConfig(vocab_size=V, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, max_seq_len=512)
    return KaenGenerator(cfg, s1)


# ----------------------------------------------------------------------------- mask

@pytest.mark.parametrize("n_blocks", [1, 2, 5])
def test_hybrid_mask_has_no_leakage(n_blocks):
    layout = build_layout(n_blocks, [1, 2, 4, 8, 16], 32)
    mask = build_hybrid_mask(layout)
    assert mask.shape == (95 * n_blocks, 95 * n_blocks)
    assert_no_leakage(mask, layout)


def test_leakage_checker_catches_own_block_leak():
    layout = build_layout(3, [1, 2, 4, 8, 16], 32)
    mask = build_hybrid_mask(layout)
    bad = mask.clone()
    q = int(((layout.block_id == 1) & layout.is_active).nonzero()[0])  # block 1, level 1 slot
    bad[q, 32] = True  # first clean token of block 1
    with pytest.raises(AssertionError, match="own/future clean"):
        assert_no_leakage(bad, layout)


def test_rope_positions_align_to_token_spans():
    layout = build_layout(2, [1, 2, 4, 8, 16], 32)
    act = layout.is_active
    pos, lvl, blk = layout.position_ids[act], layout.level_id[act], layout.block_id[act]
    assert pos[(blk == 1) & (lvl == 1)].tolist() == [32, 48]           # r=2 -> stride 16
    assert pos[(blk == 1) & (lvl == 5)].tolist() == list(range(32, 64))  # Level 6 = token positions


def test_model_outputs_do_not_depend_on_current_or_future_tokens():
    model = tiny_models().eval()
    x = torch.randint(1, V, (2, 32 * 3))
    x2 = x.clone()
    x2[:, 64:] = torch.randint(1, V, (2, 32))  # change only the last block
    a, b = model(x), model(x2)
    for k in range(5):  # earlier blocks: every level unchanged
        torch.testing.assert_close(a.concept_logits[k][:, :2], b.concept_logits[k][:, :2])
    torch.testing.assert_close(a.token_logits[:, :2], b.token_logits[:, :2])
    # last block, level 1 sees only history -> unchanged; deeper levels are teacher-forced with its own codes
    torch.testing.assert_close(a.concept_logits[0][:, 2], b.concept_logits[0][:, 2])


# ----------------------------------------------------------------------------- train/infer equivalence

def test_kv_cache_inference_matches_parallel_training_forward():
    model = tiny_models().eval()
    N = 3
    x = torch.randint(1, V, (1, 32 * N))
    ref = model(x)
    indices = model.stage1.encode_to_indices(x.view(N, 32))
    for b in range(N):
        cache = model.new_cache()
        if b > 0:
            model.extend_clean(x[:, : 32 * b], cache)
        out = model.decode_block(cache, forced_indices=[idx[b : b + 1] for idx in indices],
                                 forced_tokens=x[:, 32 * b : 32 * (b + 1)])
        for k in range(5):
            torch.testing.assert_close(out["concept_logits"][k], ref.concept_logits[k][:, b], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(out["token_logits"], ref.token_logits[:, b], atol=1e-4, rtol=1e-4)
        assert len(cache.active) == 0 and cache.n_clean == 32 * b


def test_incremental_clean_cache_matches_single_prefill():
    model = tiny_models().eval()
    x = torch.randint(1, V, (1, 75))  # not a multiple of 32
    one, inc = model.new_cache(), model.new_cache()
    model.extend_clean(x, one)
    model.extend_clean(x[:, :40], inc)
    model.extend_clean(x[:, 40:], inc)
    for l in range(model.cfg.n_layers):
        torch.testing.assert_close(one.clean.get(l)[0], inc.clean.get(l)[0], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(one.clean.get(l)[1], inc.clean.get(l)[1], atol=1e-5, rtol=1e-5)


# ----------------------------------------------------------------------------- loss / training

def test_loss_mask_restricts_token_loss():
    model = tiny_models().eval()
    x = torch.randint(1, V, (2, 64))
    mask = torch.zeros_like(x)
    mask[:, 40:] = 1  # train only on part of block 1
    out = model(x, loss_mask=mask)
    expected = F.cross_entropy(out.token_logits[:, 1, 8:].reshape(-1, V), x[:, 40:].reshape(-1))
    torch.testing.assert_close(out.level_losses[5], expected)
    expected_l1 = F.cross_entropy(out.concept_logits[0][:, 1].reshape(-1, 2560),
                                  model.stage1.encode_to_indices(x.view(4, 32))[0].view(2, 2)[:, 1])
    torch.testing.assert_close(out.level_losses[0], expected_l1)


def test_stage1_stays_frozen():
    model = tiny_models().train()
    assert not model.stage1.training
    assert all(not p.requires_grad for p in model.stage1.parameters())
    out = model(torch.randint(1, V, (2, 64)))
    out.loss.backward()
    assert all(p.grad is None for p in model.stage1.parameters())
    assert model.stage1_to_gen.weight.grad.abs().sum() > 0


def test_tiny_overfit_50_steps():
    model = tiny_models().train()
    x = torch.randint(1, V, (4, 64))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-3)
    losses = []
    for _ in range(50):
        out = model(x)
        opt.zero_grad()
        out.loss.backward()
        opt.step()
        losses.append(out.loss.item())
    assert all(v == v for v in losses), "NaN loss"
    assert losses[-1] < 0.5 * losses[0], f"{losses[0]:.3f} -> {losses[-1]:.3f}"


def test_default_100m_config_param_count():
    s1 = BlockConceptAutoencoder(AEConfig())
    model = KaenGenerator(GenConfig(), s1)
    n = model.num_params()
    assert 90e6 < n < 115e6, n
    assert model.lm_head.weight is model.tok_emb.weight


# ----------------------------------------------------------------------------- generation

def test_generate_streams_blocks_and_stops_at_eos():
    model = tiny_models().eval()
    prompt = torch.randint(1, V, (1, 7))
    blocks = list(model.generate(prompt, max_new_blocks=3, sampling=SamplingConfig(repetition_penalty=1.2)))
    assert len(blocks) == 3 and all(b["tokens"].shape == (1, 32) for b in blocks)
    assert [tuple(i.shape) for i in blocks[0]["indices"]] == [(1, r) for r in (1, 2, 4, 8, 16)]
    # force EOS: add a huge EOS bias to the LM head output
    eos = 5

    def bias_eos(_mod, _inp, out):
        out[..., eos] += 100.0
        return out

    model.lm_head.register_forward_hook(bias_eos)
    out = list(model.generate(prompt, max_new_blocks=3, eos_token_id=eos, sampling=SamplingConfig(temperature=0)))
    assert len(out) == 1 and out[0]["eos"] and out[0]["tokens"].shape[1] < 32


# ----------------------------------------------------------------------------- unaligned clean prefix

@pytest.mark.parametrize("prefix_len", [1, 13, 31])
def test_prefix_mask_has_no_leakage_and_continuous_positions(prefix_len):
    layout = build_layout(3, [1, 2, 4, 8, 16], 32, prefix_len=prefix_len)
    mask = build_hybrid_mask(layout)
    assert_no_leakage(mask, layout)
    act = layout.is_active
    assert layout.position_ids[~act].tolist() == list(range(prefix_len + 96))
    # block 0's active slots see exactly the prefix; block 1 also sees block 0's tokens
    first = [int(((layout.block_id == b) & act).nonzero()[0]) for b in range(2)]
    assert mask[first[0], ~act].sum() == prefix_len
    assert mask[first[1], ~act].sum() == prefix_len + 32
    assert layout.position_ids[first[1]] == prefix_len + 32


def test_prefix_kv_cache_inference_matches_parallel_training_forward():
    model = tiny_models().eval()
    P, N = 13, 3
    x = torch.randint(1, V, (1, P + 32 * N))
    ref = model(x, prefix_len=P)
    indices = model.stage1.encode_to_indices(x[:, P:].reshape(N, 32))
    for b in range(N):
        cache = model.new_cache()
        model.extend_clean(x[:, : P + 32 * b], cache)
        out = model.decode_block(cache, forced_indices=[idx[b : b + 1] for idx in indices],
                                 forced_tokens=x[:, P + 32 * b : P + 32 * (b + 1)])
        for k in range(5):
            torch.testing.assert_close(out["concept_logits"][k], ref.concept_logits[k][:, b], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(out["token_logits"], ref.token_logits[:, b], atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("levels", [0, 2, 5])
def test_self_concepts_match_greedy_sequential_decoding(levels):
    """forward(concepts="self", l6_levels=k) == decode_block(argmax concepts, concept_levels=k) (P=13)."""
    model = tiny_models().eval()
    P, N = 13, 3
    x = torch.randint(1, V, (1, P + 32 * N))
    ref = model(x, prefix_len=P, concepts="self", l6_levels=levels)
    greedy = SamplingConfig(concept_temperature=0.0)
    for b in range(N):
        cache = model.new_cache()
        model.extend_clean(x[:, : P + 32 * b], cache)
        out = model.decode_block(cache, greedy, forced_tokens=x[:, P + 32 * b : P + 32 * (b + 1)],
                                 concept_levels=levels)
        assert len(out["indices"]) == levels
        for k in range(levels):
            torch.testing.assert_close(out["concept_logits"][k], ref.concept_logits[k][:, b], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(out["token_logits"], ref.token_logits[:, b], atol=1e-4, rtol=1e-4)


def test_per_block_l6_cutoff_matches_kv_cache_decoding():
    model = tiny_models().eval()
    P, N = 13, 3
    cut = [0, 2, 5]
    x = torch.randint(1, V, (1, P + 32 * N))
    ref = model(x, prefix_len=P, l6_levels=torch.tensor([cut]))
    indices = model.stage1.encode_to_indices(x[:, P:].reshape(N, 32))
    for b in range(N):
        cache = model.new_cache()
        model.extend_clean(x[:, : P + 32 * b], cache)
        out = model.decode_block(cache, forced_indices=[idx[b : b + 1] for idx in indices],
                                 forced_tokens=x[:, P + 32 * b : P + 32 * (b + 1)], concept_levels=cut[b])
        torch.testing.assert_close(out["token_logits"], ref.token_logits[:, b], atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("levels", [0, 2])
def test_l6_cutoff_hides_higher_concept_levels(levels, monkeypatch):
    """Level 6 with cutoff k must not depend on concept codes of levels > k (input nor attention)."""
    model = tiny_models().eval()
    x = torch.randint(1, V, (2, 64))
    idx = model.stage1.encode_to_indices(x.view(-1, 32))
    other = [i if k < levels else torch.randint(0, 2560, i.shape) for k, i in enumerate(idx)]
    monkeypatch.setattr(model.stage1, "encode_to_indices", lambda blocks: idx)
    a = model(x, l6_levels=levels)
    monkeypatch.setattr(model.stage1, "encode_to_indices", lambda blocks: other)
    b = model(x, l6_levels=levels)
    torch.testing.assert_close(a.token_logits, b.token_logits)
    assert not torch.allclose(model(x).token_logits, b.token_logits)  # all levels: codes do matter


def test_training_samples_l6_cutoff_from_config():
    model = tiny_models()
    model.cfg.concept_dropout_probs = [1.0, 0, 0, 0, 0, 0]  # always cutoff 0
    x = torch.randint(1, V, (2, 64))
    trained = model.train()(x)
    ref = model.eval()(x, l6_levels=0)
    torch.testing.assert_close(trained.token_logits, ref.token_logits)
    torch.testing.assert_close(trained.loss, ref.loss)


def test_prefix_tokens_get_no_loss():
    model = tiny_models().eval()
    x = torch.randint(1, V, (2, 13 + 64))
    a = model(x, prefix_len=13)
    mask = torch.ones_like(x)
    mask[:, :13] = 0
    b = model(x, loss_mask=mask, prefix_len=13)
    torch.testing.assert_close(a.loss, b.loss)


# ----------------------------------------------------------------------------- flex_attention backend

def test_flex_backend_falls_back_with_warning_when_unavailable(monkeypatch):
    import kaen.models.blocks as blocks

    monkeypatch.setattr(blocks, "flex_unavailable_reason", lambda: "native Windows has no Triton")
    with pytest.warns(UserWarning, match="falling back to 'sdpa'"):
        assert blocks.resolve_attn_backend("flex") == "sdpa"
    with pytest.raises(ValueError):
        blocks.resolve_attn_backend("xformers")


@pytest.mark.parametrize("prefix_len,cut", [(0, None), (13, None), (13, [[0, 3], [5, 1]])])
def test_flex_mask_matches_sdpa_path(prefix_len, cut):
    """Runs flex_attention's eager reference on CPU: proves the block mask equals the dense mask."""
    blocks = pytest.importorskip("kaen.models.blocks")
    if blocks.flex_attention is None:
        pytest.skip("flex_attention not available in this torch")
    model = tiny_models().eval()
    x = torch.randint(1, V, (2, prefix_len + 64))
    l6 = None if cut is None else torch.tensor(cut)
    with torch.no_grad():  # flex has no CPU backward
        ref = model(x, prefix_len=prefix_len, l6_levels=l6)
        model.attn_backend = "flex"  # force the flex path (bypasses the platform check)
        out = model(x, prefix_len=prefix_len, l6_levels=l6)
    torch.testing.assert_close(out.token_logits, ref.token_logits, atol=1e-4, rtol=1e-4)
    for k in range(5):
        torch.testing.assert_close(out.concept_logits[k], ref.concept_logits[k], atol=1e-4, rtol=1e-4)


# ----------------------------------------------------------------------------- eval script

def test_evaluate_reports_teacher_and_self_at_every_cutoff():
    import importlib.util
    import pathlib
    path = pathlib.Path(__file__).parents[1] / "scripts" / "train_stage2.py"
    spec = importlib.util.spec_from_file_location("train_stage2", path)
    ts2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ts2)

    model = tiny_models()
    tc = {"eval_batches": 1, "batch_size": 2, "random_prefix": True}
    data = ts2.BlockData({"synthetic": True}, 32 * 3, V, "val", torch.device("cpu"), seed=0)
    m = ts2.evaluate(model, data, tc, torch.no_grad)
    for pre in ["val"] + [f"val_self{k}" for k in range(6)]:
        assert 0.0 <= m[f"{pre}/acc_L6tok"] <= 1.0 and m[f"{pre}/loss_L6tok"] > 0
    assert model.training  # evaluate restores train mode


def test_three_level_stage1_small_codebook_works_end_to_end():
    """Stage 1 with level_schedule [1, 4, 16] and a 64-code FSQ: train/infer equivalence incl. cutoffs."""
    torch.manual_seed(0)
    s1 = BlockConceptAutoencoder(AEConfig(vocab_size=V, d_model=32, n_heads=4, n_enc_layers=1, n_dec_layers=1,
                                          level_schedule=[1, 4, 16], fsq_levels=[4, 4, 4], level_dropout_p=0.0))
    cfg = GenConfig(vocab_size=V, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, max_seq_len=512,
                    level_schedule=[1, 4, 16], level_loss_weights=[1, 1, 1, 2],
                    concept_dropout_probs=[0.3, 0.3, 0.2, 0.2])
    model = KaenGenerator(cfg, s1)
    assert model.concept_head.out_features == 64 and model.n_concept_levels == 3
    P, N, cut = 5, 3, [0, 1, 3]
    x = torch.randint(1, V, (1, P + 32 * N))
    model.train()(x, prefix_len=P).loss.backward()  # sampled cutoffs, 4 level losses
    model.eval()
    ref = model(x, prefix_len=P, l6_levels=torch.tensor([cut]))
    indices = model.stage1.encode_to_indices(x[:, P:].reshape(N, 32))
    assert [i.shape[-1] for i in indices] == [1, 4, 16]
    for b in range(N):
        cache = model.new_cache()
        model.extend_clean(x[:, : P + 32 * b], cache)
        out = model.decode_block(cache, forced_indices=[idx[b : b + 1] for idx in indices],
                                 forced_tokens=x[:, P + 32 * b : P + 32 * (b + 1)], concept_levels=cut[b])
        torch.testing.assert_close(out["token_logits"], ref.token_logits[:, b], atol=1e-4, rtol=1e-4)


def test_ar_baseline_is_causal_and_learns():
    import importlib.util
    import pathlib
    path = pathlib.Path(__file__).parents[1] / "scripts" / "train_ar_baseline.py"
    spec = importlib.util.spec_from_file_location("train_ar_baseline", path)
    ar = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ar)

    torch.manual_seed(0)
    model = ar.ARBaseline(V, 32, 2, 4, 2, max_seq_len=64)
    x = torch.randint(1, V, (4, 33))
    first, _ = model(x)
    # causal: the loss of the first 10 predictions ignores later tokens
    y = x.clone()
    y[:, 11:] = torch.randint(1, V, (4, 22))
    torch.testing.assert_close(model(x[:, :11])[0], model(y[:, :11])[0])
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(60):
        loss, _ = model(x)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < first.item() * 0.5


def _load_script(name: str):
    import importlib.util
    import pathlib
    import sys
    scripts = pathlib.Path(__file__).parents[1] / "scripts"
    sys.path.insert(0, str(scripts))
    spec = importlib.util.spec_from_file_location(name, scripts / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("val_from_holdout", [False, True])
def test_precomputed_concepts_match_on_the_fly_encoding(tmp_path, val_from_holdout):
    from contextlib import nullcontext
    enc, ts2 = _load_script("encode_concepts"), _load_script("train_stage2")
    model = tiny_models().eval()
    stream = torch.randint(1, V, (32 * 3 * 40 + 7,), dtype=torch.int16)  # 40 rows of 3 blocks + a tail
    path = tmp_path / "tokens.bin"
    stream.numpy().tofile(path)
    codes = enc.encode_stream(model.stage1, str(path), batch_blocks=16, device="cpu", amp=nullcontext)
    assert codes.dtype == torch.int16 and codes.shape == (len(stream) // 32, 31)
    pt = tmp_path / "codes.pt"
    torch.save({"codes": codes, "level_schedule": [1, 2, 4, 8, 16], "block_size": 32, "stage1_checkpoint": "x",
                "stage1_step": 0, "stage1_fingerprint": enc.stage1_fingerprint(model.stage1)}, pt)

    data_cfg = {"train_bin": str(path), "val_bin": None if val_from_holdout else str(path)}
    split = "val" if val_from_holdout else "train"
    data = ts2.BlockData(data_cfg, 32 * 3, V, split, torch.device("cpu"), seed=0)
    ts2.attach_concepts(data, str(pt), model)
    tc = {"batch_size": 4, "random_prefix": True}
    for _ in range(3):
        x, mask, p, ci = ts2.get_batch(data, tc, model)
        ref = model.stage1.encode_to_indices(x[:, p:].reshape(-1, 32))
        for a, b in zip(ci, ref):
            assert torch.equal(a, b)
        torch.testing.assert_close(model(x, prefix_len=p, concept_indices=ci).loss, model(x, prefix_len=p).loss)

    other = tiny_models(seed=1)
    with pytest.raises(ValueError, match="another Stage 1"):
        ts2.attach_concepts(data, str(pt), other)


def test_scheduled_sampling_feeds_own_greedy_concepts():
    """concept_sample_prob=1: every block's concept inputs are the argmax of a teacher-forced pass."""
    model = tiny_models()
    x = torch.randint(1, V, (2, 13 + 64))
    model.eval()
    ref_teacher = model(x, prefix_len=13)
    pred = [lg.argmax(-1).reshape(-1, lg.shape[2]) for lg in ref_teacher.concept_logits]
    expected = model(x, prefix_len=13, concept_indices=pred)  # inputs = own predictions
    model.cfg.concept_sample_prob = 1.0
    out = model.train()(x, prefix_len=13)
    torch.testing.assert_close(out.token_logits, expected.token_logits)
    for a, b in zip(out.concept_logits, expected.concept_logits):
        torch.testing.assert_close(a, b)
    torch.testing.assert_close(out.level_losses[0], ref_teacher.level_losses[0])  # targets stay Stage 1 codes
    model.cfg.concept_sample_prob = 0.0
    torch.testing.assert_close(model(x, prefix_len=13).token_logits, ref_teacher.token_logits)


@pytest.mark.parametrize("block_size,prefix_len", [(1, 0), (4, 3), (8, 5)])
def test_block_parallel_lm_sees_only_history_before_each_block(block_size, prefix_len):
    ar = _load_script("train_ar_baseline")
    torch.manual_seed(0)
    model = ar.BlockParallelLM(V, 32, 2, 4, 2, block_size=block_size, max_seq_len=128).eval()
    N = 3
    x = torch.randint(1, V, (2, prefix_len + N * block_size))
    a = model.logits(x, prefix_len)
    y = x.clone()
    start = prefix_len + block_size  # change block 1 (and later): blocks 0 and 1 must not move
    y[:, start:] = torch.randint(1, V, y[:, start:].shape)
    b = model.logits(y, prefix_len)
    torch.testing.assert_close(a[:, : 2 * block_size], b[:, : 2 * block_size])
    assert not torch.allclose(a[:, 2 * block_size :], b[:, 2 * block_size :])  # block 2 sees block 1
    loss, acc = model(x, prefix_len)
    assert loss.item() > 0 and 0 <= acc.item() <= 1


# ----------------------------------------------------------------------------- option A: token-causal level

def tiny_ar_models(seed: int = 0) -> KaenGenerator:
    torch.manual_seed(seed)
    s1 = BlockConceptAutoencoder(AEConfig(vocab_size=V, d_model=32, n_heads=4, n_enc_layers=1, n_dec_layers=1,
                                          level_schedule=[1, 4, 16], fsq_levels=[4, 4, 4], level_dropout_p=0.0))
    cfg = GenConfig(vocab_size=V, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, max_seq_len=512,
                    level_schedule=[1, 4, 16], level_loss_weights=[1, 1, 1, 2], token_ar=True)
    return KaenGenerator(cfg, s1)


@pytest.mark.parametrize("prefix_len", [0, 13])
def test_token_causal_mask_has_no_leakage(prefix_len):
    layout = build_layout(3, [1, 4, 16], 32, prefix_len=prefix_len, token_causal=True)
    mask = build_hybrid_mask(layout)
    assert_no_leakage(mask, layout)
    # token slot j of block 1 reads exactly tokens 0..j-1 of block 1
    tok = (layout.block_id == 1) & (layout.level_id == 3)
    q = int(tok.nonzero()[5])  # j = 5
    own_clean = (~layout.is_active) & (layout.block_id == 1)
    assert mask[q, own_clean].sum() == 5
    bad = mask.clone()
    bad[q, int(own_clean.nonzero()[5])] = True  # token 5 itself
    with pytest.raises(AssertionError, match="own/future clean"):
        assert_no_leakage(bad, layout)


def test_token_causal_logits_ignore_current_and_later_tokens():
    model = tiny_ar_models().eval()
    x = torch.randint(1, V, (2, 7 + 96))
    y = x.clone()
    y[:, 7 + 32 + 10 :] = torch.randint(1, V, y[:, 7 + 32 + 10 :].shape)  # block 1 from token 10 on
    a, b = model(x, prefix_len=7, l6_levels=0), model(y, prefix_len=7, l6_levels=0)  # no concepts: tokens only
    torch.testing.assert_close(a.token_logits[:, :1], b.token_logits[:, :1])
    torch.testing.assert_close(a.token_logits[:, 1, :11], b.token_logits[:, 1, :11])  # slots 0..10 see tokens < 10
    assert not torch.allclose(a.token_logits[:, 1, 11:], b.token_logits[:, 1, 11:])


def test_token_causal_kv_cache_decoding_matches_parallel_forward():
    model = tiny_ar_models().eval()
    P, N, cut = 13, 3, [0, 2, 3]
    x = torch.randint(1, V, (1, P + 32 * N))
    ref = model(x, prefix_len=P, l6_levels=torch.tensor([cut]))
    indices = model.stage1.encode_to_indices(x[:, P:].reshape(N, 32))
    cache = model.new_cache()
    model.extend_clean(x[:, :P], cache)
    for b in range(N):  # one cache for the whole sequence: each block commits its tokens itself
        out = model.decode_block(cache, forced_indices=[idx[b : b + 1] for idx in indices],
                                 forced_tokens=x[:, P + 32 * b : P + 32 * (b + 1)], concept_levels=cut[b])
        torch.testing.assert_close(out["token_logits"], ref.token_logits[:, b], atol=1e-4, rtol=1e-4)
        for k in range(cut[b]):
            torch.testing.assert_close(out["concept_logits"][k], ref.concept_logits[k][:, b], atol=1e-4, rtol=1e-4)
        assert cache.n_clean == P + 32 * (b + 1) and len(cache.active) == 0


def test_token_causal_generate_streams_whole_blocks():
    model = tiny_ar_models().eval()
    blocks = list(model.generate(torch.randint(1, V, (1, 5)), max_new_blocks=2,
                                 sampling=SamplingConfig(concept_temperature=0.0), concept_levels=1))
    assert len(blocks) == 2 and all(b["tokens"].shape == (1, 32) for b in blocks)


def test_token_causal_flex_mask_matches_sdpa_path():
    blocks = pytest.importorskip("kaen.models.blocks")
    if blocks.flex_attention is None:
        pytest.skip("flex_attention not available in this torch")
    model = tiny_ar_models().eval()
    x = torch.randint(1, V, (2, 13 + 64))
    l6 = torch.tensor([[0, 3], [2, 1]])
    with torch.no_grad():
        ref = model(x, prefix_len=13, l6_levels=l6)
        model.attn_backend = "flex"
        out = model(x, prefix_len=13, l6_levels=l6)
    torch.testing.assert_close(out.token_logits, ref.token_logits, atol=1e-4, rtol=1e-4)
