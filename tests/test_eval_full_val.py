"""scripts/eval_full_val.py --sources: each source's segment of a kaen-data-v2 val_v2.bin, evaluated on its own, is the
loss of that source's val file alone."""
import json
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import eval_full_val  # noqa: E402
from test_mtp import V, tiny  # noqa: E402
from train_ar_baseline import BlockData, evaluate  # noqa: E402


@pytest.mark.parametrize("moe", [0, 4])
def test_sources_split_val_v2_by_the_manifest(tmp_path, monkeypatch, moe):
    """moe: a MoE checkpoint (round 26's lane) evaluates the same way; its routing bias is loaded with it."""
    model, L = tiny(0, moe_experts=moe), 17  # seq_len 16 + 1 target
    if moe:
        for b in model.layers:
            b.mlp.bias.copy_(torch.tensor([0.5, 0.0, 0.0, -0.5]))
    rng = np.random.default_rng(0)
    seg = {"a": rng.integers(0, V, 40 * L + 3), "b": rng.integers(0, V, 25 * L + 5)}  # row tails: cut per source
    for s, ids in seg.items():
        ids.astype(np.uint16).tofile(tmp_path / f"{s}.bin")
    np.concatenate(list(seg.values())).astype(np.uint16).tofile(tmp_path / "val_v2.bin")
    json.dump({"train_order": ["a", "b"], "sources": {s: {"val_tokens": len(ids)} for s, ids in seg.items()}},
              open(tmp_path / "manifest.json", "w"))
    tc = {"seq_len": L - 1, "batch_size": 7, "seed": 0}
    torch.save({"model": model.state_dict(), "step": 1, "config": {
        "model": {"vocab_size": V, "d_model": 32, "n_layers": 2, "n_heads": 4, "n_kv_heads": 2, "max_seq_len": 256,
                  "mtp_depth": 0, "moe_experts": moe}, "train": tc, "data": {"val_bin": str(tmp_path / "a.bin")}}}, tmp_path / "ckpt.pt")

    for extra in (["--sources", str(tmp_path)], []):  # per source | the checkpoint's own val_bin
        monkeypatch.setattr(sys, "argv", ["eval_full_val.py", str(tmp_path / "ckpt.pt"), "--amp-dtype", "fp32",
                                          *extra, "--json", str(tmp_path / "out.json")])
        eval_full_val.main()
        got = json.load(open(tmp_path / "out.json"))[str(tmp_path / "ckpt.pt")]
        assert list(got) == (["a", "b"] if extra else ["val"])
        for name, r in got.items():
            data = BlockData({"val_bin": str(tmp_path / f"{'a' if name == 'val' else name}.bin")}, L, V, "val",
                             torch.device("cpu"), 0)
            ref = evaluate(model, data, tc, lambda: torch.autocast("cpu", enabled=False))
            assert r["rows"] == len(data.blocks) == (25 if name == "b" else 40)
            assert r["val/loss"] == pytest.approx(ref["val/loss"], rel=1e-6) and r["val/acc"] == pytest.approx(ref["val/acc"])
            if extra:  # every token of the source counts in its text bytes, rows' first tokens and tails too
                lens = eval_full_val.token_lengths(os.path.join(eval_full_val.ROOT, "tokenizer", "tokenizer.json"))
                assert r["text_bytes"] == sum(lens[i] for i in seg[name]) > r["bytes"] > 0, r
