import os
import sys
from array import array

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "scripts"))
pytest.importorskip("tokenizers")
import train_tokenizer as tt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(__file__))


def test_tokenizer_trains_and_roundtrips():
    tok = tt.train(list(tt.SAMPLES.values()) * 50, vocab_size=400, min_frequency=1)
    ratios = tt.sanity_check(tok)  # lossless round-trip of every sample, special tokens atomic
    assert set(ratios) == set(tt.SAMPLES)
    # pre-tokenizer isolates digits, Thai runs and indentation
    pieces = [p for p, _ in tok.pre_tokenizer.pre_tokenize_str("x = 123")]
    assert "1" in pieces[-3] and "3" in pieces[-1]


def test_streaming_encode_is_lossless(tmp_path):
    tok = tt.train(list(tt.SAMPLES.values()) * 50, vocab_size=400, min_frequency=1)
    text = "".join(f"{v}\n" for v in tt.SAMPLES.values()) * 20
    src = tmp_path / "corpus.txt"
    src.write_text(text, encoding="utf-8", newline="")
    out = tmp_path / "train.bin"
    n = tt.encode_to_bin(tok, [str(src)], str(out), chunk_chars=300, batch_chunks=3)  # many small chunks
    ids = array("H")
    ids.frombytes(out.read_bytes())
    assert len(ids) == n and ids[-1] == tok.token_to_id("<|eos|>")
    assert tok.decode(list(ids[:-1]), skip_special_tokens=False) == text


def test_the_committed_tokenizer_loads_with_its_special_ids():
    """tokenizer/tokenizer.json, as the scripts load it: 32768 ids, pad 0 and eos 2 (the ids train.bin holds)."""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(ROOT, "tokenizer", "tokenizer.json"))
    assert tok.get_vocab_size() == 32768 and tok.token_to_id("<|pad|>") == 0 and tok.token_to_id("<|eos|>") == 2
    tt.sanity_check(tok)
