"""notebooks/kaen_mtp_kaggle.ipynb, the only way training runs: every PHASE against fake runs (tests/nb_dryrun.py),
and its log parser against a real trainer log, so a changed print in the trainer fails here, not on Kaggle."""
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB = os.path.join(ROOT, "notebooks", "kaen_mtp_kaggle.ipynb")
IMPORTS = ("import glob, hashlib, importlib.util, json, math, os, re, shutil, signal, statistics, subprocess, sys, "
           "threading, time\nT_START = time.time()\n")


@pytest.mark.slow  # ~80 s, mostly the notebook's lane polling
@pytest.mark.parametrize("nb", [NB, os.path.join(ROOT, "notebooks", "kaen_moe1b_kaggle.ipynb")])  # round 33's copy
def test_notebook_dry_run_of_every_phase(nb):
    r = subprocess.run([sys.executable, os.path.join(ROOT, "tests", "nb_dryrun.py"), nb], capture_output=True,
                       text=True, encoding="utf-8", timeout=900, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    assert r.returncode == 0 and "DRY RUN OK" in r.stdout, r.stdout[-3000:] + r.stderr[-3000:]


@pytest.mark.slow  # trains 4 steps on CPU in a subprocess
def test_notebook_parses_a_real_trainer_log(tmp_path):
    from test_mtp import _train
    _, rec, log = _train(tmp_path, "run", 1, 4)
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "run.log").write_text(log, encoding="utf-8")
    cells = ["".join(c["source"]) for c in json.load(open(NB, encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
    settings, setup = cells[0], cells[1]
    ns: dict = {}
    exec(settings + "\n" + IMPORTS, ns)
    ns.update(OUT=str(tmp_path), CKPT=str(tmp_path), LOGS=str(tmp_path / "logs"), COMMIT="abc1234",
              TRAIN_BIN="train.bin", VAL_BIN="val.bin", OUT_DTYPE=True)
    exec(setup[setup.index('CFG = "configs'):], ns)  # the notebook's helpers: parse_log, evals, ...
    r = ns["parse_log"]("run")
    last = [x for x in rec if "val/loss" in x][-1]
    assert r["s_step"] > 0 and r["tok_s"] > 0 and r["warmup"] is not None and r["finite"], r
    assert r["val_loss"] == pytest.approx(last["val/loss"], abs=1e-4) and r["t_eval"] is not None, r
    assert ns["evals"]("run")[4]["val/loss"] == last["val/loss"]


def test_notebook_setup_checks_every_dataset_and_the_tokenizer_its_ids_are_in(tmp_path):
    """The setup's data check (round 24: kaen-data-v2 for one lane, its D2 re-encode for the other), on small fakes."""
    import hashlib
    import re
    import numpy as np
    cells = ["".join(c["source"]) for c in json.load(open(NB, encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
    settings, setup = cells[0], cells[1]
    block = setup[setup.index("EXPECTED = {"): setup.index('CFG = "configs')]
    sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    inp, repo = tmp_path / "input", tmp_path / "repo"
    (repo / "tokenizer").mkdir(parents=True)
    (repo / "tokenizer" / "tokenizer.json").write_text("A")

    def dataset(name, n_train, reencode=None):  # train.bin's size tells the datasets apart
        d = inp / "datasets" / "u" / name
        d.mkdir(parents=True)
        for f, n in (("train.bin", n_train), ("val.bin", 30), ("val_v2.bin", 40 + n_train % 7)):
            np.arange(n, dtype=np.uint16).__add__(n_train).tofile(d / f)
        files = {f: {"tokens": os.path.getsize(d / f) // 2, "sha256": sha(d / f)} for f in ("train.bin", "val.bin", "val_v2.bin")}
        if reencode:
            (d / "tokenizer.json").write_text("D2")
            reencode = {"tokenizer_sha256": sha(d / "tokenizer.json"), "from": reencode}
        json.dump({"files": files, **({"reencode": reencode} if reencode else {})}, open(d / "manifest.json", "w"))
        return d, files

    v2, f2 = dataset("kaen-data-v2", 1000)
    d2, fd = dataset("kaen-data-v2-d2", 990, {"tokenizer_sha256": sha(repo / "tokenizer" / "tokenizer.json"), "files": f2})
    small = {"v2": {"train.bin": (1000, f2["train.bin"]["sha256"][:12]), "val.bin": (30, f2["val.bin"]["sha256"][:12]),
                    "val_v2.bin": (f2["val_v2.bin"]["tokens"], None)},
             "v2-d2": {f: (fd[f]["tokens"], fd[f]["sha256"][:12]) for f in fd}}
    code = re.sub(r"EXPECTED = \{.*?\n\}\n", f"EXPECTED = {small!r}\n", block, count=1, flags=re.S)
    code = code.replace("/kaggle/input", inp.as_posix())

    def setup_ns(**kw):
        ns = {}
        exec(settings + "\n" + IMPORTS, ns)
        ns.update({"REPO": repo.as_posix(), "PHASE": "DEV", "DATA": "v2", "DEV_DATA": {"gpu1": "v2-d2"}, **kw})
        exec(code, ns)
        return ns

    ns = setup_ns()
    posix = lambda d: {k: v.replace(os.sep, "/") for k, v in d.items()}  # glob's separators on Windows
    assert posix(ns["DATASETS"]) == {"v2": v2.as_posix(), "v2-d2": d2.as_posix()}, ns["DATASETS"]
    assert posix(ns["TOKENIZERS"]) == {"v2": f"{repo.as_posix()}/tokenizer/tokenizer.json",
                                       "v2-d2": f"{d2.as_posix()}/tokenizer.json"}, ns["TOKENIZERS"]
    assert ns["TRAIN_BIN"].replace(os.sep, "/") == f"{v2.as_posix()}/train.bin" and ns["rows"] == 1000 // 257
    assert list(setup_ns(PHASE="P1")["DATASETS"]) == ["v2"]  # DEV_DATA: DEV only
    m = json.load(open(d2 / "manifest.json"))
    for path, text, err in ((d2 / "tokenizer.json", "D3", "is not the tokenizer"),  # not the re-encode's tokenizer
                            (d2 / "manifest.json", json.dumps({**m, "reencode": {**m["reencode"], "from": {
                                **m["reencode"]["from"], "tokenizer_sha256": "0" * 64}}}), "is not kaen-data-v2 re-encoded"),
                            (v2 / "val_v2.bin", None, "is not kaen-data-v2's val_v2.bin")):  # its manifest's sha256
        keep = open(path, "rb").read()
        open(path, "wb").write(keep[::-1] if text is None else text.encode())
        with pytest.raises(AssertionError, match=err):
            setup_ns()
        open(path, "wb").write(keep)
    os.rename(d2 / "train.bin", d2 / "train.bin.x")
    with pytest.raises(AssertionError, match="add kaen-data-v2-d2 as input"):
        setup_ns()
