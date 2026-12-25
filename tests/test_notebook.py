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
def test_notebook_dry_run_of_every_phase():
    r = subprocess.run([sys.executable, os.path.join(ROOT, "tests", "nb_dryrun.py"), NB], capture_output=True,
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
