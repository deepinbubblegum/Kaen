"""Dry run of every PHASE of notebooks/kaen_mtp_kaggle.ipynb with a fake run() that writes logs / bench JSON in
the trainer's and the bench's formats (tests/test_notebook.py checks the parser against a real trainer log).

    python tests/nb_dryrun.py notebooks/kaen_mtp_kaggle.ipynb   # prints DRY RUN OK; tests/test_notebook.py runs it
"""
import contextlib, glob, io, json, math, os, re, shutil, sys, tempfile, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from bench_mtp_decode import PARTS, WALKS, print_profile, print_tree_probe  # noqa: E402  (the fake logs: real reports)
from train_ar_baseline import load_config  # noqa: E402  (every training command's --set items, against its config)

nb = json.load(open(sys.argv[1], encoding="utf-8"))
cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
settings, setup, _env, phase_cell = cells
helpers = setup[setup.index('CFG = "configs'):]
OUT = tempfile.mkdtemp().replace("\\", "/")
FAIL_GRAPH, CMDS, FAIL, LANES, TIMEOUTS = set(), [], set(), [], {}  # LANES: {gpu: job names} of every lanes() call  # FAIL: "liger" (not installable) / "compile" (Inductor crashes)  # amp dtypes whose CUDA graph smoke test crashes; every command run


def arg(cmd, flag):
    i = cmd.index(flag) + 1
    return cmd[i: next((j for j in range(i, len(cmd)) if cmd[j].startswith("--")), len(cmd))]


def fake_profile(ks):
    step = {"AR step": {"AR": 3500.0}}
    for k in ks:
        pieces = {"begin": 15.0, **{f"{p}({j})": 330.0 if p == "window" else 80.0 for j in range(1, k + 1)
                                    for p in ("window", "draft")}, "verify": 3500.0 + 300 * k}
        for n, v in pieces.items():
            step.setdefault(n, {})[f"k={k}"] = v
        step.setdefault("step (one graph)", {})[f"k={k}"] = 0.98 * sum(pieces.values())
        step.setdefault("sum of pieces", {})[f"k={k}"] = sum(pieces.values())
    Ts, sdpa = range(1, max([2, *ks]) + 2), "SDPA, shared bias (before)"  # as profile_step
    trunk = {n: {f"T={T}": 100.0 * (i + 1) + 20 * T for T in Ts} for i, n in enumerate(PARTS)}
    alt = {n: {f"T={T}": 700.0 for T in Ts} for n in (sdpa, "baddbmm + softmax + bmm, float16 scores", "RoPE per block (before)")}
    err = {n: {f"T={T}": 1e-4 for T in Ts} for n in (sdpa, "baddbmm + softmax + bmm, float32 scores")}
    e2e = {"AR": {"prefill_ms": 12.0, "loop_ms": 440.0, "steps": 127.0, "accepted": 0.0},
           **{f"k={k}": {"prefill_ms": 14.0, "loop_ms": 340.0, "steps": 80.0 - 15 * k, "accepted": 50.0 + 10 * k} for k in ks}}
    return {"timer": "CUDA graphs", "dtype": "float16", "reps": 30, "inner": 10, "S": 389, "reset_us": {"AR": 10.0},
            "step": step, "trunk": trunk, "alt": alt, "attn_err": err, "N": 128, "prompts": 15, "e2e": e2e}


def fake_probe(real):
    res = {}
    for st, n in (("python", 1), ("real:thai", 15), ("real:latin", 24), ("real:code", 1), ("real:all", real))[real == 0:]:
        tf = dict(zip(WALKS, (1.6, 1.7, 2.0, 2.2)))  # k=1, k=1 top-2, k=2, tree 5
        res[st] = {"n": n, "positions": 128 * n, "t2_r1": 0.62, "t2_r2": 0.11, "t3_r1": 0.55, "t3_r2": 0.12,
                   "tok_fwd": tf, "decoded": tf["k=2"], "same": n}
    return res


def fake_ks(cmd):  # bench_mtp_decode.py keeps the --draft-k values <= the checkpoint's MTP depth
    cfg = fake_load(arg(cmd, "--ckpt")[0])["config"]
    return [int(k) for k in arg(cmd, "--draft-k") if not isinstance(cfg, dict) or int(k) <= cfg["model"]["mtp_depth"]]


def fake_bench_json(cmd, log):
    if "--tree-probe" in cmd:
        res, buf = fake_probe(int(arg(cmd, "--real")[0])), io.StringIO()
        json.dump({"probe": res}, open(arg(cmd, "--json")[0], "w"))
        with contextlib.redirect_stdout(buf):
            print_tree_probe(res, 128, int(arg(cmd, "--draft-vocab")[0]), 1.3, arg(cmd, "--amp-dtype")[0])
        open(log, "w").write("[bench] ...\n" + buf.getvalue())
        return True
    if "--profile-step" in cmd:
        ks, buf = fake_ks(cmd), io.StringIO()
        prof = {**fake_profile(ks), "dtype": {"fp32": "float32"}.get(arg(cmd, "--amp-dtype")[0], "float16")}
        json.dump({"profile": prof}, open(arg(cmd, "--json")[0], "w"))
        with contextlib.redirect_stdout(buf):
            print_profile(prof, ks)
        open(log, "w").write("[bench] ...\n" + buf.getvalue())
        return True
    engines, vocab = arg(cmd, "--engine"), [int(v) for v in arg(cmd, "--draft-vocab")]
    ks = fake_ks(cmd)
    amp, real = arg(cmd, "--amp-dtype")[0], int(arg(cmd, "--real")[0])
    if "graph" in engines and amp in FAIL_GRAPH:
        open(log, "w").write("[bench] ...\nRuntimeError: CUDA error: operation not permitted when stream is capturing\n")
        return False
    N = {"real:thai": 15, "real:latin": 24, "real:code": 9, "real:all": 48, "thai": 1}
    sets = ["thai"] if real == 0 else ["thai", "english", "python", "real:thai", "real:latin", "real:code", "real:all"]
    rows = []
    for e in engines:
        pre, base = ("" if e == "eager" else e + " "), {"eager": 150.0, "static": 140.0, "graph": 600.0}[e]
        base *= 0.98 if "_on_" in arg(cmd, "--json")[0] and "/gpu1/" in arg(cmd, "--ckpt")[0] else 1  # DEV_XBENCH's A/B
        for st in sets:
            n = N.get(st, 1)
            rows.append(dict(set=st, decoder=pre + "AR", engine=e, k=0, vocab=0, n=n, same=n,
                             distinct4=0.8, tok_fwd=1.0, tok_s=base, speedup=1.0))
            for k, K in [(k, K) for k in ks for K in vocab]:
                tau = 1.9 - 0.3 * (k == 1) - 0.1 * (K == 4096) - 0.15 * (st == "real:thai" and K > 0)
                sp = tau * (0.75 if not K else 0.9)
                same = n - (amp == "fp16" and st == "real:all")
                name = pre + f"k={k}" + (f" v{K}" if K else "")
                if "--only" in cmd and name not in arg(cmd, "--only"):
                    continue
                rows.append(dict(set=st, decoder=name, engine=e, k=k, vocab=K, n=n,
                                 same=same, distinct4=0.8, tok_fwd=tau, tok_s=base * sp, speedup=sp))
    json.dump({"rows": rows}, open(arg(cmd, "--json")[0], "w"))
    open(log, "w").write("[bench] ok\n")
    return True


def fake_heads(loss, depth, sl):
    """val/mtp{k}_* of a depth-`depth` run at main val loss `loss` (+ the top-K metrics if sl)."""
    rec = {}
    for k, (d, acc, d_sl, acc_sl) in enumerate([(0.1, 0.28, -0.3, 0.331), (0.07, 0.29, -0.2, 0.30),
                                                (0.3, 0.2, -0.1, 0.25)][:depth], 1):
        rec.update({f"val/mtp{k}_loss": loss + d, f"val/mtp{k}_acc": acc}, **(
            {f"val/mtp{k}_sl_loss": loss + d_sl, f"val/mtp{k}_sl_acc": acc_sl} if sl else {}))
    return rec


def fake_run(cmd, log, gpus="0", timeout=900):
    os.makedirs(os.path.dirname(log), exist_ok=True)
    name = os.path.basename(log)[:-4]
    lines = []
    CMDS.append((name, cmd))
    TIMEOUTS[name] = timeout
    if any("eval_full_val.py" in c for c in cmd):  # --sources: {ckpt: {source: metrics}}, as the script writes it
        tok = arg(cmd, "--tokenizer")[0]  # rounds 24-25's other tokenizers: other rows, losses and bytes per token
        k = 1 if "-d2/" in tok else 2 if "-d3b/" in tok else 0
        by = {}
        for i, s in enumerate(("english", "python", "thai", "thai_web")):
            rows, loss, text = 4000 + 100 * i - 50 * k, 3.9 + i / 10 + 0.05 * k, 10_000_000 + 1000 * i  # one text
            t, nb = rows * 256, 9_960_000 + 1000 * i - 100 * k
            by[s] = {"rows": rows, "val/loss": loss, "val/acc": 0.3 + i / 100, "targets": t, "bytes": nb,
                     "val/bpb": loss * t / (nb * math.log(2)), "text_bytes": text}
        json.dump({cmd[2]: by}, open(arg(cmd, "--json")[0], "w"))
        open(log, "w").write("ok\n")
        return True
    if "--json" in cmd:
        return fake_bench_json(cmd, log)
    if any("train_ar_baseline.py" in c for c in cmd):
        load_config(os.path.join(ROOT, arg(cmd, "--config")[0]), arg(cmd, "--set"))  # KeyError: a key the config lacks
        kv = dict(c.split("=", 1) for c in cmd if "=" in c and not c.startswith("--"))
        steps, seed, out = int(kv["train.max_steps"]), int(kv["train.seed"]), kv["train.out_dir"]
        end = steps // 40 * 10 if "--stop-at" in cmd else steps  # --stop-at: the session ends at a quarter of the run
        depth = int(kv.get("model.mtp_depth", 2))  # the pinned P0-P2 configs' default (v1 at HEAD: 0 since 2026-12-27)
        ar = depth == 0
        ddp = "torch.distributed.run" in cmd
        s = 0.132 if ddp else 0.119 if ar else 0.199
        comp, lig = kv.get("train.compile") == "true", kv.get("model.ce_backend") == "liger"
        if comp and "compile" in FAIL:
            open(log, "w").write("torch._inductor.exc.InductorError: RuntimeError: Triton: sm_75 unsupported\n")
            return False
        # its NS steps cost a little; the fake gives it -0.03. shortcut: Muon only from the flag (the config's default,
        # muon in v2-B since 2026-12-26 and v1 since 2026-12-27, is not read): fake numbers only, upgrade if a section
        # asserts a flagless Muon lane
        muon = kv.get("train.optimizer") == "muon"
        s *= (0.8 if comp else 1) * (0.9 if lig else 1) * (1.03 if muon else 1)
        s *= 1.07 if name.endswith("_speed_gpu1") else 1  # GPU1 ~7% slower in some sessions: DEV_EQTIME takes GPU0's
        # the fake gives value_residual -0.01 and prints learned lambdas. shortcut: from the flag only, like Muon (the
        # v2-B / v1 default, true since 2026-12-26 / 27, is not read): upgrade when a section asserts a flagless VR lane
        vres = kv.get("model.value_residual") == "true"
        base = (4.70 if ar else 4.66) + (seed - 1337) * 0.004 - 0.05 * (steps > 4500) - 0.03 * muon - 0.01 * vres
        os.makedirs(out, exist_ok=True)
        every = int(kv.get("train.eval_every", 1500))
        ev_steps = sorted({x for x in range(every, end + 1, every)} | {end} |
                          {int(x) for x in re.findall(r"\d+", kv.get("train.eval_steps", "[3600]")) if int(x) <= end})
        with open(f"{out}/metrics.jsonl", "w") as m:
            for st in range(10, end + 1, 10):
                lines.append(f"step {st:6d} | loss {9 - st / steps:.4f} | acc 0.100 | gnorm "
                             f"{'inf' if st == 10 else '1.20'} | lr 1.50e-03 | scale 65536 | 1.0s | peak 1.0/1.3G\n")
            for st in ev_steps:
                loss = base + 0.5 * (1 - st / steps)
                rec = {"step": st, "train_time": st * s, "val/loss": loss, "val/acc": 0.29}
                sl = kv.get("train.eval_vocab", "0") != "0" or kv.get("model.mtp_vocab", "0") != "0"
                rec.update(fake_heads(loss, depth, sl))
                m.write(json.dumps(rec) + "\n")
                lines.append(f"  eval | loss {loss:.4f} | acc 0.290 | train time {st * s:.1f}s | eval 9.5s\n")
        lines += [f"[stop] --stop-at reached at step {end} of {steps}: --resume continues\n"] * (end < steps)
        lines += [f"[time] step 1 (compile + warmup) {60.0 if comp else 3.0}s | steady {s:.3f} s/step over steps 11..{steps} | "
                  f"{8192 / s:,.0f} tok/s\n",
                  f"[time] training wall-clock (eval excluded) {steps * s:.1f}s for steps 1..{steps}\n",
                  *([f"[optim] Muon lr 1.50e-03 x 0.2 sqrt(max(rows, cols)), Newton-Schulz in "
                     f"{'float16' if kv.get('train.muon_ns_dtype') == 'fp16' else 'float32'} | trunk wd 0.1: 24 tensors\n"] if muon else []),
                  *(["[value residual] v_lambda (own v / v1) per block: " + " | ".join(
                      f"{l} {0.5 + l / 100:.3f}/{0.5 - l / 100:.3f}" for l in range(1, 16)) + "\n"] if vres else []),
                  f"[amp] fp16 GradScaler: 1 of {steps} steps skipped (inf/NaN gradients), final scale 32768\n",
                  "[mem] peak per GPU (allocated/reserved): " + ("1.6/2.0G, 1.6/2.0G" if ddp else "2.10/2.75G") + "\n"]
        json.dump({"model": 1, "optimizer": 2, "scheduler": 3, "scaler": 4, **({"muon": 5} if muon else {}), "step": end,
                   "config": {"model": {"mtp_depth": depth}}}, open(f"{out}/ckpt.pt", "w"))
    elif "pytest" in cmd:
        lines = ["....\n", "3 skipped in 1.0s\n" if "liger" in FAIL and any("compiled_training_step" in c for c in cmd)
                 else "9 passed in 4.0s\n"]
    elif any("bench_mtp_decode.py" in c for c in cmd):
        sp = 1.21 if "fp16" in cmd else 1.17
        lines = ["[bench] ...\n", "\nset         decoder | n | distinct-4 | lossless | tokens/fwd |  tok/s | speed-up\n",
                 "real:all    AR      | 24 |       0.80 |    24/24 |       1.00 |  300.0 |   1.00x\n",
                 f"real:all    k=1     | 24 |       0.80 |    24/24 |       1.60 |  330.0 |   {sp - 0.05:.2f}x\n",
                 f"real:all    k=2     | 24 |       0.80 |    {'23' if 'fp16' in cmd else '24'}/24 |       1.96 |  350.0 |   {sp:.2f}x\n"]
    else:
        lines = ["agreement ok\n"]
    with open(log, "w") as f:
        f.writelines(lines)
    return True


def fake_load(f, **kw):  # a fake checkpoint is a JSON dict (DEV's strip leaves a list)
    try:
        ck = json.load(open(f))
    except ValueError:
        ck = None
    return ck if isinstance(ck, dict) else {"model": 1, "optimizer": 2, "scheduler": 3, "scaler": 4, "step": 1500, "config": 5}


class FakeTorch:  # DEV strips the optimizer state from the final ckpt.pt
    load = staticmethod(fake_load)
    save = staticmethod(lambda obj, f: json.dump(sorted(obj), open(f, "w")))


class FakeSubprocess:  # pip / version probe of P2s: never touch this machine's environment
    @staticmethod
    def run(cmd, **kw):
        CMDS.append(("subprocess", cmd))
        bad = "liger" in FAIL
        out = "" if "pip" in cmd or bad else "0.6.4\n"
        return type("R", (), {"returncode": int(bad), "stdout": out, "stderr": "ERROR: no liger" if bad else ""})()


# DEV sections written for older Settings defaults run on round 14's (the last ones they all passed on), then their own
DEV_OFF = ('DEV_FP32 = DEV_PROFILE = []\nDEV_XBENCH = {}\nDEV_EQTIME = {}\n'  # round 19-21's lane extras, v1 and round
           'DEV_CFG = "configs/mtp_v2b_kaggle_t4x2.yaml"\nDEV_FROM_STEP = 4500\n'  # 20's 7161-step input: off before them
           'DEV_DATA = {}\nDEV_CONTROL = {}\nDEV_NCM_DECODE = ()\n'  # round 24's: one dataset, no control lane; round 29's decode bench
           'DEV_SEC_PER_STEP = 3\n'  # the lane timeout per step before round 30's 497M
           'DEV_MODE = "2lane"\nDEV_STOP_H = 0\nRESUME_FROM = ""\n')  # round 31's: ddp, a session's end, resumed runs
DEV_BASE = DEV_OFF + ('DEV_N = DEV_FROM_STEP = 4500\nAR_ARGS = ["model.mtp_depth=0", "train.eval_every=500", "train.seed=1338"]\n'
            'DEV_GPU0_ARGS = AR_ARGS + ["train.max_steps=5000"]\n'
            'DEV_GPU1_ARGS = AR_ARGS + ["train.optimizer=muon", "train.muon_ns_dtype=fp16"]\nDEV_PROFILE = DEV_PROFILE_FP32 = []\n')


def phase(name, extra="", base=True):  # DEV, base: True = DEV_BASE (round 14), False = DEV_OFF, None = the Settings as they are
    ns = {}
    extra = ({True: DEV_BASE, False: DEV_OFF, None: ""}[base] if name == "DEV" else "") + extra
    exec(re.sub(r'^PHASE = "\w+"', f'PHASE = "{name}"', settings, flags=re.M) + "\n" + extra, ns)
    assert ns["PHASE"] == name
    exec("import glob, hashlib, importlib.util, json, math, os, re, shutil, signal, statistics, subprocess, sys, "
         "threading, time\nT_START = time.time()\n", ns)
    ns.update(OUT=OUT, CKPT=f"{OUT}/checkpoints/{name}", LOGS=f"{OUT}/logs/{name}", COMMIT="abc1234",
              TRAIN_BIN="/x/train.bin", VAL_BIN="/x/val.bin", OUT_DTYPE=True, rows=39_181_517 // 257)  # rows: the setup's
    ns.setdefault("DATASETS", {ns["DATA"]: "/x"})  # the setup's: dataset -> directory (with a manifest.json: val_v2.bin by
    ns.setdefault("TOKENIZERS", {k: "/repo/tokenizer/tokenizer.json" for k in ns["DATASETS"]})  # source), its tokenizer
    exec(helpers, ns)
    lanes = ns["lanes"]
    ns["lanes"] = lambda plan, **kw: LANES.append({g: [j[0] for j in js] for g, js in plan.items()}) or lanes(plan, **kw)
    ns["run"] = fake_run
    ns["subprocess"] = FakeSubprocess
    ns["torch"] = FakeTorch
    exec(phase_cell, ns)
    return json.load(open(f"{OUT}/results_{name}.json"))


r0 = phase("P0")
assert all(r0["gates"].values()), r0["gates"]
b = r0["block"]
assert b["N_ET"] == 7525 and b["S_AR"] == 0.119 and b["T_EVAL"] == 9.5, b
assert not [f for f in os.listdir(f"{OUT}/checkpoints/P0/mtp_probe") if f.endswith(".pt")]
paste = f"R_RATIO = {b['R_RATIO']}\nN_ET = {b['N_ET']}\nS_AR, S_MTP, T_EVAL = {b['S_AR']}, {b['S_MTP']}, {b['T_EVAL']}\n"
print("\n================ P1 with the pasted block ================")
r1 = phase("P1")
assert r1["verdict"].startswith("A:"), r1["verdict"]
assert abs(r1["d_tok"] - (-0.04)) < 1e-9 and r1["lossless"] and r1["speedup"] == 1.21, r1
assert abs(r1["time_ratio"] - 1.0) < 0.01, r1["time_ratio"]
assert r1["commit"] == "abc1234"

for d in ("mtp_s1338", "mtp_s1337", "ar_s1337"):  # P1's output added as input: the first seed's MTP run is picked
    os.makedirs(f"{OUT}/input/p1-notebook/checkpoints/P1/{d}")
    open(f"{OUT}/input/p1-notebook/checkpoints/P1/{d}/ckpt.pt", "w").write("x")
print("\n================ P2a, graphs work ================")
r2 = phase("P2a", f'P2A_CKPT = "{OUT}/input"')
assert r2["ckpt"].replace("\\", "/").endswith("/P1/mtp_s1337/ckpt.pt") and r2["engine"] == "graph", r2
assert r2["ok"] and r2["graph_error"] is None and r2["best"]["decoder"] == "graph k=2 v8192", r2["best"]
eng = dict(CMDS)
assert arg(eng["smoke"], "--engine") == ["graph"] and arg(eng["decode"], "--engine") == ["eager", "graph"]
assert arg(eng["decode"], "--amp-dtype") == ["fp16"] and arg(eng["decode"], "--real") == ["40"]
want = ["AR", "k=2", "graph AR", "graph k=1", "graph k=1 v4096", "graph k=1 v8192", "graph k=2", "graph k=2 v4096",
        "graph k=2 v8192"]  # no margin:2 (dynamic depth dropped after P2a / P2c_fast)
assert list(r2["rows"]["real:all"]) == want, list(r2["rows"]["real:all"])
r = phase("P2a", f'P2A_CKPT = "{OUT}/input"\nSEEDS = [1338, 1337]')  # SEEDS[0] wins over the lowest seed
assert r["ckpt"].replace("\\", "/").endswith("/P1/mtp_s1338/ckpt.pt"), r["ckpt"]
print("\n================ P2a, graphs crash, explicit ckpt file ================")
FAIL_GRAPH.add("fp16")
CMDS.clear()
ck = f"{OUT}/input/p1-notebook/checkpoints/P1/mtp_s1338/ckpt.pt"
r3 = phase("P2a", f'P2A_CKPT = "{ck}"')
assert r3["ckpt"] == ck and r3["engine"] == "static" and "operation not permitted" in r3["graph_error"], r3
assert arg(dict(CMDS)["decode"], "--engine") == ["eager", "static"] and r3["best"]["decoder"].startswith("static ")
FAIL_GRAPH.clear()
print("\n================ P2a, no checkpoint ================")
try:
    phase("P2a", f'P2A_CKPT = "{OUT}/nowhere"')
    raise SystemExit("expected an AssertionError")
except AssertionError as e:
    assert "Add Input" in str(e), e
print("\n================ P2c_fast ================")
CMDS.clear()
r4 = phase("P2c_fast")
cmds = dict(CMDS)
assert all("configs/mtp_v2b_kaggle_t4x2.yaml" in cmds[n] for n in ("v2b_ar_s1337", "v2b_mtp_s1337"))
assert "model.mtp_depth=0" in cmds["v2b_ar_s1337"] and "model.mtp_depth=0" not in cmds["v2b_mtp_s1337"]
assert arg(cmds["v2b_decode"], "--ckpt")[0].endswith("/checkpoints/P2c_fast/v2b_mtp_s1337/ckpt.pt")
assert abs(r4["d_tok"] - (-0.04)) < 1e-9 and r4["decode"]["engine"] == "graph" and all(r4["status"].values()), r4
print("\n================ P2s ================")
CMDS.clear()
r5 = phase("P2s")
assert r5["liger"] == "0.6.4" and r5["checked"] and all(r5["status"].values()), r5["status"]
assert r5["best"]["ar"]["variant"] == "compile_liger" and abs(r5["best"]["ar"]["speedup"] - 1 / 0.72) < 0.01, r5["best"]
assert r5["best"]["mtp"]["set"] == ["model.ce_backend=liger", "train.compile=true"], r5["best"]
cmds = {n: c for n, c in CMDS if n != "subprocess"}
assert "model.ce_backend=custom_chunked" in cmds["ar_base"] and "train.compile=true" not in cmds["ar_base"]
assert "model.mtp_depth=0" in cmds["ar_compile"] and "model.mtp_depth=0" not in cmds["mtp_compile"]
assert all(any("--no-deps" in c for c in cmd) for n, cmd in CMDS if n == "subprocess" and "pip" in cmd)
assert not glob.glob(f"{OUT}/checkpoints/P2s/*/ckpt*.pt")
print("\n================ P2s, compile crashes ================")
FAIL.add("compile")
r6 = phase("P2s")
assert not r6["status"]["ar_compile"] and not r6["status"]["mtp_compile_liger"] and r6["status"]["mtp_liger"], r6["status"]
assert r6["best"]["ar"]["variant"] == "liger" and r6["best"]["mtp"]["variant"] == "liger", r6["best"]
print("\n================ P2s, no liger ================")
FAIL.clear(); FAIL.add("liger")
r7 = phase("P2s")
assert r7["liger"] is None and not r7["checked"] and sorted(r7["runs"]) == ["ar_base", "ar_compile", "mtp_base", "mtp_compile"]
assert r7["best"]["ar"]["variant"] == "base", r7["best"]
FAIL.clear()
print("\n================ DEV 2lane (defaults: AR baseline + MTP) ================")
CMDS.clear()
d1 = phase("DEV", 'DEV_N = 1500\nDEV_REAL = 12\nDEV_PROFILE = ["gpu1"]\nDEV_GPU0_ARGS = ["model.mtp_depth=0"]\nDEV_GPU1_ARGS = []\nDEV_AR = None\n'
                  'DEV_FP32 = []\nDEV_PROBE = []')
assert d1["mode"] == "2lane" and all(d1["status"].values()), d1["status"]
assert sorted(d1["status"]) == ["gpu0", "gpu1", "gpu1_bench", "gpu1_profile"], d1["status"]
assert d1["base"] == [0.119, d1["runs"]["gpu0"]["eval"]["val/loss"]], d1["base"]
assert sorted(d1["bench"]) == ["gpu1"] and sorted(d1["bench"]["gpu1"]["real:all"]) == ["graph AR", "graph k=1 v8192", "graph k=2 v8192"]
assert sorted(d1["bench"]["gpu1"]) == ["real:all", "real:code", "real:latin", "real:thai"]
cmds = dict(CMDS)
for n in ("gpu0", "gpu1"):
    c = cmds[n]
    assert "train.max_steps=1500" in c and "train.eval_every=1500" in c and "train.eval_steps=[]" in c and "train.eval_vocab=8192" in c and "train.save_every=0" in c and "train.warmup_steps=100" in c
    assert "configs/mtp_v2b_kaggle_t4x2.yaml" in c and ("model.mtp_depth=0" in c) == (n == "gpu0")
b = cmds["gpu1_bench"]
assert b[b.index("--engine") + 1:b.index("--draft-k")] == ["graph"] and arg(b, "--draft-vocab") == ["8192"]
assert arg(b, "--real") == ["12"] and arg(b, "--repeats") == ["1"] and "--stop" not in b
assert all(json.load(open(f)) == ["config", "model", "step"] for f in glob.glob(f"{OUT}/checkpoints/DEV/*/ckpt.pt"))
print("\n================ DEV 2lane, the 4500 check (seed 1337, AR + D=2 top-8192, 40 contexts) ================")
CMDS.clear()
d2 = phase("DEV", 'DEV_N = 4500\nDEV_PROFILE = []\nDEV_FP32 = []\nDEV_PROBE = []\nDEV_GPU0_ARGS = ["model.mtp_depth=0"]\n'
                  'DEV_GPU1_ARGS = ["model.mtp_depth=2", "model.mtp_ce_frac=1.0", "model.mtp_vocab=8192"]')
assert d2["base"] == [0.119, d2["runs"]["gpu0"]["eval"]["val/loss"]] and sorted(d2["bench"]) == ["gpu1"], d2
c = dict(CMDS)
assert sorted(c) == ["gpu0", "gpu1", "gpu1_bench"], sorted(c)
assert "model.mtp_depth=0" in c["gpu0"] and {"model.mtp_depth=2", "model.mtp_ce_frac=1.0", "model.mtp_vocab=8192"} <= set(c["gpu1"])
for n in ("gpu0", "gpu1"):
    assert [x for x in c[n] if x.startswith("train.seed=")] == ["train.seed=1337"], c[n]
    assert "train.max_steps=4500" in c[n] and "train.eval_every=1500" in c[n] and "train.schedule=wsd" in c[n], c[n]
    assert sorted(map(int, d2["runs"][n]["evals"])) == [1500, 3000, 4500]  # JSON keys and d2["runs"][n]["eval"]["step"] == 4500
b = c["gpu1_bench"]
assert arg(b, "--real") == ["40"] and arg(b, "--engine") == ["graph"] and arg(b, "--amp-dtype") == ["fp16"]
assert arg(b, "--draft-vocab") == ["8192"] and arg(b, "--draft-k") == ["1", "2", "3"]
assert sorted(d2["bench"]["gpu1"]["real:all"]) == ["graph AR", "graph k=1 v8192", "graph k=2 v8192"]
print("\n================ DEV 2lane, round 5 (seed 1338, 1500 steps, profile) ================")
CMDS.clear()
d5 = phase("DEV", 'DEV_N = 1500\nDEV_REAL = 12\nDEV_PROFILE = ["gpu1"]\nDEV_FP32 = []\nDEV_PROBE = []\nDEV_GPU0_ARGS = ["model.mtp_depth=0", "train.seed=1338"]\n'
                  'DEV_GPU1_ARGS = ["model.mtp_depth=2", "model.mtp_ce_frac=1.0", "model.mtp_vocab=8192", "train.seed=1338"]')
c = dict(CMDS)
assert all([x for x in c[n] if x.startswith("train.seed=")][-1] == "train.seed=1338" for n in ("gpu0", "gpu1"))
pr = c["gpu1_profile"]
assert "--profile-step" in pr and arg(pr, "--draft-k") == ["1", "2", "3"] and arg(pr, "--draft-vocab") == ["8192"]
assert arg(pr, "--ckpt") == arg(c["gpu1_bench"], "--ckpt") and arg(pr, "--real") == ["12"] and "--engine" not in pr
assert sorted(d5["profile"]) == ["gpu1"] and d5["profile"]["gpu1"]["step"]["AR step"] == {"AR": 3500.0}
print("\n================ DEV 2lane, two MTP runs against a pasted AR; one with its own shortlist K ================")
CMDS.clear()
d4 = phase("DEV", 'DEV_N = 1500\nDEV_REAL = 12\nDEV_GPU0_ARGS = ["model.mtp_depth=1", "model.mtp_vocab=4096", "train.eval_vocab=4096"]\n'
                  'DEV_GPU1_ARGS = []\nDEV_AR = (0.228, 4.6849)\nDEV_PROFILE = []\nDEV_FP32 = []\nDEV_PROBE = []')
c = dict(CMDS)
assert d4["base"] == [0.228, 4.6849] and sorted(d4["bench"]) == ["gpu0", "gpu1"], d4
assert d4["profile"] == {} and not any(n.endswith("_profile") for n in c), sorted(c)
assert arg(c["gpu0_bench"], "--draft-vocab") == ["4096"] and arg(c["gpu1_bench"], "--draft-vocab") == ["8192"]
assert sorted(d4["bench"]["gpu0"]["real:all"]) == ["graph AR", "graph k=1 v4096"]  # depth 1: k <= 1, d4["bench"]["gpu0"]
print("\n================ DEV ddp ================")
CMDS.clear()
d3 = phase("DEV", 'DEV_MODE = "ddp"\nDEV_N = 4500\nDEV_GPU0_ARGS = ["model.mtp_ce_frac=0.25"]\nDEV_AR = (0.225, 4.40)\n'
                  'DEV_PROFILE = ["ddp"]')
c = dict(CMDS)["ddp"]
assert "torch.distributed.run" in c and "train.batch_size=16" in c and "model.mtp_ce_frac=0.25" in c, c
assert sorted(d3["status"]) == ["ddp", "ddp_bench", "ddp_profile"] and all(d3["status"].values()), d3["status"]
assert d3["base"] is None, d3["base"]  # DEV_AR is a 1500-step baseline: not used at DEV_N = 4500
print("\n================ DEV 2lane, round 6 (heads on the frozen AR 4500 trunk | a bench-only lane: decoder A/B) ================")
IN = f"{OUT}/input/dev-4500"  # the 4500 check's output, added as input
for lane, depth in (("gpu0", 0), ("gpu1", 2)):
    os.makedirs(f"{IN}/checkpoints/DEV/{lane}")
    json.dump({"model": 1, "step": 4500, "config": {"model": {"mtp_depth": depth}}}, open(f"{IN}/checkpoints/DEV/{lane}/ckpt.pt", "w"))
    with open(f"{IN}/checkpoints/DEV/{lane}/metrics.jsonl", "w") as m:
        for s, loss in ((1500, 4.4), (3000, 4.2), (4500, 4.0647 + 0.007 * (depth == 0) - 0.007)):
            m.write(json.dumps({"step": s, "train_time": s * 0.232, "val/loss": loss, "val/acc": 0.3}) + "\n")
json.dump({"bench": {"gpu1": {"real:all": {d: {"n": 40, "tok_s": t, "speedup": t / 276.6, "tok_fwd": f}
                                           for d, t, f in (("graph AR", 276.6, 1.0), ("graph k=1 v8192", 351.7, 1.64),
                                                           ("graph k=2 v8192", 390.8, 2.04))}}}},
          open(f"{IN}/results_DEV.json", "w"))
R9 = ('DEV_N = 2600\nDEV_FROM_STEP = 4500\nHEADS = ["model.mtp_depth=2", "model.mtp_ce_frac=1.0", "model.mtp_vocab=8192", '
      '"train.init_from=@gpu0", "train.freeze_trunk=true", "train.warmup_steps=50", "train.eval_every=500"]\n')
CMDS.clear()
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    d6 = phase("DEV", f'DEV_FROM = "{OUT}/input"\n{R9}DEV_N = 1000\nDEV_GPU0_ARGS = HEADS\nDEV_GPU1_ARGS = ["@gpu1"]\nDEV_FP32 = []\nDEV_PROBE = []\n'
                      'DEV_PROFILE = DEV_FP16 = ["gpu1"]')
print(buf.getvalue())
c, txt = dict(CMDS), buf.getvalue()
assert [n for n, _ in CMDS] == ["gpu0", "gpu0_bench", "gpu1_bench", "gpu1_profile"] and all(d6["status"].values()), CMDS
assert "gpu1: bench only, " in txt  # after gpu0's lane: no bench beside a training run
g0 = c["gpu0"]
assert f"train.init_from={IN}/checkpoints/DEV/gpu0/ckpt.pt" in g0 and "train.freeze_trunk=true" in g0, g0
last = lambda cmd, key: [x for x in cmd if x.startswith(key + "=")][-1]  # later --set items win
assert last(g0, "train.warmup_steps") == "train.warmup_steps=50" and last(g0, "train.eval_every") == "train.eval_every=500"
assert last(g0, "train.max_steps") == "train.max_steps=1000" and last(g0, "train.seed") == "train.seed=1337"
assert {"model.mtp_depth=2", "model.mtp_ce_frac=1.0", "model.mtp_vocab=8192", "train.schedule=wsd", "train.decay_frac=0.2"} <= set(g0)
assert arg(c["gpu0_bench"], "--ckpt")[0].endswith("/checkpoints/DEV/gpu0/ckpt.pt") and IN not in arg(c["gpu0_bench"], "--ckpt")[0]
assert arg(c["gpu1_bench"], "--ckpt") == arg(c["gpu1_profile"], "--ckpt") == [f"{IN}/checkpoints/DEV/gpu1/ckpt.pt"]
assert arg(c["gpu0_bench"], "--real") == arg(c["gpu1_bench"], "--real") == ["40"] and "--profile-step" in c["gpu1_profile"]
assert sorted(d6["runs"]) == ["gpu0"] and sorted(map(int, d6["runs"]["gpu0"]["evals"])) == [500, 1000]
assert sorted(d6["inputs"]) == ["@gpu0", "@gpu1"] and d6["inputs"]["@gpu0"]["eval"]["val/loss"] == 4.0647
assert sorted(d6["bench"]) == ["gpu0", "gpu1"] and sorted(d6["profile"]) == ["gpu1"]
assert "gpu0 from @gpu0 (frozen trunk" in txt and "step   500 | main val" in txt and "of @gpu0's 1044 s for 4500" in txt, txt
assert "gpu1 decoder A/B on @gpu1's checkpoint: input run (40 contexts)" in txt and "tok/s  390.8 ->" in txt, txt
print("\n================ DEV 2lane, round 9 (two heads-only lanes, lr 1.5e-3 / 3e-3, 2600 steps) ================")
CMDS.clear()
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    d7 = phase("DEV", f'DEV_FROM = "{OUT}/input"\n{R9}DEV_GPU0_ARGS = HEADS\nDEV_GPU1_ARGS = HEADS + ["train.lr=3e-3"]\n'
                      'DEV_FP32 = ["gpu0"]\nDEV_PROBE = ["gpu0", "gpu1"]\nDEV_PROFILE = []')
print(buf.getvalue())
c, txt = dict(CMDS), buf.getvalue()
assert sorted(c) == ["gpu0", "gpu0_bench", "gpu0_fp32_bench", "gpu0_probe", "gpu1", "gpu1_bench", "gpu1_probe"], sorted(c)
assert all(d7["status"].values()), d7["status"]
for n in ("gpu0", "gpu1"):
    assert f"train.init_from={IN}/checkpoints/DEV/gpu0/ckpt.pt" in c[n] and "train.freeze_trunk=true" in c[n], c[n]
    assert last(c[n], "train.max_steps") == "train.max_steps=2600" and last(c[n], "train.warmup_steps") == "train.warmup_steps=50"
    assert last(c[n], "train.eval_every") == "train.eval_every=500" and last(c[n], "train.seed") == "train.seed=1337"
    assert sorted(map(int, d7["runs"][n]["evals"])) == [500, 1000, 1500, 2000, 2500, 2600]
assert not [x for x in c["gpu0"] if x.startswith("train.lr=")] and last(c["gpu1"], "train.lr") == "train.lr=3e-3"
f32 = c["gpu0_fp32_bench"]
assert arg(f32, "--amp-dtype") == ["fp32"] and arg(f32, "--ckpt") == arg(c["gpu0_bench"], "--ckpt") and arg(f32, "--real") == ["40"]
assert arg(f32, "--json")[0].endswith("/gpu0_fp32_bench.json") and arg(c["gpu0_bench"], "--amp-dtype") == ["fp16"]
for n in ("gpu0", "gpu1"):
    assert arg(c[f"{n}_probe"], "--ckpt") == arg(c[f"{n}_bench"], "--ckpt") and IN not in arg(c[f"{n}_probe"], "--ckpt")[0]
assert sorted(d7["inputs"]) == ["@gpu0"] and sorted(d7["bench"]) == ["gpu0", "gpu0_fp32", "gpu1"] and d7["profile"] == {}
assert sorted(d7["probe"]) == ["gpu0", "gpu1"] and "gpu0 [tree probe]" in txt and "gpu1 [tree probe]" in txt
assert all(r["same"] == r["n"] for r in d7["bench"]["gpu0_fp32"]["real:all"].values())  # the fake bench: fp32 always matches
assert "gpu1 from @gpu0 (frozen trunk" in txt and "gpu0_fp32 fp32 graph decode" in txt and "of @gpu0's 1044 s for 4500" in txt, txt
for bad, err in (('"/nowhere"', "Add Input"), (f'"{OUT}/input"\nDEV_FROM_STEP = 1500', "not DEV_FROM_STEP")):
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            phase("DEV", f"{R9}DEV_FROM = {bad}\nDEV_GPU0_ARGS = HEADS")  # bad's DEV_FROM_STEP wins over R9's
        raise SystemExit("expected an AssertionError")
    except AssertionError as e:
        assert err in str(e), e
print("\n================ DEV 2lane, round 8 (AR vs D=2 top-8192, 4500, fp32 + probe + profile on gpu1) ================")
CMDS.clear()
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    d8 = phase("DEV", 'DEV_N = 4500\nDEV_GPU0_ARGS = ["model.mtp_depth=0"]\nDEV_FP32 = DEV_PROBE = DEV_PROFILE = ["gpu1"]\n'
                      'DEV_GPU1_ARGS = ["model.mtp_depth=2", "model.mtp_ce_frac=1.0", "model.mtp_vocab=8192"]')
print(buf.getvalue())
c, txt = dict(CMDS), buf.getvalue()
assert [n for n, _ in CMDS] == ["gpu0", "gpu1", "gpu1_bench", "gpu1_fp32_bench", "gpu1_probe", "gpu1_profile"], CMDS
assert all(d8["status"].values()) and d8["inputs"] == {} and d8["base"] == [0.119, d8["runs"]["gpu0"]["eval"]["val/loss"]]
assert "model.mtp_depth=0" in c["gpu0"] and {"model.mtp_depth=2", "model.mtp_ce_frac=1.0", "model.mtp_vocab=8192"} <= set(c["gpu1"])
for n in ("gpu0", "gpu1"):
    assert last(c[n], "train.max_steps") == "train.max_steps=4500" and last(c[n], "train.seed") == "train.seed=1337"
    assert not any(x.startswith(("train.init_from=", "train.freeze_trunk=")) for x in c[n]), c[n]
    assert sorted(map(int, d8["runs"][n]["evals"])) == [1500, 3000, 4500]
ck = arg(c["gpu1_bench"], "--ckpt")
assert arg(c["gpu1_fp32_bench"], "--ckpt") == arg(c["gpu1_probe"], "--ckpt") == arg(c["gpu1_profile"], "--ckpt") == ck
assert ck[0].endswith("/checkpoints/DEV/gpu1/ckpt.pt") and arg(c["gpu1_fp32_bench"], "--amp-dtype") == ["fp32"]
pb = c["gpu1_probe"]
assert "--tree-probe" in pb and "--draft-k" not in pb and "--engine" not in pb and "--profile-step" not in pb
assert arg(pb, "--draft-vocab") == ["8192"] and arg(pb, "--real") == ["40"] and arg(pb, "--amp-dtype") == ["fp16"]
assert sorted(d8["bench"]) == ["gpu1", "gpu1_fp32"] and sorted(d8["probe"]) == sorted(d8["profile"]) == ["gpu1"], (sorted(d8["bench"]), sorted(d8["probe"]), sorted(d8["profile"]))
assert d8["probe"]["gpu1"]["real:all"]["tok_fwd"]["tree 5"] > d8["probe"]["gpu1"]["real:all"]["tok_fwd"]["k=2"]
assert "gpu1 [tree probe] fp16" in txt and "tree 5 / k=2" in txt and "gpu1 [profile]" in txt, txt
print("\n================ DEV 2lane, round 10 (D=3 heads from @gpu1 | bench-only @gpu1) ================")
IN10 = f"{OUT}/input10/round9-output"  # round 9's output as a Private Dataset: both lanes D=2 at step 2600
for lane in ("gpu0", "gpu1"):
    os.makedirs(f"{IN10}/checkpoints/DEV/{lane}")
    json.dump({"model": 1, "step": 2600, "config": {"model": {"mtp_depth": 2}}}, open(f"{IN10}/checkpoints/DEV/{lane}/ckpt.pt", "w"))
    with open(f"{IN10}/checkpoints/DEV/{lane}/metrics.jsonl", "w") as m:
        for s in (500, 1000, 1500, 2000, 2500, 2600):
            m.write(json.dumps({"step": s, "train_time": s * 0.089, "val/loss": 4.046729, "val/acc": 0.3,
                                **fake_heads(4.046729 + 0.5 * (1 - s / 2600), 2, True)}) + "\n")
json.dump({"bench": {"gpu1": {"real:all": {d: {"n": 40, "tok_s": t, "speedup": t / 505.9, "tok_fwd": f}
                                           for d, t, f in (("graph AR", 505.9, 1.0), ("graph k=1 v8192", 597.0, 1.63),
                                                           ("graph k=2 v8192", 650.8, 2.03))}}}},
          open(f"{IN10}/results_DEV.json", "w"))
CMDS.clear()
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    d10 = phase("DEV", f'DEV_FROM = "{OUT}/input10"\nDEV_N = DEV_FROM_STEP = 2600\nHEADS = ["model.mtp_depth=3", "model.mtp_ce_frac=1.0", '
                       '"model.mtp_vocab=8192", "train.init_from=@gpu1", "train.freeze_trunk=true", "train.warmup_steps=50", '
                       '"train.eval_every=500", "train.lr=3e-3"]\nDEV_GPU0_ARGS = HEADS\nDEV_GPU1_ARGS = ["@gpu1"]\n'
                       'DEV_FP16 = DEV_FP32 = DEV_PROFILE = ["gpu1"]\nDEV_PROBE = []')
print(buf.getvalue())
names, c, txt = [n for n, _ in CMDS], dict(CMDS), buf.getvalue()
# gpu1's fp32 bench (lossless check) beside gpu0's training; its timed bench and profile after it
assert sorted(names[:3]) == ["gpu0", "gpu0_bench", "gpu1_fp32_bench"] and names[3:] == ["gpu1_bench", "gpu1_profile"], names
assert all(d10["status"].values()), d10["status"]
g0, ck1 = c["gpu0"], [f"{IN10}/checkpoints/DEV/gpu1/ckpt.pt"]
assert f"train.init_from={ck1[0]}" in g0 and "train.freeze_trunk=true" in g0 and "model.mtp_depth=3" in g0, g0
assert last(g0, "train.lr") == "train.lr=3e-3" and last(g0, "train.max_steps") == "train.max_steps=2600"
assert last(g0, "train.eval_every") == "train.eval_every=500" and last(g0, "model.mtp_vocab") == "model.mtp_vocab=8192"
assert sorted(map(int, d10["runs"]["gpu0"]["evals"])) == [500, 1000, 1500, 2000, 2500, 2600]
assert arg(c["gpu1_fp32_bench"], "--ckpt") == arg(c["gpu1_bench"], "--ckpt") == arg(c["gpu1_profile"], "--ckpt") == ck1
assert arg(c["gpu1_fp32_bench"], "--amp-dtype") == ["fp32"] and arg(c["gpu1_bench"], "--amp-dtype") == ["fp16"]
assert all(arg(c[n], "--draft-k") == ["1", "2", "3"] for n in ("gpu0_bench", "gpu1_bench", "gpu1_profile"))
assert "graph k=3 v8192" in d10["bench"]["gpu0"]["real:all"] and "graph k=3 v8192" not in d10["bench"]["gpu1"]["real:all"]
assert sorted(d10["inputs"]) == ["@gpu1"] and sorted(d10["bench"]) == ["gpu0", "gpu1", "gpu1_fp32"]
assert sorted(d10["profile"]) == ["gpu1"] and d10["probe"] == {}
assert all(r["same"] == r["n"] for r in d10["bench"]["gpu1_fp32"]["real:all"].values())
assert "gpu0 from @gpu1 (frozen trunk" in txt and "of @gpu1's 231 s for 2600" in txt, txt
ev = d10["runs"]["gpu0"]["evals"]["2600"]
assert f"    t+4: loss {ev['val/mtp3_loss']:.3f} acc {ev['val/mtp3_acc']:.3f} | top-8192 loss" in txt and "(new head)" in txt, txt
i_ev = fake_heads(4.046729, 2, True)  # @gpu1 at 2600: t+2 / t+3 get deltas
assert f"    t+2: loss {ev['val/mtp1_loss']:.3f} ({ev['val/mtp1_loss'] - i_ev['val/mtp1_loss']:+.3f}) acc 0.280 (+0.000) | top-8192 loss" in txt, txt
assert "gpu1 decoder A/B on @gpu1's checkpoint: input run (40 contexts)" in txt and "tok/s  650.8 ->" in txt, txt
assert "gpu1 [profile]" in txt and "k=3: step - AR step" not in txt, txt  # gpu1 is depth 2: k = 1, 2 only
print("\n================ DEV 2lane, round 11 (bench only on @gpu0, fp32 | profile) ================")
IN11 = f"{OUT}/input11/round10-output"  # round 10's output as a Private Dataset: gpu0 only (D=3, step 2600)
os.makedirs(f"{IN11}/checkpoints/DEV/gpu0")
json.dump({"model": 1, "step": 2600, "config": {"model": {"mtp_depth": 3}}}, open(f"{IN11}/checkpoints/DEV/gpu0/ckpt.pt", "w"))
with open(f"{IN11}/checkpoints/DEV/gpu0/metrics.jsonl", "w") as m:
    for s in (500, 1000, 1500, 2000, 2500, 2600):
        m.write(json.dumps({"step": s, "train_time": s * 0.114, "val/loss": 4.046729, "val/acc": 0.3,
                            **fake_heads(4.046729 + 0.5 * (1 - s / 2600), 3, True)}) + "\n")
json.dump({"bench": {"gpu0": {"real:all": {d: {"n": 40, "tok_s": t, "speedup": t / 541.0, "tok_fwd": f}
                                           for d, t, f in (("graph AR", 541.0, 1.0), ("graph k=1 v8192", 666.5, 1.65),
                                                           ("graph k=2 v8192", 721.5, 2.04), ("graph k=3 v8192", 738.4, 2.35))}}}},
          open(f"{IN11}/results_DEV.json", "w"))
CMDS.clear()
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    d11 = phase("DEV", f'DEV_FROM = "{OUT}/input11"\nDEV_N = DEV_FROM_STEP = 2600\nDEV_GPU0_ARGS = DEV_GPU1_ARGS = ["@gpu0"]\n'
                       'DEV_FP32 = ["gpu0"]\nDEV_PROFILE = ["gpu1"]')
print(buf.getvalue())
c, txt, ck0 = dict(CMDS), buf.getvalue(), [f"{IN11}/checkpoints/DEV/gpu0/ckpt.pt"]
assert LANES[-2:] == [{"0": ["gpu0_fp32_bench"], "1": ["gpu1_profile"]}, {}], LANES[-2:]  # side by side: nothing trains
assert sorted(c) == ["gpu0_fp32_bench", "gpu1_profile"] and all(d11["status"].values()), (sorted(c), d11["status"])
assert arg(c["gpu0_fp32_bench"], "--ckpt") == arg(c["gpu1_profile"], "--ckpt") == ck0
assert arg(c["gpu0_fp32_bench"], "--amp-dtype") == ["fp32"] and arg(c["gpu1_profile"], "--amp-dtype") == ["fp16"]
assert all(arg(c[n], "--draft-k") == ["1", "2", "3"] and arg(c[n], "--real") == ["40"] for n in c)
assert d11["runs"] == {} and sorted(d11["inputs"]) == ["@gpu0"] and d11["probe"] == {}
assert sorted(d11["bench"]) == ["gpu0_fp32"] and "graph k=3 v8192" in d11["bench"]["gpu0_fp32"]["real:all"]
assert all(r["same"] == r["n"] for r in d11["bench"]["gpu0_fp32"]["real:all"].values())
assert sorted(d11["profile"]) == ["gpu1"] and list(d11["profile"]["gpu1"]["trunk"][PARTS[0]]) == ["T=1", "T=2", "T=3", "T=4"]
assert "gpu0: bench only, " in txt and "gpu1: bench only, " in txt and "gpu0_fp32 fp32 graph decode" in txt, txt
assert "decoder A/B" not in txt and "@gpu0 |   4.0467" in txt, txt  # no fp16 bench: no A/B; the input's row
assert "gpu1 [profile]" in txt and "verify - AR step = trunk T=4 - T=1" in txt and "attention vs fp64" in txt, txt
assert "baddbmm + softmax + bmm, float32 scores" in txt, txt
print("\n================ DEV 2lane, round 12 (AR on AdamW | AR on Muon, 4500 steps) ================")
CMDS.clear()
buf = io.StringIO()
with contextlib.redirect_stdout(buf):  # no DEV_FROM input: nothing reads @lanes
    d12 = phase("DEV", 'DEV_N = 4500\nAR_ARGS = ["model.mtp_depth=0", "train.eval_every=500"]\nDEV_GPU0_ARGS = AR_ARGS\n'
                       'DEV_GPU1_ARGS = AR_ARGS + ["train.optimizer=muon"]\nDEV_FP32 = DEV_PROFILE = []')
print(buf.getvalue())
c, txt = dict(CMDS), buf.getvalue()
assert LANES[-2:] == [{"0": ["gpu0"], "1": ["gpu1"]}, {}], LANES[-2:]  # both train side by side, no bench (AR lanes)
assert sorted(c) == ["gpu0", "gpu1"] and all(d12["status"].values()), (sorted(c), d12["status"])
for n in ("gpu0", "gpu1"):  # paired: one seed (same init, same batches), the same schedule and evals
    assert last(c[n], "model.mtp_depth") == "model.mtp_depth=0" and last(c[n], "train.max_steps") == "train.max_steps=4500"
    assert last(c[n], "train.eval_every") == "train.eval_every=500" and "train.schedule=wsd" in c[n], c[n]
    assert [x for x in c[n] if x.startswith("train.seed=")] == ["train.seed=1337"], c[n]
    assert sorted(map(int, d12["runs"][n]["evals"])) == list(range(500, 4501, 500))
assert "train.optimizer=muon" in c["gpu1"] and not any(x.startswith("train.optimizer=") for x in c["gpu0"])
assert d12["base"] == [0.119, d12["runs"]["gpu0"]["eval"]["val/loss"]] and d12["inputs"] == {} and d12["bench"] == {}
gap = d12["runs"]["gpu1"]["eval"]["val/loss"] - d12["base"][1]
assert f"| {gap:+.4f} |" in txt and "| 1.03  |" in txt, txt  # the Muon lane's gap and s/step ratio vs the AdamW lane
assert "gpu1 - AR by step: 500 -0.0300 | 1000 " in txt, txt
assert all(json.load(open(f)) == ["config", "model", "step"] for f in glob.glob(f"{OUT}/checkpoints/DEV/*/ckpt.pt"))
print("\n================ DEV 2lane, round 13 (D=3 heads on @gpu0 AdamW | @gpu1 Muon trunks) ================")
IN13 = f"{OUT}/input13/round12-output"  # round 12's output as a Private Dataset: both lanes AR at step 4500
for lane, loss in (("gpu0", 4.0363), ("gpu1", 3.9175)):
    os.makedirs(f"{IN13}/checkpoints/DEV/{lane}")
    json.dump({"model": 1, "step": 4500, "config": {"model": {"mtp_depth": 0}}}, open(f"{IN13}/checkpoints/DEV/{lane}/ckpt.pt", "w"))
    with open(f"{IN13}/checkpoints/DEV/{lane}/metrics.jsonl", "w") as m:
        for s in range(500, 4501, 500):
            m.write(json.dumps({"step": s, "train_time": s * 0.2, "val/loss": loss + 0.3 * (1 - s / 4500), "val/acc": 0.3}) + "\n")
json.dump({"runs": {}}, open(f"{IN13}/results_DEV.json", "w"))
CMDS.clear()
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    d13 = phase("DEV", f'DEV_FROM = "{OUT}/input13"\nDEV_N = 2600\nDEV_FROM_STEP = 4500\nHEADS = ["model.mtp_depth=3", '
                       '"model.mtp_ce_frac=1.0", "model.mtp_vocab=8192", "train.freeze_trunk=true", "train.warmup_steps=50", '
                       '"train.eval_every=500", "train.lr=3e-3"]\nDEV_GPU0_ARGS = HEADS + ["train.init_from=@gpu0"]\n'
                       'DEV_GPU1_ARGS = HEADS + ["train.init_from=@gpu1"]\nDEV_FP32 = ["gpu0"]\nDEV_PROFILE = ["gpu1"]')
print(buf.getvalue())
c, txt = dict(CMDS), buf.getvalue()
assert LANES[-2:] == [{"0": ["gpu0", "gpu0_bench", "gpu0_fp32_bench"], "1": ["gpu1", "gpu1_bench", "gpu1_profile"]}, {}], LANES[-2:]
assert all(d13["status"].values()), d13["status"]
for n in ("gpu0", "gpu1"):  # paired: the same heads, seed, schedule and evals; only the trunk differs
    assert last(c[n], "train.init_from") == f"train.init_from={IN13}/checkpoints/DEV/{n}/ckpt.pt", c[n]
    assert "train.freeze_trunk=true" in c[n] and last(c[n], "model.mtp_depth") == "model.mtp_depth=3"
    assert last(c[n], "model.mtp_vocab") == "model.mtp_vocab=8192" and last(c[n], "model.mtp_ce_frac") == "model.mtp_ce_frac=1.0"
    assert last(c[n], "train.lr") == "train.lr=3e-3" and last(c[n], "train.max_steps") == "train.max_steps=2600"
    assert last(c[n], "train.warmup_steps") == "train.warmup_steps=50" and last(c[n], "train.eval_every") == "train.eval_every=500"
    assert [x for x in c[n] if x.startswith("train.seed=")] == ["train.seed=1337"] and not any(
        x.startswith("train.optimizer=") for x in c[n]), c[n]  # the heads on AdamW in both lanes
    assert sorted(map(int, d13["runs"][n]["evals"])) == [500, 1000, 1500, 2000, 2500, 2600]
    assert arg(c[f"{n}_bench"], "--draft-k") == ["1", "2", "3"] and arg(c[f"{n}_bench"], "--amp-dtype") == ["fp16"]
    assert f"{n} from @{n} (frozen trunk" in txt and f"of @{n}'s 900 s for 4500" in txt, txt
assert arg(c["gpu0_fp32_bench"], "--amp-dtype") == ["fp32"] and arg(c["gpu0_fp32_bench"], "--draft-k") == ["1", "2", "3"]
assert arg(c["gpu1_profile"], "--draft-k") == ["1", "2", "3"] and "--profile-step" in c["gpu1_profile"]
assert sorted(d13["inputs"]) == ["@gpu0", "@gpu1"] and d13["base"] is None
assert d13["inputs"]["@gpu1"]["eval"]["val/loss"] == 3.9175 and d13["inputs"]["@gpu0"]["eval"]["val/loss"] == 4.0363
assert sorted(d13["bench"]) == ["gpu0", "gpu0_fp32", "gpu1"] and sorted(d13["profile"]) == ["gpu1"] and d13["probe"] == {}
assert all(r["same"] == r["n"] for r in d13["bench"]["gpu0_fp32"]["real:all"].values())
assert "graph k=3 v8192" in d13["bench"]["gpu0"]["real:all"] and "graph k=3 v8192" in d13["bench"]["gpu1"]["real:all"]
assert "(new head)" in txt and "decoder A/B" not in txt and "k=3: step - AR step" in txt, txt
assert "@gpu0 |   4.0363 | -       |  4500 |     900 |" in txt and "training 0 s" not in txt, txt  # the input's steps / time
assert "gpu0 - AR" not in txt and " - AR by step" not in txt, txt  # no AR lane: no gap line
print("\n================ DEV 2lane, round 14 (AdamW 5000 | Muon fp16 NS 4500, seed 1338) ================")
CMDS.clear()
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    d14 = phase("DEV")  # DEV_BASE = round 14; no input: nothing reads @lanes
print(buf.getvalue())
c, txt = dict(CMDS), buf.getvalue()
assert LANES[-2:] == [{"0": ["gpu0"], "1": ["gpu1"]}, {}], LANES[-2:]  # both train side by side, no bench (AR lanes)
assert sorted(c) == ["gpu0", "gpu1"] and all(d14["status"].values()), (sorted(c), d14["status"])
for n, steps in (("gpu0", 5000), ("gpu1", 4500)):  # one seed: the same init and batches; each lane its own length
    assert last(c[n], "train.seed") == "train.seed=1338" and last(c[n], "model.mtp_depth") == "model.mtp_depth=0", c[n]
    assert last(c[n], "train.max_steps") == f"train.max_steps={steps}" and last(c[n], "train.eval_every") == "train.eval_every=500"
    assert "train.schedule=wsd" in c[n] and last(c[n], "train.decay_frac") == "train.decay_frac=0.2", c[n]
    assert sorted(map(int, d14["runs"][n]["evals"])) == list(range(500, steps + 1, 500)) and d14["runs"][n]["steps"] == steps
    assert d14["runs"][n]["eval"]["step"] == steps, d14["runs"][n]["eval"]  # its full val at its own last step
assert last(c["gpu1"], "train.optimizer") == "train.optimizer=muon" and last(c["gpu1"], "train.muon_ns_dtype") == "train.muon_ns_dtype=fp16"
assert not any(x.startswith(("train.optimizer=", "train.muon_ns_dtype=")) for x in c["gpu0"]), c["gpu0"]  # AdamW
r0, r1 = d14["runs"]["gpu0"], d14["runs"]["gpu1"]
assert d14["base"] == [r0["s_step"], r0["eval"]["val/loss"]] and d14["inputs"] == {} and d14["bench"] == {}
assert "v2-B 4500 / 5000 steps | full val at each run's last step" in txt, txt
for n, r in (("gpu0", r0), ("gpu1", r1)):  # the table: real steps and the training time to them, per lane
    gap = "-      " if n == "gpu0" else f"{r['eval']['val/loss'] - r0['eval']['val/loss']:+.4f}"
    assert f"{n}  | {r['eval']['val/loss']:8.4f} | {gap} | {r['steps']:5} | {r['eval']['train_time']:7.0f} |" in txt, (n, txt)
gaps = " | ".join(f"{s} {r1['evals'][str(s)]['val/loss'] - r0['evals'][str(s)]['val/loss']:+.4f}" for s in range(500, 3501, 500))
assert f"gpu1 - AR by step: {gaps} (to 3500: past it one lane decays" in txt, txt  # 500..3500 only: both at the peak LR
assert "| 4000 " not in txt.split("gpu1 - AR by step: ")[1].split("\n")[0], txt
assert all(json.load(open(f)) == ["config", "model", "step"] for f in glob.glob(f"{OUT}/checkpoints/DEV/*/ckpt.pt"))
print("\n================ DEV 2lane, round 15 (fp32 then fp16 profile on gpu0, @gpu1, bench only) ================")
IN15 = f"{OUT}/input15/round13-output"  # round 13's output as a Private Dataset: both lanes D=3 heads at step 2600
for lane in ("gpu0", "gpu1"):
    os.makedirs(f"{IN15}/checkpoints/DEV/{lane}")
    json.dump({"model": 1, "step": 2600, "config": {"model": {"mtp_depth": 3}}}, open(f"{IN15}/checkpoints/DEV/{lane}/ckpt.pt", "w"))
    with open(f"{IN15}/checkpoints/DEV/{lane}/metrics.jsonl", "w") as m:
        for s in (500, 1000, 1500, 2000, 2500, 2600):
            m.write(json.dumps({"step": s, "train_time": s * 0.11, "val/loss": 3.917481, "val/acc": 0.3,
                                **fake_heads(3.917481 + 0.5 * (1 - s / 2600), 3, True)}) + "\n")
json.dump({"runs": {}}, open(f"{IN15}/results_DEV.json", "w"))
CMDS.clear()
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    d15 = phase("DEV", f'DEV_FROM = "{OUT}/input15"\nDEV_N = DEV_FROM_STEP = 2600\nDEV_GPU0_ARGS = DEV_GPU1_ARGS = ["@gpu1"]\n'
                'DEV_PROFILE = DEV_PROFILE_FP32 = ["gpu0"]', base=False)  # round 15's Settings, the input attached
print(buf.getvalue())
c, txt, ck1 = dict(CMDS), buf.getvalue(), [f"{IN15}/checkpoints/DEV/gpu1/ckpt.pt"]
assert [n for n, _ in CMDS] == ["gpu0_fp32_profile", "gpu0_profile"], CMDS  # one GPU, one after the other, fp32 first
assert LANES[-2:] == [{"0": ["gpu0_fp32_profile", "gpu0_profile"]}, {}], LANES[-2:]  # nothing on gpu1, nothing trains
assert all(d15["status"].values()) and d15["runs"] == {} and d15["bench"] == {} and d15["probe"] == {}, d15["status"]
for n, dt in (("gpu0_fp32_profile", "fp32"), ("gpu0_profile", "fp16")):
    assert "--profile-step" in c[n] and arg(c[n], "--amp-dtype") == [dt] and arg(c[n], "--ckpt") == ck1, c[n]
    assert arg(c[n], "--draft-k") == ["1", "2", "3"] and arg(c[n], "--real") == ["40"] and arg(c[n], "--draft-vocab") == ["8192"]
    assert arg(c[n], "--json") == [f"{OUT}/logs/DEV/{n}.json"], c[n]
assert sorted(d15["profile"]) == ["gpu0", "gpu0_fp32"] and sorted(d15["inputs"]) == ["@gpu1"]
assert d15["profile"]["gpu0_fp32"]["dtype"] == "float32" and d15["profile"]["gpu0"]["dtype"] == "float16"
assert "gpu0_fp32 [profile] float32" in txt and "gpu0 [profile] float16" in txt and "gpu1: bench only, " in txt, txt
assert txt.index("gpu0_fp32 [profile]") < txt.index("gpu0 [profile]") and "k=3: step - AR step" in txt, txt
assert "@gpu1 |   3.9175 | -       |  2600 |     286 |" in txt and "failed" not in txt, txt  # the input's own row
print("\n================ DEV 2lane, round 16 (Muon muon_lr 3.0e-3 | 0.75e-3, seed 1338, AR 4500) ================")
CMDS.clear()
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    d16 = phase("DEV", 'DEV_N = DEV_FROM_STEP = 4500\nAR_ARGS = ["model.mtp_depth=0", "train.eval_every=500", "train.seed=1338"]\n'
                'MUON = AR_ARGS + ["train.optimizer=muon", "train.muon_ns_dtype=fp16"]\n'
                'DEV_GPU0_ARGS = MUON + ["train.muon_lr=3.0e-3"]\nDEV_GPU1_ARGS = MUON + ["train.muon_lr=0.75e-3"]',
                base=False)  # round 16's Settings; no input: nothing reads @lanes
print(buf.getvalue())
c, txt = dict(CMDS), buf.getvalue()
assert LANES[-2:] == [{"0": ["gpu0"], "1": ["gpu1"]}, {}], LANES[-2:]  # both train side by side, no bench (AR lanes)
assert sorted(c) == ["gpu0", "gpu1"] and all(d16["status"].values()), (sorted(c), d16["status"])
for n, lr in (("gpu0", "3.0e-3"), ("gpu1", "0.75e-3")):  # yaml floats both (3e-3 would be a string); one seed, only Muon's LR differs
    assert last(c[n], "train.seed") == "train.seed=1338" and last(c[n], "model.mtp_depth") == "model.mtp_depth=0", c[n]
    assert last(c[n], "train.optimizer") == "train.optimizer=muon" and last(c[n], "train.muon_ns_dtype") == "train.muon_ns_dtype=fp16"
    assert last(c[n], "train.muon_lr") == f"train.muon_lr={lr}" and last(c[n], "train.max_steps") == "train.max_steps=4500", c[n]
    assert last(c[n], "train.eval_every") == "train.eval_every=500" and not any(x.startswith("train.lr=") for x in c[n]), c[n]
    assert "train.schedule=wsd" in c[n] and last(c[n], "train.decay_frac") == "train.decay_frac=0.2", c[n]
    assert sorted(map(int, d16["runs"][n]["evals"])) == list(range(500, 4501, 500)) and d16["runs"][n]["steps"] == 4500
    assert d16["runs"][n]["eval"]["step"] == 4500, d16["runs"][n]["eval"]
assert float(last(c["gpu0"], "train.muon_lr")[14:]) == 2 * 1.5e-3 == 4 * float(last(c["gpu1"], "train.muon_lr")[14:])
r0, r1 = d16["runs"]["gpu0"], d16["runs"]["gpu1"]
assert d16["base"] == [r0["s_step"], r0["eval"]["val/loss"]] and d16["inputs"] == {} and d16["bench"] == {} and d16["profile"] == {}
assert "v2-B 4500 steps | full val at each run's last step" in txt, txt
gap = f"{r1['eval']['val/loss'] - r0['eval']['val/loss']:+.4f}"
assert f"gpu1  | {r1['eval']['val/loss']:8.4f} | {gap} |  4500 | {r1['eval']['train_time']:7.0f} |" in txt, txt
gaps = " | ".join(f"{s} {r1['evals'][str(s)]['val/loss'] - r0['evals'][str(s)]['val/loss']:+.4f}" for s in range(500, 4501, 500))
assert f"gpu1 - AR by step: {gaps}\n" in txt, txt  # the same schedule: every eval, to the last step, no cut note
assert all(json.load(open(f)) == ["config", "model", "step"] for f in glob.glob(f"{OUT}/checkpoints/DEV/*/ckpt.pt"))
print("\n================ DEV 2lane, round 17 (D=3 heads AdamW | Muon on round 14's @gpu1) ================")
IN17 = f"{OUT}/input17/round14-output"  # round 14's output: gpu0 AdamW at 5000 (not read), gpu1 Muon at 4500
for lane, loss, steps in (("gpu0", 4.0211, 5000), ("gpu1", 3.9239, 4500)):
    os.makedirs(f"{IN17}/checkpoints/DEV/{lane}")
    json.dump({"model": 1, "step": steps, "config": {"model": {"mtp_depth": 0}}}, open(f"{IN17}/checkpoints/DEV/{lane}/ckpt.pt", "w"))
    with open(f"{IN17}/checkpoints/DEV/{lane}/metrics.jsonl", "w") as m:
        for s in range(500, steps + 1, 500):
            m.write(json.dumps({"step": s, "train_time": s * 0.186, "val/loss": loss + 0.3 * (1 - s / steps), "val/acc": 0.3}) + "\n")
json.dump({"runs": {}}, open(f"{IN17}/results_DEV.json", "w"))
CMDS.clear()
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    d17 = phase("DEV", f'DEV_FROM = "{OUT}/input17"\nDEV_N = 2600\nDEV_FROM_STEP = 4500\nHEADS = ["model.mtp_depth=3", '
                '"model.mtp_ce_frac=1.0", "model.mtp_vocab=8192", "train.freeze_trunk=true", "train.warmup_steps=50", '
                '"train.eval_every=500", "train.lr=3e-3", "train.seed=1338", "train.init_from=@gpu1"]\n'
                'DEV_GPU0_ARGS = HEADS\nDEV_GPU1_ARGS = HEADS + ["train.optimizer=muon", "train.muon_ns_dtype=fp16"]',
                base=False)  # round 17's Settings, the input attached
print(buf.getvalue())
c, txt, ck1 = dict(CMDS), buf.getvalue(), f"{IN17}/checkpoints/DEV/gpu1/ckpt.pt"
assert LANES[-2:] == [{"0": ["gpu0", "gpu0_bench"], "1": ["gpu1", "gpu1_bench"]}, {}], LANES[-2:]  # fp16 bench only
assert all(d17["status"].values()) and sorted(c) == ["gpu0", "gpu0_bench", "gpu1", "gpu1_bench"], (sorted(c), d17["status"])
for n in ("gpu0", "gpu1"):  # paired: one trunk, one seed (the same head init and batches); only the heads' optimizer differs
    assert last(c[n], "train.init_from") == f"train.init_from={ck1}" and "train.freeze_trunk=true" in c[n], c[n]
    assert last(c[n], "train.seed") == "train.seed=1338" and last(c[n], "model.mtp_depth") == "model.mtp_depth=3", c[n]
    assert last(c[n], "model.mtp_vocab") == "model.mtp_vocab=8192" and last(c[n], "model.mtp_ce_frac") == "model.mtp_ce_frac=1.0"
    assert last(c[n], "train.lr") == "train.lr=3e-3" and last(c[n], "train.max_steps") == "train.max_steps=2600"
    assert last(c[n], "train.warmup_steps") == "train.warmup_steps=50" and last(c[n], "train.eval_every") == "train.eval_every=500"
    assert not any(x.startswith("train.muon_lr=") for x in c[n]), c[n]  # Muon at the heads' train.lr
    assert sorted(map(int, d17["runs"][n]["evals"])) == [500, 1000, 1500, 2000, 2500, 2600] and d17["runs"][n]["steps"] == 2600
    assert arg(c[f"{n}_bench"], "--draft-k") == ["1", "2", "3"] and arg(c[f"{n}_bench"], "--amp-dtype") == ["fp16"]
    assert arg(c[f"{n}_bench"], "--ckpt") == [f"{OUT}/checkpoints/DEV/{n}/ckpt.pt"], c[f"{n}_bench"]  # its own heads
    assert f"{n} from @gpu1 (frozen trunk" in txt, txt
assert last(c["gpu1"], "train.optimizer") == "train.optimizer=muon" and last(c["gpu1"], "train.muon_ns_dtype") == "train.muon_ns_dtype=fp16"
assert not any(x.startswith(("train.optimizer=", "train.muon_ns_dtype=")) for x in c["gpu0"]), c["gpu0"]  # AdamW heads
assert sorted(d17["inputs"]) == ["@gpu1"] and d17["inputs"]["@gpu1"]["eval"]["val/loss"] == 3.9239 and d17["base"] is None
assert sorted(d17["bench"]) == ["gpu0", "gpu1"] and d17["profile"] == {} and d17["probe"] == {}
assert f"input @gpu1: {ck1} | step 4500 | mtp_depth 0" in txt and "input @gpu0" not in txt, txt  # gpu0 at 5000: unread
assert "@gpu1 |   3.9239 | -       |  4500 |     837 |" in txt and "of @gpu1's 837 s for 4500" in txt, txt
assert all(json.load(open(f)) == ["config", "model", "step"] for f in glob.glob(f"{OUT}/checkpoints/DEV/*/ckpt.pt"))
assert "[value residual]" not in txt, txt  # no lambdas without value_residual
print("\n================ DEV 2lane, round 18 (Muon baseline | + value_residual, seed 1338, AR 4500) ================")
CMDS.clear()
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    d18 = phase("DEV", 'DEV_N = 4500\nAR_ARGS = ["model.mtp_depth=0", "train.eval_every=500", "train.seed=1338"]\nMUON = '
                'AR_ARGS + ["train.optimizer=muon", "train.muon_ns_dtype=fp16"]\nDEV_GPU0_ARGS = MUON\n'
                'DEV_GPU1_ARGS = MUON + ["model.value_residual=true"]', base=False)  # round 18's Settings; no input
print(buf.getvalue())
c, txt = dict(CMDS), buf.getvalue()
assert LANES[-2:] == [{"0": ["gpu0"], "1": ["gpu1"]}, {}], LANES[-2:]  # both train side by side; no bench (AR lanes)
assert sorted(c) == ["gpu0", "gpu1"] and all(d18["status"].values()), (sorted(c), d18["status"])
for n in ("gpu0", "gpu1"):  # one seed, one recipe (round 14's Muon lane); only value_residual differs
    assert last(c[n], "train.seed") == "train.seed=1338" and last(c[n], "model.mtp_depth") == "model.mtp_depth=0", c[n]
    assert last(c[n], "train.optimizer") == "train.optimizer=muon" and last(c[n], "train.muon_ns_dtype") == "train.muon_ns_dtype=fp16"
    assert last(c[n], "train.max_steps") == "train.max_steps=4500" and last(c[n], "train.eval_every") == "train.eval_every=500"
    assert not any(x.startswith(("train.muon_lr=", "train.lr=")) for x in c[n]), c[n]
    assert "train.schedule=wsd" in c[n] and last(c[n], "train.decay_frac") == "train.decay_frac=0.2", c[n]
    assert sorted(map(int, d18["runs"][n]["evals"])) == list(range(500, 4501, 500)) and d18["runs"][n]["eval"]["step"] == 4500
assert last(c["gpu1"], "model.value_residual") == "model.value_residual=true"
assert not any(x.startswith("model.value_residual=") for x in c["gpu0"]), c["gpu0"]  # the config's false
r0, r1 = d18["runs"]["gpu0"], d18["runs"]["gpu1"]
assert d18["base"] == [r0["s_step"], r0["eval"]["val/loss"]] and d18["inputs"] == {} and d18["bench"] == {} and d18["profile"] == {}
gap = f"{r1['eval']['val/loss'] - r0['eval']['val/loss']:+.4f}"
assert gap == "-0.0100" and f"gpu1  | {r1['eval']['val/loss']:8.4f} | {gap} |  4500 |" in txt, txt
gaps = " | ".join(f"{s} {r1['evals'][str(s)]['val/loss'] - r0['evals'][str(s)]['val/loss']:+.4f}" for s in range(500, 4501, 500))
assert f"gpu1 - AR by step: {gaps}\n" in txt, txt
lam = " | ".join(f"{l} {0.5 + l / 100:.3f}/{0.5 - l / 100:.3f}" for l in range(1, 16))
assert f"gpu1 [value residual] v_lambda (own v / v1) per block: {lam}\n" in txt and "gpu0 [value residual]" not in txt, txt
assert all(json.load(open(f)) == ["config", "model", "step"] for f in glob.glob(f"{OUT}/checkpoints/DEV/*/ckpt.pt"))

print("\n================ DEV 2lane, round 19 (D=3 Muon heads on round 18's @gpu0 | @gpu1 + same-GPU bench) ================")
IN19 = f"{OUT}/input19/round18-output"  # round 18's output: gpu0 the Muon baseline, gpu1 + value_residual, both at 4500
for lane, loss in (("gpu0", 3.9251), ("gpu1", 3.8665)):
    os.makedirs(f"{IN19}/checkpoints/DEV/{lane}")
    json.dump({"model": 1, "step": 4500, "config": {"model": {"mtp_depth": 0}}}, open(f"{IN19}/checkpoints/DEV/{lane}/ckpt.pt", "w"))
    with open(f"{IN19}/checkpoints/DEV/{lane}/metrics.jsonl", "w") as m:
        for s in range(500, 4501, 500):
            m.write(json.dumps({"step": s, "train_time": s * 0.18, "val/loss": loss + 0.3 * (1 - s / 4500), "val/acc": 0.3}) + "\n")
json.dump({"runs": {}}, open(f"{IN19}/results_DEV.json", "w"))
CMDS.clear()
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    d19 = phase("DEV", f'DEV_FROM = "{OUT}/input19"\nDEV_N = 2600\nHEADS = ["model.mtp_depth=3", "model.mtp_ce_frac=1.0", '
                '"model.mtp_vocab=8192", "train.freeze_trunk=true", "train.warmup_steps=50", "train.eval_every=500", '
                '"train.lr=3e-3", "train.seed=1338", "train.optimizer=muon", "train.muon_ns_dtype=fp16"]\n'
                'DEV_GPU0_ARGS = HEADS + ["train.init_from=@gpu0"]\n'
                'DEV_GPU1_ARGS = HEADS + ["model.value_residual=true", "train.init_from=@gpu1"]\n'
                'DEV_FP32 = ["gpu1"]\nDEV_XBENCH = {"gpu1": ["gpu0", "gpu1"]}', base=False)  # round 19's Settings + input
print(buf.getvalue())
c, txt = dict(CMDS), buf.getvalue()
# phase 1: each lane trains its heads, then its own benches; phase 2 (every lane done): GPU1 benches both checkpoints
assert LANES[-2:] == [{"0": ["gpu0", "gpu0_bench"], "1": ["gpu1", "gpu1_bench", "gpu1_fp32_bench"]},
                      {"1": ["gpu0_on_gpu1_bench", "gpu1_on_gpu1_bench"]}], LANES[-2:]
assert all(d19["status"].values()) and len(c) == 7, (sorted(c), d19["status"])
for n in ("gpu0", "gpu1"):  # one recipe, one seed: Muon heads on that lane's own round-18 trunk
    ck = f"{IN19}/checkpoints/DEV/{n}/ckpt.pt"
    assert last(c[n], "train.init_from") == f"train.init_from={ck}" and "train.freeze_trunk=true" in c[n], c[n]
    assert last(c[n], "train.seed") == "train.seed=1338" and last(c[n], "model.mtp_depth") == "model.mtp_depth=3", c[n]
    assert last(c[n], "train.optimizer") == "train.optimizer=muon" and last(c[n], "train.muon_ns_dtype") == "train.muon_ns_dtype=fp16"
    assert last(c[n], "model.mtp_vocab") == "model.mtp_vocab=8192" and last(c[n], "model.mtp_ce_frac") == "model.mtp_ce_frac=1.0"
    assert last(c[n], "train.lr") == "train.lr=3e-3" and last(c[n], "train.max_steps") == "train.max_steps=2600"
    assert last(c[n], "train.warmup_steps") == "train.warmup_steps=50" and not any(x.startswith("train.muon_lr=") for x in c[n])
    assert sorted(map(int, d19["runs"][n]["evals"])) == [500, 1000, 1500, 2000, 2500, 2600], d19["runs"][n]["evals"]
    for job in (f"{n}_bench", f"{n}_on_gpu1_bench"):  # the lane's own heads, fp16, k = 1..3, 40 contexts
        assert arg(c[job], "--ckpt") == [f"{OUT}/checkpoints/DEV/{n}/ckpt.pt"] and arg(c[job], "--amp-dtype") == ["fp16"], c[job]
        assert arg(c[job], "--draft-k") == ["1", "2", "3"] and arg(c[job], "--real") == ["40"] and arg(c[job], "--engine") == ["graph"]
    assert arg(c[f"{n}_on_gpu1_bench"], "--json")[0].endswith(f"/{n}_on_gpu1_bench.json")
    assert f"{n} from @{n} (frozen trunk" in txt, txt
assert last(c["gpu1"], "model.value_residual") == "model.value_residual=true"
assert not any(x.startswith("model.value_residual=") for x in c["gpu0"]), c["gpu0"]
f32 = c["gpu1_fp32_bench"]
assert arg(f32, "--amp-dtype") == ["fp32"] and arg(f32, "--ckpt") == arg(c["gpu1_bench"], "--ckpt") and arg(f32, "--real") == ["40"]
assert sorted(d19["inputs"]) == ["@gpu0", "@gpu1"] and d19["inputs"]["@gpu1"]["eval"]["val/loss"] == 3.8665
assert sorted(d19["bench"]) == ["gpu0", "gpu0_on_gpu1", "gpu1", "gpu1_fp32", "gpu1_on_gpu1"] and d19["profile"] == {}
assert "gpu0_on_gpu1 fp16 graph decode, 40 val contexts" in txt and "gpu1_fp32 fp32 graph decode" in txt, txt
ab = txt.split("same-GPU decode A/B on gpu1's GPU: ms per step", 1)[1].splitlines()
assert "vs gpu0's checkpoint" in ab[0] and not ab[5].startswith("  graph"), ab  # AR, k=1..3
ab = ab[:5]
assert ab[1] == "  graph AR         | gpu0 1.667 ms (+0.0%),  600.0 tok/s | gpu1 1.701 ms (+2.0%),  588.0 tok/s", ab[1]
assert all("(+2.0%)" in r for r in ab[1:]), ab
assert "gpu1 [value residual] v_lambda (own v / v1) per block" in txt and "gpu0 [value residual]" not in txt, txt
assert all(json.load(open(f)) == ["config", "model", "step"] for f in glob.glob(f"{OUT}/checkpoints/DEV/*/ckpt.pt"))

print("\n================ DEV 2lane, round 20 (v1 at equal time | equal steps vs round 18's v2-B @gpu1) ================")
IN20 = f"{OUT}/input20/round18-output"  # round 18's output again: only gpu1 (v2-B + value_residual, 823 s) is read
for lane, loss, s in (("gpu0", 3.9251, 0.18), ("gpu1", 3.8665, 823 / 4500)):
    os.makedirs(f"{IN20}/checkpoints/DEV/{lane}")
    json.dump({"model": 1, "step": 4500, "config": {"model": {"mtp_depth": 0}}}, open(f"{IN20}/checkpoints/DEV/{lane}/ckpt.pt", "w"))
    with open(f"{IN20}/checkpoints/DEV/{lane}/metrics.jsonl", "w") as m:
        for st in range(500, 4501, 500):
            m.write(json.dumps({"step": st, "train_time": st * s, "val/loss": loss + 0.3 * (1 - st / 4500), "val/acc": 0.3}) + "\n")
json.dump({"runs": {}}, open(f"{IN20}/results_DEV.json", "w"))
CMDS.clear()
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    d20 = phase("DEV", f'DEV_FROM = "{OUT}/input20"\nDEV_N = 4500\nDEV_CFG = "configs/mtp_mini_kaggle_t4x2.yaml"\n'
                'V1 = ["model.mtp_depth=0", "train.eval_every=500", "train.seed=1338", "train.optimizer=muon", '
                '"train.muon_ns_dtype=fp16", "model.value_residual=true"]\nDEV_GPU0_ARGS = DEV_GPU1_ARGS = V1\n'
                'DEV_XBENCH = {"gpu1": ["@gpu1", "gpu0"]}\nDEV_EQTIME = {"gpu0": "@gpu1"}', base=False)  # round 20's Settings + input
print(buf.getvalue())
c, txt = dict(CMDS), buf.getvalue()
# the speed probe on both GPUs at once, the two v1 lanes side by side, then GPU1 decodes v2-B's and v1's checkpoints
assert LANES[-3:] == [{"0": ["gpu0_speed_gpu0"], "1": ["gpu0_speed_gpu1"]}, {"0": ["gpu0"], "1": ["gpu1"]},
                      {"1": ["@gpu1_on_gpu1_bench", "gpu0_on_gpu1_bench"]}], LANES[-3:]
assert all(d20["status"].values()) and len(c) == 6, (sorted(c), d20["status"])
s_eq = round(823 / 0.123)  # the faster probe: GPU0's 0.119 * 1.03 (Muon) = 0.123 s/step (GPU1's 0.131)
for n, steps in (("gpu0_speed_gpu0", 300), ("gpu0_speed_gpu1", 300), ("gpu0", s_eq), ("gpu1", 4500)):  # one recipe, one seed
    assert arg(c[n], "--config") == ["configs/mtp_mini_kaggle_t4x2.yaml"] and last(c[n], "train.max_steps") == f"train.max_steps={steps}"
    assert last(c[n], "train.seed") == "train.seed=1338" and last(c[n], "model.mtp_depth") == "model.mtp_depth=0", c[n]
    assert last(c[n], "train.optimizer") == "train.optimizer=muon" and last(c[n], "train.muon_ns_dtype") == "train.muon_ns_dtype=fp16"
    assert last(c[n], "model.value_residual") == "model.value_residual=true" and last(c[n], "train.eval_every") == "train.eval_every=500"
    assert not any(x.startswith(("train.lr=", "train.muon_lr=", "train.init_from=")) for x in c[n]), c[n]
    assert os.path.exists(f"{OUT}/checkpoints/DEV/{n}") == (n in ("gpu0", "gpu1")), n  # the probes' weights: deleted
assert (f"equal time, gpu0: @gpu1 trained 823 s to step 4500 | probe gpu0 0.123, gpu1 0.131 s/step -> 823 / 0.123 = {s_eq} "
        f"steps (1.40 epoch)") in txt, txt
assert f"DEV 2lane gpu0: v1 {s_eq} steps" in txt and "DEV 2lane gpu1: v1 4500 steps" in txt, txt
assert f"==== DEV 2lane | v1 4500 / {s_eq} steps | full val" in txt, txt
r0, r1 = d20["runs"]["gpu0"], d20["runs"]["gpu1"]
assert sorted(d20["inputs"]) == ["@gpu1"] and d20["inputs"]["@gpu1"]["eval"]["val/loss"] == 3.8665 and "input @gpu0" not in txt
assert r0["eval"]["step"] == s_eq and r1["eval"]["step"] == 4500 and abs(r0["eval"]["train_time"] / 823 - 1) < 0.01
vs = txt.split("\nvs @gpu1 (3.8665 after 4500 steps, 823 s of training):\n", 1)[1].splitlines()
for line, (n, r, tag) in zip(vs, (("gpu0", r0, " (equal time)"), ("gpu1", r1, ""))):
    t = r["eval"]["train_time"]
    assert line == f"  {n}: {r['eval']['val/loss'] - 3.8665:+.4f} after {r['steps']} steps, {t:.0f} s = {t / 823:.1%} of its training time{tag}", line
assert "gpu1 - AR by step: 500 " in txt and "(to 3500: past it one lane decays" in txt, txt  # one run up to 3600
for job, ck in (("@gpu1_on_gpu1_bench", f"{IN20}/checkpoints/DEV/gpu1/ckpt.pt"), ("gpu0_on_gpu1_bench", f"{OUT}/checkpoints/DEV/gpu0/ckpt.pt")):
    assert arg(c[job], "--ckpt") == [ck] and arg(c[job], "--amp-dtype") == ["fp16"] and arg(c[job], "--draft-vocab") == ["8192"], c[job]
assert sorted(d20["bench"]) == ["@gpu1_on_gpu1", "gpu0_on_gpu1"] and d20["profile"] == {}, sorted(d20["bench"])
ab = txt.split("same-GPU decode A/B on gpu1's GPU: ms per step", 1)[1].splitlines()
assert "vs @gpu1's checkpoint" in ab[0] and not ab[2].startswith("  graph"), ab  # AR checkpoints: the AR row only
assert ab[1] == "  graph AR         | @gpu1 1.701 ms (+0.0%),  588.0 tok/s | gpu0 1.667 ms (-2.0%),  600.0 tok/s", ab[1]
assert "gpu0 [value residual] v_lambda" in txt and "gpu1 [value residual] v_lambda" in txt, txt
assert "gpu0 [optim] Muon lr 1.50e-03 x 0.2 sqrt(max(rows, cols)), Newton-Schulz in float16" in txt, txt
assert txt.index("gpu1 [optim] Muon") < txt.index("gpu1 [value residual]") and "by source" not in txt, txt
assert all(json.load(open(f)) == ["config", "model", "step"] for f in glob.glob(f"{OUT}/checkpoints/DEV/*/ckpt.pt"))

print("\n================ DEV 2lane, round 21: D=3 Muon heads on round 20's v1 @gpu0, 2600 | 5200) ================")
IN21 = f"{OUT}/input21/round20-output"  # round 20's output: gpu0 v1 at 7161 steps (854 s), gpu1 at 4500 (not read)
for lane, loss, steps, t in (("gpu0", 3.8153, 7161, 854.0), ("gpu1", 3.9145, 4500, 595.0)):
    os.makedirs(f"{IN21}/checkpoints/DEV/{lane}")
    json.dump({"model": 1, "step": steps, "config": {"model": {"mtp_depth": 0}}}, open(f"{IN21}/checkpoints/DEV/{lane}/ckpt.pt", "w"))
    with open(f"{IN21}/checkpoints/DEV/{lane}/metrics.jsonl", "w") as m:
        for st in [*range(500, steps + 1, 500), steps]:
            m.write(json.dumps({"step": st, "train_time": st * t / steps, "val/loss": loss + 0.3 * (1 - st / steps), "val/acc": 0.3}) + "\n")
json.dump({"runs": {}}, open(f"{IN21}/results_DEV.json", "w"))
CMDS.clear()
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    d21 = phase("DEV", f'DEV_FROM = "{OUT}/input21"\nDEV_N = 2600\nDEV_FROM_STEP = 7161\nDEV_CFG = "configs/mtp_mini_kaggle_t4x2.yaml"\n'
                'HEADS = ["model.mtp_depth=3", "model.mtp_ce_frac=1.0", "model.mtp_vocab=8192", "train.freeze_trunk=true", '
                '"train.warmup_steps=50", "train.eval_every=500", "train.lr=3e-3", "train.seed=1338", "train.optimizer=muon", '
                '"train.muon_ns_dtype=fp16", "model.value_residual=true", "train.init_from=@gpu0"]\nDEV_GPU0_ARGS = HEADS\n'
                'DEV_GPU1_ARGS = HEADS + ["train.max_steps=5200"]\nDEV_PROFILE = ["gpu1"]\nDEV_FP32 = ["gpu0", "gpu1"]\n'
                'DEV_XBENCH = {"gpu1": ["gpu0", "gpu1"]}', base=False)  # round 21's Settings + input
print(buf.getvalue())
c, txt, ck0 = dict(CMDS), buf.getvalue(), f"{IN21}/checkpoints/DEV/gpu0/ckpt.pt"
# phase 1: each lane trains, then its fp16 and fp32 benches; GPU1 (2600 more steps) then profiles alone; phase 2: GPU1
# benches both checkpoints one after the other, nothing else running
assert LANES[-2:] == [{"0": ["gpu0", "gpu0_bench", "gpu0_fp32_bench"], "1": ["gpu1", "gpu1_bench", "gpu1_fp32_bench", "gpu1_profile"]},
                      {"1": ["gpu0_on_gpu1_bench", "gpu1_on_gpu1_bench"]}], LANES[-2:]
assert all(d21["status"].values()) and len(c) == 9, (sorted(c), d21["status"])
for n, steps in (("gpu0", 2600), ("gpu1", 5200)):  # one trunk, one seed, one recipe: only the head steps differ
    assert arg(c[n], "--config") == ["configs/mtp_mini_kaggle_t4x2.yaml"] and last(c[n], "train.max_steps") == f"train.max_steps={steps}"
    assert last(c[n], "train.init_from") == f"train.init_from={ck0}" and "train.freeze_trunk=true" in c[n], c[n]
    assert last(c[n], "train.seed") == "train.seed=1338" and last(c[n], "model.mtp_depth") == "model.mtp_depth=3", c[n]
    assert last(c[n], "train.optimizer") == "train.optimizer=muon" and last(c[n], "train.muon_ns_dtype") == "train.muon_ns_dtype=fp16"
    assert last(c[n], "model.mtp_vocab") == "model.mtp_vocab=8192" and last(c[n], "model.mtp_ce_frac") == "model.mtp_ce_frac=1.0"
    assert last(c[n], "model.value_residual") == "model.value_residual=true" and last(c[n], "train.lr") == "train.lr=3e-3"
    assert last(c[n], "train.warmup_steps") == "train.warmup_steps=50" and not any(x.startswith("train.muon_lr=") for x in c[n])
    assert sorted(map(int, d21["runs"][n]["evals"])) == [*range(500, steps, 500), steps], d21["runs"][n]["evals"]
    for job, dt in ((f"{n}_bench", "fp16"), (f"{n}_fp32_bench", "fp32"), (f"{n}_on_gpu1_bench", "fp16")):  # its own heads
        assert arg(c[job], "--ckpt") == [f"{OUT}/checkpoints/DEV/{n}/ckpt.pt"] and arg(c[job], "--amp-dtype") == [dt], c[job]
        assert arg(c[job], "--draft-k") == ["1", "2", "3"] and arg(c[job], "--real") == ["40"] and arg(c[job], "--draft-vocab") == ["8192"]
    assert f"{n} from @gpu0 (frozen trunk: main val must not move)" in txt and f"of @gpu0's 854 s for 7161" in txt, txt
    assert f"DEV 2lane {n}: v1 {steps} steps" in txt and f"{n} [value residual] v_lambda" in txt, txt
p = c["gpu1_profile"]
assert "--profile-step" in p and arg(p, "--ckpt") == [f"{OUT}/checkpoints/DEV/gpu1/ckpt.pt"] and arg(p, "--amp-dtype") == ["fp16"]
assert arg(p, "--draft-k") == ["1", "2", "3"] and arg(p, "--draft-vocab") == ["8192"] and arg(p, "--real") == ["40"], p
assert sorted(d21["profile"]) == ["gpu1"] and d21["profile"]["gpu1"]["dtype"] == "float16" and "gpu1 [profile] float16" in txt
assert f"input @gpu0: {ck0} | step 7161 | mtp_depth 0" in txt and "input @gpu1" not in txt and sorted(d21["inputs"]) == ["@gpu0"]
assert "@gpu0 |   3.8153 | -       |  7161 |     854 |" in txt and "==== DEV 2lane | v1 2600 / 5200 steps | full val" in txt, txt
assert sorted(d21["bench"]) == ["gpu0", "gpu0_fp32", "gpu0_on_gpu1", "gpu1", "gpu1_fp32", "gpu1_on_gpu1"], sorted(d21["bench"])
ab = txt.split("same-GPU decode A/B on gpu1's GPU: ms per step", 1)[1].splitlines()
assert "vs gpu0's checkpoint" in ab[0] and not ab[5].startswith("  graph"), ab  # AR, k=1..3
assert ab[1] == "  graph AR         | gpu0 1.667 ms (+0.0%),  600.0 tok/s | gpu1 1.701 ms (+2.0%),  588.0 tok/s", ab[1]
assert "\nvs @" not in txt and "AR by step" not in txt and "equal time" not in txt, txt  # no DEV_EQTIME, no AR lane
assert all(json.load(open(f)) == ["config", "model", "step"] for f in glob.glob(f"{OUT}/checkpoints/DEV/*/ckpt.pt"))

print("\n================ DEV 2lane, round 22 (v1 recipe on kaen-data-v2, 7161 | 28644) ================")
V2, V2D2, V2D3B = f"{OUT}/kaen-data-v2", f"{OUT}/kaen-data-v2-d2", f"{OUT}/kaen-data-v2-d3b"  # manifest.json there:
for d in (V2, V2D2, V2D3B):                                   # val_v2.bin by source (the fake per-source eval reads nothing)
    os.makedirs(d)
    open(f"{d}/manifest.json", "w").write("{}")
TOK_A = "/repo/tokenizer/tokenizer.json"
CMDS.clear()
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    d22 = phase("DEV", f'DATASETS = {{"v2": "{V2}"}}\nDEV_N = 7161\nDEV_CFG = "configs/mtp_mini_kaggle_t4x2.yaml"\n'
                'V1 = ["model.mtp_depth=0", "train.seed=1338"]\nDEV_GPU0_ARGS = V1\nDEV_GPU1_ARGS = V1 + ["train.max_steps=28644"]',
                base=False)  # round 22's Settings, no input
print(buf.getvalue())
c, txt = dict(CMDS), buf.getvalue()
# each lane trains, then its checkpoint on val_v2.bin by source; no MTP bench (AR lanes), nothing after the lanes
assert LANES[-2:] == [{"0": ["gpu0", "gpu0_sources"], "1": ["gpu1", "gpu1_sources"]}, {}], LANES[-2:]
assert all(d22["status"].values()) and len(c) == 4, (sorted(c), d22["status"])
for n, steps in (("gpu0", 7161), ("gpu1", 28644)):  # one recipe, one seed: only the run length differs
    assert arg(c[n], "--config") == ["configs/mtp_mini_kaggle_t4x2.yaml"] and last(c[n], "train.max_steps") == f"train.max_steps={steps}"
    assert last(c[n], "train.seed") == "train.seed=1338" and last(c[n], "model.mtp_depth") == "model.mtp_depth=0", c[n]
    assert last(c[n], "train.eval_every") == "train.eval_every=1500" and last(c[n], "train.schedule") == "train.schedule=wsd"
    # the recipe from the v1 config's defaults (38e1dc0), no flag for it
    assert not any(x.startswith(("train.optimizer=", "train.muon", "model.value_residual=", "train.lr=", "train.init_from="))
                   for x in c[n]), c[n]
    assert sorted(map(int, d22["runs"][n]["evals"])) == [*range(1500, steps, 1500), steps], d22["runs"][n]["evals"]
    assert c[f"{n}_sources"][1:] == ["scripts/eval_full_val.py", f"{OUT}/checkpoints/DEV/{n}/ckpt.pt", "--sources", V2,
                                     "--tokenizer", TOK_A, "--json", f"{OUT}/logs/DEV/{n}_sources.json"], c[f"{n}_sources"]
    assert f"DEV 2lane {n}: v1 {steps} steps | --set model.mtp_depth=0 train.seed=1338" in txt, txt
assert "==== DEV 2lane | v1 7161 / 28644 steps | full val" in txt, txt
# the lanes are one run until GPU0 decays (from 5730): gpu1 - gpu0 at 1500 / 3000 / 4500 only
assert "gpu1 - AR by step: 1500 " in txt and "(to 4500: past it one lane decays" in txt, txt
src = txt.split("val_v2.bin by source (main head, final checkpoint): loss / acc\n", 1)[1].splitlines()
assert src[0].split() == ["run", "|", "english", "|", "python", "|", "thai", "|", "thai_web"], src[0]
assert src[1] == "gpu0  |   3.9000 / 0.300 |   4.0000 / 0.310 |   4.1000 / 0.320 |   4.2000 / 0.330", src[1]
assert src[2].startswith("gpu1  |") and src[3] == "", src  # rows: in the bytes table
assert sorted(d22["sources"]) == ["gpu0", "gpu1"] and d22["sources"]["gpu1"]["thai_web"]["val/loss"] == 4.2, d22["sources"]
assert d22["bench"] == {} and d22["inputs"] == {} and "input @" not in txt and "\nvs @" not in txt, txt
assert all(json.load(open(f)) == ["config", "model", "step"] for f in glob.glob(f"{OUT}/checkpoints/DEV/*/ckpt.pt"))

print("\n================ DEV 2lane, round 23 (kaen-data-v2 with and without thai_web) ================")
CMDS.clear()
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    d23 = phase("DEV", f'DATASETS = {{"v2": "{V2}"}}\nDEV_N = 7161\nDEV_CFG = "configs/mtp_mini_kaggle_t4x2.yaml"\n'
                'V1 = ["model.mtp_depth=0", "train.seed=1338"]\nDEV_GPU0_ARGS = V1\n'
                'DEV_GPU1_ARGS = V1 + ["data.train_sources=[english,python,thai]"]', base=False)  # round 23's, no input
print(buf.getvalue())
c, txt = dict(CMDS), buf.getvalue()
assert LANES[-2:] == [{"0": ["gpu0", "gpu0_sources"], "1": ["gpu1", "gpu1_sources"]}, {}], LANES[-2:]
assert all(d23["status"].values()) and len(c) == 4, (sorted(c), d23["status"])
for n in ("gpu0", "gpu1"):  # one recipe, one seed, one length: only gpu1's sources differ
    assert arg(c[n], "--config") == ["configs/mtp_mini_kaggle_t4x2.yaml"] and last(c[n], "train.max_steps") == "train.max_steps=7161"
    assert last(c[n], "train.seed") == "train.seed=1338" and last(c[n], "model.mtp_depth") == "model.mtp_depth=0", c[n]
    assert sorted(map(int, d23["runs"][n]["evals"])) == [1500, 3000, 4500, 6000, 7161], d23["runs"][n]["evals"]
    assert c[f"{n}_sources"][1:] == ["scripts/eval_full_val.py", f"{OUT}/checkpoints/DEV/{n}/ckpt.pt", "--sources", V2,
                                     "--tokenizer", TOK_A, "--json", f"{OUT}/logs/DEV/{n}_sources.json"], c[f"{n}_sources"]
assert not any(x.startswith("data.train_sources") for x in c["gpu0"]), c["gpu0"]  # round 22's GPU0: every source
assert [x for x in c["gpu1"] if x.startswith("data.train_sources")] == ["data.train_sources=[english,python,thai]"], c["gpu1"]
assert "DEV 2lane gpu1: v1 7161 steps | --set model.mtp_depth=0 train.seed=1338 data.train_sources=[english,python,thai]" in txt
assert "val_v2.bin by source (main head, final checkpoint): loss / acc" in txt, txt
assert "gpu1 - AR by step: 1500 " in txt and " | 7161 " in txt and "(to " not in txt, txt  # one length: every eval
assert d23["bench"] == {} and d23["inputs"] == {} and sorted(d23["sources"]) == ["gpu0", "gpu1"], d23
assert all(json.load(open(f)) == ["config", "model", "step"] for f in glob.glob(f"{OUT}/checkpoints/DEV/*/ckpt.pt"))
print("\n================ DEV 2lane, round 24 (tokenizer A on kaen-data-v2 | D2 on -v2-d2) ================")
CMDS.clear()
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    d24 = phase("DEV", f'DATASETS = {{"v2": "{V2}", "v2-d2": "{V2D2}"}}\n'
                f'TOKENIZERS = {{"v2": "{TOK_A}", "v2-d2": "{V2D2}/tokenizer.json"}}\nDEV_N = 7161\n'
                'DEV_CFG = "configs/mtp_mini_kaggle_t4x2.yaml"\nV1 = ["model.mtp_depth=0", "train.seed=1338"]\n'
                'DEV_GPU0_ARGS = DEV_GPU1_ARGS = V1\nDEV_DATA = {"gpu1": "v2-d2"}\nDEV_CONTROL = {"gpu0": (0.123, 0.9480)}',
                base=False)  # round 24's Settings
print(buf.getvalue())
c, txt = dict(CMDS), buf.getvalue()
assert LANES[-2:] == [{"0": ["gpu0", "gpu0_sources"], "1": ["gpu1", "gpu1_sources"]}, {}], LANES[-2:]
assert all(d24["status"].values()) and len(c) == 4, (sorted(c), d24["status"])
for n, d, tok in (("gpu0", "/x", TOK_A), ("gpu1", V2D2, f"{V2D2}/tokenizer.json")):  # each lane: its data and tokenizer
    assert last(c[n], "data.train_bin") == f"data.train_bin={d}/train.bin" and last(c[n], "data.val_bin") == f"data.val_bin={d}/val.bin"
    assert last(c[n], "train.max_steps") == "train.max_steps=7161" and last(c[n], "train.seed") == "train.seed=1338", c[n]
    assert c[f"{n}_sources"][1:] == ["scripts/eval_full_val.py", f"{OUT}/checkpoints/DEV/{n}/ckpt.pt", "--sources",
                                     V2 if n == "gpu0" else V2D2, "--tokenizer", tok, "--json",
                                     f"{OUT}/logs/DEV/{n}_sources.json"], c[f"{n}_sources"]
same = lambda cmd: [x for x in cmd if not x.startswith(("data.train_bin=", "data.val_bin=", "train.out_dir="))]
assert same(c["gpu0"]) == same(c["gpu1"]), (c["gpu0"], c["gpu1"])  # one recipe: only the data differs
assert f"DEV 2lane gpu1: v1 7161 steps | --set model.mtp_depth=0 train.seed=1338 | kaen-data-v2-d2: {V2D2}" in txt, txt
assert "gpu1: losses per token of kaen-data-v2-d2's tokenizer: not comparable" in txt and "AR by step" not in txt, txt
assert re.search(r"\ngpu1  \|   \d\.\d{4} \| -       \|", txt), txt  # no per-token gap across tokenizers
assert "loss / acc per token of each lane's tokenizer\nrun          |" in txt, txt
tab = txt.split("the comparison across tokenizers\n", 1)[1].splitlines()
assert tab[0].split() == ["run", "|", "english", "|", "python", "|", "thai", "|", "thai_web", "|", "all", "|", "tokenizer"]
assert tab[1].startswith("gpu0         |") and tab[1].endswith(f"| {TOK_A}"), tab[1]
assert tab[2].startswith("gpu1 (v2-d2) |") and tab[2].endswith(f"| {V2D2}/tokenizer.json"), tab[2]
cols = [[float(x) for x in t.split("|")[1:6]] for t in tab[1:4]]
assert tab[3].startswith("gpu1 - gpu0  |") and all(abs(c2 - (c1 - c0)) < 2e-4 for c0, c1, c2 in zip(*cols)), tab[:4]
b = d24["bpb"]
for n in ("gpu0", "gpu1"):  # "all": loss x targets / (bytes x ln 2) over the 4 sources
    r = d24["sources"][n]
    assert abs(b[n]["all"] - sum(x["val/loss"] * x["targets"] for x in r.values())
               / (sum(x["bytes"] for x in r.values()) * math.log(2))) < 1e-12, b[n]
assert "  english  gpu0         |   10,000,000 |    9,960,000 (99.60%) |  9.727 |  4,000" in txt, txt
assert "  english  gpu1 (v2-d2) |   10,000,000 |    9,959,900 (99.60%) |  9.850 |  3,950" in txt, txt
assert "text bytes: the same in every lane, source by source: one text" in txt, txt
ctl = re.search(r"\ncontrol gpu0: val_v2 (\d\.\d{4}) bits/byte vs 0.9480 \(.+\) \| 0.119 s/step vs ~0.123 \(-3.3%\) -> (.+)\n", txt)
assert ctl and ctl[2] == "CHECK: this session does not reproduce the earlier runs" and abs(float(ctl[1]) - 0.948) > 0.003, txt
assert d24["data"] == {"gpu0": "v2", "gpu1": "v2-d2"} and sorted(d24["sources"]) == ["gpu0", "gpu1"], d24["data"]
assert d24["bench"] == {} and d24["inputs"] == {}, d24

print("\n================ DEV 2lane, a 22M plan not run (dense | MoE 8 experts top 2, both on kaen-data-v2-d2) ================")
CMDS.clear()
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    d26 = phase("DEV", f'DATASETS = {{"v2": "{V2}", "v2-d2": "{V2D2}"}}\n'
                f'TOKENIZERS = {{"v2": "{TOK_A}", "v2-d2": "{V2D2}/tokenizer.json"}}\nDEV_N = 7161\n'
                'DEV_CFG = "configs/mtp_mini_kaggle_t4x2.yaml"\nV1 = ["model.mtp_depth=0", "train.seed=1338"]\n'
                'DEV_GPU0_ARGS = V1\nDEV_GPU1_ARGS = V1 + ["model.moe_experts=8"]\n'
                'DEV_DATA = {"gpu0": "v2-d2", "gpu1": "v2-d2"}\nDEV_CONTROL = {"gpu0": (0.126, 0.9245)}',
                base=False)  # 90ab4f6's round 26 plan; round 26 became ~150M (below)
print(buf.getvalue())
c, txt = dict(CMDS), buf.getvalue()
assert LANES[-2:] == [{"0": ["gpu0", "gpu0_sources"], "1": ["gpu1", "gpu1_sources"]}, {}], LANES[-2:]
assert all(d26["status"].values()) and len(c) == 4, (sorted(c), d26["status"])
for n in ("gpu0", "gpu1"):  # one dataset, one tokenizer; only the MoE flag differs
    assert last(c[n], "data.train_bin") == f"data.train_bin={V2D2}/train.bin", c[n]
    assert c[f"{n}_sources"][3:7] == ["--sources", V2D2, "--tokenizer", f"{V2D2}/tokenizer.json"], c[f"{n}_sources"]
assert same(c["gpu1"]) == same(c["gpu0"]) + ["model.moe_experts=8"], (c["gpu0"], c["gpu1"])
assert "DEV 2lane gpu1: v1 7161 steps | --set model.mtp_depth=0 train.seed=1338 model.moe_experts=8 | kaen-data-v2-d2" in txt
tab = txt.split("the comparison across tokenizers\n", 1)[1].splitlines()
assert tab[1].startswith("gpu0 (v2-d2) |") and tab[2].startswith("gpu1 (v2-d2) |") and tab[3].startswith("gpu1 - gpu0  |")
assert re.search(r"\ncontrol gpu0: val_v2 \d\.\d{4} bits/byte vs 0.9245 .+ s/step vs ~0.126 ", txt), txt
assert d26["data"] == {"gpu0": "v2-d2", "gpu1": "v2-d2"} and d26["bench"] == {} and d26["inputs"] == {}, d26

print("\n================ DEV 2lane, round 25 (D2 on kaen-data-v2-d2 | D3b on -v2-d3b) ================")
CMDS.clear()
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    d25 = phase("DEV", f'DATASETS = {{"v2": "{V2}", "v2-d2": "{V2D2}", "v2-d3b": "{V2D3B}"}}\n'
                f'TOKENIZERS = {{"v2": "{TOK_A}", "v2-d2": "{V2D2}/tokenizer.json", "v2-d3b": "{V2D3B}/tokenizer.json"}}\n'
                'DEV_N = 7161\nDEV_CFG = "configs/mtp_mini_kaggle_t4x2.yaml"\nV1 = ["model.mtp_depth=0", "train.seed=1338"]\n'
                'DEV_GPU0_ARGS = DEV_GPU1_ARGS = V1\nDEV_DATA = {"gpu0": "v2-d2", "gpu1": "v2-d3b"}\n'
                'DEV_CONTROL = {"gpu0": (0.126, 0.9245)}', base=False)  # round 25's Settings
print(buf.getvalue())
c, txt = dict(CMDS), buf.getvalue()
assert LANES[-2:] == [{"0": ["gpu0", "gpu0_sources"], "1": ["gpu1", "gpu1_sources"]}, {}], LANES[-2:]
assert all(d25["status"].values()) and len(c) == 4, (sorted(c), d25["status"])
for n, d in (("gpu0", V2D2), ("gpu1", V2D3B)):  # both lanes on a re-encode: its data, its tokenizer
    assert last(c[n], "data.train_bin") == f"data.train_bin={d}/train.bin" and last(c[n], "data.val_bin") == f"data.val_bin={d}/val.bin"
    assert last(c[n], "train.max_steps") == "train.max_steps=7161" and last(c[n], "train.seed") == "train.seed=1338", c[n]
    assert c[f"{n}_sources"][1:] == ["scripts/eval_full_val.py", f"{OUT}/checkpoints/DEV/{n}/ckpt.pt", "--sources", d,
                                     "--tokenizer", f"{d}/tokenizer.json", "--json", f"{OUT}/logs/DEV/{n}_sources.json"]
    assert f"DEV 2lane {n}: v1 7161 steps | --set model.mtp_depth=0 train.seed=1338 | kaen-data-{d[len(OUT) + 11:]}: {d}" in txt
assert same(c["gpu0"]) == same(c["gpu1"]), (c["gpu0"], c["gpu1"])  # one recipe: only the data differs
assert "AR by step" not in txt and re.search(r"\ngpu1  \|   \d\.\d{4} \| -       \|", txt), txt
tab = txt.split("the comparison across tokenizers\n", 1)[1].splitlines()
assert tab[1].startswith("gpu0 (v2-d2)  |") and tab[1].endswith(f"| {V2D2}/tokenizer.json"), tab[1]
assert tab[2].startswith("gpu1 (v2-d3b) |") and tab[2].endswith(f"| {V2D3B}/tokenizer.json"), tab[2]
cols = [[float(x) for x in t.split("|")[1:6]] for t in tab[1:4]]
assert tab[3].startswith("gpu1 - gpu0   |") and all(abs(c2 - (c1 - c0)) < 2e-4 for c0, c1, c2 in zip(*cols)), tab[:4]
assert "text bytes: the same in every lane, source by source: one text" in txt, txt
ctl = re.search(r"\ncontrol gpu0: val_v2 (\d\.\d{4}) bits/byte vs 0.9245 \(.+\) \| 0.119 s/step vs ~0.126 \(-5.6%\) -> (.+)\n", txt)
assert ctl and ctl[2] == "CHECK: this session does not reproduce the earlier runs" and float(ctl[1]) == cols[0][4], txt
assert d25["data"] == {"gpu0": "v2-d2", "gpu1": "v2-d3b"} and sorted(d25["sources"]) == ["gpu0", "gpu1"], d25["data"]
assert d25["bench"] == {} and d25["inputs"] == {}, d25

print("\n================ DEV 2lane, round 26 (dense ~150M | MoE ~150M, its recipe, on kaen-data-v2) ================")
V1 = ["model.mtp_depth=0", "train.seed=1338"]
dense = ["model.d_model=1024", "model.n_layers=10", "model.n_heads=16", "model.n_kv_heads=4"]
moe = ["model.d_model=512", "model.n_layers=8", "model.n_heads=8", "model.n_kv_heads=2", "model.qk_norm=true",
       "model.moe_experts=8", "train.lr=4e-3", "train.min_lr=4e-4", "train.decay_frac=0.4", "train.batch_size=64",
       "train.max_steps=2250", "train.warmup_steps=50", "train.eval_every=750", "train.muon_expert_ns_steps=3"]
CMDS.clear()
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    d26 = phase("DEV", f'DATASETS = {{"v2": "{V2}"}}\nTOKENIZERS = {{"v2": "{TOK_A}"}}\nDEV_N = 4500\n'
                f'DEV_CFG = "configs/mtp_mini_kaggle_t4x2.yaml"\nV1 = {V1!r}\nDEV_GPU0_ARGS = V1 + {dense!r}\n'
                f'DEV_GPU1_ARGS = V1 + {moe!r}', base=False)  # round 26's Settings
print(buf.getvalue())
c, txt = dict(CMDS), buf.getvalue()
assert LANES[-2:] == [{"0": ["gpu0", "gpu0_sources"], "1": ["gpu1", "gpu1_sources"]}, {}], LANES[-2:]
assert all(d26["status"].values()) and len(c) == 4, (sorted(c), d26["status"])
for n, a, steps in (("gpu0", dense, 4500), ("gpu1", moe, 2250)):  # one dataset (DATA's), the lane's items last: they win
    assert last(c[n], "data.train_bin") == "data.train_bin=/x/train.bin" and c[n][-len(a) - 2:] == V1 + a, c[n]
    assert last(c[n], "train.max_steps") == f"train.max_steps={steps}" and TIMEOUTS[n] == 3 * 4500, (c[n], TIMEOUTS[n])
    assert c[f"{n}_sources"][3:7] == ["--sources", V2, "--tokenizer", TOK_A], c[f"{n}_sources"]
assert last(c["gpu0"], "train.decay_frac") == "train.decay_frac=0.2" and not any("batch_size" in x for x in c["gpu0"]), c["gpu0"]
assert re.search(r"\ngpu1  \|   \d\.\d{4} \| [+-]\d\.\d{4} \| +2250 \|", txt), txt  # "- AR": the final evals, equal tokens
assert "DEV 2lane gpu1: v1 2250 steps | --set " in txt and "\ncontrol " not in txt, txt
assert d26["bench"] == {} and d26["inputs"] == {}, d26

print("\n================ DEV 2lane, round 27 (AR | hierarchical NCM at 22M, on kaen-data-v2) ================")
recipe = ["model.qk_norm=true", "train.lr=4e-3", "train.min_lr=4e-4", "train.decay_frac=0.4"]
r27_0, r27_1 = recipe, recipe + ["model.value_residual=false", "model.ncm_chunk=4", "model.n_layers=8"]
CMDS.clear()
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    d27 = phase("DEV", f'DATASETS = {{"v2": "{V2}"}}\nTOKENIZERS = {{"v2": "{TOK_A}"}}\nDEV_N = 7161\n'
                f'DEV_CFG = "configs/mtp_mini_kaggle_t4x2.yaml"\nV1 = {V1!r}\nDEV_GPU0_ARGS = V1 + {r27_0!r}\n'
                f'DEV_GPU1_ARGS = V1 + {r27_1!r}', base=False)  # round 27's Settings
print(buf.getvalue())
c, txt = dict(CMDS), buf.getvalue()
assert LANES[-2:] == [{"0": ["gpu0", "gpu0_sources"], "1": ["gpu1", "gpu1_sources"]}, {}], LANES[-2:]  # both AR: no bench
assert all(d27["status"].values()) and len(c) == 4, (sorted(c), d27["status"])
for n, a in (("gpu0", r27_0), ("gpu1", r27_1)):
    assert last(c[n], "data.train_bin") == "data.train_bin=/x/train.bin" and c[n][-len(a) - 2:] == V1 + a, c[n]
    assert last(c[n], "train.max_steps") == "train.max_steps=7161" and TIMEOUTS[n] == 3 * 7161, (c[n], TIMEOUTS[n])
    assert c[f"{n}_sources"][3:7] == ["--sources", V2, "--tokenizer", TOK_A], c[f"{n}_sources"]
assert not any(x.startswith("model.ncm") for x in c["gpu0"]), c["gpu0"]  # gpu0: the AR trainer path
assert re.search(r"\ngpu1  \|   \d\.\d{4} \| [+-]\d\.\d{4} \| +7161 \|", txt), txt  # "- AR": the final evals, equal tokens
assert "DEV 2lane gpu1: v1 7161 steps | --set " in txt and "\ncontrol " not in txt, txt
assert d27["bench"] == {} and d27["inputs"] == {}, d27

print("\n================ DEV 2lane, round 28 (NCM chunk 2 | NCM chunk 4 + 4 decoder blocks, 22M) ================")
CMDS.clear()
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    d28 = phase("DEV", f'DATASETS = {{"v2": "{V2}"}}\nTOKENIZERS = {{"v2": "{TOK_A}"}}\nDEV_N = 7161\n'
                f'DEV_CFG = "configs/mtp_mini_kaggle_t4x2.yaml"\nV1 = {V1!r}\nRECIPE = {recipe!r}\n'
                'NCM = ["model.value_residual=false", "model.n_layers=8"]\nDEV_GPU0_ARGS = V1 + RECIPE + NCM + '
                '["model.ncm_chunk=2"]\nDEV_GPU1_ARGS = V1 + RECIPE + NCM + ["model.ncm_chunk=4", "model.ncm_dec=4"]',
                base=False)  # round 28's Settings
print(buf.getvalue())
c, txt = dict(CMDS), buf.getvalue()
assert LANES[-2:] == [{"0": ["gpu0", "gpu0_sources"], "1": ["gpu1", "gpu1_sources"]}, {}], LANES[-2:]  # NCM: no MTP bench
assert all(d28["status"].values()) and len(c) == 4, (sorted(c), d28["status"])
ncm = recipe + ["model.value_residual=false", "model.n_layers=8"]
for n, a in (("gpu0", ncm + ["model.ncm_chunk=2"]), ("gpu1", ncm + ["model.ncm_chunk=4", "model.ncm_dec=4"])):
    assert last(c[n], "data.train_bin") == "data.train_bin=/x/train.bin" and c[n][-len(a) - 2:] == V1 + a, c[n]
    assert last(c[n], "train.max_steps") == "train.max_steps=7161" and TIMEOUTS[n] == 3 * 7161, (c[n], TIMEOUTS[n])
    assert c[f"{n}_sources"][3:7] == ["--sources", V2, "--tokenizer", TOK_A], c[f"{n}_sources"]
assert re.search(r"\ngpu1  \|   \d\.\d{4} \| [+-]\d\.\d{4} \| +7161 \|", txt), txt  # gpu1 - gpu0 (both "AR" to the harness)
assert "DEV 2lane gpu0: v1 7161 steps | --set " in txt and "\ncontrol " not in txt, txt
assert d28["bench"] == {} and d28["inputs"] == {}, d28

print("\n================ DEV 2lane, round 29 (AR | NCM v2 at 22M; never run: skipped for round 30) ================")
CMDS.clear()
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    d29 = phase("DEV", f'DATASETS = {{"v2": "{V2}"}}\nTOKENIZERS = {{"v2": "{TOK_A}"}}\nDEV_N = 7161\n'
                f'DEV_CFG = "configs/mtp_mini_kaggle_t4x2.yaml"\nV1 = {V1!r}\nDEV_GPU0_ARGS = V1 + {recipe!r}\n'
                f'DEV_GPU1_ARGS = V1 + {recipe + ["model.ncm_chunk=4", "model.n_layers=1"]!r}\n'
                'DEV_NCM_DECODE = ("gpu0", "gpu1")', base=False)  # round 29's Settings
print(buf.getvalue())
c, txt = dict(CMDS), buf.getvalue()
assert LANES[-2:] == [{"0": ["gpu0", "gpu0_sources"], "1": ["gpu1", "gpu1_sources"]}, {"0": ["ncm_decode"]}], LANES[-2:]
assert all(d29["status"].values()) and len(c) == 5, (sorted(c), d29["status"])  # + the decode bench after both lanes
assert c["ncm_decode"][1:] == ["scripts/bench_ncm_decode.py", f"{OUT}/checkpoints/DEV/gpu0/ckpt.pt",
                               f"{OUT}/checkpoints/DEV/gpu1/ckpt.pt", "/x/val.bin", "20", "64", "192"], c["ncm_decode"]
assert "scripts/bench_ncm_decode.py, gpu0 vs gpu1 (batch 1, fp16, GPU0):" in txt, txt
for n, a in (("gpu0", recipe), ("gpu1", recipe + ["model.ncm_chunk=4", "model.n_layers=1"])):
    assert last(c[n], "data.train_bin") == "data.train_bin=/x/train.bin" and c[n][-len(a) - 2:] == V1 + a, c[n]
    assert last(c[n], "train.max_steps") == "train.max_steps=7161" and TIMEOUTS[n] == 3 * 7161, (c[n], TIMEOUTS[n])
    assert c[f"{n}_sources"][3:7] == ["--sources", V2, "--tokenizer", TOK_A], c[f"{n}_sources"]
assert not any(x.startswith("model.ncm") for x in c["gpu0"]), c["gpu0"]  # gpu0: the AR trainer path
assert re.search(r"\ngpu1  \|   \d\.\d{4} \| [+-]\d\.\d{4} \| +7161 \|", txt), txt  # "- AR": NCM - AR, equal tokens
assert "DEV 2lane gpu0: v1 7161 steps | --set " in txt and "\ncontrol " not in txt, txt
assert d29["bench"] == {} and d29["inputs"] == {}, d29

print("\n================ DEV 2lane, round 30 (MoE 500M, lr 4e-3 | 2e-3) ================")
CMDS.clear()
buf = io.StringIO()
MOE500 = ["model.mtp_depth=0", "train.seed=1338", "train.warmup_steps=40", "train.decay_frac=0.4", "train.eval_every=188"]
with contextlib.redirect_stdout(buf):
    d30 = phase("DEV", f'DATASETS = {{"v2": "{V2}"}}\nTOKENIZERS = {{"v2": "{TOK_A}"}}\nDEV_N = 563\nDEV_SEC_PER_STEP = 12\n'
                f'DEV_CFG = "configs/kaen_moe500m_t4x2.yaml"\nDEV_GPU0_ARGS = {MOE500!r}\n'
                f'DEV_GPU1_ARGS = {MOE500 + ["train.lr=2e-3", "train.min_lr=2e-4"]!r}', base=False)  # round 30's Settings
print(buf.getvalue())
c, txt = dict(CMDS), buf.getvalue()
assert LANES[-2:] == [{"0": ["gpu0", "gpu0_sources"], "1": ["gpu1", "gpu1_sources"]}, {}], LANES[-2:]  # no decode bench
assert all(d30["status"].values()) and len(c) == 4, (sorted(c), d30["status"])
for n in ("gpu0", "gpu1"):
    assert c[n][c[n].index("--config") + 1] == "configs/kaen_moe500m_t4x2.yaml", c[n]
    for item in ("train.max_steps=563", "train.save_every=0", "train.decay_frac=0.4", "train.warmup_steps=40",
                 "train.eval_every=188", "train.seed=1338", "model.mtp_depth=0"):  # the lane's items win over DEVSET's
        assert last(c[n], item.split("=")[0]) == item, (n, item, c[n])
    assert TIMEOUTS[n] == 12 * 563 and last(c[n], "data.train_bin") == "data.train_bin=/x/train.bin", (TIMEOUTS[n], c[n])
assert not any(x.startswith("train.lr=") for x in c["gpu0"]), c["gpu0"]  # gpu0: the config's lr 4e-3
assert last(c["gpu1"], "train.lr") == "train.lr=2e-3" and last(c["gpu1"], "train.min_lr") == "train.min_lr=2e-4", c["gpu1"]
assert re.search(r"\ngpu1  \|   \d\.\d{4} \| [+-]\d\.\d{4} \| +563 \|", txt), txt  # gpu1 - gpu0, equal tokens
assert d30["bench"] == {} and d30["inputs"] == {}, d30

print("\n================ DEV ddp, the Settings defaults (round 31: MoE 500M main run, session 1) ================")
CMDS.clear()
buf = io.StringIO()
r31 = f'DATASETS = {{"v2": "{V2}"}}\nTOKENIZERS = {{"v2": "{TOK_A}"}}\nRESUME_FROM = "{OUT}/input31"\n'
t0 = time.time()
with contextlib.redirect_stdout(buf):
    d31 = phase("DEV", r31, base=None)  # the Settings as they are; no input to resume yet
print(buf.getvalue())
c, txt, ck31 = dict(CMDS), buf.getvalue(), f"{OUT}/checkpoints/DEV/ddp/ckpt.pt"
assert list(c) == ["ddp"] and LANES[-1] == {"0,1": ["ddp"]} and all(d31["status"].values()), (sorted(c), LANES[-1:])
cmd = c["ddp"]
S: dict = {}
exec(settings, S)  # this notebook's Settings: round 31's (kaen_mtp_kaggle.ipynb) or round 33's (kaen_moe1b_kaggle.ipynb)
assert "torch.distributed.run" in cmd and cmd[cmd.index("--config") + 1] == S["DEV_CFG"], cmd
rows = {"configs/kaen_moe500m_t4x2.yaml": ("16", None), "configs/kaen_moe1b_t4x2.yaml": ("8", "16")}[S["DEV_CFG"]]
for item in ("train.max_steps=37300", f"train.batch_size={rows[0]}", "train.save_every=500", "train.eval_every=2500",
             "train.warmup_steps=500", "train.decay_frac=0.4", "train.seed=1338", "model.mtp_depth=0",
             *([f"train.grad_accum={rows[1]}"] if rows[1] else [])):
    assert last(cmd, item.split("=")[0]) == item, (item, cmd)  # MAIN's items win over DEVSET's
assert not any(x.startswith("train.lr=") for x in cmd), cmd  # the config's lr 4e-3
assert rows[1] or not any(x.startswith("train.grad_accum=") for x in cmd), cmd  # 500M: the config's accum 8
stop = float(cmd[cmd.index("--stop-at") + 1])
assert abs(stop - (t0 + 10 * 3600)) < 60 and abs(TIMEOUTS["ddp"] - (10 * 3600 + 1800)) < 60, (stop, TIMEOUTS["ddp"])
assert "ddp stopped at step 9320 of 37300 (--stop-at)" in txt and re.search(r"\nddp   \|   \d\.\d{4} \| -       \|  9320 \|", txt), txt
assert isinstance(json.load(open(ck31)), dict) and json.load(open(ck31))["step"] == 9320  # full state kept for --resume

print("\n================ DEV ddp, round 31 session 2: RESUME_FROM finds session 1's output ================")
IN31 = f"{OUT}/input31/kaen-r31-s1/checkpoints/DEV/ddp"
shutil.copytree(os.path.dirname(ck31), IN31)  # session 1's output, saved as a dataset and added as an input
shutil.rmtree(f"{OUT}/checkpoints/DEV/ddp")  # a new session starts with an empty /kaggle/working
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    phase("DEV", r31, base=None)
print(buf.getvalue())
assert f"resume: {IN31} -> {OUT}/checkpoints/DEV/ddp" in buf.getvalue().replace("\\", "/"), buf.getvalue()
os.makedirs(f"{OUT}/input31/kaen-r31-s2/checkpoints/DEV/ddp")  # two sessions' outputs added: which one is unclear
open(f"{OUT}/input31/kaen-r31-s2/checkpoints/DEV/ddp/ckpt.pt", "w").write("{}")
try:
    phase("DEV", r31, base=None)
    raise SystemExit("expected an AssertionError")
except AssertionError as e:
    assert "more than one input holds the same run" in str(e), e

print("\nDRY RUN OK")
