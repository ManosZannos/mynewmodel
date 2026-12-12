#!/usr/bin/env python3
"""
time_inference.py — χρόνος πρόβλεψης ανά παράθυρο για το paper (κόστος): M0, τελικό Φ3 (m_habit+land), phase5_agree.
Μόνο val (κανένα test), seed 0, αρχιτεκτονική από τα checkpoints.

  μέτρηση   phase3.predict σε batch B (1 και 1024) από τα πρώτα --n παράθυρα κύριας μετρικής του val· --warmup
            περάσματα χωρίς μέτρηση, μετά διάμεσος --reps περασμάτων (με συγχρονισμό στη GPU)· ms ανά παράθυρο = χρόνος / B
  agree     και ο χρόνος σύνθεσης του context μνήμης (phase5_agree.memory_context: γείτονες από το έτοιμο ευρετήριο του
            stageF, παρελθόν τους) για τα --n παράθυρα, μία φορά, CPU· η αναζήτηση γειτόνων μετρήθηκε ήδη (phase5_final --knn)

    python time_inference.py            # → reports/timing/time_inference.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

VERSION = "time-inference-v0.1"
S = "socal_2025-03_b19c45d7"


def bench(f, reps=20, warmup=3, clock=time.perf_counter, sync=lambda: None):
    """Median wall-clock seconds of f() over reps calls, after warmup calls; sync() after each call (GPU)."""
    for _ in range(warmup):
        f()
        sync()
    ts = []
    for _ in range(reps):
        t = clock()
        f()
        sync()
        ts.append(clock() - t)
    return float(np.median(ts))


def head(p, n):
    """The first n windows of a phase3.prepare dict."""
    return {k: v[:n] for k, v in p.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", default=f"dataset/{S}")
    ap.add_argument("--m0", default=f"reports/phase3_rtx/m0_{S}_{S}_vessel_val_s0.pt")
    ap.add_argument("--final", default=f"reports/phase3_rtx/m_habit+land_{S}_{S}_vessel_val_s0.pt")
    ap.add_argument("--agree", default=f"reports/phase5_agree/m5a_{S}_{S}_vessel_val_s0.pt")
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--batches", type=int, nargs="*", default=[1, 1024])
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--out_dir", default="reports/timing")
    a = ap.parse_args(argv)
    import torch
    import baselines as BL
    import loader as LD
    import phase3 as P3
    import phase5_agree as A
    import phase5_ceiling as C

    b = Path(a.build)
    ev = LD.load_split(str(b), "vessel", "val", x=LD.load_rows(str(b), BL.shore_dir_of(str(b))))
    keep = np.zeros(len(ev["meta"]), bool)
    keep[np.flatnonzero(ev["meta"]["headline"].to_numpy() == 1)[:a.n]] = True
    ev = C.subset(ev, keep)
    ids = ev["meta"]["window_id"].to_numpy()
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    res = {"version": VERSION, "build": str(b), "n": int(len(ids)), "batches": a.batches, "reps": a.reps,
           "warmup": a.warmup, "torch_threads": torch.get_num_threads(),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "models": {}}

    t = time.perf_counter()
    pv = P3.prepare(ev)
    ck_a = torch.load(a.agree, map_location="cpu")
    pv["c"] = A.memory_context(str(b), ev, pv, ck_a["arch"]["memory_dir"])
    res["agree_context_ms_per_window"] = round((time.perf_counter() - t) * 1000 / len(ids), 4)

    for dev in devices:
        sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
        built = {}
        for name in ("m0", "final"):
            model, ck = P3.load_checkpoint(getattr(a, name), dev)
            arch = ck["arch"]
            c = P3.load_field(b / (arch.get("field_dir") or "stageD") / "field.parquet", ids, arch["channels"]) \
                if arch["channels"] else None
            built[name] = (model, P3.prepare(ev, not arch["no_rotate"], c), not arch["no_cv"],
                           sum(q.numel() for q in model.parameters()))
        model = A.make_model(ck_a["arch"]).to(dev)
        model.load_state_dict(ck_a["state"])
        model.set_bank(np.load(b / ck_a["arch"]["memory_dir"] / "bank.npz"))
        built["agree"] = (model, pv, True, ck_a["n_params"])
        for name, (model, p, use_cv, n_params) in built.items():
            f = P3.net_fn(model, dev)
            r = res["models"].setdefault(name, {"n_params": int(n_params)})
            for B in a.batches:
                pb = head(p, B)
                s = bench(lambda: P3.predict(f, pb, use_cv), a.reps, a.warmup, sync=sync)
                r[f"{dev}_b{B}_ms_per_window"] = round(s * 1000 / B, 4)
            print(f"  {name:<6} {dev:<4} " + " | ".join(f"B={B}: {r[f'{dev}_b{B}_ms_per_window']} ms/παράθυρο"
                                                     for B in a.batches))
    print(f"  agree: σύνθεση context {res['agree_context_ms_per_window']} ms/παράθυρο (CPU, μία φορά)")
    try:
        res["commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        res["commit"] = None
    res["versions"] = {"python": sys.version.split()[0], "numpy": np.__version__, "torch": torch.__version__}
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "time_inference.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[time_inference] → {out / 'time_inference.json'}")
    return res


if __name__ == "__main__":
    main()
