#!/usr/bin/env python3
"""
phase5_finetune.py — Φάση 5, βήμα 4 (spec §12.14): M0 του phase3.py με τα δεδομένα N ημερών της νέας περιοχής.

  δεδομένα   τα παράθυρα του train της περιοχής που βρίσκονται ολόκληρα στις --days μέρες πριν από το --cutoff
             (τα ίδια με τη μνήμη του stageF_memory.py --cutoff --memory_days)· early stopping στα πλοία του 10%
  --init     checkpoint M0 του phase3.py (του SoCal): fine-tuning, lr 1e-4· χωρίς --init: από την αρχή, lr 1e-3
  αξιολόγηση  val της περιοχής, μόνο παράθυρα με t0 από το --cutoff και μετά

Πρωτόκολλο εκπαίδευσης: phase3.train. Η αρχιτεκτονική έρχεται από το --init (ή είναι η προεπιλογή του M0).

    python phase5_finetune.py --build dataset/houston_2025-03_7bfeb419 --cutoff 2025-03-25 --days 7 \
        --init reports/phase3_rtx/m0_socal_2025-03_b19c45d7_socal_2025-03_b19c45d7_vessel_val_s0.pt
    python phase5_finetune.py --build dataset/houston_2025-03_7bfeb419 --cutoff 2025-03-25 --days 7 --seed 0
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import baselines as BL
import loader as LD
import phase3 as P3
import phase5_ceiling as C

VERSION = "phase5-finetune-v0.1"
LR = {"finetune": 1e-4, "scratch": 1e-3}          # fixed in advance (spec §12.14), not tuned
M0_ARCH = {"encoder": "tcn", "hidden": 128, "no_cv": False, "no_rotate": False, "channels": [],
           "shuffle_train": False, "loss": "huber", "field_dir": "stageD", "n_ctx": 0}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", required=True)
    ap.add_argument("--manifest", default="vessel")
    ap.add_argument("--cutoff", required=True, help="ημερομηνία (UTC): εκπαίδευση πριν, αξιολόγηση από αυτήν και μετά")
    ap.add_argument("--days", type=float, required=True)
    ap.add_argument("--init", default=None, help="checkpoint M0 του phase3.py: fine-tuning (αλλιώς από την αρχή)")
    ap.add_argument("--lr", type=float, default=None, help="προεπιλογή: 1e-4 με --init, 1e-3 χωρίς (§12.14)")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--lr_patience", type=int, default=3)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=None, help="προεπιλογή: το seed του --init, αλλιώς 0")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out_dir", default="reports/phase5_ft")
    a = ap.parse_args(argv)
    if Path(a.build).name.startswith("sf_"):
        sys.exit("sf: καθαρό test, καμία εκπαίδευση πάνω του")
    import torch
    dev = BL.device_info(torch)
    device = dev["device"]
    mode = "finetune" if a.init else "scratch"
    if a.init:
        model, ck = P3.load_checkpoint(a.init, device)
        arch = ck["arch"]
        if arch["channels"]:
            sys.exit("--init: μόνο M0 (χωρίς κανάλια)")
        if a.seed is None:
            a.seed = int(ck["args"]["seed"])
    else:
        arch = dict(M0_ARCH)
        a.seed = 0 if a.seed is None else a.seed
        model = P3.make_net(arch).to(device)
    a.lr = LR[mode] if a.lr is None else a.lr
    a.no_cv, a.loss = arch["no_cv"], arch.get("loss", "huber")             # phase3.train reads these
    reg = Path(a.build).name
    tag = a.tag or f"{'ft' if a.init else 'sc'}_{reg}_c{pd.Timestamp(a.cutoff):%Y%m%d}_n{a.days:g}_s{a.seed}"
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(f"[phase5_ft] {tag} | {mode}, lr {a.lr:g} | συσκευή: {device}")

    x = LD.load_rows(a.build, BL.shore_dir_of(a.build))
    cut = C.minutes(a.cutoff)
    tr = LD.load_split(a.build, a.manifest, "train", x=x)
    ts = C.window_t0(a.build, tr["meta"]["window_id"].to_numpy()) - (LD.OBS - 1)
    in_range = (ts >= cut - a.days * 1440) & (ts + LD.OBS + LD.PRED - 1 < cut)
    tr = C.subset(tr, in_range)
    esm = BL._hash01(tr["meta"]["mmsi"].to_numpy()) < 0.1
    if esm.all() or not esm.any():
        sys.exit("το διάστημα δεν χωρίζεται σε εκπαίδευση και early stopping (κανένα ή όλα τα πλοία στο 10%)")
    p = P3.prepare(tr, not arch["no_rotate"])
    tr_p, es_p = ({k: v[m] for k, v in p.items()} for m in (~esm, esm))
    print(f"  εκπαίδευση: {len(tr_p['x']):,} παράθυρα ({in_range.sum():,} στο διάστημα, "
          f"{(~in_range).sum():,} εκτός) | early stopping: {len(es_p['x']):,}")
    model, info = P3.train(model, tr_p, es_p, a, device)

    ev = LD.load_split(a.build, a.manifest, "val", x=x)
    ev = C.subset(ev, C.window_t0(a.build, ev["meta"]["window_id"].to_numpy()) >= cut)
    pred = P3.predict(P3.net_fn(model, device), P3.prepare(ev, not arch["no_rotate"]), not arch["no_cv"])
    ade, fde = BL.errors(pred, ev["fut"])
    res = {"tag": tag, "mode": mode, "versions": {"phase5_finetune": VERSION, "phase3": P3.PHASE3_VERSION,
                                                  "phase5_ceiling": C.VERSION, "loader": LD.LOADER_VERSION,
                                                  "baselines": BL.BASELINES_VERSION, "python": sys.version.split()[0],
                                                  "numpy": np.__version__, "pandas": pd.__version__,
                                                  "torch": torch.__version__},
           "args": vars(a), "arch": arch, "device": dev, "eval": {"build": a.build, "split": "val", "from": a.cutoff},
           "train": {**info, "n_train": int(len(tr_p["x"])), "n_early_stop": int(len(es_p["x"])),
                     "n_out_of_range": int((~in_range).sum())},
           "metrics": BL.metrics(ade, fde, ev["meta"])}
    try:
        res["commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        res["commit"] = None
    res["model_path"] = str(out / f"{tag}.pt")
    res["n_params"] = P3.save_checkpoint(res["model_path"], model, arch, res["args"])
    meta = ev["meta"]
    pd.DataFrame({"window_id": meta["window_id"].to_numpy(), "mmsi": meta["mmsi"].to_numpy(),
                  "tier_cv": meta["tier_cv"].to_numpy(), "headline": meta["headline"].to_numpy(),
                  "fde": fde, "ade": ade}).to_parquet(out / f"{tag}_windows.parquet", index=False)
    BL.print_metrics(tag, res["metrics"])
    (out / f"{tag}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"[phase5_ft] → {out / (tag + '.json')}")
    return res


if __name__ == "__main__":
    main()
