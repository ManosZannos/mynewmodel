#!/usr/bin/env python3
"""
stageF_memory.py — στάδιο Ζ: ευρετήριο μνήμης ιστορικών τροχιών ανά build (spec §12.13). CPU, μετά το στάδιο Δ.

  μνήμη   παράθυρα του train (manifest) του --memory_build, χωρίς τα πλοία του early stopping (_hash01 < 0.1)
  query   όλα τα παράθυρα του manifest του build (κάθε split)
  γείτονες  phase5_ceiling.neighbours: ≤ 250 m, |Δπορεία| ≤ 22.5°, λόγος ταχύτητας ≤ 1.5, ποτέ το ίδιο πλοίο,
            μόνο παράθυρα που τελείωσαν ≥ --gap_h ώρες πριν από το t0 του query, έως k = 16 κατά σειρά βαθμού

Έξοδος <build>/<out_name>/:
  bank.npz    window_id, mmsi, t_end, speed (m/min), body (m, PRED, 2): το μέλλον στο πλαίσιο της πορείας του
  index.npz   ανά query (ταξινομημένα κατά window_id): window_id, mmsi, t0, speed, th, nb (n, k) δείκτες στο bank
              (−1: κενό), d (m), dc (μοίρες), lr (ln λόγου ταχύτητας μνήμης/query)
  stageF_meta.json   έκδοση, ρυθμίσεις, funnel, commit

    python stageF_memory.py dataset/socal_2025-03_b19c45d7
    python stageF_memory.py dataset/houston_2025-03_7bfeb419          # μνήμη της ίδιας περιοχής (αλλαγή μνήμης)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import baselines as BL
import loader as LD
import phase5_ceiling as C

VERSION = "stageF-v0.1"


def pair_features(q, m, qi, mj):
    d = np.linalg.norm(m["xy"][mj] - q["xy"][qi], axis=1)
    dc = np.degrees(np.abs((m["th"][mj] - q["th"][qi] + np.pi) % (2 * np.pi) - np.pi))
    return d, dc, np.log(m["speed"][mj] / q["speed"][qi])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("build_dir")
    ap.add_argument("--memory_build", default=None, help="build της μνήμης (προεπιλογή: το ίδιο)")
    ap.add_argument("--manifest", default="vessel")
    ap.add_argument("--gap_h", type=float, default=24.0, help="η μνήμη τελείωσε ≥ τόσες ώρες πριν από το t0")
    ap.add_argument("--out_name", default="stageF")
    a = ap.parse_args(argv)
    t_start = time.time()
    build, mb = a.build_dir, a.memory_build or a.build_dir
    cfg = {**C.CFG, "gap_h": a.gap_h, "manifest": a.manifest, "memory_build": mb}
    print(f"[stageF] {build} | μνήμη: {mb} | gap {a.gap_h:g} h")

    x = LD.load_rows(build, BL.shore_dir_of(build))
    xm = BL.train_rows(mb, build, x)
    wt = C.split_windows(mb, a.manifest, "train")
    keep = BL._hash01(wt["mmsi"].to_numpy()) >= 0.1
    wm = wt[keep].reset_index(drop=True)
    m = C.states(xm, wm)
    sb = Path(build) / "stageB"
    t = LD._read_tab(sb / f"targets_{a.manifest}.parquet")[["window_id"]]
    wq = t.merge(LD._read_tab(sb / "windows.parquet"), on="window_id", how="left", validate="one_to_one")
    wq = wq.sort_values("window_id").reset_index(drop=True)
    q = C.states(x, wq, m["ref_lat"])
    qi, mj = C.neighbours(q, m, gap_min=a.gap_h * 60)

    n, k = len(wq), C.CFG["k"]
    slot = np.arange(len(qi)) - np.searchsorted(qi, qi, "left")     # neighbours() returns qi sorted, best first
    nb = np.full((n, k), -1, np.int32)
    feats = {c: np.zeros((n, k), np.float32) for c in ("d", "dc", "lr")}
    nb[qi, slot] = mj
    for c, v in zip(("d", "dc", "lr"), pair_features(q, m, qi, mj)):
        feats[c][qi, slot] = v
    with_nb = int((nb[:, 0] >= 0).sum())

    out = Path(build) / a.out_name
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "bank.npz", window_id=wm["window_id"].to_numpy(), mmsi=m["mmsi"], t_end=m["t_end"],
             speed=m["speed"].astype(np.float32), body=m["body"].astype(np.float32))
    np.savez(out / "index.npz", window_id=wq["window_id"].to_numpy(), mmsi=q["mmsi"], t0=q["t0"],
             speed=q["speed"].astype(np.float32), th=q["th"].astype(np.float32), nb=nb, **feats)
    funnel = {"train_windows": int(len(wt)), "memory": int(len(wm)), "dropped_early_stop": int((~keep).sum()),
              "queries": n, "with_neighbour": with_nb, "without_neighbour": n - with_nb,
              "pairs": int(len(qi)), "memory_vessels": int(wm["mmsi"].nunique())}
    assert funnel["train_windows"] == funnel["memory"] + funnel["dropped_early_stop"]
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        commit = None
    meta = {"version": VERSION, "config": cfg, "funnel": funnel, "commit": commit, "seconds": round(time.time() - t_start, 1),
            "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
                         "loader": LD.LOADER_VERSION, "phase5_ceiling": C.VERSION}}
    (out / "stageF_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"  μνήμη: {funnel['train_windows']:,} train = {funnel['memory']:,} + {funnel['dropped_early_stop']:,} "
          f"(early stopping) | {funnel['memory_vessels']:,} πλοία")
    print(f"  query: {n:,} = {with_nb:,} με γείτονα ({with_nb / max(n, 1):.1%}) + {n - with_nb:,} χωρίς | "
          f"ζεύγη {funnel['pairs']:,}")
    print(f"[stageF] → {out} | {meta['seconds']:.0f} s")
    return meta


if __name__ == "__main__":
    main()
