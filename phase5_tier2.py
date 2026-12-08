#!/usr/bin/env python3
"""
phase5_tier2.py — Φάση 5: ταβάνι δεύτερης βαθμίδας ανάκτησης, χωρίς εκπαίδευση (spec §12.19).

Για τα παράθυρα χωρίς γείτονα με τα όρια του §12.11 (250 m, 22.5°, λόγος 1.5, G = 24 h), ανάκτηση με χαλαρότερα
όρια (TIER2: 1 km, 30°, λόγος 1.5, ίδιο G και k), με το phase5_ceiling.neighbours. Η κατάταξη των υποψηφίων
χρησιμοποιεί το score του phase5_ceiling (κανονικοποίηση της πρώτης βαθμίδας).

  νέα κάλυψη  παράθυρα χωρίς γείτονα πρώτης βαθμίδας που βρίσκουν γείτονα δεύτερης
  knn2_mean   μέσος των μελλόντων τους· knn2_best = oracle (το καλύτερο FDE ανάμεσά τους)
  αναφορά     το ceiling parquet του βήματος 2 (reports/phase5, G = 24 h): n_nb πρώτης βαθμίδας, fde_final
  κριτήρια    T1: νέα κάλυψη ≥ 25% των ακάλυπτων· T2: στα νέα καλυμμένα hard, knn2_best ≤ 0.8 × τελικό·
              --gate: και τα δύο σε ≥ 3 από τις 4 περιοχές

Μόνο val. Έξοδος: tier2_<build>.json και .parquet (ανά παράθυρο).

    python phase5_tier2.py --build dataset/socal_2025-03_b19c45d7
    python phase5_tier2.py --gate "reports/phase5_tier2/tier2_*.json"
"""
from __future__ import annotations

import argparse
import glob
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import baselines as BL
import loader as LD
import phase5_ceiling as C

VERSION = "phase5-tier2-v0.1"
TIER2 = {**C.CFG, "radius_m": 1000.0, "course_deg": 30.0, "speed_ratio": 1.5, "k": 16}    # spec §12.19, fixed
GAP_H = 24.0
MIN_NEW = 0.25                      # T1: share of the first-tier uncovered windows
BEST_RATIO = C.CFG["best_ratio"]    # T2: 0.8, as §12.11


def tier2(build, manifest="vessel", split="val"):
    """Per headline window of the split: second-tier neighbour count, knn2_mean FDE (CV without neighbour) and
    knn2_best FDE (NaN without neighbour). Memory as in phase5_ceiling: train, without early-stopping vessels."""
    x = LD.load_rows(build, BL.shore_dir_of(build))
    wm = C.split_windows(build, manifest, "train")
    wm = wm[BL._hash01(wm["mmsi"].to_numpy()) >= 0.1].reset_index(drop=True)
    wq = C.split_windows(build, manifest, split)
    wq = wq[wq["headline"] == 1].reset_index(drop=True)
    m = C.states(BL.train_rows(build, build, x), wm)
    q = C.states(x, wq, m["ref_lat"])
    qi, mj = C.neighbours(q, m, cfg=TIER2, gap_min=GAP_H * 60)
    pred, best = C.knn_predict(q, m, qi, mj, q["cv"])
    return pd.DataFrame({"window_id": wq["window_id"].to_numpy(), "n_nb2": np.bincount(qi, minlength=len(wq)),
                         "fde_knn2_mean": BL.errors(pred, q["fut"])[1], "fde_knn2_best": best})


def judge_region(df):
    """T1, T2 and the per-tier numbers on the newly covered windows (df: reference + tier2 columns)."""
    unc = df["n_nb"].to_numpy() == 0
    new = unc & (df["n_nb2"].to_numpy() > 0)
    tiers = df["tier_cv"].astype(str).to_numpy()
    hard = new & (tiers == "hard")
    by = {}
    for t in ["all"] + sorted(set(tiers)):
        g = new & ((tiers == t) if t != "all" else True)
        by[t] = {"n": int(g.sum()), "final": round(float(df.loc[g, "fde_final"].mean()), 1) if g.any() else None,
                 "knn2_mean": round(float(df.loc[g, "fde_knn2_mean"].mean()), 1) if g.any() else None,
                 "knn2_best": round(float(df.loc[g, "fde_knn2_best"].mean()), 1) if g.any() else None}
    share = float(new.sum() / max(unc.sum(), 1))
    best = float(df.loc[hard, "fde_knn2_best"].mean()) if hard.any() else np.inf
    fin = float(df.loc[hard, "fde_final"].mean()) if hard.any() else np.nan
    return {"n": int(len(df)), "uncovered": round(float(unc.mean()), 4), "new_of_uncovered": round(share, 4),
            "new_of_all": round(float(new.mean()), 4), "by_tier_new": by,
            "T1": bool(share >= MIN_NEW), "T2": bool(best <= BEST_RATIO * fin),
            "hard_new": {"knn2_best": round(best, 1), "final": round(fin, 1)}}


def gate(files):
    rs = [json.loads(Path(f).read_text(encoding="utf-8"))["criteria"] for f in files]
    ok = sum(r["T1"] and r["T2"] for r in rs)
    return {"regions_ok": int(ok), "of": len(rs), "pass": ok >= 3}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", default=None)
    ap.add_argument("--manifest", default="vessel")
    ap.add_argument("--split", default="val")
    ap.add_argument("--ref_dir", default="reports/phase5", help="ceiling_<build>_vessel_val_gap24h.parquet (fde_final)")
    ap.add_argument("--out_dir", default="reports/phase5_tier2")
    ap.add_argument("--gate", default=None, help="glob των JSON: ετυμηγορία")
    a = ap.parse_args(argv)
    if a.gate:
        g = gate(sorted(glob.glob(a.gate)))
        print(f"TIER2 πύλη: {g['regions_ok']}/{g['of']} περιοχές → {'ΠΕΡΝΑ' if g['pass'] else 'ΔΕΝ ΠΕΡΝΑ'}")
        return g
    if not a.build:
        sys.exit("--build ή --gate")
    if a.split != "val" or Path(a.build).name.startswith("sf_"):
        sys.exit("μόνο val, κανένα sf: το test αξιολογείται μία φορά, στο βήμα 6")
    name = Path(a.build).name
    ref = pd.read_parquet(Path(a.ref_dir) / f"ceiling_{name}_{a.manifest}_{a.split}_gap24h.parquet")
    t2 = tier2(a.build, a.manifest, a.split)
    df = ref[["window_id", "mmsi", "tier_cv", "n_nb", "fde_final"]].merge(t2, on="window_id", how="inner", validate="one_to_one")
    if len(df) != len(ref):
        raise AssertionError(f"{name}: {len(ref) - len(df)} παράθυρα αναφοράς χωρίς δεύτερη βαθμίδα")
    crit = judge_region(df)
    res = {"version": VERSION, "tier2": TIER2, "gap_h": GAP_H, "build": a.build, "args": vars(a), "criteria": crit}
    try:
        res["commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        res["commit"] = None
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / f"tier2_{name}.parquet", index=False)
    (out / f"tier2_{name}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    c = crit
    print(f"TIER2 {name}: ακάλυπτα {c['uncovered']:.1%} | νέα κάλυψη {c['new_of_uncovered']:.1%} των ακάλυπτων "
          f"({c['new_of_all']:.1%} όλων) | hard νέα: knn2_best {c['hard_new']['knn2_best']} / τελικό "
          f"{c['hard_new']['final']} | T1 {c['T1']} T2 {c['T2']}")
    for t, v in c["by_tier_new"].items():
        print(f"TIER2 {name}   νέα {t:<7} n={v['n']:>7,} | τελικό {v['final']} | knn2_mean {v['knn2_mean']} | knn2_best {v['knn2_best']}")
    return res


if __name__ == "__main__":
    main()
