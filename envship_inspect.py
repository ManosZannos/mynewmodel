#!/usr/bin/env python3
"""
envship_inspect.py — Φάση 5, βήμα 5α: επιθεώρηση των δεδομένων Track A του EnvShip, χωρίς μοντέλο (spec §12.16).

Για κάθε πηγή (<root>/<source>/{train,val,test}/part-000.csv.gz, από το Hugging Face):
  στήλες και πλήθη      ανά split· αν υπάρχουν απόλυτες συντεταγμένες (στήλες με lat/lon)
  γεωμετρία             30 + 30 σημεία· αρχή = τελευταίο σημείο του παρελθόντος· βήμα 20 s (μήκος βήματος / SOG)·
                        άξονες ανατολή/βορράς χωρίς περιστροφή (κατεύθυνση μετατόπισης έναντι COG)· pred_end − hist_end
  split                 επικάλυψη MMSI ανάμεσα στα splits· συμφωνία με MD5(MMSI) mod 10 (stable_split_from_mmsi)
  επικάλυψη με εμάς     (--builds) κοινά MMSI με κάθε build μας και πόσα παράθυρά τους πέφτουν μέσα στο χρονικό
                        διάστημα που το ίδιο πλοίο έχει στο build μας (ανά split μας)
  baselines             Dead Reckoning (smooth 3) και CV (window 5) όπως στο eval/baselines του EnvShip, ADE/FDE
                        όπως το eval/metrics.py τους (μέσος των 30 σημείων· τελευταίο σημείο). Δεν είναι μοντέλο μας:
                        έλεγχος ότι διαβάζουμε σωστά τα δεδομένα (paper: DR 91.6 DMA, 106.5 NOAA, ADE m).

    python envship_inspect.py --root data/envship --sources noaa dma \
        --builds dataset/socal_2025-03_b19c45d7 dataset/houston_2025-03_7bfeb419 dataset/nynj_2025-03_e1f297e0 \
                 dataset/miss_2025-03_84fad9f6
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import loader as LD

VERSION = "envship-inspect-v0.1"
DT_S = 20.0
KN = 0.514444
SPLITS = ("train", "val", "test")
ARR = ("hist_x_json", "hist_y_json", "fut_x_json", "fut_y_json", "hist_sog_json")


def stable_split(mmsi):
    """EnvShip build/pipeline_utils.stable_split_from_mmsi."""
    b = int(hashlib.md5(str(int(mmsi)).encode("utf-8")).hexdigest(), 16) % 10
    return "val" if b == 0 else "test" if b == 1 else "train"


def read_split(path):
    """One split: the table and the arrays hist (n, T, 2), fut (n, T, 2), sog (n, T) knots."""
    t = pd.read_csv(path)
    a = {c: np.array([json.loads(v) for v in t[c]], dtype=np.float64) for c in ARR}
    return t, {"hist": np.stack([a["hist_x_json"], a["hist_y_json"]], -1),
               "fut": np.stack([a["fut_x_json"], a["fut_y_json"]], -1), "sog": a["hist_sog_json"]}


def dead_reckoning(hist, sog, w=3, steps=30):
    """EnvShip eval/baselines/dead_reckoning.DeadReckoning: velocity direction from np.gradient of the positions,
    SOG (knots) and direction averaged over the last w points, from the last position."""
    v = np.gradient(hist, DT_S, axis=1)
    sp = np.linalg.norm(v, axis=-1).clip(min=1e-6)
    s, c = (v[..., 0] / sp)[:, -w:].mean(1), (v[..., 1] / sp)[:, -w:].mean(1)
    n = np.sqrt(s ** 2 + c ** 2).clip(min=1e-6)
    vel = (sog[:, -w:].mean(1) * KN)[:, None] * np.stack([s / n, c / n], -1)
    t = np.arange(1, steps + 1) * DT_S
    return hist[:, -1:, :] + vel[:, None, :] * t[None, :, None]


def constant_velocity(hist, w=5, steps=30):
    """EnvShip eval/baselines/constant_velocity.ConstantVelocity."""
    v = (hist[:, -1] - hist[:, -1 - w]) / (w * DT_S)
    t = np.arange(1, steps + 1) * DT_S
    return hist[:, -1:, :] + v[:, None, :] * t[None, :, None]


def ade_fde(pred, gt):
    """EnvShip eval/metrics: ADE = mean over all points of all samples, FDE = mean of the last point."""
    e = np.linalg.norm(pred - gt, axis=-1)
    return round(float(e.mean()), 2), round(float(e[:, -1].mean()), 2)


def geometry(t, a):
    """Checks of the frame and the time step."""
    h = a["hist"]
    step = np.linalg.norm(np.diff(h, axis=1), axis=-1).mean(1)
    sog_m = a["sog"][:, 1:].mean(1) * KN * DT_S
    mv = a["sog"][:, -3:].mean(1) > 2.0
    d = h[:, -1] - h[:, -4]
    out = {"T_hist": int(h.shape[1]), "T_fut": int(a["fut"].shape[1]),
           "anchor_max_abs_m": round(float(np.abs(h[:, -1]).max()), 3),
           "step_over_sog_median": round(float(np.median(step[mv] / sog_m[mv])), 3) if mv.any() else None}
    if {"hist_cog_sin_json", "hist_cog_cos_json"} <= set(t.columns) and mv.any():
        cs = np.array([json.loads(v)[-1] for v in t["hist_cog_sin_json"]])
        cc = np.array([json.loads(v)[-1] for v in t["hist_cog_cos_json"]])
        bear = np.degrees(np.arctan2(d[:, 0], d[:, 1]))
        cog = np.degrees(np.arctan2(cs, cc))
        out["bearing_vs_cog_median_deg"] = round(float(np.median(np.abs((bear - cog + 180) % 360 - 180)[mv])), 2)
    if {"hist_end_ts", "pred_end_ts"} <= set(t.columns):
        dt = (pd.to_datetime(t["pred_end_ts"], utc=True) - pd.to_datetime(t["hist_end_ts"], utc=True)).dt.total_seconds()
        out["pred_minus_hist_end_s"] = {str(int(k)): int(v) for k, v in dt.value_counts().head(3).items()}
    return out


def our_vessels(build):
    """Per vessel of one of our builds: split and time span (minutes since 1970) of its windows."""
    sb = Path(build) / "stageB"
    t = LD._read_tab(sb / "targets_vessel.parquet")[["window_id", "split"]]
    w = LD._read_tab(sb / "windows.parquet")[["window_id", "mmsi", "t_start"]]
    m = t.merge(w, on="window_id", how="left", validate="one_to_one")
    g = m.groupby("mmsi").agg(split=("split", "first"), t0=("t_start", "min"), t1=("t_start", "max"))
    g["t1"] = g["t1"] + LD.OBS + LD.PRED - 1
    return g


def overlap(es, ours):
    """es: EnvShip rows (mmsi, hist_end_ts, split); ours: our_vessels(). Common vessels and EnvShip windows whose
    hist_end falls inside the same vessel's span in our build, by EnvShip split and our split."""
    tmin = (pd.to_datetime(es["hist_end_ts"], utc=True).astype("int64") // 60_000_000_000).to_numpy()
    j = pd.DataFrame({"mmsi": es["mmsi"].to_numpy(), "es_split": es["split"].to_numpy(), "tm": tmin}).merge(
        ours, left_on="mmsi", right_index=True, how="inner")
    j["in_span"] = (j["tm"] >= j["t0"]) & (j["tm"] <= j["t1"])
    out = {}
    for (a, b), v in j.groupby(["es_split", "split"]):
        out[f"envship_{a}/ours_{b}"] = {"vessels": int(v["mmsi"].nunique()), "windows": int(len(v)),
                                         "windows_in_our_span": int(v["in_span"].sum())}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/envship")
    ap.add_argument("--sources", nargs="+", default=["noaa", "dma"])
    ap.add_argument("--builds", nargs="*", default=[], help="δικά μας builds για την επικάλυψη MMSI (μόνο NOAA)")
    ap.add_argument("--out", default="reports/envship/inspect.json")
    a = ap.parse_args(argv)
    res = {"version": VERSION, "args": vars(a), "sources": {}}
    try:
        res["commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        res["commit"] = None
    for src in a.sources:
        r, mm, tabs = {"splits": {}}, {}, []
        for sp in SPLITS:
            p = Path(a.root) / src / sp / "part-000.csv.gz"
            t, arr = read_split(p)
            tabs.append(t.assign(split=t["split"] if "split" in t else sp)[["mmsi", "hist_end_ts", "split"]])
            mm[sp] = set(t["mmsi"].astype(np.int64))
            ts = pd.to_datetime(t["hist_end_ts"], utc=True)
            r["splits"][sp] = {"n": int(len(t)), "vessels": len(mm[sp]),
                               "hist_end_min": str(ts.min()), "hist_end_max": str(ts.max()),
                               "split_hash_agree": round(float(np.mean([stable_split(m) == sp for m in t["mmsi"]])), 4),
                               "geometry": geometry(t, arr),
                               "dead_reckoning": ade_fde(dead_reckoning(arr["hist"], arr["sog"]), arr["fut"]),
                               "cv_w5": ade_fde(constant_velocity(arr["hist"]), arr["fut"])}
            if sp == "train":
                r["columns"] = list(t.columns)
                r["position_columns"] = [c for c in t.columns if any(k in c.lower() for k in ("lat", "lon", "anchor"))]
            g = r["splits"][sp]
            print(f"[envship] {src}/{sp}: n {g['n']:,} | πλοία {g['vessels']:,} | {g['hist_end_min'][:10]} → "
                  f"{g['hist_end_max'][:10]} | hash {g['split_hash_agree']:.3f} | DR ADE/FDE {g['dead_reckoning']} | "
                  f"CV5 {g['cv_w5']} | {g['geometry']}")
        r["mmsi_overlap_between_splits"] = {f"{x}&{y}": len(mm[x] & mm[y])
                                            for i, x in enumerate(SPLITS) for y in SPLITS[i + 1:]}
        print(f"  στήλες θέσης: {r['position_columns'] or 'ΚΑΜΙΑ'} | κοινά MMSI ανάμεσα στα splits: "
              f"{r['mmsi_overlap_between_splits']}")
        if src == "noaa":
            es = pd.concat(tabs, ignore_index=True)
            r["overlap_with_ours"] = {Path(b).name: overlap(es, our_vessels(b)) for b in a.builds}
            for b, o in r["overlap_with_ours"].items():
                print(f"  επικάλυψη με {b}: {o or 'κανένα κοινό πλοίο'}")
        res["sources"][src] = r
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"[envship] → {a.out}")
    return res


if __name__ == "__main__":
    main()
