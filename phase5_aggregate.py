#!/usr/bin/env python3
"""
phase5_aggregate.py — Φάση 5: ταβάνι του τρόπου που συνδυάζονται οι γείτονες, χωρίς εκπαίδευση (spec §12.20).

Γείτονες της πρώτης βαθμίδας (phase5_ceiling.neighbours, όρια §12.11, G = 24 h), μέλλον στο πλαίσιο της πορείας του
query (διαμήκης × λόγο ταχύτητας, όπως το knn_mean). Τρεις σημειακές προβλέψεις από τους ίδιους γείτονες, ίσα βάρη:

  mean    ο μέσος (= knn_mean του §12.11)
  median  γεωμετρικός διάμεσος σε κάθε βήμα (Weiszfeld, WEISZFELD_ITERS επαναλήψεις)
  mode    η «επικρατέστερη κίνηση»: ο γείτονας με τα περισσότερα τελικά σημεία άλλων γειτόνων σε ακτίνα MODE_R_M
          από το δικό του (ισοπαλία: ο καλύτερα κατατεταγμένος), και ο μέσος όσων είναι μέσα σε αυτήν
  best    oracle (το καλύτερο FDE), μόνο ως άνω όριο

Κριτήριο ανά εναλλακτική (median, mode) και περιοχή, στα καλυμμένα παράθυρα της κύριας μετρικής: FDE εναλλακτικής −
mean ≤ −5% του mean, με 95% διάστημα ανά πλοίο κάτω από 0. --gate: μια εναλλακτική σε ≥ 3 από τις 4 περιοχές.

    python phase5_aggregate.py --build dataset/socal_2025-03_b19c45d7
    python phase5_aggregate.py --gate "reports/phase5_aggregate/aggregate_*.json"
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
import phase3 as P3
import phase5_ceiling as C

VERSION = "phase5-aggregate-v0.1"
GAP_H = 24.0
MODE_R_M = 250.0          # spec §12.20, fixed (the retrieval radius)
WEISZFELD_ITERS = 50
MIN_GAIN = 0.05
ALTS = ("median", "mode")


def bodies(q, m, qi, mj):
    """Neighbour futures (pairs, PRED, 2) in the query's course frame, speed-scaled along track."""
    b = m["body"][mj].copy()
    b[..., 0] *= (q["speed"][qi] / m["speed"][mj])[:, None]
    return b


def agg_mean(b, qi, n):
    cnt = np.bincount(qi, minlength=n).astype(float)
    s = np.zeros((n,) + b.shape[1:])
    np.add.at(s, qi, b)
    return s / np.maximum(cnt, 1)[:, None, None]


def agg_median(b, qi, n, iters=WEISZFELD_ITERS):
    """Geometric median per query and step (Weiszfeld from the mean)."""
    y = agg_mean(b, qi, n)
    for _ in range(iters):
        w = 1.0 / np.maximum(np.linalg.norm(b - y[qi], axis=-1), 1e-6)            # (pairs, PRED)
        sw = np.zeros((n, b.shape[1]))
        np.add.at(sw, qi, w)
        s = np.zeros_like(y)
        np.add.at(s, qi, w[..., None] * b)
        y = np.where(sw[..., None] > 0, s / np.maximum(sw, 1e-12)[..., None], y)
    return y


def agg_mode(b, qi, n, r=MODE_R_M, chunk=20_000):
    """Mean of the neighbours whose end point is within r of the densest neighbour end point. Pairs are grouped
    by query (qi ascending) and ranked best first, as phase5_ceiling.neighbours returns them."""
    ends = b[:, -1, :]
    rank = np.arange(len(qi)) - np.searchsorted(qi, qi, "left")
    k = int(rank.max()) + 1 if len(qi) else 1
    c_end = np.zeros((n, 2))
    for a in range(0, n, chunk):
        sel = (qi >= a) & (qi < a + chunk)
        E = np.full((min(chunk, n - a), k, 2), np.nan)
        E[qi[sel] - a, rank[sel]] = ends[sel]
        ok = ~np.isnan(E[..., 0])
        d = np.linalg.norm(E[:, :, None, :] - E[:, None, :, :], axis=-1)
        cnt = ((d <= r) & ok[:, :, None] & ok[:, None, :]).sum(2).astype(float)
        cnt[~ok] = -1
        centre = np.argmax(cnt, axis=1)                     # first maximum = best-ranked on ties
        c_end[a:a + len(E)] = E[np.arange(len(E)), centre]
    member = np.linalg.norm(ends - c_end[qi], axis=1) <= r
    return agg_mean(b[member], qi[member], n)


def run(build, manifest="vessel", split="val"):
    """Per headline window: n_nb and FDE/ADE of mean, median, mode (CV without neighbour) and FDE of best."""
    x = LD.load_rows(build, BL.shore_dir_of(build))
    wm = C.split_windows(build, manifest, "train")
    wm = wm[BL._hash01(wm["mmsi"].to_numpy()) >= 0.1].reset_index(drop=True)
    wq = C.split_windows(build, manifest, split)
    wq = wq[wq["headline"] == 1].reset_index(drop=True)
    m = C.states(BL.train_rows(build, build, x), wm)
    q = C.states(x, wq, m["ref_lat"])
    qi, mj = C.neighbours(q, m, gap_min=GAP_H * 60)
    n = len(wq)
    b = bodies(q, m, qi, mj)
    has = np.bincount(qi, minlength=n) > 0
    out = pd.DataFrame({"window_id": wq["window_id"].to_numpy(), "mmsi": wq["mmsi"].to_numpy(),
                        "tier_cv": wq["tier_cv"].astype(str).to_numpy(), "n_nb": np.bincount(qi, minlength=n)})
    for name, fn in (("mean", agg_mean), ("median", agg_median), ("mode", agg_mode)):
        a = fn(b, qi, n)
        pred = np.array(q["cv"], dtype=np.float64, copy=True)
        pred[has] = P3.rot(a[has], -q["th"][has]) + q["p0"][has, None, :]
        out[f"ade_{name}"], out[f"fde_{name}"] = BL.errors(pred, q["fut"])
    out["fde_best"] = C.knn_predict(q, m, qi, mj, q["cv"])[1]
    return out


def judge_region(df):
    cov = df["n_nb"].to_numpy() > 0
    c = df[cov]
    base = float(c["fde_mean"].mean())
    res = {"n": int(len(df)), "covered": round(float(cov.mean()), 4), "fde_mean": round(base, 1),
           "fde_best": round(float(c["fde_best"].mean()), 1)}
    for a in ALTS:
        d = (c[f"fde_{a}"] - c["fde_mean"]).to_numpy()
        ci = C.boot_ci(d, c["mmsi"].to_numpy())
        res[a] = {"fde": round(float(c[f"fde_{a}"].mean()), 1), "diff": round(float(d.mean()), 1),
                  "rel": round(float(d.mean() / base), 4), "vessel_boot_ci95": [round(ci[0], 1), round(ci[1], 1)],
                  "ade_diff": round(float((c[f"ade_{a}"] - c["ade_mean"]).mean()), 1),
                  "by_tier": {t: round(float((g[f"fde_{a}"] - g["fde_mean"]).mean()), 1)
                              for t, g in c.groupby("tier_cv")}}
        res[a]["pass"] = bool(d.mean() <= -MIN_GAIN * base and ci[1] < 0)
    res["by_tier_mean"] = {t: round(float(g["fde_mean"].mean()), 1) for t, g in c.groupby("tier_cv")}
    return res


def gate(files):
    rs = [json.loads(Path(f).read_text(encoding="utf-8"))["criteria"] for f in files]
    per = {a: int(sum(r[a]["pass"] for r in rs)) for a in ALTS}
    return {"regions_pass": per, "of": len(rs), "pass": any(v >= 3 for v in per.values())}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", default=None)
    ap.add_argument("--manifest", default="vessel")
    ap.add_argument("--split", default="val")
    ap.add_argument("--out_dir", default="reports/phase5_aggregate")
    ap.add_argument("--gate", default=None, help="glob των JSON: ετυμηγορία")
    a = ap.parse_args(argv)
    if a.gate:
        g = gate(sorted(glob.glob(a.gate)))
        print(f"AGG πύλη: {g['regions_pass']} από {g['of']} περιοχές → {'ΠΕΡΝΑ' if g['pass'] else 'ΔΕΝ ΠΕΡΝΑ'}")
        return g
    if not a.build:
        sys.exit("--build ή --gate")
    if a.split != "val" or Path(a.build).name.startswith("sf_"):
        sys.exit("μόνο val, κανένα sf: το test αξιολογείται μία φορά, στο βήμα 6")
    name = Path(a.build).name
    df = run(a.build, a.manifest, a.split)
    crit = judge_region(df)
    res = {"version": VERSION, "gap_h": GAP_H, "mode_r_m": MODE_R_M, "weiszfeld_iters": WEISZFELD_ITERS,
           "cfg": C.CFG, "build": a.build, "args": vars(a), "criteria": crit}
    try:
        res["commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        res["commit"] = None
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / f"aggregate_{name}.parquet", index=False)
    (out / f"aggregate_{name}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    c = crit
    print(f"AGG {name}: καλυμμένα {c['covered']:.1%} | FDE mean {c['fde_mean']} | best (oracle) {c['fde_best']} | "
          f"ανά δυσκολία (mean) {c['by_tier_mean']}")
    for alt in ALTS:
        v = c[alt]
        print(f"AGG {name}   {alt:<6} FDE {v['fde']} | − mean {v['diff']:+} ({v['rel']:+.1%}, CI ανά πλοίο "
              f"{v['vessel_boot_ci95']}) | ADE {v['ade_diff']:+} | ανά δυσκολία {v['by_tier']} | περνά {v['pass']}")
    return res


if __name__ == "__main__":
    main()
