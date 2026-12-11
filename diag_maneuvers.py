#!/usr/bin/env python3
"""
diag_maneuvers.py — τι κινήσεις είναι τα ακάλυπτα δύσκολα παράθυρα (spec §12.23 βήμα 1ε), μόνο val, CPU, χωρίς νέο run.

Ακάλυπτα (χωρίς γείτονα στη μνήμη) και δύσκολα: στις περιοχές μας tier_cv hard (σφάλμα = FDE του τελικού Φ3, μέσος
seeds, από το diag_errors.load_region)· στο EnvShip το Q4 του ADE του M0 (σφάλμα = ADE του M0, μέσος seeds).
Περιγραφές στο πλαίσιο της πορείας στο t0, πλέγμα λεπτού (describe): στροφή στο μέλλον, αλλαγή ταχύτητας, αργό στο t0,
πρόδρομη ένδειξη στο ιστορικό (γνωστή στο t0), είδος κίνησης. Ανά περιγραφή: μερίδιο παραθύρων, μερίδιο μάζας
σφάλματος, μέσο σφάλμα· πίνακας είδος κίνησης × πρόδρομη ένδειξη· ετυμηγορία του κανόνα (ναι έναντι όχι).

    python diag_maneuvers.py            # → reports/diag/diag_maneuvers.json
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

VERSION = "diag-maneuvers-v0.2"   # v0.2: precursor over the last 4 available past points (v0.1: last 4 grid points, ~all unavailable in our causal loader)
KN = 1852.0 / 60.0                       # 1 kn in m/min
STILL = 10.0                             # m per minute: below this a segment has no direction
TURN_BINS, TURN_LAB = [0, 15, 45, 90, 180.001], ["<15", "15-45", "45-90", ">=90"]
SPEED_BINS, SPEED_LAB = [0, 0.5, 0.8, 1.25, np.inf], ["<0.5", "0.5-0.8", "0.8-1.25", ">=1.25"]
SOURCES = ("dma", "noaa", "piraeus", "norway")
COLS = ("turn", "speed_change", "slow", "precursor", "maneuver")


def _ang(v):
    return np.degrees(np.arctan2(v[..., 1], v[..., 0]))


def describe(body, past, past_ok, speed):
    """body (n, PRED, 2): future relative to the t0 position in the course frame (+x = course at t0); past (n, OBS, 2),
    past_ok (n, OBS): observed past in the same frame; speed (n,): m/min at t0. Returns a DataFrame of categories."""
    n, pred = body.shape[:2]
    seg = body[:, -1] - body[:, -3]
    turn = np.abs(_ang(seg))
    turn[np.linalg.norm(seg, axis=1) / 2 < STILL] = np.nan
    path = np.concatenate([np.zeros((n, 1, 2)), body], axis=1)
    fut_speed = np.linalg.norm(np.diff(path, axis=1), axis=-1).sum(1) / pred
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(speed >= 1.0, fut_speed / speed, np.nan)
    # last 4 available points (v0.2): our causal loader leaves the grid points after the last report unavailable
    last = past_ok.shape[1] - 1 - np.argmax(past_ok[:, ::-1], axis=1)
    idx = np.clip(last[:, None] + np.arange(-3, 1), 0, None)
    p = np.take_along_axis(past, idx[..., None], axis=1)
    win_ok = np.take_along_axis(past_ok, idx, axis=1).all(1) & (last >= 3)
    s1, s3 = p[:, 1] - p[:, 0], p[:, 3] - p[:, 2]
    l1, l3 = np.linalg.norm(s1, axis=1), np.linalg.norm(s3, axis=1)
    dang = np.abs((_ang(s3) - _ang(s1) + 180) % 360 - 180)
    with np.errstate(divide="ignore", invalid="ignore"):
        moving = (l1 >= STILL) & (l3 >= STILL)
        pre = np.where(moving, (dang / 2 > 2) | (np.abs(l3 / l1 - 1) > 0.2), (l1 >= STILL) != (l3 >= STILL))
    known = win_ok & ((l1 >= STILL) | (l3 >= STILL))
    d = pd.DataFrame({
        "turn": pd.cut(turn, TURN_BINS, labels=TURN_LAB, right=False).astype(object),
        "speed_change": pd.cut(ratio, SPEED_BINS, labels=SPEED_LAB, right=False).astype(object),
        "slow": np.where(speed < 2 * KN, "<2kn", ">=2kn"),
        "precursor": np.where(known, np.where(pre, "yes", "no"), "—")})
    for c in ("turn", "speed_change"):
        d[c] = d[c].fillna("—")
    man = np.full(n, "straight", dtype=object)
    man[np.nan_to_num(turn) >= 15] = "mild turn"
    man[ratio >= 1.25] = "accelerate"
    man[ratio < 0.8] = "decelerate"
    man[np.nan_to_num(turn) >= 45] = "turn>=45"
    d["maneuver"] = man
    return d


def table(d, col, err="err"):
    """Share of windows, share of the error mass and mean error per value of col."""
    tot = d[err].sum()
    return [{"cell": str(v), "n": int(len(g)), "share_windows": round(len(g) / len(d), 4),
             "share_error": round(float(g[err].sum() / tot), 4), "err": round(float(g[err].mean()), 1),
             **({"cv": round(float(g["cv"].mean()), 1)} if "cv" in g else {})}
            for v, g in d.groupby(col, sort=True)]


def verdict(d, err="err"):
    tot = d[err].sum()
    m = {k: round(float(d.loc[d["precursor"] == k, err].sum() / tot), 4) for k in ("yes", "no", "—")}
    return {"mass": m, "model": bool(m["yes"] > m["no"])}


def ours(a):
    import baselines as BL
    import diag_errors as DE
    import loader as LD
    import phase5_ceiling as C
    out = {}
    for b in DE.REGIONS:
        df, _ = DE.load_region(b, a.ceil_dir, a.agree_dir)
        sel = df[(df["covered"] == "no") & (df["tier_cv"].astype(str) == "hard")].reset_index(drop=True)
        build = str(Path(a.dataset_root) / b)
        wq = C.split_windows(build, a.manifest, "val")
        wq = wq[wq["window_id"].isin(sel["window_id"])].reset_index(drop=True)
        if not np.array_equal(wq["window_id"].to_numpy(), sel["window_id"].to_numpy()):
            raise AssertionError(f"{b}: τα παράθυρα δεν ευθυγραμμίζονται")
        q = C.states(LD.load_rows(build, BL.shore_dir_of(build)), wq)
        d = describe(q["body"], q["past"], q["past_ok"], q["speed"])
        d["err"], d["cv"], d["scene"] = sel["fde_final"].to_numpy(), sel["fde_cv"].to_numpy(), sel["scene_group"].astype(str).to_numpy()
        out[b] = summarize(d, len(df), "FDE Φ3")
    return out


def envship(a):
    import envship_run as ER
    out = {}
    for src in a.sources:
        fa = sorted(glob.glob(f"{a.envship_dir}/es_{src}_agree_val_s*_windows.parquet"))
        fm = sorted(glob.glob(f"{a.envship_dir}/es_{src}_m0_val_s*_windows.parquet"))
        if not fa or not fm:
            print(f"\n{src}: λείπουν val αρχεία agree / m0")
            continue
        ev = ER.load(a.envship_root, src, "val")
        ids = ev["meta"]["sample_id"].to_numpy()
        nnb = pd.read_parquet(fa[0]).set_index("sample_id").loc[ids, "n_nb"].to_numpy()
        m0 = np.mean([pd.read_parquet(f).set_index("sample_id").loc[ids, "ade"].to_numpy() for f in fm], 0)
        s = ER.states(ev)
        d = describe(s["body"], s["past"], s["past_ok"], s["speed"])
        d["err"] = m0
        lab = ER.labels(a.envship_root, src, "val", ids)
        d["scene"] = lab["scene_type"].astype(str).to_numpy() if "scene_type" in lab else "n/a"
        keep = (nnb == 0) & (m0 > np.quantile(m0, 0.75))
        out[src] = summarize(d[keep].reset_index(drop=True), len(d), "ADE M0")
    return out


def summarize(d, n_all, what):
    r = {"n": int(len(d)), "share_of_val": round(len(d) / n_all, 4), "error": what,
         **{c: table(d, c) for c in (*COLS, "scene")},
         "maneuver_x_precursor": table(d.assign(mp=d["maneuver"] + " | " + d["precursor"]), "mp"),
         "verdict": verdict(d)}
    return r


def show(name, r):
    print(f"\n=== {name}: ακάλυπτα δύσκολα n={r['n']:,} ({r['share_of_val']:.1%} του val), σφάλμα {r['error']} | "
          f"μάζα πρόδρομη ναι / όχι / — = {r['verdict']['mass']['yes']:.0%} / {r['verdict']['mass']['no']:.0%} / "
          f"{r['verdict']['mass']['—']:.0%} → {'μοντέλο κίνησης' if r['verdict']['model'] else 'περιβάλλον'}")
    for c in (*COLS, "scene", "maneuver_x_precursor"):
        print(f"  {c}: " + " | ".join(f"{x['cell']} {x['share_windows']:.0%}→{x['share_error']:.0%} ({x['err']}"
                                      + (f" / CV {x['cv']}" if "cv" in x else "") + ")" for x in r[c]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset_root", default="dataset")
    ap.add_argument("--ceil_dir", default="reports/phase5")
    ap.add_argument("--agree_dir", default="reports/phase5_agree")
    ap.add_argument("--manifest", default="vessel")
    ap.add_argument("--envship_root", default="data/envship")
    ap.add_argument("--envship_dir", default="reports/envship")
    ap.add_argument("--sources", nargs="*", default=list(SOURCES))
    ap.add_argument("--out_dir", default="reports/diag")
    a = ap.parse_args(argv)
    res = {"version": VERSION, "ours": ours(a), "envship": envship(a)}
    for part in ("ours", "envship"):
        for k, r in res[part].items():
            show(k, r)
    vs = [r["verdict"]["model"] for p in ("ours", "envship") for r in res[p].values()]
    print(f"\n=== κανόνας: «μοντέλο κίνησης» σε {sum(vs)}/{len(vs)} → "
          f"{'μοντέλο κίνησης' if sum(vs) > len(vs) / 2 else 'περιβάλλον'}")
    try:
        res["commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        res["commit"] = None
    res["versions"] = {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__}
    dst = Path(a.out_dir)
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "diag_maneuvers.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"\n[diag_maneuvers] → {dst / 'diag_maneuvers.json'}")
    return res


if __name__ == "__main__":
    main()
