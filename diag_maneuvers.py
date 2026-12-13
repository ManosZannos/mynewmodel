#!/usr/bin/env python3
"""
diag_maneuvers.py — τι κινήσεις είναι τα ακάλυπτα δύσκολα παράθυρα (spec §12.23 βήμα 1ε), μόνο val, CPU, χωρίς νέο run.

Ακάλυπτα (χωρίς γείτονα στη μνήμη) και δύσκολα: στις περιοχές μας tier_cv hard (σφάλμα = FDE του τελικού Φ3, μέσος
seeds, από το diag_errors.load_region)· στο EnvShip το Q4 του ADE του M0 (σφάλμα = ADE του M0, μέσος seeds).
Περιγραφές στο πλαίσιο της πορείας στο t0, πλέγμα λεπτού (describe): στροφή στο μέλλον, αλλαγή ταχύτητας, αργό στο t0,
πρόδρομη ένδειξη στο ιστορικό (γνωστή στο t0), είδος κίνησης. Ανά περιγραφή: μερίδιο παραθύρων, μερίδιο μάζας
σφάλματος, μέσο σφάλμα· πίνακας είδος κίνησης × πρόδρομη ένδειξη· ετυμηγορία του κανόνα (ναι έναντι όχι).

v0.3 (βήμα 1στ): CTRV (σταθερός ρυθμός στροφής και ταχύτητα από τα 4 τελευταία διαθέσιμα σημεία) έναντι του μοντέλου
στα ακάλυπτα δύσκολα (όλα και με πρόδρομη ένδειξη, vessel bootstrap)· συχνότητα της πρόδρομης ένδειξης σε όλο το val ανά
δυσκολία, με P(στροφή ≥ 45° | ναι / όχι).

v0.4 (spec §12.25 βήμα 2, μόνο οι περιοχές μας): Z2, γεωμετρικοί ελκυστές από το land_kk του σταδίου Δ (κέντρα των
ομάδων τομέων με τοπικά μέγιστη ελεύθερη απόσταση). 2α: η τελική πορεία των στροφών ≥ 45° πέφτει σε ±15° από ελκυστή
πιο συχνά από ελκυστές άλλων παραθύρων; 2β: CTRV που σταματά στον πλησιέστερο ελκυστή προς την κατεύθυνση του ω,
έναντι CTRV και Φ3. Βήμα 3: συναντήσεις COLREGs (vt / vd) στα ακάλυπτα δύσκολα, περιγραφικά.
v0.4.1 (πριν από κάθε μέτρηση): ελκυστής μόνο από ομάδα έως MAX_RUN = 3 τομείς (άνοιγμα, όχι κέντρο ανοιχτού νερού),
ενεργό = υπάρχει ελκυστής· 2β ανά tier μόνο στα ακάλυπτα (στα καλυμμένα το μοντέλο είναι ο διακόπτης).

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

VERSION = "diag-maneuvers-v0.4.1"   # v0.4.1: attractors only from runs of <= MAX_RUN sectors (an opening, not the centre of open water), active = some attractor, 2β by tier on uncovered windows only; v0.4: geometric attractors (Z2), CTRV stopped at an attractor, COLREG encounters; v0.3: CTRV vs model, precursor base rate over all val; v0.2: precursor over the last 4 available past points (v0.1: last 4 grid points, ~all unavailable in our causal loader)
KN = 1852.0 / 60.0                       # 1 kn in m/min
STILL = 10.0                             # m per minute: below this a segment has no direction
TURN_BINS, TURN_LAB = [0, 15, 45, 90, 180.001], ["<15", "15-45", "45-90", ">=90"]
SPEED_BINS, SPEED_LAB = [0, 0.5, 0.8, 1.25, np.inf], ["<0.5", "0.5-0.8", "0.8-1.25", ">=1.25"]
SOURCES = ("dma", "noaa", "piraeus", "norway")
COLS = ("turn", "speed_change", "slow", "precursor", "maneuver")
K_SECT = 16                              # stage D sectors: 0 = course, clockwise, 22.5° each
HIT_DEG = 15.0                           # terminal course within this of an attractor (spec §12.25, fixed)
MAX_RUN = 3                              # widest run (sectors, 67.5°) that counts as an opening (spec §12.25, v0.4.1)
N_PERM = 20
ENC_SECT, ENC_VT, ENC_VD = range(0, 6), 0.4, 1 - 1852.0 / 5000.0   # ahead to 112.5° starboard, TCPA < 12 min, DCPA < 1 nm


def _ang(v):
    return np.degrees(np.arctan2(v[..., 1], v[..., 0]))


def _last4(past, past_ok):
    """The last 4 available past points (n, 4, 2), whether all 4 exist, and the index of the last one (v0.2: our
    causal loader leaves the grid points after the last report unavailable)."""
    last = past_ok.shape[1] - 1 - np.argmax(past_ok[:, ::-1], axis=1)
    idx = np.clip(last[:, None] + np.arange(-3, 1), 0, None)
    p = np.take_along_axis(past, idx[..., None], axis=1)
    return p, np.take_along_axis(past_ok, idx, axis=1).all(1) & (last >= 3), last


def _wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def attractors(land):
    """land (n, K): stage D land_kk (0 = nothing within reach). Free f = 1 − land; attractors = centres of the
    circular runs of equal f, at most MAX_RUN sectors wide, that are higher than both neighbouring values, as angles
    (deg) in the course frame (+x = course, +y = left; sector k clockwise → −k · 360 / K). A wider run is open water
    with land on one side, whose centre is no opening (v0.4.1: one land sector abeam gave an attractor at 90° on the
    other side). Returns (n, K) NaN-padded angles and the active mask (some attractor)."""
    f = 1.0 - np.asarray(land, float)
    n, K = f.shape
    cand = (f < 1).any(1) & ~(f == f[:, :1]).all(1)
    out = np.full((n, K), np.nan)
    for i in np.flatnonzero(cand):
        s = int(np.flatnonzero(f[i] != np.roll(f[i], 1))[0])         # a run starts here
        g = np.roll(f[i], -s)
        starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
        ends = np.r_[starts[1:], K] - 1
        c = 0
        for a, b in zip(starts, ends):
            if b - a + 1 <= MAX_RUN and g[a] > g[a - 1] and g[a] > g[(b + 1) % K]:
                out[i, c] = _wrap(-(360.0 / K) * ((a + b) / 2 + s))
                c += 1
    return out, np.isfinite(out).any(1)


def terminal_course(body):
    """Signed course of the last 2-minute segment (deg, course frame, + = left); NaN below STILL m/min."""
    seg = body[:, -1] - body[:, -3]
    a = _ang(seg)
    a[np.linalg.norm(seg, axis=1) / 2 < STILL] = np.nan
    return a


def attractor_hit(psi, att):
    """Whether psi (n,) is within HIT_DEG of any attractor in att (n, K); False without attractors."""
    with np.errstate(invalid="ignore"):
        return np.nan_to_num(np.abs(_wrap(att - psi[:, None])), nan=np.inf).min(1) <= HIT_DEG


def attractor_info(psi, att, mmsi, seed=0):
    """2α: hit rate vs a null of attractor sets from other windows of the same population (N_PERM permutations,
    mean per window); difference with a 95% vessel-bootstrap interval and the ratio."""
    import phase5_ceiling as C
    if not len(psi):
        return None
    hit = attractor_hit(psi, att).astype(float)
    rng = np.random.default_rng(seed)
    null = np.mean([attractor_hit(psi, att[rng.permutation(len(psi))]) for _ in range(N_PERM)], 0)
    diff = hit - null
    lo, hi = C.boot_ci(diff, mmsi)
    return {"n": int(len(psi)), "hit": round(float(hit.mean()), 4), "null": round(float(null.mean()), 4),
            "ratio": round(float(hit.mean() / null.mean()), 3) if null.mean() > 0 else None,
            "diff": [round(float(diff.mean()), 4), round(lo, 4), round(hi, 4)]}


def attractor_target(past, past_ok, att):
    """Course (deg, course frame) at which the CTRV stops turning: the nearest attractor on the side of ω from the
    course of the last segment; NaN where the CTRV is undefined, ω = 0 or there is no attractor on that side."""
    p, ok, _ = _last4(past, past_ok)
    s1, s3 = p[:, 1] - p[:, 0], p[:, 3] - p[:, 2]
    ok &= (np.linalg.norm(s1, axis=1) >= STILL) & (np.linalg.norm(s3, axis=1) >= STILL)
    a3 = _ang(s3)
    w = _wrap(a3 - _ang(s1))
    with np.errstate(invalid="ignore"):
        dlt = _wrap(att - a3[:, None]) * np.sign(w)[:, None]
    dlt = np.where(dlt > 0, dlt, np.inf)
    best = dlt.min(1)
    return np.where(ok & (w != 0) & np.isfinite(best), a3 + np.sign(w) * best, np.nan)


def ctrv(past, past_ok, pred, target=None):
    """Constant turn rate and speed from the last 4 available points (course frame, m, minute grid): ω = (course of the
    last segment − course of the first) / 2 min, v = length of the last segment; from the last available point, one
    step per minute, the course of each minute ω more than the one before. Returns (n, pred, 2) at t0 + 1 … pred
    min; NaN where a point is missing or a segment moves < STILL m/min. target (n,) deg (v0.4): the course stops
    turning once it reaches target, then straight; NaN target → plain CTRV."""
    n, obs = past_ok.shape
    p, ok, last = _last4(past, past_ok)
    s1, s3 = p[:, 1] - p[:, 0], p[:, 3] - p[:, 2]
    ok &= (np.linalg.norm(s1, axis=1) >= STILL) & (np.linalg.norm(s3, axis=1) >= STILL)
    a1, a3 = np.arctan2(s1[:, 1], s1[:, 0]), np.arctan2(s3[:, 1], s3[:, 0])
    w = ((a3 - a1 + np.pi) % (2 * np.pi) - np.pi) / 2
    v = np.linalg.norm(s3, axis=1)
    lead = obs - 1 - last                                  # minutes from the last available point to t0
    pos, out = p[:, 3].astype(float).copy(), np.full((n, pred, 2), np.nan)
    tgt = None if target is None else np.radians(np.asarray(target, float))
    for m in range(1, obs + pred):
        h = a3 + w * m
        if tgt is not None:
            stop = np.isfinite(tgt) & (np.sign(w) * (h - tgt) > 0)
            h = np.where(stop, np.nan_to_num(tgt), h)
        pos = pos + v[:, None] * np.c_[np.cos(h), np.sin(h)]
        k = m - lead - 1                                   # index of t0 + (m − lead) min in the output
        sel = (k >= 0) & (k < pred)
        out[sel, k[sel]] = pos[sel]
    out[~ok] = np.nan
    return out


def base_rate(d, by):
    """Per value of `by`: share of precursor yes / no / —, and P(turn >= 45° | yes) vs P(turn >= 45° | no)."""
    rows = []
    for v, g in d.groupby(by, sort=True):
        t45 = g["maneuver"] == "turn>=45"
        rows.append({"cell": str(v), "n": int(len(g)),
                     **{k: round(float((g["precursor"] == k).mean()), 4) for k in ("yes", "no", "—")},
                     "p_turn45_yes": round(float(t45[g["precursor"] == "yes"].mean()), 4) if (g["precursor"] == "yes").any() else None,
                     "p_turn45_no": round(float(t45[g["precursor"] == "no"].mean()), 4) if (g["precursor"] == "no").any() else None})
    return rows


def ctrv_compare(d):
    """CTRV − model (column ctrv_err − err) with a 95% vessel-bootstrap interval, over all rows with a CTRV and over
    those with precursor yes."""
    import phase5_ceiling as C
    out = {}
    for name, m in (("all", np.ones(len(d), bool)), ("yes", (d["precursor"] == "yes").to_numpy())):
        g = d[m & np.isfinite(d["ctrv_err"]).to_numpy()]
        if not len(g):
            out[name] = None
            continue
        diff = (g["ctrv_err"] - g["err"]).to_numpy()
        lo, hi = C.boot_ci(diff, g["mmsi"].to_numpy())
        out[name] = {"n": int(len(g)), "of": int(m.sum()), "model": round(float(g["err"].mean()), 1),
                     "ctrv": round(float(g["ctrv_err"].mean()), 1), "diff": [round(float(diff.mean()), 1), round(lo, 1), round(hi, 1)],
                     "ctrv_better_share": round(float((diff < 0).mean()), 4)}
    return out


def rule_compare(d, keep):
    """2β: rule − CTRV and rule − model (rule_err, ctrv_err, err) with a 95% vessel-bootstrap interval, on the rows of
    keep where the rule is active."""
    import phase5_ceiling as C
    g = d[keep & np.isfinite(d["rule_err"]).to_numpy()]
    out = {"n": int(len(g)), "of": int(keep.sum()),
           "share_error": round(float(d.loc[keep, "err"][np.isfinite(d.loc[keep, "rule_err"])].sum() / d.loc[keep, "err"].sum()), 4)}
    if not len(g):
        return out
    for ref, col in (("ctrv", "ctrv_err"), ("model", "err")):
        diff = (g["rule_err"] - g[col]).to_numpy()
        lo, hi = C.boot_ci(diff, g["mmsi"].to_numpy())
        out[f"minus_{ref}"] = [round(float(diff.mean()), 1), round(lo, 1), round(hi, 1)]
    out.update({"rule": round(float(g["rule_err"].mean()), 1), "ctrv": round(float(g["ctrv_err"].mean()), 1),
                "model": round(float(g["err"].mean()), 1)})
    return out


def encounter(vt, vd):
    """COLREG give-way / head-on encounter at t0: a vessel ahead to 112.5° starboard with 0 < TCPA < 12 min and
    DCPA < 1 nm (vt = 1 is TCPA 0: receding, left out)."""
    s = list(ENC_SECT)
    return ((vt[:, s] > ENC_VT) & (vt[:, s] < 1) & (vd[:, s] > ENC_VD)).any(1)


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
    p, win_ok, _ = _last4(past, past_ok)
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
        build = str(Path(a.dataset_root) / b)
        wq = C.split_windows(build, a.manifest, "val")
        wq = wq[wq["headline"] == 1].reset_index(drop=True)
        if not np.array_equal(wq["window_id"].to_numpy(), df["window_id"].to_numpy()):
            raise AssertionError(f"{b}: τα παράθυρα δεν ευθυγραμμίζονται")
        q = C.states(LD.load_rows(build, BL.shore_dir_of(build)), wq)
        d = describe(q["body"], q["past"], q["past_ok"], q["speed"])
        fld = pd.read_parquet(Path(build) / a.field_dir / "field.parquet").set_index("window_id").loc[wq["window_id"]]
        cols = lambda c: [f"{c}_{k:02d}" for k in range(K_SECT)]          # noqa: E731
        att, active = attractors(fld[cols("land")].to_numpy())
        psi = terminal_course(q["body"])
        d["tier"] = df["tier_cv"].astype(str).to_numpy()
        br = base_rate(d, "tier")
        cp = ctrv(q["past"], q["past_ok"], q["body"].shape[1])
        d["ctrv_err"] = np.linalg.norm(cp[:, -1] - q["body"][:, -1], axis=1)
        d["err"], d["cv"], d["scene"] = df["fde_final"].to_numpy(), df["fde_cv"].to_numpy(), df["scene_group"].astype(str).to_numpy()
        d["mmsi"] = df["mmsi"].to_numpy()
        unc = (df["covered"] == "no").to_numpy()            # covered windows use the switch, not Φ3 (v0.4.1)
        keep = unc & (df["tier_cv"].astype(str) == "hard").to_numpy()
        tgt = np.where(active & (d["precursor"] == "yes").to_numpy(), attractor_target(q["past"], q["past_ok"], att), np.nan)
        rp = ctrv(q["past"], q["past_ok"], q["body"].shape[1], tgt)
        d["rule_err"] = np.where(np.isfinite(tgt), np.linalg.norm(rp[:, -1] - q["body"][:, -1], axis=1), np.nan)
        t45 = keep & active & (d["maneuver"] == "turn>=45").to_numpy() & np.isfinite(psi)
        enc = encounter(fld[cols("vt")].to_numpy(), fld[cols("vd")].to_numpy())
        stbd = np.nan_to_num(psi) <= -15
        geo = {"active_share": round(float(active[keep].mean()), 4),
               "active_mass": round(float(d.loc[keep, "err"][active[keep]].sum() / d.loc[keep, "err"].sum()), 4),
               "info": attractor_info(psi[t45], att[t45], d["mmsi"].to_numpy()[t45]),
               "rule": rule_compare(d, keep),
               "rule_by_tier": {t: rule_compare(d, (d["tier"] == t).to_numpy() & unc) for t in sorted(d["tier"].unique())}}
        ek = enc[keep]
        colreg = {"share": round(float(ek.mean()), 4),
                  "mass": round(float(d.loc[keep, "err"][ek].sum() / d.loc[keep, "err"].sum()), 4),
                  "p_stbd_enc": round(float(stbd[keep][ek].mean()), 4) if ek.any() else None,
                  "p_stbd_none": round(float(stbd[keep][~ek].mean()), 4) if (~ek).any() else None}
        out[b] = summarize(d[keep].reset_index(drop=True), len(df), "FDE Φ3", br)
        out[b].update({"geometry": geo, "colreg": colreg})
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
        d["tier"] = pd.qcut(m0, 4, labels=["Q1", "Q2", "Q3", "Q4"]).astype(str)
        br = base_rate(d, "tier")
        import phase3 as P3
        cp = ER.to_20s(P3.rot(ctrv(s["past"], s["past_ok"], s["body"].shape[1]), -s["th"]))
        d["ctrv_err"] = np.linalg.norm(cp - ev["fut20"], axis=-1).mean(1)
        d["mmsi"] = ev["meta"]["mmsi"].to_numpy()
        keep = (nnb == 0) & (m0 > np.quantile(m0, 0.75))
        out[src] = summarize(d[keep].reset_index(drop=True), len(d), "ADE M0", br)
    return out


def summarize(d, n_all, what, br=None):
    r = {"n": int(len(d)), "share_of_val": round(len(d) / n_all, 4), "error": what, "base_rate": br,
         "ctrv": ctrv_compare(d),
         **{c: table(d, c) for c in (*COLS, "scene")},
         "maneuver_x_precursor": table(d.assign(mp=d["maneuver"] + " | " + d["precursor"]), "mp"),
         "verdict": verdict(d)}
    return r


def _pc(x):
    return "—" if x is None else f"{x:.1%}"


def show(name, r):
    print(f"\n=== {name}: ακάλυπτα δύσκολα n={r['n']:,} ({r['share_of_val']:.1%} του val), σφάλμα {r['error']} | "
          f"μάζα πρόδρομη ναι / όχι / — = {r['verdict']['mass']['yes']:.0%} / {r['verdict']['mass']['no']:.0%} / "
          f"{r['verdict']['mass']['—']:.0%} → {'μοντέλο κίνησης' if r['verdict']['model'] else 'περιβάλλον'}")
    for c in (*COLS, "scene", "maneuver_x_precursor"):
        print(f"  {c}: " + " | ".join(f"{x['cell']} {x['share_windows']:.0%}→{x['share_error']:.0%} ({x['err']}"
                                      + (f" / CV {x['cv']}" if "cv" in x else "") + ")" for x in r[c]))
    for k, x in r["ctrv"].items():
        if x:
            print(f"  CTRV, πρόδρομη {k}: n={x['n']:,}/{x['of']:,} | μοντέλο {x['model']} | CTRV {x['ctrv']} | "
                  f"CTRV − μοντέλο {x['diff'][0]} [{x['diff'][1]}, {x['diff'][2]}] | CTRV καλύτερη στο {x['ctrv_better_share']:.0%}")
    if "geometry" in r:
        g, c = r["geometry"], r["colreg"]
        print(f"  Z2: ενεργό {g['active_share']:.0%} των παραθύρων, {g['active_mass']:.0%} της μάζας | 2α (στροφές ≥ 45°): {g['info']}")
        print(f"  2β κανόνας (ακάλυπτα hard): {g['rule']}")
        print("  2β ανά tier (ακάλυπτα): " + " | ".join(f"{t} n={x['n']:,}/{x['of']:,} −Φ3 {x.get('minus_model')}"
                                                       for t, x in g["rule_by_tier"].items()))
        print(f"  COLREGs: {c}")
    print("  συχνότητα πρόδρομης (όλο το val): " + " | ".join(
        f"{x['cell']} ναι {x['yes']:.0%} όχι {x['no']:.0%} — {x['—']:.0%}, P(στροφή≥45|ναι) {_pc(x['p_turn45_yes'])} "
        f"vs |όχι {_pc(x['p_turn45_no'])}" for x in r["base_rate"]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset_root", default="dataset")
    ap.add_argument("--ceil_dir", default="reports/phase5")
    ap.add_argument("--agree_dir", default="reports/phase5_agree")
    ap.add_argument("--manifest", default="vessel")
    ap.add_argument("--envship_root", default="data/envship")
    ap.add_argument("--envship_dir", default="reports/envship")
    ap.add_argument("--sources", nargs="*", default=list(SOURCES))
    ap.add_argument("--field_dir", default="stageD", help="πεδίο του σταδίου Δ (land / vt / vd, ίδια και στο stageD_hab)")
    ap.add_argument("--out_dir", default="reports/diag")
    a = ap.parse_args(argv)
    res = {"version": VERSION, "ours": ours(a), "envship": envship(a)}
    for part in ("ours", "envship"):
        for k, r in res[part].items():
            show(k, r)
    vs = [r["verdict"]["model"] for p in ("ours", "envship") for r in res[p].values()]
    print(f"\n=== κανόνας: «μοντέλο κίνησης» σε {sum(vs)}/{len(vs)} → "
          f"{'μοντέλο κίνησης' if sum(vs) > len(vs) / 2 else 'περιβάλλον'}")
    k = sum(r["ctrv"]["yes"] is not None and r["ctrv"]["yes"]["diff"][2] < 0 for r in res["ours"].values())
    res["verdict_ctrv"] = {"regions": k, "proven": k >= 3}
    print(f"=== κανόνας CTRV: καλύτερη από το Φ3 στα «ναι» (άνω όριο < 0) σε {k}/{len(res['ours'])} περιοχές μας → "
          f"{'περιθώριο αποδεδειγμένο' if k >= 3 else 'όχι'}")
    ki = sum(bool(r["geometry"]["info"]) and r["geometry"]["info"]["diff"][1] > 0 and (r["geometry"]["info"]["ratio"] or 0) >= 1.5
             for r in res["ours"].values())
    kr = sum("minus_ctrv" in r["geometry"]["rule"] and r["geometry"]["rule"]["minus_ctrv"][2] < 0 for r in res["ours"].values())
    km = sum("minus_model" in r["geometry"]["rule"] and r["geometry"]["rule"]["minus_model"][2] < 0 for r in res["ours"].values())
    res["verdict_geometry"] = {"info_regions": ki, "vs_ctrv_regions": kr, "vs_model_regions": km,
                               "informative": ki >= 3, "gives_magnitude": kr >= 3, "direct_gain": km >= 3}
    print(f"=== Z2 (spec §12.25): 2α πληροφορία {ki}/4 | 2β κανόνας < CTRV {kr}/4 | κανόνας < Φ3 {km}/4")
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
