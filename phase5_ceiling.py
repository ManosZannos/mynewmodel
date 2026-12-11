#!/usr/bin/env python3
"""
phase5_ceiling.py — Φάση 5, βήμα 2: ταβάνι της μνήμης ιστορικών τροχιών, χωρίς εκπαίδευση (spec §12.11).

  μνήμη     παράθυρα του train της περιοχής (manifest vessel), χωρίς τα πλοία του early stopping· κατάσταση στο t0
            όπως το stageD_field.window_state, μέλλον στο πλαίσιο της πορείας
  ανάκτηση  ≤ 250 m, |Δπορεία| ≤ 22.5°, λόγος ταχύτητας στο [2/3, 3/2], ποτέ το ίδιο πλοίο, έως k = 16
  knn_mean  μέσος των μελλόντων (διαμήκης συνιστώσα × λόγο ταχύτητας)· χωρίς γείτονα: CV
  knn_best  oracle: το καλύτερο FDE ανάμεσα στους γείτονες (άνω όριο, όχι πρόβλεψη)
  μοντέλα   --m0 / --final: checkpoints του phase3.py (glob, ένα ανά seed), προβλέψεις ανά παράθυρο

Μόνο val (κανένα test, κανένα sf πριν από το βήμα 6). Κύρια μετρική (headline). Έξοδος: <tag>.json (strata,
κριτήρια) και <tag>.parquet (σφάλματα ανά παράθυρο). --gate: ετυμηγορία από τα JSON των τεσσάρων περιοχών.

    python phase5_ceiling.py --build dataset/socal_2025-03_b19c45d7 \
        --m0 "reports/phase3_rtx/m0_socal*_val_s?.pt" --final "reports/phase3_rtx/m_habit+land_socal*_val_s?.pt"
    python phase5_ceiling.py --build dataset/houston_2025-03_7bfeb419 --field_dir stageD_hab --m0 ... --final ...
    python phase5_ceiling.py --gate "reports/phase5/ceiling_*.json"
"""
from __future__ import annotations

import argparse
import glob
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import baselines as BL
import loader as LD
import phase3 as P3

VERSION = "phase5-ceiling-v0.6"   # v0.6: knn_eval (shared with phase5_final, output unchanged); v0.5: past_frame, states past, judge4 vessel bootstrap; v0.4: window_t0, minutes, subset, --judge4 (step 4); v0.3: --judge (spec §12.13); v0.2: --memory_gap_h (spec §12.12); default output unchanged
CFG = {"radius_m": 250.0, "course_deg": 22.5, "speed_ratio": 1.5, "k": 16,          # spec §12.11, fixed
       "min_cover": 0.5, "best_ratio": 0.8, "busy_hab_n": 0.5, "boot": 2000}
_OFF = 1_000_000


# ---------------------------------------------------------------------------
def split_windows(build, manifest, split):
    """Windows of one split, in the order of loader.load_split (sorted by window_id)."""
    sb = Path(build) / "stageB"
    w = LD._read_tab(sb / "windows.parquet")
    t = LD._read_tab(sb / f"targets_{manifest}.parquet")
    t = t[t["split"] == split][["window_id"]]
    return t.merge(w, on="window_id", how="left", validate="one_to_one").sort_values("window_id").reset_index(drop=True)


def minutes(when):
    """ISO date/time (UTC) -> minutes since 1970, the unit of the build's t_start."""
    return int(pd.Timestamp(when, tz="UTC").value // 60_000_000_000)


def window_t0(build, window_ids):
    """Minute of t0 (last observed minute) of the given windows."""
    w = LD._read_tab(Path(build) / "stageB" / "windows.parquet")[["window_id", "t_start"]].set_index("window_id")
    return w.loc[np.asarray(window_ids), "t_start"].to_numpy() + LD.OBS - 1


def subset(d, mask):
    """A loader split restricted to the windows in mask (every per-window array and the meta table)."""
    mask = np.asarray(mask, bool)
    n = len(mask)
    out = {}
    for k, v in d.items():
        if isinstance(v, pd.DataFrame):
            out[k] = v.loc[mask].reset_index(drop=True)
        elif isinstance(v, np.ndarray) and len(v) == n:
            out[k] = v[mask]
        else:
            out[k] = v
    return out


def past_frame(pos, obs, p0, th):
    """Observed past (n, OBS, 2) relative to the t0 position in the course frame (m), 0 where not available,
    and its availability (n, OBS) from the loader's causal observation."""
    ok = obs[:, :LD.OBS, LD.FEATURES.index("available")] > 0
    past = P3.rot(np.asarray(pos, np.float64) - p0[:, None, :], th)
    return np.where(ok[..., None], past, 0.0), ok


def states(x, w, ref_lat=None):
    """Per window, at t0: position (last report moved with the CV velocity, as stageD_field.window_state), course
    th (rad from east, as phase3.course), speed (m/min); the future (body) and the observed past (past, past_ok)
    relative to that position in the course frame, and in the loader frame (fut, cv, p0) for the errors."""
    obs, fut, pos, extra = LD.make_arrays(x, w)
    cv, th = P3.course(pos, extra["last_avail"], extra["p_age_s"])
    v = cv[:, 1] - cv[:, 0]
    p0 = v * (extra["p_age_s"] / 60.0)[:, None]
    t0r = LD.window_rows(x, w)[:, LD.OBS - 1]
    plat, plon = x["P_LAT"].to_numpy(float)[t0r], x["P_LON"].to_numpy(float)[t0r]
    lat = plat + np.degrees(p0[:, 1] / LD.R_EARTH)
    lon = plon + np.degrees(p0[:, 0] / (LD.R_EARTH * np.cos(np.radians(plat))))
    ref = float(np.mean(lat)) if ref_lat is None else ref_lat
    xy = np.stack([np.radians(lon) * LD.R_EARTH * np.cos(np.radians(ref)), np.radians(lat) * LD.R_EARTH], axis=1)
    body = P3.rot(fut.astype(np.float64) - p0[:, None, :], th)
    past, past_ok = past_frame(pos, obs, p0, th)
    return {"lat": lat, "lon": lon, "xy": xy, "th": th, "speed": np.linalg.norm(v, axis=1), "p0": p0, "body": body,
            "past": past, "past_ok": past_ok,
            "fut": fut.astype(np.float64), "cv": cv, "mmsi": w["mmsi"].to_numpy(), "ref_lat": ref,
            "t0": w["t_start"].to_numpy() + LD.OBS - 1, "t_end": w["t_start"].to_numpy() + LD.OBS + LD.PRED - 1}


def score(q, m, qi, mj):
    """Rank of a candidate: distance / radius + |Δcourse| / limit + |ln speed ratio| / ln limit (spec §12.11)."""
    d = np.linalg.norm(m["xy"][mj] - q["xy"][qi], axis=1)
    dc = np.degrees(np.abs((m["th"][mj] - q["th"][qi] + np.pi) % (2 * np.pi) - np.pi))
    with np.errstate(divide="ignore", invalid="ignore"):
        lr = np.abs(np.log(m["speed"][mj] / q["speed"][qi]))
    return d / CFG["radius_m"] + dc / CFG["course_deg"] + lr / np.log(CFG["speed_ratio"])


def _keys(ci, cj):
    return ci.astype(np.int64) * _OFF + (cj.astype(np.int64) + _OFF // 2)


def neighbours(q, m, cfg=CFG, gap_min=None, chunk=20_000):
    """(qi, mj): up to k memory windows per query that pass every limit, best score first. Grid of radius-sized
    cells, 3x3 cells searched per query. gap_min: only memory windows whose future ended >= gap_min minutes before
    the query's t0 (spec §12.12)."""
    r = cfg["radius_m"]
    mk = _keys(np.floor(m["xy"][:, 1] / r), np.floor(m["xy"][:, 0] / r))
    order = np.argsort(mk, kind="stable")
    sk = mk[order]
    out_q, out_m = [], []
    for a in range(0, len(q["xy"]), chunk):
        idx = np.arange(a, min(a + chunk, len(q["xy"])))
        qci, qcj = np.floor(q["xy"][idx, 1] / r), np.floor(q["xy"][idx, 0] / r)
        qs, ms = [], []
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                k = _keys(qci + di, qcj + dj)
                lo, hi = np.searchsorted(sk, k, "left"), np.searchsorted(sk, k, "right")
                c = hi - lo
                tot = int(c.sum())
                if not tot:
                    continue
                start = np.repeat(lo, c)
                within = np.arange(tot) - np.repeat(np.cumsum(c) - c, c)
                qs.append(np.repeat(idx, c))
                ms.append(order[start + within])
        if not qs:
            continue
        qi, mj = np.concatenate(qs), np.concatenate(ms)
        d = np.linalg.norm(m["xy"][mj] - q["xy"][qi], axis=1)
        dc = np.degrees(np.abs((m["th"][mj] - q["th"][qi] + np.pi) % (2 * np.pi) - np.pi))
        ok = ((d <= r) & (dc <= cfg["course_deg"]) & (m["speed"][mj] > 0) & (q["speed"][qi] > 0)
              & (m["mmsi"][mj] != q["mmsi"][qi]))
        if gap_min is not None:
            ok &= m["t_end"][mj] + gap_min <= q["t0"][qi]
        qi, mj = qi[ok], mj[ok]
        ok = np.abs(np.log(m["speed"][mj] / q["speed"][qi])) <= np.log(cfg["speed_ratio"]) + 1e-12
        qi, mj = qi[ok], mj[ok]
        s = score(q, m, qi, mj)
        o = np.lexsort((s, qi))
        qi, mj = qi[o], mj[o]
        first = np.searchsorted(qi, qi, "left")
        keep = np.arange(len(qi)) - first < cfg["k"]
        out_q.append(qi[keep])
        out_m.append(mj[keep])
    if not out_q:
        return np.zeros(0, int), np.zeros(0, int)
    return np.concatenate(out_q), np.concatenate(out_m)


def knn_predict(q, m, qi, mj, fallback):
    """knn_mean (n, PRED, 2) in the loader frame (fallback where a query has no neighbour) and knn_best FDE (NaN)."""
    n = len(q["th"])
    b = m["body"][mj].copy()
    b[..., 0] *= (q["speed"][qi] / m["speed"][mj])[:, None]
    ends = P3.rot(b[:, -1:, :], -q["th"][qi])[:, 0] + q["p0"][qi]
    fde = np.linalg.norm(ends - q["fut"][qi, -1], axis=1)
    cnt = np.bincount(qi, minlength=n).astype(float)
    s = np.zeros((n,) + b.shape[1:])
    np.add.at(s, qi, b)
    has = cnt > 0
    pred = np.array(fallback, dtype=np.float64, copy=True)
    pred[has] = P3.rot(s[has] / cnt[has, None, None], -q["th"][has]) + q["p0"][has, None, :]
    best = np.full(n, np.inf)
    np.minimum.at(best, qi, fde)
    best[~has] = np.nan
    return pred, best


def knn_eval(build, memory_build, manifest, split, gap_h, x, ev):
    """knn_mean on the headline windows of `split` (aligned with ev): memory = train windows of memory_build outside
    early stopping, neighbours as in `neighbours` (gap_h: memory ended >= gap_h hours before t0, None: no rule).
    Returns the memory / query windows, pairs, predictions and the wall-clock time of the states and of the search."""
    t0 = time.time()
    xm = BL.train_rows(memory_build, build, x)
    wm = split_windows(memory_build, manifest, "train")
    wm = wm[BL._hash01(wm["mmsi"].to_numpy()) >= 0.1].reset_index(drop=True)      # no early-stopping vessels
    wq = split_windows(build, manifest, split)
    wq = wq[wq["headline"] == 1].reset_index(drop=True)
    if not np.array_equal(wq["window_id"].to_numpy(), ev["meta"]["window_id"].to_numpy()):
        raise AssertionError("τα παράθυρα του query δεν ευθυγραμμίζονται με το load_split")
    m = states(xm, wm)
    q = states(x, wq, m["ref_lat"])
    t1 = time.time()
    qi, mj = neighbours(q, m, gap_min=None if gap_h is None else gap_h * 60)
    pred, best = knn_predict(q, m, qi, mj, q["cv"])
    return {"wm": wm, "wq": wq, "q": q, "qi": qi, "pred": pred, "best": best,
            "seconds_states": round(t1 - t0, 2), "seconds_search": round(time.time() - t1, 2)}


def boot_ci(d, groups, B=CFG["boot"], seed=0):
    """95% interval of the mean of d, resampling whole groups (vessels) with replacement."""
    g, inv = np.unique(np.asarray(groups), return_inverse=True)
    sums, cnt = np.bincount(inv, weights=d), np.bincount(inv).astype(float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(g), (B, len(g)))
    means = sums[pick].sum(1) / cnt[pick].sum(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# ---------------------------------------------------------------------------
def model_fde(pattern, build, field_dir, ev):
    """Per-window FDE (n, seeds) of phase3.py checkpoints; architecture from each checkpoint."""
    import torch
    dev = BL.device_info(torch)["device"]
    ids, cols, seeds = ev["meta"]["window_id"].to_numpy(), [], []
    for p in sorted(glob.glob(pattern)):
        model, ck = P3.load_checkpoint(p, dev)
        arch = ck["arch"]
        c = P3.load_field(Path(build) / field_dir / "field.parquet", ids, arch["channels"]) if arch["channels"] else None
        pred = P3.predict(P3.net_fn(model, dev), P3.prepare(ev, not arch["no_rotate"], c), not arch["no_cv"])
        cols.append(BL.errors(pred, ev["fut"])[1])
        seeds.append(int(ck["args"]["seed"]))
    if not cols:
        sys.exit(f"κανένα checkpoint: {pattern}")
    return np.stack(cols, axis=1), seeds


def summary(df):
    cols = [c for c in ("fde_cv", "fde_m0", "fde_final", "fde_knn_mean") if c in df]
    head = np.ones(len(df), bool)
    groups = {"all": head, "busy (hab_n>=0.5)": df["hab_n"].to_numpy() >= CFG["busy_hab_n"]}
    for s in ("tier_cv", "scene_group", "vessel_cat"):
        for v in sorted(df[s].astype(str).unique()):
            groups[f"{s}.{v}"] = df[s].astype(str).to_numpy() == v
    groups["easy & busy"] = groups["tier_cv.easy"] & groups["busy (hab_n>=0.5)"] if "tier_cv.easy" in groups else ~head
    out = {}
    for name, g in groups.items():
        cov = g & (df["n_nb"].to_numpy() > 0)
        r = {"n": int(g.sum()), "coverage": round(float(cov.sum() / max(g.sum(), 1)), 4)}
        r.update({c[4:]: round(float(df.loc[g, c].mean()), 2) if g.any() else None for c in cols})
        r["knn_best_covered"] = round(float(df.loc[cov, "fde_knn_best"].mean()), 2) if cov.any() else None
        if "fde_final" in df:
            r["final_covered"] = round(float(df.loc[cov, "fde_final"].mean()), 2) if cov.any() else None
        out[name] = r
    return out


def criteria(df):
    """The three conditions of spec §12.11 for one region (None without the final model)."""
    if "fde_final" not in df:
        return None
    cov = df["n_nb"].to_numpy() > 0
    hard = (df["tier_cv"].astype(str) == "hard").to_numpy() & cov
    eb = (df["tier_cv"].astype(str) == "easy").to_numpy() & (df["hab_n"].to_numpy() >= CFG["busy_hab_n"])
    best = float(df.loc[hard, "fde_knn_best"].mean()) if hard.any() else np.inf
    fin = float(df.loc[hard, "fde_final"].mean()) if hard.any() else np.nan
    d = (df["fde_knn_mean"] - df["fde_final"]).to_numpy()[eb]
    lo, hi = boot_ci(d, df["mmsi"].to_numpy()[eb]) if eb.any() else (np.nan, np.nan)
    return {"coverage": bool(cov.mean() >= CFG["min_cover"]),
            "best_hard": bool(best <= CFG["best_ratio"] * fin),
            "easy_busy": bool(eb.any() and hi < 0),
            "values": {"coverage": round(float(cov.mean()), 4), "knn_best_hard": round(best, 2),
                       "final_hard_covered": round(fin, 2), "easy_busy_n": int(eb.sum()),
                       "easy_busy_diff": round(float(d.mean()), 2) if eb.any() else None,
                       "easy_busy_ci95": [round(lo, 2), round(hi, 2)]}}


def knn_vs(df, name):
    """Per tier: knn_mean - model per seed (means over the tier's windows), their mean, SE and z (spec §12.12)."""
    cols = sorted(c for c in df if c.startswith(f"fde_{name}_s"))
    tiers = {"all": np.ones(len(df), bool)}
    tiers.update({t: (df["tier_cv"].astype(str) == t).to_numpy() for t in sorted(df["tier_cv"].astype(str).unique())})
    out = {}
    for t, g in tiers.items():
        d = np.array([df.loc[g, "fde_knn_mean"].mean() - df.loc[g, c].mean() for c in cols])
        se = float(np.std(d, ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")
        out[t] = {"diffs": [round(float(v), 2) for v in d], "mean": float(d.mean()), "se": se,
                  "z": float(d.mean() / se) if se > 0 else float("nan")}
    return out


def gate(crit):
    """Step 3 goes ahead only if all three conditions hold in >= 3 of the 4 regions."""
    ok = [all(c[k] for k in ("coverage", "best_hard", "easy_busy")) for c in crit]
    return {"regions_ok": int(sum(ok)), "of": len(ok), "pass": sum(ok) >= 3}


def judge(pattern, ref_dirs, max_easy_m=5.0):
    """Spec §12.13 criteria from phase5.py results (JSON + per-window files; shuffled / gate-off runs ignored) and
    the gap-24 h reference files of each region (fde_cv, fde_knn_mean, fde_m0_s<seed>: the M0 of that region).
    Headline windows; model seed s paired with M0 seed s. Criterion 1 counts only regions other than the training one."""
    runs = {}
    for f in sorted(glob.glob(pattern)):
        r = json.loads(Path(f).read_text(encoding="utf-8"))
        if r["args"].get("shuffle_memory") or r["args"].get("gate_off"):
            continue
        reg = Path(r["eval"]["build"]).name
        runs.setdefault(reg, {"in_domain": reg == Path(r["args"]["train_build"]).name, "files": {}})
        runs[reg]["files"][int(r["args"]["seed"])] = Path(f).with_name(r["tag"] + "_windows.parquet")
    out = {"regions": {}}
    for reg, v in sorted(runs.items()):
        refs = [Path(d) / f"ceiling_{reg}_vessel_val_gap24h.parquet" for d in ref_dirs]
        ref = pd.read_parquet(next(p for p in refs if p.exists()))
        seeds = sorted(s for s in v["files"] if f"fde_m0_s{s}" in ref)
        df = ref.copy()
        for s in seeds:
            w = pd.read_parquet(v["files"][s])
            w = w[w["headline"] == 1][["window_id", "fde"]].rename(columns={"fde": f"fde_m5_s{s}"})
            df = df.merge(w, on="window_id", how="inner", validate="one_to_one")
        if len(df) != len(ref):
            raise AssertionError(f"{reg}: {len(ref) - len(df)} παράθυρα αναφοράς χωρίς πρόβλεψη του μοντέλου")
        m5 = df[[f"fde_m5_s{s}" for s in seeds]].to_numpy()
        m0 = df[[f"fde_m0_s{s}" for s in seeds]].to_numpy()
        d = m5.mean(0) - m0.mean(0)
        se = float(np.std(d, ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")
        ci = boot_ci((m5 - m0).mean(1), df["mmsi"].to_numpy())
        easy = (df["tier_cv"].astype(str) == "easy").to_numpy()
        e = float(m5[easy].mean() - df.loc[easy, "fde_cv"].mean())
        r = {"in_domain": v["in_domain"], "seeds": seeds, "n": int(len(df)), "fde": round(float(m5.mean()), 2),
             "m0": round(float(m0.mean()), 2), "knn_mean": round(float(df["fde_knn_mean"].mean()), 2),
             "vs_m0": {"diffs": [round(float(x), 3) for x in d], "mean": round(float(d.mean()), 2), "se": round(se, 3),
                       "z": round(float(d.mean() / se), 1) if se > 0 else None, "vessel_boot_ci95": [round(ci[0], 2), round(ci[1], 2)]},
             "easy_minus_cv": round(e, 2)}
        r["c1"] = bool(se > 0 and d.mean() / se < -3)
        r["c2"] = bool(e <= max_easy_m)
        r["c3"] = bool(m5.mean() < df["fde_knn_mean"].mean() and d.mean() < 0)
        out["regions"][reg] = r
    tr = [r for r in out["regions"].values() if not r["in_domain"]]
    out["c1_transfer_pass"] = sum(r["c1"] for r in tr)
    out["c1"] = out["c1_transfer_pass"] >= 2
    out["c2"] = all(r["c2"] for r in out["regions"].values())
    out["c3"] = all(r["c3"] for r in out["regions"].values())
    out["pass"] = out["c1"] and out["c2"] and out["c3"]
    return out


def _paired(a, b):
    """a, b: {seed: mean FDE}; difference per common seed, mean, SE, z."""
    seeds = sorted(set(a) & set(b))
    d = np.array([a[s] - b[s] for s in seeds])
    se = float(np.std(d, ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")
    return {"seeds": seeds, "diffs": [round(float(x), 2) for x in d], "mean": round(float(d.mean()), 2) if len(d) else None,
            "se": round(se, 3), "z": round(float(d.mean() / se), 1) if se > 0 else None}


def judge4(mem_glob, ft_glob, ref_regional, ref_socal, n_crit=7.0):
    """Spec §12.14: per region and N days of target data, phase5.py with an N-day memory (memory), the SoCal M0
    fine-tuned on the same days (finetune) and an M0 trained on them from scratch (scratch); headline windows from
    the cutoff on, paired seed with seed. References on the same windows: M0 of the region (all days), SoCal M0 and
    SoCal final. Criterion: at N = n_crit, memory - finetune z < -3 in >= 2 regions. Descriptive: 95% interval of
    memory - finetune per window (mean over common seeds), resampling whole vessels."""
    runs = {}
    for f in sorted(glob.glob(mem_glob)):
        r = json.loads(Path(f).read_text(encoding="utf-8"))
        if r["args"].get("shuffle_memory") or r["args"].get("gate_off") or not r["args"].get("eval_from"):
            continue
        n = r["memory"]["meta"]["config"].get("memory_days")
        runs.setdefault(Path(r["eval"]["build"]).name, []).append(
            ("memory", "all" if n is None else f"{n:g}", int(r["args"]["seed"]), Path(f).with_name(r["tag"] + "_windows.parquet")))
    for f in sorted(glob.glob(ft_glob)):
        r = json.loads(Path(f).read_text(encoding="utf-8"))
        runs.setdefault(Path(r["eval"]["build"]).name, []).append(
            (r["mode"], f"{r['args']['days']:g}", int(r["args"]["seed"]), Path(f).with_name(r["tag"] + "_windows.parquet")))
    out = {"regions": {}}
    for reg, rs in sorted(runs.items()):
        ids, fde, per, mmsi = None, {}, {}, None
        for kind, n, seed, path in rs:
            w = pd.read_parquet(path)
            w = w[w["headline"] == 1].sort_values("window_id")
            if ids is None:
                ids, mmsi = w["window_id"].to_numpy(), w["mmsi"].to_numpy()
            elif not np.array_equal(ids, w["window_id"].to_numpy()):
                raise AssertionError(f"{reg}: {path.name} αξιολογήθηκε σε άλλα παράθυρα")
            fde.setdefault(n, {}).setdefault(kind, {})[seed] = float(w["fde"].mean())
            per.setdefault(n, {}).setdefault(kind, {})[seed] = w["fde"].to_numpy()
        curve = {}
        for n, kinds in sorted(fde.items(), key=lambda t: (t[0] == "all", float(t[0]) if t[0] != "all" else 0)):
            c = {k: round(float(np.mean(list(v.values()))), 2) for k, v in kinds.items()}
            if "memory" in kinds and "finetune" in kinds:
                c["mem_vs_ft"] = _paired(kinds["memory"], kinds["finetune"])
                pm, pf = per[n]["memory"], per[n]["finetune"]
                d = np.mean([pm[s] - pf[s] for s in c["mem_vs_ft"]["seeds"]], axis=0)
                c["mem_vs_ft"]["vessel_boot_ci95"] = [round(v, 1) for v in boot_ci(d, mmsi)]
            if "memory" in kinds and "scratch" in kinds:
                c["mem_vs_scratch"] = _paired(kinds["memory"], kinds["scratch"])
            curve[n] = c
        ref = {}
        for name, d, col in (("m0_region_all_days", ref_regional, "fde_m0_s"), ("m0_socal", ref_socal, "fde_m0_s"),
                             ("final_socal", ref_socal, "fde_final")):
            pth = Path(d) / f"ceiling_{reg}_vessel_val_gap24h.parquet"
            if pth.exists():
                t = pd.read_parquet(pth).set_index("window_id").loc[ids]
                cols = [c for c in t.columns if c.startswith(col)]
                ref[name] = round(float(t[cols].to_numpy().mean()), 2) if cols else None
        out["regions"][reg] = {"n": int(len(ids)), "curve": curve, "ref": ref}
    key = f"{n_crit:g}"
    out["c_n7"] = sum(1 for r in out["regions"].values()
                      if (r["curve"].get(key, {}).get("mem_vs_ft") or {}).get("z") is not None
                      and r["curve"][key]["mem_vs_ft"]["z"] < -3)
    out["pass"] = out["c_n7"] >= 2
    return out


# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", default=None, help="build του query (και της μνήμης, εκτός από --memory_build)")
    ap.add_argument("--memory_build", default=None)
    ap.add_argument("--manifest", default="vessel")
    ap.add_argument("--split", default="val")
    ap.add_argument("--field_dir", default="stageD", help="πεδίο για το τελικό μοντέλο και το hab_n (μεταφορά: stageD_hab)")
    ap.add_argument("--m0", default=None, help="glob checkpoints του M0")
    ap.add_argument("--final", default=None, help="glob checkpoints του τελικού (ξηρά + συνήθεια)")
    ap.add_argument("--memory_gap_h", type=float, default=None,
                    help="μνήμη μόνο από παράθυρα που τελείωσαν ≥ τόσες ώρες πριν από το t0 του query (§12.12)")
    ap.add_argument("--out_dir", default="reports/phase5")
    ap.add_argument("--gate", default=None, help="glob των JSON των τεσσάρων περιοχών: μόνο ετυμηγορία")
    ap.add_argument("--judge", default=None, help="glob των JSON του phase5.py: κριτήρια του §12.13")
    ap.add_argument("--judge4", default=None, help="glob των JSON του phase5.py με --eval_from: κρίση του §12.14")
    ap.add_argument("--ft", default="reports/phase5_ft/*.json", help="με --judge4: JSON του phase5_finetune.py")
    ap.add_argument("--ref_dirs", default="reports/phase5_regional,reports/phase5",
                    help="φάκελοι με τα ceiling_<build>_vessel_val_gap24h.parquet (M0 της περιοχής), κατά προτεραιότητα")
    a = ap.parse_args(argv)
    if a.judge4:
        reg_dir, soc_dir = a.ref_dirs.split(",")
        j = judge4(a.judge4, a.ft, reg_dir, soc_dir)
        for reg, r in j["regions"].items():
            print(f"  {reg} (n={r['n']:,}) | αναφορές: {r['ref']}")
            for n, c in r["curve"].items():
                print(f"    N={n:<4} " + " | ".join(f"{k} {v}" for k, v in c.items() if not isinstance(v, dict))
                      + "".join(f" | {k} {v['mean']:+} ± {v['se']} (z {v['z']})"
                                  + (f" CI ανά πλοίο {v['vessel_boot_ci95']}" if "vessel_boot_ci95" in v else "")
                                  for k, v in c.items() if isinstance(v, dict)))
        print(f"[phase5] §12.14: μνήμη − fine-tuning στις 7 μέρες, z < −3 σε {j['c_n7']} περιοχές → "
              f"{'ΠΕΡΝΑ' if j['pass'] else 'ΔΕΝ ΠΕΡΝΑ'}")
        Path(a.out_dir).mkdir(parents=True, exist_ok=True)
        (Path(a.out_dir) / "judge_step4.json").write_text(json.dumps(j, indent=2, ensure_ascii=False), encoding="utf-8")
        return j
    if a.judge:
        j = judge(a.judge, a.ref_dirs.split(","))
        for reg, r in j["regions"].items():
            print(f"  {reg:<28}{' (εκπαίδευση)' if r['in_domain'] else ''} n={r['n']:,} | Φ5 {r['fde']} | M0 {r['m0']} | "
                  f"knn {r['knn_mean']} | Φ5 − M0 {r['vs_m0']['mean']:+.1f} ± {r['vs_m0']['se']:.1f} (z {r['vs_m0']['z']}, "
                  f"CI ανά πλοίο {r['vs_m0']['vessel_boot_ci95']}) | easy − CV {r['easy_minus_cv']:+.1f} | "
                  f"κ1 {r['c1']} κ2 {r['c2']} κ3 {r['c3']}")
        print(f"[phase5] §12.13: κ1 {j['c1_transfer_pass']}/3 → {j['c1']} | κ2 {j['c2']} | κ3 {j['c3']} → "
              f"{'ΠΕΡΝΑ' if j['pass'] else 'ΔΕΝ ΠΕΡΝΑ'}")
        Path(a.out_dir).mkdir(parents=True, exist_ok=True)
        (Path(a.out_dir) / "judge_step3.json").write_text(json.dumps(j, indent=2, ensure_ascii=False), encoding="utf-8")
        return j
    if a.gate:
        files = sorted(glob.glob(a.gate))
        g = gate([json.loads(Path(f).read_text(encoding="utf-8"))["criteria"] for f in files])
        print(f"[phase5] πύλη βήματος 2: {g['regions_ok']}/{g['of']} περιοχές → {'ΠΕΡΝΑ' if g['pass'] else 'ΔΕΝ ΠΕΡΝΑ'}")
        return g
    if not a.build:
        sys.exit("--build ή --gate")
    if a.split == "test":
        sys.exit("βήμα 2: μόνο val· το test αξιολογείται μία φορά, στο βήμα 6")
    if Path(a.build).name.startswith("sf_") or (a.memory_build and Path(a.memory_build).name.startswith("sf_")):
        sys.exit("sf: καθαρό test, κανένα μοντέλο ή μνήμη πριν από το βήμα 6 (handoff_new §8)")
    mb = a.memory_build or a.build
    tag = (f"ceiling_{Path(a.build).name}_{a.manifest}_{a.split}" + (f"_mem{Path(mb).name}" if mb != a.build else "")
           + (f"_gap{a.memory_gap_h:g}h" if a.memory_gap_h is not None else ""))
    print(f"[phase5] {tag}")

    x = LD.load_rows(a.build, BL.shore_dir_of(a.build))
    ev = LD.load_split(a.build, a.manifest, a.split, headline_only=True, x=x)
    k = knn_eval(a.build, mb, a.manifest, a.split, a.memory_gap_h, x, ev)
    wm, wq, q, qi, pred, best = k["wm"], k["wq"], k["q"], k["qi"], k["pred"], k["best"]
    print(f"  μνήμη: {len(wm):,} παράθυρα, {wm['mmsi'].nunique():,} πλοία | query: {len(wq):,} | ζεύγη: {len(qi):,}")

    meta = ev["meta"]
    f = pd.read_parquet(Path(a.build) / a.field_dir / "field.parquet", columns=["window_id", "hab_n"]).set_index("window_id")
    df = pd.DataFrame({"window_id": meta["window_id"].to_numpy(), "mmsi": meta["mmsi"].to_numpy(),
                       "tier_cv": meta["tier_cv"].to_numpy(),
                       "scene_group": meta["scene_group"].to_numpy() if "scene_group" in meta else "n/a",
                       "vessel_cat": meta["vessel_cat"].to_numpy() if "vessel_cat" in meta else "n/a",
                       "hab_n": f.loc[meta["window_id"].to_numpy(), "hab_n"].to_numpy(),
                       "n_nb": np.bincount(qi, minlength=len(wq)),
                       "fde_cv": BL.errors(q["cv"], ev["fut"])[1], "fde_knn_mean": BL.errors(pred, ev["fut"])[1],
                       "fde_knn_best": best})
    seeds = {}
    for name, pat in (("m0", a.m0), ("final", a.final)):
        if pat:
            e, seeds[name] = model_fde(pat, a.build, a.field_dir, ev)
            for j, s in enumerate(seeds[name]):
                df[f"fde_{name}_s{s}"] = e[:, j]
            df[f"fde_{name}"] = e.mean(1)

    res = {"tag": tag, "version": VERSION, "cfg": CFG, "args": vars(a), "seeds": seeds,
           "versions": {"loader": LD.LOADER_VERSION, "baselines": BL.BASELINES_VERSION, "phase3": P3.PHASE3_VERSION,
                        "python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__},
           "memory": {"build": mb, "n_windows": int(len(wm)), "n_vessels": int(wm["mmsi"].nunique()),
                      "mmsi": sorted(int(v) for v in wm["mmsi"].unique())},
           "query": {"build": a.build, "manifest": a.manifest, "split": a.split, "n": int(len(wq))},
           "strata": summary(df), "criteria": criteria(df),
           "knn_vs": {n: knn_vs(df, n) for n in ("m0", "final") if f"fde_{n}" in df}}
    try:
        res["commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        res["commit"] = None
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / f"{tag}.parquet", index=False)
    (out / f"{tag}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    for name, r in res["strata"].items():
        if name in ("all", "busy (hab_n>=0.5)", "easy & busy") or name.startswith("tier_cv"):
            print(f"  {name:<20} n={r['n']:>8,} κάλυψη {r['coverage']:.0%} | "
                  + " | ".join(f"{k} {v}" for k, v in r.items() if k not in ("n", "coverage")))
    for n, r in res["knn_vs"].items():
        print(f"  knn_mean − {n}: " + " | ".join(f"{t} {v['mean']:+.1f} ± {v['se']:.1f} (z {v['z']:+.1f})" for t, v in r.items()))
    if res["criteria"]:
        print(f"  κριτήρια: {res['criteria']}")
    print(f"[phase5] → {out / (tag + '.json')}")
    return res


if __name__ == "__main__":
    main()
