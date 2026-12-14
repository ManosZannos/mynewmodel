#!/usr/bin/env python3
"""
envship_run.py — Φάση 5, βήμα 5β: M0 και μοντέλο μνήμης (phase5_agree) στο Track A του EnvShip, με το πρωτόκολλό
τους (εκπαίδευση στο train τους, αξιολόγηση στο val τους· το test μόνο με --load_model, βήμα 5γ). spec §12.16.

  μετατροπή   κάθε 3ο σημείο των 20 s → 10 + 10 σημεία του λεπτού, είσοδος του loader μας (FEATURES, SCALES):
              SOG/COG από τις στήλες τους, gap_imp = σημαία παρεμβολής τους, τελευταία αναφορά = τελευταίο σημείο
              (ηλικία 0), όλα τα σημεία του παρελθόντος διαθέσιμα (όπως στα μοντέλα τους)
  μνήμη       --build_memory: bank από το train τους (χωρίς τα πλοία του early stopping), ευρετήριο για κάθε split
              στη μορφή του stageF (stageF_<split>/), θέση από τα anchors, γείτονες phase5_ceiling.neighbours σε
              ζώνες πλάτους 1°, G = 24 h πάνω στο hist_end_ts / pred_end_ts
  αξιολόγηση  πρόβλεψη στα λεπτά, γραμμική παρεμβολή στα 20 s (από το 0 στο t0), ADE/FDE όπως το eval/metrics.py
              τους· δίπλα Dead Reckoning, CV και το κόστος της παρεμβολής (το πραγματικό μέλλον από τα λεπτά)
  --judge     μνήμη − M0, ADE στα 20 s, ζευγαρωτά ανά seed, ανά πηγή (κριτήριο z < −3 = E2)· στο test και E1:
              ADE μνήμης (μέσος seeds) < καλύτερου δημοσιευμένου (TARGETS) και, όπου το paper δίνει DR, λόγος
              ADE / DR μας < δημοσιευμένο / DR του paper (spec §12.21)
  στρώματα    όπως το eval/metrics.py τους: prefix ADE 3 / 6 min, ADE ανά difficulty_tier
              (reports/<split>_selected_metadata.csv) και scene_type (context/augmented/<split>/part-000.csv.gz)·
              --strata: μόνο Dead Reckoning / CV ανά στρώμα (χωρίς μοντέλο, επιτρέπεται και στο test)

    python envship_run.py --source noaa --build_memory
    python envship_run.py --source noaa --model m0 --seed 0
    python envship_run.py --source noaa --model agree --seed 0
    python envship_run.py --judge "reports/envship/es_*_val_s?.json"
    python envship_run.py --source dma --split test --strata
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
import envship_inspect as E
import loader as LD
import phase3 as P3
import phase5_ceiling as C

VERSION = "envship-run-v0.4"      # v0.4: cross-source runs (model of one source, memory and data of another,
#   spec §12.30): own file names and judge key "train→source", no E1, Z2 against the published zero-shot numbers;
# v0.3: --judge on test: E1 (spec §12.21); v0.2: strata of EnvShip eval/metrics.py, --strata
MIN = np.arange(2, 30, 3)               # 20 s indices of the minute points (−9 … 0 min; +1 … +10 min)
M0_ARCH = {"encoder": "tcn", "hidden": 128, "no_cv": False, "no_rotate": False, "channels": [],
           "shuffle_train": False, "loss": "huber", "field_dir": None, "n_ctx": 0}


def _arr(t, col, n, default=0.0):
    if col not in t:
        return np.full((len(t), n), default)
    return np.array([json.loads(v) for v in t[col]], dtype=np.float64)


def _minutes(ts):
    return (pd.to_datetime(ts, utc=True).astype("int64") // 60_000_000_000).to_numpy()


def to_loader(t, a):
    """EnvShip rows -> a loader split (causal FEATURES on the minute grid, origin = the last history point)."""
    n, S, ST = len(t), LD.SCALES["pos_m"], LD.SCALES["step_m"]
    h, f = a["hist"][:, MIN], a["fut"][:, MIN]
    sog = np.nan_to_num(a["sog"][:, MIN])
    cs, cc = _arr(t, "hist_cog_sin_json", 30)[:, MIN], _arr(t, "hist_cog_cos_json", 30)[:, MIN]
    cv = np.isfinite(cs) & np.isfinite(cc)
    cs, cc = np.where(cv, cs, 0.0), np.where(cv, cc, 0.0)
    gi = _arr(t, "hist_interp_json", 30)[:, MIN]
    d = np.diff(h, axis=1, prepend=h[:, :1])
    obs = np.stack([h[..., 0] / S, h[..., 1] / S, d[..., 0] / ST, d[..., 1] / ST, sog / LD.SCALES["sog_kn"], cs, cc,
                    cv.astype(float), gi, np.ones((n, LD.OBS)),
                    np.broadcast_to((LD.OBS - 1 - np.arange(LD.OBS)).astype(float), (n, LD.OBS))], axis=-1)
    tok = np.stack([np.zeros(n), np.zeros(n), -h[:, -1, 0] / ST, -h[:, -1, 1] / ST, sog[:, -1] / LD.SCALES["sog_kn"],
                    cs[:, -1], cc[:, -1], cv[:, -1].astype(float), np.zeros(n), np.ones(n), np.zeros(n)], axis=-1)
    meta = pd.DataFrame({"window_id": np.arange(n), "sample_id": t["sample_id"].to_numpy(),
                         "mmsi": t["mmsi"].to_numpy().astype(np.int64), "p_age_s": 0.0, "last_avail": LD.OBS - 1,
                         "headline": 1, "t0": _minutes(t["hist_end_ts"]), "t_end": _minutes(t["pred_end_ts"])})
    return {"obs": np.concatenate([obs, tok[:, None]], axis=1).astype(np.float32), "pos": h.astype(np.float32),
            "fut": f.astype(np.float32), "fut20": a["fut"], "meta": meta, "features": LD.FEATURES,
            "hist20": a["hist"], "sog20": a["sog"]}


def load(root, src, split):
    t, a = E.read_split(Path(root) / src / split / "part-000.csv.gz")
    d = to_loader(t, a)
    anc = Path(root) / src / "anchors" / f"{split}_anchors.csv"
    if anc.exists():
        an = pd.read_csv(anc, usecols=["sample_id", "anchor_lat", "anchor_lon"]).set_index("sample_id")
        miss = ~d["meta"]["sample_id"].isin(an.index)
        if miss.any():
            raise AssertionError(f"{anc}: λείπουν {int(miss.sum())} παράθυρα")
        d["meta"]["lat"] = an.loc[d["meta"]["sample_id"], "anchor_lat"].to_numpy()
        d["meta"]["lon"] = an.loc[d["meta"]["sample_id"], "anchor_lon"].to_numpy()
    return d


def to_20s(pred_min):
    """(n, 10, 2) minute points -> (n, 30, 2) at 20 s, linear from the origin at t0."""
    tm = np.arange(0, LD.PRED + 1)
    t20 = np.arange(1, 31) / 3.0
    full = np.concatenate([np.zeros_like(pred_min[:, :1]), pred_min], axis=1)
    return np.stack([np.stack([np.interp(t20, tm, w[:, k]) for k in range(2)], -1) for w in full])


def labels(root, src, split, sample_id):
    """Strata labels of EnvShip's own evaluation (eval/dataset.py, eval/context_dataset.py): difficulty_tier from
    reports/<split>_selected_metadata.csv, scene_type from context_v1/augmented (kept as <src>/context/augmented).
    A missing file gives no column."""
    lab = pd.DataFrame(index=pd.Index(np.asarray(sample_id), name="sample_id"))
    for col, f in (("difficulty_tier", Path(root) / src / "reports" / f"{split}_selected_metadata.csv"),
                   ("scene_type", Path(root) / src / "context" / "augmented" / split / "part-000.csv.gz")):
        if f.exists():
            s = pd.read_csv(f, usecols=["sample_id", col]).set_index("sample_id")[col]
            miss = ~lab.index.isin(s.index)
            if miss.any():
                raise AssertionError(f"{f}: λείπουν {int(miss.sum())} παράθυρα")
            lab[col] = s.loc[lab.index].to_numpy()
    return lab


def strata(err, lab):
    """EnvShip eval/metrics.py: prefix ADE at 3 and 6 min (first 9 / 18 points of 20 s), ADE per tier and scene."""
    out = {"ADE_3min": round(float(err[:, :9].mean()), 2), "ADE_6min": round(float(err[:, :18].mean()), 2)}
    for col in ("difficulty_tier", "scene_type"):
        if col in lab:
            v = lab[col].astype(str).to_numpy()
            for c in sorted(set(v)):
                m = v == c
                out[f"ADE_{c}"], out[f"n_{c}"] = round(float(err[m].mean()), 2), int(m.sum())
    return out


def reference_strata(root, src, split, out_dir):
    """--strata: Dead Reckoning and CV per stratum (no model; a check of the labels against their Table 3)."""
    ev = load(root, src, split)
    lab = labels(root, src, split, ev["meta"]["sample_id"])
    gt = ev["fut20"]
    res = {"source": src, "split": split, "version": VERSION, "labels": list(lab.columns)}
    for name, pred in (("dead_reckoning", E.dead_reckoning(ev["hist20"], ev["sog20"])),
                       ("cv_w5", E.constant_velocity(ev["hist20"]))):
        err = np.linalg.norm(pred - gt, axis=-1)
        res[name] = {"ADE": round(float(err.mean()), 2), "FDE": round(float(err[:, -1].mean()), 2), **strata(err, lab)}
        print(f"  [{src}/{split}] {name}: {res[name]}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"es_{src}_reference_{split}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


# ---------------------------------------------------------------------------
def states(d):
    """Per window at t0 (= the anchor): course and speed of our causal CV, future and past in the course frame."""
    p = P3.prepare(d)
    v = p["cv"][:, 1] - p["cv"][:, 0]
    p0 = np.zeros_like(v)
    past, ok = C.past_frame(d["pos"], d["obs"], p0, p["th"])
    m = d["meta"]
    return {"lat": m["lat"].to_numpy(float), "lon": m["lon"].to_numpy(float), "th": p["th"],
            "speed": np.linalg.norm(v, axis=1), "body": P3.rot(d["fut"].astype(np.float64), p["th"]),
            "past": past, "past_ok": ok, "mmsi": m["mmsi"].to_numpy(), "t0": m["t0"].to_numpy(),
            "t_end": m["t_end"].to_numpy()}


def band_neighbours(q, m, gap_min):
    """phase5_ceiling.neighbours in 1° latitude bands (equirectangular around each band's centre; the memory of a
    band includes a 0.01° margin), so that distances stay metric over a source that spans a continent."""
    qb = np.floor(q["lat"])
    qs, ms = [], []
    for b in np.unique(qb):
        qi_ = np.flatnonzero(qb == b)
        mi_ = np.flatnonzero((m["lat"] >= b - 0.01) & (m["lat"] < b + 1.01))
        if not len(mi_):
            continue
        c = np.cos(np.radians(b + 0.5))

        def sub(s, i):
            return {**{k: s[k][i] for k in ("th", "speed", "mmsi", "t0", "t_end")},
                    "xy": np.stack([np.radians(s["lon"][i]) * LD.R_EARTH * c, np.radians(s["lat"][i]) * LD.R_EARTH], 1)}
        a, j = C.neighbours(sub(q, qi_), sub(m, mi_), gap_min=gap_min)
        qs.append(qi_[a]); ms.append(mi_[j])
    if not qs:
        return np.zeros(0, int), np.zeros(0, int)
    qi, mj = np.concatenate(qs), np.concatenate(ms)
    o = np.argsort(qi, kind="stable")
    return qi[o], mj[o]


def build_memory(root, src, gap_h=24.0):
    tr = load(root, src, "train")
    keep = BL._hash01(tr["meta"]["mmsi"].to_numpy()) >= 0.1
    m = {k: v[keep] for k, v in states(tr).items()}
    out = {}
    for sp in E.SPLITS:
        d = tr if sp == "train" else load(root, src, sp)
        q = states(d)
        qi, mj = band_neighbours(q, m, gap_h * 60)
        n, k = len(q["th"]), C.CFG["k"]
        slot = np.arange(len(qi)) - np.searchsorted(qi, qi, "left")
        nb = np.full((n, k), -1, np.int32)
        nb[qi, slot] = mj
        lat = np.radians(q["lat"][qi])
        dist = LD.R_EARTH * np.hypot(np.radians(m["lat"][mj]) - lat,
                                     (np.radians(m["lon"][mj]) - np.radians(q["lon"][qi])) * np.cos(lat))
        dc = np.degrees(np.abs((m["th"][mj] - q["th"][qi] + np.pi) % (2 * np.pi) - np.pi))
        feats = {c: np.zeros((n, k), np.float32) for c in ("d", "dc", "lr")}
        for c, v in zip(("d", "dc", "lr"), (dist, dc, np.log(m["speed"][mj] / q["speed"][qi]))):
            feats[c][qi, slot] = v
        o = Path(root) / src / f"stageF_{sp}"
        o.mkdir(parents=True, exist_ok=True)
        np.savez(o / "bank.npz", window_id=np.flatnonzero(keep), mmsi=m["mmsi"], t_end=m["t_end"],
                 speed=m["speed"].astype(np.float32), body=m["body"].astype(np.float32),
                 past=m["past"].astype(np.float32), past_ok=m["past_ok"])
        np.savez(o / "index.npz", window_id=d["meta"]["window_id"].to_numpy(), mmsi=q["mmsi"], t0=q["t0"],
                 speed=q["speed"].astype(np.float32), th=q["th"].astype(np.float32), nb=nb, **feats)
        cov = int((nb[:, 0] >= 0).sum())
        meta = {"version": VERSION, "source": src, "split": sp, "gap_h": gap_h, "memory": int(keep.sum()),
                "dropped_early_stop": int((~keep).sum()), "queries": n, "with_neighbour": cov, "pairs": int(len(qi))}
        (o / "stageF_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"[envship] {src}/{sp}: μνήμη {meta['memory']:,} (+{meta['dropped_early_stop']:,} early stopping) | "
              f"query {n:,}, με γείτονα {cov / max(n, 1):.1%} | ζεύγη {len(qi):,}")
        out[sp] = meta
    return out


# ---------------------------------------------------------------------------
# E1 (spec §12.21): best published Track A ADE anywhere in the paper (Table 3, §5.1, Table 5) and the paper's DR
TARGETS = {"dma": (85.5, 91.6), "noaa": (91.7, 106.5), "piraeus": (142.1, None), "norway": (108.4, 108.4)}
ZS_TARGETS = {("dma", "noaa"): 101.5}   # best published zero-shot ADE, EnvShip v2 §6.1 (TCN, DMA → NOAA)


def run_tag(source, kind, split, seed, train_source=None):
    """File stem of a run; a model trained on another source gets its own name, so in-domain results are kept."""
    pre = source if train_source in (None, source) else f"{train_source}2{source}"
    return f"es_{pre}_{kind}_{split}_s{seed}"


def judge(pattern):
    runs = {}
    for f in sorted(glob.glob(pattern)):
        r = json.loads(Path(f).read_text(encoding="utf-8"))
        tr = r.get("train_source") or r["source"]
        key = r["source"] if tr == r["source"] else f"{tr}→{r['source']}"
        runs.setdefault(key, {}).setdefault(r["model"], {})[int(r["seed"])] = r
    out = {}
    for src, ms in sorted(runs.items()):
        if not {"m0", "agree"} <= set(ms):
            continue
        ade = {k: {s: r["metrics"]["ADE"] for s, r in v.items()} for k, v in ms.items()}
        o = out[src] = C._paired(ade["agree"], ade["m0"])
        o["pass"] = o["z"] is not None and o["z"] < -3
        print(f"  {src}: μνήμη − M0 (ADE) {o['mean']:+} ± {o['se']} (z {o['z']}) → {'ΠΕΡΝΑ' if o['pass'] else 'ΔΕΝ ΠΕΡΝΑ'}")
        if {r.get("split", "val") for v in ms.values() for r in v.values()} != {"test"}:
            continue
        if "→" in src:
            zt = ZS_TARGETS.get(tuple(src.split("→")))
            a_mean = float(np.mean([r["metrics"]["ADE"] for r in ms["agree"].values()]))
            o["Z2"] = {"ade": round(a_mean, 2), "target": zt, "pass": None if zt is None else bool(a_mean < zt)}
            print(f"  {src}: Z2 ADE {o['Z2']['ade']} (δημοσιευμένο zero-shot {zt}) → {o['Z2']['pass']}")
            continue
        if src not in TARGETS:
            continue
        ag = list(ms["agree"].values())
        a_mean = float(np.mean([r["metrics"]["ADE"] for r in ag]))
        dr = ag[0]["reference"]["dead_reckoning"][0]
        best, dr_paper = TARGETS[src]
        e1 = {"seeds": sorted(ms["agree"]), "ade": round(a_mean, 2), "target": best, "dr": dr,
              "ratio": round(a_mean / dr, 4), "ratio_published": round(best / dr_paper, 4) if dr_paper else None}
        e1["pass"] = bool(a_mean < best and (dr_paper is None or e1["ratio"] < e1["ratio_published"]))
        keys = sorted({k for r in ag if "strata" in r for k in r["strata"] if k.startswith("ADE_")})
        e1["strata"] = {k: round(float(np.mean([r["strata"][k] for r in ag])), 2) for k in keys}
        o["E2"], o["E1"] = o.pop("pass"), e1
        print(f"  {src}: E1 ADE {e1['ade']} (στόχος < {best}) | λόγος προς DR {e1['ratio']} "
              f"(δημοσιευμένος {e1['ratio_published']}) → {'ΠΕΡΝΑ' if e1['pass'] else 'ΔΕΝ ΠΕΡΝΑ'} | στρώματα {e1['strata']}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/envship")
    ap.add_argument("--source", default="noaa")
    ap.add_argument("--build_memory", action="store_true")
    ap.add_argument("--judge", default=None)
    ap.add_argument("--strata", action="store_true", help="μόνο DR / CV ανά στρώμα του EnvShip (χωρίς μοντέλο)")
    ap.add_argument("--model", choices=("m0", "agree"), default="m0")
    ap.add_argument("--split", default="val")
    ap.add_argument("--load_model", default=None)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--lr_patience", type=int, default=3)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", default="reports/envship")
    a = ap.parse_args(argv)
    if a.build_memory:
        return build_memory(a.root, a.source)
    if a.judge:
        return judge(a.judge)
    if a.strata:
        return reference_strata(a.root, a.source, a.split, a.out_dir)
    if a.split != "val" and not a.load_model:
        sys.exit("η εκπαίδευση αξιολογεί μόνο σε val· το test θέλει --load_model (βήμα 5γ, χωριστό)")
    a.no_cv, a.loss = False, "huber"
    import torch
    import phase5 as P5
    import phase5_agree as A
    dev = BL.device_info(torch)
    device = dev["device"]
    src_dir = Path(a.root) / a.source
    if a.load_model:
        ck = torch.load(a.load_model, map_location=device)
        kind, arch, seed = ck["model"], ck["arch"], ck["args"]["seed"]
        train_source = ck["args"].get("source", a.source)
    else:
        kind, seed, train_source = a.model, a.seed, a.source
        arch = dict(M0_ARCH) if kind == "m0" else {"hidden": 128, "k": C.CFG["k"], "memory_dir": "stageF_train",
                                                   "corrupt": A.CORRUPT}
    model = (P3.make_net(arch) if kind == "m0" else A.make_model(arch)).to(device)
    tag = run_tag(a.source, kind, a.split, seed, train_source)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(f"[envship] {tag} | συσκευή: {device}" + (f" ({dev['gpu']})" if dev["gpu"] else " — ΧΩΡΙΣ GPU"))
    res = {"tag": tag, "source": a.source, "train_source": train_source, "model": kind, "seed": seed, "split": a.split, "arch": arch,
           "args": {**vars(a), "seed": seed}, "device": dev,
           "versions": {"envship_run": VERSION, "phase3": P3.PHASE3_VERSION, "loader": LD.LOADER_VERSION,
                        "phase5_agree": A.VERSION, "envship_inspect": E.VERSION, "torch": torch.__version__,
                        "numpy": np.__version__, "pandas": pd.__version__, "python": sys.version.split()[0]}}
    try:
        res["commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        res["commit"] = None
    if a.load_model:
        model.load_state_dict(ck["state"])
        res["model_path"], res["n_params"] = a.load_model, ck["n_params"]
    else:
        tr = load(a.root, a.source, "train")
        esm = BL._hash01(tr["meta"]["mmsi"].to_numpy()) < 0.1
        p = P3.prepare(tr)
        if kind == "agree":
            p["c"] = A.memory_context(str(src_dir), tr, p, "stageF_train")
        tr_p, es_p = ({k: v[m] for k, v in p.items()} for m in (~esm, esm))
        hook = A.corrupt(tr_p, arch, seed) if kind == "agree" else {}
        if kind == "agree":
            model.set_bank(np.load(src_dir / "stageF_train" / "bank.npz"))
        a.seed = seed
        model, info = P3.train(model, tr_p, es_p, a, device)
        res["train"] = {**info, **hook, "n_train": int(len(tr_p["x"])), "n_early_stop": int(len(es_p["x"]))}
        res["n_params"] = sum(q.numel() for q in model.parameters())
        res["model_path"] = str(out / f"{tag}.pt")
        torch.save({"state": model.state_dict(), "arch": arch, "args": res["args"], "n_params": res["n_params"],
                    "model": kind, "version": VERSION}, res["model_path"])

    ev = load(a.root, a.source, a.split)
    pv = P3.prepare(ev)
    g = np.zeros(len(pv["x"]))
    nnb = np.zeros(len(pv["x"]), int)
    if kind == "agree":
        mdir = f"stageF_{a.split}"
        pv["c"] = A.memory_context(str(src_dir), ev, pv, mdir)
        model.set_bank(np.load(src_dir / mdir / "bank.npz"))
        g = P5.gates(model, pv, device)
        nnb = (pv["c"][:, :arch["k"]] >= 0).sum(1)
    pred = to_20s(P3.predict(P3.net_fn(model, device), pv))
    gt = ev["fut20"]
    err = np.linalg.norm(pred - gt, axis=-1)
    res["metrics"] = {"n": int(len(gt)), "ADE": round(float(err.mean()), 2), "FDE": round(float(err[:, -1].mean()), 2)}
    lab = labels(a.root, a.source, a.split, ev["meta"]["sample_id"])
    res["strata"] = strata(err, lab)
    res["reference"] = {"dead_reckoning": E.ade_fde(E.dead_reckoning(ev["hist20"], ev["sog20"]), gt),
                        "cv_w5": E.ade_fde(E.constant_velocity(ev["hist20"]), gt),
                        "minute_grid_interp_cost": E.ade_fde(to_20s(ev["fut"].astype(np.float64)), gt)}
    if kind == "agree":
        cov = nnb > 0
        res["gate"] = {"coverage": round(float(cov.mean()), 4), "g_mean": round(float(g.mean()), 4),
                       "g_mean_covered": round(float(g[cov].mean()), 4) if cov.any() else None}
    print(f"  [{tag}] ADE {res['metrics']['ADE']} | FDE {res['metrics']['FDE']} | n={res['metrics']['n']:,} | "
          f"DR {res['reference']['dead_reckoning']} | CV5 {res['reference']['cv_w5']} | "
          f"κόστος πλέγματος {res['reference']['minute_grid_interp_cost']}" + (f" | πύλη {res['gate']}" if "gate" in res else ""))
    pd.DataFrame({"sample_id": ev["meta"]["sample_id"], "mmsi": ev["meta"]["mmsi"], "ade": err.mean(1),
                  "fde": err[:, -1], "g": g, "n_nb": nnb, **{c: lab[c].to_numpy() for c in lab.columns}}
                 ).to_parquet(out / f"{tag}_windows.parquet", index=False)
    (out / f"{tag}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"[envship] → {out / (tag + '.json')}")
    return res


if __name__ == "__main__":
    main()
