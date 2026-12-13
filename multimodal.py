#!/usr/bin/env python3
"""
multimodal.py — πολυτροπική έξοδος ως συμπλήρωμα (spec §12.29), χωρίς εκπαίδευση. Ο ισχυρισμός του paper μένει η
ντετερμινιστική πρόβλεψη μίας τροχιάς· εδώ μόνο minFDE@K (και minADE@K στο EnvShip), K = 1, 3, 6.

Υποθέσεις ανά παράθυρο (σταθερές πριν από κάθε μέτρηση):
  H1        η ντετερμινιστική πρόβλεψη του τελικού μοντέλου (διακόπτης κάλυψης· στο EnvShip το agree), από τα
            υπάρχοντα σφάλματα ανά παράθυρο και seed. minX@1 = το σημερινό νούμερο.
  κλάδοι    καλυμμένα: οι γείτονες του stageF (μεταφορά L, διαμήκης × λόγο ταχύτητας, όπως το agree), άπληστη
            ομαδοποίηση των τελικών σημείων με ακτίνα BRANCH_M (diag_errors)· μέση τροχιά κάθε κλάδου, κατά μέγεθος.
  άγκυρες   K_ANCHORS σχήματα κίνησης: k-means (seed 0) στις μελλοντικές τροχιές της μνήμης (bank, πλαίσιο της πορείας)
            διαιρεμένες με την ταχύτητα του πλοίου, μόνο πλοία σε κίνηση (≥ 0.5 kn, όριο του stageD)· κλιμακώνονται με την ταχύτητα του query· κατά μέγεθος συστάδας.
  σειρά     H1, κλάδοι, άγκυρες· παραλείπεται υπόθεση με τελικό σημείο < BRANCH_M από ήδη επιλεγμένη (εκτός της H1,
            της οποίας η τροχιά δεν αποθηκεύτηκε). Χωρίς μνήμη (σύγκριση): H1 και άγκυρες μόνο.
  minX@K    ανά seed: min(σφάλμα H1, σφάλματα των K − 1 πρώτων υποθέσεων)· μέσος πάνω στα παράθυρα και τα seeds.

Είσοδοι. Δικές μας περιοχές (FDE, κύρια μετρική): val = reports/phase5/ceiling_<B>_vessel_val_gap24h.parquet και
reports/phase5_agree/m5a_<S>_<B>_vessel_val_s?_windows.parquet· test = reports/phase5_final/final_<B>_vessel_test.parquet.
EnvShip (ADE και FDE στα 20 s): reports/envship/es_<src>_agree_<split>_s?_windows.parquet, data/envship/<src>/stageF_<split>.

    python multimodal.py --split val                 # → reports/multimodal/multimodal_val.json
    python multimodal.py --split test                # μία φορά, στο τέλος
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

VERSION = "multimodal-v0.2"   # v0.2: anchors only from moving memory windows (v0.1: speed > 0)
K_ANCHORS = 6
KS = (1, 3, 6)
MOVING_M_MIN = 0.5 * 1852.0 / 60.0   # stageD_field DEFAULTS["moving_kn"] (0.5 kn, spec §8) in m/min
S = "socal_2025-03_b19c45d7"
SOURCES = ("dma", "noaa", "piraeus", "norway")
BUILD = r"[a-z]+_\d{4}-\d{2}_[0-9a-f]{8}"


def kmeans(X, k, seed=0, iters=100):
    """Lloyd with k-means++ initialisation. X (n, d). Returns centres (k, d) sorted by cluster size (descending,
    ties by first appearance) and the sizes."""
    rng = np.random.default_rng(seed)
    X = np.asarray(X, float)
    C = [X[rng.integers(len(X))]]
    for _ in range(1, k):
        d2 = ((X[:, None] - np.array(C)[None]) ** 2).sum(-1).min(1)
        C.append(X[rng.choice(len(X), p=d2 / d2.sum())] if d2.sum() > 0 else X[rng.integers(len(X))])
    C = np.array(C)
    for _ in range(iters):
        lab = ((X[:, None] - C[None]) ** 2).sum(-1).argmin(1)
        new = np.array([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
        if np.allclose(new, C):
            break
        C = new
    size = np.bincount(((X[:, None] - C[None]) ** 2).sum(-1).argmin(1), minlength=k)
    order = np.argsort(-size, kind="stable")
    return C[order], size[order]


def anchors(body, speed, k=K_ANCHORS, seed=0, max_n=200_000):
    """(k, PRED, 2) motion shapes in minutes of travel: k-means of body / speed (course frame) of the memory windows
    that move (speed >= MOVING_M_MIN, the stationary limit of stageD); at most max_n of them (fixed random subset,
    seed). v0.1 kept every speed > 0: GPS jitter of near-stationary windows divided by a tiny speed gave outliers
    of thousands of minutes of travel that took 5 of the 6 centres (spec §12.29)."""
    ok = np.asarray(speed) >= MOVING_M_MIN
    X = (np.asarray(body, float)[ok] / np.asarray(speed, float)[ok, None, None]).reshape(int(ok.sum()), -1)
    if len(X) > max_n:
        X = X[np.random.default_rng(seed).choice(len(X), max_n, replace=False)]
    c, _ = kmeans(X, k, seed)
    return c.reshape(k, -1, 2)


def hypotheses(nbr, anc, n_max, radius=None):
    """Up to n_max hypotheses (h, PRED, 2) after H1: branch mean trajectories of the neighbour trajectories nbr
    (m, PRED, 2; m may be 0), largest first, then the anchors anc (a, PRED, 2) in order; a hypothesis whose end is
    closer than radius to an already chosen one is skipped."""
    import diag_errors as DE
    r = DE.BRANCH_M if radius is None else radius
    cand = []
    if len(nbr):
        e = nbr[:, -1]
        centres, lab = [], np.empty(len(e), int)
        for j in range(len(e)):
            near = [c for c, ci in enumerate(centres) if np.linalg.norm(e[j] - e[ci]) <= r]
            if near:
                lab[j] = near[0]
            else:
                lab[j] = len(centres)
                centres.append(j)
        for c in np.argsort(-np.bincount(lab), kind="stable"):
            cand.append(nbr[lab == c].mean(0))
    cand += list(anc)
    out = []
    for h in cand:
        if len(out) == n_max:
            break
        if all(np.linalg.norm(h[-1] - o[-1]) >= r for o in out):
            out.append(h)
    return np.array(out).reshape(len(out), *anc.shape[1:])


def min_of_k(h1, hyp, k):
    """h1 (n, seeds): error of H1; hyp (n, H): errors of the other hypotheses in order (NaN = none). Returns
    (n, seeds): min(H1, the first k − 1 hypotheses)."""
    if k <= 1 or hyp.shape[1] == 0:
        return np.asarray(h1, float)
    best = np.nanmin(np.c_[hyp[:, :k - 1], np.full(len(hyp), np.inf)], axis=1)
    return np.minimum(np.asarray(h1, float), best[:, None])


def transplanted(bank, index, r, i):
    """Neighbour trajectories of query row r[i] (index row) moved as L: (m, PRED, 2) in the query's course frame."""
    nb = index["nb"][r[i]]
    nb = nb[nb >= 0]
    b = np.array(bank["body"][nb], float)
    b[..., 0] *= (index["speed"][r[i]] / bank["speed"][nb])[:, None]
    return b


def table(err, groups, mmsi):
    """err {name: (n, seeds)}; per group mask: mean over windows and seeds, and memory − anchors-only at K = 6 and
    min@6 − @1 with a 95% vessel-bootstrap interval."""
    import phase5_ceiling as C
    out = {}
    for g, m in groups.items():
        if not m.any():
            continue
        r = {"n": int(m.sum()), **{k: round(float(v[m].mean()), 2) for k, v in err.items()}}
        for name, (a, b) in (("mem_minus_anchors_6", ("mem_6", "anc_6")), ("min6_minus_1", ("mem_6", "mem_1"))):
            d = (err[a][m] - err[b][m]).mean(1)
            lo, hi = C.boot_ci(d, mmsi[m])
            r[name] = [round(float(d.mean()), 2), round(lo, 2), round(hi, 2)]
        out[g] = r
    return out


def errors(h1, hyp_mem, hyp_anc):
    return {f"{p}_{k}": min_of_k(h1, H, k) for p, H in (("mem", hyp_mem), ("anc", hyp_anc)) for k in KS}


def ours(a):
    """Our regions, FDE at 10 min (headline windows)."""
    import baselines as BL
    import diag_errors as DE
    import loader as LD
    import phase5_ceiling as C
    out = {}
    if a.split == "val":
        files = {re.match(rf"ceiling_({BUILD})_vessel_val_gap24h\.parquet$", Path(f).name).group(1): f
                 for f in sorted(glob.glob(f"{a.ceil_dir}/ceiling_*_vessel_val_gap24h.parquet"))}
    else:
        files = {m.group(1): f for f in sorted(glob.glob(f"{a.final_dir}/final_*_vessel_test.parquet"))
                 if (m := re.match(rf"final_({BUILD})_vessel_test\.parquet$", Path(f).name))}
    for b, f in files.items():
        if a.split == "val":
            df, seeds = DE.load_region(b, a.ceil_dir, a.agree_dir)
            ag = {s: pd.read_parquet(p).query("headline == 1").set_index("window_id")
                  for s in seeds for p in [f"{a.agree_dir}/m5a_{S}_{b}_vessel_val_s{s}_windows.parquet"]}
            c = pd.read_parquet(f).set_index("window_id").loc[df["window_id"]]
            ids = df["window_id"].to_numpy()
            nb = ag[seeds[0]].loc[ids, "n_nb"].to_numpy()
            h1 = np.stack([np.where(nb > 0, ag[s].loc[ids, "fde"], c[f"fde_final_s{s}"]) for s in seeds], 1)
        else:
            df = pd.read_parquet(f)
            seeds = sorted(int(x.rsplit("_s", 1)[1]) for x in df if x.startswith("fde_agree_s"))
            ids = df["window_id"].to_numpy()
            h1 = np.stack([np.where(df[f"n_nb_s{s}"] > 0, df[f"fde_agree_s{s}"], df[f"fde_final_s{s}"]) for s in seeds], 1)
        build = str(Path(a.dataset_root) / b)
        w = C.split_windows(build, "vessel", a.split)
        w = w[w["headline"] == 1].reset_index(drop=True)
        if not np.array_equal(w["window_id"].to_numpy(), ids):
            raise AssertionError(f"{b}: τα παράθυρα δεν ευθυγραμμίζονται")
        q = C.states(LD.load_rows(build, BL.shore_dir_of(build)), w)
        bank, index = (dict(np.load(Path(build) / "stageF" / x)) for x in ("bank.npz", "index.npz"))
        r = np.searchsorted(index["window_id"], ids)
        hc = (ag[seeds[0]].loc[ids, "n_nb"].to_numpy() if a.split == "val" else df[f"n_nb_s{seeds[0]}"].to_numpy()) > 0
        if not np.array_equal(hc, index["nb"][r, 0] >= 0):
            raise AssertionError(f"{b}: η κάλυψη της H1 δεν είναι του stageF (άλλη μνήμη;)")
        anc = anchors(bank["body"], bank["speed"])
        n, H = len(ids), max(KS) - 1
        em, ea = np.full((n, H), np.nan), np.full((n, H), np.nan)
        truth = q["body"][:, -1]
        for i in range(n):
            sa = anc * index["speed"][r[i]]
            for E, nbr in ((em, transplanted(bank, index, r, i)), (ea, np.zeros((0, *sa.shape[1:])))):
                h = hypotheses(nbr, sa, H)
                E[i, :len(h)] = np.linalg.norm(h[:, -1] - truth[i], axis=1)
        err = errors(h1, em, ea)
        cov = index["nb"][r, 0] >= 0
        tier = df["tier_cv"].astype(str).to_numpy()
        groups = {"all": np.ones(n, bool), "covered": cov, "uncovered": ~cov,
                  **{f"tier_{t}": tier == t for t in sorted(set(tier))}}
        out[b] = {"seeds": seeds, "metric": "FDE", "check_h1": round(float(h1.mean()), 2),
                  "table": table(err, groups, df["mmsi"].to_numpy())}
        print(f"=== {b} ({a.split}, n={n:,}, seeds {seeds}): FDE@1 {out[b]['check_h1']}")
        show(out[b]["table"])
    return out


def envship(a):
    """EnvShip Track A, ADE and FDE at 20 s (their metric), the agree model as H1."""
    import envship_run as ER
    import phase3 as P3
    out = {}
    for src in a.sources:
        files = sorted(glob.glob(f"{a.envship_dir}/es_{src}_agree_{a.split}_s?_windows.parquet"))
        if len(files) < 3:
            print(f"=== {src}: {len(files)} seeds < 3, παραλείπεται")
            continue
        ws = {int(Path(f).stem.split("_s")[-1].split("_")[0]): pd.read_parquet(f) for f in files}
        seeds = sorted(ws)
        d = ER.load(a.root, src, a.split)
        sid = d["meta"]["sample_id"].to_numpy()
        for s in seeds:
            if not np.array_equal(ws[s]["sample_id"].to_numpy(), sid):
                raise AssertionError(f"{src} s{s}: τα παράθυρα δεν ευθυγραμμίζονται")
        q = ER.states(d)
        mdir = Path(a.root) / src / f"stageF_{a.split}"
        bank, index = (dict(np.load(mdir / x)) for x in ("bank.npz", "index.npz"))
        if not np.array_equal(index["window_id"], d["meta"]["window_id"].to_numpy()):
            raise AssertionError(f"{src}: το index δεν ευθυγραμμίζεται")
        r = np.arange(len(sid))
        anc = anchors(bank["body"], bank["speed"])
        n, H = len(sid), max(KS) - 1
        E = {k: (np.full((n, H), np.nan), np.full((n, H), np.nan)) for k in ("ade", "fde")}
        gt = d["fut20"]
        for i in range(n):
            sa = anc * index["speed"][i]
            for j, nbr in enumerate((transplanted(bank, index, r, i), np.zeros((0, *sa.shape[1:])))):
                h = hypotheses(nbr, sa, H)
                if not len(h):
                    continue
                h20 = ER.to_20s(P3.rot(h, -np.full(len(h), q["th"][i])))
                e = np.linalg.norm(h20 - gt[i][None], axis=-1)
                E["ade"][j][i, :len(h)], E["fde"][j][i, :len(h)] = e.mean(1), e[:, -1]
        cov = index["nb"][:, 0] >= 0
        lab = ws[seeds[0]]
        groups = {"all": np.ones(n, bool), "covered": cov, "uncovered": ~cov}
        if "difficulty_tier" in lab:
            t = lab["difficulty_tier"].astype(str).to_numpy()
            groups.update({f"tier_{x}": t == x for x in sorted(set(t))})
        res = {"seeds": seeds}
        for m in ("ade", "fde"):
            h1 = np.stack([ws[s][m].to_numpy() for s in seeds], 1)
            res[m] = {"check_h1": round(float(h1.mean()), 2),
                      "table": table(errors(h1, *E[m]), groups, lab["mmsi"].to_numpy())}
        out[src] = res
        print(f"=== {src} ({a.split}, n={n:,}, seeds {seeds}): ADE@1 {res['ade']['check_h1']} | FDE@1 {res['fde']['check_h1']}")
        for m in ("ade", "fde"):
            print(f"  {m.upper()}:")
            show(res[m]["table"])
    return out


def show(t):
    for g, r in t.items():
        print(f"  {g:<12} n={r['n']:>8,} | μνήμη @1/3/6 {r['mem_1']} / {r['mem_3']} / {r['mem_6']} | άγκυρες @3/6 "
              f"{r['anc_3']} / {r['anc_6']} | μνήμη − άγκυρες @6 {r['mem_minus_anchors_6']} | @6 − @1 {r['min6_minus_1']}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=("val", "test"), required=True)
    ap.add_argument("--what", choices=("ours", "envship", "both"), default="both")
    ap.add_argument("--dataset_root", default="dataset")
    ap.add_argument("--ceil_dir", default="reports/phase5")
    ap.add_argument("--agree_dir", default="reports/phase5_agree")
    ap.add_argument("--final_dir", default="reports/phase5_final")
    ap.add_argument("--root", default="data/envship")
    ap.add_argument("--envship_dir", default="reports/envship")
    ap.add_argument("--sources", nargs="*", default=list(SOURCES))
    ap.add_argument("--out_dir", default="reports/multimodal")
    a = ap.parse_args(argv)
    res = {"version": VERSION, "split": a.split, "k_anchors": K_ANCHORS, "ks": KS, "args": vars(a)}
    if a.what in ("ours", "both"):
        res["ours"] = ours(a)
    if a.what in ("envship", "both"):
        res["envship"] = envship(a)
    try:
        res["commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        res["commit"] = None
    res["versions"] = {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__}
    dst = Path(a.out_dir)
    dst.mkdir(parents=True, exist_ok=True)
    (dst / f"multimodal_{a.split}_{a.what}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str),
                                                             encoding="utf-8")
    print(f"[multimodal] → {dst / f'multimodal_{a.split}_{a.what}.json'}")
    return res


if __name__ == "__main__":
    main()
