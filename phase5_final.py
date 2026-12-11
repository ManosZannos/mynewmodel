#!/usr/bin/env python3
"""
phase5_final.py — Φάση 5, βήμα 6: η μία αξιολόγηση στο test των δικών μας περιοχών (spec §12.21, S1 και R1).

  ανά περιοχή  FDE ανά παράθυρο (κύρια μετρική, test του manifest vessel) για CV, M0, LSTM, τελικό της Φάσης 3,
               phase5_agree και τον διακόπτη κάλυψης (agree όπου υπάρχει γείτονας, τελικό Φ3 αλλού, ίδιο seed, §12.18).
               M0 / τελικό: checkpoints του phase3.py (αρχιτεκτονική από το checkpoint)· LSTM: state_dict του
               baselines.py (seed από το όνομα)· agree: τα *_windows.parquet του phase5_agree.py --load_model
               --eval_split test. seen_mmsi (κοινά MMSI με το train του SoCal) από το targets_alltest, αν υπάρχει.
  --judge      διακόπτης − {τελικό Φ3, M0, LSTM}: ζευγαρωτά ανά seed (z) και 95% διάστημα ανά πλοίο· περνά αν
               z < −3 και άνω όριο < 0 και στα τρία. Κύριο σύνολο: παράθυρα με seen_mmsi = 0 όπου η στήλη έχει
               κοινά πλοία (sf), αλλιώς όλα· το άλλο σύνολο αναφέρεται δίπλα. Στρώματα: tier_cv, scene_group,
               vessel_cat, nonoverlap, κάλυψη.
  --knn        (v0.2, spec §12.22) και knn_mean χωρίς εκπαίδευση (phase5_ceiling.knn_eval) με μνήμη το train του
               --memory_build (προεπιλογή: το ίδιο build), κανόνας 24 h (--no_gap: κανένας, μνήμη άλλης περιόδου)·
               χρόνος ανάκτησης στο JSON· στο --judge: knn_mean και διακόπτης − knn_mean (περιγραφικά, όχι κριτήριο).

    python phase5_final.py --build dataset/sf_2025-03_4f1af1af --field_dir stageD_hab \
        --m0 "reports/phase3_rtx/m0_socal*_val_s[0-2].pt" --final "reports/phase3_rtx/m_habit+land_socal*_val_s[0-2].pt" \
        --lstm "<glob των LSTM>" --agree "reports/phase5_agree/m5a_*_sf_2025-03_4f1af1af_vessel_test_s?_windows.parquet"
    python phase5_final.py --judge "reports/phase5_final/final_*.json"
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import baselines as BL
import loader as LD
import phase3 as P3
import phase5_ceiling as C

VERSION = "phase5-final-v0.2.1"    # v0.2.1: seed_of reads _mem<dir> tags; v0.2: --knn, --memory_build, --no_gap (spec §12.22)
ARMS = ("m0", "final", "lstm", "agree", "switch")
VS = ("final", "m0", "lstm")                       # the switch against each of these (S1 / R1)
STRATA = ("tier_cv", "scene_group", "vessel_cat", "nonoverlap", "covered")


def seed_of(path):
    m = re.search(r"_s(\d+)(?:_mem[A-Za-z0-9_]+)?(?:_windows\.parquet|\.pt)$", str(path))   # v0.2.1: _mem<dir>
    if not m:
        raise ValueError(f"χωρίς seed στο όνομα: {path}")
    return int(m.group(1))


def lstm_fde(pattern, ev):
    import torch
    dev = BL.device_info(torch)["device"]
    out = {}
    for p in sorted(glob.glob(pattern)):
        model = BL.make_lstm(ev["obs"].shape[-1], LD.PRED).to(dev)
        model.load_state_dict(torch.load(p, map_location=dev))
        out[seed_of(p)] = BL.errors(BL.lstm_predict(model, ev["obs"], dev), ev["fut"])[1]
    return out


def agree_fde(pattern, window_ids):
    """phase5_agree per-window files -> {seed: (fde, n_nb, g)} on the given (headline) windows, in their order."""
    out = {}
    for p in sorted(glob.glob(pattern)):
        w = pd.read_parquet(p).set_index("window_id")
        miss = ~np.isin(window_ids, w.index.to_numpy())
        if miss.any():
            raise AssertionError(f"{p}: λείπουν {int(miss.sum())} παράθυρα")
        w = w.loc[window_ids]
        out[seed_of(p)] = (w["fde"].to_numpy(), w["n_nb"].to_numpy(), w["g"].to_numpy())
    return out


def add_switch(df, seeds):
    """fde_switch_s = agree on windows with a neighbour (n_nb of the same seed), the Phase 3 final elsewhere."""
    for s in seeds:
        df[f"fde_switch_s{s}"] = np.where(df[f"n_nb_s{s}"] > 0, df[f"fde_agree_s{s}"], df[f"fde_final_s{s}"])
    df["covered"] = np.where(df[f"n_nb_s{seeds[0]}"] > 0, "yes", "no")
    return df


def seeds_of(df, arm):
    return sorted(int(c.rsplit("_s", 1)[1]) for c in df if c.startswith(f"fde_{arm}_s"))


# ---------------------------------------------------------------------------
def run(a):
    if a.split != "test":
        sys.exit("phase5_final: μόνο test (βήμα 6)")
    tag = f"final_{Path(a.build).name}_{a.manifest}_{a.split}"
    x = LD.load_rows(a.build, BL.shore_dir_of(a.build))
    ev = LD.load_split(a.build, a.manifest, a.split, headline_only=True, x=x)
    meta, ids = ev["meta"], ev["meta"]["window_id"].to_numpy()
    df = pd.DataFrame({"window_id": ids, "mmsi": meta["mmsi"].to_numpy()})
    for s in ("tier_cv", "scene_group", "vessel_cat", "nonoverlap"):
        df[s] = meta[s].to_numpy() if s in meta else "n/a"
    alltest = Path(a.build) / "stageB" / "targets_alltest.parquet"
    if alltest.exists():
        t = pd.read_parquet(alltest, columns=["window_id", "seen_mmsi"]).set_index("window_id")
        df["seen_mmsi"] = t.loc[ids, "seen_mmsi"].to_numpy()
    df["fde_cv"] = BL.errors(BL.cv_predict(ev["pos"], last=meta["last_avail"].to_numpy(),
                                           age_s=meta["p_age_s"].to_numpy()), ev["fut"])[1]
    for name, pat in (("m0", a.m0), ("final", a.final)):
        e, seeds = C.model_fde(pat, a.build, a.field_dir, ev)
        for j, s in enumerate(seeds):
            df[f"fde_{name}_s{s}"] = e[:, j]
    for s, e in lstm_fde(a.lstm, ev).items():
        df[f"fde_lstm_s{s}"] = e
    for s, (e, nb, g) in agree_fde(a.agree, ids).items():
        df[f"fde_agree_s{s}"], df[f"n_nb_s{s}"], df[f"g_s{s}"] = e, nb, g
    seeds = sorted(set.intersection(*(set(seeds_of(df, k)) for k in ("m0", "final", "lstm", "agree"))))
    if len(seeds) < 3:
        sys.exit(f"κοινά seeds {seeds}: χρειάζονται ≥ 3")
    df = add_switch(df, seeds)
    knn = None
    if a.knn:
        mb = a.memory_build or a.build
        k = C.knn_eval(a.build, mb, a.manifest, a.split, None if a.no_gap else 24.0, x, ev)
        nb = np.bincount(k["qi"], minlength=len(df))
        df["fde_knn_mean"], df["n_nb_knn"] = BL.errors(k["pred"], ev["fut"])[1], nb
        knn = {"memory_build": mb, "gap_h": None if a.no_gap else 24.0, "memory_windows": int(len(k["wm"])),
               "queries": int(len(df)), "pairs": int(len(k["qi"])), "coverage": round(float((nb > 0).mean()), 4),
               "coverage_agrees_with_agree": round(float(((nb > 0) == (df["covered"] == "yes")).mean()), 4),
               "seconds_states": k["seconds_states"], "seconds_search": k["seconds_search"],
               "ms_per_query_search": round(1000 * k["seconds_search"] / max(len(df), 1), 4)}
    res = {"tag": tag, "version": VERSION, "args": vars(a), "seeds": seeds, "n": int(len(df)),
           "versions": {"loader": LD.LOADER_VERSION, "baselines": BL.BASELINES_VERSION, "phase3": P3.PHASE3_VERSION,
                        "phase5_ceiling": C.VERSION, "python": sys.version.split()[0], "numpy": np.__version__,
                        "pandas": pd.__version__}, "knn": knn}
    try:
        res["commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        res["commit"] = None
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / f"{tag}.parquet", index=False)
    (out / f"{tag}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"[phase5_final] {tag}: n={len(df):,}, seeds {seeds}, κάλυψη {float((df['covered'] == 'yes').mean()):.1%}"
          f" → {out / (tag + '.json')}")
    return res


# ---------------------------------------------------------------------------
def compare(df, a, b, seeds):
    A = df[[f"fde_{a}_s{s}" for s in seeds]].to_numpy()
    B = df[[f"fde_{b}_s{s}" for s in seeds]].to_numpy()
    r = C._paired(dict(zip(seeds, A.mean(0))), dict(zip(seeds, B.mean(0))))
    ci = C.boot_ci((A - B).mean(1), df["mmsi"].to_numpy())
    r["vessel_boot_ci95"] = [round(ci[0], 2), round(ci[1], 2)]
    r["pass"] = bool(r["z"] is not None and r["z"] < -3 and ci[1] < 0)
    return r


def means(df, seeds):
    out = {"n": int(len(df)), "cv": round(float(df["fde_cv"].mean()), 2) if len(df) else None}
    for arm in ARMS:
        out[arm] = round(float(df[[f"fde_{arm}_s{s}" for s in seeds]].to_numpy().mean()), 2) if len(df) else None
    if "fde_knn_mean" in df:
        out["knn_mean"] = round(float(df["fde_knn_mean"].mean()), 2) if len(df) else None
    return out


def judge_region(df, seeds):
    """Primary set = unseen vessels where seen_mmsi has seen ones (sf), else all windows."""
    sets = {"all": np.ones(len(df), bool)}
    primary = "all"
    if "seen_mmsi" in df and (df["seen_mmsi"] == 1).any():
        sets["unseen"] = df["seen_mmsi"].to_numpy() == 0
        primary = "unseen"
    r = {"primary": primary, "seeds": seeds, "sets": {}}
    for name, m in sets.items():
        d = df[m]
        r["sets"][name] = {"fde": means(d, seeds), "vs": {b: compare(d, "switch", b, seeds) for b in VS}}
    r["pass"] = all(v["pass"] for v in r["sets"][primary]["vs"].values())
    d = df[sets[primary]]
    r["strata"] = {f"{s}.{v}": means(d[d[s].astype(str) == v], seeds)
                   for s in STRATA if s in d for v in sorted(d[s].astype(str).unique())}
    easy = d["tier_cv"].astype(str) == "easy"
    if easy.any():
        sw = d.loc[easy, [f"fde_switch_s{s}" for s in seeds]].to_numpy().mean()
        r["easy_switch_minus_cv"] = round(float(sw - d.loc[easy, "fde_cv"].mean()), 2)
    if "fde_knn_mean" in d:                                  # descriptive (spec §12.22), not a criterion
        A = d[[f"fde_switch_s{s}" for s in seeds]].to_numpy()
        diff = A.mean(0) - d["fde_knn_mean"].mean()
        ci = C.boot_ci(A.mean(1) - d["fde_knn_mean"].to_numpy(), d["mmsi"].to_numpy())
        r["switch_minus_knn"] = {"mean": round(float(diff.mean()), 2),
                                 "se": round(float(diff.std(ddof=1) / np.sqrt(len(diff))), 2) if len(diff) > 1 else None,
                                 "vessel_boot_ci95": [round(ci[0], 2), round(ci[1], 2)]}
    r["gate"] = {"coverage": round(float((d["covered"] == "yes").mean()), 4),
                 "g_covered": round(float(d.loc[d["covered"] == "yes", [f"g_s{s}" for s in seeds]].to_numpy().mean()), 4)
                 if (d["covered"] == "yes").any() else None}
    return r


def judge(pattern, out_dir=None):
    out = {"version": VERSION, "regions": {}}
    for f in sorted(glob.glob(pattern)):
        res = json.loads(Path(f).read_text(encoding="utf-8"))
        df = pd.read_parquet(Path(f).with_suffix(".parquet"))
        reg = Path(res["args"]["build"]).name
        r = out["regions"][reg] = judge_region(df, res["seeds"])
        p = r["sets"][r["primary"]]
        print(f"FINAL {reg} ({r['primary']}, n={p['fde']['n']:,}, κάλυψη {r['gate']['coverage']:.1%}): "
              + " | ".join(f"{k} {v}" for k, v in p["fde"].items() if k != "n"))
        for b, v in p["vs"].items():
            print(f"  διακόπτης − {b}: {v['mean']:+} ± {v['se']} (z {v['z']}, CI ανά πλοίο {v['vessel_boot_ci95']}) → "
                  f"{'ΠΕΡΝΑ' if v['pass'] else 'ΔΕΝ ΠΕΡΝΑ'}")
        if "switch_minus_knn" in r:
            v = r["switch_minus_knn"]
            print(f"  διακόπτης − knn_mean (περιγραφικό): {v['mean']:+} ± {v['se']} (CI ανά πλοίο {v['vessel_boot_ci95']})")
        if r["primary"] != "all":
            v = r["sets"]["all"]
            print(f"  (όλα τα παράθυρα, n={v['fde']['n']:,}: διακόπτης {v['fde']['switch']}, "
                  + ", ".join(f"− {b} {x['mean']:+} (z {x['z']})" for b, x in v["vs"].items()) + ")")
    out["pass"] = {reg: r["pass"] for reg, r in out["regions"].items()}
    print(f"FINAL σύνολο: {out['pass']}")
    dst = Path(out_dir or Path(pattern).parent) / "judge_final.json"
    dst.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", default=None)
    ap.add_argument("--manifest", default="vessel")
    ap.add_argument("--split", default="test")
    ap.add_argument("--field_dir", default="stageD_hab", help="πεδίο του τελικού της Φάσης 3 (SoCal: stageD)")
    ap.add_argument("--m0", default=None)
    ap.add_argument("--final", default=None)
    ap.add_argument("--lstm", default=None)
    ap.add_argument("--agree", default=None, help="glob των *_windows.parquet του phase5_agree.py στο test")
    ap.add_argument("--knn", action="store_true", help="v0.2: και knn_mean χωρίς εκπαίδευση, με χρόνο ανάκτησης")
    ap.add_argument("--memory_build", default=None, help="με --knn: build της μνήμης (προεπιλογή: --build)")
    ap.add_argument("--no_gap", action="store_true", help="με --knn: χωρίς κανόνα 24 h (μνήμη άλλης περιόδου)")
    ap.add_argument("--out_dir", default="reports/phase5_final")
    ap.add_argument("--judge", default=None)
    a = ap.parse_args(argv)
    if a.judge:
        return judge(a.judge)
    if not (a.build and a.m0 and a.final and a.lstm and a.agree):
        sys.exit("--build, --m0, --final, --lstm, --agree (ή --judge)")
    return run(a)


if __name__ == "__main__":
    main()
