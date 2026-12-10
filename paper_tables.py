#!/usr/bin/env python3
"""
paper_tables.py — πίνακες του paper από τα αρχεία αποτελεσμάτων (docs/paper_blueprint.md §3). Κανένα νούμερο με το χέρι,
εκτός από τα δημοσιευμένα του EnvShip (PUBLISHED, με πηγή).

  T1  δεδομένα: splits ανά build (manifest vessel), μνήμη (stageF), κάλυψη του test· EnvShip ανά πηγή
  T2  EnvShip test: DR, M0, μνήμη (mean ± std ανά seed), καλύτερο δημοσιευμένο, model card των συγγραφέων
  T3  DMA, στρώματα του Table 3 του EnvShip: δικές μας γραμμές δίπλα στις δικές τους
  T4  δικές μας περιοχές, test: CV, LSTM, M0, τελικό Φ3, agree, διακόπτης (mean ± std ανά seed) και διαφορές

    python paper_tables.py            # → reports/paper/tables.md και T*.csv
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

import phase5_final as F5

VERSION = "paper-tables-v0.1"
SOURCES = ("dma", "noaa", "piraeus", "norway")
BUILDS = ("sf_2025-03_4f1af1af", "socal_2025-03_b19c45d7", "houston_2025-03_7bfeb419",
          "nynj_2025-03_e1f297e0", "miss_2025-03_84fad9f6")

# EnvShip arXiv 2606.15240 v2 (Table 3, §5.1, Table 5) and the authors' HF model card (not peer-reviewed), spec §12.21
PUBLISHED = {  # source: (best paper ADE, its model, paper DR or None, HF card EnvShip-PhysFuse ADE)
    "dma": (85.5, "LSTM + SDF (T3)", 91.6, 78.74),
    "noaa": (91.7, "TCN, multi-source (T5)", 106.5, 97.12),
    "piraeus": (142.1, "LSTM + SDF, multi-source (T5)", None, 139.82),
    "norway": (108.4, "Dead Reckoning (§5.1)", 108.4, 106.61),
}
TABLE3_COLS = ("ADE", "FDE", "ADE_3min", "ADE_6min", "ADE_easy", "ADE_medium", "ADE_hard",
               "ADE_open_water", "ADE_nearshore", "ADE_harbor")
TABLE3 = {  # EnvShip Table 3 (DMA, test, 5 seeds), columns as TABLE3_COLS
    "Dead Reckoning": (91.6, 231.9, 16.0, 41.3, 26.5, 98.5, 382.5, 88.0, 171.9, 174.7),
    "TCN": (87.0, 222.0, 15.9, 40.5, 36.8, 94.4, 307.7, 87.0, 145.2, 140.7),
    "LSTM + Binary Raster": (86.2, 211.2, 18.7, 40.9, 38.8, 97.8, 279.5, 82.2, 144.9, 140.7),
    "LSTM + SDF": (85.5, 210.3, 17.8, 41.0, 38.9, 96.6, 282.2, 82.3, 157.9, 134.6),
    "Best of Table 3 (per column)": (85.5, 210.3, 15.9, 40.5, 26.5, 94.4, 275.8, 82.2, 144.9, 134.6),
}


def to_md(t):
    """Markdown table without the optional tabulate dependency."""
    cells = [[str(c) for c in t.columns]] + [["" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v) for v in r]
                                            for r in t.itertuples(index=False)]
    return "\n".join("| " + " | ".join(r) + " |" for r in cells[:1] + [["---"] * len(t.columns)] + cells[1:])


def pm(x, nd=1):
    x = np.asarray(x, float)
    return f"{x.mean():.{nd}f} ± {x.std(ddof=1):.{nd}f}" if len(x) > 1 else f"{x.mean():.{nd}f}"


# ---------------------------------------------------------------------------
def t1(dataset_root, envship_root, final_dir):
    rows = []
    for b in BUILDS:
        d = Path(dataset_root) / b
        mf = json.loads((d / "stageB" / "manifest_vessel.json").read_text(encoding="utf-8"))["splits_natural"]
        fn = json.loads((d / "stageF" / "stageF_meta.json").read_text(encoding="utf-8"))["funnel"]
        jf = Path(final_dir) / f"final_{b}_vessel_test.parquet"
        cov = float((pd.read_parquet(jf, columns=["covered"])["covered"] == "yes").mean()) if jf.exists() else None
        rows.append({"data": b.split("_")[0], "train windows": mf["train"]["windows"], "train vessels": mf["train"]["vessels"],
                     "val windows": mf["val"]["windows"], "test windows": mf["test"]["windows"],
                     "test headline": mf["test"]["headline"], "test vessels": mf["test"]["vessels"],
                     "memory windows": fn["memory"], "memory vessels": fn["memory_vessels"],
                     "test coverage": None if cov is None else round(cov, 3)})
    for s in SOURCES:
        d = Path(envship_root) / s
        rep = {sp: json.loads((d / "reports" / f"{sp}_report.json").read_text(encoding="utf-8")) for sp in ("train", "val", "test")}
        fm = json.loads((d / "stageF_test" / "stageF_meta.json").read_text(encoding="utf-8"))
        rows.append({"data": f"EnvShip {s}", "train windows": rep["train"]["selected"], "train vessels": rep["train"]["unique_mmsi"],
                     "val windows": rep["val"]["selected"], "test windows": rep["test"]["selected"], "test headline": None,
                     "test vessels": rep["test"]["unique_mmsi"], "memory windows": fm["memory"], "memory vessels": None,
                     "test coverage": round(fm["with_neighbour"] / fm["queries"], 3)})
    return pd.DataFrame(rows)


def t2(envship_dir):
    rows = []
    for s in SOURCES:
        r = {k: [json.loads(Path(f).read_text(encoding="utf-8")) for f in sorted(glob.glob(f"{envship_dir}/es_{s}_{k}_test_s?.json"))]
             for k in ("m0", "agree")}
        if not r["agree"]:
            continue
        best, model, dr_paper, card = PUBLISHED[s]
        a = np.array([x["metrics"]["ADE"] for x in r["agree"]])
        dr = r["agree"][0]["reference"]["dead_reckoning"]
        rows.append({"source": s, "seeds": len(a), "DR ADE (ours)": dr[0], "DR ADE (paper)": dr_paper,
                     "best paper ADE": best, "best paper model": model, "authors' card (PhysFuse) ADE": card,
                     "M0 ADE": pm([x["metrics"]["ADE"] for x in r["m0"]], 2), "memory ADE": pm(a, 2),
                     "memory FDE": pm([x["metrics"]["FDE"] for x in r["agree"]], 2),
                     "vs best paper": f"{100 * (a.mean() / best - 1):+.1f}%", "vs card": f"{100 * (a.mean() / card - 1):+.1f}%",
                     "memory / DR": round(a.mean() / dr[0], 3)})
    return pd.DataFrame(rows)


def t3(envship_dir):
    rows = [{"model": k, "source": "EnvShip Table 3", **dict(zip(TABLE3_COLS, v))} for k, v in TABLE3.items()]
    ref = json.loads((Path(envship_dir) / "es_dma_reference_test.json").read_text(encoding="utf-8"))
    for name, key in (("Dead Reckoning (ours)", "dead_reckoning"), ("CV, 5 points (ours)", "cv_w5")):
        rows.append({"model": name, "source": "check", **{c: ref[key].get(c) for c in TABLE3_COLS}})
    for k, label in (("m0", "M0 (ours)"), ("agree", "memory (ours)")):
        rs = [json.loads(Path(f).read_text(encoding="utf-8")) for f in sorted(glob.glob(f"{envship_dir}/es_dma_{k}_test_s?.json"))]
        if rs:
            rows.append({"model": label, "source": f"ours, {len(rs)} seeds",
                         **{c: round(float(np.mean([x["metrics"][c] if c in ("ADE", "FDE") else x["strata"][c] for x in rs])), 1)
                            for c in TABLE3_COLS}})
    return pd.DataFrame(rows)


def t4(final_dir):
    rows = []
    for f in sorted(glob.glob(f"{final_dir}/final_*_vessel_test.json")):
        res = json.loads(Path(f).read_text(encoding="utf-8"))
        df = pd.read_parquet(Path(f).with_suffix(".parquet"))
        seeds = res["seeds"]
        r = F5.judge_region(df, seeds)
        d = df[(df["seen_mmsi"] == 0).to_numpy()] if r["primary"] == "unseen" else df
        row = {"region": Path(res["args"]["build"]).name.split("_")[0], "set": r["primary"], "windows": len(d),
               "vessels": int(d["mmsi"].nunique()), "coverage": r["gate"]["coverage"], "CV": round(float(d["fde_cv"].mean()), 1)}
        for arm, label in (("lstm", "LSTM"), ("m0", "M0"), ("final", "Phase 3 final"), ("agree", "memory"), ("switch", "switch")):
            row[label] = pm([d[f"fde_{arm}_s{s}"].mean() for s in seeds])
        for b, v in r["sets"][r["primary"]]["vs"].items():
            row[f"switch − {b}"] = f"{v['mean']:+.1f} ± {v['se']:.1f} (z {v['z']}, CI {v['vessel_boot_ci95']})"
        row["easy: switch − CV"] = r.get("easy_switch_minus_cv")
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset_root", default="dataset")
    ap.add_argument("--envship_root", default="data/envship")
    ap.add_argument("--envship_dir", default="reports/envship")
    ap.add_argument("--final_dir", default="reports/phase5_final")
    ap.add_argument("--out_dir", default="reports/paper")
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tables = {"T1 data": t1(a.dataset_root, a.envship_root, a.final_dir), "T2 EnvShip test": t2(a.envship_dir),
              "T3 DMA strata (EnvShip Table 3 columns)": t3(a.envship_dir), "T4 our regions, test (FDE m)": t4(a.final_dir)}
    md = [f"<!-- {VERSION} -->"]
    for name, t in tables.items():
        t.to_csv(out / f"{name.split()[0]}.csv", index=False)
        md += [f"## {name}", "", to_md(t), ""]
        print(f"## {name}\n{t.to_string(index=False)}\n")
    (out / "tables.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[paper_tables] → {out / 'tables.md'}")
    return tables


if __name__ == "__main__":
    main()
