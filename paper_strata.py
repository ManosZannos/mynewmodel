#!/usr/bin/env python3
"""
paper_strata.py — test FDE of PAGE-Net (the switch) and Φ3 by stratum, for the paper appendix (spec §12.21, §4.2).

Reads the per-window FDE files that phase5_final.py wrote in the one test evaluation (final_*.parquet / .json);
no model runs. Adds two strata that phase5_final does not keep, from the same build:
  transceiver   AIS class A / B of the vessel (stage B windows)
  gap           interpolation of the predicted minutes: "none" if no target point bridges a gap > 120 s
                (GAP_IMP = 1), else "any" (the loader's pred_gap_frac > 0)
Per region (primary set as in phase5_final.judge_region) and stratum value: n, vessels, mean FDE of Φ3 and of
PAGE-Net, and PAGE-Net − Φ3 as paired per-seed difference ± SE, z and 95% vessel bootstrap CI (phase5_final.compare).

    python paper_strata.py --final_dir reports/phase5_final_paper --out_dir reports/paper_strata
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

import loader as LD
import phase5_final as P5F

VERSION = "paper-strata-v0.1"
STRATA = ("scene_group", "vessel_cat", "nonoverlap", "transceiver", "gap")


def build_strata(build, ids):
    """transceiver and gap per window_id, in the order of ids, from the build's stage B windows and rows."""
    w = LD._read_tab(Path(build) / "stageB" / "windows.parquet").set_index("window_id").loc[ids].reset_index()
    x = LD.load_rows(build)
    ix = LD.window_rows(x, w)
    frac = x["GAP_IMP"].to_numpy(float)[ix[:, LD.OBS:]].mean(1)
    return pd.DataFrame({"window_id": ids, "transceiver": w["transceiver"].astype(str).to_numpy(),
                         "gap": np.where(frac > 0, "any", "none")})


def primary_mask(df):
    """Same primary set as phase5_final.judge_region: unseen vessels where seen_mmsi has seen ones, else all."""
    if "seen_mmsi" in df and (df["seen_mmsi"] == 1).any():
        return df["seen_mmsi"].to_numpy() == 0, "unseen"
    return np.ones(len(df), bool), "all"


def strata_table(df, seeds, region):
    rows = []
    m, primary = primary_mask(df)
    d = df[m]
    for s in STRATA:
        for v in sorted(d[s].astype(str).unique()):
            g = d[d[s].astype(str) == v]
            r = P5F.compare(g, "switch", "final", seeds) if g["mmsi"].nunique() > 1 else {}
            rows.append({"region": region, "set": primary, "stratum": s, "value": v, "n": len(g),
                         "vessels": int(g["mmsi"].nunique()),
                         "phi3": round(float(g[[f"fde_final_s{k}" for k in seeds]].to_numpy().mean()), 1),
                         "page_net": round(float(g[[f"fde_switch_s{k}" for k in seeds]].to_numpy().mean()), 1),
                         "diff": r.get("mean"), "se": r.get("se"), "z": r.get("z"),
                         "ci_lo": r.get("vessel_boot_ci95", [None, None])[0],
                         "ci_hi": r.get("vessel_boot_ci95", [None, None])[1]})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final_dir", default="reports/phase5_final_paper")
    ap.add_argument("--out_dir", default="reports/paper_strata")
    a = ap.parse_args(argv)
    rows = []
    for f in sorted(glob.glob(f"{a.final_dir}/final_*.json")):
        res = json.loads(Path(f).read_text(encoding="utf-8"))
        df = pd.read_parquet(Path(f).with_suffix(".parquet"))
        build = res["args"]["build"]
        df = df.merge(build_strata(build, df["window_id"].to_numpy()), on="window_id", validate="one_to_one")
        rows += strata_table(df, res["seeds"], Path(build).name)
        print(f"[paper_strata] {Path(build).name}: n={len(df):,}")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t = pd.DataFrame(rows)
    t.to_csv(out / "strata.csv", index=False)
    meta = {"version": VERSION, "phase5_final": P5F.VERSION, "loader": LD.LOADER_VERSION, "args": vars(a),
            "python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__}
    try:
        meta["commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        meta["commit"] = None
    (out / "strata.json").write_text(json.dumps({"meta": meta, "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(t.to_string(index=False))
    return t


if __name__ == "__main__":
    main()
