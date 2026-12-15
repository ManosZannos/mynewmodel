#!/usr/bin/env python3
"""
paper_tables.py — πίνακες του paper από τα αρχεία αποτελεσμάτων (docs/paper_blueprint.md §3). Κανένα νούμερο με το χέρι,
εκτός από τα δημοσιευμένα του EnvShip (PUBLISHED, με πηγή).

  T1  δεδομένα: splits ανά build (manifest vessel), μνήμη (stageF), κάλυψη του test· EnvShip ανά πηγή
  T2  EnvShip test: DR, M0, μνήμη (mean ± std ανά seed), καλύτερο δημοσιευμένο, model card των συγγραφέων
  T3  DMA, στρώματα του Table 3 του EnvShip: δικές μας γραμμές δίπλα στις δικές τους
  T4  δικές μας περιοχές, test: CV, LSTM, M0, τελικό Φ3, agree, διακόπτης (mean ± std ανά seed) και διαφορές
  T5  ablations στο val (FDE κύριας, μέσος seeds): knn_mean (G = 24 h), M0 SoCal, τελικό Φ3, μνήμη v0.3 και agree με
      κανονική / ανακατεμένη μνήμη / gate off, διακόπτης· g στα καλυμμένα
  T6  ποσότητα δεδομένων στο val (judge_step4 του agree): μνήμη / fine-tuning / από την αρχή ανά N, μνήμη − fine-tuning
  T6b fine-tuning ανά lr (§12.24): ένα judge_step4 ανά lr, το καλύτερο lr ανά περιοχή και N, μνήμη − αυτό (CI ανά πλοίο)
  T7  πολυτροπική έξοδος, test (§12.29, multimodal.py): min@1/3/6, άγκυρες μόνο, μνήμη − άγκυρες @6, ανά ομάδα

    python paper_tables.py            # → reports/paper/tables.md και T*.csv
"""
from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import phase5_final as F5

VERSION = "paper-tables-v0.7"      # v0.7: T8 EnvShip DMA → other sources, T9 Houston-trained (spec §12.30); v0.6: T2 labels name the source-removal pool of EnvShip Table 5; v0.5: T1 period, area and stage-A counts (as the dataset tables of OE papers); v0.4: T5 Phase 3 final of the switch judge, T6b lr sweep, T7 multimodal; v0.3: spec §12.22 builds, T4 knn_mean / month / stale-memory rows; v0.2: T5, T6
SOURCES = ("dma", "noaa", "piraeus", "norway")
BUILDS = ("sf_2025-03_4f1af1af", "socal_2025-03_b19c45d7", "houston_2025-03_7bfeb419",          # [1] = SoCal (training)
          "nynj_2025-03_e1f297e0", "miss_2025-03_84fad9f6",
          "hrd_2025-03_c5559873", "fla_2025-03_d9544484", "pnw_2025-03_9eba75fa", "sf_2025-12_4f1af1af")   # §12.22

# EnvShip arXiv 2606.15240 v2 (Table 3, §5.1, Table 5) and the authors' HF model card (not peer-reviewed), spec §12.21
PUBLISHED = {  # source: (best paper ADE, its model, paper DR or None, HF card EnvShip-PhysFuse ADE)
    "dma": (85.5, "LSTM + SDF (T3)", 91.6, 78.74),
    "noaa": (91.7, "TCN, trained without Piraeus (T5)", 106.5, 97.12),
    "piraeus": (142.1, "LSTM + SDF, trained without Norway (T5)", None, 139.82),
    "norway": (108.4, "Dead Reckoning (§5.1)", 108.4, 106.61),
}
TABLE3_COLS = ("ADE", "FDE", "ADE_3min", "ADE_6min", "ADE_easy", "ADE_medium", "ADE_hard",
               "ADE_open_water", "ADE_nearshore", "ADE_harbor")
TABLE3 = {  # EnvShip Table 3 (DMA, test, 5 seeds), columns as TABLE3_COLS
    "Dead Reckoning": (91.6, 231.9, 16.0, 41.3, 26.5, 98.5, 382.5, 88.0, 171.9, 174.7),
    "TCN": (87.0, 222.0, 15.9, 40.5, 36.8, 94.4, 307.7, 87.0, 145.2, 140.7),
    "LSTM + Binary Raster": (86.2, 211.2, 18.7, 40.9, 38.8, 97.8, 279.5, 82.2, 144.9, 140.7),
    "LSTM + SDF": (85.5, 210.3, 17.8, 41.0, 38.9, 96.6, 282.2, 82.3, 157.9, 134.6),
    "LSTM + Gated Neighbor Attn + SDF": (87.4, 215.1, 18.6, 42.0, 42.9, 97.9, 275.8, 84.6, 148.5, 141.2),  # best hard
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
        bm = json.loads((d / "build_meta.json").read_text(encoding="utf-8"))
        box, fa = bm["config"]["region"], bm["funnel"]
        rows.append({"data": region_label(b), "period": b.split("_")[1],
                     "lat (°N)": f"{box['lat_min']:g}–{box['lat_max']:g}", "lon (°W)": f"{-box['lon_max']:g}–{-box['lon_min']:g}",
                     "AIS records in area": fa["raw_rows"] - fa["dropped"]["outside_box"] - fa["dropped"]["invalid_position"],
                     "after cleaning": fa["kept_reports"], "segments": fa["segments"], "points after resampling": fa["grid_rows"],
                     "train windows": mf["train"]["windows"], "train vessels": mf["train"]["vessels"],
                     "val windows": mf["val"]["windows"], "val vessels": mf["val"]["vessels"], "test windows": mf["test"]["windows"],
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


def region_label(build):
    """'sf' for sf_2025-03_x (main month), 'sf 2025-12' for another month."""
    parts = Path(build).name.split("_")
    month = parts[1] if len(parts) > 1 and re.fullmatch(r"\d{4}-\d{2}", parts[1]) else "2025-03"
    return parts[0] + ("" if month == "2025-03" else f" {month}")


def t4(final_dir, stale_dir=None):
    rows = []
    files = [(f, "") for f in sorted(glob.glob(f"{final_dir}/final_*_vessel_test.json"))]
    if stale_dir:
        files += [(f, " (memory 2025-03)") for f in sorted(glob.glob(f"{stale_dir}/final_*_vessel_test.json"))]
    for f, note in files:
        res = json.loads(Path(f).read_text(encoding="utf-8"))
        df = pd.read_parquet(Path(f).with_suffix(".parquet"))
        seeds = res["seeds"]
        r = F5.judge_region(df, seeds)
        d = df[(df["seen_mmsi"] == 0).to_numpy()] if r["primary"] == "unseen" else df
        row = {"region": region_label(res["args"]["build"]) + note, "set": r["primary"], "windows": len(d),
               "vessels": int(d["mmsi"].nunique()), "coverage": r["gate"]["coverage"], "CV": round(float(d["fde_cv"].mean()), 1)}
        for arm, label in (("lstm", "LSTM"), ("m0", "M0"), ("final", "Phase 3 final"), ("agree", "memory"), ("switch", "switch")):
            row[label] = pm([d[f"fde_{arm}_s{s}"].mean() for s in seeds])
        for b, v in r["sets"][r["primary"]]["vs"].items():
            row[f"switch − {b}"] = f"{v['mean']:+.1f} ± {v['se']:.1f} (z {v['z']}, CI {v['vessel_boot_ci95']})"
        if "fde_knn_mean" in d:
            v = r["switch_minus_knn"]
            row["knn_mean"] = round(float(d["fde_knn_mean"].mean()), 1)
            row["switch − knn_mean"] = f"{v['mean']:+.1f} ± {v['se']:.1f} (CI {v['vessel_boot_ci95']})"
        row["easy: switch − CV"] = r.get("easy_switch_minus_cv")
        rows.append(row)
    return pd.DataFrame(rows)


def _val_runs(d, prefix, build, suffix=""):
    rs = [json.loads(Path(f).read_text(encoding="utf-8"))
          for f in sorted(glob.glob(f"{d}/{prefix}_{BUILDS[1]}_{build}_vessel_val_s?{suffix}.json"))]
    if not rs:
        return None, None
    fde = round(float(np.mean([r["metrics"]["headline"]["FDE"] for r in rs])), 1)
    g = [r["gate"]["headline"]["g_mean_covered"] for r in rs if "gate" in r]
    return fde, (round(float(np.mean(g)), 2) if g and None not in g else None)


def t5(ceiling_dir, model_dir, agree_dir):
    sw = json.loads((Path(agree_dir) / "judge_switch.json").read_text(encoding="utf-8"))["regions"]
    rows = []
    for b in BUILDS[1:]:                                    # sf: no val runs (clean test)
        cf = Path(ceiling_dir) / f"ceiling_{b}_vessel_val_gap24h.json"
        if not cf.exists():
            continue
        st = json.loads(cf.read_text(encoding="utf-8"))["strata"]["all"]
        row = {"region (val)": b.split("_")[0], "CV": st.get("cv"), "M0 SoCal": st.get("m0"), "Phase 3 final": st.get("final"),
               "knn_mean (G=24h)": st.get("knn_mean")}
        for d, prefix, name in ((model_dir, "m5", "v0.3"), (agree_dir, "m5a", "agree")):
            for suffix, label in (("", ""), ("_shufmem", " shuffled"), ("_gateoff", " gate off")):
                f, g = _val_runs(d, prefix, b, suffix)
                row[f"{name}{label}"] = f
                if suffix != "_gateoff":
                    row[f"{name}{label} g(cov)"] = g
        row["switch"] = sw.get(b, {}).get("fde")
        row["Phase 3 final (switch seeds)"] = sw.get(b, {}).get("final")   # seeds shared with agree (§12.18)
        rows.append(row)
    return pd.DataFrame(rows)


def t6(step4_json):
    j = json.loads(Path(step4_json).read_text(encoding="utf-8"))
    rows = []
    for reg, r in j["regions"].items():
        for n, c in r["curve"].items():
            v = c.get("mem_vs_ft") or {}
            rows.append({"region (val)": reg.split("_")[0], "windows": r["n"], "N days": n, "memory": c.get("memory"),
                         "fine-tuning": c.get("finetune"), "scratch": c.get("scratch"),
                         "memory − fine-tuning": None if not v else f"{v['mean']:+.1f} ± {v['se']:.1f} (z {v['z']}, CI {v.get('vessel_boot_ci95')})",
                         "M0 region, all days": r["ref"].get("m0_region_all_days"), "M0 SoCal": r["ref"].get("m0_socal"),
                         "Phase 3 final SoCal": r["ref"].get("final_socal")})
    return pd.DataFrame(rows)


def lr_of(path, base_lr="1e-4"):
    """Learning rate of a judge_step4.json from its folder (reports/phase5_ft_lr<lr>/), else the §12.14 base lr."""
    m = re.search(r"phase5_ft_lr([^/\\]+)$", str(Path(path).parent))
    return m.group(1) if m else base_lr


def t6_lr(files):
    """Per region and N: fine-tuning FDE per lr, the lr with the lowest FDE, and memory − that fine-tuning (from the
    judge of that lr, with its vessel CI). The memory is the same in every judge (agree, §12.24)."""
    js = {lr_of(f): json.loads(Path(f).read_text(encoding="utf-8")) for f in files}
    lrs = sorted(js, key=float)
    rows = []
    for reg in js[lrs[0]]["regions"]:
        for n, c in js[lrs[0]]["regions"][reg]["curve"].items():
            ft = {lr: js[lr]["regions"][reg]["curve"][n].get("finetune") for lr in lrs}
            if all(v is None for v in ft.values()):
                continue
            best = min((lr for lr in lrs if ft[lr] is not None), key=lambda lr: ft[lr])
            v = js[best]["regions"][reg]["curve"][n].get("mem_vs_ft") or {}
            rows.append({"region (val)": reg.split("_")[0], "N days": n, "memory": c.get("memory"),
                         **{f"fine-tuning lr {lr}": ft[lr] for lr in lrs}, "best lr": best,
                         "memory − best fine-tuning": None if not v else
                         f"{v['mean']:+.1f} ± {v['se']:.1f} (z {v['z']}, CI {v.get('vessel_boot_ci95')})"})
    return pd.DataFrame(rows)


T7_GROUPS = ("all", "covered", "uncovered", "tier_easy", "tier_hard")


def t7(mm_json):
    """multimodal.py test JSON: per region and group, min-of-K (FDE on our regions, ADE on EnvShip)."""
    j = json.loads(Path(mm_json).read_text(encoding="utf-8"))
    tabs = [(region_label(b), "FDE", r["table"]) for b, r in j.get("ours", {}).items()]
    tabs += [(f"EnvShip {s}", "ADE", r["ade"]["table"]) for s, r in j.get("envship", {}).items()]
    rows = []
    for name, metric, tab in tabs:
        for g in T7_GROUPS:
            if g in tab:
                r = tab[g]
                rows.append({"data": name, "metric": metric, "group": g, "n": r["n"], "@1": r["mem_1"], "@3": r["mem_3"],
                             "@6": r["mem_6"], "anchors only @6": r["anc_6"],
                             "memory − anchors @6 [CI]": "{:+.2f} [{}, {}]".format(*r["mem_minus_anchors_6"])})
    return pd.DataFrame(rows)


ZERO_SHOT = {"noaa": 101.5}   # EnvShip v2 §6.1: best published DMA → NOAA without retraining (TCN), envship_run.ZS_TARGETS


def t8(xs_dir, envship_dir):
    """Spec §12.30 Z: DMA-trained M0 / memory model on the other EnvShip sources (their memory, test), paired per
    seed; next to them the models trained on the target source and the published references."""
    load = lambda pat: {int(re.search(r"_s(\d+)\.json$", f).group(1)): json.loads(Path(f).read_text(encoding="utf-8"))  # noqa: E731
                        for f in sorted(glob.glob(pat))}
    rows = []
    for s in SOURCES[1:]:
        xs = {k: load(f"{xs_dir}/es_dma2{s}_{k}_test_s*.json") for k in ("m0", "agree")}
        if not xs["agree"]:
            continue
        ade = {k: {sd: r["metrics"]["ADE"] for sd, r in v.items()} for k, v in xs.items()}
        d = F5.C._paired(ade["agree"], ade["m0"])
        ind = {k: [r["metrics"]["ADE"] for r in load(f"{envship_dir}/es_{s}_{k}_test_s*.json").values()] for k in ("m0", "agree")}
        best, model, dr_paper, _ = PUBLISHED[s]
        rows.append({"target": s, "seeds": len(d["seeds"]), "coverage": next(iter(xs["agree"].values()))["gate"]["coverage"],
                     "DR ADE (ours)": next(iter(xs["agree"].values()))["reference"]["dead_reckoning"][0],
                     "M0 (DMA)": pm(list(ade["m0"].values()), 2), "memory (DMA)": pm(list(ade["agree"].values()), 2),
                     "memory − M0 (z)": f"{d['mean']:+.2f} ± {d['se']:.2f} ({d['z']})",
                     "M0 (target)": pm(ind["m0"], 2) if ind["m0"] else None,
                     "memory (target)": pm(ind["agree"], 2) if ind["agree"] else None,
                     "published zero-shot": ZERO_SHOT.get(s), "best published": f"{best} ({model})"})
    return pd.DataFrame(rows)


def t9(houston_dir):
    """Spec §12.30 H: Houston-trained models on the other regions' val, vessels outside the Houston training subset
    (paper_houston.judge_df); PAGE-Net − Φ3 is H1, the Southern California PAGE-Net is descriptive."""
    import paper_houston as PH
    rows = []
    for f in sorted(glob.glob(f"{houston_dir}/hval_*.parquet")):
        r = PH.judge_df(pd.read_parquet(f))
        h, x, e = r["H1"], r.get("houston_minus_socal_switch"), r["fde"]
        rows.append({"region": region_label(Path(f).stem.removeprefix("hval_")), "windows": r["n"], "CV": e["cv"],
                     "M0": e["m0"], "Φ3": e["final"], "memory model": e["agree"], "PAGE-Net": e["switch"],
                     "PAGE-Net − Φ3 (z) [vessel CI]": "{:+.2f} ({}) [{}, {}]".format(h["mean"], h["z"], *h["vessel_boot_ci95"]),
                     "PAGE-Net, SoCal-trained": e.get("rswitch"),
                     "Houston − SoCal (z)": None if x is None else f"{x['mean']:+.2f} ({x['z']})"})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset_root", default="dataset")
    ap.add_argument("--envship_root", default="data/envship")
    ap.add_argument("--envship_dir", default="reports/envship")
    ap.add_argument("--final_dir", default="reports/phase5_final_paper")
    ap.add_argument("--stale_dir", default="reports/phase5_final_paper_stale")
    ap.add_argument("--ceiling_dir", default="reports/phase5")
    ap.add_argument("--model_dir", default="reports/phase5_model")
    ap.add_argument("--agree_dir", default="reports/phase5_agree")
    ap.add_argument("--step4", default="reports/phase5_agree/judge_step4.json")
    ap.add_argument("--step4_lr", default="reports/phase5_ft_lr*/judge_step4.json",
                    help="judge_step4 του καθενός lr του §12.24· μαζί με το --step4 (lr 1e-4)")
    ap.add_argument("--multimodal", default="reports/multimodal/multimodal_test_both.json")
    ap.add_argument("--xs_dir", default="reports/envship_xs", help="envship_run.py, μοντέλα του DMA στις άλλες πηγές")
    ap.add_argument("--houston_dir", default="reports/paper_houston", help="paper_houston.py --run (hval_*.parquet)")
    ap.add_argument("--out_dir", default="reports/paper")
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tables = {"T1 data": t1(a.dataset_root, a.envship_root, a.final_dir), "T2 EnvShip test": t2(a.envship_dir),
              "T3 DMA strata (EnvShip Table 3 columns)": t3(a.envship_dir), "T4 our regions, test (FDE m)": t4(a.final_dir, a.stale_dir),
              "T5 ablations, val (FDE m)": t5(a.ceiling_dir, a.model_dir, a.agree_dir),
              "T6 data quantity, val (FDE m)": t6(a.step4)}
    lr_files = sorted(glob.glob(a.step4_lr)) + [a.step4]
    if len(lr_files) > 1:
        tables["T6b fine-tuning per lr, val (FDE m)"] = t6_lr(lr_files)
    if Path(a.multimodal).exists():
        tables["T7 multiple hypotheses, test (min-of-K, m)"] = t7(a.multimodal)
    if glob.glob(f"{a.xs_dir}/es_dma2*_agree_test_s*.json"):
        tables["T8 EnvShip DMA-trained on other sources, test (ADE m)"] = t8(a.xs_dir, a.envship_dir)
    if glob.glob(f"{a.houston_dir}/hval_*.parquet"):
        tables["T9 Houston-trained, val, outside Houston training vessels (FDE m)"] = t9(a.houston_dir)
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
