#!/usr/bin/env python3
"""
paper_figures.py — σχήματα του paper από τα αρχεία αποτελεσμάτων (docs/paper_blueprint.md §4), PNG. Κανένα νούμερο με
το χέρι. Μέσα στην εικόνα μόνο άξονες, υπόμνημα και γράμματα πάνελ· οι λεζάντες είναι στο docs/paper/results.md. Τα F1 (διάγραμμα), F2 (χάρτης) και F5 (παραδείγματα τροχιών, θέλουν προβλέψεις) δεν είναι εδώ.

  F3  κέρδος έναντι κάλυψης μνήμης (περιγραφικό): EnvShip μνήμη − M0 (% ADE), δικές μας περιοχές διακόπτης − Φ3 (% FDE)
  F4  ποσότητα δεδομένων (val): μνήμη / fine-tuning στο καλύτερο lr / από την αρχή ανά N, Houston / miss / nynj
  F6  g στα καλυμμένα παράθυρα (val), κανονική έναντι ανακατεμένης μνήμης, ανά tier, στις 3 περιοχές μεταφοράς

    python paper_figures.py            # → reports/paper/figures/F*.png και F*.csv (τα δεδομένα κάθε σχήματος)
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

import paper_tables as PT
import phase5_final as F5

VERSION = "paper-figures-v0.3"   # v0.2: no titles or notes inside the figures (captions go in the text), panels (a), (b), …
                                 # v0.3: Guide for Authors sizes: drawn at final width, PNG at 1000 dpi; full names
S = PT.BUILDS[1]                                  # SoCal (training)
CLEAN = ("sf", "hrd", "fla", "pnw", "sf 2025-12")  # clean tests (spec §12.21, §12.22)
TRANSFER = ("houston_2025-03_7bfeb419", "nynj_2025-03_e1f297e0", "miss_2025-03_84fad9f6")
TIERS = ("easy", "medium", "hard")
# names used in the paper text and tables (display only; data keep the build/source codes)
NAMES = {"dma": "DMA", "noaa": "NOAA", "piraeus": "Piraeus", "norway": "Norway",
         "socal": "Southern California", "sf": "San Francisco", "sf 2025-12": "San Francisco (Dec.)",
         "houston": "Houston", "nynj": "New York–New Jersey", "miss": "Mississippi Delta",
         "hrd": "Hampton Roads", "fla": "South Florida", "pnw": "Pacific Northwest"}
LABEL_OFFSET = {"hrd": (4, -10), "sf 2025-12": (4, -10)}   # points, default (4, 3): avoid overlapping labels
# reference palette of the dataviz method (slots 1–3 validate all-pairs), text and grid inks
C1, C2, C3, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e5e5e5"
# Ocean Engineering Guide for Authors (docs/papers/oe_guide.txt), bitmapped line drawings: PNG, minimum 1000 dpi,
# minimum width 7480 px for a full page (190 mm) and 3543 px for a single column (90 mm); text must not be
# disproportionately small. The guide gives no font size: 8 pt labels and 7 pt ticks/legends at final size.
DPI, FULL_MM = 1000, 190
FS, FS_SMALL = 8, 7


def _size(width_mm, height_mm):
    return width_mm / 25.4, height_mm / 25.4


# ---------------------------------------------------------------------------
def f3_data(envship_dir, envship_root, final_dir):
    """One row per source / region: memory coverage of the test and the relative gain (%) of the memory model over
    its memory-less counterpart (EnvShip: agree − M0, ADE; ours: switch − Φ3, FDE of the primary set)."""
    rows = []
    for s in PT.SOURCES:
        ade = {k: [json.loads(Path(f).read_text(encoding="utf-8"))["metrics"]["ADE"]
                   for f in sorted(glob.glob(f"{envship_dir}/es_{s}_{k}_test_s?.json"))] for k in ("m0", "agree")}
        if not ade["agree"] or not ade["m0"]:
            continue
        fm = json.loads((Path(envship_root) / s / "stageF_test" / "stageF_meta.json").read_text(encoding="utf-8"))
        base = float(np.mean(ade["m0"]))
        rows.append({"data": "EnvShip", "name": s, "coverage": fm["with_neighbour"] / fm["queries"],
                     "gain_pct": 100 * (float(np.mean(ade["agree"])) - base) / base, "clean": True})
    for f in sorted(glob.glob(f"{final_dir}/final_*_vessel_test.json")):
        res = json.loads(Path(f).read_text(encoding="utf-8"))
        df = pd.read_parquet(Path(f).with_suffix(".parquet"))
        r = F5.judge_region(df, res["seeds"])
        d = df[(df["seen_mmsi"] == 0).to_numpy()] if r["primary"] == "unseen" else df
        base = float(np.mean([d[f"fde_final_s{s}"].mean() for s in res["seeds"]]))
        name = PT.region_label(res["args"]["build"])
        rows.append({"data": "ours", "name": name, "coverage": r["gate"]["coverage"],
                     "gain_pct": 100 * r["sets"][r["primary"]]["vs"]["final"]["mean"] / base, "clean": name in CLEAN})
    return pd.DataFrame(rows)


def f4_data(step4_json, lr_files):
    """Per region and N days (numeric N only): memory and from-scratch FDE (judge_step4 of agree), fine-tuning at the
    best of the learning rates (T6b) and the M0 of the region trained on all days."""
    j = json.loads(Path(step4_json).read_text(encoding="utf-8"))
    lr = PT.t6_lr(lr_files).set_index(["region (val)", "N days"])
    ft_cols = [c for c in lr.columns if c.startswith("fine-tuning lr ")]
    rows = []
    for reg, r in j["regions"].items():
        for n, c in r["curve"].items():
            if not n.isdigit():
                continue
            key = (reg.split("_")[0], n)
            rows.append({"region": reg.split("_")[0], "N": int(n), "memory": c.get("memory"), "scratch": c.get("scratch"),
                         "finetune_best": float(lr.loc[key, ft_cols].min()) if key in lr.index else np.nan,
                         "m0_region_all_days": r["ref"].get("m0_region_all_days")})
    return pd.DataFrame(rows).sort_values(["region", "N"]).reset_index(drop=True)


def f6_data(agree_dir, builds=TRANSFER, seeds=(0, 1, 2)):
    """Gate g of agree on covered headline val windows, normal and shuffled memory, pooled over seeds."""
    parts = []
    for b in builds:
        for suffix, mem in (("", "normal"), ("_shufmem", "shuffled")):
            for s in seeds:
                f = Path(agree_dir) / f"m5a_{S}_{b}_vessel_val_s{s}{suffix}_windows.parquet"
                if not f.exists():
                    continue
                w = pd.read_parquet(f, columns=["headline", "n_nb", "g", "tier_cv"])
                w = w[(w["headline"] == 1) & (w["n_nb"] > 0)]
                parts.append(pd.DataFrame({"region": b.split("_")[0], "memory": mem, "seed": s,
                                           "tier": w["tier_cv"].astype(str).to_numpy(), "g": w["g"].to_numpy()}))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["region", "memory", "seed", "tier", "g"])


# ---------------------------------------------------------------------------
def _panel(ax, k):
    """Panel letter only; what each panel shows is written in the caption (docs/paper/results.md)."""
    ax.set_title(f"({chr(ord('a') + k)})", color=INK, fontsize=FS, loc="left")


def _style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=FS_SMALL)


def plot_f3(d, path):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=_size(FULL_MM, 75), dpi=DPI)
    for k, (ax, (key, ylab)) in enumerate(zip(axes, (("EnvShip", "memory − M0 (% of M0 ADE)"),
                                                    ("ours", "switch − Φ3 (% of Φ3 FDE)")))):
        p = d[d["data"] == key]
        for clean, face in ((True, C1), (False, "white")):
            q = p[p["clean"] == clean]
            ax.scatter(100 * q["coverage"], q["gain_pct"], s=25, facecolor=face, edgecolor=C1, linewidth=1.2, zorder=3,
                       label=None if key == "EnvShip" else ("clean test" if clean else "test used in earlier phases"))
        for _, r in p.iterrows():
            ax.annotate(NAMES.get(r["name"], r["name"]), (100 * r["coverage"], r["gain_pct"]),
                        xytext=LABEL_OFFSET.get(r["name"], (4, 3)), textcoords="offset points",
                        fontsize=FS_SMALL, color=INK)
        ax.axhline(0, color=INK2, linewidth=0.6)
        ax.set_xlabel("memory coverage of the test windows (%)", color=INK, fontsize=FS)
        ax.set_ylabel(ylab, color=INK, fontsize=FS)
        ax.margins(y=0.12)
        _panel(ax, k)
        _style(ax)
    axes[1].legend(frameon=False, fontsize=FS_SMALL, loc="lower left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return fig


def plot_f4(d, path):
    import matplotlib.pyplot as plt
    regs = list(dict.fromkeys(d["region"]))
    fig, axes = plt.subplots(1, len(regs), figsize=_size(FULL_MM, 70), dpi=DPI, sharex=True)
    axes = np.atleast_1d(axes)
    for k, (ax, reg) in enumerate(zip(axes, regs)):
        p = d[d["region"] == reg]
        for col, color, label in (("memory", C1, "memory (no training)"), ("finetune_best", C2, "fine-tuning, best lr"),
                                  ("scratch", C3, "from scratch")):
            ax.plot(p["N"], p[col], color=color, linewidth=1.2, marker="o", markersize=3, label=label)
        ax.axhline(p["m0_region_all_days"].iloc[0], color=INK2, linewidth=0.8, linestyle="--",
                   label="M0 trained on all days")
        ax.set_xscale("log")
        ax.set_xticks(sorted(p["N"].unique()))
        ax.set_xticklabels([str(n) for n in sorted(p["N"].unique())])
        ax.minorticks_off()
        ax.set_xlabel("days of data from the new region ($N$)", color=INK, fontsize=FS)
        _panel(ax, k)
        _style(ax)
    axes[0].set_ylabel("FDE at 10 min (m)", color=INK, fontsize=FS)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=FS_SMALL, loc="upper center", ncol=4)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path)
    plt.close(fig)
    return fig


def plot_f6(d, path):
    import matplotlib.pyplot as plt
    regs = list(dict.fromkeys(d["region"]))
    fig, axes = plt.subplots(1, len(regs), figsize=_size(FULL_MM, 65), dpi=DPI, sharey=True)
    axes = np.atleast_1d(axes)
    for j, (ax, reg) in enumerate(zip(axes, regs)):
        p = d[d["region"] == reg]
        for k, (mem, color) in enumerate((("normal", C1), ("shuffled", C2))):
            data = [p[(p["memory"] == mem) & (p["tier"] == t)]["g"].to_numpy() for t in TIERS]
            pos = np.arange(len(TIERS)) + (k - 0.5) * 0.36
            bp = ax.boxplot(data, positions=pos, widths=0.3, patch_artist=True, showfliers=False,
                            medianprops={"color": INK, "linewidth": 1.0}, whiskerprops={"color": INK2, "linewidth": 0.6},
                            capprops={"color": INK2, "linewidth": 0.6}, boxprops={"linewidth": 0})
            for b in bp["boxes"]:
                b.set_facecolor(color)
            ax.plot([], [], color=color, linewidth=5, label=f"{mem} memory")
        ax.set_xticks(range(len(TIERS)))
        ax.set_xticklabels(TIERS)
        ax.set_ylim(0, 1)
        _panel(ax, j)
        _style(ax)
    axes[0].set_ylabel("gate $g$", color=INK, fontsize=FS)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=FS_SMALL, loc="upper center", ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path)
    plt.close(fig)
    return fig


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--envship_root", default="data/envship")
    ap.add_argument("--envship_dir", default="reports/envship")
    ap.add_argument("--final_dir", default="reports/phase5_final_paper")
    ap.add_argument("--agree_dir", default="reports/phase5_agree")
    ap.add_argument("--step4", default="reports/phase5_agree/judge_step4.json")
    ap.add_argument("--step4_lr", default="reports/phase5_ft_lr*/judge_step4.json")
    ap.add_argument("--out_dir", default="reports/paper/figures")
    a = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    figs = {"F3_gain_vs_coverage": (f3_data(a.envship_dir, a.envship_root, a.final_dir), plot_f3),
            "F4_data_quantity": (f4_data(a.step4, sorted(glob.glob(a.step4_lr)) + [a.step4]), plot_f4),
            "F6_gate_shuffled": (f6_data(a.agree_dir), plot_f6)}
    for name, (d, plot) in figs.items():
        d.to_csv(out / f"{name}.csv", index=False)
        plot(d, out / f"{name}.png")
        summary = d.groupby(["region", "memory", "tier"])["g"].median().round(2) if name.startswith("F6") else d
        print(f"## {name} ({VERSION})\n{summary.to_string()}\n→ {out / (name + '.png')}\n")
    return figs


if __name__ == "__main__":
    main()
