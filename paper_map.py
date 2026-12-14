#!/usr/bin/env python3
"""
paper_map.py — Fig. 1 του paper (blueprint F2): (a) οι περιοχές μελέτης, (b)–(i) πυκνότητα της μνήμης ανά περιοχή.
PNG στα 1000 dpi και πλάτος 190 mm (Guide for Authors)· μέσα στην εικόνα μόνο άξονες, ονόματα περιοχών, colorbar και
γράμματα πάνελ· η λεζάντα είναι στο docs/paper/results.md.

  μνήμη  παράθυρα του train (manifest vessel) χωρίς τα πλοία του early stopping, όπως το stageF_memory.py· θέση = το
         σημείο του πλέγματος στο t0 (row0 + OBS − 1). Το πλήθος ελέγχεται έναντι του stageF_meta.json (Table 1).
  ξηρά   OSM land polygons (stageC_shore.find_land_shp), απλοποιημένα για το σχήμα (χρειάζεται shapely, pyogrio).

    python paper_map.py            # → reports/paper/figures/F2_map.png και F2_map.csv (πλήθη ανά περιοχή)
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

import baselines as BL
import loader as LD
import paper_figures as PF
import phase5_ceiling as C

VERSION = "paper-map-v0.1"
# Table 1 order: training, development (transfer), clean test regions; the San Francisco December build shares the box
# of the March build and is not drawn separately
BUILDS = ("socal_2025-03_b19c45d7", "houston_2025-03_7bfeb419", "nynj_2025-03_e1f297e0", "miss_2025-03_84fad9f6",
          "sf_2025-03_4f1af1af", "hrd_2025-03_c5559873", "fla_2025-03_d9544484", "pnw_2025-03_9eba75fa")
OVERVIEW = (-136.0, -62.0, 21.0, 52.0)      # lon min, lon max, lat min, lat max of panel (a)
# label of each box in panel (a): (lon, lat, ha, va, text); two lines where one would cross a neighbouring box
LABELS = {"pnw": (-127.6, 47.5, "right", "center", "Pacific\nNorthwest"),
          "sf": (-125.6, 38.0, "right", "center", "San Francisco"),
          "socal": (-120.6, 32.5, "right", "center", "Southern\nCalifornia"),
          "houston": (-97.6, 29.0, "right", "center", "Houston"),
          "miss": (-89.5, 33.0, "center", "bottom", "Mississippi Delta"),
          "fla": (-80.5, 23.4, "center", "top", "South Florida"),
          "hrd": (-74.4, 35.5, "left", "center", "Hampton Roads"),
          "nynj": (-70.4, 41.0, "left", "center", "New York–\nNew Jersey")}
CELL_DEG = 0.01                             # density cell, ≈ 1.1 km × 0.9 km at 38°N
KM_PER_DEG = 111.32
LAND, SEA = "#d9d9d9", "white"


def region_box(build):
    return json.loads((Path(build) / "build_meta.json").read_text(encoding="utf-8"))["config"]["region"]


def memory_positions(build, manifest="vessel"):
    """Latitude and longitude at t0 of the memory windows of a build (train split, without the early-stopping vessels,
    as stageF_memory.py), in the row order of loader.load_rows; the count must equal the stage F funnel."""
    files = sorted(glob.glob(f"{build}/day_*.parquet"))
    x = pd.concat([pd.read_parquet(f, columns=["mmsi", "t", "lat", "lon"]) for f in files], ignore_index=True)
    x = x.sort_values(["mmsi", "t"], kind="mergesort").reset_index(drop=True)
    w = C.split_windows(build, manifest, "train")
    w = w[~(BL._hash01(w["mmsi"].to_numpy()) < 0.1)]
    r = w["row0"].to_numpy() + LD.OBS - 1
    if not (x["mmsi"].to_numpy()[r] == w["mmsi"].to_numpy()).all():
        raise AssertionError(f"{build}: row0 does not match the rows of the build")
    n = json.loads((Path(build) / "stageF" / "stageF_meta.json").read_text(encoding="utf-8"))["funnel"]["memory"]
    if len(w) != n:
        raise AssertionError(f"{build}: {len(w)} memory windows, stage F has {n}")
    return x["lat"].to_numpy(float)[r], x["lon"].to_numpy(float)[r]


def density(lat, lon, box, cell=CELL_DEG):
    """Windows per km² on a grid of cell° over the box: (lon edges, lat edges, density (lat, lon))."""
    ex = np.arange(box["lon_min"], box["lon_max"] + cell / 2, cell)
    ey = np.arange(box["lat_min"], box["lat_max"] + cell / 2, cell)
    h, _, _ = np.histogram2d(lat, lon, bins=(ey, ex))
    yc = (ey[:-1] + ey[1:]) / 2
    area = (cell * KM_PER_DEG) ** 2 * np.cos(np.radians(yc))[:, None]
    return ex, ey, h / area


def land_polygons(osm_dir, bbox, tolerance):
    """Exterior rings (lon, lat) of the OSM land polygons that intersect bbox, simplified by tolerance (°)."""
    import pyogrio
    import shapely
    import stageC_shore as SC
    _, _, wkb, _ = pyogrio.raw.read(SC.find_land_shp(osm_dir), bbox=bbox, columns=[])
    g = shapely.clip_by_rect(shapely.from_wkb(wkb), *bbox)
    parts = shapely.get_parts(shapely.simplify(g, tolerance))
    parts = parts[(shapely.get_type_id(parts) == 3) & ~shapely.is_empty(parts)]
    return [shapely.get_coordinates(shapely.get_exterior_ring(p)) for p in parts]


# ---------------------------------------------------------------------------
def _geo_axis(ax, lon0, lon1, lat0, lat1, step):
    ax.set_xlim(lon0, lon1)
    ax.set_ylim(lat0, lat1)
    ax.set_aspect(1 / np.cos(np.radians((lat0 + lat1) / 2)))
    ax.set_facecolor(SEA)
    ax.set_xticks(np.arange(np.ceil(lon0 / step) * step, lon1 + 1e-9, step))
    ax.set_yticks(np.arange(np.ceil(lat0 / step) * step, lat1 + 1e-9, step))
    ax.set_xticklabels([f"{-v:g}°W" for v in ax.get_xticks()])
    ax.set_yticklabels([f"{v:g}°N" for v in ax.get_yticks()])
    ax.tick_params(colors=PF.INK2, labelsize=PF.FS_SMALL - 1, length=2, width=0.5, pad=1.5)
    for s in ax.spines.values():
        s.set_color(PF.INK2)
        s.set_linewidth(0.5)


def _land(ax, rings):
    from matplotlib.collections import PolyCollection
    if rings:
        ax.add_collection(PolyCollection(rings, facecolor=LAND, edgecolor="none", zorder=1))


def plot_map(regions, path, land=None):
    """regions: {code: {"box": box, "edges": (ex, ey), "density": array}}; land: {"overview": rings, code: rings}."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    from matplotlib.patches import Rectangle
    land = land or {}
    pos = np.concatenate([r["density"][r["density"] > 0] for r in regions.values()])
    norm = LogNorm(vmin=pos.min(), vmax=pos.max())
    cmap = LinearSegmentedColormap.from_list("blue", ["#cfe3f8", PF.C1, "#0b2f5c"])     # one hue, light to dark
    fig = plt.figure(figsize=PF._size(PF.FULL_MM, 175), dpi=PF.DPI)
    gs = fig.add_gridspec(3, 4, height_ratios=(1.15, 1, 1), hspace=0.25, wspace=0.42,
                          left=0.07, right=0.89, top=0.97, bottom=0.04)
    ax = fig.add_subplot(gs[0, :])
    _geo_axis(ax, *OVERVIEW, step=10)
    _land(ax, land.get("overview"))
    for code, r in regions.items():
        b = r["box"]
        ax.add_patch(Rectangle((b["lon_min"], b["lat_min"]), b["lon_max"] - b["lon_min"], b["lat_max"] - b["lat_min"],
                               facecolor="none", edgecolor=PF.C1, linewidth=1.0, zorder=3))
        lon, lat, ha, va, text = LABELS[code]
        ax.text(lon, lat, text, ha=ha, va=va, fontsize=PF.FS_SMALL, color=PF.INK, linespacing=1.0, zorder=4)
    PF._panel(ax, 0)
    for k, (code, r) in enumerate(regions.items()):
        a = fig.add_subplot(gs[1 + k // 4, k % 4])
        b = r["box"]
        _geo_axis(a, b["lon_min"], b["lon_max"], b["lat_min"], b["lat_max"], step=2)
        _land(a, land.get(code))
        ex, ey = r["edges"]
        im = a.pcolormesh(ex, ey, np.ma.masked_equal(r["density"], 0), cmap=cmap, norm=norm, shading="flat",
                          rasterized=True, zorder=2)
        PF._panel(a, k + 1)
    cb = fig.colorbar(im, cax=fig.add_axes((0.92, 0.06, 0.012, 0.52)))
    cb.set_label("memory windows per km$^{2}$", color=PF.INK, fontsize=PF.FS)
    cb.ax.tick_params(which="both", colors=PF.INK2, labelsize=PF.FS_SMALL)
    cb.outline.set_linewidth(0.5)
    fig.savefig(path)
    plt.close(fig)
    return fig


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset_root", default="dataset")
    ap.add_argument("--osm_dir", default="data/osm/2026-12-10")
    ap.add_argument("--out_dir", default="reports/paper/figures")
    a = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    regions, rows = {}, []
    land = {"overview": land_polygons(a.osm_dir, (OVERVIEW[0], OVERVIEW[2], OVERVIEW[1], OVERVIEW[3]), 0.05)}
    for b in BUILDS:
        d = Path(a.dataset_root) / b
        code, box = b.split("_")[0], region_box(d)
        lat, lon = memory_positions(d)
        ex, ey, dens = density(lat, lon, box)
        regions[code] = {"box": box, "edges": (ex, ey), "density": dens}
        land[code] = land_polygons(a.osm_dir, (box["lon_min"], box["lat_min"], box["lon_max"], box["lat_max"]), 0.002)
        inside = (lat >= box["lat_min"]) & (lat <= box["lat_max"]) & (lon >= box["lon_min"]) & (lon <= box["lon_max"])
        rows.append({"region": code, "memory windows": len(lat), "outside box": int((~inside).sum()),
                     "cells with memory (%)": round(100 * float((dens > 0).mean()), 1),
                     "max per km2": round(float(dens.max()), 1)})
    t = pd.DataFrame(rows)
    t.to_csv(out / "F2_map.csv", index=False)
    plot_map(regions, out / "F2_map.png", land)
    print(f"## F2_map ({VERSION})\n{t.to_string(index=False)}\n→ {out / 'F2_map.png'}")
    return t


if __name__ == "__main__":
    main()
