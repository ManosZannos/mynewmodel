#!/usr/bin/env python3
"""
paper_examples.py — Fig. 3 του paper (blueprint F5): παραδείγματα προβλέψεων στα καθαρά test, PNG στα 1000 dpi και
πλάτος 190 mm· μέσα στην εικόνα μόνο άξονες, υπόμνημα και γράμματα πάνελ (λεζάντα στο docs/paper/results.md).

  επιλογή   κανόνας στα final_<build>_vessel_test.parquet του phase5_final.py, seed 0, κύριο σύνολο (seen_mmsi = 0 όπου
            υπάρχει)· όχι με το χέρι:
              (a)–(d) ανά καθαρή περιοχή: καλυμμένο παράθυρο του hard tier στη διάμεσο του switch − Φ3 (FDE)
              (e)     καλυμμένο hard παράθυρο στο 90ό εκατοστημόριο του switch − Φ3, όλες οι καθαρές περιοχές (η μνήμη χάνει)
              (f)     μη καλυμμένο παράθυρο στη διάμεσο του FDE του Φ3, όλες οι καθαρές περιοχές (switch = Φ3)
  πρόβλεψη  κάθε μοντέλο στο ίδιο σύνολο και με τα ίδια batches με την αξιολόγησή του (v0.3): Φ3 και LSTM (args του
            final_*.json) σε όλα τα headline του test, όπως το phase5_final.py· agree (--agree_model, μνήμη της περιοχής)
            σε όλο το test, όπως το phase5.py --load_model· μετά μόνο τα επιλεγμένα. Γείτονες R_j, βάρη a_j (hook στο att).
            Το FDE κάθε μοντέλου πρέπει να ισούται (0.01 m) με το fde_*_s0 του parquet, αλλιώς σταματά.
  πλαίσιο   του loader: μέτρα ανατολικά / βόρεια από την τελευταία αναφορά ≤ t0.
  ξηρά      (v0.5) η γεωμετρία του σταδίου Γ της περιοχής (land polygons ΜΕΙΟΝ τα πολύγωνα νερού του Geofabrik, cache
            prepared_<key>.parquet του φακέλου OSM), με τις τρύπες της· έλεγχος: κανένα σημείο του πραγματικού μέλλοντος
            βαθύτερα από 25 m μέσα στην ξηρά (το QC ακτής του σταδίου Β).

    python paper_examples.py --agree_model reports/phase5_agree/<tag>_s0.pt
        # → reports/paper/figures/F5_examples.png, F5_examples.csv, F5_examples.npz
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
import phase3 as P3
import phase5_ceiling as C

VERSION = "paper-examples-v0.8"   # v0.8: American spelling in the legend; v0.7: final model named PAGE-Net in the legend
                                  # v0.6: zoom on the future (last 3 observed points), past may leave the panel
                                  # v0.5: land of stage C (rivers and docks cut out) drawn with its holes
                                  # v0.4: tolerance 1 m, deviations logged next to the seed 0 − seed 1 difference
                                  # v0.3: each model on the set and batches of its evaluation (0.47 m remained)
                                  # v0.2: tolerance 0.1 m (a few windows alone change the GPU kernels: 0.045 m, then 0.17 m)
CLEAN = ("sf_2025-03_4f1af1af", "hrd_2025-03_c5559873", "fla_2025-03_d9544484", "pnw_2025-03_9eba75fa")
# cuDNN convolutions run in TF32 by default on this GPU (10-bit mantissa, ~5e-4 relative), and the kernel choice is
# not fixed between runs: 0.045, 0.17 and 0.47 m were seen on FDEs of 500–650 m, even with the batches of the
# evaluation. Another checkpoint differs by metres to hundreds of metres per window; the log prints both.
SEED, Q_LOSS, TOL_M, TOL_G = 0, 0.9, 1.0, 1e-2
ARMS = (("switch", PF.C1, "PAGE-Net"), ("final", PF.C2, "Φ3"), ("lstm", PF.C3, "LSTM"))


# ---------------------------------------------------------------------------
def primary(df):
    """Primary set of the judge: unseen vessels where the region shares vessels with the SoCal training (sf)."""
    if "seen_mmsi" in df and (df["seen_mmsi"] == 1).any():
        return df[df["seen_mmsi"] == 0]
    return df


def _nearest(d, values, target):
    """Row of d whose value is nearest to target; ties: lowest window_id."""
    d = d.assign(_v=np.abs(np.asarray(values, float) - target)).sort_values(["_v", "window_id"], kind="mergesort")
    return d.iloc[0].drop("_v")


def select(dfs, s=SEED):
    """dfs: {build: final parquet}. One row per panel (build, window_id, rule, FDE of each arm, g, n_nb)."""
    rows, hard, unc = [], [], []
    for b, df in dfs.items():
        df = primary(df).sort_values("window_id")
        cov = df[(df["covered"] == "yes") & (df["tier_cv"] == "hard")].assign(build=b)
        cov = cov.assign(diff=cov[f"fde_switch_s{s}"] - cov[f"fde_final_s{s}"])
        rows.append({**_nearest(cov, cov["diff"], cov["diff"].median()).to_dict(), "rule": "median, covered hard"})
        hard.append(cov)
        unc.append(df[df["covered"] == "no"].assign(build=b))
    hard, unc = pd.concat(hard), pd.concat(unc)
    rows.append({**_nearest(hard, hard["diff"], hard["diff"].quantile(Q_LOSS)).to_dict(),
                 "rule": f"q{Q_LOSS:g}, covered hard (memory loses)"})
    v = unc[f"fde_final_s{s}"]
    rows.append({**_nearest(unc, v, v.median()).to_dict(), "rule": "median, uncovered"})
    keep = ["build", "window_id", "rule", "tier_cv", f"n_nb_s{s}", f"g_s{s}"] + [f"fde_{k}_s{s}" for k, _, _ in ARMS]
    out = pd.DataFrame(rows)
    out = out[keep + [f"fde_{k}_s{s + 1}" for k, _, _ in ARMS if f"fde_{k}_s{s + 1}" in out]].reset_index(drop=True)
    return out.astype({"window_id": int})


def to_frame(lat, lon, plat, plon, lat_first):
    """Geographic -> loader frame (m east, m north from the last report at t0; scale at the first window point),
    the projection of loader.make_arrays."""
    x = np.radians(np.asarray(lon) - plon) * LD.R_EARTH * np.cos(np.radians(lat_first))
    y = np.radians(np.asarray(lat) - plat) * LD.R_EARTH
    return x, y


def neighbour_paths(p, body, k):
    """(n, k, PRED, 2) futures of the neighbours in the loader frame (m), as the memory branch of phase5 sees them
    (speed-scaled along track, course frame of the query, plus the offset p0 − CV); NaN where no neighbour."""
    c = p["c"]
    nb, ratio = c[:, :k].astype(int), c[:, k:2 * k]
    off = c[:, 5 * k:5 * k + 2 * LD.PRED].reshape(len(c), LD.PRED, 2)
    b = np.asarray(body, np.float64)[np.maximum(nb, 0)] / P3.RES_SCALE
    b[..., 0] *= ratio[..., None]
    R = (b + off[:, None]) * P3.RES_SCALE
    out = np.stack([P3.rot(R[:, j], -p["th"]) + p["cv"] for j in range(k)], axis=1)
    out[nb < 0] = np.nan
    return out


def rows_of(all_ids, ids):
    """Positions of ids in all_ids (the window order of a loader split); every id must be there."""
    r = pd.Index(np.asarray(all_ids)).get_indexer(np.asarray(ids))
    if (r < 0).any():
        raise AssertionError(f"windows {np.asarray(ids)[r < 0]} missing from the split")
    return r


def check_fde(name, pred, fut, expected, other=None):
    """FDE of pred must equal the evaluated FDE within TOL_M; other (next seed) is printed as the scale of a
    different checkpoint."""
    got = BL.errors(pred, fut)[1]
    dev = np.abs(got - np.asarray(expected, float))
    print(f"  {name}: |FDE − evaluated| max {dev.max():.3f} m"
          + ("" if other is None else f" | |seed 0 − seed 1| min {np.abs(np.asarray(expected) - np.asarray(other)).min():.1f} m"))
    bad = dev > TOL_M
    if bad.any():
        raise AssertionError(f"{name}: FDE {got[bad]} ≠ {np.asarray(expected)[bad]} of the final parquet")
    return got


# ---------------------------------------------------------------------------
def predict_build(b, sel, res_args, agree_model, s=SEED):
    """Predictions of the selected windows of one build; each arm checked against the final parquet."""
    import torch
    import phase5 as P5
    import phase5_agree as A
    import phase5_final as F5
    dev = BL.device_info(torch)["device"]
    x = LD.load_rows(b, BL.shore_dir_of(b))
    ev = LD.load_split(b, "vessel", "test", headline_only=True, x=x)        # as phase5_final.py
    ids = np.sort(sel["window_id"].to_numpy())
    rh = rows_of(ev["meta"]["window_id"], ids)
    e = C.subset(ev, np.isin(np.arange(len(ev["meta"])), rh))
    out = {}
    ck_final = [q for q in sorted(glob.glob(res_args["final"])) if F5.seed_of(q) == s][0]
    model, ck = P3.load_checkpoint(ck_final, dev)
    arch = ck["arch"]
    cf = (P3.load_field(Path(b) / res_args["field_dir"] / "field.parquet", ev["meta"]["window_id"].to_numpy(),
                        arch["channels"]) if arch["channels"] else None)
    out["final"] = P3.predict(P3.net_fn(model, dev), P3.prepare(ev, not arch["no_rotate"], cf), not arch["no_cv"])[rh]
    lq = [q for q in sorted(glob.glob(res_args["lstm"])) if F5.seed_of(q) == s][0]
    lstm = BL.make_lstm(ev["obs"].shape[-1], LD.PRED).to(dev)
    lstm.load_state_dict(torch.load(lq, map_location=dev))
    out["lstm"] = BL.lstm_predict(lstm, ev["obs"], dev)[rh]
    del ev
    ck = torch.load(agree_model, map_location=dev)
    if int(ck["args"]["seed"]) != s:
        raise AssertionError(f"{agree_model}: seed {ck['args']['seed']}, expected {s}")
    am = A.make_model(ck["arch"]).to(dev)
    am.load_state_dict(ck["state"])
    bank = np.load(Path(b) / ck["arch"]["memory_dir"] / "bank.npz")
    am.set_bank(bank)
    ea = LD.load_split(b, "vessel", "test", x=x)                            # as phase5.py --load_model
    ra = rows_of(ea["meta"]["window_id"], ids)
    pa = P3.prepare(ea)
    pa["c"] = A.memory_context(b, ea, pa, ck["arch"]["memory_dir"])
    logits = []
    hook = am.att.register_forward_hook(lambda m, i, o: logits.append(o.detach().cpu().numpy()[..., 0]))
    out["agree"] = P3.predict(P3.net_fn(am, dev), pa)[ra]
    hook.remove()
    g = P5.gates(am, pa, dev)[ra]
    p = {key: v[ra] for key, v in pa.items()}
    del ea, pa
    k = ck["arch"]["k"]
    valid = p["c"][:, :k] >= 0
    z = np.where(valid, np.concatenate(logits)[ra], -np.inf)
    a = np.exp(z - z.max(1, keepdims=True, initial=-1e30))
    a = np.where(valid, a, 0.0) / np.maximum(np.where(valid, a, 0.0).sum(1, keepdims=True), 1e-30)
    cov = valid.any(1)
    out["switch"] = np.where(cov[:, None, None], out["agree"], out["final"])
    order = rows_of(ids, sel["window_id"].to_numpy())
    sel_o = sel.set_index("window_id").loc[ids]
    for name in ("final", "lstm", "switch"):
        check_fde(f"{b} {name}", out[name], e["fut"], sel_o[f"fde_{name}_s{s}"], sel_o.get(f"fde_{name}_s{s + 1}"))
    if not np.allclose(g, sel_o[f"g_s{s}"].to_numpy(), atol=TOL_G):
        raise AssertionError(f"{b}: gate {g} ≠ {sel_o[f'g_s{s}'].to_numpy()}")
    w = LD._read_tab(Path(b) / "stageB" / "windows.parquet").set_index("window_id").loc[e["meta"]["window_id"]]
    ix = LD.window_rows(x, w.reset_index())
    plat, plon = x["P_LAT"].to_numpy(float)[ix[:, LD.OBS - 1]], x["P_LON"].to_numpy(float)[ix[:, LD.OBS - 1]]
    lat_first = x["lat"].to_numpy(float)[ix[:, 0]]
    fx, fy = to_frame(x["lat"].to_numpy(float)[ix[:, LD.OBS:]], x["lon"].to_numpy(float)[ix[:, LD.OBS:]],
                      plat[:, None], plon[:, None], lat_first[:, None])
    if np.abs(np.stack([fx, fy], -1) - e["fut"]).max() > 0.5:
        raise AssertionError(f"{b}: to_frame does not reproduce the loader frame")
    avail = e["obs"][:, :LD.OBS, LD.FEATURES.index("available")] > 0
    nbrs = neighbour_paths(p, bank["body"], k)
    return [{"obs": e["pos"][i][avail[i]].astype(float), "fut": e["fut"][i].astype(float),
             "pred": {n: out[n][i] for n, _, _ in ARMS}, "nbrs": nbrs[i][valid[i]], "a": a[i][valid[i]],
             "geo": (plat[i], plon[i], lat_first[i]), "window_id": int(e["meta"]["window_id"].iloc[i]),
             "fut_latlon": (x["lat"].to_numpy(float)[ix[i, LD.OBS:]], x["lon"].to_numpy(float)[ix[i, LD.OBS:]])}
            for i in order]


def stage_c_land(build, osm_root):
    """Land of stage C for a build (projected, metres) and its projection: the cached geometry that the shore
    features and the on-land QC used (land polygons minus the Geofabrik water polygons)."""
    import shapely
    import stageC_shore as SC
    meta = json.loads((Path(BL.shore_dir_of(build)) / "stageC_meta.json").read_text(encoding="utf-8"))
    osm_dir = str(Path(osm_root) / meta["osm_date"])
    cache = Path(osm_dir) / f"prepared_{SC.cache_key(meta['core_bbox'], meta['config'], osm_dir)}.parquet"
    c = pd.read_parquet(cache)
    land = shapely.from_wkb(c.loc[c["kind"] == "land", "wkb"].iloc[0])
    b = meta["core_bbox"]
    return land, SC.make_transformer(0.5 * (b[1] + b[3]), 0.5 * (b[0] + b[2]))


def land_panel(land, tr, geo, half_m):
    """Polygons of the stage C land around a window, each as [exterior, *holes] in the loader frame (m)."""
    import shapely
    plat, plon, lat_first = geo
    dlat = np.degrees(half_m / LD.R_EARTH)
    dlon = np.degrees(half_m / (LD.R_EARTH * np.cos(np.radians(plat))))
    xs, ys = tr.transform(np.array([plon - dlon, plon + dlon, plon - dlon, plon + dlon]),
                          np.array([plat - dlat, plat - dlat, plat + dlat, plat + dlat]))
    g = shapely.clip_by_rect(land, min(xs), min(ys), max(xs), max(ys))
    inv = lambda c: np.column_stack(to_frame(*tr.transform(c[:, 0], c[:, 1], direction="INVERSE")[::-1],
                                             plat, plon, lat_first))
    out = []
    for poly in shapely.get_parts(g):
        if shapely.get_type_id(poly) != 3 or shapely.is_empty(poly):
            continue
        out.append([inv(shapely.get_coordinates(poly.exterior))] +
                   [inv(shapely.get_coordinates(r)) for r in poly.interiors])
    return out


def future_on_land(land, tr, lat, lon, tau_m=25.0):
    """Points of the ground truth deeper than tau_m inside the stage C land (0 after the shore QC of stage B)."""
    import shapely
    px, py = tr.transform(lon, lat)
    inside = shapely.contains_xy(land, px, py)
    if not inside.any():
        return 0
    return int((shapely.distance(shapely.points(px[inside], py[inside]), shapely.boundary(land)) > tau_m).sum())


def oriented(rings):
    """[exterior, *holes] with the exterior counter-clockwise and the holes clockwise: matplotlib fills with the
    non-zero winding rule, so a hole with the orientation of its exterior would be filled."""
    def area(r):
        return 0.5 * float(np.sum(r[:, 0] * np.roll(r[:, 1], -1) - np.roll(r[:, 0], -1) * r[:, 1]))
    return [r if (area(r) > 0) == (i == 0) else r[::-1] for i, r in enumerate(rings)]


OBS_TAIL = 3       # observed points that set the zoom (v0.6): a slowing vessel's long past would hide the predictions


def extent(panel, margin=0.15, min_half=500.0):
    """Square (centre, half-width in m) around the future, the predictions, the neighbours and the last OBS_TAIL
    observed points; the earlier past may leave the panel."""
    pts = np.concatenate([panel["obs"][-OBS_TAIL:], panel["fut"], *panel["pred"].values(),
                          panel["nbrs"].reshape(-1, 2) if len(panel["nbrs"]) else np.zeros((0, 2))])
    lo, hi = pts.min(0), pts.max(0)
    return (lo + hi) / 2, max((hi - lo).max() / 2 * (1 + margin), min_half)


# ---------------------------------------------------------------------------
def plot_examples(panels, path):
    """panels: list of dicts from predict_build (+ "land": rings in the frame, optional)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as MPath
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(2, 3, figsize=PF._size(PF.FULL_MM, 140), dpi=PF.DPI)
    for k, (ax, pn) in enumerate(zip(axes.ravel(), panels)):
        (cx, cy), h = extent(pn)
        for rings in pn.get("land") or []:                # holes (rivers, docks) stay water
            shape = MPath.make_compound_path(*(MPath(np.vstack([r, r[:1]]), closed=True)     # closed=True drops the last vertex
                                               for r in oriented(rings)))
            ax.add_patch(PathPatch(shape, facecolor="#d9d9d9", edgecolor="none", zorder=0, fill=True))
        for r, w in zip(pn["nbrs"], pn["a"] / max(pn["a"].max(initial=0), 1e-12)):
            ax.plot(*np.vstack([[0, 0], r]).T, color=PF.INK2, linewidth=0.5, alpha=0.25 + 0.6 * w, zorder=1)
        ax.plot(*pn["obs"].T, color=PF.INK, linewidth=1.0, marker="o", markersize=1.5, zorder=3)
        ax.plot(*np.vstack([pn["obs"][-1:], pn["fut"]]).T, color=PF.INK, linewidth=1.0, linestyle="--", zorder=3)
        for name, col, _ in reversed(ARMS):
            ax.plot(*np.vstack([[0, 0], pn["pred"][name]]).T, color=col, linewidth=1.1, zorder=4)
        ax.set_xlim(cx - h, cx + h)
        ax.set_ylim(cy - h, cy + h)
        ax.set_aspect("equal")
        ax.xaxis.set_major_formatter(lambda v, _: f"{v / 1000:g}".replace("-", "−"))
        ax.yaxis.set_major_formatter(lambda v, _: f"{v / 1000:g}".replace("-", "−"))
        ax.locator_params(nbins=4)
        if k >= 3:
            ax.set_xlabel("east (km)", color=PF.INK, fontsize=PF.FS)
        if k % 3 == 0:
            ax.set_ylabel("north (km)", color=PF.INK, fontsize=PF.FS)
        ax.tick_params(colors=PF.INK2, labelsize=PF.FS_SMALL)
        for sp in ax.spines.values():
            sp.set_color(PF.INK2)
            sp.set_linewidth(0.5)
        PF._panel(ax, k)
    handles = [Line2D([], [], color=PF.INK, marker="o", markersize=1.5, linewidth=1.0, label="observed"),
               Line2D([], [], color=PF.INK, linestyle="--", linewidth=1.0, label="ground truth"),
               Line2D([], [], color=PF.INK2, linewidth=0.5, label="retrieved neighbors")]
    handles += [Line2D([], [], color=c, linewidth=1.1, label=lab) for _, c, lab in ARMS]
    fig.legend(handles=handles, frameon=False, fontsize=PF.FS_SMALL, loc="upper center", ncol=6)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path)
    plt.close(fig)
    return fig


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agree_model", required=True, help="checkpoint of phase5_agree.py, seed 0 (as in the final)")
    ap.add_argument("--dataset_root", default="dataset")
    ap.add_argument("--final_dir", default="reports/phase5_final_paper")
    ap.add_argument("--osm_root", default="data/osm", help="folder of the OSM snapshots (stage C meta gives the date)")
    ap.add_argument("--out_dir", default="reports/paper/figures")
    a = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    fin = {b: Path(a.final_dir) / f"final_{b}_vessel_test" for b in CLEAN}
    sel = select({b: pd.read_parquet(f.with_suffix(".parquet")) for b, f in fin.items()})
    panels = {}
    for b, g in sel.groupby("build", sort=False):
        args = json.loads(fin[b].with_suffix(".json").read_text(encoding="utf-8"))["args"]
        for pn in predict_build(str(Path(a.dataset_root) / b), g, args, a.agree_model):
            panels[(b, pn["window_id"])] = pn
    ordered = [panels[(b, w)] for b, w in zip(sel["build"], sel["window_id"])]
    lands = {b: stage_c_land(str(Path(a.dataset_root) / b), a.osm_root) for b in dict.fromkeys(sel["build"])}
    for b, w, pn in zip(sel["build"], sel["window_id"], ordered):
        land, tr = lands[b]
        (cx, cy), h = extent(pn)
        pn["land"] = land_panel(land, tr, pn["geo"], 1.5 * (h + np.hypot(cx, cy)))
        deep = future_on_land(land, tr, *pn["fut_latlon"])
        print(f"  {b} {w}: {len(pn['land'])} land polygons, ground truth > 25 m on land: {deep}")
        if deep:
            raise AssertionError(f"{b} {w}: ground truth on land — the land is not in the right place")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sel.assign(panel=[f"({chr(97 + i)})" for i in range(len(sel))]).to_csv(out / "F5_examples.csv", index=False)
    np.savez(out / "F5_examples.npz", **{f"{i}_{k}": v for i, pn in enumerate(ordered)
                                         for k, v in (("obs", pn["obs"]), ("fut", pn["fut"]), ("nbrs", pn["nbrs"]),
                                                      ("a", pn["a"]), *((f"pred_{n}", pn["pred"][n]) for n, _, _ in ARMS))})
    plot_examples(ordered, out / "F5_examples.png")
    print(f"## F5_examples ({VERSION})\n{sel.to_string()}\n→ {out / 'F5_examples.png'}")
    return sel


if __name__ == "__main__":
    main()
