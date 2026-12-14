#!/usr/bin/env python3
"""
paper_houston.py — spec §12.30, experiment H: the same models trained on Houston instead of Southern California,
judged on the validation sets of the other regions. No stage script and no model script is changed.

  --make_manifest  <houston build>/stageB/targets_vessel_hsub.parquet and manifest_vessel_hsub.json: the vessel
                   manifest with its train split cut to whole vessels, taken in the order of sha1("hsub:<mmsi>") until
                   the train windows reach those of --size_from (the Southern California train split). The salt is not
                   the one of the early-stopping hash (baselines._hash01, "es:"), so about 10% of the subset still goes
                   to early stopping. The other train vessels get split "unused"; val and test are unchanged.
  --run            per target build: FDE at 10 min on the headline windows of its val split (manifest vessel) for CV,
                   M0 and Φ3 of Houston (phase3 checkpoints, field of the target), the memory model of Houston
                   (phase5_agree per-window files) and the coverage switch (phase5_final.add_switch). Optional
                   reference: the Southern California Φ3 and memory model on the same windows (--ref_final, --ref_agree).
                   seen_h = the vessel is in the Houston train subset.
  --judge          H1: switch − Φ3 (both Houston), unseen_h windows, paired per seed z < −3 and vessel CI upper < 0,
                   in ≥ 5 of the 7 regions; the Southern California switch on the same windows is descriptive.

    python paper_houston.py --make_manifest dataset/houston_2025-03_7bfeb419 --size_from dataset/socal_2025-03_b19c45d7
    python paper_houston.py --run dataset/nynj_2025-03_e1f297e0 --train_build dataset/houston_2025-03_7bfeb419 \
        --field_dir stageD_hab --m0 "<glob>" --final "<glob>" --agree "<glob of *_windows.parquet>"
    python paper_houston.py --judge "reports/paper_houston/hval_*.json"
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
import loader as LD
import phase5_ceiling as C
import phase5_final as F
import stageB_manifests as SB

VERSION = "paper-houston-v0.1"
SALT = "hsub"
MANIFEST = "vessel_hsub"
MIN_PASS = 5                      # of the 7 target regions (spec §12.30, H1)


def _commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        return None


def subset_train(t, n_target):
    """t: targets of the vessel manifest. Returns a copy whose train vessels beyond the first ones in hash order
    (enough to reach n_target train windows) are marked 'unused'."""
    t = t.copy()
    tr = t[t["split"] == "train"]
    per = tr.groupby("mmsi").size()
    vs = per.index.to_numpy()
    order = np.argsort(SB._hash01(vs, SALT), kind="stable")
    cum = np.cumsum(per.to_numpy()[order])
    n_keep = int(np.searchsorted(cum, n_target) + 1) if cum[-1] >= n_target else len(vs)
    keep = set(vs[order[:n_keep]].tolist())
    t.loc[(t["split"] == "train") & ~t["mmsi"].isin(keep), "split"] = "unused"
    return t


def make_manifest(build, size_from):
    sb, ref = Path(build) / "stageB", Path(size_from) / "stageB"
    t = LD._read_tab(sb / "targets_vessel.parquet")
    rt = LD._read_tab(ref / "targets_vessel.parquet")
    n_target = int((rt["split"] == "train").sum())
    s = subset_train(t, n_target)
    tr = s[s["split"] == "train"]
    es = BL._hash01(tr["mmsi"].unique()) < 0.1
    info = json.loads((sb / "manifest_vessel.json").read_text(encoding="utf-8"))
    info.update({"manifest": MANIFEST, "parent_manifest": "vessel", "commit": _commit(), "paper_houston": VERSION,
                 "subset_rule": f"train vessels in the order of sha1('{SALT}:mmsi') until ≥ train windows of {size_from}",
                 "subset": {"target_windows": n_target, "train_windows": int(len(tr)),
                            "train_vessels": int(tr["mmsi"].nunique()),
                            "unused_windows": int((s["split"] == "unused").sum()),
                            "unused_vessels": int(s.loc[s["split"] == "unused", "mmsi"].nunique()),
                            "early_stop_vessel_share": round(float(es.mean()), 4)}})
    s.to_parquet(sb / f"targets_{MANIFEST}.parquet", index=False)
    (sb / f"manifest_{MANIFEST}.json").write_text(json.dumps(info, indent=2, ensure_ascii=False, default=str),
                                                    encoding="utf-8")
    print(f"[paper_houston] {build}: {MANIFEST} | {info['subset']}")
    return info


def train_vessels(train_build):
    t = LD._read_tab(Path(train_build) / "stageB" / f"targets_{MANIFEST}.parquet")
    return set(t.loc[t["split"] == "train", "mmsi"].tolist())


def run(a):
    x = LD.load_rows(a.run, BL.shore_dir_of(a.run))
    ev = LD.load_split(a.run, "vessel", "val", headline_only=True, x=x)
    meta, ids = ev["meta"], ev["meta"]["window_id"].to_numpy()
    df = pd.DataFrame({"window_id": ids, "mmsi": meta["mmsi"].to_numpy()})
    for s in ("tier_cv", "scene_group", "vessel_cat", "nonoverlap"):
        df[s] = meta[s].to_numpy() if s in meta else "n/a"
    df["seen_h"] = df["mmsi"].isin(train_vessels(a.train_build)).astype(np.int8)
    df["fde_cv"] = BL.errors(BL.cv_predict(ev["pos"], last=meta["last_avail"].to_numpy(),
                                           age_s=meta["p_age_s"].to_numpy()), ev["fut"])[1]
    arms = [("m0", a.m0), ("final", a.final)] + ([("rfinal", a.ref_final)] if a.ref_final else [])
    for name, pat in arms:
        e, seeds = C.model_fde(pat, a.run, a.field_dir, ev)
        for j, s in enumerate(seeds):
            df[f"fde_{name}_s{s}"] = e[:, j]
    for pre, pat in (("", a.agree), ("r", a.ref_agree)):
        if not pat:
            continue
        for s, (e, nb, g) in F.agree_fde(pat, ids).items():
            df[f"fde_{pre}agree_s{s}"], df[f"n_nb_{pre}s{s}"], df[f"g_{pre}s{s}"] = e, nb, g
    seeds = sorted(set.intersection(*(set(F.seeds_of(df, k)) for k in ("m0", "final", "agree"))))
    if len(seeds) < 3:
        sys.exit(f"κοινά seeds {seeds}: χρειάζονται ≥ 3")
    df = F.add_switch(df, seeds)
    if a.ref_agree and a.ref_final:
        for s in seeds:
            df[f"fde_rswitch_s{s}"] = np.where(df[f"n_nb_rs{s}"] > 0, df[f"fde_ragree_s{s}"], df[f"fde_rfinal_s{s}"])
    tag = f"hval_{Path(a.run).name}"
    res = {"tag": tag, "version": VERSION, "args": vars(a), "seeds": seeds, "n": int(len(df)),
           "n_unseen_h": int((df["seen_h"] == 0).sum()), "commit": _commit(),
           "versions": {"loader": LD.LOADER_VERSION, "phase5_final": F.VERSION, "phase5_ceiling": C.VERSION,
                        "python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__}}
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / f"{tag}.parquet", index=False)
    (out / f"{tag}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"[paper_houston] {tag}: n={len(df):,} (εκτός Houston {res['n_unseen_h']:,}), seeds {seeds}, "
          f"κάλυψη {float((df['covered'] == 'yes').mean()):.1%} → {out / (tag + '.json')}")
    return res


def judge_df(df):
    seeds = sorted(set.intersection(*(set(F.seeds_of(df, k)) for k in ("final", "switch"))))
    d = df[df["seen_h"] == 0]
    mean = lambda arm: round(float(d[[f"fde_{arm}_s{s}" for s in seeds]].to_numpy().mean()), 2)  # noqa: E731
    r = {"n": int(len(d)), "seeds": seeds, "fde": {"cv": round(float(d["fde_cv"].mean()), 2)},
         "H1": F.compare(d, "switch", "final", seeds)}
    for arm in ("m0", "final", "agree", "switch", "rswitch"):
        if F.seeds_of(d, arm):
            r["fde"][arm] = mean(arm)
    if F.seeds_of(d, "rswitch"):
        r["houston_minus_socal_switch"] = F.compare(d, "switch", "rswitch", seeds)
    return r


def judge(pattern):
    out = {}
    for f in sorted(glob.glob(pattern)):
        p = Path(f)
        df = pd.read_parquet(p.with_suffix(".parquet"))
        r = out[p.stem.removeprefix("hval_")] = judge_df(df)
        h = r["H1"]
        print(f"  {p.stem}: n {r['n']:,} | FDE {r['fde']} | διακόπτης − Φ3 {h['mean']:+} ± {h['se']} (z {h['z']}, "
              f"CI {h['vessel_boot_ci95']}) → {'ΠΕΡΝΑ' if h['pass'] else 'ΔΕΝ ΠΕΡΝΑ'}")
    n_pass = sum(r["H1"]["pass"] for r in out.values())
    verdict = {"regions": len(out), "passed": n_pass, "pass": bool(n_pass >= MIN_PASS)}
    print(f"[paper_houston] H1: {n_pass}/{len(out)} περιοχές (απαιτούνται ≥ {MIN_PASS}) → "
          f"{'ΠΕΡΝΑ' if verdict['pass'] else 'ΔΕΝ ΠΕΡΝΑ'}")
    return {"regions": out, "verdict": verdict}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--make_manifest", default=None, help="build του Houston")
    ap.add_argument("--size_from", default=None, help="build με το μέγεθος-στόχο του train (Southern California)")
    ap.add_argument("--run", default=None, help="build-στόχος (val του manifest vessel)")
    ap.add_argument("--train_build", default=None, help="build του Houston (πλοία του train του vessel_hsub)")
    ap.add_argument("--field_dir", default="stageD_hab")
    ap.add_argument("--m0", default=None)
    ap.add_argument("--final", default=None)
    ap.add_argument("--agree", default=None)
    ap.add_argument("--ref_final", default=None)
    ap.add_argument("--ref_agree", default=None)
    ap.add_argument("--judge", default=None)
    ap.add_argument("--out_dir", default="reports/paper_houston")
    a = ap.parse_args(argv)
    if a.make_manifest:
        return make_manifest(a.make_manifest, a.size_from)
    if a.judge:
        return judge(a.judge)
    if a.run:
        return run(a)
    ap.print_help()


if __name__ == "__main__":
    main()
