#!/usr/bin/env python3
"""
stageF_rel.py — μετά το stageF_memory.py (spec §12.27): για κάθε ζεύγος query–γείτονας του index.npz, η σχετική θέση
του γείτονα στο t0 στο πλαίσιο της πορείας του query και η διαφορά πορείας. Τα χρειάζεται η μεταφορά κατά μήκος της
διαδρομής (Frenet) του phase5_frenet.py. Το stageF_memory.py και τα αρχεία του δεν αλλάζουν.

Θέσεις και πορείες: phase5_ceiling.states, όπως στο stageF_memory.py (μνήμη = τα παράθυρα του bank από το
memory_build / manifest / split του stageF_meta.json· query = όλα τα παράθυρα του index, με το ref_lat της μνήμης).
Έλεγχος: η απόσταση και η Δπορεία που ξαναϋπολογίζονται ταυτίζονται με τα d, dc του index.npz.

Έξοδος <build>/<memory_dir>/rel.npz: window_id (όπως το index), rx, ry (n, k) m στο πλαίσιο του query (+x = πορεία,
+y = αριστερά): θέση γείτονα − θέση query στο t0· dth (n, k) rad: πορεία query − πορεία γείτονα, στο (−π, π]· 0 στα κενά.
Και rel_meta.json (έκδοση, έλεγχοι, commit).

    python stageF_rel.py dataset/socal_2025-03_b19c45d7
    python stageF_rel.py dataset/houston_2025-03_7bfeb419 --memory_dir stageF_from20250325_n7
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

VERSION = "stageF-rel-v0.1"
TOL_D, TOL_DC = 0.01, 1e-3        # m, degrees: recomputed d, dc against index.npz (float32)


def pair_rel(q_xy, q_th, m_xy, m_th):
    """Per pair: member − query position at t0 in the query's course frame (m, +y = left) and th_q − th_m in (−π, π]."""
    import phase3 as P3
    rel = P3.rot((np.asarray(m_xy, float) - np.asarray(q_xy, float))[:, None, :], np.asarray(q_th, float))[:, 0]
    dth = (np.asarray(q_th, float) - np.asarray(m_th, float) + np.pi) % (2 * np.pi) - np.pi
    return rel, np.where(dth == -np.pi, np.pi, dth)


def main(argv=None):
    import baselines as BL
    import loader as LD
    import phase5_ceiling as C
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("build_dir")
    ap.add_argument("--memory_dir", default="stageF")
    a = ap.parse_args(argv)
    t_start = time.time()
    build, out = a.build_dir, Path(a.build_dir) / a.memory_dir
    cfg = json.loads((out / "stageF_meta.json").read_text(encoding="utf-8"))["config"]
    bank, index = (dict(np.load(out / f)) for f in ("bank.npz", "index.npz"))
    mb = cfg["memory_build"]
    print(f"[stageF_rel] {build}/{a.memory_dir} | μνήμη: {mb} ({cfg['memory_manifest']}/{cfg['memory_split']})")
    x = LD.load_rows(build, BL.shore_dir_of(build))
    xm = BL.train_rows(mb, build, x)
    wt = C.split_windows(mb, cfg["memory_manifest"], cfg["memory_split"]).set_index("window_id")
    if not np.isin(bank["window_id"], wt.index.to_numpy()).all():
        raise AssertionError("το bank έχει παράθυρα εκτός του split μνήμης του stageF_meta.json")
    m = C.states(xm, wt.loc[bank["window_id"]].reset_index())
    sb = Path(build) / "stageB"
    t = LD._read_tab(sb / f"targets_{cfg['manifest']}.parquet")[["window_id"]]
    wq = t.merge(LD._read_tab(sb / "windows.parquet"), on="window_id", how="left", validate="one_to_one")
    wq = wq.sort_values("window_id").reset_index(drop=True)
    if not np.array_equal(wq["window_id"].to_numpy(), index["window_id"]):
        raise AssertionError("τα query δεν ταιριάζουν με το index.npz")
    q = C.states(x, wq, m["ref_lat"])
    nb = index["nb"]
    qi, slot = np.nonzero(nb >= 0)
    mj = nb[qi, slot]
    rel, dth = pair_rel(q["xy"][qi], q["th"][qi], m["xy"][mj], m["th"][mj])
    dc = np.degrees(np.abs(dth))
    chk = {"pairs": int(len(qi)),
           "max_abs_d": float(np.abs(np.linalg.norm(rel, axis=1) - index["d"][qi, slot]).max(initial=0)),
           "max_abs_dc": float(np.abs(dc - index["dc"][qi, slot]).max(initial=0))}
    if chk["max_abs_d"] > TOL_D or chk["max_abs_dc"] > TOL_DC:
        raise AssertionError(f"οι θέσεις δεν αναπαράγουν το index.npz: {chk}")
    rx, ry, dt = (np.zeros(nb.shape, np.float32) for _ in range(3))
    rx[qi, slot], ry[qi, slot], dt[qi, slot] = rel[:, 0], rel[:, 1], dth
    np.savez(out / "rel.npz", window_id=index["window_id"], rx=rx, ry=ry, dth=dt)
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        commit = None
    meta = {"version": VERSION, "memory_dir": a.memory_dir, "checks": chk, "commit": commit,
            "seconds": round(time.time() - t_start, 1),
            "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
                         "loader": LD.LOADER_VERSION, "phase5_ceiling": C.VERSION}}
    (out / "rel_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"  ζεύγη {chk['pairs']:,} | έλεγχος d {chk['max_abs_d']:.4f} m, Δπορεία {chk['max_abs_dc']:.5f}° | "
          f"{meta['seconds']:.0f} s → {out / 'rel.npz'}")
    return meta


if __name__ == "__main__":
    main()
