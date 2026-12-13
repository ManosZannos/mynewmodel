#!/usr/bin/env python3
"""
diag_transplant.py — πώς μεταφέρεται το μέλλον ενός γείτονα της μνήμης στο πλοίο μας (spec §12.26), μόνο val, CPU,
χωρίς εκπαίδευση.

Τελικό σημείο κάθε γείτονα στο πλαίσιο της πορείας του query (+x = πορεία, +y = αριστερά, αρχή = θέση στο t0):
  L  σημερινό (stageF / agree / knn_mean): η μετατόπιση του γείτονα στο δικό του πλαίσιο, διαμήκης × λόγο ταχύτητας
     query / μνήμης, τοποθετημένη στην πορεία του query. Η σχετική θέση (έως 250 m) και η Δπορεία (έως 22.5°) χάνονται.
  G  γεωγραφικό: το μέλλον του γείτονα στραμμένο κατά τη Δπορεία και μετατοπισμένο κατά τη σχετική του θέση στο t0.
  F  κατά μήκος της διαδρομής (Frenet): η τροχιά του γείτονα (παρελθόν, t0, μέλλον) ως καμπύλη στο πλαίσιο του query·
     το query προβάλλεται πάνω της (s0, πλευρική απόσταση d0 = πρόσημο × απόσταση από την καμπύλη, v0.2), προχωρά λόγο × μήκος που διένυσε ο γείτονας μετά το
     t0 του, και κρατά το d0 κάθετα στην καμπύλη. Πέρα από το τέλος: ευθεία στη διεύθυνση του τελευταίου τμήματος.
Ανά παράθυρο και τρόπο: FDE του μέσου και του γεωμετρικού διάμεσου (ίσα βάρη), καλύτερος γείτονας, διασπορά, κλάδοι
(άπληστη ομαδοποίηση, BRANCH_M του diag_errors), oracle κλάδου, μεγαλύτερος κλάδος. Έλεγχοι: d και Δπορεία
ξαναϋπολογισμένα = index.npz· body της μνήμης = bank.npz· L μέσος / καλύτερος = fde_knn_mean / fde_knn_best.

Είσοδοι: όπως το diag_errors (ceiling, agree windows, dataset/<B>/stageF), και οι θέσεις / πορείες της μνήμης
(train της ίδιας περιοχής, C.states όπως το stageF_memory).

    python diag_transplant.py            # → reports/diag/diag_transplant.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

VERSION = "diag-transplant-v0.2"   # v0.2: d0 = sign × distance to the path (v0.1: projection on the normal of the chosen segment, ambiguous when the query is closest to a vertex)
VARIANTS = ("L", "G", "F")
CHUNK = 200_000           # query-member pairs per block


def member_paths(past, past_ok, body):
    """(P, OBS + 1 + PRED, 2) polyline in the member frame: the past (a missing point takes the next available one,
    the t0 origin last), the t0 origin, the future."""
    pts, nxt = np.array(past, float), np.zeros((len(past), 2))
    for t in range(past_ok.shape[1] - 1, -1, -1):
        pts[:, t] = np.where(past_ok[:, t, None], pts[:, t], nxt)
        nxt = pts[:, t]
    return np.concatenate([pts, np.zeros((len(past), 1, 2)), np.asarray(body, float)], axis=1)


def transplant(body, past, past_ok, ratio, dth, off):
    """Endpoints (P, 2) in the query frame under L, G, F for P query-member pairs. body (P, PRED, 2), past (P, OBS, 2),
    past_ok (P, OBS): member frame; ratio (P,) query / member speed; dth (P,) th_query − th_member (rad); off (P, 2):
    member t0 position − query t0 position, in the query frame. Returns ({name: (P, 2)}, share of pairs where F fell
    back to L: a path without any segment longer than 1 µm)."""
    import phase3 as P3
    ratio = np.asarray(ratio, float)
    L = np.asarray(body, float)[:, -1] * np.c_[ratio, np.ones_like(ratio)]
    Q = P3.rot(member_paths(past, past_ok, body), dth) + np.asarray(off, float)[:, None]   # rot by −dth: member → query
    seg = Q[:, 1:] - Q[:, :-1]
    ln = np.linalg.norm(seg, axis=-1)
    good = ln > 1e-6
    u = np.where(good[..., None], seg / np.maximum(ln, 1e-12)[..., None], 0.0)
    t = np.clip((-Q[:, :-1] * u).sum(-1), 0.0, ln)                  # projection of the query (origin) on each segment
    cp = Q[:, :-1] + t[..., None] * u
    k = np.where(good, np.linalg.norm(cp, axis=-1), np.inf).argmin(1)
    r = np.arange(len(Q))
    cs = np.concatenate([np.zeros((len(Q), 1)), np.cumsum(ln, 1)], 1)
    o = past_ok.shape[1]                                             # vertex of the member's t0 position
    s = cs[r, k] + t[r, k] + ratio * (cs[:, -1] - cs[:, o])
    j = np.minimum((cs[:, :-1] <= s[:, None]).sum(1) - 1, seg.shape[1] - 1)
    n_proj = np.c_[-u[r, k, 1], u[r, k, 0]]
    d0 = np.sign(-(cp[r, k] * n_proj).sum(1)) * np.linalg.norm(cp[r, k], axis=1)   # + = query left of the path;
    # v0.2: the distance, not its projection on the chosen segment's normal (two segments tie at a vertex)
    n_tgt = np.where(good[r, j][:, None], np.c_[-u[r, j, 1], u[r, j, 0]], n_proj)
    F = Q[r, j] + (s - cs[r, j])[:, None] * u[r, j] + d0[:, None] * n_tgt
    bad = ~good.any(1)
    F[bad] = L[bad]
    return {"L": L, "G": Q[:, -1], "F": F}, float(bad.mean()) if len(bad) else 0.0


def window_stats(e, truth):
    """One window: neighbour endpoints e (m, 2), true endpoint (2,). FDE of the mean and of the equal-weight geometric
    median, best neighbour, dispersion, branches (greedy, BRANCH_M), branch oracle, largest branch."""
    import diag_errors as DE
    D = np.hypot(*(e[:, None, :] - e[None, :, :]).transpose(2, 0, 1))
    centres, lab = [], np.empty(len(e), int)
    for k in range(len(e)):
        near = np.flatnonzero(D[k, centres] <= DE.BRANCH_M) if centres else np.empty(0, int)
        if near.size:
            lab[k] = near[0]
        else:
            lab[k] = len(centres)
            centres.append(k)
    means = np.stack([e[lab == c].mean(0) for c in range(len(centres))])
    dist = np.linalg.norm(means - truth, axis=1)
    mu = e.mean(0)
    return {"mean": float(np.linalg.norm(mu - truth)), "median": float(np.linalg.norm(DE.wmedian(e, np.ones(len(e))) - truth)),
            "best": float(np.linalg.norm(e - truth, axis=1).min()), "disp": float(np.linalg.norm(e - mu, axis=1).mean()),
            "branches": len(centres), "oracle_branch": float(dist.min()),
            "largest": float(dist[np.argsort(-np.bincount(lab), kind="stable")[0]])}


def region(build, df, manifest):
    """Per covered val headline window of df (diag_errors.load_region order), the window_stats of L, G, F, and the
    consistency checks."""
    import baselines as BL
    import loader as LD
    import phase3 as P3
    import phase5_ceiling as C
    bank, index = (dict(np.load(Path(build) / "stageF" / f)) for f in ("bank.npz", "index.npz"))
    x = LD.load_rows(build, BL.shore_dir_of(build))
    wt = C.split_windows(build, manifest, "train").set_index("window_id")
    if not np.isin(bank["window_id"], wt.index.to_numpy()).all():
        raise AssertionError(f"{build}: η μνήμη δεν είναι όλη στο train του manifest")
    m = C.states(x, wt.loc[bank["window_id"]].reset_index())
    wq = C.split_windows(build, manifest, "val")
    wq = wq[wq["headline"] == 1].reset_index(drop=True)
    ids = df["window_id"].to_numpy()
    if not np.array_equal(wq["window_id"].to_numpy(), ids):
        raise AssertionError(f"{build}: τα val παράθυρα δεν ευθυγραμμίζονται με το ceiling")
    q = C.states(x, wq, m["ref_lat"])
    r = np.searchsorted(index["window_id"], ids)
    nb = index["nb"][r]
    qi, slot = np.nonzero(nb >= 0)
    mj = nb[qi, slot]
    rel = m["xy"][mj] - q["xy"][qi]
    dc = np.degrees(np.abs((m["th"][mj] - q["th"][qi] + np.pi) % (2 * np.pi) - np.pi))
    chk = {"covered_mismatch_vs_agree": int(((nb[:, 0] >= 0) != (df["covered"] == "yes").to_numpy()).sum()),
           "max_abs_d": round(float(np.abs(np.linalg.norm(rel, axis=1) - index["d"][r][qi, slot]).max()), 3),
           "max_abs_dc": round(float(np.abs(dc - index["dc"][r][qi, slot]).max()), 4),
           "max_abs_bank_body": round(float(np.abs(m["body"] - bank["body"]).max()), 3)}
    ends, fb = {v: np.empty((len(qi), 2)) for v in VARIANTS}, []
    for a in range(0, len(qi), CHUNK):
        sl = slice(a, a + CHUNK)
        i, j = qi[sl], mj[sl]
        e, f = transplant(bank["body"][j], bank["past"][j], bank["past_ok"][j],
                          index["speed"][r][i] / bank["speed"][j], q["th"][i] - m["th"][j],
                          P3.rot(rel[sl][:, None, :], q["th"][i])[:, 0])
        for v in VARIANTS:
            ends[v][sl] = e[v]
        fb.append(f * len(i))
    chk["share_F_fallback"] = round(float(sum(fb) / max(len(qi), 1)), 6)
    truth = q["body"][:, -1]
    start = np.r_[0, np.flatnonzero(np.diff(qi)) + 1]
    rows = []
    for s0, s1 in zip(start, np.r_[start[1:], len(qi)]):
        w = qi[s0]
        rows.append({"row": w, **{f"{v}_{k}": val for v in VARIANTS for k, val in window_stats(ends[v][s0:s1], truth[w]).items()}})
    st = pd.DataFrame(rows).set_index("row")
    cov = df.iloc[st.index.to_numpy()]
    chk["max_abs_L_mean_vs_knn_mean"] = round(float(np.abs(st["L_mean"].to_numpy() - cov["fde_knn_mean"].to_numpy()).max()), 3)
    chk["max_abs_L_best_vs_knn_best"] = round(float(np.abs(st["L_best"].to_numpy() - cov["fde_knn_best"].to_numpy()).max()), 3)
    st["mmsi"], st["fde_switch"] = cov["mmsi"].to_numpy(), cov["fde_switch"].to_numpy()
    return st.reset_index(drop=True), chk


def summary(st):
    """Covered windows, all and those with >= 3 L-branches: per variant the means, and F − L, G − L (median, mean,
    best) and F median − switch with a 95% vessel-bootstrap interval."""
    import phase5_ceiling as C
    out = {}
    for name, m in (("all", np.ones(len(st), bool)), ("L3+", (st["L_branches"] >= 3).to_numpy())):
        d = st[m]
        g = d["mmsi"].to_numpy()
        r = {"n": int(len(d)), "switch": round(float(d["fde_switch"].mean()), 1)}
        for v in VARIANTS:
            r[v] = {k: round(float(d[f"{v}_{k}"].mean()), 1) for k in ("mean", "median", "best", "disp", "oracle_branch", "largest")}
            r[v]["share_3plus"] = round(float((d[f"{v}_branches"] >= 3).mean()), 4)
        for v in ("F", "G"):
            for k in ("median", "mean", "best"):
                diff = (d[f"{v}_{k}"] - d[f"L_{k}"]).to_numpy()
                lo, hi = C.boot_ci(diff, g)
                r[f"{v}_minus_L_{k}"] = [round(float(diff.mean()), 1), round(lo, 1), round(hi, 1)]
        diff = (d["F_median"] - d["fde_switch"]).to_numpy()
        lo, hi = C.boot_ci(diff, g)
        r["F_median_minus_switch"] = [round(float(diff.mean()), 1), round(lo, 1), round(hi, 1)]
        out[name] = r
    return out


def run(a):
    import diag_errors as DE
    out = {"version": VERSION, "branch_m": DE.BRANCH_M, "regions": {}}
    for b in DE.REGIONS:
        df, _ = DE.load_region(b, a.ceil_dir, a.agree_dir)
        st, chk = region(str(Path(a.dataset_root) / b), df, a.manifest)
        r = {"checks": chk, **summary(st)}
        out["regions"][b] = r
        print(f"\n=== {b} (val, καλυμμένα n={r['all']['n']:,}) έλεγχοι {chk}")
        for k in ("all", "L3+"):
            x = r[k]
            print(f"  {k} (n={x['n']:,}, διακόπτης {x['switch']}): " + " | ".join(
                f"{v}: μέσος {x[v]['mean']} διάμεσος {x[v]['median']} καλύτερος {x[v]['best']} διασπορά {x[v]['disp']} "
                f"≥3 κλάδοι {x[v]['share_3plus']:.0%} oracle κλάδου {x[v]['oracle_branch']} μεγαλύτερος {x[v]['largest']}"
                for v in VARIANTS))
            print("    " + " | ".join(f"{v}−L {k2} {x[f'{v}_minus_L_{k2}']}" for v in ("F", "G") for k2 in ("median", "mean", "best"))
                  + f" | F διάμεσος − διακόπτης {x['F_median_minus_switch']}")
    k = sum(r["all"]["F_minus_L_median"][2] < 0 for r in out["regions"].values())
    out["verdict"] = {"F_regions": k, "F_passes": k >= 3}
    print(f"=== κανόνας (spec §12.26): F διάμεσος − L διάμεσος, άνω όριο < 0, σε {k}/4 → {'ΠΕΡΝΑ' if k >= 3 else 'όχι'}")
    try:
        out["commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        out["commit"] = None
    out["versions"] = {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__}
    out["args"] = vars(a)
    dst = Path(a.out_dir)
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "diag_transplant.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"\n[diag_transplant] → {dst / 'diag_transplant.json'}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset_root", default="dataset")
    ap.add_argument("--ceil_dir", default="reports/phase5")
    ap.add_argument("--agree_dir", default="reports/phase5_agree")
    ap.add_argument("--out_dir", default="reports/diag")
    ap.add_argument("--manifest", default="vessel")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
