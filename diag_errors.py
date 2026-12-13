#!/usr/bin/env python3
"""
diag_errors.py — πού χάνει το τελικό μοντέλο (διακόπτης κάλυψης, spec §12.18), μόνο val, χωρίς νέο run (spec §12.23).

  A  προϋπολογισμός σφάλματος: ανά κελί (καλυμμένα/ακάλυπτα × tier_cv, και ανά scene_group, vessel_cat) μερίδιο
     παραθύρων, μερίδιο της συνολικής μάζας FDE του διακόπτη, μέσο FDE διακόπτη / CV / τελικού Φ3
  Γ  καλυμμένα: διακόπτης (= agree) έναντι oracle (knn_best: ο καλύτερος γείτονας) ανά διασπορά των γειτόνων και ανά
     αριθμό κλάδων. Τελικά σημεία των γειτόνων από το stageF (body στο πλαίσιο της πορείας, διαμήκης × λόγο ταχύτητας
     query / μνήμης, όπως το knn_mean)· διασπορά = μέση απόσταση από το κέντρο τους· εγκάρσια / διαμήκης = τυπική
     απόκλιση κάθε συνιστώσας· κλάδοι = άπληστη ομαδοποίηση των τελικών σημείων με ακτίνα BRANCH_M (σταθερή)
     v0.2, oracle κλάδου: κάθε κλάδος προβλέπει το μέσο τελικό σημείο των μελών του· κρατιέται ο κλάδος πιο κοντά στο
     πραγματικό τελικό σημείο (πλαίσιο της πορείας, από το C.states όπως το stageF). Δίκαιο όριο ενός επιλογέα κλάδου:
     επιλογή ανάμεσα σε 1–4 δρόμους, όχι στον καλύτερο από έως 16 γείτονες. Έλεγχοι: ο καλύτερος γείτονας ξαναϋπολογισμένος
     = fde_knn_best· με 1 κλάδο το oracle κλάδου = fde_knn_mean
     v0.3: κατανομή του πλήθους κλάδων (1, 2, 3, 4, 5–8, 9–16)· oracle των 3 μεγαλύτερων κλάδων· επιλογέας χωρίς oracle
     «μεγαλύτερος κλάδος» (ισοπαλία: ο κλάδος που εμφανίστηκε πρώτος, δηλαδή του καλύτερα βαθμολογημένου γείτονα)
     v0.4 (spec §12.23 βήμα 1δ): επιλογείς κλάδου χωρίς oracle, Π (παρελθόν), Ω (ώρα της μέρας), Τ (τύπος πλοίου),
     με ποσοστό επιτυχίας, FDE και διαφορές από τον μεγαλύτερο κλάδο και τον διακόπτη (vessel bootstrap)
     v0.5 (spec §12.25 βήμα 1): εκ των υστέρων ανά κλάδο p(b) ∝ Σ_{j∈b} w_j για Π, Ω, Τ (περιέχει το μέγεθος του
     κλάδου· το argmin του v0.4 προτιμούσε κλάδους ενός μέλους): Δlog-loss του κλάδου του oracle έναντι n_b / N, και
     FDE του γεωμετρικού διάμεσου με βάρη w_j έναντι ίσων βαρών και έναντι του διακόπτη. Μόνο πληροφορία που υπάρχει
     και στο πρωτόκολλο του EnvShip (ιστορικό 10 λεπτών, ώρα, τύπος)

Είσοδοι ανά περιοχή (μόνο val, κύρια μετρική): reports/phase5/ceiling_<B>_vessel_val_gap24h.parquet (CV, τελικό Φ3
ανά seed, knn_mean, knn_best, στρώματα), reports/phase5_agree/m5a_<S>_<B>_vessel_val_s?_windows.parquet (agree,
g, n_nb), dataset/<B>/stageF (index.npz, bank.npz), dataset/<B> (γραμμές και παράθυρα val, για το πραγματικό μέλλον). Έλεγχος: το μέσο FDE του διακόπτη ταυτίζεται με το judge_switch.json.

    python diag_errors.py            # → reports/diag/diag_errors.json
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

VERSION = "diag-errors-v0.5"   # v0.5: branch posteriors (kernel sum over members) for past / time / type; v0.4: branch selectors past / time / type; v0.3: largest-branch selector, top-3 oracle, branch-count bins; v0.2: branch oracle; v0.1.1: stageF arrays read once
S = "socal_2025-03_b19c45d7"
REGIONS = (S, "houston_2025-03_7bfeb419", "nynj_2025-03_e1f297e0", "miss_2025-03_84fad9f6")
BRANCH_M = 300.0          # endpoints closer than this to a branch centre belong to it (fixed before any result)
STRATA = ("tier_cv", "scene_group", "vessel_cat")
SELECTORS = ("largest", "past", "time", "type")
POSTERIORS = ("past", "time", "type")
WEISZFELD_ITERS = 50


def load_region(b, ceil_dir, agree_dir):
    """Val headline windows of build b: strata, CV, Φ3 / agree / switch (mean over common seeds), g, knn_mean, oracle."""
    c = pd.read_parquet(Path(ceil_dir) / f"ceiling_{b}_vessel_val_gap24h.parquet")
    ag = {}
    for p in sorted(glob.glob(f"{agree_dir}/m5a_{S}_{b}_vessel_val_s?_windows.parquet")):
        w = pd.read_parquet(p)
        ag[int(p.rsplit("_s", 1)[1][0])] = w[w["headline"] == 1].set_index("window_id")
    seeds = sorted(s for s in ag if f"fde_final_s{s}" in c)
    if len(seeds) < 3:
        raise AssertionError(f"{b}: κοινά seeds {seeds}")
    ids = c["window_id"].to_numpy()
    for s in seeds:
        if not np.isin(ids, ag[s].index.to_numpy()).all():
            raise AssertionError(f"{b}: το agree s{s} δεν έχει όλα τα παράθυρα")
    df = c[["window_id", "mmsi", *STRATA, "fde_cv", "fde_knn_mean", "fde_knn_best"]].copy()
    nb = ag[seeds[0]].loc[ids, "n_nb"].to_numpy()
    df["covered"] = np.where(nb > 0, "yes", "no")
    A = np.stack([ag[s].loc[ids, "fde"].to_numpy() for s in seeds], 1)
    F = c[[f"fde_final_s{s}" for s in seeds]].to_numpy()
    df["fde_agree"], df["fde_final"] = A.mean(1), F.mean(1)
    df["fde_switch"] = np.where(nb[:, None] > 0, A, F).mean(1)
    df["g"] = np.stack([ag[s].loc[ids, "g"].to_numpy() for s in seeds], 1).mean(1)
    return df, seeds


def query_ends(build, manifest, window_ids, with_past=False):
    """True endpoint (m) of the val headline windows in the query's course frame, relative to its t0 position (the
    frame of the stageF bank body), aligned with window_ids; with_past: also (past, past_ok) in the same frame."""
    import baselines as BL
    import loader as LD
    import phase5_ceiling as C
    wq = C.split_windows(build, manifest, "val")
    wq = wq[wq["headline"] == 1].reset_index(drop=True)
    if not np.array_equal(wq["window_id"].to_numpy(), window_ids):
        raise AssertionError(f"{build}: τα val παράθυρα δεν ευθυγραμμίζονται με το ceiling")
    q = C.states(LD.load_rows(build, BL.shore_dir_of(build)), wq)
    return (q["body"][:, -1, :], q["past"], q["past_ok"]) if with_past else q["body"][:, -1, :]


def kernel_w(d):
    """Member weights exp(−½ (d / h)²), h = median of the finite d; a member without d gets the mean weight of the
    others. None (= equal weights) with < 2 finite d or h = 0."""
    f = np.isfinite(d)
    if f.sum() < 2:
        return None
    h = np.median(d[f])
    if not h > 0:
        return None
    w = np.exp(-0.5 * (d / h) ** 2)
    w[~f] = w[f].mean()
    return w


def wmedian(e, w, iters=WEISZFELD_ITERS):
    """Weighted geometric median of points e (m, 2), Weiszfeld from the weighted mean."""
    y = (w[:, None] * e).sum(0) / w.sum()
    for _ in range(iters):
        u = w / np.maximum(np.linalg.norm(e - y, axis=1), 1e-6)
        y = (u[:, None] * e).sum(0) / u.sum()
    return y


def memory_cat(build, bank_window_id):
    """vessel_cat of the memory windows (stageB windows of the memory build), aligned with the bank."""
    import loader as LD
    w = LD._read_tab(Path(build) / "stageB" / "windows.parquet")[["window_id", "vessel_cat"]].set_index("window_id")
    return w.loc[bank_window_id, "vessel_cat"].astype(str).to_numpy()


def spread(index, bank, window_ids, truth=None, q_past=None, q_ok=None, q_cat=None, m_cat=None, pred=None):
    """Per window: neighbour endpoints (course frame, along-track × speed ratio) → dispersion (m, mean distance from
    their centre), cross / along-track SD (m), number of branches (greedy, radius BRANCH_M; a point joins the first
    centre within the radius); NaN / 0 without neighbours. With truth (n, 2): FDE of the best neighbour (oracle_nb)
    and of the best branch mean (oracle_branch), the best of the 3 largest branches (oracle_top3) and of the largest
    branch, chosen without the truth (largest_branch); size ties go to the branch that appeared first.
    Selectors without the truth (spec §12.23 step 1d), each giving the FDE of its branch (sel_<name>) and whether it is
    the oracle branch (hit_<name>): largest; past (q_past, q_ok: smallest mean distance between the query's past and the
    members' past, memory along-track × speed ratio, common available steps); time (pred: index t0 vs bank t_end −
    pred, smallest mean circular time-of-day gap); type (q_cat, m_cat: largest share of members of the query's
    vessel_cat, ties → larger, then earlier). A selector without its inputs, or without a finite score, is NaN.
    v0.5 posteriors: wmed_prior = FDE of the equal-weight geometric median of the endpoints; per x in POSTERIORS,
    member weights w (kernel_w on the past / time distance; type: (s_b + 1) / (n_b + 2), Laplace; None → equal
    weights): has_x (weights used), dll_x = −log p(oracle branch) + log(n_b / N), wmed_x = FDE of the weighted median."""
    # each array read once: an NpzFile decompresses the whole array on every key access (v0.1 did that per window)
    wid = index["window_id"]
    r = np.searchsorted(wid, window_ids)
    if not np.array_equal(wid[np.minimum(r, len(wid) - 1)], window_ids):
        raise AssertionError("το stageF δεν έχει όλα τα παράθυρα")
    nb, qs = index["nb"][r], index["speed"][r]
    end, ms = bank["body"][:, -1, :].astype(float), bank["speed"].astype(float)
    n = len(window_ids)
    out = {k: np.full(n, np.nan) for k in ("disp", "sd_cross", "sd_along")}
    out["branches"] = np.zeros(n, int)
    near0 = np.empty(0, int)
    if truth is not None:
        for k in ("oracle_nb", "oracle_branch", "oracle_top3", "largest_branch", "wmed_prior",
                  *(f"{p}_{x}" for p in ("sel", "hit") for x in SELECTORS),
                  *(f"{p}_{x}" for p in ("has", "dll", "wmed") for x in POSTERIORS)):
            out[k] = np.full(n, np.nan)
        mpast, mok = (bank["past"], bank["past_ok"]) if q_past is not None else (None, None)
        qt0 = index["t0"][r] if pred is not None else None
        mt0 = bank["t_end"] - pred if pred is not None else None
    for i in np.flatnonzero((nb >= 0).any(1)):
        j = nb[i][nb[i] >= 0]
        e = end[j].copy()
        e[:, 0] *= qs[i] / ms[j]
        out["disp"][i] = np.linalg.norm(e - e.mean(0), axis=1).mean()
        out["sd_along"][i], out["sd_cross"][i] = e.std(0)
        D = np.hypot(*(e[:, None, :] - e[None, :, :]).transpose(2, 0, 1))
        centres, lab = [], np.empty(len(e), int)
        for k in range(len(e)):
            near = np.flatnonzero(D[k, centres] <= BRANCH_M) if centres else near0
            if near.size:
                lab[k] = near[0]
            else:
                lab[k] = len(centres)
                centres.append(k)
        out["branches"][i] = len(centres)
        if truth is not None:
            out["oracle_nb"][i] = np.linalg.norm(e - truth[i], axis=1).min()
            means = np.stack([e[lab == c].mean(0) for c in range(len(centres))])
            dist = np.linalg.norm(means - truth[i], axis=1)
            order = np.argsort(-np.bincount(lab), kind="stable")
            out["oracle_branch"][i], out["oracle_top3"][i] = dist.min(), dist[order[:3]].min()
            out["largest_branch"][i] = dist[order[0]]
            nbr, ob = len(centres), int(np.argmin(dist))
            pick = {"largest": int(order[0])}
            if q_past is not None:
                mp = mpast[j].astype(float)
                mp[..., 0] *= (qs[i] / ms[j])[:, None]
                ok = mok[j] & q_ok[i][None, :]
                dd = np.linalg.norm(mp - q_past[i][None], axis=-1)
                with np.errstate(invalid="ignore"):
                    dm = np.where(ok.sum(1) > 0, (dd * ok).sum(1) / ok.sum(1), np.nan)
                sc = np.array([np.nanmean(dm[lab == c]) if np.isfinite(dm[lab == c]).any() else np.nan for c in range(nbr)])
                if np.isfinite(sc).any():
                    pick["past"] = int(np.nanargmin(sc))
            if pred is not None:
                h = np.abs((qt0[i] - mt0[j]) % 1440)
                h = np.minimum(h, 1440 - h)
                pick["time"] = int(np.argmin([h[lab == c].mean() for c in range(nbr)]))
            if q_cat is not None:
                same = (m_cat[j] == q_cat[i]).astype(float)
                share = np.array([same[lab == c].mean() for c in range(nbr)])
                pick["type"] = int(np.lexsort((np.arange(nbr), -np.bincount(lab), -share))[0])
            for name, c in pick.items():
                out[f"sel_{name}"][i], out[f"hit_{name}"][i] = dist[c], float(c == ob)
            nbc = np.bincount(lab)
            out["wmed_prior"][i] = np.linalg.norm(wmedian(e, np.ones(len(e))) - truth[i])
            ws = {"past": kernel_w(dm) if q_past is not None else None,
                  "time": kernel_w(h) if pred is not None else None,
                  "type": (np.bincount(lab, weights=same)[lab] + 1) / (nbc[lab] + 2) if q_cat is not None else None}
            for name, w in ws.items():
                if w is None:
                    out[f"has_{name}"][i], out[f"dll_{name}"][i], out[f"wmed_{name}"][i] = 0.0, 0.0, out["wmed_prior"][i]
                    continue
                pb = np.bincount(lab, weights=w, minlength=nbr) / w.sum()
                out[f"has_{name}"][i] = 1.0
                out[f"dll_{name}"][i] = -np.log(max(pb[ob], 1e-12)) + np.log(nbc[ob] / len(e))
                out[f"wmed_{name}"][i] = np.linalg.norm(wmedian(e, w) - truth[i])
    return out


def budget(df, by):
    """Share of windows and of the switch's total FDE mass per value of `by`, with mean FDEs."""
    tot = df["fde_switch"].sum()
    rows = []
    for v, g in df.groupby(by, sort=True):
        rows.append({"cell": v if isinstance(v, str) else " × ".join(map(str, v)), "n": int(len(g)),
                     "share_windows": round(len(g) / len(df), 4), "share_error": round(float(g["fde_switch"].sum() / tot), 4),
                     "switch": round(float(g["fde_switch"].mean()), 1), "cv": round(float(g["fde_cv"].mean()), 1),
                     "final": round(float(g["fde_final"].mean()), 1)})
    return rows


def gap_table(df, col, bins=None, labels=None):
    """Covered windows grouped by `col` (quantile bins if bins is None and labels is None): switch, knn_mean, oracle,
    switch − oracle, share of the total switch − oracle mass, mean g."""
    d = df[df["covered"] == "yes"].copy()
    if labels is not None:
        d["grp"] = pd.cut(d[col], bins=bins, labels=labels)
    else:
        d["grp"] = pd.qcut(d[col], 4, labels=["Q1", "Q2", "Q3", "Q4"])
    gap = (d["fde_switch"] - d["fde_knn_best"]).sum()
    rows = []
    for v, g in d.groupby("grp", observed=True):
        rows.append({"group": str(v), "n": int(len(g)), "edge_m": round(float(g[col].max()), 1),
                     "switch": round(float(g["fde_switch"].mean()), 1), "knn_mean": round(float(g["fde_knn_mean"].mean()), 1),
                     "oracle": round(float(g["fde_knn_best"].mean()), 1),
                     "switch_minus_oracle": round(float((g["fde_switch"] - g["fde_knn_best"]).mean()), 1),
                     "share_gap": round(float((g["fde_switch"] - g["fde_knn_best"]).sum() / gap), 4),
                     "g": round(float(g["g"].mean()), 3)})
        if "fde_oracle_branch" in d:
            bg = (d["fde_switch"] - d["fde_oracle_branch"]).sum()
            rows[-1].update({"oracle_branch": round(float(g["fde_oracle_branch"].mean()), 1),
                             "switch_minus_oracle_branch": round(float((g["fde_switch"] - g["fde_oracle_branch"]).mean()), 1),
                             "share_gap_branch": round(float((g["fde_switch"] - g["fde_oracle_branch"]).sum() / bg), 4)})
        if "fde_largest_branch" in d:
            rows[-1].update({"share_covered": round(len(g) / len(d), 4),
                             "oracle_top3": round(float(g["fde_oracle_top3"].mean()), 1),
                             "largest_branch": round(float(g["fde_largest_branch"].mean()), 1),
                             "switch_minus_largest": round(float((g["fde_switch"] - g["fde_largest_branch"]).mean()), 1)})
    return rows


def selector_table(df):
    """Covered windows with 2 and with >= 3 branches: hit rate and mean FDE per selector, and per selector the mean
    difference from the largest branch and from the switch with a 95% vessel-bootstrap interval."""
    import phase5_ceiling as C
    out = {}
    for name, m in (("2", df["branches"] == 2), ("3+", df["branches"] >= 3)):
        d = df[(df["covered"] == "yes") & m]
        r = {"n": int(len(d)), "switch": round(float(d["fde_switch"].mean()), 1)}
        for x in SELECTORS:
            v = d[f"sel_{x}"].to_numpy()
            ok = np.isfinite(v)
            r[x] = {"n": int(ok.sum()), "hit": round(float(np.nanmean(d[f"hit_{x}"])), 3), "fde": round(float(v[ok].mean()), 1)}
            if x == "largest":
                continue
            for ref, col in (("largest", "sel_largest"), ("switch", "fde_switch")):
                diff = v[ok] - d[col].to_numpy()[ok]
                lo, hi = C.boot_ci(diff, d["mmsi"].to_numpy()[ok])
                r[x][f"minus_{ref}"] = [round(float(diff.mean()), 1), round(lo, 1), round(hi, 1)]
        out[name] = r
    return out


def posterior_table(df):
    """Covered windows with 2 and with >= 3 branches, per posterior: share with weights, mean Δlog-loss vs n_b / N,
    weighted − equal-weight median FDE, weighted median − switch, each with a 95% vessel-bootstrap interval."""
    import phase5_ceiling as C
    out = {}
    for name, m in (("2", df["branches"] == 2), ("3+", df["branches"] >= 3)):
        d = df[(df["covered"] == "yes") & m]
        g = d["mmsi"].to_numpy()
        r = {"n": int(len(d)), "switch": round(float(d["fde_switch"].mean()), 1),
             "wmed_prior": round(float(d["wmed_prior"].mean()), 1)}
        for x in POSTERIORS:
            r[x] = {"has": round(float(d[f"has_{x}"].mean()), 4), "wmed": round(float(d[f"wmed_{x}"].mean()), 1)}
            for k, diff in (("dll", d[f"dll_{x}"].to_numpy()),
                            ("minus_prior", (d[f"wmed_{x}"] - d["wmed_prior"]).to_numpy()),
                            ("minus_switch", (d[f"wmed_{x}"] - d["fde_switch"]).to_numpy())):
                lo, hi = C.boot_ci(diff, g)
                r[x][k] = [round(float(diff.mean()), 4 if k == "dll" else 1), round(lo, 4 if k == "dll" else 1),
                           round(hi, 4 if k == "dll" else 1)]
        out[name] = r
    return out


def run(a):
    out = {"version": VERSION, "branch_m": BRANCH_M, "regions": {}}
    sw = json.loads(Path(a.switch_json).read_text(encoding="utf-8"))["regions"] if Path(a.switch_json).exists() else {}
    for b in REGIONS:
        df, seeds = load_region(b, a.ceil_dir, a.agree_dir)
        ids = df["window_id"].to_numpy()
        import loader as LD
        bank = np.load(Path(a.dataset_root) / b / "stageF" / "bank.npz")
        end, qp, qok = query_ends(str(Path(a.dataset_root) / b), a.manifest, ids, with_past=True)
        sp = spread(np.load(Path(a.dataset_root) / b / "stageF" / "index.npz"), bank, ids, end, qp, qok,
                    df["vessel_cat"].astype(str).to_numpy(), memory_cat(Path(a.dataset_root) / b, bank["window_id"]), LD.PRED)
        for k, v in sp.items():
            df[k] = v
        for k in ("oracle_branch", "oracle_top3", "largest_branch"):
            df[f"fde_{k}"] = df.pop(k)
        sel = selector_table(df)
        post = posterior_table(df)
        cov = df[df["covered"] == "yes"]
        one = cov["branches"] == 1
        chk = {"max_abs_oracle_nb_vs_knn_best": round(float((cov["oracle_nb"] - cov["fde_knn_best"]).abs().max()), 3),
               "max_abs_branch1_vs_knn_mean": round(float((cov.loc[one, "fde_oracle_branch"] - cov.loc[one, "fde_knn_mean"]).abs().max()), 3)}
        r = {"n": int(len(df)), "seeds": seeds, "switch": round(float(df["fde_switch"].mean()), 2),
             "judge_switch": sw.get(b, {}).get("fde"), "coverage": round(float((df["covered"] == "yes").mean()), 4),
             "A": {"covered_x_tier": budget(df, ["covered", "tier_cv"]),
                   **{s: budget(df, s) for s in ("scene_group", "vessel_cat")}},
             "C": {"dispersion": gap_table(df, "disp"), "cross_sd": gap_table(df, "sd_cross"),
                   "branches": gap_table(df, "branches", bins=[0, 1, 2, np.inf], labels=["1", "2", "3+"]),
                   "branches_fine": gap_table(df, "branches", bins=[0, 1, 2, 3, 4, 8, 16],
                                              labels=["1", "2", "3", "4", "5-8", "9-16"])},
             "covered": {"switch": round(float(cov["fde_switch"].mean()), 1), "oracle": round(float(cov["fde_knn_best"].mean()), 1),
                         "gap_mass_share_of_total_error": round(float((cov["fde_switch"] - cov["fde_knn_best"]).sum()
                                                                      / df["fde_switch"].sum()), 4),
                         "oracle_branch": round(float(cov["fde_oracle_branch"].mean()), 1),
                         "branch_gap_mass_share_of_total_error": round(float((cov["fde_switch"] - cov["fde_oracle_branch"]).sum()
                                                                             / df["fde_switch"].sum()), 4),
                         "oracle_top3": round(float(cov["fde_oracle_top3"].mean()), 1),
                         "largest_branch": round(float(cov["fde_largest_branch"].mean()), 1)},
             "checks": chk, "selectors": sel, "posteriors": post}
        out["regions"][b] = r
        print(f"\n=== {b} (val, n={r['n']:,}, κάλυψη {r['coverage']:.1%}) διακόπτης {r['switch']} | judge_switch {r['judge_switch']}")
        print(f"  καλυμμένα: διακόπτης {r['covered']['switch']} | oracle {r['covered']['oracle']} | "
              f"χάσμα = {r['covered']['gap_mass_share_of_total_error']:.1%} της συνολικής μάζας σφάλματος")
        print(f"  oracle κλάδου {r['covered']['oracle_branch']} | χάσμα κλάδου = "
              f"{r['covered']['branch_gap_mass_share_of_total_error']:.1%} της μάζας | έλεγχοι {chk}")
        print("  A (καλυμμένα × tier): " + " | ".join(f"{x['cell']} {x['share_windows']:.0%}→{x['share_error']:.0%} "
                                                     f"({x['switch']} / Φ3 {x['final']} / CV {x['cv']})" for x in r["A"]["covered_x_tier"]))
        for k in ("dispersion", "cross_sd", "branches"):
            print(f"  Γ {k}: " + " | ".join(f"{x['group']} (≤{x['edge_m']}) n={x['n']:,} {x['switch']} vs oracle {x['oracle']} "
                                           f"[χάσμα {x['switch_minus_oracle']}, {x['share_gap']:.0%}, g {x['g']}] "
                                           f"κλάδου {x['oracle_branch']} [{x['switch_minus_oracle_branch']}, {x['share_gap_branch']:.0%}]"
                                           for x in r["C"][k]))
        for k, v in sel.items():
            print(f"  Ε επιλογείς, {k} κλάδοι (n={v['n']:,}, διακόπτης {v['switch']}): " + " | ".join(
                f"{x} hit {v[x]['hit']:.0%} FDE {v[x]['fde']}"
                + (f" −μεγ. {v[x]['minus_largest']} −διακ. {v[x]['minus_switch']}" if x != "largest" else "")
                for x in SELECTORS))
        print(f"  μεγαλύτερος κλάδος (χωρίς oracle) {r['covered']['largest_branch']} | oracle 3 μεγαλύτερων "
              f"{r['covered']['oracle_top3']} | διακόπτης {r['covered']['switch']} (καλυμμένα)")
        for k, v in post.items():
            print(f"  ΣΤ εκ των υστέρων, {k} κλάδοι (n={v['n']:,}, διακόπτης {v['switch']}, διάμεσος ίσων βαρών {v['wmed_prior']}): "
                  + " | ".join(f"{x} ({v[x]['has']:.0%}) Δll {v[x]['dll']} | διάμεσος {v[x]['wmed']} −ίσων {v[x]['minus_prior']} "
                               f"−διακ. {v[x]['minus_switch']}" for x in POSTERIORS))
        for k in ("branches", "branches_fine"):
            print(f"  Δ {k}: " + " | ".join(f"{x['group']} {x['share_covered']:.0%}: διακόπτης {x['switch']} / μεγαλύτερος "
                                           f"{x['largest_branch']} / top3 {x['oracle_top3']} / oracle κλάδου {x['oracle_branch']}"
                                           for x in r["C"][k]))
    print("\n=== επιλογείς κλάδου, ≥ 3 κλάδοι: επιλογέας − μεγαλύτερος [95% vessel CI], κανόνας: άνω όριο < 0 σε ≥ 3/4")
    out["verdict"] = {}
    for x in SELECTORS[1:]:
        k = sum(r["selectors"]["3+"][x]["minus_largest"][2] < 0 for r in out["regions"].values())
        out["verdict"][x] = {"regions_better_than_largest": k, "informative": k >= 3}
        print(f"  {x}: {k}/4 → {'πληροφοριακός' if k >= 3 else 'όχι'}")
    print("=== εκ των υστέρων, ≥ 3 κλάδοι (spec §12.25): πληροφοριακό = άνω όριο Δll < 0, χρήσιμο = και διάμεσος − ίσων "
          "βαρών άνω όριο < 0, σε ≥ 3/4")
    out["verdict_posterior"] = {}
    for x in POSTERIORS:
        ki = sum(r["posteriors"]["3+"][x]["dll"][2] < 0 for r in out["regions"].values())
        ku = sum(r["posteriors"]["3+"][x]["dll"][2] < 0 and r["posteriors"]["3+"][x]["minus_prior"][2] < 0
                 for r in out["regions"].values())
        out["verdict_posterior"][x] = {"informative_regions": ki, "useful_regions": ku,
                                       "informative": ki >= 3, "useful": ku >= 3}
        print(f"  {x}: πληροφοριακό {ki}/4, χρήσιμο {ku}/4")
    try:
        out["commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        out["commit"] = None
    out["versions"] = {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__}
    dst = Path(a.out_dir)
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "diag_errors.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"\n[diag_errors] → {dst / 'diag_errors.json'}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset_root", default="dataset")
    ap.add_argument("--ceil_dir", default="reports/phase5")
    ap.add_argument("--agree_dir", default="reports/phase5_agree")
    ap.add_argument("--switch_json", default="reports/phase5_agree/judge_switch.json")
    ap.add_argument("--out_dir", default="reports/diag")
    ap.add_argument("--manifest", default="vessel")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
