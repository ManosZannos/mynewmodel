#!/usr/bin/env python3
"""
phase5_frenet.py — παραλλαγή του phase5_agree.py (spec §12.27): το μέλλον κάθε γείτονα μεταφέρεται στο πλοίο μας
κατά μήκος της διαδρομής του γείτονα (Frenet), όχι ως μετατόπιση στο πλαίσιο της πορείας μας.

  μεταφορά   η τροχιά του γείτονα (παρελθόν του bank, θέση στο t0, μέλλον) γίνεται καμπύλη στο πλαίσιο της πορείας
             του query, με τη σχετική θέση και τη Δπορεία του stageF_rel.py (rel.npz)· το query προβάλλεται πάνω της
             (s0, πλευρική απόσταση d0 = πρόσημο × απόσταση)· στο λεπτό t προχωρά λόγο ταχύτητας × μήκος που διένυσε ο γείτονας ως το t,
             και κρατά το d0 κάθετα στην καμπύλη· πέρα από το τέλος, ευθεία στη διεύθυνση του τελευταίου τμήματος.
             Καμπύλη χωρίς κανένα τμήμα > 0: η μεταφορά του phase5_agree. Ίδια με το diag_transplant.transplant (F).
  υπόλοιπα   ασυμφωνία παρελθόντος, προσοχή, πύλη, αλλοίωση (CORRUPT του phase5_agree, μαζί με το rel του γείτονα),
             υπερπαράμετροι, εκπαίδευση και έλεγχοι μηχανισμού: όπως το phase5_agree.py. Με --shuffle_memory το
             phase5.py ανακατεύει μόνο το μπλοκ των γειτόνων· το rel μένει του παραθύρου (η μνήμη είναι πάλι λάθος).
  κρίση      --judge "<windows parquet του phase5_frenet>" --agree "<windows parquet του phase5_agree>": διακόπτης με
             αυτό − διακόπτης με agree (στα ακάλυπτα ο διακόπτης είναι το τελικό Φ3 και στα δύο, άρα 0), ζευγαρωτά
             ανά seed, 95% CI ανά πλοίο· στα καλυμμένα easy ≤ +1% του agree εκεί. Περνά σε ≥ --need περιοχές.

Ίδια CLI με το phase5.py (tag m5f_, φάκελος reports/phase5_frenet). Θέλει stageF v0.3 και rel.npz του stageF_rel.py.

    python phase5_frenet.py --train_build dataset/socal_2025-03_b19c45d7 --seed 0
    python phase5_frenet.py --train_build dataset/socal_2025-03_b19c45d7 --load_model reports/phase5_frenet/<tag>.pt \
        --eval_build dataset/houston_2025-03_7bfeb419
    python phase5_frenet.py --judge "reports/phase5_frenet/m5f_*_vessel_val_s?_windows.parquet" \
        --agree "reports/phase5_agree/m5a_*_vessel_val_s?_windows.parquet" --need 3
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import loader as LD
import phase5 as P5
import phase5_agree as A

VERSION = "phase5-frenet-v0.1.1"   # v0.1.1 (before any run): d0 = sign × distance to the path, as diag_transplant v0.2
S = P5.S
EASY_REL = 0.01                     # covered easy windows: this − agree ≤ +1% of agree there (spec §12.27, fixed)
NAME = re.compile(r"^(m5[a-z]+)_([a-z]+_\d{4}-\d{2}_[0-9a-f]{8})_([a-z]+_\d{4}-\d{2}_[0-9a-f]{8})_vessel_val_s(\d)_windows\.parquet$")


def frenet(body, past, ok, ratio, rel, dth, eps=1e-8):
    """Torch. Neighbour futures (..., PRED, 2) in the query frame relative to its t0 position, moved along each
    neighbour's own path. body (..., PRED, 2), past (..., OBS, 2), ok (..., OBS): neighbour frame; ratio (...): query /
    neighbour speed; rel (..., 2): neighbour − query position at t0, query frame; dth (...): th_query − th_neighbour.
    Same units in, same units out. diag_transplant.transplant (F) for every minute."""
    import torch
    T = past.shape[-2]
    pts, nxt = [], torch.zeros_like(past[..., 0, :])
    for t in range(T - 1, -1, -1):                       # a missing past point takes the next available one
        nxt = torch.where(ok[..., t, None] > 0, past[..., t, :], nxt)
        pts.append(nxt)
    path = torch.cat([torch.stack(pts[::-1], -2), torch.zeros_like(past[..., :1, :]), body], -2)
    c, s = torch.cos(dth)[..., None], torch.sin(dth)[..., None]
    Q = torch.stack([c * path[..., 0] + s * path[..., 1], -s * path[..., 0] + c * path[..., 1]], -1) + rel[..., None, :]
    seg = Q[..., 1:, :] - Q[..., :-1, :]
    ln = seg.norm(dim=-1)
    good = ln > eps
    u = torch.where(good[..., None], seg / ln.clamp(min=eps)[..., None], torch.zeros_like(seg))
    tt = torch.minimum((-Q[..., :-1, :] * u).sum(-1).clamp(min=0), ln)          # projection of the query (origin)
    cp = Q[..., :-1, :] + tt[..., None] * u
    kk = torch.where(good, cp.norm(dim=-1), torch.full_like(ln, float("inf"))).argmin(-1, keepdim=True)
    cs = torch.cat([torch.zeros_like(ln[..., :1]), ln.cumsum(-1)], -1)
    st = cs.gather(-1, kk) + tt.gather(-1, kk) + ratio[..., None] * (cs[..., T + 1:] - cs[..., T:T + 1])

    def at(a, i):
        return a.gather(-2, i[..., None].expand(*i.shape, a.shape[-1]))

    j = ((cs[..., None, :-1] <= st[..., None]).sum(-1) - 1).clamp(min=0, max=seg.shape[-2] - 1)
    uk = at(u, kk)
    n_proj = torch.stack([-uk[..., 1], uk[..., 0]], -1)
    cpk = at(cp, kk)
    d0 = torch.sign(-(cpk * n_proj).sum(-1, keepdim=True)) * cpk.norm(dim=-1, keepdim=True)   # same at a vertex tie
    uj = at(u, j)
    n_t = torch.where(good.gather(-1, j)[..., None], torch.stack([-uj[..., 1], uj[..., 0]], -1), n_proj)
    F = at(Q, j) + (st - cs.gather(-1, j))[..., None] * uj + d0 * n_t
    L = torch.stack([body[..., 0] * ratio[..., None], body[..., 1]], -1)
    return torch.where((~good.any(-1))[..., None, None], L, F)


def memory_context(build, d, p, memory_dir):
    """phase5_agree.memory_context, then per neighbour slot rx, ry (RES_SCALE units) and dth (rad) of rel.npz."""
    c = A.memory_context(build, d, p, memory_dir)
    f = Path(build) / memory_dir / "rel.npz"
    if not f.exists():
        sys.exit(f"λείπει το {f}: τρέξε πρώτα το stageF_rel.py")
    rl = np.load(f)
    wid = d["meta"]["window_id"].to_numpy()
    r = np.minimum(np.searchsorted(rl["window_id"], wid), len(rl["window_id"]) - 1)
    if not np.array_equal(rl["window_id"][r], wid):
        raise AssertionError(f"{f}: δεν έχει όλα τα παράθυρα του split")
    return np.concatenate([c, rl["rx"][r] / S, rl["ry"][r] / S, rl["dth"][r]], axis=1).astype(np.float32)


def rel_start(k, pred=LD.PRED):
    """First column of the rel block: after phase5.memory_context (5k + 2·PRED) and the query past of phase5_agree."""
    return 5 * k + 2 * pred + 3 * LD.OBS


def make_model(arch, pred=LD.PRED):
    import torch
    k = arch["k"]
    Base = type(A.make_model(arch, pred))
    b0 = rel_start(k, pred)

    class Model(Base):
        def transplant(self, c, nb, ratio):
            """(B, k, PRED, 2) neighbour futures moved along their own paths (RES_SCALE units)."""
            rel = torch.stack([c[:, b0:b0 + k], c[:, b0 + k:b0 + 2 * k]], -1)
            with torch.no_grad():
                return frenet(self.bank[nb], self.bank_past[nb], self.bank_ok[nb], ratio, rel, c[:, b0 + 2 * k:b0 + 3 * k])

        def parts(self, x, c):                            # phase5_agree's, with R from transplant()
            B = len(x)
            h = self.encode(x)
            phys = self.physics(h, c)
            nb = c[:, :k].long()
            ratio = c[:, k:2 * k]
            f = c[:, 2 * k:5 * k].view(B, 3, k).transpose(1, 2)
            off = c[:, 5 * k:5 * k + 2 * pred].view(B, pred, 2)
            valid = nb >= 0
            R = self.transplant(c, nb.clamp(min=0), ratio) + off[:, None]
            mis = self.mismatch(c) * valid
            e = self.nbr(torch.cat([R.flatten(2), f, mis[..., None], h[:, None].expand(B, k, h.shape[1])], dim=-1))
            a = torch.softmax(self.att(e).squeeze(-1).masked_fill(~valid, -1e9), dim=1) * valid
            mem = (a[..., None, None] * R).sum(1)
            vf = valid.float()
            nv = vf.sum(1, keepdim=True).clamp(min=1)
            pooled = (e * vf[..., None]).sum(1) / nv
            ends = R[:, :, -1, :]
            mean_end = (ends * vf[..., None]).sum(1) / nv
            spread = ((((ends - mean_end[:, None]) ** 2).sum(-1) * vf).sum(1, keepdim=True) / nv).sqrt()
            mis_att = (a * mis).sum(1, keepdim=True)
            mis_min = mis.masked_fill(~valid, 1e9).min(1, keepdim=True).values * valid.any(1, keepdim=True)
            g = torch.sigmoid(self.gate(torch.cat([h, pooled, vf.sum(1, keepdim=True) / k, spread, mis_att, mis_min],
                                                  1))).squeeze(1)
            g = g * valid.any(1)
            self.last_mis = mis_att.squeeze(1)
            return phys, mem, torch.zeros_like(g) if self.gate_off else g
    return Model()


def corrupt(p, arch, seed):
    """phase5_agree.corrupt, and the rel block moves with the neighbour block (same picks, same sources)."""
    k = arch["k"]
    b0 = rel_start(k)
    c = p["c"]
    cov = np.flatnonzero(c[:, 0] >= 0)
    rng = np.random.default_rng(seed)
    pick = rng.choice(cov, int(round(arch["corrupt"] * len(cov))), replace=False)
    src = rng.choice(cov, len(pick))
    c[pick, :5 * k] = c[src, :5 * k]
    c[pick, b0:b0 + 3 * k] = c[src, b0:b0 + 3 * k]
    print(f"  αλλοίωση μνήμης: {len(pick):,} από {len(cov):,} καλυμμένα παράθυρα του train")
    return {"corrupted": int(len(pick)), "covered": int(len(cov))}


def _windows(pattern):
    """{(prefix, eval build): {seed: headline windows}} from the windows parquet names (plain val runs only)."""
    out = {}
    for f in sorted(glob.glob(pattern)):
        m = NAME.match(Path(f).name)
        if m:
            w = pd.read_parquet(f)
            out.setdefault(m.group(3), {})[int(m.group(4))] = w[w["headline"] == 1].set_index("window_id").sort_index()
    return out


def judge(pattern, agree_pattern, need):
    """Spec §12.27: per eval region, switch with this model − switch with phase5_agree. On uncovered windows both
    switches are the Phase 3 final, so the difference is 0 there; on covered windows it is fde − agree fde, paired
    seed with seed. Mean ± SE over seeds, 95% vessel-bootstrap interval. Easy: only covered windows change, so the
    check is on covered easy windows, this − agree ≤ +1% of agree there."""
    import phase5_ceiling as C
    fr, ag = _windows(pattern), _windows(agree_pattern)
    out = {"version": VERSION, "need": need, "regions": {}}
    for reg in sorted(fr):
        seeds = sorted(set(fr[reg]) & set(ag.get(reg, {})))
        if len(seeds) < 3:
            print(f"JUDGE {reg}: κοινά seeds {seeds} < 3, παραλείπεται")
            continue
        a0, f0 = ag[reg][seeds[0]], fr[reg][seeds[0]]
        if not (np.array_equal(a0.index, f0.index) and np.array_equal(a0["n_nb"], f0["n_nb"])):
            raise AssertionError(f"{reg}: διαφορετικά παράθυρα ή γείτονες ανάμεσα στα δύο μοντέλα")
        cov = (f0["n_nb"] > 0).to_numpy()
        D = np.stack([np.where(cov, fr[reg][s]["fde"].to_numpy() - ag[reg][s]["fde"].to_numpy(), 0.0) for s in seeds], 1)
        d = D.mean(0)
        se = float(np.std(d, ddof=1) / np.sqrt(len(d)))
        lo, hi = C.boot_ci(D.mean(1), f0["mmsi"].to_numpy())
        easy = (f0["tier_cv"].astype(str) == "easy").to_numpy()
        ec = easy & cov
        easy_ref = float(np.mean([ag[reg][s]["fde"].to_numpy()[ec].mean() for s in seeds])) if ec.any() else 0.0
        easy_diff = float(D[ec].mean()) if ec.any() else 0.0
        r = {"seeds": seeds, "n": int(len(cov)), "coverage": round(float(cov.mean()), 4),
             "diffs": [round(float(x), 3) for x in d], "mean": round(float(d.mean()), 2), "se": round(se, 3),
             "z": round(float(d.mean() / se), 1) if se > 0 else None, "vessel_boot_ci95": [round(lo, 2), round(hi, 2)],
             "covered_mean": round(float(D[cov].mean()), 2) if cov.any() else 0.0,
             "easy_covered_mean": round(easy_diff, 2), "easy_covered_agree": round(easy_ref, 2),
             "easy_limit": round(EASY_REL * easy_ref, 2)}
        r["better"] = bool(hi < 0)
        r["easy_ok"] = bool(easy_diff <= EASY_REL * easy_ref)
        out["regions"][reg] = r
        print(f"JUDGE {reg}: διακόπτης − διακόπτης agree {r['mean']:+} ± {r['se']} (z {r['z']}, CI ανά πλοίο "
              f"{r['vessel_boot_ci95']}) | καλυμμένα {r['covered_mean']:+} (κάλυψη {r['coverage']:.0%}) | "
              f"καλυμμένα easy {r['easy_covered_mean']:+} (όριο {r['easy_limit']:+}) | καλύτερο {r['better']} easy {r['easy_ok']}")
    k = sum(r["better"] for r in out["regions"].values())
    out["better_regions"] = k
    out["easy_ok"] = all(r["easy_ok"] for r in out["regions"].values())
    out["pass"] = bool(k >= need and out["easy_ok"])
    print(f"JUDGE σύνολο: καλύτερο σε {k}/{len(out['regions'])} (χρειάζεται {need}), easy {out['easy_ok']} → "
          f"{'ΠΕΡΝΑ' if out['pass'] else 'ΔΕΝ ΠΕΡΝΑ'}")
    dst = Path(pattern).parent / f"judge_frenet_{'_'.join(sorted(r.split('_')[0] for r in out['regions']))}.json"
    dst.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


VARIANT = {"version": VERSION, "prefix": "m5f", "out_dir": "reports/phase5_frenet",
           "arch": {"corrupt": A.CORRUPT, "transplant": "frenet"}, "make_model": make_model, "context": memory_context,
           "set_bank": lambda model, bank: model.set_bank(bank), "train_hook": corrupt, "window_columns": A.window_columns}


def main(argv=None):
    own = argparse.ArgumentParser(add_help=False)
    own.add_argument("--judge", default=None)
    own.add_argument("--agree", default="reports/phase5_agree/m5a_*_vessel_val_s?_windows.parquet")
    own.add_argument("--need", type=int, default=3)
    o, rest = own.parse_known_args(argv)
    if o.judge:
        return judge(o.judge, o.agree, o.need)
    return P5.main(rest, VARIANT)


if __name__ == "__main__":
    main()
