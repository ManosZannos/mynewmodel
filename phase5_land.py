#!/usr/bin/env python3
"""
phase5_land.py — παραλλαγή του phase5_agree.py (spec §12.17): ο φυσικός κλάδος βλέπει και το πολικό πεδίο του
τελικού της Φάσης 3 (κανάλια land, habit του stageD_field), ώστε τα παράθυρα χωρίς γείτονα να μη χάνουν την ξηρά
και τη συνήθεια. Μνήμη, ασυμφωνία, προσοχή, πύλη, αλλοίωση και έλεγχοι μηχανισμού όπως στο phase5_agree.py.

  σκέλος (α)  κοινή εκπαίδευση από την αρχή (tag m5l_)
  σκέλος (β)  --physics_from <checkpoint του phase3.py με channels habit,land, ίδιο seed>: ο φυσικός κλάδος είναι
              αυτό το checkpoint, παγωμένο· εκπαιδεύονται μόνο μνήμη και πύλη (tag m5lf_). Με g = 0 δίνει ακριβώς
              το checkpoint.
  πεδίο       stageD του train build· σε άλλο build αξιολόγησης χρειάζεται --eval_field_dir (π.χ. stageD_hab:
              συνήθεια από το train της περιοχής, Φάση 4). Χωρίς αυτό σταματά (συνήθεια 0 = εκτός εκπαίδευσης, §12.9).
  κρίση       --judge "<JSON του σκέλους>" --agree "<JSON του phase5_agree>" --ref_dir <ceiling parquet>: K2–K5
              --judge "<JSON του phase5_agree>" --switch: διακόπτης κάλυψης (agree με γείτονα, τελικό Φ3 χωρίς, §12.18)
  διάγνωση    --diag "<JSON του σκέλους>": πύλη, σφάλμα και μόνο φυσική στα καλυμμένα, έναντι του agree (§12.18)

    python phase5_land.py --train_build dataset/socal_2025-03_b19c45d7 --seed 0
    python phase5_land.py --train_build dataset/socal_2025-03_b19c45d7 --seed 0 \\
        --physics_from reports/phase3_rtx/m_habit+land_socal_2025-03_b19c45d7_socal_2025-03_b19c45d7_vessel_val_s0.pt
    python phase5_land.py --train_build dataset/socal_2025-03_b19c45d7 --load_model reports/phase5_land/<tag>.pt \\
        --eval_build dataset/houston_2025-03_7bfeb419 --eval_field_dir stageD_hab
    python phase5_land.py --judge "reports/phase5_land/m5lf_*.json"
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import loader as LD
import phase3 as P3
import phase5 as P5
import phase5_agree as A
import phase5_ceiling as C

VERSION = "phase5-land-v0.2"        # v0.2: --judge --switch, --diag (spec §12.18); model unchanged
CHANNELS = ["habit", "land"]        # the Phase 3 final (spec §12.9), sorted as phase3.main stores them
FIELD_DIR = "stageD"
OUT_DIR = "reports/phase5_land"


def n_ctx(build):
    import pyarrow.parquet as pq
    return len(P3.field_columns(CHANNELS, pq.read_schema(Path(build) / FIELD_DIR / "field.parquet").names))


def load_physics(model, path, arch):
    """Weights of a phase3.py checkpoint into the physics branch; it must be the Phase 3 final architecture."""
    import torch
    ck = torch.load(path, map_location="cpu")
    want = {"encoder": "tcn", "hidden": arch["hidden"], "no_cv": False, "no_rotate": False, "channels": CHANNELS,
            "shuffle_train": False, "field_dir": FIELD_DIR, "n_ctx": arch["n_ctx"]}
    bad = {k: ck["arch"].get(k) for k, v in want.items() if ck["arch"].get(k) != v}
    if bad:
        sys.exit(f"{path}: δεν είναι το τελικό της Φάσης 3 ({bad})")
    model.phys.load_state_dict(ck["state"])


def make_model(arch, pred=LD.PRED):
    import torch
    n = arch["n_ctx"]
    Base = type(A.make_model(arch, pred))

    class Model(Base):
        def __init__(self):
            super().__init__()
            self.phys = P3.make_net({"encoder": "tcn", "hidden": arch["hidden"], "n_ctx": n}, pred=pred)
            if arch.get("physics_from"):
                load_physics(self, arch["physics_from"], arch)
                for q in self.phys.parameters():
                    q.requires_grad_(False)

        def physics(self, h, c):
            """As phase3.make_net: trajectory encoding + field encoding (the last n_ctx context columns) → head."""
            return self.phys.head(torch.cat([h, self.phys.ctx(c[:, -n:])], 1)).view(len(h), pred, 2)
    return Model()


def context_for(train_build, eval_field_dir, n):
    """phase5_agree.memory_context, then the field (CHANNELS) of the build: stageD for the training build,
    eval_field_dir for any other."""
    def ctx(build, d, p, memory_dir):
        fd = FIELD_DIR if Path(build) == Path(train_build) else eval_field_dir
        f = P3.load_field(Path(build) / fd / "field.parquet", d["meta"]["window_id"].to_numpy(), CHANNELS)
        if f.shape[1] != n:
            raise AssertionError(f"{build}/{fd}: {f.shape[1]} στήλες πεδίου, το μοντέλο θέλει {n}")
        return np.concatenate([A.memory_context(build, d, p, memory_dir), f], axis=1).astype(np.float32)
    return ctx


# ---------------------------------------------------------------------------
def _runs(pattern):
    """{region: {"main" | "shuf" | "off": {seed: (result, windows path)}}}; val runs on the full memory only."""
    runs = {}
    for f in sorted(glob.glob(pattern)):
        r = json.loads(Path(f).read_text(encoding="utf-8"))
        a = r["args"]
        if a.get("eval_memory_dir") or a.get("eval_from") or r["eval"]["split"] != "val":
            continue
        kind = "shuf" if a.get("shuffle_memory") else "off" if a.get("gate_off") else "main"
        reg = Path(r["eval"]["build"]).name
        runs.setdefault(reg, {"in_domain": reg == Path(a["train_build"]).name}).setdefault(kind, {})[int(a["seed"])] = \
            (r, Path(f).with_name(r["tag"] + "_windows.parquet"))
    return runs


def _fde(files, seeds, name):
    out = None
    for s in seeds:
        w = pd.read_parquet(files[s][1])
        w = w[w["headline"] == 1][["window_id", "fde", "n_nb"]].rename(columns={"fde": f"{name}_s{s}", "n_nb": f"nb_{name}_s{s}"})
        out = w if out is None else out.merge(w, on="window_id", how="inner", validate="one_to_one")
    return out


def judge(pattern, agree_pattern, ref_dir, max_uncovered_m=5.0, max_covered_rel=0.01, max_g=0.25, max_ratio=1.05,
          switch=False):
    """Spec §12.17: K3 (beats the Phase 3 final, paired seed s with seed s, z < −3 and vessel CI < 0), K4 (uncovered
    windows: ≤ +5 m vs the final), K5 (covered windows: ≤ +1% vs phase5_agree), K2 (transfer regions, as §12.15).
    switch (§12.18): the arm is phase5_agree on windows with a neighbour and the Phase 3 final (same seed) on the
    others; pattern = the phase5_agree results (their shuffled / gate-off runs give K2)."""
    runs, agree = _runs(pattern), _runs(agree_pattern)
    out = {"regions": {}}
    for reg, v in sorted(runs.items()):
        if "main" not in v:
            continue
        ref = pd.read_parquet(Path(ref_dir) / f"ceiling_{reg}_vessel_val_gap24h.parquet")
        seeds = sorted(s for s in v["main"] if f"fde_final_s{s}" in ref)
        sa = sorted(set(seeds) & set(agree.get(reg, {}).get("main", {})))
        df = ref[["window_id", "mmsi"] + [f"fde_final_s{s}" for s in seeds]].merge(
            _fde(v["main"], seeds, "l"), on="window_id", how="inner", validate="one_to_one")
        if sa:
            df = df.merge(_fde(agree[reg]["main"], sa, "a"), on="window_id", how="inner", validate="one_to_one")
        if len(df) != len(ref):
            raise AssertionError(f"{reg}: {len(ref) - len(df)} παράθυρα αναφοράς χωρίς πρόβλεψη")
        cov = df[f"nb_l_s{seeds[0]}"].to_numpy() > 0
        if switch:
            for s in seeds:
                df[f"l_s{s}"] = np.where(cov, df[f"l_s{s}"], df[f"fde_final_s{s}"])
        L = df[[f"l_s{s}" for s in seeds]].to_numpy()
        F = df[[f"fde_final_s{s}" for s in seeds]].to_numpy()
        d = L.mean(0) - F.mean(0)
        se = float(np.std(d, ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")
        z = float(d.mean() / se) if se > 0 else None
        ci = C.boot_ci((L - F).mean(1), df["mmsi"].to_numpy())
        unc = float((L[~cov] - F[~cov]).mean()) if (~cov).any() else 0.0
        r = {"in_domain": v["in_domain"], "seeds": seeds, "n": int(len(df)), "coverage": round(float(cov.mean()), 4),
             "fde": round(float(L.mean()), 2), "final": round(float(F.mean()), 2),
             "vs_final": {"diffs": [round(float(x), 3) for x in d], "mean": round(float(d.mean()), 2), "se": round(se, 3),
                          "z": None if z is None else round(z, 1), "vessel_boot_ci95": [round(ci[0], 2), round(ci[1], 2)]},
             "uncovered_minus_final": round(unc, 2)}
        r["K3"] = bool(z is not None and z < -3 and ci[1] < 0)
        r["K4"] = bool(unc <= max_uncovered_m)
        if sa:
            Ag = df[[f"a_s{s}" for s in sa]].to_numpy()
            Lc = df[[f"l_s{s}" for s in sa]].to_numpy()
            r["covered_minus_agree"] = round(float(Lc[cov].mean() - Ag[cov].mean()), 2)
            r["covered_agree"] = round(float(Ag[cov].mean()), 2)
            r["K5"] = bool(r["covered_minus_agree"] <= max_covered_rel * r["covered_agree"])
        else:
            r["K5"] = None
        if not v["in_domain"]:
            sh, off = v.get("shuf", {}), v.get("off", {})
            if sh and off:
                g = float(np.mean([x[0]["gate"]["headline"]["g_mean_covered"] for x in sh.values()]))
                fs = float(np.mean([x[0]["metrics"]["headline"]["FDE"] for x in sh.values()]))
                fo = float(np.mean([x[0]["metrics"]["headline"]["FDE"] for x in off.values()]))
                r["shuffled"] = {"g_covered": round(g, 3), "fde": round(fs, 2), "gate_off_fde": round(fo, 2),
                                 "ratio": round(fs / fo, 3)}
                r["K2"] = bool(g < max_g and fs <= max_ratio * fo)
            else:
                r["K2"] = None
        out["regions"][reg] = r
        print(f"JUDGE {reg}: σκέλος {r['fde']} | τελικό Φ3 {r['final']} | διαφορά {r['vs_final']['mean']:+} ± "
              f"{r['vs_final']['se']} (z {r['vs_final']['z']}, CI ανά πλοίο {r['vs_final']['vessel_boot_ci95']}) | "
              f"ακάλυπτα {unc:+.1f} | καλυμμένα − agree {r.get('covered_minus_agree')} | "
              f"K3 {r['K3']} K4 {r['K4']} K5 {r['K5']} K2 {r.get('K2', '—')}")
    regs = out["regions"].values()
    tr = [r for r in regs if not r["in_domain"]]
    out["K3"] = all(r["K3"] for r in regs)
    out["K4"] = all(r["K4"] for r in regs)
    out["K5"] = all(r["K5"] is True for r in regs)
    out["K2"] = bool(tr) and all(r["K2"] is True for r in tr)
    out["n_regions"] = len(out["regions"])
    out["mean_fde"] = round(float(np.mean([r["fde"] for r in regs])), 2) if out["regions"] else None
    out["pass"] = out["K2"] and out["K3"] and out["K4"] and out["K5"]
    print(f"JUDGE σύνολο ({out['n_regions']} περιοχές, μέσο FDE {out['mean_fde']}): K2 {out['K2']} K3 {out['K3']} "
          f"K4 {out['K4']} K5 {out['K5']} → {'ΠΕΡΝΑ' if out['pass'] else 'ΔΕΝ ΠΕΡΝΑ'}")
    dst = Path(pattern).parent / f"judge_{'switch' if switch else Path(pattern).name.split('_')[0]}.json"
    dst.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def _cols(files, seeds, name, cols=("fde", "g")):
    """Per window (headline), the mean over seeds of each column, and n_nb."""
    ws = [pd.read_parquet(files[s][1]) for s in seeds]
    ws = [w[w["headline"] == 1].set_index("window_id") for w in ws]
    out = pd.DataFrame({f"{c}_{name}": pd.concat([w[c] for w in ws], axis=1).mean(1) for c in cols})
    out[f"nb_{name}"] = ws[0]["n_nb"]
    return out


def diag(pattern, agree_pattern):
    """Spec §12.18, 1β: on the covered windows of every region, gate and error of the arm against phase5_agree,
    overall and by bins of agree's g, and the physics branch alone (gate-off runs)."""
    runs, agree = _runs(pattern), _runs(agree_pattern)
    bins = [-0.01, 0.1, 0.3, 0.5, 0.7, 1.01]
    out = {}
    for reg, v in sorted(runs.items()):
        av = agree.get(reg, {})
        seeds = sorted(set(v.get("main", {})) & set(av.get("main", {})))
        if not seeds:
            continue
        df = _cols(v["main"], seeds, "l").join(_cols(av["main"], seeds, "a"), how="inner")
        so = sorted(set(v.get("off", {})) & set(av.get("off", {})))
        if so:
            df = df.join(_cols(v["off"], so, "l_off", ("fde",)).drop(columns="nb_l_off"), how="inner")
            df = df.join(_cols(av["off"], so, "a_off", ("fde",)).drop(columns="nb_a_off"), how="inner")
        c = df[df["nb_l"] > 0]
        r = {"n_covered": int(len(c)), "g_arm": round(float(c["g_l"].mean()), 3), "g_agree": round(float(c["g_a"].mean()), 3),
             "fde_arm": round(float(c["fde_l"].mean()), 1), "fde_agree": round(float(c["fde_a"].mean()), 1)}
        if so:
            r["physics_arm"] = round(float(c["fde_l_off"].mean()), 1)
            r["physics_agree"] = round(float(c["fde_a_off"].mean()), 1)
        print(f"DIAG {reg} καλυμμένα n={r['n_covered']:,}: g σκέλος {r['g_arm']} / agree {r['g_agree']} | FDE σκέλος "
              f"{r['fde_arm']} / agree {r['fde_agree']} | μόνο φυσική: σκέλος {r.get('physics_arm')} / agree {r.get('physics_agree')}")
        r["by_g_agree"] = {}
        for k, b in c.groupby(pd.cut(c["g_a"], bins).astype(str)):
            r["by_g_agree"][k] = {"n": int(len(b)), "g_arm": round(float(b["g_l"].mean()), 3),
                                  "fde_arm": round(float(b["fde_l"].mean()), 1), "fde_agree": round(float(b["fde_a"].mean()), 1)}
            if so:
                r["by_g_agree"][k]["physics_arm"] = round(float(b["fde_l_off"].mean()), 1)
                r["by_g_agree"][k]["physics_agree"] = round(float(b["fde_a_off"].mean()), 1)
            x = r["by_g_agree"][k]
            print(f"DIAG {reg}   g_agree {k:<12} n={x['n']:>7,} g σκέλος {x['g_arm']:.2f} | FDE σκέλος {x['fde_arm']:7.1f} "
                  f"/ agree {x['fde_agree']:7.1f} | φυσική σκέλος {x.get('physics_arm')} / agree {x.get('physics_agree')}")
        out[reg] = r
    dst = Path(pattern).parent / f"diag_{Path(pattern).name.split('_')[0]}.json"
    dst.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    own = argparse.ArgumentParser(add_help=False)
    own.add_argument("--physics_from", default=None)
    own.add_argument("--eval_field_dir", default=None)
    own.add_argument("--judge", default=None)
    own.add_argument("--agree", default="reports/phase5_agree/m5a_*.json")
    own.add_argument("--ref_dir", default="reports/phase5")
    own.add_argument("--switch", action="store_true", help="με --judge: σκέλος = agree με γείτονα, τελικό Φ3 χωρίς (§12.18)")
    own.add_argument("--diag", default=None, help="JSON pattern σκέλους: πύλη και σφάλμα στα καλυμμένα έναντι του agree (§12.18)")
    o, rest = own.parse_known_args(argv)
    if o.diag:
        return diag(o.diag, o.agree)
    if o.judge:
        return judge(o.judge, o.agree, o.ref_dir, switch=o.switch)
    p5 = argparse.ArgumentParser(add_help=False)
    for k in ("--train_build", "--eval_build", "--load_model"):
        p5.add_argument(k, default=None)
    p5.add_argument("--seed", type=int, default=0)
    p5.add_argument("--out_dir", default=OUT_DIR)
    b, _ = p5.parse_known_args(rest)
    if b.train_build is None:
        return P5.main(rest)                                   # phase5.py reports the missing argument
    eb = b.eval_build or b.train_build
    if Path(eb) != Path(b.train_build) and not o.eval_field_dir:
        sys.exit("άλλο build αξιολόγησης: δώσε --eval_field_dir (π.χ. stageD_hab)· συνήθεια 0 = εκτός εκπαίδευσης (§12.9)")
    import torch
    if b.load_model:
        if o.physics_from:
            sys.exit("--physics_from μόνο στην εκπαίδευση· με --load_model όλα είναι στο checkpoint")
        arch = torch.load(b.load_model, map_location="cpu")["arch"]
        frozen, n = bool(arch.get("physics_from")), arch["n_ctx"]
    else:
        frozen, n = bool(o.physics_from), n_ctx(b.train_build)
        if frozen:
            s = int(torch.load(o.physics_from, map_location="cpu")["args"]["seed"])
            if s != b.seed:
                sys.exit(f"--physics_from έχει seed {s}, όχι {b.seed}: seed s με seed s")
    V = {"version": VERSION, "prefix": "m5lf" if frozen else "m5l", "out_dir": OUT_DIR,
         "arch": {"corrupt": A.CORRUPT, "channels": CHANNELS, "field_dir": FIELD_DIR, "n_ctx": n,
                  "physics_from": o.physics_from},
         "make_model": make_model, "context": context_for(b.train_build, o.eval_field_dir or FIELD_DIR, n),
         "set_bank": lambda model, bank: model.set_bank(bank), "train_hook": A.corrupt,
         "window_columns": A.window_columns}
    res = P5.main(rest, V)
    res["land"] = {"version": VERSION, "eval_field_dir": o.eval_field_dir if Path(eb) != Path(b.train_build) else FIELD_DIR,
                   "frozen_physics": frozen}
    f = Path(b.out_dir) / f"{res['tag']}.json"
    f.write_text(json.dumps({**json.loads(f.read_text(encoding="utf-8")), "land": res["land"]}, indent=2,
                            ensure_ascii=False, default=str), encoding="utf-8")
    return res


if __name__ == "__main__":
    main()
