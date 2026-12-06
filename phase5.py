#!/usr/bin/env python3
"""
phase5.py — μοντέλο της Φάσης 5 (spec §12.13): M0 της Φάσης 3 + μνήμη ιστορικών τροχιών + πύλη εμπιστοσύνης.

  φυσική   το M0 του phase3.py (TCN, πλαίσιο πορείας, διόρθωση πάνω στο αιτιατό CV)
  μνήμη    οι έως k γείτονες του stageF_memory.py: μέλλον στο πλαίσιο της πορείας του query, διαμήκης συνιστώσα ×
           λόγο ταχύτητας (όπως το knn_mean)· MLP ανά γείτονα (με την κωδικοποίηση της παρατήρησης) → βάρος,
           softmax στους έγκυρους → σταθμισμένος μέσος
  πύλη     g = σ(MLP[κωδικοποίηση, μέση ενσωμάτωση γειτόνων, πλήθος/k, διασπορά τελικών σημείων])· g = 0 χωρίς γείτονα
  έξοδος   g · μνήμη + (1 − g) · φυσική· Huber, εκπαίδευση και early stopping του phase3.train

Η μνήμη (bank) δεν αποθηκεύεται στο checkpoint: στην αξιολόγηση φορτώνεται του build αξιολόγησης (αλλαγή μνήμης,
χωρίς επανεκπαίδευση). Με --load_model η αρχιτεκτονική διαβάζεται από το checkpoint. Η εκπαίδευση αξιολογεί μόνο σε val.

    python phase5.py --train_build dataset/socal_2025-03_b19c45d7 --seed 0
    python phase5.py --train_build dataset/socal_2025-03_b19c45d7 --load_model reports/phase5_model/<tag>.pt \
        --eval_build dataset/houston_2025-03_7bfeb419
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import baselines as BL
import loader as LD
import phase3 as P3

VERSION = "phase5-v0.3"      # v0.3: --eval_from, --eval_memory_dir (step 4); v0.2: --shuffle_memory, --gate_off (mechanism checks, evaluation only)
S = P3.RES_SCALE


def memory_context(build, d, p, memory_dir):
    """(n, 5k + 2·PRED) float32 per window of the split d (prepared as p): neighbour indices into the bank (−1: none),
    speed ratio query/neighbour, d/250, Δcourse/22.5, ln ratio/ln 1.5, and the offset (p0 − CV) in the course
    frame (RES_SCALE units) that turns a neighbour's future into a correction on the CV."""
    import phase5_ceiling as C
    ix = np.load(Path(build) / memory_dir / "index.npz")
    bank_speed = np.load(Path(build) / memory_dir / "bank.npz")["speed"]
    wid = d["meta"]["window_id"].to_numpy()
    r = np.minimum(np.searchsorted(ix["window_id"], wid), len(ix["window_id"]) - 1)
    if not np.array_equal(ix["window_id"][r], wid):
        raise AssertionError(f"{build}/{memory_dir}: το ευρετήριο δεν έχει όλα τα παράθυρα του split")
    dth = (ix["th"][r] - p["th"] + np.pi) % (2 * np.pi) - np.pi
    if np.abs(dth).max(initial=0) > 1e-3:
        raise AssertionError("η πορεία του ευρετηρίου δεν ταιριάζει με του phase3.prepare")
    nb = ix["nb"][r]
    ok = nb >= 0
    ratio = np.where(ok, ix["speed"][r][:, None] / bank_speed[np.maximum(nb, 0)], 0.0)
    v = p["cv"][:, 1] - p["cv"][:, 0]
    p0 = v * (d["meta"]["p_age_s"].to_numpy(float) / 60.0)[:, None]
    off = P3.rot(p0[:, None, :] - p["cv"], p["th"]) / S
    cfg = C.CFG
    return np.concatenate([nb, ratio, ix["d"][r] / cfg["radius_m"], ix["dc"][r] / cfg["course_deg"],
                           ix["lr"][r] / np.log(cfg["speed_ratio"]), off.reshape(len(nb), -1)], axis=1).astype(np.float32)


def make_model(arch, pred=LD.PRED):
    import torch
    import torch.nn as nn
    H, k = arch["hidden"], arch["k"]

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.k = k
            self.phys = P3.make_net({"encoder": "tcn", "hidden": H, "n_ctx": 0})
            self.nbr = nn.Sequential(nn.Linear(pred * 2 + 3 + H, H), nn.ReLU(), nn.Linear(H, H), nn.ReLU())
            self.att = nn.Linear(H, 1)
            self.gate = nn.Sequential(nn.Linear(2 * H + 2, H), nn.ReLU(), nn.Linear(H, 1))
            self.register_buffer("bank", torch.zeros(0, pred, 2), persistent=False)
            self.gate_off = False                     # mechanism check: g = 0, the physics branch alone

        def set_bank(self, body):
            self.bank = torch.from_numpy(np.asarray(body, np.float32) / S).to(self.att.weight.device)

        def encode(self, x):
            n = self.phys
            h = n.inp(x.transpose(1, 2))
            for dil, conv in zip(P3.DILATIONS, n.convs):
                h = h + torch.relu(conv(nn.functional.pad(h, (2 * dil, 0))))
            return h[:, :, -1]

        def parts(self, x, c):
            B = len(x)
            h = self.encode(x)
            phys = self.phys.head(h).view(B, pred, 2)
            nb = c[:, :k].long()
            ratio = c[:, k:2 * k]
            f = c[:, 2 * k:5 * k].view(B, 3, k).transpose(1, 2)
            off = c[:, 5 * k:].view(B, pred, 2)
            valid = nb >= 0
            body = self.bank[nb.clamp(min=0)]
            body = torch.stack([body[..., 0] * ratio[..., None], body[..., 1]], dim=-1)
            R = body + off[:, None]
            e = self.nbr(torch.cat([R.flatten(2), f, h[:, None].expand(B, k, h.shape[1])], dim=-1))
            a = torch.softmax(self.att(e).squeeze(-1).masked_fill(~valid, -1e9), dim=1) * valid
            mem = (a[..., None, None] * R).sum(1)
            vf = valid.float()
            nv = vf.sum(1, keepdim=True).clamp(min=1)
            pooled = (e * vf[..., None]).sum(1) / nv
            ends = R[:, :, -1, :]
            mean_end = (ends * vf[..., None]).sum(1) / nv
            spread = ((((ends - mean_end[:, None]) ** 2).sum(-1) * vf).sum(1, keepdim=True) / nv).sqrt()
            g = torch.sigmoid(self.gate(torch.cat([h, pooled, vf.sum(1, keepdim=True) / k, spread], 1))).squeeze(1)
            g = g * valid.any(1)
            return phys, mem, torch.zeros_like(g) if self.gate_off else g

        def forward(self, x, c):
            phys, mem, g = self.parts(x, c)
            g = g[:, None, None]
            return g * mem + (1 - g) * phys
    return Model()


def gates(model, p, device, bs=8192):
    import torch
    model.eval()
    with torch.no_grad():
        return np.concatenate([model.parts(torch.from_numpy(p["x"][a:a + bs]).to(device),
                                           torch.from_numpy(p["c"][a:a + bs]).to(device))[2].cpu().numpy()
                               for a in range(0, len(p["x"]), bs)])


# variant hooks (phase5_agree.py); the defaults are this model, unchanged
V5 = {"version": VERSION, "prefix": "m5", "out_dir": "reports/phase5_model", "arch": {}, "make_model": make_model,
      "context": memory_context, "set_bank": lambda model, bank: model.set_bank(bank["body"]),
      "train_hook": None, "window_columns": None}


# ---------------------------------------------------------------------------
def main(argv=None, variant=None):
    V = variant or V5
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train_build", required=True)
    ap.add_argument("--manifest", default="vessel")
    ap.add_argument("--eval_build", default=None, help="προεπιλογή: το train_build")
    ap.add_argument("--eval_manifest", default=None, help="προεπιλογή: το manifest")
    ap.add_argument("--eval_split", default="val")
    ap.add_argument("--load_model", default=None, help="checkpoint: μόνο αξιολόγηση, αρχιτεκτονική από το αρχείο")
    ap.add_argument("--memory_dir", default="stageF", help="ευρετήριο μνήμης μέσα στο build (stageF_memory.py)")
    ap.add_argument("--eval_memory_dir", default=None, help="ευρετήριο μνήμης του build αξιολόγησης (προεπιλογή: του checkpoint)")
    ap.add_argument("--eval_from", default=None, help="μόνο παράθυρα αξιολόγησης με t0 από αυτήν την ημερομηνία (UTC)")
    ap.add_argument("--shuffle_memory", action="store_true", help="έλεγχος μηχανισμού, μόνο με --load_model: κάθε "
                    "παράθυρο παίρνει τους γείτονες (και τα χαρακτηριστικά τους) ενός τυχαίου άλλου παραθύρου")
    ap.add_argument("--gate_off", action="store_true", help="έλεγχος μηχανισμού, μόνο με --load_model: g = 0 (μόνο φυσική)")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--lr_patience", type=int, default=3)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out_dir", default=V["out_dir"])
    a = ap.parse_args(argv)
    a.no_cv, a.loss = False, "huber"                       # phase3.train reads these; fixed for this model
    eb, em = a.eval_build or a.train_build, a.eval_manifest or a.manifest
    if not a.load_model and a.eval_split != "val":
        sys.exit("η εκπαίδευση αξιολογεί μόνο σε val· τα test θέλουν --load_model (χωριστό βήμα)")
    if (a.shuffle_memory or a.gate_off) and not a.load_model:
        sys.exit("--shuffle_memory / --gate_off είναι έλεγχοι αξιολόγησης: θέλουν --load_model")
    if not a.load_model and Path(a.train_build).name.startswith("sf_"):
        sys.exit("sf: καθαρό test, καμία εκπαίδευση πάνω του")
    import torch
    import phase5_ceiling as C
    dev = BL.device_info(torch)
    device = dev["device"]
    if a.load_model:
        ck = torch.load(a.load_model, map_location=device)
        arch, seed = ck["arch"], ck["args"]["seed"]
        model = V["make_model"](arch).to(device)
        model.load_state_dict(ck["state"])
    else:
        arch, seed = {"hidden": a.hidden, "k": C.CFG["k"], "memory_dir": a.memory_dir, **V["arch"]}, a.seed
    tag = a.tag or (f"{V['prefix']}_{Path(a.train_build).name}_{Path(eb).name}_{em}_{a.eval_split}_s{seed}"
                    + (f"_h{arch['hidden']}" if arch["hidden"] != 128 else "")
                    + (f"_{arch['memory_dir']}" if arch["memory_dir"] != "stageF" else "")
                    + ("_shufmem" if a.shuffle_memory else "") + ("_gateoff" if a.gate_off else "")
                    + (f"_mem{a.eval_memory_dir}" if a.eval_memory_dir else "")
                    + (f"_from{pd.Timestamp(a.eval_from):%Y%m%d}" if a.eval_from else ""))
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(f"[phase5] {tag} | συσκευή: {device}" + (f" ({dev['gpu']})" if dev["gpu"] else " — ΧΩΡΙΣ GPU"))

    sd_e = BL.shore_dir_of(eb)
    x_ev = LD.load_rows(eb, sd_e)
    ev = LD.load_split(eb, em, a.eval_split, x=x_ev)
    if a.eval_from:
        ev = C.subset(ev, C.window_t0(eb, ev["meta"]["window_id"].to_numpy()) >= C.minutes(a.eval_from))
    res = {"tag": tag, "versions": {"phase5": VERSION, "model": V["version"], "phase3": P3.PHASE3_VERSION, "baselines": BL.BASELINES_VERSION,
                                    "loader": LD.LOADER_VERSION, "phase5_ceiling": C.VERSION,
                                    "python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
                                    "torch": torch.__version__},
           "args": {**vars(a), "seed": seed}, "arch": arch, "device": dev,
           "eval": {"build": eb, "manifest": em, "split": a.eval_split, "shore_dir": sd_e}}
    try:
        res["commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        res["commit"] = None

    if a.load_model:
        res["model_path"], res["n_params"] = a.load_model, ck["n_params"]
    else:
        tr = LD.load_split(a.train_build, a.manifest, "train", x=BL.train_rows(a.train_build, eb, x_ev))
        esm = BL._hash01(tr["meta"]["mmsi"].to_numpy()) < 0.1          # same early-stopping vessels as phase3
        if esm.all() or not esm.any():
            sys.exit("το train δεν χωρίζεται σε εκπαίδευση και early stopping (κανένα ή όλα τα πλοία στο 10%)")
        p = P3.prepare(tr)
        p["c"] = V["context"](a.train_build, tr, p, arch["memory_dir"])
        tr_p, es_p = ({k: v[m] for k, v in p.items()} for m in (~esm, esm))
        hook = V["train_hook"](tr_p, arch, a.seed) if V["train_hook"] else {}      # training windows only
        print(f"  εκπαίδευση: {len(tr_p['x']):,} παράθυρα | early stopping: {len(es_p['x']):,} | "
              f"με γείτονα: {(tr_p['c'][:, 0] >= 0).mean():.1%}")
        model = V["make_model"](arch).to(device)
        V["set_bank"](model, np.load(Path(a.train_build) / arch["memory_dir"] / "bank.npz"))
        model, info = P3.train(model, tr_p, es_p, a, device)
        res["train"] = {**info, **hook, "n_train": int(len(tr_p["x"])), "n_early_stop": int(len(es_p["x"]))}
        res["model_path"] = str(out / f"{tag}.pt")
        res["n_params"] = sum(q.numel() for q in model.parameters())
        torch.save({"state": model.state_dict(), "arch": arch, "args": res["args"], "n_params": res["n_params"],
                    "version": V["version"]}, res["model_path"])
    print(f"  παράμετροι: {res['n_params']:,}")

    mdir = a.eval_memory_dir or arch["memory_dir"]
    bank = np.load(Path(eb) / mdir / "bank.npz")
    V["set_bank"](model, bank)                                              # memory of the evaluation region
    res["memory"] = {"build": eb, "dir": mdir, "bank_windows": int(len(bank["window_id"])),
                     "meta": json.loads((Path(eb) / mdir / "stageF_meta.json").read_text(encoding="utf-8"))}
    pv = P3.prepare(ev)
    pv["c"] = V["context"](eb, ev, pv, mdir)
    if a.shuffle_memory:                                  # neighbour block of another window, own offset (p0 − CV)
        k5 = 5 * arch["k"]
        pv["c"][:, :k5] = pv["c"][np.random.default_rng(seed).permutation(len(pv["c"])), :k5]
    model.gate_off = a.gate_off
    pred = P3.predict(P3.net_fn(model, device), pv)
    g = gates(model, pv, device)
    ade, fde = BL.errors(pred, ev["fut"])
    res["metrics"] = BL.metrics(ade, fde, ev["meta"])
    meta = ev["meta"]
    w = pd.DataFrame({"window_id": meta["window_id"].to_numpy(), "mmsi": meta["mmsi"].to_numpy(),
                      "tier_cv": meta["tier_cv"].to_numpy(), "headline": meta["headline"].to_numpy(),
                      "fde": fde, "ade": ade, "g": g, "n_nb": (pv["c"][:, :arch["k"]] >= 0).sum(1),
                      **(V["window_columns"](model, pv, device) if V["window_columns"] else {})})
    hw = w[w["headline"] == 1]
    res["gate"] = {t: {"n": int(len(v)), "coverage": round(float((v["n_nb"] > 0).mean()), 4),
                       "g_mean": round(float(v["g"].mean()), 4),
                       "g_mean_covered": round(float(v.loc[v["n_nb"] > 0, "g"].mean()), 4) if (v["n_nb"] > 0).any() else None}
                   for t, v in [("headline", hw)] + list(hw.groupby("tier_cv"))}
    BL.print_metrics(tag, res["metrics"])
    for t, v in res["gate"].items():
        print(f"  πύλη {t:<9} n={v['n']:>8,} κάλυψη {v['coverage']:.0%} | g {v['g_mean']:.3f} (καλυμμένα {v['g_mean_covered']})")
    w.to_parquet(out / f"{tag}_windows.parquet", index=False)
    (out / f"{tag}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"[phase5] → {out / (tag + '.json')}")
    return res


if __name__ == "__main__":
    main()
