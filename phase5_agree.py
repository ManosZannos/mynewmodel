#!/usr/bin/env python3
"""
phase5_agree.py — παραλλαγή του phase5.py (spec §12.15): η πύλη και η προσοχή βλέπουν πόσο ταιριάζει το παρελθόν
κάθε γείτονα με το παρελθόν του query, και η εκπαίδευση βλέπει αλλοιωμένη μνήμη.

  ασυμφωνία  m_j = RMS (στα σημεία που υπάρχουν και στα δύο) της διαφοράς ανάμεσα στο παρελθόν του γείτονα j
             (bank past του stageF v0.3, διαμήκης συνιστώσα × λόγο ταχύτητας, όπως το μέλλον) και στο παρελθόν
             του query, και τα δύο στο πλαίσιο της πορείας από τη θέση στο t0
  προσοχή    το MLP ανά γείτονα παίρνει και το m_j
  πύλη       g = σ(MLP[ό,τι στο phase5.py, σταθμισμένος με την προσοχή μέσος του m_j, ελάχιστο m_j])
  αλλοίωση   στην εκπαίδευση, το CORRUPT των καλυμμένων παραθύρων του train παίρνει τους γείτονες (και τα
             χαρακτηριστικά τους) ενός τυχαίου άλλου καλυμμένου παραθύρου, όπως το --shuffle_memory· όχι στο early stopping

Ίδια CLI, εκπαίδευση και αξιολόγηση με το phase5.py (tag m5a_, φάκελος reports/phase5_agree). Θέλει stageF v0.3.

    python phase5_agree.py --train_build dataset/socal_2025-03_b19c45d7 --seed 0
    python phase5_agree.py --train_build dataset/socal_2025-03_b19c45d7 --load_model reports/phase5_agree/<tag>.pt \
        --eval_build dataset/houston_2025-03_7bfeb419 --shuffle_memory
"""
from __future__ import annotations

import sys

import numpy as np

import loader as LD
import phase5 as P5
import phase5_ceiling as C

VERSION = "phase5-agree-v0.1"
CORRUPT = 0.25                      # fixed in advance (spec §12.15), not tuned
S = P5.S


def memory_context(build, d, p, memory_dir):
    """phase5.memory_context, then the query's observed past in the course frame (RES_SCALE units, OBS × 2)
    and its availability (OBS)."""
    c = P5.memory_context(build, d, p, memory_dir)
    v = p["cv"][:, 1] - p["cv"][:, 0]
    p0 = v * (d["meta"]["p_age_s"].to_numpy(float) / 60.0)[:, None]
    past, ok = C.past_frame(d["pos"], d["obs"], p0, p["th"])
    return np.concatenate([c, past.reshape(len(c), -1) / S, ok], axis=1).astype(np.float32)


def make_model(arch, pred=LD.PRED):
    import torch
    import torch.nn as nn
    H, k, T = arch["hidden"], arch["k"], LD.OBS
    Base = type(P5.make_model(arch, pred))

    class Model(Base):
        def __init__(self):
            super().__init__()
            self.nbr = nn.Sequential(nn.Linear(pred * 2 + 4 + H, H), nn.ReLU(), nn.Linear(H, H), nn.ReLU())
            self.gate = nn.Sequential(nn.Linear(2 * H + 4, H), nn.ReLU(), nn.Linear(H, 1))
            self.register_buffer("bank_past", torch.zeros(0, T, 2), persistent=False)
            self.register_buffer("bank_ok", torch.zeros(0, T), persistent=False)
            self.last_mis = None

        def set_bank(self, bank):
            if "past" not in bank:
                sys.exit("η μνήμη δεν έχει past: ξανατρέξε το stageF_memory.py (v0.3)")
            super().set_bank(bank["body"])
            dev = self.att.weight.device
            self.bank_past = torch.from_numpy(np.asarray(bank["past"], np.float32) / S).to(dev)
            self.bank_ok = torch.from_numpy(np.asarray(bank["past_ok"], np.float32)).to(dev)

        def mismatch(self, c):
            """(B, k) RMS distance (RES_SCALE units) between each neighbour's past and the query's past."""
            B = len(c)
            nb, ratio = c[:, :k].long().clamp(min=0), c[:, k:2 * k]
            a = 5 * k + 2 * pred
            qp, qok = c[:, a:a + 2 * T].view(B, T, 2), c[:, a + 2 * T:a + 3 * T]
            npast = self.bank_past[nb]
            npast = torch.stack([npast[..., 0] * ratio[..., None], npast[..., 1]], dim=-1)
            ok = self.bank_ok[nb] * qok[:, None]
            se = ((npast - qp[:, None]) ** 2).sum(-1)
            return torch.sqrt((se * ok).sum(-1) / ok.sum(-1).clamp(min=1))

        def physics(self, h, c):
            """Physics branch from the trajectory encoding (a variant with its own context overrides this)."""
            return self.phys.head(h).view(len(h), pred, 2)

        def parts(self, x, c):
            B = len(x)
            h = self.encode(x)
            phys = self.physics(h, c)
            nb = c[:, :k].long()
            ratio = c[:, k:2 * k]
            f = c[:, 2 * k:5 * k].view(B, 3, k).transpose(1, 2)
            off = c[:, 5 * k:5 * k + 2 * pred].view(B, pred, 2)
            valid = nb >= 0
            body = self.bank[nb.clamp(min=0)]
            body = torch.stack([body[..., 0] * ratio[..., None], body[..., 1]], dim=-1)
            R = body + off[:, None]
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
    """Training windows only: a fraction of the covered windows get the neighbour block (indices and retrieval
    features, as --shuffle_memory) of a random covered window; their own offset and past stay. In place."""
    k5 = 5 * arch["k"]
    c = p["c"]
    cov = np.flatnonzero(c[:, 0] >= 0)
    rng = np.random.default_rng(seed)
    pick = rng.choice(cov, int(round(arch["corrupt"] * len(cov))), replace=False)
    c[pick, :k5] = c[rng.choice(cov, len(pick)), :k5]
    print(f"  αλλοίωση μνήμης: {len(pick):,} από {len(cov):,} καλυμμένα παράθυρα του train")
    return {"corrupted": int(len(pick)), "covered": int(len(cov))}


def window_columns(model, p, device, bs=8192):
    """Per window: attention-weighted past mismatch (m)."""
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for a in range(0, len(p["x"]), bs):
            model.parts(torch.from_numpy(p["x"][a:a + bs]).to(device), torch.from_numpy(p["c"][a:a + bs]).to(device))
            out.append(model.last_mis.cpu().numpy() * S)
    return {"mis": np.concatenate(out)}


VARIANT = {"version": VERSION, "prefix": "m5a", "out_dir": "reports/phase5_agree", "arch": {"corrupt": CORRUPT},
           "make_model": make_model, "context": memory_context, "set_bank": lambda model, bank: model.set_bank(bank),
           "train_hook": corrupt, "window_columns": window_columns}


def main(argv=None):
    return P5.main(argv, VARIANT)


if __name__ == "__main__":
    main()
