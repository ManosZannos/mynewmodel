#!/usr/bin/env python3
"""
phase5_frenet_lf.py — παραλλαγή του phase5_frenet.py (spec §12.28): κάθε γείτονας δίνει δύο υποψήφιους, το μέλλον
του μεταφερμένο ως μετατόπιση στο πλαίσιο της πορείας μας (L, phase5_agree) και κατά μήκος της δικής του διαδρομής
(F, phase5_frenet). Η προσοχή διαλέγει ανάμεσα στους 2k υποψήφιους, με μια σημαία πλαισίου (0 = L, 1 = F) στην
είσοδο του MLP ανά υποψήφιο.

Λόγος (§12.27): το F κέρδισε συνολικά αλλά χειροτέρεψε τα καλυμμένα easy (ευθεία πορεία, όπου η δική μας πορεία
είναι η καλύτερη πληροφορία). Με τους δύο υποψήφιους το μοντέλο μπορεί να κρατά το L στην ευθεία και το F στις στροφές.

Ίδια με το phase5_frenet.py: context (rel.npz του stageF_rel.py), ασυμφωνία παρελθόντος (ίδια για τους δύο
υποψήφιους ενός γείτονα), πύλη (πλήθος / k, διασπορά των τελικών σημείων όλων των υποψηφίων, σταθμισμένη ασυμφωνία,
ελάχιστη ασυμφωνία), αλλοίωση, υπερπαράμετροι, εκπαίδευση, έλεγχοι μηχανισμού. Tag m5b_, φάκελος
reports/phase5_frenet_lf. Κρίση: phase5_frenet.py --judge (ίδιος κανόνας) με τα windows του m5b.

    python phase5_frenet_lf.py --train_build dataset/socal_2025-03_b19c45d7 --seed 0
    python phase5_frenet_lf.py --train_build dataset/socal_2025-03_b19c45d7 --load_model reports/phase5_frenet_lf/<tag>.pt \
        --eval_build dataset/houston_2025-03_7bfeb419
"""
from __future__ import annotations

import loader as LD
import phase5 as P5
import phase5_agree as A
import phase5_frenet as PF

VERSION = "phase5-frenet-lf-v0.1"


def make_model(arch, pred=LD.PRED):
    import torch
    import torch.nn as nn
    H, k = arch["hidden"], arch["k"]
    Base = type(PF.make_model(arch, pred))

    class Model(Base):
        def __init__(self):
            super().__init__()
            self.nbr = nn.Sequential(nn.Linear(pred * 2 + 5 + H, H), nn.ReLU(), nn.Linear(H, H), nn.ReLU())

        def candidates(self, c):
            """(B, 2k, PRED, 2): the k neighbours moved as L (agree), then the same k moved as F (frenet), RES_SCALE
            units relative to the t0 position (without the CV offset)."""
            nb = c[:, :k].long().clamp(min=0)
            ratio = c[:, k:2 * k]
            body = self.bank[nb]
            L = torch.stack([body[..., 0] * ratio[..., None], body[..., 1]], dim=-1)
            return torch.cat([L, self.transplant(c, nb, ratio)], 1)

        def parts(self, x, c):
            B = len(x)
            h = self.encode(x)
            phys = self.physics(h, c)
            valid = c[:, :k] >= 0
            f = c[:, 2 * k:5 * k].view(B, 3, k).transpose(1, 2)
            off = c[:, 5 * k:5 * k + 2 * pred].view(B, pred, 2)
            R = self.candidates(c) + off[:, None]
            mis = self.mismatch(c) * valid
            v2, f2, m2 = torch.cat([valid, valid], 1), torch.cat([f, f], 1), torch.cat([mis, mis], 1)
            frame = torch.cat([torch.zeros_like(mis), torch.ones_like(mis)], 1)
            e = self.nbr(torch.cat([R.flatten(2), f2, m2[..., None], frame[..., None],
                                    h[:, None].expand(B, 2 * k, h.shape[1])], dim=-1))
            a = torch.softmax(self.att(e).squeeze(-1).masked_fill(~v2, -1e9), dim=1) * v2
            mem = (a[..., None, None] * R).sum(1)
            vf = v2.float()
            nv = vf.sum(1, keepdim=True).clamp(min=1)
            pooled = (e * vf[..., None]).sum(1) / nv
            ends = R[:, :, -1, :]
            mean_end = (ends * vf[..., None]).sum(1) / nv
            spread = ((((ends - mean_end[:, None]) ** 2).sum(-1) * vf).sum(1, keepdim=True) / nv).sqrt()
            mis_att = (a * m2).sum(1, keepdim=True)
            mis_min = mis.masked_fill(~valid, 1e9).min(1, keepdim=True).values * valid.any(1, keepdim=True)
            g = torch.sigmoid(self.gate(torch.cat([h, pooled, valid.float().sum(1, keepdim=True) / k, spread,
                                                   mis_att, mis_min], 1))).squeeze(1)
            g = g * valid.any(1)
            self.last_mis = mis_att.squeeze(1)
            self.last_frame = (a * frame).sum(1)                 # attention mass on the F candidates
            return phys, mem, torch.zeros_like(g) if self.gate_off else g
    return Model()


def window_columns(model, p, device, bs=8192):
    """Per window: attention-weighted past mismatch (m) and the attention mass on the F candidates (0 without
    neighbours)."""
    import numpy as np
    import torch
    model.eval()
    mis, fr = [], []
    with torch.no_grad():
        for a in range(0, len(p["x"]), bs):
            model.parts(torch.from_numpy(p["x"][a:a + bs]).to(device), torch.from_numpy(p["c"][a:a + bs]).to(device))
            mis.append(model.last_mis.cpu().numpy() * P5.S)
            fr.append(model.last_frame.cpu().numpy())
    return {"mis": np.concatenate(mis), "att_F": np.concatenate(fr)}


VARIANT = {"version": VERSION, "prefix": "m5b", "out_dir": "reports/phase5_frenet_lf",
           "arch": {"corrupt": A.CORRUPT, "transplant": "L+F"}, "make_model": make_model, "context": PF.memory_context,
           "set_bank": lambda model, bank: model.set_bank(bank), "train_hook": PF.corrupt, "window_columns": window_columns}


def main(argv=None):
    return P5.main(argv, VARIANT)


if __name__ == "__main__":
    main()
