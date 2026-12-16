#!/usr/bin/env python3
"""Synthetic tests for phase5_ceiling.py and stageF_memory.py (spec §12.11–12.13). Tests with 'torch' in the name need torch (server only)."""
from __future__ import annotations
import json, shutil, sys, tempfile, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import loader as LD
import phase5_ceiling as C
import stageD_field as D
import stageF_memory as F
from test_loader import _track
from test_stageD import _build, _bend


def _states(tracks):
    x = pd.concat(tracks, ignore_index=True).sort_values(["mmsi", "t"], kind="mergesort").reset_index(drop=True)
    x["tm"] = ((x["t"] - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(minutes=1)).astype(np.int64)
    import stageB_manifests as SB
    w = SB.build_windows(x, SB.DEFAULTS)
    w = w[w["eligible"] == 1].reset_index(drop=True)
    return x, w, C.states(x, w)


def test_states_match_stageD_window_state():
    """Position at t0, course and speed are those of the polar field (stageD_field.window_state)."""
    x, w, s = _states([_track(1, 40, turn_deg_per_min=2.0), _track(2, 40, lat0=33.1, speed_kn=6.0)])
    ref = D.window_state(x, w)
    assert np.allclose(s["lat"], ref["lat"]) and np.allclose(s["lon"], ref["lon"])
    assert np.allclose(s["speed"], ref["speed"])
    assert np.allclose((90.0 - np.degrees(s["th"])) % 360.0, ref["course"])


def test_body_frame_roundtrip():
    """The stored future, rotated back from the course frame and moved to the t0 position, is the loader target."""
    x, w, s = _states([_track(1, 40, turn_deg_per_min=3.0)])
    back = C.P3.rot(s["body"], -s["th"]) + s["p0"][:, None, :]
    assert np.allclose(back, s["fut"], atol=1e-6)
    assert (s["body"][:, -1, 0] > 0).all(), "μπροστά = +x στο πλαίσιο της πορείας"


def test_neighbours_filters_and_k():
    """Only candidates within radius, course and speed limits, never the same vessel, at most k per query,
    nearest first."""
    rng = np.random.default_rng(0)
    n = 200
    mem = {"xy": rng.uniform(-400, 400, (n, 2)), "th": np.radians(rng.uniform(-40, 40, n)),
           "speed": 300.0 * np.exp(rng.uniform(-0.6, 0.6, n)), "mmsi": rng.integers(1, 50, n)}
    q = {"xy": np.zeros((1, 2)), "th": np.zeros(1), "speed": np.array([300.0]), "mmsi": np.array([7])}
    cfg = {**C.CFG, "k": 5}
    qi, mj = C.neighbours(q, mem, cfg)
    assert len(qi) == 5 and (qi == 0).all()
    d = np.linalg.norm(mem["xy"][mj], axis=1)
    assert (d <= 250).all() and (np.abs(np.degrees(mem["th"][mj])) <= 22.5).all()
    assert (np.abs(np.log(mem["speed"][mj] / 300.0)) <= np.log(1.5) + 1e-12).all() and (mem["mmsi"][mj] != 7).all()
    ok = ((np.linalg.norm(mem["xy"], axis=1) <= 250) & (np.abs(np.degrees(mem["th"])) <= 22.5)
          & (np.abs(np.log(mem["speed"] / 300.0)) <= np.log(1.5)) & (mem["mmsi"] != 7))
    sc = C.score(q, mem, np.zeros(n, int), np.arange(n))
    assert set(mj) == set(np.flatnonzero(ok)[np.argsort(sc[ok])[:5]]), "όχι οι 5 καλύτεροι"


def test_neighbours_cross_cell_edges():
    """A candidate 10 m away but in the next 250 m cell is found (3x3 cell search)."""
    mem = {"xy": np.array([[249.0 + 10.0, 0.0]]), "th": np.zeros(1), "speed": np.array([300.0]), "mmsi": np.array([1])}
    q = {"xy": np.array([[249.0, 0.0]]), "th": np.zeros(1), "speed": np.array([300.0]), "mmsi": np.array([2])}
    qi, mj = C.neighbours(q, mem, C.CFG)
    assert list(qi) == [0] and list(mj) == [0]


def test_memory_gap_keeps_only_the_past():
    """--memory_gap_h: a memory window is used only if its future ended >= gap before the query's t0; an
    overlapping window of another vessel (convoy) is dropped. Without a gap both are used (v0.1 behaviour)."""
    mem = {"xy": np.zeros((3, 2)), "th": np.zeros(3), "speed": np.full(3, 300.0), "mmsi": np.array([1, 2, 3]),
           "t_end": np.array([990, 1005, 1000 - 24 * 60])}
    q = {"xy": np.zeros((1, 2)), "th": np.zeros(1), "speed": np.array([300.0]), "mmsi": np.array([9]),
         "t0": np.array([1000])}
    assert set(C.neighbours(q, mem, C.CFG)[1]) == {0, 1, 2}
    assert set(C.neighbours(q, mem, C.CFG, gap_min=0)[1]) == {0, 2}
    assert set(C.neighbours(q, mem, C.CFG, gap_min=24 * 60)[1]) == {2}


def test_states_times():
    """t0 = the last observed minute, t_end = the last future minute (loader rows)."""
    x, w, s = _states([_track(1, 40)])
    assert (s["t0"] == w["t_start"].to_numpy() + C.LD.OBS - 1).all()
    assert (s["t_end"] == s["t0"] + C.LD.PRED).all()


def test_knn_mean_rotates_and_scales():
    """A memory vessel sailing east at speed v; a query sailing north at 2v in the same place (course limit off):
    knn_mean = the memory future turned to north and twice as long."""
    _, _, m = _states([_track(1, 40, speed_kn=5.0)])
    q = {k: (v[:1].copy() if isinstance(v, np.ndarray) else v) for k, v in m.items()}
    q["th"], q["speed"], q["mmsi"] = np.array([np.pi / 2]), m["speed"][:1] * 2, np.array([99])
    q["p0"] = np.zeros((1, 2))
    pred, best = C.knn_predict(q, m, np.zeros(1, int), np.array([0]), q["cv"])
    end = m["body"][0, -1, 0] * 2
    assert np.allclose(pred[0, -1], [0.0, end], atol=1e-6), pred[0, -1]


def test_no_neighbour_falls_back_to_cv():
    _, _, m = _states([_track(1, 40)])
    q = {k: (v[:1].copy() if isinstance(v, np.ndarray) else v) for k, v in m.items()}
    pred, best = C.knn_predict(q, m, np.zeros(0, int), np.zeros(0, int), q["cv"])
    assert np.allclose(pred, q["cv"]) and np.isnan(best).all()


def test_cluster_bootstrap_ci():
    """CI around the true mean, and wider when windows of one vessel are correlated than when they are not."""
    rng = np.random.default_rng(0)
    m = np.repeat(np.arange(50), 20)
    d_vessel = np.repeat(rng.normal(-5, 10, 50), 20) + rng.normal(0, 1, 1000)
    lo, hi = C.boot_ci(d_vessel, m, B=500)
    assert lo < d_vessel.mean() < hi and hi - lo > 4
    lo2, hi2 = C.boot_ci(rng.normal(-5, 1, 1000), np.arange(1000), B=500)
    assert hi2 - lo2 < 0.5


def test_knn_vs_model_paired_per_seed():
    """Per tier: difference knn_mean - model for each seed (mean over the tier's windows), mean, SE, z (spec §12.12)."""
    df = pd.DataFrame({"tier_cv": ["hard"] * 4 + ["easy"] * 2, "fde_knn_mean": [100.0, 200, 300, 400, 10, 10],
                       "fde_m0_s0": [200.0, 300, 400, 500, 5, 5], "fde_m0_s1": [150.0, 250, 350, 450, 5, 5],
                       "fde_m0_s2": [190.0, 270, 380, 480, 5, 5]})
    r = C.knn_vs(df, "m0")
    h = r["hard"]
    assert np.allclose(h["diffs"], [-100.0, -50.0, -80.0]) and np.isclose(h["mean"], -230 / 3)
    se = np.std([-100.0, -50.0, -80.0], ddof=1) / np.sqrt(3)
    assert np.isclose(h["se"], se) and np.isclose(h["z"], (-230 / 3) / se)
    assert np.allclose(r["easy"]["diffs"], [5.0] * 3) and set(r) == {"all", "easy", "hard"}


def test_gate_three_of_four():
    ok = {"coverage": True, "best_hard": True, "easy_busy": True}
    bad = {**ok, "easy_busy": False}
    assert C.gate([ok, ok, ok, bad])["pass"] and not C.gate([ok, ok, bad, bad])["pass"]


def test_refuses_test_split_and_sf():
    for argv, msg in ((["--build", "dataset/socal_x", "--split", "test"], "test"),
                      (["--build", "dataset/sf_2025-03_abc"], "sf")):
        try:
            C.main(argv)
        except SystemExit as e:
            assert msg in str(e), e
        else:
            raise AssertionError(f"δεν σταμάτησε: {argv}")


def _lane_build(d):
    """Train vessels 1-3 and val vessel 4 on one bending lane; val vessel 5 alone and straight, far away."""
    tracks = [_bend(m, 32.999 + 0.0002 * m) for m in (1, 2, 3)] + [_bend(4, 32.9995), _track(5, 60, lat0=34.0)]
    _build(d, tracks)
    w = pd.read_csv(d / "stageB" / "windows.csv.gz")
    w["headline"] = 1
    w.to_csv(d / "stageB" / "windows.csv.gz", index=False)
    D.main([str(d), "--skip_land"])


def test_end_to_end_without_models():
    """Files -> JSON: memory only from train vessels outside early stopping; val vessels on the same lane as the
    train vessels get neighbours and beat the CV where the lane bends; a val vessel elsewhere falls back to CV."""
    d = Path(tempfile.mkdtemp())
    try:
        _lane_build(d)
        r = C.main(["--build", str(d), "--out_dir", str(d / "out")])
        df = pd.read_parquet(d / "out" / f"{r['tag']}.parquet")
        assert set(df["mmsi"]) == {4, 5} and r["memory"]["n_vessels"] <= 3
        assert (BL_hash := C.BL._hash01(np.array(r["memory"]["mmsi"]))).min() >= 0.1, BL_hash
        assert df.loc[df["mmsi"] == 5, "n_nb"].eq(0).all() and np.allclose(df.loc[df["mmsi"] == 5, "fde_knn_mean"],
                                                                            df.loc[df["mmsi"] == 5, "fde_cv"])
        v4 = df[df["mmsi"] == 4]
        assert (v4["n_nb"] > 0).all() and v4["fde_knn_mean"].mean() < v4["fde_cv"].mean()
        assert r["criteria"] is None, "χωρίς τελικό μοντέλο δεν κρίνεται η πύλη"
        assert json.loads((d / "out" / f"{r['tag']}.json").read_text(encoding="utf-8"))["version"] == C.VERSION
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _stageF(d, later=pd.Timedelta(days=2), argv=()):
    """Lane build where val vessel 4 sails the lane `later` after the train vessels; stage F on it."""
    tracks = [_bend(m, 32.999 + 0.0002 * m) for m in (1, 2, 3)] + [_bend(4, 32.9995), _track(5, 60, lat0=34.0)]
    tracks[3]["t"] = tracks[3]["t"] + later
    _build(d, tracks)
    D.main([str(d), "--skip_land"])
    meta = F.main([str(d), *argv])
    return meta, np.load(d / "stageF" / "index.npz"), np.load(d / "stageF" / "bank.npz")


def test_stageF_index_matches_ceiling():
    """Every manifest window is a query; the funnels close; the bank is train vessels outside early stopping;
    neighbours obey the 24 h gap, never the same vessel, and equal phase5_ceiling.neighbours."""
    d = Path(tempfile.mkdtemp())
    try:
        meta, ix, bank = _stageF(d)
        t = LD._read_tab(d / "stageB" / "targets_vessel.parquet")
        assert np.array_equal(ix["window_id"], np.sort(t["window_id"].to_numpy()))
        f = meta["funnel"]
        assert f["train_windows"] == f["memory"] + f["dropped_early_stop"] and f["memory"] == len(bank["window_id"])
        assert f["queries"] == f["with_neighbour"] + f["without_neighbour"] == len(ix["window_id"])
        train = set(t.loc[t["split"] == "train", "mmsi"])
        assert set(bank["mmsi"]) <= train and (C.BL._hash01(bank["mmsi"]) >= 0.1).all()
        nb, ok = ix["nb"], ix["nb"] >= 0
        qm = np.repeat(ix["mmsi"][:, None], nb.shape[1], 1)
        assert (bank["mmsi"][nb[ok]] != qm[ok]).all()
        qt = np.repeat(ix["t0"][:, None], nb.shape[1], 1)
        assert (bank["t_end"][nb[ok]] + 24 * 60 <= qt[ok]).all()
        v4 = ix["mmsi"] == 4
        assert ok[v4].any(axis=1).all() and not ok[ix["mmsi"] == 5].any(), "vessel 4 (2 days later) has neighbours"
        x = LD.load_rows(str(d), C.BL.shore_dir_of(str(d)))
        w = C.split_windows(str(d), "vessel", "train")
        m = C.states(x, w[C.BL._hash01(w["mmsi"].to_numpy()) >= 0.1].reset_index(drop=True))
        wq = C.split_windows(str(d), "vessel", "val")
        q = C.states(x, wq, m["ref_lat"])
        qi, mj = C.neighbours(q, m, gap_min=24 * 60)
        rows = np.searchsorted(ix["window_id"], wq["window_id"].to_numpy())
        for i in range(len(wq)):
            assert list(bank["window_id"][nb[rows[i]][ok[rows[i]]]]) == list(m_ids := w.loc[C.BL._hash01(
                w["mmsi"].to_numpy()) >= 0.1, "window_id"].to_numpy()[mj[qi == i]]), (i, m_ids)
        assert np.allclose(bank["body"], m["body"], atol=1e-3) and meta["version"] == F.VERSION
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_stageF_same_time_lane_is_excluded_by_gap():
    """Vessel 4 sails the lane 2 h after the train vessels: no neighbour with the 24 h gap, neighbours with gap 0,
    all of them ended before its t0."""
    d = Path(tempfile.mkdtemp())
    try:
        meta, ix, _ = _stageF(d, later=pd.Timedelta(hours=2))
        assert meta["funnel"]["with_neighbour"] == 0
        F.main([str(d), "--gap_h", "0", "--out_name", "stageF_gap0"])
        ix0, bank0 = np.load(d / "stageF_gap0" / "index.npz"), np.load(d / "stageF_gap0" / "bank.npz")
        ok = ix0["nb"] >= 0
        assert ok[ix0["mmsi"] == 4].any(axis=1).all() and (bank0["t_end"][ix0["nb"][ok]] <= np.repeat(ix0["t0"][:, None], ok.shape[1], 1)[ok]).all()
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_torch_checkpoints_per_window():
    """phase3.py checkpoints are read with their own architecture and context; an untrained net is exactly the CV,
    so its per-window FDE equals fde_cv; one column per seed, and the criteria are judged."""
    import phase3 as P3
    d = Path(tempfile.mkdtemp())
    try:
        _lane_build(d)
        cols = pd.read_parquet(d / "stageD" / "field.parquet").columns
        for name, ch in (("m0", []), ("final", ["habit"])):
            for s in (0, 1):
                arch = {"encoder": "tcn", "hidden": 8, "no_cv": False, "no_rotate": False, "channels": ch,
                        "shuffle_train": False, "loss": "huber", "field_dir": "stageD",
                        "n_ctx": len(P3.field_columns(ch, cols))}
                P3.save_checkpoint(d / f"{name}_s{s}.pt", P3.make_net(arch), arch, {"seed": s})
        r = C.main(["--build", str(d), "--out_dir", str(d / "out"), "--m0", str(d / "m0_s?.pt"),
                    "--final", str(d / "final_s?.pt")])
        df = pd.read_parquet(d / "out" / f"{r['tag']}.parquet")
        assert r["seeds"] == {"m0": [0, 1], "final": [0, 1]} and {"fde_final_s0", "fde_final_s1"} <= set(df.columns)
        assert np.allclose(df["fde_final"], df["fde_cv"], atol=1e-3) and np.allclose(df["fde_m0"], df["fde_cv"], atol=1e-3)
        assert r["criteria"] is not None and set(r["criteria"]) >= {"coverage", "best_hard", "easy_busy"}
        assert len(r["knn_vs"]["m0"]["all"]["diffs"]) == 2 and set(r["knn_vs"]) == {"m0", "final"}
    finally:
        shutil.rmtree(d, ignore_errors=True)



def _model_build(d, later=pd.Timedelta(days=2)):
    """Lane build + stage F (24 h gap) + the val split arrays of phase5.py."""
    import phase5 as P5
    _stageF(d, later)
    x = LD.load_rows(str(d), C.BL.shore_dir_of(str(d)))
    ev = LD.load_split(str(d), "vessel", "val", x=x)
    p = C.P3.prepare(ev)
    p["c"] = P5.memory_context(str(d), ev, p, "stageF")
    return P5, ev, p


def test_torch_uniform_attention_is_knn_mean_and_no_neighbour_gate_is_zero():
    """With the attention scorer at zero the memory branch is exactly knn_mean of phase5_ceiling (the neighbour
    futures, speed-scaled, in the query's course frame); without a neighbour g = 0 and the output is the physics
    branch; untrained, the physics branch is the CV."""
    import torch
    d = Path(tempfile.mkdtemp())
    try:
        P5, ev, p = _model_build(d)
        arch = {"hidden": 16, "k": C.CFG["k"], "memory_dir": "stageF"}
        model = P5.make_model(arch)
        model.set_bank(np.load(d / "stageF" / "bank.npz")["body"])
        torch.nn.init.zeros_(model.att.weight); torch.nn.init.zeros_(model.att.bias)
        with torch.no_grad():
            phys, mem, g = (t.numpy() for t in model.parts(torch.from_numpy(p["x"]), torch.from_numpy(p["c"])))
        ix, bank = np.load(d / "stageF" / "index.npz"), np.load(d / "stageF" / "bank.npz")
        r = np.searchsorted(ix["window_id"], ev["meta"]["window_id"].to_numpy())
        nb = ix["nb"][r]
        has = (nb >= 0).any(1)
        assert has.any() and (~has).any()
        q = {"th": ix["th"][r].astype(float), "speed": ix["speed"][r].astype(float), "fut": ev["fut"].astype(float),
             "p0": p["cv"][:, 1] - p["cv"][:, 0]}
        q["p0"] = q["p0"] * (ev["meta"]["p_age_s"].to_numpy() / 60.0)[:, None]
        m = {"body": bank["body"].astype(float), "speed": bank["speed"].astype(float)}
        qi, mj = np.nonzero(nb >= 0)
        knn, _ = C.knn_predict(q, m, qi, nb[qi, mj], p["cv"])
        mem_m = C.P3.rot(mem.astype(float) * C.P3.RES_SCALE, -p["th"]) + p["cv"]
        assert np.allclose(mem_m[has], knn[has], atol=0.5), np.abs(mem_m[has] - knn[has]).max()
        assert (g[~has] == 0).all() and (g[has] > 0).all() and np.allclose(phys, 0)
        with torch.no_grad():
            out = model(torch.from_numpy(p["x"]), torch.from_numpy(p["c"])).numpy()
        assert np.allclose(out[~has], phys[~has])
        assert not any("bank" in k for k in model.state_dict()), "η μνήμη δεν αποθηκεύεται στο checkpoint"
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _train_build(d, later):
    """Train: lane vessels 1-3 and early-stopping vessel 8 (on the lane, 1 day later); val: vessel 9 on the lane
    `later` after them and vessel 10 alone, far away. Stage D and stage F (24 h gap) on it."""
    tracks = [_bend(m, 32.999 + 0.0002 * m) for m in (1, 2, 3)] + [_bend(8, 32.9993), _bend(9, 32.9995),
                                                                    _track(10, 60, lat0=34.0)]
    tracks[3]["t"] = tracks[3]["t"] + pd.Timedelta(days=1)
    tracks[4]["t"] = tracks[4]["t"] + later
    _build(d, tracks, n_train=8)
    D.main([str(d), "--skip_land"])
    F.main([str(d)])


def test_torch_train_then_swap_memory():
    """Training writes a checkpoint without the bank; --load_model on another build uses that build's memory
    (bank size of the other build), reads the architecture from the checkpoint and writes per-window errors and g.
    Training evaluates on val only; sf is refused for training."""
    import phase5 as P5
    d1, d2 = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
    try:
        _train_build(d1, pd.Timedelta(days=2))
        _train_build(d2, pd.Timedelta(days=3))
        r1 = P5.main(["--train_build", str(d1), "--hidden", "16", "--epochs", "2", "--out_dir", str(d1 / "out")])
        import torch
        ck = torch.load(r1["model_path"], map_location="cpu")
        assert ck["arch"]["hidden"] == 16 and ck["version"] == P5.VERSION and not any("bank" in k for k in ck["state"])
        r2 = P5.main(["--train_build", str(d1), "--load_model", r1["model_path"], "--eval_build", str(d2),
                      "--hidden", "64", "--out_dir", str(d2 / "out")])
        assert r2["memory"]["bank_windows"] == len(np.load(d2 / "stageF" / "bank.npz")["window_id"])
        assert r2["n_params"] == r1["n_params"]
        w = pd.read_parquet(Path(d2 / "out") / f"{r2['tag']}_windows.parquet")
        assert {"window_id", "mmsi", "tier_cv", "headline", "fde", "g", "n_nb"} <= set(w.columns) and len(w) == r2["metrics"]["all"]["n"]
        assert (w.loc[w["n_nb"] == 0, "g"] == 0).all()
        for argv in (["--train_build", str(d1), "--eval_split", "test"],):
            try:
                P5.main(argv)
            except SystemExit as e:
                assert "val" in str(e)
            else:
                raise AssertionError(argv)
    finally:
        shutil.rmtree(d1, ignore_errors=True); shutil.rmtree(d2, ignore_errors=True)



def test_torch_shuffle_memory_and_gate_off():
    """Mechanism checks (evaluation only): --shuffle_memory gives every window the neighbours of another window
    (same coverage overall, own offset); --gate_off forces g = 0 (the physics branch alone). Both need --load_model."""
    import phase5 as P5
    d = Path(tempfile.mkdtemp())
    try:
        _train_build(d, pd.Timedelta(days=2))
        r = P5.main(["--train_build", str(d), "--hidden", "16", "--epochs", "1", "--out_dir", str(d / "out")])
        base = pd.read_parquet(d / "out" / f"{r['tag']}_windows.parquet")
        rs = P5.main(["--train_build", str(d), "--load_model", r["model_path"], "--shuffle_memory", "--out_dir", str(d / "out")])
        sh = pd.read_parquet(d / "out" / f"{rs['tag']}_windows.parquet")
        assert rs["tag"].endswith("_shufmem") and sorted(sh["n_nb"]) == sorted(base["n_nb"])
        assert not np.array_equal(sh["n_nb"].to_numpy(), base["n_nb"].to_numpy()) or (base["n_nb"] == base["n_nb"].iloc[0]).all()
        rg = P5.main(["--train_build", str(d), "--load_model", r["model_path"], "--gate_off", "--out_dir", str(d / "out")])
        go = pd.read_parquet(d / "out" / f"{rg['tag']}_windows.parquet")
        assert rg["tag"].endswith("_gateoff") and (go["g"] == 0).all()
        for flag in ("--shuffle_memory", "--gate_off"):
            try:
                P5.main(["--train_build", str(d), flag])
            except SystemExit as e:
                assert "--load_model" in str(e)
            else:
                raise AssertionError(flag)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _judge_files(d):
    """Phase 5 result files for an in-domain region A and transfer regions B, C, D (3 seeds), and their
    reference files (M0 of the region, CV, knn_mean). The model beats the M0 by 100 m in B and C, not in D."""
    rng = np.random.default_rng(0)
    (d / "m").mkdir(); (d / "ref").mkdir()
    for reg, gain in (("A", 50.0), ("B", 100.0), ("C", 100.0), ("D", -20.0)):
        n = 400
        ref = pd.DataFrame({"window_id": np.arange(n), "mmsi": np.arange(n) % 40,
                            "tier_cv": np.where(np.arange(n) < 100, "easy", "hard"), "fde_cv": 600.0, "fde_knn_mean": 550.0})
        ref.loc[ref["tier_cv"] == "easy", "fde_cv"] = 60.0
        for s in range(3):
            ref[f"fde_m0_s{s}"] = np.where(ref["tier_cv"] == "easy", 60.0, 500.0) + rng.normal(0, 5, n) + s
        ref.to_parquet(d / "ref" / f"ceiling_{reg}_vessel_val_gap24h.parquet", index=False)
        for s in range(3):
            tag = f"m5_A_{reg}_vessel_val_s{s}"
            fde = ref[f"fde_m0_s{s}"].to_numpy() - gain
            fde[:100] = 62.0
            pd.DataFrame({"window_id": np.arange(n + 5), "mmsi": np.arange(n + 5) % 40, "headline": [1] * n + [0] * 5,
                          "tier_cv": list(ref["tier_cv"]) + ["easy"] * 5, "fde": list(fde) + [0.0] * 5, "g": 0.5,
                          "n_nb": 3}).to_parquet(d / "m" / f"{tag}_windows.parquet", index=False)
            (d / "m" / f"{tag}.json").write_text(json.dumps({"tag": tag, "eval": {"build": f"dataset/{reg}"},
                "args": {"train_build": "dataset/A", "seed": s, "shuffle_memory": False, "gate_off": False}}), encoding="utf-8")


def test_judge_step3_criteria():
    """--judge: §12.13 criteria from the per-window files, paired seed s with seed s, headline windows only;
    the in-domain region does not count for criterion 1; shuffled / gate-off runs are ignored."""
    d = Path(tempfile.mkdtemp())
    try:
        _judge_files(d)
        j = json.loads((d / "m" / "m5_A_B_vessel_val_s0.json").read_text(encoding="utf-8"))
        j["tag"] += "_shufmem"; j["args"]["shuffle_memory"] = True
        (d / "m" / "m5_A_B_vessel_val_s0_shufmem.json").write_text(json.dumps(j), encoding="utf-8")
        r = C.judge(str(d / "m" / "m5_*.json"), [str(d / "ref")])
        assert set(r["regions"]) == {"A", "B", "C", "D"} and r["regions"]["A"]["in_domain"]
        b = r["regions"]["B"]
        ref = pd.read_parquet(d / "ref" / "ceiling_B_vessel_val_gap24h.parquet")
        exp = [pd.read_parquet(d / "m" / f"m5_A_B_vessel_val_s{k}_windows.parquet")["fde"][:400].mean()
               - ref[f"fde_m0_s{k}"].mean() for k in range(3)]
        assert b["seeds"] == [0, 1, 2] and np.allclose(b["vs_m0"]["diffs"], exp, atol=0.01)
        assert np.isclose(b["easy_minus_cv"], 2.0) and b["c2"] and b["c3"] and b["c1"]
        assert not r["regions"]["D"]["c1"] and not r["regions"]["D"]["c3"]
        assert r["c1_transfer_pass"] == 2 and r["c1"] and not r["c3"] and r["c2"] and not r["pass"]
    finally:
        shutil.rmtree(d, ignore_errors=True)



def _days_build(d):
    """Train vessels 1, 2, 3 sail the lane on 1, 2 and 3 March; early-stopping vessel 8 on 3 March; val vessel 9
    on 5 March, val vessel 10 alone on 1 March. Stage D on it."""
    tracks = [_bend(m, 32.999 + 0.0002 * m) for m in (1, 2, 3)] + [_bend(8, 32.9993), _bend(9, 32.9995),
                                                                    _track(10, 60, lat0=34.0)]
    for i, days in ((1, 1), (2, 2), (3, 2), (4, 4)):
        tracks[i]["t"] = tracks[i]["t"] + pd.Timedelta(days=days)
    _build(d, tracks, n_train=8)
    D.main([str(d), "--skip_land"])


def test_window_t0_and_subset():
    """window_t0: minutes since 1970 of the last observed minute; subset keeps every per-window array aligned."""
    d = Path(tempfile.mkdtemp())
    try:
        _days_build(d)
        ev = LD.load_split(str(d), "vessel", "val")
        t0 = C.window_t0(str(d), ev["meta"]["window_id"].to_numpy())
        w = LD._read_tab(d / "stageB" / "windows.parquet").set_index("window_id")
        assert (t0 == w.loc[ev["meta"]["window_id"], "t_start"].to_numpy() + LD.OBS - 1).all()
        m = t0 >= C.minutes("2025-03-04")
        sub = C.subset(ev, m)
        assert set(sub["meta"]["mmsi"]) == {9} and len(sub["obs"]) == len(sub["fut"]) == len(sub["meta"]) == m.sum()
        assert np.array_equal(sub["fut"], ev["fut"][m])
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_stageF_memory_days_before_cutoff():
    """--cutoff/--memory_days: the memory is the train windows that lie wholly in the N days before the cutoff
    (vessel 1 on 1 March is out of range for 2 days before 4 March); the funnel closes with the new drop reason.
    --no_gap drops the time rule (memory of another period)."""
    d = Path(tempfile.mkdtemp())
    try:
        _days_build(d)
        meta = F.main([str(d), "--cutoff", "2025-03-04", "--memory_days", "2", "--out_name", "stageF_n2"])
        bank = np.load(d / "stageF_n2" / "bank.npz")
        f = meta["funnel"]
        assert set(bank["mmsi"]) == {2, 3} and f["dropped_out_of_range"] > 0
        assert f["train_windows"] == f["memory"] + f["dropped_early_stop"] + f["dropped_out_of_range"]
        assert (bank["t_end"] < C.minutes("2025-03-04")).all() and meta["config"]["memory_days"] == 2
        F.main([str(d), "--no_gap", "--out_name", "stageF_nogap"])
        ix = np.load(d / "stageF_nogap" / "index.npz")
        assert (ix["nb"][ix["mmsi"] == 10] < 0).all() and (ix["nb"][ix["mmsi"] == 9] >= 0).any()
        for argv in (["--cutoff", "2025-03-04"], ["--memory_days", "2"]):
            try:
                F.main([str(d), *argv])
            except SystemExit as e:
                assert "--cutoff" in str(e)
            else:
                raise AssertionError(argv)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_torch_eval_from_and_eval_memory_dir():
    """phase5.py --eval_from keeps only val windows with t0 >= the date; --eval_memory_dir swaps in another memory
    index of the evaluation build. Both appear in the tag."""
    import phase5 as P5
    d = Path(tempfile.mkdtemp())
    try:
        _days_build(d)
        F.main([str(d)])
        F.main([str(d), "--cutoff", "2025-03-04", "--memory_days", "2", "--out_name", "stageF_n2"])
        r = P5.main(["--train_build", str(d), "--hidden", "16", "--epochs", "1", "--out_dir", str(d / "out")])
        r2 = P5.main(["--train_build", str(d), "--load_model", r["model_path"], "--eval_from", "2025-03-04",
                      "--eval_memory_dir", "stageF_n2", "--out_dir", str(d / "out")])
        w = pd.read_parquet(d / "out" / f"{r2['tag']}_windows.parquet")
        assert set(w["mmsi"]) == {9} and "_memstageF_n2" in r2["tag"] and "_from20250304" in r2["tag"]
        assert r2["memory"]["dir"] == "stageF_n2" and r2["memory"]["bank_windows"] == len(np.load(d / "stageF_n2" / "bank.npz")["mmsi"])
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_torch_finetune_from_checkpoint_and_scratch():
    """phase5_finetune.py trains a phase3 M0 on the train windows of the N days before the cutoff and evaluates
    on val windows after it. With lr 0 the fine-tuned model is exactly the initial checkpoint and the model from
    scratch is exactly the CV (zero-initialised head): per-window errors prove which weights were used."""
    import torch
    import phase5_finetune as FT
    P3 = C.P3
    d = Path(tempfile.mkdtemp())
    try:
        _days_build(d)
        arch = {"encoder": "tcn", "hidden": 8, "no_cv": False, "no_rotate": False, "channels": [],
                "shuffle_train": False, "loss": "huber", "field_dir": "stageD", "n_ctx": 0}
        net = P3.make_net(arch)
        torch.nn.init.constant_(net.head[-1].bias, 0.3)
        P3.save_checkpoint(d / "init.pt", net, arch, {"seed": 1})
        common = ["--build", str(d), "--cutoff", "2025-03-04", "--days", "3", "--lr", "0", "--epochs", "1",
                  "--out_dir", str(d / "out")]
        rf = FT.main(common + ["--init", str(d / "init.pt")])
        rs = FT.main(common)
        assert rf["train"]["n_train"] + rf["train"]["n_early_stop"] == rs["train"]["n_train"] + rs["train"]["n_early_stop"]
        assert rf["args"]["seed"] == 1 and rf["tag"].startswith("ft_") and rs["tag"].startswith("sc_")
        ev = LD.load_split(str(d), "vessel", "val")
        ev = C.subset(ev, C.window_t0(str(d), ev["meta"]["window_id"].to_numpy()) >= C.minutes("2025-03-04"))
        p = P3.prepare(ev)
        fde_init = C.BL.errors(P3.predict(P3.net_fn(net.eval(), "cpu"), p), ev["fut"])[1]
        wf = pd.read_parquet(d / "out" / f"{rf['tag']}_windows.parquet")
        ws = pd.read_parquet(d / "out" / f"{rs['tag']}_windows.parquet")
        assert set(wf["mmsi"]) == {9} and np.allclose(wf["fde"], fde_init, atol=1e-3)
        assert np.allclose(ws["fde"], C.BL.errors(p["cv"], ev["fut"])[1], atol=1e-3)
    finally:
        shutil.rmtree(d, ignore_errors=True)



def test_judge_step4_curve():
    """--judge4: per region and N, memory (phase5.py with an N-day memory, eval from the cutoff) against fine-tuning
    and training from scratch on the same N days, paired seed with seed, headline windows only; references on the
    same windows. Criterion at N = 7: memory - fine-tuning z < -3 in >= 2 of the regions."""
    d = Path(tempfile.mkdtemp())
    try:
        rng = np.random.default_rng(1)
        for sub in ("m", "ft", "reg", "soc"):
            (d / sub).mkdir()
        ids = np.arange(50)
        for reg, gain in (("B", 40.0), ("C", 40.0), ("D", -40.0)):
            ref = pd.DataFrame({"window_id": np.arange(80), "mmsi": np.arange(80) % 10,
                                **{f"fde_m0_s{k}": 300.0 + k for k in range(3)}})
            ref.to_parquet(d / "reg" / f"ceiling_{reg}_vessel_val_gap24h.parquet", index=False)
            ref.assign(fde_final=250.0).to_parquet(d / "soc" / f"ceiling_{reg}_vessel_val_gap24h.parquet", index=False)
            for n in (1, 7, None):
                for k in range(3):
                    base = 200.0 + (0 if n is None else 10 * (7 - n)) + rng.normal(0, 1)
                    tag = f"m5_A_{reg}_n{n}_s{k}"
                    pd.DataFrame({"window_id": np.r_[ids, 99], "mmsi": np.r_[ids % 10, 0], "headline": np.r_[[1] * 50, 0],
                                  "fde": np.r_[[base] * 50, 0.0]}).to_parquet(d / "m" / f"{tag}_windows.parquet", index=False)
                    (d / "m" / f"{tag}.json").write_text(json.dumps({"tag": tag, "eval": {"build": f"dataset/{reg}"},
                        "args": {"train_build": "dataset/A", "seed": k, "eval_from": "2025-03-25",
                                 "shuffle_memory": False, "gate_off": False},
                        "memory": {"meta": {"config": {"memory_days": n}}}}), encoding="utf-8")
                    if n is None:
                        continue
                    for mode, extra in (("finetune", gain), ("scratch", 100.0)):
                        t2 = f"{mode}_{reg}_n{n}_s{k}"
                        pd.DataFrame({"window_id": ids, "mmsi": ids % 10, "headline": 1,
                                      "fde": base + extra + rng.normal(0, 1)}).to_parquet(d / "ft" / f"{t2}_windows.parquet", index=False)
                        (d / "ft" / f"{t2}.json").write_text(json.dumps({"tag": t2, "mode": mode,
                            "eval": {"build": f"dataset/{reg}"}, "args": {"days": n, "seed": k}}), encoding="utf-8")
        r = C.judge4(str(d / "m" / "m5_*.json"), str(d / "ft" / "*.json"), str(d / "reg"), str(d / "soc"))
        b = r["regions"]["B"]
        assert set(b["curve"]) == {"1", "7", "all"} and b["n"] == 50
        assert b["curve"]["7"]["memory"] < b["curve"]["7"]["finetune"] < b["curve"]["7"]["scratch"]
        assert b["curve"]["7"]["mem_vs_ft"]["z"] < -3 and r["regions"]["D"]["curve"]["7"]["mem_vs_ft"]["z"] > 3
        assert np.isclose(b["ref"]["m0_region_all_days"], 301.0) and np.isclose(b["ref"]["final_socal"], 250.0)
        assert "finetune" not in b["curve"]["all"] and r["c_n7"] == 2 and r["pass"]
        ci = b["curve"]["7"]["mem_vs_ft"]["vessel_boot_ci95"]
        assert ci[0] <= ci[1] < 0 and abs(np.mean(ci) - b["curve"]["7"]["mem_vs_ft"]["mean"]) < 0.5 and r["regions"]["D"]["curve"]["7"]["mem_vs_ft"]["vessel_boot_ci95"][0] > 0
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_states_past_and_stageF_bank_past():
    """past: the observed positions relative to the t0 position in the course frame, 0 where not available;
    stage F v0.3 stores it (and past_ok) in the bank, aligned with body."""
    x, w, s = _states([_track(1, 40, turn_deg_per_min=3.0), _track(2, 40, lat0=33.1, speed_kn=6.0)])
    obs, _, pos, _ = LD.make_arrays(x, w)
    ok = obs[:, :LD.OBS, LD.FEATURES.index("available")] > 0
    back = C.P3.rot(s["past"], -s["th"]) + s["p0"][:, None, :]
    assert np.array_equal(s["past_ok"], ok) and np.allclose(back[ok], pos[ok], atol=1e-6) and (s["past"][~ok] == 0).all()
    assert (s["past"][ok[:, 0], 0, 0] < 0).all(), "το παρελθόν είναι πίσω: −x στο πλαίσιο της πορείας"
    d = Path(tempfile.mkdtemp())
    try:
        meta, ix, bank = _stageF(d)
        assert meta["version"] == F.VERSION and bank["past"].shape == (len(bank["window_id"]), LD.OBS, 2)
        assert bank["past_ok"].dtype == bool and bank["past_ok"].any(1).all()
        x2 = LD.load_rows(str(d), C.BL.shore_dir_of(str(d)))
        wm = LD._read_tab(d / "stageB" / "windows.parquet").set_index("window_id").loc[bank["window_id"]].reset_index()
        ref = C.states(C.BL.train_rows(str(d), str(d), x2), wm)
        assert np.allclose(bank["past"], ref["past"], atol=1e-3) and np.array_equal(bank["past_ok"], ref["past_ok"])
        assert np.allclose(bank["body"], ref["body"], atol=1e-3)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_torch_agree_past_mismatch():
    """phase5_agree mismatch: 0 for a neighbour whose past equals the query's, also when it is slower and the
    speed ratio restores it (as for the future); the RMS distance for a shifted past; unavailable points do not
    count. A memory without past (stage F v0.2) is refused."""
    import torch
    import phase5_agree as A
    k, T, P = C.CFG["k"], LD.OBS, LD.PRED
    qp = np.stack([-200.0 * np.arange(T)[::-1], 30.0 * np.sin(np.arange(T))], axis=1)
    half = qp * [0.5, 1.0]
    other = qp + 150.0
    ok = np.ones((3, T), bool)
    ok[2, :3] = False
    model = A.make_model({"hidden": 8, "k": k, "memory_dir": "stageF", "corrupt": A.CORRUPT})
    model.set_bank({"body": np.zeros((3, P, 2)), "past": np.stack([qp, half, other]), "past_ok": ok})
    c = np.zeros((1, 5 * k + 2 * P + 3 * T), np.float32)
    c[0, :k] = -1
    c[0, :3], c[0, k:k + 3] = [0, 1, 2], [1.0, 2.0, 1.0]
    a = 5 * k + 2 * P
    c[0, a:a + 2 * T], c[0, a + 2 * T:] = (qp / A.S).ravel(), 1.0
    with torch.no_grad():
        mis = model.mismatch(torch.from_numpy(c)).numpy()[0] * A.S
    assert np.allclose(mis[:2], 0, atol=1e-2) and np.isclose(mis[2], 150.0 * np.sqrt(2), atol=1e-2), mis[:3]
    c[0, a + 2 * T:] = 0.0
    with torch.no_grad():
        assert (model.mismatch(torch.from_numpy(c)).numpy() == 0).all()
    try:
        model.set_bank({"body": np.zeros((3, P, 2))})
    except SystemExit as e:
        assert "stageF" in str(e)
    else:
        raise AssertionError("μνήμη χωρίς past")


def test_torch_agree_corrupts_training_windows_only():
    """corrupt(): a fraction of the covered windows get the neighbour block of another covered window; windows
    without neighbours and the own columns (offset, past) never change. End to end: tag m5a_, checkpoint of this
    variant, per-window mismatch (0 without neighbour) and the mechanism checks of phase5.py."""
    import torch
    import phase5_agree as A
    k = C.CFG["k"]
    c = np.random.default_rng(0).normal(size=(8, 5 * k + 40)).astype(np.float32)
    c[:4, :k] = np.arange(4)[:, None] * k + np.arange(k)
    c[4:, :k] = -1
    c0 = c.copy()
    info = A.corrupt({"c": c}, {"k": k, "corrupt": 0.5}, 0)
    changed = (c != c0).any(1)
    assert info == {"corrupted": 2, "covered": 4} and changed.sum() <= 2 and not changed[4:].any()
    assert np.array_equal(c[:, 5 * k:], c0[:, 5 * k:])
    assert all(any(np.array_equal(c[i, :5 * k], c0[j, :5 * k]) for j in range(4)) for i in range(4))
    d = Path(tempfile.mkdtemp())
    try:
        _train_build(d, pd.Timedelta(days=2))
        r = A.main(["--train_build", str(d), "--hidden", "16", "--epochs", "1", "--out_dir", str(d / "out")])
        assert r["tag"].startswith("m5a_") and r["train"]["corrupted"] == round(A.CORRUPT * r["train"]["covered"])
        assert r["train"]["covered"] <= r["train"]["n_train"] and r["versions"]["model"] == A.VERSION
        ck = torch.load(r["model_path"], map_location="cpu")
        assert ck["version"] == A.VERSION and ck["arch"]["corrupt"] == A.CORRUPT
        w = pd.read_parquet(d / "out" / f"{r['tag']}_windows.parquet")
        assert (w.loc[w["n_nb"] == 0, ["mis", "g"]] == 0).all().all() and (w["mis"] >= 0).all()
        rs = A.main(["--train_build", str(d), "--load_model", r["model_path"], "--shuffle_memory", "--out_dir", str(d / "out")])
        assert rs["tag"].startswith("m5a_") and rs["tag"].endswith("_shufmem") and rs["n_params"] == r["n_params"]
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _land_ckpt(d, seed=0, channels=None):
    """A phase3.py checkpoint (hidden 16) with the Phase 3 final architecture (or other channels) and a non-zero
    head, so that it is not the CV."""
    import torch
    import phase3 as P3
    import phase5_land as L
    ch = channels or L.CHANNELS
    cols = pd.read_parquet(d / "stageD" / "field.parquet").columns
    arch = {"encoder": "tcn", "hidden": 16, "no_cv": False, "no_rotate": False, "channels": ch, "shuffle_train": False,
            "loss": "huber", "field_dir": "stageD", "n_ctx": len(P3.field_columns(ch, cols))}
    torch.manual_seed(seed)
    net = P3.make_net(arch)
    torch.nn.init.normal_(net.head[-1].weight, std=0.05)
    path = d / f"final_{'+'.join(ch)}_s{seed}.pt"
    P3.save_checkpoint(path, net, arch, {"seed": seed})
    return path, net, arch


def _refused(fn, argv, text):
    try:
        fn(argv)
    except SystemExit as e:
        assert text in str(e), str(e)
    else:
        raise AssertionError(argv)


def test_torch_land_frozen_physics_is_phase3_final():
    """phase5_land arm (β): the physics branch is the phase3.py checkpoint and training leaves it unchanged; with
    --gate_off the per-window FDE is exactly that checkpoint's. Refused: a checkpoint of another seed or another
    architecture, --physics_from with --load_model, another evaluation build without --eval_field_dir."""
    import torch
    import phase3 as P3
    import phase5_land as L
    d = Path(tempfile.mkdtemp())
    try:
        _train_build(d, pd.Timedelta(days=2))
        path, net, arch = _land_ckpt(d)
        base = ["--train_build", str(d), "--hidden", "16", "--epochs", "1", "--out_dir", str(d / "out")]
        r = L.main(base + ["--physics_from", str(path)])
        assert r["tag"].startswith("m5lf_") and r["versions"]["model"] == L.VERSION and r["land"]["frozen_physics"]
        ck = torch.load(r["model_path"], map_location="cpu")
        assert ck["arch"]["physics_from"] == str(path) and ck["arch"]["n_ctx"] == arch["n_ctx"]
        assert all(torch.equal(ck["state"][f"phys.{k}"], v) for k, v in net.state_dict().items()), "παγωμένος κλάδος"
        rg = L.main(["--train_build", str(d), "--load_model", r["model_path"], "--gate_off", "--out_dir", str(d / "out")])
        w = pd.read_parquet(d / "out" / f"{rg['tag']}_windows.parquet")
        ev = LD.load_split(str(d), "vessel", "val", x=LD.load_rows(str(d), C.BL.shore_dir_of(str(d))))
        c = P3.load_field(d / "stageD" / "field.parquet", ev["meta"]["window_id"].to_numpy(), arch["channels"])
        pv = P3.prepare(ev, True, c)
        fde = C.BL.errors(P3.predict(P3.net_fn(net, "cpu"), pv), ev["fut"])[1]
        assert np.allclose(w["fde"].to_numpy(), fde, atol=1e-3), np.abs(w["fde"].to_numpy() - fde).max()
        assert not np.allclose(fde, C.BL.errors(pv["cv"], ev["fut"])[1], atol=1.0), "το checkpoint δεν είναι το CV"
        _refused(L.main, base + ["--seed", "1", "--physics_from", str(path)], "seed")
        other, _, _ = _land_ckpt(d, channels=["land"])
        _refused(L.main, base + ["--physics_from", str(other)], "Φάσης 3")
        _refused(L.main, ["--train_build", str(d), "--load_model", r["model_path"], "--physics_from", str(path)], "--load_model")
        _refused(L.main, ["--train_build", str(d), "--load_model", r["model_path"], "--eval_build", str(d / "x")], "--eval_field_dir")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_torch_land_joint_physics_sees_the_field():
    """phase5_land arm (α): the context is phase5_agree's followed by the field columns; the physics branch is
    trained and depends on them, while memory and gate do not; the checkpoint records channels and n_ctx."""
    import torch
    import phase5_agree as A
    import phase5_land as L
    d = Path(tempfile.mkdtemp())
    try:
        _train_build(d, pd.Timedelta(days=2))
        r = L.main(["--train_build", str(d), "--hidden", "16", "--epochs", "1", "--out_dir", str(d / "out")])
        assert r["tag"].startswith("m5l_") and not r["land"]["frozen_physics"] and r["land"]["eval_field_dir"] == "stageD"
        ck = torch.load(r["model_path"], map_location="cpu")
        arch, n = ck["arch"], ck["arch"]["n_ctx"]
        assert arch["channels"] == ["habit", "land"] and n == L.n_ctx(str(d)) > 0 and arch["physics_from"] is None
        model = L.make_model(arch)
        model.load_state_dict(ck["state"])
        model.set_bank(np.load(d / "stageF" / "bank.npz"))
        assert all(q.requires_grad for q in model.phys.parameters())
        ev = LD.load_split(str(d), "vessel", "val", x=LD.load_rows(str(d), C.BL.shore_dir_of(str(d))))
        p = C.P3.prepare(ev)
        c = L.context_for(str(d), "stageD", n)(str(d), ev, p, "stageF")
        assert np.array_equal(c[:, :-n], A.memory_context(str(d), ev, p, "stageF"))
        c2 = c.copy()
        c2[:, -n:] = np.random.default_rng(0).random((len(c), n))
        with torch.no_grad():
            x = torch.from_numpy(p["x"])
            (ph1, m1, g1), (ph2, m2, g2) = model.parts(x, torch.from_numpy(c)), model.parts(x, torch.from_numpy(c2))
        assert not torch.allclose(ph1, ph2) and torch.equal(m1, m2) and torch.equal(g1, g2)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _land_judge_files(d):
    """phase5_land (m5lf_) and phase5_agree (m5a_) results, 3 seeds, for the in-domain region A and the transfer
    regions B and D, and the reference files (fde_final_s<seed>). Windows 0–99 have no neighbour. The arm beats the
    final by 50 m on covered windows; on uncovered ones it equals it (A, B) or is 20 m worse (D). The agree model
    equals the arm on covered windows and is 30 m worse on uncovered ones. Shuffled memory: g 0.1 (B), 0.4 (D).
    Per-window g on covered windows: arm 0.4, agree 0.6; gate-off runs: arm 300 m, agree 350 m."""
    rng = np.random.default_rng(0)
    for sub in ("m", "a", "ref"):
        (d / sub).mkdir()
    n = 400
    unc = np.arange(n) < 100

    def write(sub, prefix, reg, s, fde, extra="", args=None, gate=0.5, fde_h=None):
        tag = f"{prefix}_A_{reg}_vessel_val_s{s}{extra}"
        gw = 0.0 if extra == "_gateoff" else (0.4 if prefix == "m5lf" else 0.6)
        pd.DataFrame({"window_id": np.arange(n + 1), "headline": [1] * n + [0], "fde": list(fde) + [0.0],
                      "g": list(np.where(unc, 0.0, gw)) + [0.0],
                      "n_nb": list(np.where(unc, 0, 3)) + [0]}).to_parquet(d / sub / f"{tag}_windows.parquet", index=False)
        (d / sub / f"{tag}.json").write_text(json.dumps({
            "tag": tag, "eval": {"build": f"dataset/{reg}", "split": "val"},
            "args": {"train_build": "dataset/A", "seed": s, "shuffle_memory": False, "gate_off": False, **(args or {})},
            "gate": {"headline": {"g_mean_covered": gate}},
            "metrics": {"headline": {"FDE": float(np.mean(fde)) if fde_h is None else fde_h}}}), encoding="utf-8")

    for reg, worse in (("A", 0.0), ("B", 0.0), ("D", 20.0)):
        ref = pd.DataFrame({"window_id": np.arange(n), "mmsi": np.arange(n) % 40})
        for s in range(3):
            ref[f"fde_final_s{s}"] = 500.0 + rng.normal(0, 5, n) + s
        ref.to_parquet(d / "ref" / f"ceiling_{reg}_vessel_val_gap24h.parquet", index=False)
        for s in range(3):
            fde = ref[f"fde_final_s{s}"].to_numpy() + np.where(unc, worse, -50.0) + rng.normal(0, 3, n)
            write("m", "m5lf", reg, s, fde)
            write("a", "m5a", reg, s, fde + np.where(unc, 30.0, 0.0))
            if reg != "A":
                for sub, pre, off in (("m", "m5lf", 300.0), ("a", "m5a", 350.0)):
                    write(sub, pre, reg, s, fde, "_shufmem", {"shuffle_memory": True}, 0.1 if reg == "B" else 0.4, 470.0)
                    write(sub, pre, reg, s, np.full(n, off), "_gateoff", {"gate_off": True}, 0.0, 460.0)


def test_land_judge_criteria():
    """--judge: K3 paired seed s with the final's seed s (z and vessel CI), K4 on uncovered windows, K5 against
    phase5_agree on covered windows, K2 from the shuffled / gate-off runs of the transfer regions only."""
    import phase5_land as L
    d = Path(tempfile.mkdtemp())
    try:
        _land_judge_files(d)
        r = L.main(["--judge", str(d / "m" / "m5lf_*.json"), "--agree", str(d / "a" / "m5a_*.json"), "--ref_dir", str(d / "ref")])
        a, b, dd = (r["regions"][k] for k in ("A", "B", "D"))
        assert a["in_domain"] and "K2" not in a and b["seeds"] == [0, 1, 2] and b["n"] == 400 and b["coverage"] == 0.75
        assert abs(b["vs_final"]["mean"] + 37.5) < 1.5 and b["vs_final"]["vessel_boot_ci95"][1] < 0
        assert b["K3"] and b["K4"] and b["K5"] and b["K2"] and abs(b["covered_minus_agree"]) < 1e-6
        assert abs(dd["uncovered_minus_final"] - 20.0) < 1.5 and not dd["K4"] and not dd["K2"] and dd["K3"]
        assert b["shuffled"] == {"g_covered": 0.1, "fde": 470.0, "gate_off_fde": 460.0, "ratio": 1.022}
        assert r["K3"] and r["K5"] and not r["K4"] and not r["K2"] and not r["pass"] and r["n_regions"] == 3
        assert json.loads((d / "m" / "judge_m5lf.json").read_text(encoding="utf-8"))["pass"] is False
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_land_switch_and_diag():
    """--judge --switch: the agree results on windows with a neighbour, the final's same seed on the others (agree
    is 30 m worse there, the switch is not); K2 from agree's own shuffled / gate-off runs. --diag: on covered
    windows, mean g, FDE and physics-only FDE of the arm against agree, also by bins of agree's g."""
    import phase5_land as L
    d = Path(tempfile.mkdtemp())
    try:
        _land_judge_files(d)
        agree = str(d / "a" / "m5a_*.json")
        r = L.main(["--judge", agree, "--switch", "--agree", agree, "--ref_dir", str(d / "ref")])
        b, dd = r["regions"]["B"], r["regions"]["D"]
        assert abs(b["uncovered_minus_final"]) < 1e-9 and abs(dd["uncovered_minus_final"]) < 1e-9
        assert b["covered_minus_agree"] == 0 and b["K3"] and b["K4"] and b["K5"] and b["K2"] and not dd["K2"]
        assert (d / "a" / "judge_switch.json").exists()
        plain = L.main(["--judge", agree, "--agree", agree, "--ref_dir", str(d / "ref")])
        assert abs(plain["regions"]["B"]["uncovered_minus_final"] - 30.0) < 1.5, "χωρίς --switch: το agree ως έχει"
        g = L.main(["--diag", str(d / "m" / "m5lf_*.json"), "--agree", agree])
        assert set(g) == {"A", "B", "D"} and g["B"]["n_covered"] == 300
        assert (g["B"]["g_arm"], g["B"]["g_agree"], g["B"]["physics_arm"], g["B"]["physics_agree"]) == (0.4, 0.6, 300.0, 350.0)
        assert g["B"]["fde_arm"] == g["B"]["fde_agree"] and list(g["B"]["by_g_agree"]) == ["(0.5, 0.7]"]
        assert "physics_arm" not in g["A"] and (d / "m" / "diag_m5lf.json").exists()
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_tier2_ceiling_covers_a_parallel_lane():
    """phase5_tier2: val vessel 9 sails the train lane ~550 m to the north two days later (no first-tier neighbour,
    > 250 m), val vessel 10 is far away (none in either tier). The second tier (1 km) finds neighbours for vessel 9
    only; T1/T2 and the per-tier numbers follow from the per-window file; --gate needs 3 of 4 regions."""
    import phase5_tier2 as T
    d = Path(tempfile.mkdtemp())
    try:
        tracks = [_bend(m, 32.999 + 0.0002 * m) for m in (1, 2, 3)] + [_bend(8, 32.9993), _bend(9, 33.0045),
                                                                        _track(10, 60, lat0=34.0)]
        tracks[3]["t"] = tracks[3]["t"] + pd.Timedelta(days=1)
        tracks[4]["t"] = tracks[4]["t"] + pd.Timedelta(days=2)
        _build(d, tracks, n_train=8)
        w = pd.read_csv(d / "stageB" / "windows.csv.gz")
        w["headline"] = 1
        w["tier_cv"] = np.where(w["mmsi"] == 9, "hard", "easy")
        w.to_csv(d / "stageB" / "windows.csv.gz", index=False)
        D.main([str(d), "--skip_land"])
        r = C.main(["--build", str(d), "--memory_gap_h", "24", "--out_dir", str(d / "ref")])
        ref = pd.read_parquet(d / "ref" / f"{r['tag']}.parquet")
        ref["fde_final"] = ref["fde_cv"]
        ref.to_parquet(d / "ref" / f"{r['tag']}.parquet", index=False)
        res = T.main(["--build", str(d), "--ref_dir", str(d / "ref"), "--out_dir", str(d / "out")])
        df = pd.read_parquet(d / "out" / f"tier2_{d.name}.parquet").merge(
            LD._read_tab(d / "stageB" / "windows.parquet")[["window_id", "mmsi"]], on="window_id", suffixes=("", "_w"))
        v9, v10 = df[df["mmsi"] == 9], df[df["mmsi"] == 10]
        assert len(v9) and (v9["n_nb"] == 0).all() and (v9["n_nb2"] > 0).any() and (v10["n_nb2"] == 0).all()
        unc = df["n_nb"] == 0
        new = unc & (df["n_nb2"] > 0)
        c = res["criteria"]
        assert np.isclose(c["new_of_uncovered"], round(new.sum() / unc.sum(), 4)) and c["T1"] == (new.sum() / unc.sum() >= T.MIN_NEW)
        h = new & (df["tier_cv"] == "hard")
        assert c["T2"] == (df.loc[h, "fde_knn2_best"].mean() <= T.BEST_RATIO * df.loc[h, "fde_final"].mean())
        assert c["by_tier_new"]["hard"]["n"] == int(h.sum()) > 0 and np.isnan(df.loc[~(df["n_nb2"] > 0), "fde_knn2_best"]).all()
        for i, ok in enumerate((True, True, True, False)):
            (d / "g").mkdir(exist_ok=True)
            (d / "g" / f"tier2_{i}.json").write_text(json.dumps({"criteria": {"T1": ok, "T2": True}}), encoding="utf-8")
        assert T.main(["--gate", str(d / "g" / "tier2_*.json")]) == {"regions_ok": 3, "of": 4, "pass": True}
        _refused(T.main, ["--build", str(d), "--split", "test"], "val")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_aggregate_median_and_mode():
    """phase5_aggregate: the geometric median of collinear points is their 1-D median; mode = mean of the cluster
    around the densest end point (3 neighbours near (1000, 0) beat 2 near (0, 800)), ties go to the best-ranked
    neighbour; chunking does not change the result; a query without neighbours stays at 0."""
    import phase5_aggregate as G
    P = LD.PRED

    def traj(end):
        return np.linspace(0, 1, P + 1)[1:, None] * np.asarray(end, float)[None, :]
    b = np.stack([traj(e) for e in ([0, 0], [10, 0], [100, 0],                                  # query 0
                                    [0, 800], [1000, 0], [1010, 0], [0, 820], [990, 5],         # query 1
                                    [0, 500], [600, 0])])                                       # query 2 (tie)
    qi = np.array([0, 0, 0, 1, 1, 1, 1, 1, 2, 2])
    med = G.agg_median(b, qi, 4)
    assert np.allclose(med[0, -1], [10, 0], atol=0.5), med[0, -1]
    for chunk in (20_000, 1):
        mo = G.agg_mode(b, qi, 4, chunk=chunk)
        assert np.allclose(mo[1, -1], [1000, 5 / 3], atol=1e-6), mo[1, -1]
        assert np.allclose(mo[2, -1], [0, 500]) and np.allclose(mo[3], 0)
    assert np.allclose(G.agg_mean(b, qi, 4)[0, -1], [110 / 3, 0])


def test_aggregate_run_mean_is_knn_mean_and_gate():
    """End to end: the mean aggregate equals phase5_ceiling's knn_mean (G = 24 h) window by window; windows without
    a neighbour fall back to the CV in every aggregate; the criterion needs −5% and a vessel CI below 0; --gate
    needs one alternative in 3 of 4 regions; test splits are refused."""
    import phase5_aggregate as G
    d = Path(tempfile.mkdtemp())
    try:
        _stageF(d)
        w = pd.read_csv(d / "stageB" / "windows.csv.gz")
        w["headline"] = 1
        w.to_csv(d / "stageB" / "windows.csv.gz", index=False)
        r = C.main(["--build", str(d), "--memory_gap_h", "24", "--out_dir", str(d / "ref")])
        ref = pd.read_parquet(d / "ref" / f"{r['tag']}.parquet")
        res = G.main(["--build", str(d), "--out_dir", str(d / "out")])
        df = pd.read_parquet(d / "out" / f"aggregate_{d.name}.parquet").merge(ref, on="window_id", suffixes=("", "_ref"))
        assert len(df) == len(ref) and np.allclose(df["fde_mean"], df["fde_knn_mean"], atol=1e-6)
        assert (df["n_nb"] == df["n_nb_ref"]).all() and (df["n_nb"] > 0).any() and (df["n_nb"] == 0).any()
        u = df[df["n_nb"] == 0]
        assert np.allclose(u["fde_median"], u["fde_cv"], atol=1e-6) and np.allclose(u["fde_mode"], u["fde_cv"], atol=1e-6)
        assert set(res["criteria"]) >= {"median", "mode", "fde_mean", "fde_best"}
        n = 200
        syn = pd.DataFrame({"mmsi": np.arange(n) % 20, "tier_cv": "hard", "n_nb": 3, "fde_mean": 500.0, "ade_mean": 200.0,
                            "fde_median": 450.0 + np.random.default_rng(0).normal(0, 5, n), "ade_median": 190.0,
                            "fde_mode": 490.0, "ade_mode": 200.0, "fde_best": 100.0})
        j = G.judge_region(syn)
        assert j["median"]["pass"] and not j["mode"]["pass"] and j["mode"]["rel"] == -0.02
        (d / "g").mkdir()
        for i, (m1, m2) in enumerate(((True, False), (True, False), (True, True), (False, True))):
            (d / "g" / f"aggregate_{i}.json").write_text(json.dumps({"criteria": {"median": {"pass": m1}, "mode": {"pass": m2}}}),
                                                         encoding="utf-8")
        assert G.main(["--gate", str(d / "g" / "aggregate_*.json")]) == {"regions_pass": {"median": 3, "mode": 2}, "of": 4, "pass": True}
        _refused(G.main, ["--build", str(d), "--split", "test"], "val")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _envship_root(d):
    """Synthetic EnvShip Track A: per split two vessels (whose MD5 bucket matches the split) sailing east at 10 kn,
    30 + 30 points of 20 s, origin at the last history point, as in the dataset card."""
    import envship_inspect as E
    step = 10 * E.KN * E.DT_S
    ids = {sp: [m for m in range(100, 400) if E.stable_split(m) == sp][:2] for sp in E.SPLITS}
    for sp, ms in ids.items():
        rows = []
        for i, m in enumerate(ms):
            end = pd.Timestamp("2025-03-02T10:00:00Z") + pd.Timedelta(hours=i)
            rows.append({"sample_id": f"{m}_{i}", "mmsi": m, "split": sp,
                         "hist_end_ts": end.isoformat(), "pred_end_ts": (end + pd.Timedelta(minutes=10)).isoformat(),
                         "hist_x_json": json.dumps(list(step * np.arange(-29, 1))), "hist_y_json": json.dumps([0.0] * 30),
                         "fut_x_json": json.dumps(list(step * np.arange(1, 31))), "fut_y_json": json.dumps([0.0] * 30),
                         "hist_sog_json": json.dumps([10.0] * 30), "hist_cog_sin_json": json.dumps([1.0] * 30),
                         "hist_cog_cos_json": json.dumps([0.0] * 30)})
        (d / "noaa" / sp).mkdir(parents=True)
        pd.DataFrame(rows).to_csv(d / "noaa" / sp / "part-000.csv.gz", index=False)
    return ids


def test_envship_inspect_geometry_baselines_and_split():
    """envship_inspect: on straight east-bound tracks Dead Reckoning and CV (EnvShip formulas) are exact; the frame
    checks see the anchor at the origin, a 20 s step, no rotation and 10 min between hist and pred end; the MD5
    split rule of EnvShip agrees; no position columns and no vessel shared between splits."""
    import envship_inspect as E
    d = Path(tempfile.mkdtemp())
    try:
        _envship_root(d)
        r = E.main(["--root", str(d), "--sources", "noaa", "--out", str(d / "out.json")])
        s = r["sources"]["noaa"]
        for sp in E.SPLITS:
            g = s["splits"][sp]
            assert g["dead_reckoning"] == (0.0, 0.0) and g["cv_w5"] == (0.0, 0.0) and g["split_hash_agree"] == 1.0
            geo = g["geometry"]
            assert geo["T_hist"] == geo["T_fut"] == 30 and geo["anchor_max_abs_m"] == 0.0
            assert geo["step_over_sog_median"] == 1.0 and geo["bearing_vs_cog_median_deg"] == 0.0
            assert geo["pred_minus_hist_end_s"] == {"600": 2}
        assert s["position_columns"] == [] and set(s["mmsi_overlap_between_splits"].values()) == {0}
        assert np.isclose(E.ade_fde(np.zeros((1, 30, 2)), np.ones((1, 30, 2)))[0], np.sqrt(2), atol=0.01)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_envship_overlap_with_our_build():
    """overlap(): EnvShip windows of a vessel that is also in our build, counted by both splits, and inside the
    vessel's time span in our build only when hist_end falls between its first t_start and last t_end."""
    import envship_inspect as E
    d = Path(tempfile.mkdtemp())
    try:
        _days_build(d)
        ours = E.our_vessels(str(d))
        v = ours.loc[9]
        t_in = pd.Timestamp(int(v["t0"]) + 5, unit="m", tz="UTC")
        t_out = pd.Timestamp(int(v["t1"]) + 60, unit="m", tz="UTC")
        es = pd.DataFrame({"mmsi": [9, 9, 777], "split": ["test", "test", "test"],
                           "hist_end_ts": [t_in.isoformat(), t_out.isoformat(), t_in.isoformat()]})
        o = E.overlap(es, ours)
        assert o == {f"envship_test/ours_{v['split']}": {"vessels": 1, "windows": 2, "windows_in_our_span": 1}}, o
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _envship_run_root(d):
    """EnvShip-like source for envship_run: train vessels (3 outside early stopping + 1 inside) on 1 March and val /
    test vessels on 3 March, all sailing east at 10 kn through the same anchor; val vessel 2 far away (lat 40).
    Anchors files as in context_v1/environment/anchors."""
    import envship_inspect as E
    step = 10 * E.KN * E.DT_S
    es = lambda m: C.BL._hash01([m])[0] < 0.1
    pick = lambda sp, f, n: [m for m in range(100, 5000) if E.stable_split(m) == sp and f(m)][:n]
    ids = {"train": pick("train", lambda m: not es(m), 3) + pick("train", es, 1),
           "val": pick("val", lambda m: True, 2), "test": pick("test", lambda m: True, 2)}
    for sp, ms in ids.items():
        rows, anc = [], []
        for i, m in enumerate(ms):
            end = pd.Timestamp("2025-03-01T10:00:00Z") + pd.Timedelta(days=0 if sp == "train" else 2, minutes=i)
            sid = f"{m}_{sp}_{i}"
            rows.append({"sample_id": sid, "mmsi": m, "split": sp, "hist_end_ts": end.isoformat(),
                         "pred_end_ts": (end + pd.Timedelta(minutes=10)).isoformat(),
                         "hist_x_json": json.dumps(list(step * np.arange(-29, 1))), "hist_y_json": json.dumps([0.0] * 30),
                         "fut_x_json": json.dumps(list(step * np.arange(1, 31))), "fut_y_json": json.dumps([0.0] * 30),
                         "hist_sog_json": json.dumps([10.0] * 30), "hist_cog_sin_json": json.dumps([1.0] * 30),
                         "hist_cog_cos_json": json.dumps([0.0] * 30), "hist_interp_json": json.dumps([False] * 30)})
            far = sp == "val" and i == 1
            anc.append({"sample_id": sid, "anchor_lat": 40.0 if far else 33.0 + 1e-5 * i, "anchor_lon": -118.0})
        (d / "noaa" / sp).mkdir(parents=True)
        (d / "noaa" / "anchors").mkdir(exist_ok=True)
        pd.DataFrame(rows).to_csv(d / "noaa" / sp / "part-000.csv.gz", index=False)
        pd.DataFrame(anc).to_csv(d / "noaa" / "anchors" / f"{sp}_anchors.csv", index=False)
    return ids, step


def test_envship_to_loader_and_20s():
    """Minute points every 3rd 20 s point: positions, steps and SOG in the loader's causal FEATURES (origin = last
    history point, token with age 0); our causal CV then reproduces a straight future exactly, and the linear
    interpolation back to 20 s is exact on it."""
    import envship_run as R
    d = Path(tempfile.mkdtemp())
    try:
        ids, step = _envship_run_root(d)
        ev = R.load(str(d), "noaa", "val")
        I = {f: i for i, f in enumerate(LD.FEATURES)}
        x = ev["obs"][:, :LD.OBS, I["x"]] * LD.SCALES["pos_m"]
        assert np.allclose(x, 3 * step * (np.arange(LD.OBS) - 9), atol=1e-2) and ev["obs"].shape[1:] == (LD.OBS + 1, len(LD.FEATURES))
        assert np.allclose(ev["obs"][:, 1:LD.OBS, I["dx"]] * LD.SCALES["step_m"], 3 * step, atol=1e-3)
        assert np.allclose(ev["obs"][:, :, I["sog"]], 0.5) and (ev["obs"][:, -1, [I["x"], I["y"], I["dt_min"]]] == 0).all()
        assert np.allclose(ev["fut"][..., 0], 3 * step * np.arange(1, LD.PRED + 1), atol=1e-2)
        assert list(ev["meta"]["lat"]) == [33.0, 40.0]
        p = C.P3.prepare(ev)
        assert np.allclose(p["cv"], ev["fut"], atol=1e-2) and np.allclose(p["th"], 0)
        assert np.allclose(R.to_20s(ev["fut"].astype(float)), ev["fut20"], atol=1e-2)
        try:
            R.main(["--root", str(d), "--split", "test"])
        except SystemExit as e:
            assert "--load_model" in str(e)
        else:
            raise AssertionError("test χωρίς checkpoint")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_envship_memory_gap_vessels_and_bands():
    """--build_memory: the bank is the train windows outside early stopping; train queries get no neighbour (same
    day, 24 h gap); the val vessel at the same anchor two days later gets every memory window, the one at lat 40
    none; the index fits phase5.memory_context (same window ids and course)."""
    import envship_run as R
    import phase5 as P5
    d = Path(tempfile.mkdtemp())
    try:
        ids, step = _envship_run_root(d)
        R.build_memory(str(d), "noaa")
        bank = np.load(d / "noaa" / "stageF_val" / "bank.npz")
        assert set(bank["mmsi"]) == set(ids["train"][:3]) and bank["past"].shape == (3, LD.OBS, 2)
        assert (np.load(d / "noaa" / "stageF_train" / "index.npz")["nb"] < 0).all()
        nb = np.load(d / "noaa" / "stageF_val" / "index.npz")["nb"]
        assert sorted(nb[0][nb[0] >= 0]) == [0, 1, 2] and (nb[1] < 0).all()
        ev = R.load(str(d), "noaa", "val")
        p = C.P3.prepare(ev)
        c = P5.memory_context(str(d / "noaa"), ev, p, "stageF_val")
        assert c.shape[0] == 2 and np.allclose(c[0, C.CFG["k"]:C.CFG["k"] + 3], 1.0, atol=1e-3)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_torch_envship_train_eval_and_judge():
    """M0 and the memory model train on the EnvShip train split (early stopping on our vessels), evaluate on val
    at 20 s with the references beside them; a checkpoint evaluates on test; --judge pairs the seeds."""
    import envship_run as R
    d = Path(tempfile.mkdtemp())
    try:
        _envship_run_root(d)
        R.build_memory(str(d), "noaa")
        base = ["--root", str(d), "--source", "noaa", "--epochs", "1", "--out_dir", str(d / "out")]
        r0 = R.main(base + ["--model", "m0"])
        ra = R.main(base + ["--model", "agree"])
        assert r0["reference"]["dead_reckoning"] == (0.0, 0.0) and r0["reference"]["minute_grid_interp_cost"][0] < 0.05
        assert ra["gate"]["coverage"] == 0.5 and r0["train"]["n_early_stop"] == 1 and ra["train"]["n_train"] == 3
        rt = R.main(["--root", str(d), "--source", "noaa", "--split", "test", "--load_model", ra["model_path"],
                     "--out_dir", str(d / "out")])
        assert rt["tag"] == "es_noaa_agree_test_s0" and rt["metrics"]["n"] == 2
        for k, (m0, ag) in enumerate(((100.0, 90.0), (101.0, 90.5), (99.0, 89.0))):
            for name, v in (("m0", m0), ("agree", ag)):
                (d / "out" / f"j_{name}_{k}.json").write_text(json.dumps(
                    {"source": "noaa", "model": name, "seed": k, "metrics": {"ADE": v}}), encoding="utf-8")
        j = R.judge(str(d / "out" / "j_*.json"))
        assert j["noaa"]["mean"] == -10.17 and j["noaa"]["pass"]
    finally:
        shutil.rmtree(d, ignore_errors=True)



def test_envship_strata_as_their_metrics():
    """Strata as EnvShip eval/metrics.py: prefix ADE over the first 9 / 18 points of 20 s; ADE per difficulty_tier
    (reports/<split>_selected_metadata.csv) and scene_type (context/augmented); a window missing from a label file
    is an error; --strata gives DR / CV per stratum without a model (allowed on test)."""
    import envship_run as R
    err = np.tile(np.arange(1.0, 31.0), (4, 1))
    err[2:] += 10.0
    lab = pd.DataFrame({"difficulty_tier": ["easy", "easy", "hard", "hard"],
                        "scene_type": ["open_water", "harbor", "open_water", "open_water"]})
    s = R.strata(err, lab)
    assert s["ADE_3min"] == 10.0 and s["ADE_6min"] == 14.5
    assert s["ADE_easy"] == 15.5 and s["ADE_hard"] == 25.5 and s["n_easy"] == 2
    assert s["ADE_harbor"] == 15.5 and s["n_open_water"] == 3 and s["ADE_open_water"] == round((15.5 + 2 * 25.5) / 3, 2)
    d = Path(tempfile.mkdtemp())
    try:
        ids, step = _envship_run_root(d)
        ev = R.load(str(d), "noaa", "test")
        sid = list(ev["meta"]["sample_id"])
        (d / "noaa" / "reports").mkdir()
        pd.DataFrame({"sample_id": sid[::-1], "difficulty_tier": ["hard", "easy"]}).to_csv(
            d / "noaa" / "reports" / "test_selected_metadata.csv", index=False)
        lab = R.labels(str(d), "noaa", "test", ev["meta"]["sample_id"])
        assert list(lab.columns) == ["difficulty_tier"] and list(lab["difficulty_tier"]) == ["easy", "hard"]
        r = R.main(["--root", str(d), "--source", "noaa", "--split", "test", "--strata", "--out_dir", str(d / "out")])
        assert r["dead_reckoning"]["ADE"] == 0.0 and r["dead_reckoning"]["n_easy"] == 1 and r["labels"] == ["difficulty_tier"]
        pd.DataFrame({"sample_id": sid[:1], "difficulty_tier": ["easy"]}).to_csv(
            d / "noaa" / "reports" / "test_selected_metadata.csv", index=False)
        try:
            R.labels(str(d), "noaa", "test", ev["meta"]["sample_id"])
        except AssertionError as e:
            assert "λείπουν 1" in str(e)
        else:
            raise AssertionError("missing label accepted")
    finally:
        shutil.rmtree(d, ignore_errors=True)



def test_final_switch_unseen_and_judge():
    """phase5_final: the switch takes agree where its own seed has a neighbour and the Phase 3 final elsewhere;
    agree files are aligned by window_id and a missing window is an error; on a build whose seen_mmsi has shared
    vessels (sf) the primary set is the unseen windows; S1 passes only if the switch beats final, M0 and LSTM with
    z < -3 and a vessel CI below 0; test split only."""
    import phase5_final as F5
    rng = np.random.default_rng(0)
    n, seeds = 400, [0, 1, 2]
    df = pd.DataFrame({"window_id": np.arange(n), "mmsi": np.repeat(np.arange(40), 10),
                       "tier_cv": np.where(np.arange(n) % 2, "easy", "hard"), "scene_group": "open",
                       "vessel_cat": "cargo", "nonoverlap": 1,
                       "seen_mmsi": (np.repeat(np.arange(40), 10) >= 30).astype(int),
                       "fde_cv": 600.0})
    cov = np.arange(n) % 4 != 0
    for s in seeds:
        df[f"n_nb_s{s}"] = np.where(cov, 3, 0)
        df[f"g_s{s}"] = np.where(cov, 0.5, 0.0)
        df[f"fde_agree_s{s}"] = 300.0 + rng.normal(0, 5, n)
        df[f"fde_final_s{s}"] = 400.0 + rng.normal(0, 5, n)
        df[f"fde_m0_s{s}"] = 450.0 + rng.normal(0, 5, n)
        df[f"fde_lstm_s{s}"] = 500.0 + rng.normal(0, 5, n)
    df.loc[df["seen_mmsi"] == 1, [f"fde_final_s{s}" for s in seeds]] = 100.0     # seen vessels: final looks great
    df = F5.add_switch(df, seeds)
    assert np.allclose(df.loc[cov, "fde_switch_s1"], df.loc[cov, "fde_agree_s1"])
    assert np.allclose(df.loc[~cov, "fde_switch_s1"], df.loc[~cov, "fde_final_s1"])
    r = F5.judge_region(df, seeds)
    assert r["primary"] == "unseen" and r["sets"]["unseen"]["fde"]["n"] == 300 and r["pass"]
    assert r["sets"]["all"]["vs"]["final"]["mean"] > r["sets"]["unseen"]["vs"]["final"]["mean"]
    assert r["gate"]["coverage"] == 0.75 and r["easy_switch_minus_cv"] < 0
    bad = df.copy()
    for s in seeds:
        bad[f"fde_lstm_s{s}"] = bad[f"fde_switch_s{s}"] - 1.0
    assert not F5.judge_region(bad, seeds)["pass"]
    assert F5.judge_region(df.drop(columns="seen_mmsi"), seeds)["primary"] == "all"
    d = Path(tempfile.mkdtemp())
    try:
        pd.DataFrame({"window_id": [5, 3, 9], "fde": [1.0, 2.0, 3.0], "n_nb": [0, 2, 1], "g": [0.0, 0.4, 0.2]}
                     ).to_parquet(d / "m5a_x_y_vessel_test_s2_windows.parquet")
        a = F5.agree_fde(str(d / "*_windows.parquet"), np.array([3, 9]))
        assert list(a) == [2] and list(a[2][0]) == [2.0, 3.0] and list(a[2][1]) == [2, 1]
        try:
            F5.agree_fde(str(d / "*_windows.parquet"), np.array([3, 4]))
        except AssertionError as e:
            assert "λείπουν 1" in str(e)
        else:
            raise AssertionError("missing window accepted")
        df.to_parquet(d / "final_sf_x_vessel_test.parquet", index=False)
        (d / "final_sf_x_vessel_test.json").write_text(json.dumps(
            {"args": {"build": "dataset/sf_x"}, "seeds": seeds}), encoding="utf-8")
        j = F5.judge(str(d / "final_*.json"))
        assert j["pass"] == {"sf_x": True} and (d / "judge_final.json").exists()
        try:
            F5.main(["--build", "b", "--split", "val", "--m0", "a", "--final", "a", "--lstm", "a", "--agree", "a"])
        except SystemExit as e:
            assert "μόνο test" in str(e)
        else:
            raise AssertionError("val accepted")
    finally:
        shutil.rmtree(d, ignore_errors=True)



def test_envship_judge_e1_on_test():
    """envship_run --judge on test results adds E1 (spec §12.21): mean memory ADE below the best published number
    of the source and, where the paper gives a DR, our ADE / DR below published / paper DR; strata averaged over
    seeds; val results keep only the memory − M0 criterion."""
    import envship_run as R
    d = Path(tempfile.mkdtemp())
    try:
        def put(src, split, model, seed, ade, dr):
            (d / f"es_{src}_{model}_{split}_s{seed}.json").write_text(json.dumps(
                {"source": src, "model": model, "seed": seed, "split": split, "metrics": {"ADE": ade},
                 "reference": {"dead_reckoning": [dr, 0.0]}, "strata": {"ADE_easy": ade - 50, "n_easy": 10}}),
                encoding="utf-8")
        for k in range(3):
            put("noaa", "test", "m0", k, 95.0 + k, 103.65)
            put("noaa", "test", "agree", k, 80.0 + 0.1 * k, 103.65)    # < 91.7, 0.772 < 91.7 / 106.5
            put("piraeus", "test", "m0", k, 160.0 + k, 194.66)
            put("piraeus", "test", "agree", k, 145.0 + 0.1 * k, 194.66)  # > 142.1: E1 fails, E2 passes
            put("dma", "val", "m0", k, 79.0 + k, 86.66)
            put("dma", "val", "agree", k, 67.0 + 0.1 * k, 86.66)
        j = R.judge(str(d / "es_*.json"))
        assert j["noaa"]["E1"]["pass"] and j["noaa"]["E2"] and j["noaa"]["E1"]["ratio_published"] == round(91.7 / 106.5, 4)
        assert j["noaa"]["E1"]["strata"] == {"ADE_easy": 30.1}
        assert not j["piraeus"]["E1"]["pass"] and j["piraeus"]["E2"] and j["piraeus"]["E1"]["ratio_published"] is None
        assert "E1" not in j["dma"] and j["dma"]["pass"]
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_envship_cross_source_tag_and_judge():
    """envship_run v0.4 (spec §12.30): a model trained on DMA and evaluated on NOAA gets its own file name, so the
    in-domain NOAA results are not overwritten; the judge keys it as "dma→noaa", gives no E1 (in-domain target) and
    on test compares with the published zero-shot ADE (Z2)."""
    import envship_run as R
    assert R.run_tag("noaa", "agree", "val", 0) == R.run_tag("noaa", "agree", "val", 0, "noaa") == "es_noaa_agree_val_s0"
    assert R.run_tag("noaa", "agree", "val", 0, "dma") == "es_dma2noaa_agree_val_s0"
    d = Path(tempfile.mkdtemp())
    try:
        def put(src, tr, model, seed, ade):
            (d / f"{R.run_tag(src, model, 'test', seed, tr)}.json").write_text(json.dumps(
                {"source": src, "train_source": tr, "model": model, "seed": seed, "split": "test",
                 "metrics": {"ADE": ade}, "reference": {"dead_reckoning": [103.65, 0.0]}, "strata": {}}),
                encoding="utf-8")
        for k in range(3):
            put("noaa", "dma", "m0", k, 100.0 + k)
            put("noaa", "dma", "agree", k, 95.0 + 0.1 * k)
            put("noaa", "noaa", "m0", k, 92.0 + k)
            put("noaa", "noaa", "agree", k, 82.0 + 0.1 * k)
        j = R.judge(str(d / "es_*.json"))
        assert set(j) == {"noaa", "dma→noaa"}
        assert "E1" not in j["dma→noaa"] and j["dma→noaa"]["Z2"] == {"ade": 95.1, "target": 101.5, "pass": True}
        assert j["dma→noaa"]["pass"] and j["noaa"]["E1"]["ade"] == 82.1
    finally:
        shutil.rmtree(d, ignore_errors=True)



def test_paper_tables_from_result_files():
    """paper_tables: T2 is mean ± std over the EnvShip test seeds against the published references (paper and the
    authors' card); T4 takes the switch and its comparisons from phase5_final's per-window file (unseen set on sf);
    the markdown writer needs no extra dependency."""
    import paper_tables as PT
    import phase5_final as F5
    d = Path(tempfile.mkdtemp())
    try:
        for k, (m, a) in enumerate(((95.0, 80.0), (97.0, 82.0), (96.0, 84.0))):
            for model, v in (("m0", m), ("agree", a)):
                (d / f"es_noaa_{model}_test_s{k}.json").write_text(json.dumps(
                    {"metrics": {"ADE": v, "FDE": 2 * v}, "reference": {"dead_reckoning": [103.65, 257.71]}}), encoding="utf-8")
        t2 = PT.t2(str(d))
        r = t2.iloc[0]
        assert list(t2["source"]) == ["noaa"] and r["memory ADE"] == "82.00 ± 2.00" and r["M0 ADE"] == "96.00 ± 1.00"
        assert r["vs best paper"] == f"{100 * (82.0 / 91.7 - 1):+.1f}%" and r["memory / DR"] == round(82.0 / 103.65, 3)
        # v0.6: 91.7 and 142.1 are LOSO rows of EnvShip Table 5 (without Piraeus / without Norway), not "multi-source"
        assert PT.PUBLISHED["noaa"][1] == "TCN, trained without Piraeus (T5)"
        assert PT.PUBLISHED["piraeus"][1] == "LSTM + SDF, trained without Norway (T5)"
        rng = np.random.default_rng(1)
        n, seeds = 200, [0, 1, 2]
        df = pd.DataFrame({"window_id": np.arange(n), "mmsi": np.repeat(np.arange(20), 10), "tier_cv": "easy",
                           "scene_group": "open", "vessel_cat": "cargo", "nonoverlap": 1,
                           "seen_mmsi": (np.repeat(np.arange(20), 10) >= 15).astype(int), "fde_cv": 100.0})
        for s in seeds:
            df[f"n_nb_s{s}"], df[f"g_s{s}"] = np.where(np.arange(n) % 2, 2, 0), 0.5
            for arm, base in (("agree", 50.0), ("final", 80.0), ("m0", 90.0), ("lstm", 95.0)):
                df[f"fde_{arm}_s{s}"] = base + s + rng.normal(0, 1, n)
        df = F5.add_switch(df, seeds)
        df.to_parquet(d / "final_sf_x_vessel_test.parquet", index=False)
        (d / "final_sf_x_vessel_test.json").write_text(json.dumps({"args": {"build": "dataset/sf_x"}, "seeds": seeds}),
                                                      encoding="utf-8")
        t4 = PT.t4(str(d))
        r = t4.iloc[0]
        u = df[df["seen_mmsi"] == 0]
        assert r["region"] == "sf" and r["set"] == "unseen" and r["windows"] == 150 and r["vessels"] == 15
        assert r["switch"] == PT.pm([u[f"fde_switch_s{s}"].mean() for s in seeds]) and r["switch − final"].startswith("-")
        md = PT.to_md(t4)
        assert md.splitlines()[0].startswith("| region | set |") and md.splitlines()[1].startswith("| --- |")
    finally:
        shutil.rmtree(d, ignore_errors=True)



def test_paper_tables_val_ablations_and_data_quantity():
    """paper_tables T5: per region the ceiling references, the mean headline FDE and covered g of the v0.3 / agree
    runs (normal, shuffled, gate off) and the switch; T6: one row per region and N from judge_step4."""
    import paper_tables as PT
    d = Path(tempfile.mkdtemp())
    try:
        b = PT.BUILDS[2]
        (d / "ceil").mkdir(); (d / "m5").mkdir(); (d / "m5a").mkdir()
        (d / "ceil" / f"ceiling_{b}_vessel_val_gap24h.json").write_text(json.dumps(
            {"strata": {"all": {"cv": 596.3, "m0": 469.0, "final": 390.3, "knn_mean": 378.3}}}), encoding="utf-8")
        for k, f in enumerate((310.0, 312.0)):
            for sub, pre in (("m5", "m5"), ("m5a", "m5a")):
                for suf, add in (("", 0.0), ("_shufmem", 500.0), ("_gateoff", 160.0)):
                    (d / sub / f"{pre}_{PT.BUILDS[1]}_{b}_vessel_val_s{k}{suf}.json").write_text(json.dumps(
                        {"metrics": {"headline": {"FDE": f + add}}, "gate": {"headline": {"g_mean_covered": 0.1 * (k + 1)}}}),
                        encoding="utf-8")
        (d / "m5a" / "judge_switch.json").write_text(json.dumps({"regions": {b: {"fde": 309.7, "final": 390.2}}}),
                                                     encoding="utf-8")
        t5 = PT.t5(str(d / "ceil"), str(d / "m5"), str(d / "m5a"))
        r = t5.iloc[0]
        assert len(t5) == 1 and r["region (val)"] == "houston" and r["knn_mean (G=24h)"] == 378.3
        assert r["agree"] == 311.0 and r["agree shuffled"] == 811.0 and r["v0.3 gate off"] == 471.0
        assert r["agree g(cov)"] == 0.15 and r["switch"] == 309.7
        assert r["Phase 3 final"] == 390.3 and r["Phase 3 final (switch seeds)"] == 390.2      # v0.4: both Φ3 values
        (d / "s4.json").write_text(json.dumps({"regions": {b: {"n": 10, "ref": {"m0_region_all_days": 427.9}, "curve": {
            "1": {"memory": 351.5, "finetune": 444.3, "scratch": 447.6,
                  "mem_vs_ft": {"mean": -92.8, "se": 1.0, "z": -92.8, "vessel_boot_ci95": [-100.0, -85.0]}},
            "all": {"memory": 299.2}}}}}), encoding="utf-8")
        t6 = PT.t6(str(d / "s4.json"))
        assert list(t6["N days"]) == ["1", "all"] and t6.iloc[0]["memory − fine-tuning"].startswith("-92.8 ± 1.0")
        assert pd.isna(t6.iloc[1]["fine-tuning"]) and t6.iloc[0]["M0 region, all days"] == 427.9
    finally:
        shutil.rmtree(d, ignore_errors=True)



def test_paper_tables_lr_sweep_and_multimodal():
    """paper_tables v0.4. T6b: the lr of each judge_step4 comes from its folder (phase5_ft_lr<lr>, else 1e-4); per
    region and N the lowest fine-tuning FDE picks the lr, and memory − fine-tuning is read from that lr's judge.
    T7: one row per region and group from the multimodal JSON, FDE for our regions and ADE for EnvShip."""
    import paper_tables as PT
    d = Path(tempfile.mkdtemp())
    try:
        b = PT.BUILDS[2]
        files = []
        for lr, ft in (("1e-4", 438.6), ("3e-5", 440.3), ("1e-3", 437.0)):
            f = d / ("base" if lr == "1e-4" else f"phase5_ft_lr{lr}") / "judge_step4.json"
            f.parent.mkdir()
            f.write_text(json.dumps({"regions": {b: {"n": 10, "ref": {}, "curve": {
                "7": {"memory": 311.5, "finetune": ft,
                      "mem_vs_ft": {"mean": 311.5 - ft, "se": 1.0, "z": -9.9, "vessel_boot_ci95": [ft - 450, ft - 420]}},
                "all": {"memory": 299.2}}}}}), encoding="utf-8")
            files.append(str(f))
        assert [PT.lr_of(f) for f in files] == ["1e-4", "3e-5", "1e-3"]
        t = PT.t6_lr(files)
        r = t.iloc[0]
        assert len(t) == 1 and r["N days"] == "7" and r["best lr"] == "1e-3" and r["fine-tuning lr 3e-5"] == 440.3
        assert list(t.columns[3:6]) == ["fine-tuning lr 3e-5", "fine-tuning lr 1e-4", "fine-tuning lr 1e-3"]
        assert r["memory − best fine-tuning"].startswith("-125.5 ± 1.0") and "[-13.0, 17.0]" in r["memory − best fine-tuning"]
        row = {"n": 5, "mem_1": 3.0, "mem_3": 2.0, "mem_6": 1.0, "anc_3": 2.5, "anc_6": 1.5,
               "mem_minus_anchors_6": [-0.5, -0.8, -0.2], "min6_minus_1": [-2.0, -3.0, -1.0]}
        (d / "mm.json").write_text(json.dumps({"ours": {b: {"table": {"all": row, "tier_hard": row}}},
                                               "envship": {"dma": {"ade": {"table": {"all": row}}, "fde": {"table": {}}}}}),
                                   encoding="utf-8")
        t = PT.t7(str(d / "mm.json"))
        assert list(t["data"]) == ["houston", "houston", "EnvShip dma"] and list(t["metric"]) == ["FDE", "FDE", "ADE"]
        assert list(t["group"]) == ["all", "tier_hard", "all"] and t.iloc[0]["memory − anchors @6 [CI]"] == "-0.50 [-0.8, -0.2]"
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_paper_tables_t1_stage_a_counts():
    """paper_tables v0.5. T1 adds, per build, what the dataset tables of the published OE papers give: period, area
    (°N, °W), AIS records in the area (raw − outside box − invalid position), after cleaning (kept reports), segments,
    points after 1 min resampling (grid rows), and validation vessels."""
    import paper_tables as PT
    d = Path(tempfile.mkdtemp())
    builds, sources = PT.BUILDS, PT.SOURCES
    try:
        b = "sf_2025-12_abc"
        (d / b / "stageB").mkdir(parents=True)
        (d / b / "stageF").mkdir()
        (d / b / "build_meta.json").write_text(json.dumps({
            "config": {"region": {"lat_min": 35.5, "lat_max": 40.5, "lon_min": -125.0, "lon_max": -120.0}},
            "funnel": {"raw_rows": 1000, "kept_reports": 600, "segments": 7, "grid_rows": 900,
                       "dropped": {"outside_box": 300, "invalid_position": 20, "duplicate": 80}}}), encoding="utf-8")
        sp = {"windows": 5, "vessels": 2, "headline": 3}
        (d / b / "stageB" / "manifest_vessel.json").write_text(json.dumps(
            {"splits_natural": {"train": sp, "val": {**sp, "vessels": 4}, "test": sp}}), encoding="utf-8")
        (d / b / "stageF" / "stageF_meta.json").write_text(json.dumps({"funnel": {"memory": 9, "memory_vessels": 1}}),
                                                           encoding="utf-8")
        PT.BUILDS, PT.SOURCES = (b,), ()
        r = PT.t1(str(d), str(d), str(d)).iloc[0]
        assert r["data"] == "sf 2025-12" and r["period"] == "2025-12"
        assert r["lat (°N)"] == "35.5–40.5" and r["lon (°W)"] == "120–125"
        assert r["AIS records in area"] == 680 and r["after cleaning"] == 600
        assert r["segments"] == 7 and r["points after resampling"] == 900 and r["val vessels"] == 4
    finally:
        PT.BUILDS, PT.SOURCES = builds, sources
        shutil.rmtree(d, ignore_errors=True)


def test_paper_map_memory_positions():
    """paper_map v0.1 (Fig. 1): memory = train windows without the early-stopping vessels, positioned at the grid row of
    t0 (row0 + OBS − 1) in the (mmsi, t) order of loader.load_rows, count checked against stage F; density in windows
    per km²; PNG ≥ 7480 px at 1000 dpi, text only panel letters, region names and axes. Fails before: no paper_map."""
    import baselines as BL
    import paper_map as PM
    d = Path(tempfile.mkdtemp())
    try:
        b = d / "sf_x"
        (b / "stageB").mkdir(parents=True)
        (b / "stageF").mkdir()
        t0 = pd.Timestamp("2025-03-01", tz="UTC")
        tr, es, va = 200000002, 200000019, 200000001          # _hash01: es < 0.1 ≤ tr, va
        assert BL._hash01([es])[0] < 0.1 <= BL._hash01([tr])[0]
        L = LD.OBS + LD.PRED

        def rows(m, lat0):
            return pd.DataFrame({"mmsi": m, "t": t0 + pd.to_timedelta(np.arange(L), "min"),
                                 "lat": lat0 + 0.001 * np.arange(L), "lon": -122.0 + np.zeros(L)})
        # day files not in (mmsi, t) order: the loader sorts, so row0 refers to the sorted rows
        pd.concat([rows(tr, 37.0), rows(va, 39.0)]).to_parquet(b / "day_2025-03-01.parquet", index=False)
        rows(es, 38.0).to_parquet(b / "day_2025-03-02.parquet", index=False)
        w = pd.DataFrame({"window_id": [0, 1, 2], "mmsi": [va, tr, es], "row0": [0, L, 2 * L]})
        w.to_parquet(b / "stageB" / "windows.parquet", index=False)
        pd.DataFrame({"window_id": [0, 1, 2], "split": ["val", "train", "train"]}).to_parquet(
            b / "stageB" / "targets_vessel.parquet", index=False)
        box = {"lat_min": 35.5, "lat_max": 40.5, "lon_min": -125.0, "lon_max": -120.0}
        (b / "build_meta.json").write_text(json.dumps({"config": {"region": box}}), encoding="utf-8")
        (b / "stageF" / "stageF_meta.json").write_text(json.dumps({"funnel": {"memory": 1}}), encoding="utf-8")
        lat, lon = PM.memory_positions(b)
        assert len(lat) == 1 and np.isclose(lat[0], 37.0 + 0.001 * (LD.OBS - 1)) and np.isclose(lon[0], -122.0)
        (b / "stageF" / "stageF_meta.json").write_text(json.dumps({"funnel": {"memory": 2}}), encoding="utf-8")
        try:
            PM.memory_positions(b)
            raise RuntimeError("count mismatch not detected")
        except AssertionError:
            pass
        ex, ey, dens = PM.density(np.array([37.0, 37.001]), np.array([-122.0, -122.0]), box)
        assert dens.shape == (len(ey) - 1, len(ex) - 1) and (dens > 0).sum() == 1
        assert np.isclose(dens.max(), 2 / ((0.01 * 111.32) ** 2 * np.cos(np.radians(37.005))))
        import matplotlib
        matplotlib.use("Agg")
        from PIL import Image
        regions = {c: {"box": box, "edges": (ex, ey), "density": dens} for c in ("sf", "hrd")}
        fig = PM.plot_map(regions, d / "map.png")
        with Image.open(d / "map.png") as im:
            assert im.width >= 7480 and round(im.info["dpi"][0]) >= 1000
        assert not fig.texts and not fig._suptitle
        assert {t.get_text() for t in fig.axes[0].texts} == {PM.LABELS[c][4] for c in regions}
        assert [a.get_title(loc="left") for a in fig.axes[:3]] == ["(a)", "(b)", "(c)"]
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_paper_examples_selection_and_frame():
    """paper_examples v0.4 (Fig. 3): panels chosen by rule (median switch − Φ3 per region on covered hard windows of
    the primary set, q0.9 over regions, median Φ3 FDE of uncovered windows); to_frame reproduces the loader frame;
    neighbour paths with uniform weights equal knn_mean; a 1 m FDE mismatch stops; PNG ≥ 7480 px at 1000 dpi with
    panel letters only. Fails before: no paper_examples."""
    import paper_examples as PE
    s = PE.SEED
    dfs = {}
    for b, base in (("r1", 0.0), ("r2", 100.0)):
        n = 9
        df = pd.DataFrame({"window_id": np.arange(n) + (0 if b == "r1" else 100), "tier_cv": ["hard"] * 7 + ["easy"] * 2,
                           "covered": ["yes"] * 7 + ["no"] * 2, "seen_mmsi": 0})
        df[f"fde_final_s{s}"] = 500.0 + base + np.arange(n)
        df[f"fde_switch_s{s}"] = df[f"fde_final_s{s}"] + np.array([-90, -50, -30, -20, -10, 5, 40, 0, 0], float)
        df[f"fde_lstm_s{s}"], df[f"g_s{s}"], df[f"n_nb_s{s}"] = 600.0, 0.5, np.where(df["covered"] == "yes", 3, 0)
        dfs[b] = df
    dfs["r2"].loc[0, "seen_mmsi"] = 1                       # primary set of r2: unseen vessels only
    sel = PE.select(dfs)
    assert list(sel["rule"].str.split(",").str[0]) == ["median", "median", f"q{PE.Q_LOSS:g}", "median"]
    assert sel.loc[0, "window_id"] == 3                     # r1 diffs −90 … 40: median −20
    r2 = np.array([-50, -30, -20, -10, 5, 40], float)       # window 100 (seen) dropped
    assert sel.loc[1, "window_id"] == 100 + 1 + int(np.argmin(np.abs(r2 - np.median(r2))))
    assert sel.loc[2, "window_id"] in (6, 106) and sel.loc[3, "window_id"] in (7, 8, 107, 108)
    # v0.4: TF32 noise of the GPU (0.47 m seen) passes, a different checkpoint (metres) stops
    PE.check_fde("x", np.zeros((1, LD.PRED, 2)), np.ones((1, LD.PRED, 2)), [np.sqrt(2) + 0.47], [np.sqrt(2) + 30])
    for err in (1.5, 30.0):
        try:
            PE.check_fde("x", np.zeros((1, LD.PRED, 2)), np.ones((1, LD.PRED, 2)), [np.sqrt(2) + err])
            raise RuntimeError(f"mismatch of {err} m not detected")
        except AssertionError:
            pass
    assert list(PE.rows_of([3, 5, 9, 12], [9, 3])) == [2, 0]
    try:
        PE.rows_of([3, 5], [4])
        raise RuntimeError("missing window not detected")
    except AssertionError:
        pass
    d = Path(tempfile.mkdtemp())
    try:
        P5, ev, p = _model_build(d)
        x = LD.load_rows(str(d), C.BL.shore_dir_of(str(d)))
        w = LD._read_tab(d / "stageB" / "windows.parquet").set_index("window_id").loc[ev["meta"]["window_id"]]
        ix = LD.window_rows(x, w.reset_index())
        plat, plon = x["P_LAT"].to_numpy(float)[ix[:, LD.OBS - 1]], x["P_LON"].to_numpy(float)[ix[:, LD.OBS - 1]]
        fx, fy = PE.to_frame(x["lat"].to_numpy(float)[ix[:, LD.OBS:]], x["lon"].to_numpy(float)[ix[:, LD.OBS:]],
                             plat[:, None], plon[:, None], x["lat"].to_numpy(float)[ix[:, :1]])
        assert np.abs(np.stack([fx, fy], -1) - ev["fut"]).max() < 0.01
        k = C.CFG["k"]
        bank = np.load(d / "stageF" / "bank.npz")
        paths = PE.neighbour_paths(p, bank["body"], k)
        ixf = np.load(d / "stageF" / "index.npz")
        r = np.searchsorted(ixf["window_id"], ev["meta"]["window_id"].to_numpy())
        nb = ixf["nb"][r]
        has = (nb >= 0).any(1)
        assert has.any()
        q = {"th": ixf["th"][r].astype(float), "speed": ixf["speed"][r].astype(float), "fut": ev["fut"].astype(float),
             "p0": (p["cv"][:, 1] - p["cv"][:, 0]) * (ev["meta"]["p_age_s"].to_numpy() / 60.0)[:, None]}
        qi, mj = np.nonzero(nb >= 0)
        knn, _ = C.knn_predict(q, {"body": bank["body"].astype(float), "speed": bank["speed"].astype(float)},
                               qi, nb[qi, mj], p["cv"])
        assert np.allclose(np.nanmean(paths[has], axis=1), knn[has], atol=0.5)
        assert np.isnan(paths[nb < 0]).all()
        import matplotlib
        matplotlib.use("Agg")
        from PIL import Image
        rng = np.random.default_rng(0)
        fut = np.cumsum(np.full((LD.PRED, 2), 50.0), 0)
        pn = {"obs": -fut[::-1][:LD.OBS], "fut": fut, "nbrs": fut[None] + rng.normal(0, 20, (3, LD.PRED, 2)),
              "a": np.array([0.2, 0.3, 0.5]), "pred": {n: fut * 1.1 for n, _, _ in PE.ARMS}}
        fig = PE.plot_examples([pn] * 6, d / "ex.png")
        with Image.open(d / "ex.png") as im:
            assert im.width >= 7480 and round(im.info["dpi"][0]) >= 1000
        assert not fig._suptitle and [a.get_title(loc="left") for a in fig.axes] == [f"({c})" for c in "abcdef"]
        assert "PAGE-Net" in [x.get_text() for x in fig.legends[0].get_texts()]    # v0.7: name of the final model
        # v0.6: the zoom follows the future, not a long observed past
        slow = {"obs": np.stack([np.zeros(10), np.linspace(-5000, 0, 10)], -1), "fut": np.full((LD.PRED, 2), 20.0),
                "nbrs": np.zeros((0, LD.PRED, 2)), "a": np.zeros(0), "pred": {n: np.zeros((LD.PRED, 2)) for n, _, _ in PE.ARMS}}
        (cx, cy), h = PE.extent(slow)
        assert h < 1000 and abs(cy) < 1000, (cx, cy, h)
        # v0.5: land drawn with its holes (a river cut out of the land stays water)
        sq = lambda r: np.array([[-r, -r], [r, -r], [r, r], [-r, r]], float)
        fig = PE.plot_examples([{**pn, "land": [[sq(5000.0), sq(150.0)]]}] * 6, d / "hole.png")   # same orientation
        with Image.open(d / "hole.png") as im:
            rgb = np.asarray(im.convert("RGB"))
        ax = fig.axes[0]
        for (xm, ym), water in (((-100.0, 100.0), True), ((ax.get_xlim()[0] + 50, ax.get_ylim()[0] + 50), False)):
            px, py = ax.transData.transform((xm, ym))
            c = rgb[int(round(rgb.shape[0] - py)), int(round(px))]
            assert (c.min() > 245) == water, (xm, ym, c)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_paper_figures_f1_architecture():
    """paper_figures v0.4, plot_f1 (Fig. 2): thresholds come from the code (a change of phase5_ceiling.CFG changes the
    figure); every box text lies inside its box; no text overlaps another text or a foreign box; no connector passes
    through a box; PNG ≥ 7480 px at 1000 dpi, no title. Fails before: no plot_f1."""
    import matplotlib
    matplotlib.use("Agg")
    import paper_figures as PF
    from matplotlib.patches import FancyBboxPatch
    from PIL import Image
    t = PF.f1_texts()
    assert "≤ 250 m" in t["ret"] and "22.5°" in t["ret"] and "≤ 1.5" in t["ret"] and "24 h" in t["ret"]
    assert "16 neighbors" in t["nbs"] and "25%" in t["train"] and "16 sectors" in t["switch"]
    assert "PAGE-Net" in t["switch"] and "final model" not in t["switch"]    # v0.5: name of the final model
    old = C.CFG["radius_m"]
    try:
        C.CFG["radius_m"] = 300.0
        assert "≤ 300 m" in PF.f1_texts()["ret"]
    finally:
        C.CFG["radius_m"] = old
    d = Path(tempfile.mkdtemp())
    try:
        fig = PF.plot_f1(d / "f1.png")
        with Image.open(d / "f1.png") as im:
            assert im.width >= 7480 and round(im.info["dpi"][0]) >= 1000
        assert not fig.texts and not fig._suptitle
        ax = fig.axes[0]
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        r = FigureCanvasAgg(fig).get_renderer()
        boxes = {p.get_gid(): p.get_window_extent(r) for p in ax.patches if isinstance(p, FancyBboxPatch)}
        assert set(boxes) == set(PF.F1_BOX)
        tx = [(x.get_gid(), x.get_window_extent(r)) for x in ax.texts if x.get_text()]
        for i, (g, e) in enumerate(tx):
            for g2, e2 in tx[i + 1:]:
                assert not e.overlaps(e2), f"texts of {g} and {g2} overlap"
            for name, b in boxes.items():
                if name == g:
                    assert b.x0 < e.x0 and e.x1 < b.x1 and b.y0 < e.y0 and e.y1 < b.y1, f"text out of box {g}"
                else:
                    assert not e.overlaps(b), f"text of {g} overlaps box {name}"
        eps = 0.3                                                # mm: endpoints may touch a box edge
        for pts, _, _ in PF.F1_LINKS:
            for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
                for s in np.linspace(0, 1, 50):
                    x, y = x0 + s * (x1 - x0), y0 + s * (y1 - y0)
                    for name, (bx, by, bw, bh, _) in PF.F1_BOX.items():
                        assert not (bx + eps < x < bx + bw - eps and by + eps < y < by + bh - eps), \
                            f"connector {pts} crosses box {name}"
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_paper_figures_data_and_png():
    """paper_figures: F3 relative gain = (agree − M0) / M0 on EnvShip (ADE) and switch − Φ3 / Φ3 on our regions (FDE,
    primary set, clean flag by region); F4 keeps numeric N and takes the lowest fine-tuning FDE over the lr judges;
    F6 pools g of covered headline windows over seeds, normal and shuffled. Each plot writes a PNG with panel letters
    only (v0.2: no titles or notes inside the figure; captions are in docs/paper/results.md)."""
    import paper_figures as PF
    import phase5_final as F5
    d = Path(tempfile.mkdtemp())
    try:
        es, root, fin, ag = d / "es", d / "root", d / "fin", d / "ag"
        for p in (es, root / "noaa" / "stageF_test", fin, ag):
            p.mkdir(parents=True)
        for k, (m, a) in enumerate(((100.0, 90.0), (100.0, 88.0))):
            for model, v in (("m0", m), ("agree", a)):
                (es / f"es_noaa_{model}_test_s{k}.json").write_text(json.dumps({"metrics": {"ADE": v}}), encoding="utf-8")
        (root / "noaa" / "stageF_test" / "stageF_meta.json").write_text(json.dumps({"with_neighbour": 15, "queries": 100}),
                                                                         encoding="utf-8")
        rng = np.random.default_rng(0)
        n, seeds = 200, [0, 1, 2]
        df = pd.DataFrame({"window_id": np.arange(n), "mmsi": np.repeat(np.arange(20), 10), "tier_cv": "easy",
                           "scene_group": "open", "vessel_cat": "cargo", "nonoverlap": 1, "seen_mmsi": 0, "fde_cv": 100.0})
        for s in seeds:
            df[f"n_nb_s{s}"], df[f"g_s{s}"] = np.where(np.arange(n) % 2, 2, 0), 0.5
            for arm, base in (("agree", 50.0), ("final", 80.0), ("m0", 90.0), ("lstm", 95.0)):
                df[f"fde_{arm}_s{s}"] = base + rng.normal(0, 1, n)
        df = F5.add_switch(df, seeds)
        df.to_parquet(fin / "final_hrd_x_vessel_test.parquet", index=False)
        (fin / "final_hrd_x_vessel_test.json").write_text(json.dumps({"args": {"build": "dataset/hrd_x"}, "seeds": seeds}),
                                                          encoding="utf-8")
        f3 = PF.f3_data(str(es), str(root), str(fin))
        e, o = f3.iloc[0], f3.iloc[1]
        assert e["name"] == "noaa" and np.isclose(e["coverage"], 0.15) and np.isclose(e["gain_pct"], -11.0)
        sw = np.mean([df[f"fde_switch_s{s}"].mean() for s in seeds])
        fi = np.mean([df[f"fde_final_s{s}"].mean() for s in seeds])
        assert o["name"] == "hrd" and bool(o["clean"]) and np.isclose(o["gain_pct"], 100 * (sw - fi) / fi, atol=1e-2)
        b = PF.TRANSFER[0]
        files = []
        for lr, ft in (("1e-4", 440.0), ("1e-3", 437.0)):
            f = d / ("base" if lr == "1e-4" else f"phase5_ft_lr{lr}") / "judge_step4.json"
            f.parent.mkdir()
            f.write_text(json.dumps({"regions": {b: {"n": 10, "ref": {"m0_region_all_days": 427.9}, "curve": {
                "7": {"memory": 311.5, "finetune": ft, "scratch": 437.1}, "all": {"memory": 299.2}}}}}), encoding="utf-8")
            files.append(str(f))
        f4 = PF.f4_data(files[0], files)
        assert len(f4) == 1 and f4.iloc[0]["N"] == 7 and f4.iloc[0]["finetune_best"] == 437.0
        assert f4.iloc[0]["memory"] == 311.5 and f4.iloc[0]["m0_region_all_days"] == 427.9
        for s in (0, 1):
            for suf, g in (("", 0.7), ("_shufmem", 0.1)):
                pd.DataFrame({"headline": [1, 1, 0, 1], "n_nb": [3, 0, 3, 5], "g": [g, 0.0, 0.9, g],
                              "tier_cv": ["hard", "easy", "hard", "easy"]}).to_parquet(
                    ag / f"m5a_{PF.S}_{b}_vessel_val_s{s}{suf}_windows.parquet", index=False)
        f6 = PF.f6_data(str(ag), builds=(b,))
        assert len(f6) == 8 and set(f6["memory"]) == {"normal", "shuffled"}
        assert np.allclose(f6[f6["memory"] == "shuffled"]["g"], 0.1) and set(f6["tier"]) == {"hard", "easy"}
        import matplotlib
        matplotlib.use("Agg")
        for plot, data, name in ((PF.plot_f3, f3, "f3"), (PF.plot_f4, f4, "f4"), (PF.plot_f6, f6, "f6")):
            fig = plot(data, d / f"{name}.png")
            assert (d / f"{name}.png").stat().st_size > 1000
            # v0.2: captions live in the text; inside the figure only panel letters, no figure-level text
            assert not fig.texts and not fig._suptitle
            assert [ax.get_title(loc="left") for ax in fig.axes] == [f"({c})" for c in "abc"[:len(fig.axes)]]
            assert all(not ax.get_title() and not ax.get_title(loc="right") for ax in fig.axes)
            # v0.3: Ocean Engineering Guide for Authors, bitmapped line drawing at full-page width: ≥ 1000 dpi, ≥ 7480 px
            from PIL import Image
            with Image.open(d / f"{name}.png") as im:
                assert im.width >= 7480 and round(im.info["dpi"][0]) >= 1000
            if name == "f3":   # v0.3: points carry the names used in the text, not the file codes
                assert {x.get_text() for ax in fig.axes for x in ax.texts} == {PF.NAMES[n] for n in f3["name"]}
                assert fig.axes[1].get_ylabel().startswith("PAGE-Net − Φ3")    # v0.5: name of the final model
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_knn_eval_is_the_ceiling_knn_and_final_judge_reports_it():
    """phase5_ceiling.knn_eval gives exactly the ceiling's knn_mean and neighbour counts (shared code); with a
    fde_knn_mean column, phase5_final.judge_region adds knn_mean to every stratum and the descriptive
    switch - knn_mean (mean over seeds of the paired difference, vessel CI), without changing the pass rule."""
    import phase5_final as F5
    d = Path(tempfile.mkdtemp())
    try:
        _lane_build(d)
        r = C.main(["--build", str(d), "--out_dir", str(d / "out")])
        ref = pd.read_parquet(d / "out" / f"{r['tag']}.parquet")
        x = LD.load_rows(str(d), C.BL.shore_dir_of(str(d)))
        ev = LD.load_split(str(d), "vessel", "val", headline_only=True, x=x)
        k = C.knn_eval(str(d), str(d), "vessel", "val", None, x, ev)
        assert np.allclose(C.BL.errors(k["pred"], ev["fut"])[1], ref["fde_knn_mean"])
        assert np.array_equal(np.bincount(k["qi"], minlength=len(ref)), ref["n_nb"].to_numpy())
        assert k["seconds_search"] >= 0 and len(k["wm"]) == r["memory"]["n_windows"]
    finally:
        shutil.rmtree(d, ignore_errors=True)
    rng = np.random.default_rng(2)
    n, seeds = 120, [0, 1, 2]
    df = pd.DataFrame({"window_id": np.arange(n), "mmsi": np.repeat(np.arange(12), 10), "tier_cv": "easy",
                       "scene_group": "open", "vessel_cat": "cargo", "nonoverlap": 1, "fde_cv": 100.0,
                       "fde_knn_mean": 70.0})
    for s in seeds:
        df[f"n_nb_s{s}"], df[f"g_s{s}"] = np.where(np.arange(n) % 2, 2, 0), 0.5
        for arm, base in (("agree", 50.0), ("final", 80.0), ("m0", 90.0), ("lstm", 95.0)):
            df[f"fde_{arm}_s{s}"] = base + s + rng.normal(0, 1, n)
    df = F5.add_switch(df, seeds)
    r = F5.judge_region(df, seeds)
    sw = np.array([df[f"fde_switch_s{s}"].mean() for s in seeds])
    assert r["switch_minus_knn"]["mean"] == round(float((sw - 70.0).mean()), 2)
    assert r["switch_minus_knn"]["vessel_boot_ci95"][1] < 0
    assert r["strata"]["tier_cv.easy"]["knn_mean"] == 70.0 and r["sets"]["all"]["fde"]["knn_mean"] == 70.0
    assert set(r["sets"]["all"]["vs"]) == set(F5.VS)



def test_final_seed_of_reads_memory_dir_tags():
    """phase5_agree runs with --eval_memory_dir end in _s<seed>_mem<dir>_windows.parquet (spec §12.22, stale memory)."""
    import phase5_final as F5
    assert F5.seed_of("r/m5a_a_sf_2025-12_x_vessel_test_s2_memstageF_mar_windows.parquet") == 2
    assert F5.seed_of("r/m5a_a_b_vessel_test_s1_windows.parquet") == 1 and F5.seed_of("r/lstm_a_b_vessel_val_s0.pt") == 0



def test_paper_tables_t4_month_knn_and_stale_rows():
    """paper_tables v0.3 T4: another month is named in the region label, knn_mean and switch - knn_mean are reported
    when present, and the stale-memory directory adds its own row."""
    import paper_tables as PT
    import phase5_final as F5
    d = Path(tempfile.mkdtemp())
    try:
        rng = np.random.default_rng(3)
        n, seeds = 100, [0, 1, 2]
        df = pd.DataFrame({"window_id": np.arange(n), "mmsi": np.repeat(np.arange(10), 10), "tier_cv": "easy",
                           "scene_group": "open", "vessel_cat": "cargo", "nonoverlap": 1, "fde_cv": 100.0,
                           "fde_knn_mean": 75.0})
        for s in seeds:
            df[f"n_nb_s{s}"], df[f"g_s{s}"] = np.where(np.arange(n) % 2, 2, 0), 0.5
            for arm, base in (("agree", 50.0), ("final", 80.0), ("m0", 90.0), ("lstm", 95.0)):
                df[f"fde_{arm}_s{s}"] = base + s + rng.normal(0, 1, n)
        df = F5.add_switch(df, seeds)
        for sub in ("main", "stale"):
            (d / sub).mkdir()
            df.to_parquet(d / sub / "final_sf_2025-12_x_vessel_test.parquet", index=False)
            (d / sub / "final_sf_2025-12_x_vessel_test.json").write_text(
                json.dumps({"args": {"build": "dataset/sf_2025-12_x"}, "seeds": seeds}), encoding="utf-8")
        t4 = PT.t4(str(d / "main"), str(d / "stale"))
        assert list(t4["region"]) == ["sf 2025-12", "sf 2025-12 (memory 2025-03)"]
        assert (t4["knn_mean"] == 75.0).all() and t4.iloc[0]["switch − knn_mean"].startswith("-")
        assert PT.region_label("dataset/hrd_2025-03_c5559873") == "hrd" and PT.region_label("dataset/sf_x") == "sf"
    finally:
        shutil.rmtree(d, ignore_errors=True)



def test_diag_errors_switch_budget_and_spread():
    """diag_errors (val diagnosis, spec §12.23): the switch is agree where covered and the Φ3 final elsewhere (mean
    over seeds, headline only); budget shares sum to 1; neighbour endpoints in two groups 1 km apart give 2
    branches, the along-track component is scaled by the speed ratio, windows without neighbours get NaN / 0."""
    import diag_errors as DE
    d = Path(tempfile.mkdtemp())
    try:
        b = DE.REGIONS[1]
        n = 8
        ids = np.arange(100, 100 + n)
        cov = np.array([1, 1, 1, 1, 0, 0, 0, 0])
        c = pd.DataFrame({"window_id": ids, "mmsi": np.arange(n) // 2, "tier_cv": ["easy", "hard"] * 4,
                          "scene_group": "open", "vessel_cat": "cargo", "fde_cv": 300.0, "fde_knn_mean": 250.0,
                          "fde_knn_best": np.where(cov == 1, 100.0, np.nan)})
        for s in (0, 1, 2):
            c[f"fde_final_s{s}"] = 200.0 + s
        (d / "ceil").mkdir(); (d / "ag").mkdir()
        c.to_parquet(d / "ceil" / f"ceiling_{b}_vessel_val_gap24h.parquet", index=False)
        for s in (0, 1, 2):
            w = pd.DataFrame({"window_id": np.r_[ids, 999], "headline": np.r_[np.ones(n, int), 0],
                              "fde": np.r_[np.full(n, 150.0 + s), 1e6], "g": 0.5, "n_nb": np.r_[cov * 3, 0]})
            w.to_parquet(d / "ag" / f"m5a_{DE.S}_{b}_vessel_val_s{s}_windows.parquet", index=False)
        df, seeds = DE.load_region(b, str(d / "ceil"), str(d / "ag"))
        assert seeds == [0, 1, 2] and len(df) == n
        assert np.allclose(df["fde_switch"], np.where(cov == 1, 151.0, 201.0))
        rows = DE.budget(df, ["covered", "tier_cv"])
        assert abs(sum(r["share_error"] for r in rows) - 1) < 1e-3 and abs(sum(r["share_windows"] for r in rows) - 1) < 1e-3
        PRED = 10
        body = np.zeros((4, PRED, 2))
        body[:, -1] = [[1000, 0], [1000, 20], [500, 1000], [1000, 1000]]    # memory speed 2 for the last one
        bank = {"body": body, "speed": np.array([1.0, 1.0, 1.0, 2.0])}
        nb = -np.ones((n, 16), int)
        nb[0, :4] = [0, 1, 2, 3]
        index = {"window_id": ids, "nb": nb, "speed": np.ones(n)}
        sp = DE.spread(index, bank, ids)
        assert sp["branches"][0] == 2 and np.isnan(sp["disp"][1]) and sp["branches"][1] == 0
        assert abs(sp["sd_along"][0] - np.std([1000, 1000, 500, 500])) < 1e-9
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_diag_errors_spread_reads_each_bank_array_once():
    """An NpzFile decompresses the whole array on every key access: spread must read body / speed once, not once per
    window (v0.1 did, and ran for hours on the real banks). Same results as before."""
    import diag_errors as DE

    class Npz(dict):
        def __init__(self, *a):
            super().__init__(*a); self.reads = 0
        def __getitem__(self, k):
            self.reads += 1; return dict.__getitem__(self, k)

    rng = np.random.default_rng(0)
    n, m = 50, 30
    body = rng.normal(0, 1000, (m, 10, 2))
    bank = Npz({"body": body, "speed": rng.uniform(1, 3, m)})
    nb = rng.integers(0, m, (n, 16)); nb[::3] = -1
    ids = np.arange(n)
    index = Npz({"window_id": ids, "nb": nb, "speed": rng.uniform(1, 3, n)})
    sp = DE.spread(index, bank, ids)
    assert bank.reads <= 2 and index.reads <= 3, (bank.reads, index.reads)
    i = 1
    e = body[nb[i], -1].copy(); e[:, 0] *= index["speed"][i] / bank["speed"][nb[i]]
    assert abs(sp["disp"][i] - np.linalg.norm(e - e.mean(0), axis=1).mean()) < 1e-9 and sp["branches"][i] >= 1
    assert np.isnan(sp["disp"][0]) and sp["branches"][0] == 0


def test_diag_errors_branch_oracle():
    """v0.2 branch oracle: each branch predicts the mean endpoint of its members, the best branch is kept; the best
    single neighbour is kept too (oracle_nb). Two branches: A = {(1000,0), (1000,20)}, B = {(500,1000), (1000,1000) at
    memory speed 2 → (500,1000)}; truth (1000,10) → branch A mean exactly (0 m), best neighbour 10 m; one branch →
    oracle_branch = distance of the mean of all neighbours (= knn_mean FDE)."""
    import diag_errors as DE
    body = np.zeros((4, 10, 2))
    body[:, -1] = [[1000, 0], [1000, 20], [500, 1000], [1000, 1000]]
    bank = {"body": body, "speed": np.array([1.0, 1.0, 1.0, 2.0])}
    nb = -np.ones((3, 16), int)
    nb[0, :4] = [0, 1, 2, 3]
    nb[2, :2] = [0, 1]
    ids = np.arange(3)
    truth = np.array([[1000.0, 10.0], [0.0, 0.0], [0.0, 0.0]])
    sp = DE.spread({"window_id": ids, "nb": nb, "speed": np.ones(3)}, bank, ids, truth)
    assert sp["branches"][0] == 2 and abs(sp["oracle_branch"][0]) < 1e-9 and abs(sp["oracle_nb"][0] - 10) < 1e-9
    assert sp["branches"][2] == 1 and abs(sp["oracle_branch"][2] - np.hypot(1000, 10)) < 1e-9
    assert np.isnan(sp["oracle_branch"][1]) and np.isnan(sp["oracle_nb"][1])
    assert "oracle_branch" not in DE.spread({"window_id": ids, "nb": nb, "speed": np.ones(3)}, bank, ids)


def test_diag_errors_largest_branch_and_top3():
    """v0.3: branches in order of appearance B {(1000,0)}, A {(0,0), (0,10), (0,20)}, C {(0,1000)}, D {(2000,2000)};
    truth (2000,2000) → oracle_branch 0 (D), largest_branch = A (size 3, chosen without the truth), oracle_top3 =
    best of A and the first two singletons B, C (D left out by the stable tie order); the fine branch-count bins of
    gap_table carry the share of covered windows and the selector columns."""
    import diag_errors as DE
    body = np.zeros((6, 10, 2))
    body[:, -1] = [[0, 0], [0, 10], [0, 20], [1000, 0], [0, 1000], [2000, 2000]]
    bank = {"body": body, "speed": np.ones(6)}
    nb = -np.ones((2, 16), int)
    nb[0, :6] = [3, 0, 1, 2, 4, 5]
    nb[1, :3] = [0, 1, 2]
    ids = np.arange(2)
    truth = np.array([[2000.0, 2000.0], [0.0, 10.0]])
    sp = DE.spread({"window_id": ids, "nb": nb, "speed": np.ones(2)}, bank, ids, truth)
    assert sp["branches"][0] == 4 and abs(sp["oracle_branch"][0]) < 1e-9
    assert abs(sp["largest_branch"][0] - np.hypot(2000, 1990)) < 1e-9
    assert abs(sp["oracle_top3"][0] - np.hypot(1000, 2000)) < 1e-9
    assert sp["branches"][1] == 1 and abs(sp["largest_branch"][1]) < 1e-9 and abs(sp["oracle_top3"][1]) < 1e-9
    df = pd.DataFrame({"covered": "yes", "branches": [1, 2, 4, 5, 9, 16], "fde_switch": 100.0, "fde_knn_mean": 90.0,
                       "fde_knn_best": 10.0, "g": 0.5, "fde_oracle_branch": 20.0, "fde_oracle_top3": 30.0,
                       "fde_largest_branch": [40.0, 50, 60, 70, 80, 90]})
    rows = DE.gap_table(df, "branches", bins=[0, 1, 2, 3, 4, 8, 16], labels=["1", "2", "3", "4", "5-8", "9-16"])
    assert [r["group"] for r in rows] == ["1", "2", "4", "5-8", "9-16"]
    assert [r["n"] for r in rows] == [1, 1, 1, 1, 2] and abs(sum(r["share_covered"] for r in rows) - 1) < 1e-3
    assert rows[-1]["largest_branch"] == 85.0 and rows[-1]["switch_minus_largest"] == 15.0


def test_diag_errors_branch_selectors():
    """v0.4 selectors without the truth (spec §12.23 step 1d). Branches A {0,1,2} (largest), B {3}, C {4}; truth at
    B's endpoint. past: only neighbour 3 has the query's past (memory along-track × speed ratio: memory speed 2 with
    twice the along-track distance, scaled back by 1/2, matches exactly); time: neighbour 3 has the query's time of day 3 days earlier; type:
    B and C share the query's vessel_cat, the tie goes to B (appeared first). largest picks A and misses."""
    import diag_errors as DE
    OBS, pred = 3, 10
    body = np.zeros((5, 4, 2))
    body[:, -1] = [[1000, 0], [1000, 10], [1000, 20], [0, 1000], [-1000, 0]]
    qp = np.array([[-200.0, 0], [-100, 10], [0, 0]])
    past = np.full((5, OBS, 2), 900.0)
    past[3] = qp * [[2, 1]]
    past[4] = qp            # neighbour 4 (speed 2) has the query's past unscaled: it wins only without the speed ratio
    ok = np.ones((5, OBS), bool)
    t_end = np.array([600 + 720, 600 + 720, 600 + 720, 600 - 3 * 1440, 600 + 300]) + pred
    bank = {"body": body, "speed": np.array([1.0, 1, 1, 2, 2]), "past": past, "past_ok": ok, "t_end": t_end}
    nb = -np.ones((1, 16), int)
    nb[0, :5] = [0, 1, 2, 3, 4]
    ids = np.arange(1)
    index = {"window_id": ids, "nb": nb, "speed": np.ones(1), "t0": np.array([600])}
    sp = DE.spread(index, bank, ids, np.array([[0.0, 1000.0]]), qp[None], np.ones((1, OBS), bool),
                   np.array(["cargo"]), np.array(["pleasure"] * 3 + ["cargo"] * 2), pred)
    assert sp["branches"][0] == 3 and sp["hit_largest"][0] == 0 and abs(sp["sel_largest"][0] - np.hypot(1000, 990)) < 1e-9
    for x in ("past", "time", "type"):
        assert sp[f"hit_{x}"][0] == 1 and abs(sp[f"sel_{x}"][0]) < 1e-9, x
    df = pd.DataFrame({"covered": "yes", "branches": [2, 3, 3, 5], "mmsi": [1, 2, 3, 4], "fde_switch": 80.0,
                       **{f"sel_{x}": v for x, v in zip(DE.SELECTORS, (100.0, 50.0, 100.0, 120.0))},
                       **{f"hit_{x}": v for x, v in zip(DE.SELECTORS, (0.0, 1.0, 0.0, 0.0))}})
    t = DE.selector_table(df)
    assert t["2"]["n"] == 1 and t["3+"]["n"] == 3 and t["3+"]["past"]["hit"] == 1.0
    assert t["3+"]["past"]["minus_largest"] == [-50.0, -50.0, -50.0] and t["3+"]["type"]["minus_switch"][0] == 40.0


def test_diag_errors_branch_posteriors():
    """v0.5 (spec §12.25 step 1): p(b) ∝ Σ_{j∈b} w_j keeps the branch size. Branches A {0,1,2}, B {3}; truth in A.
    type: v0.4 argmax picks the singleton B (share 1.0 > 2/3) and misses; Laplace weights (s_b+1)/(n_b+2) give
    p(A) = 1.8 / (1.8 + 2/3). time: gaps 60, 60, 60, 0 min → h = 60, w_A = e^-½, w_B = 1. past: the query has no
    available past → equal weights (has 0, Δll 0, same median as equal weights). Weighted median: a weight larger
    than all others together pins the median to that point."""
    import diag_errors as DE
    OBS, pred = 3, 10
    body = np.zeros((4, 4, 2))
    body[:, -1] = [[1000, 0], [1000, 10], [1000, 20], [0, 1000]]
    t_end = np.array([540, 540, 540, 600]) + pred
    bank = {"body": body, "speed": np.ones(4), "past": np.zeros((4, OBS, 2)), "past_ok": np.ones((4, OBS), bool),
            "t_end": t_end}
    nb = -np.ones((1, 16), int)
    nb[0, :4] = [0, 1, 2, 3]
    ids = np.arange(1)
    index = {"window_id": ids, "nb": nb, "speed": np.ones(1), "t0": np.array([600])}
    sp = DE.spread(index, bank, ids, np.array([[1000.0, 10.0]]), np.zeros((1, OBS, 2)), np.zeros((1, OBS), bool),
                   np.array(["cargo"]), np.array(["cargo", "cargo", "pleasure", "cargo"]), pred)
    assert sp["branches"][0] == 2 and sp["hit_type"][0] == 0
    pa = 1.8 / (1.8 + 2 / 3)
    assert abs(sp["dll_type"][0] - (-np.log(pa) + np.log(0.75))) < 1e-9 and sp["has_type"][0] == 1
    wa = 3 * np.exp(-0.5)
    assert abs(sp["dll_time"][0] - (-np.log(wa / (wa + 1)) + np.log(0.75))) < 1e-9
    assert sp["has_past"][0] == 0 and sp["dll_past"][0] == 0 and sp["wmed_past"][0] == sp["wmed_prior"][0]
    e = np.array([[0.0, 0], [10, 0], [20, 0]])
    assert np.abs(DE.wmedian(e, np.array([1.0, 1, 5])) - [20, 0]).max() < 1e-3
    df = pd.DataFrame({"covered": "yes", "branches": [2, 3, 3, 4], "mmsi": [1, 2, 3, 4], "fde_switch": 80.0,
                       "wmed_prior": 100.0, **{f"has_{x}": 1.0 for x in DE.POSTERIORS},
                       **{f"dll_{x}": -0.5 for x in DE.POSTERIORS}, **{f"wmed_{x}": 90.0 for x in DE.POSTERIORS}})
    t = DE.posterior_table(df)
    assert t["3+"]["n"] == 3 and t["3+"]["type"]["dll"] == [-0.5, -0.5, -0.5]
    assert t["3+"]["past"]["minus_prior"] == [-10.0, -10.0, -10.0] and t["3+"]["time"]["minus_switch"][0] == 10.0



def test_diag_maneuvers_describe_and_verdict():
    """diag_maneuvers (spec §12.23 step 1e): synthetic windows in the course frame, 300 m/min at t0.
    0 straight and steady, no precursor; 1 turns 60° in the last minutes → turn>=45; 2 slows to ~0.4 of the speed →
    decelerate (speed_change <0.5); 3 already turning 10°/min in the past → precursor yes; 4 a past point missing →
    precursor —; 5 at 30 m/min → slow <2kn. Error mass split by precursor decides the verdict."""
    import diag_maneuvers as DM
    n, P, O, v = 6, 10, 10, 300.0
    k = np.arange(1, P + 1, dtype=float)
    body = np.zeros((n, P, 2))
    body[:, :, 0] = v * k
    a = np.radians(60)
    body[1, 7:] = body[1, 6] + v * np.arange(1, 4)[:, None] * [np.cos(a), np.sin(a)]
    body[2, :, 0] = np.cumsum(v * 0.4 * np.ones(P))
    body[5, :, 0] = 30 * k
    j = np.arange(-O + 1, 1, dtype=float)
    past = np.zeros((n, O, 2))
    past[:, :, 0] = v * j
    past[5, :, 0] = 30 * j
    h = np.radians(10 * j)                                 # heading turns 10°/min, reaching 0 at t0
    past[3] = np.cumsum(np.c_[np.cos(h), np.sin(h)] * v, axis=0)
    past[3] -= past[3, -1]
    ok = np.ones((n, O), bool)
    ok[4, -2] = False
    d = DM.describe(body, past, ok, np.array([v, v, v, v, v, 30.0]))
    assert list(d["turn"]) == ["<15", "45-90", "<15", "<15", "<15", "<15"]
    assert list(d["maneuver"]) == ["straight", "turn>=45", "decelerate", "straight", "straight", "straight"]
    assert d["speed_change"][2] == "<0.5" and d["speed_change"][0] == "0.8-1.25"
    assert list(d["precursor"]) == ["no", "no", "no", "yes", "—", "no"]
    assert list(d["slow"]) == [">=2kn"] * 5 + ["<2kn"]
    d["err"] = [1.0, 1, 1, 10, 1, 1]
    assert DM.verdict(d)["model"] and abs(sum(r["share_error"] for r in DM.table(d, "maneuver")) - 1) < 1e-3
    d["err"] = [10.0, 1, 1, 1, 1, 1]
    assert not DM.verdict(d)["model"]


def test_diag_maneuvers_precursor_uses_last_available_points():
    """v0.2: our causal loader leaves the grid points after the last report unavailable (and zero). A vessel turning
    10°/min whose last 2 grid points are unavailable must get precursor yes from its last 4 available points (v0.1
    looked at the last 4 grid points and gave — for ~99% of our windows); too few available points give —."""
    import diag_maneuvers as DM
    O, v = 10, 300.0
    j = np.arange(-O + 1, 1, dtype=float)
    h = np.radians(10 * j)
    tr = np.cumsum(np.c_[np.cos(h), np.sin(h)] * v, axis=0)
    past = np.stack([tr - tr[-3], tr - tr[-3]])
    ok = np.ones((2, O), bool)
    ok[:, -2:] = False
    ok[1, :-4] = False                                   # only 2 available points left
    past[~ok] = 0.0
    body = np.zeros((2, 10, 2))
    body[:, :, 0] = v * np.arange(1, 11)
    d = DM.describe(body, past, ok, np.full(2, v))
    assert list(d["precursor"]) == ["yes", "—"]


def test_diag_maneuvers_ctrv_base_rate_and_compare():
    """v0.3: a vessel turning 10°/min at 300 m/min (one step per minute) is continued exactly by the CTRV, also when
    its last 2 grid points are unavailable; a straight vessel gives a straight line; a still one gives NaN. base_rate
    gives the precursor shares and P(turn >= 45 | yes / no) per stratum; ctrv_compare the CTRV − model difference."""
    import diag_maneuvers as DM
    O, P, v, w = 10, 10, 300.0, np.radians(10)
    h = np.radians(20) + w * np.arange(O + P)
    tr = np.vstack([[0.0, 0.0], np.cumsum(v * np.c_[np.cos(h), np.sin(h)], axis=0)])[: O + P]
    tr -= tr[O - 1]
    past = np.stack([tr[:O], tr[:O], np.c_[v * np.arange(-O + 1, 1), np.zeros(O)], np.zeros((O, 2))])
    ok = np.ones((4, O), bool)
    ok[1, -2:] = False
    past[1, -2:] = 0.0
    out = DM.ctrv(past, ok, P)
    assert np.allclose(out[0], tr[O:]) and np.allclose(out[1], tr[O:])
    assert np.allclose(out[2], np.c_[v * np.arange(1, P + 1), np.zeros(P)]) and np.isnan(out[3]).all()
    d = pd.DataFrame({"tier": ["a", "a", "a", "b"], "precursor": ["yes", "yes", "no", "—"],
                      "maneuver": ["turn>=45", "straight", "turn>=45", "straight"],
                      "err": [100.0, 100, 100, 100], "ctrv_err": [40.0, 60, 200, np.nan], "mmsi": [1, 2, 3, 4]})
    br = {r["cell"]: r for r in DM.base_rate(d, "tier")}
    assert br["a"]["yes"] == round(2 / 3, 4) and br["a"]["p_turn45_yes"] == 0.5 and br["a"]["p_turn45_no"] == 1.0
    assert br["b"]["—"] == 1.0 and br["b"]["p_turn45_yes"] is None
    c = DM.ctrv_compare(d)
    assert c["all"]["n"] == 3 and c["all"]["of"] == 4 and c["yes"]["diff"] == [-50.0, -60.0, -40.0]
    assert c["yes"]["ctrv_better_share"] == 1.0


def test_diag_maneuvers_attractors_and_stopped_ctrv():
    """v0.4 (spec §12.25 step 2). Attractors from land_kk: row 0 open water → inactive; row 1 free run at sectors 2–3
    (starboard) and a local maximum at sector 8 (astern) → −56.25° and −180°; row 2 free run 15, 0, 1 across the
    wrap → 0°. A vessel turning 10°/min to the left (ω > 0, last segment along the course) with attractors at +60°
    and −56.25° stops turning at +60° (not at the starboard one) and then goes straight; without a target the CTRV
    keeps turning. Encounter: a crossing vessel on the starboard bow counts, a receding one (vt = 1) does not.
    attractor_info: terminal courses on the window's own attractors hit 1, the null of other windows' sets less."""
    import diag_maneuvers as DM
    land = np.full((3, 16), 0.5)
    land[0] = 0.0
    land[1, [2, 3]] = 0.0
    land[1, 8] = 0.2
    land[2, [15, 0, 1]] = 0.0
    att, active = DM.attractors(land)
    assert list(active) == [False, True, True]
    assert np.allclose(np.sort(att[1][np.isfinite(att[1])]), [-180.0, -56.25]) and np.allclose(att[2][0], 0.0)
    assert np.isnan(att[2][1:]).all() and np.isnan(att[0]).all()
    O, P, v = 10, 10, 300.0
    h = np.radians(10 * np.arange(-O + 1, 1))
    tr = np.cumsum(np.c_[np.cos(h), np.sin(h)] * v, axis=0)
    past = (tr - tr[-1])[None]
    ok = np.ones((1, O), bool)
    a2 = np.full((1, 16), np.nan)
    a2[0, :2] = [60.0, -56.25]
    tgt = DM.attractor_target(past, ok, a2)
    assert np.allclose(tgt, [60.0])
    stopped, free = DM.ctrv(past, ok, P, tgt), DM.ctrv(past, ok, P)
    assert np.allclose(DM.terminal_course(stopped), [60.0]) and DM.terminal_course(free)[0] > 90
    assert np.isnan(DM.attractor_target(past, ok, np.full((1, 16), np.nan))).all()
    vt, vd = np.zeros((2, 16)), np.zeros((2, 16))
    vt[0, 2], vd[0, 2] = 0.7, 0.9
    vt[1, 2], vd[1, 2] = 1.0, 0.9
    assert list(DM.encounter(vt, vd)) == [True, False]
    att3 = np.full((40, 16), np.nan)
    att3[:, 0] = np.where(np.arange(40) % 2, 90.0, -90.0)
    r = DM.attractor_info(att3[:, 0].copy(), att3, np.arange(40))
    assert r["hit"] == 1.0 and r["null"] < 0.8 and r["diff"][1] > 0


def test_diag_maneuvers_attractors_need_an_opening():
    """v0.4.1 (spec §12.25): open water with one land sector abeam to starboard is not an opening. v0.4 gave an
    attractor at +90° (centre of the 15-sector free run) and marked the window active; now no attractor, inactive.
    A free run of 4 sectors (90°) is open water too; one of 3 sectors between land is kept."""
    import diag_maneuvers as DM
    land = np.full((3, 16), 0.5)
    land[0] = 0.0
    land[0, 4] = 0.3
    land[1, [0, 1, 2, 3]] = 0.0
    land[2, [15, 0, 1]] = 0.0
    att, active = DM.attractors(land)
    assert list(active) == [False, False, True]
    assert np.isnan(att[:2]).all() and np.allclose(att[2][0], 0.0)


def test_diag_transplant_frames():
    """diag_transplant (spec §12.26), member paths at 300 m/min on the minute grid, OBS 4, PRED 10.
    1) Same course, member 200 m ahead, its path turns 90° left at x = 900 of its own frame (minute 3). A query in the
    same lane turns at x = 1100 and ends at (1100, 1900): F gives exactly that; L (the member's displacement)
    (900, 2100); G (the member's own endpoint) (1100, 2100).
    2) Member 100 m to the left on a straight path: F keeps the query's lane, (3000, 0); G (3000, 100).
    3) Member course 20° to the left, through the query's position: G and F 3000·(cos 20°, sin 20°); L (3000, 0).
    4) Speed ratio 0.5: L and F (1500, 0). 5) A missing past point is filled; a path of one point falls back to L."""
    import diag_transplant as DT
    O, P, v = 4, 10, 300.0
    past = np.c_[-v * np.arange(O, 0, -1), np.zeros(O)][None].repeat(5, 0)
    ok = np.ones((5, O), bool)
    ok[4, 1] = False
    straight = np.c_[v * np.arange(1, P + 1), np.zeros(P)]
    turn = np.r_[straight[:3], np.c_[np.full(P - 3, 900.0), v * np.arange(1, P - 2)]]
    body = np.stack([turn, straight, straight, straight, straight])
    ratio = np.array([1, 1, 1, 0.5, 1.0])
    dth = np.array([0, 0, -np.radians(20), 0, 0])
    off = np.array([[200.0, 0], [0, 100], [0, 0], [0, 0], [0, 0]])
    e, fb = DT.transplant(body, past, ok, ratio, dth, off)
    c, s = 3000 * np.cos(np.radians(20)), 3000 * np.sin(np.radians(20))
    assert np.allclose(e["F"], [[1100, 1900], [3000, 0], [c, s], [1500, 0], [3000, 0]], atol=1e-6)
    assert np.allclose(e["L"], [[900, 2100], [3000, 0], [3000, 0], [1500, 0], [3000, 0]])
    assert np.allclose(e["G"], [[1100, 2100], [3000, 100], [c, s], [3000, 0], [3000, 0]], atol=1e-6)
    assert fb == 0.0
    e1, fb1 = DT.transplant(np.zeros((1, P, 2)), np.zeros((1, O, 2)), np.ones((1, O), bool), [1.0], [0.0], [[50.0, 0]])
    assert fb1 == 1.0 and np.allclose(e1["F"], e1["L"])
    st = DT.window_stats(np.array([[0.0, 0], [100, 0], [1000, 0]]), np.array([0.0, 0]))
    assert st["branches"] == 2 and np.isclose(st["oracle_branch"], 50) and np.isclose(st["mean"], 1100 / 3)
    assert np.isclose(st["best"], 0) and st["median"] < 101 and np.isclose(st["largest"], 50)


def test_diag_transplant_vertex_tie():
    """v0.2: the query is closest to a corner of the member's path ((200, −100) from it, outside a left turn), so two
    segments tie. d0 is the signed distance, −√(200² + 100²), whichever segment wins; v0.1 projected on the first
    segment's normal (−100). The member path turns up at x = 600 of its frame and ends at (600, 2400); with rel
    (−800, 100) the corner is at (−200, 100) of the query frame. s = corner + 3000 m, 600 m beyond the end of the
    path, straight up → (−200, 3100), then d0 along the left normal (−1, 0) → (−200 + 223.6, 3100)."""
    import diag_transplant as DT
    O, P, v = 4, 10, 300.0
    past = np.c_[-v * np.arange(O, 0, -1), np.zeros(O)][None]
    body = np.r_[[[300.0, 0], [600, 0]], np.c_[np.full(P - 2, 600.0), v * np.arange(1, P - 1)]][None]
    e, _ = DT.transplant(body, past, np.ones((1, O), bool), [1.0], [0.0], [[-800.0, 100]])
    assert np.allclose(e["F"], [[-200 + np.hypot(200, 100), 3100]], atol=1e-6)


def test_stageF_rel_pairs_and_build():
    """stageF_rel (spec §12.27): a member 100 m north of a query heading east is 100 m to its left; of a query heading
    north, a member 100 m east is 100 m to its right; Δcourse wraps into (−π, π]. On a synthetic build: rel.npz has the
    index's shape, 0 in empty slots, |rel| = index d and |dth| = index dc."""
    import stageF_rel as SR
    rel, dth = SR.pair_rel([[0, 0], [0, 0], [0, 0]], [0.0, np.pi / 2, 3.0], [[0, 100], [100, 0], [0, 0]], [0.1, np.pi / 2, -3.0])
    assert np.allclose(rel, [[0, 100], [0, -100], [0, 0]], atol=1e-9)
    assert np.allclose(dth, [-0.1, 0.0, 6.0 - 2 * np.pi])
    d = Path(tempfile.mkdtemp())
    try:
        _train_build(d, pd.Timedelta(days=2))
        meta = SR.main([str(d)])
        ix, rl = np.load(d / "stageF" / "index.npz"), np.load(d / "stageF" / "rel.npz")
        assert np.array_equal(rl["window_id"], ix["window_id"]) and rl["rx"].shape == ix["nb"].shape
        e = ix["nb"] < 0
        assert meta["checks"]["pairs"] == int((~e).sum()) > 0
        assert (rl["rx"][e] == 0).all() and (rl["ry"][e] == 0).all() and (rl["dth"][e] == 0).all()
        assert np.allclose(np.hypot(rl["rx"], rl["ry"])[~e], ix["d"][~e], atol=0.01)
        assert np.allclose(np.degrees(np.abs(rl["dth"]))[~e], ix["dc"][~e], atol=1e-3)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_frenet_corrupt_moves_rel_with_neighbours():
    """phase5_frenet.corrupt: as phase5_agree.corrupt, and each corrupted window takes the rel block of the same
    source window as its neighbour block; windows without neighbours and the own columns never change."""
    import phase5_frenet as PF
    k = C.CFG["k"]
    b0 = PF.rel_start(k)
    c = np.random.default_rng(0).normal(size=(8, b0 + 3 * k)).astype(np.float32)
    c[:4, :k] = np.arange(4)[:, None] * k + np.arange(k)
    c[4:, :k] = -1
    c0 = c.copy()
    info = PF.corrupt({"c": c}, {"k": k, "corrupt": 0.5}, 0)
    assert info == {"corrupted": 2, "covered": 4} and not (c[4:] != c0[4:]).any()
    assert np.array_equal(c[:, 5 * k:b0], c0[:, 5 * k:b0])
    for i in range(4):
        src = [j for j in range(4) if np.array_equal(c[i, :5 * k], c0[j, :5 * k])]
        assert len(src) == 1 and np.array_equal(c[i, b0:], c0[src[0], b0:])


def test_frenet_judge():
    """--judge: switch with phase5_frenet − switch with phase5_agree, 3 seeds. Covered windows: frenet 20 m better,
    except covered easy windows of region B, 5 m worse on agree 100 m (limit +1 m) → B fails easy; uncovered windows
    count 0 whatever the values. Region C has 2 seeds only and is skipped."""
    import phase5_frenet as PF
    d = Path(tempfile.mkdtemp())
    try:
        tr = "socal_2025-03_b19c45d7"
        for reg, easy_worse in (("houston_2025-03_7bfeb419", False), ("miss_2025-03_84fad9f6", True)):
            n = 40
            cov = np.arange(n) % 2 == 0
            tier = np.where(np.arange(n) % 4 == 0, "easy", "hard")
            for s in range(3):
                a = np.full(n, 100.0)
                f = np.where(cov, 80.0, 999.0)
                if easy_worse:
                    f = np.where(cov & (tier == "easy"), 105.0, f)
                for pre, fde in (("m5a", a), ("m5f", f)):
                    pd.DataFrame({"window_id": np.arange(n), "mmsi": np.arange(n) % 10, "tier_cv": tier, "headline": 1,
                                  "fde": fde, "n_nb": cov.astype(int)}).to_parquet(
                        d / f"{pre}_{tr}_{reg}_vessel_val_s{s}_windows.parquet")
        for s in range(2):
            for pre in ("m5a", "m5f"):
                pd.DataFrame({"window_id": [0], "mmsi": [1], "tier_cv": ["hard"], "headline": 1, "fde": [1.0],
                              "n_nb": [1]}).to_parquet(d / f"{pre}_{tr}_nynj_2025-03_e1f297e0_vessel_val_s{s}_windows.parquet")
        r = PF.main(["--judge", str(d / "m5f_*_windows.parquet"), "--agree", str(d / "m5a_*_windows.parquet"), "--need", "2"])
        h, m = r["regions"]["houston_2025-03_7bfeb419"], r["regions"]["miss_2025-03_84fad9f6"]
        assert set(r["regions"]) == {"houston_2025-03_7bfeb419", "miss_2025-03_84fad9f6"}
        assert h["mean"] == -10.0 and h["covered_mean"] == -20.0 and h["better"] and h["easy_ok"]
        assert m["easy_covered_mean"] == 5.0 and m["easy_limit"] == 1.0 and not m["easy_ok"] and m["better"]
        assert r["better_regions"] == 2 and not r["pass"]
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_frenet_judge_reads_other_variants():
    """The judge of phase5_frenet also reads other variants' windows (m5b_ of phase5_frenet_lf, spec §12.28); v0.1.1
    matched only m5a / m5f and found no region."""
    import phase5_frenet as PF
    d = Path(tempfile.mkdtemp())
    try:
        name = "socal_2025-03_b19c45d7_houston_2025-03_7bfeb419_vessel_val"
        for s in range(3):
            for pre, fde in (("m5a", 100.0), ("m5b", 90.0)):
                pd.DataFrame({"window_id": np.arange(20), "mmsi": np.arange(20) % 5, "tier_cv": "hard", "headline": 1,
                              "fde": fde, "n_nb": 1}).to_parquet(d / f"{pre}_{name}_s{s}_windows.parquet")
        r = PF.main(["--judge", str(d / "m5b_*_windows.parquet"), "--agree", str(d / "m5a_*_windows.parquet"), "--need", "1"])
        assert r["regions"]["houston_2025-03_7bfeb419"]["mean"] == -10.0 and r["pass"]
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_torch_frenet_lf_candidates():
    """phase5_frenet_lf (spec §12.28): the first k candidates are the agree transplant (body × speed ratio along
    track), the last k phase5_frenet.frenet of the same neighbours; one more input (the frame flag) per candidate,
    so hidden more parameters than phase5_frenet. End to end: tag m5b_, attention mass on F in [0, 1], and 0 with
    g = 0 without neighbours."""
    import torch
    import phase5_frenet as PF
    import phase5_frenet_lf as LF
    import stageF_rel as SR
    k, O, P = C.CFG["k"], LD.OBS, LD.PRED
    rng = np.random.default_rng(0)
    bank = {"body": np.cumsum(rng.normal(0, 50, (6, P, 2)) + [250, 0], 1),
            "past": -np.cumsum(rng.normal(0, 50, (6, O, 2)) + [250, 0], 1)[:, ::-1].copy(), "past_ok": rng.random((6, O)) > 0.2}
    arch = {"hidden": 16, "k": k, "memory_dir": "stageF", "corrupt": 0.25, "transplant": "L+F"}
    m = LF.make_model(arch)
    m.set_bank(bank)
    b0 = PF.rel_start(k)
    c = np.zeros((3, b0 + 3 * k), np.float32)
    c[:, :k] = -1
    c[:, :3] = rng.integers(0, 6, (3, 3))
    c[:, k:k + 3] = rng.uniform(0.7, 1.4, (3, 3))
    c[:, b0:b0 + 3] = rng.normal(0, 1, (3, 3))
    c[:, b0 + k:b0 + k + 3] = rng.normal(0, 1, (3, 3))
    c[:, b0 + 2 * k:b0 + 2 * k + 3] = rng.uniform(-0.3, 0.3, (3, 3))
    ct = torch.from_numpy(c)
    with torch.no_grad():
        R = m.candidates(ct)
        nb = ct[:, :k].long().clamp(min=0)
        ratio = ct[:, k:2 * k]
        body = m.bank[nb]
        assert torch.allclose(R[:, :k], torch.stack([body[..., 0] * ratio[..., None], body[..., 1]], -1))
        rel = torch.stack([ct[:, b0:b0 + k], ct[:, b0 + k:b0 + 2 * k]], -1)
        want = PF.frenet(body, m.bank_past[nb], m.bank_ok[nb], ratio, rel, ct[:, b0 + 2 * k:b0 + 3 * k])
        assert torch.allclose(R[:, k:], want)
    d = Path(tempfile.mkdtemp())
    try:
        _train_build(d, pd.Timedelta(days=2))
        SR.main([str(d)])
        rf = PF.main(["--train_build", str(d), "--hidden", "16", "--epochs", "1", "--out_dir", str(d / "f")])
        r = LF.main(["--train_build", str(d), "--hidden", "16", "--epochs", "1", "--out_dir", str(d / "b")])
        assert r["tag"].startswith("m5b_") and r["versions"]["model"] == LF.VERSION and r["n_params"] == rf["n_params"] + 16
        w = pd.read_parquet(d / "b" / f"{r['tag']}_windows.parquet")
        assert w["att_F"].between(0, 1 + 1e-6).all() and (w.loc[w["n_nb"] == 0, ["att_F", "g"]] == 0).all().all()
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_torch_frenet_matches_transplant():
    """phase5_frenet.frenet (torch): the lane turn of test_diag_transplant_frames minute by minute (300 m/min, the
    member 200 m ahead turns at x = 1100 of the query frame: (300, 0), (600, 0), (900, 0), (1100, 100) … (1100, 1900));
    on random paths with missing past points, the last minute equals diag_transplant.transplant (F); a path that
    does not move gives the plain transplant. End to end: stageF_rel, training (tag m5f_, rel in the context) and
    evaluation with another build's memory."""
    import torch
    import diag_transplant as DT
    import phase5_frenet as PF
    import stageF_rel as SR
    O, P, v = 4, 10, 300.0
    past = np.c_[-v * np.arange(O, 0, -1), np.zeros(O)][None]
    straight = np.c_[v * np.arange(1, P + 1), np.zeros(P)]
    turn = np.r_[straight[:3], np.c_[np.full(P - 3, 900.0), v * np.arange(1, P - 2)]][None]
    T = lambda a: torch.tensor(np.asarray(a, float))                       # noqa: E731
    out = PF.frenet(T(turn), T(past), T(np.ones((1, O))), T([1.0]), T([[200.0, 0]]), T([0.0])).numpy()[0]
    want = np.r_[[[300, 0], [600, 0], [900, 0]], np.c_[np.full(P - 3, 1100.0), 100 + v * np.arange(P - 3)]]
    assert np.allclose(out, want, atol=1e-6)
    rng = np.random.default_rng(0)
    n = 200
    body = np.cumsum(rng.normal(0, 100, size=(n, P, 2)) + [250, 0], axis=1)
    pst = -np.cumsum(rng.normal(0, 100, size=(n, O, 2)) + [250, 0], axis=1)[:, ::-1]
    ok = rng.random((n, O)) > 0.2
    ratio, dth, off = rng.uniform(0.67, 1.5, n), rng.uniform(-0.39, 0.39, n), rng.normal(0, 120, size=(n, 2))
    e, _ = DT.transplant(body, np.where(ok[..., None], pst, 0.0), ok, ratio, dth, off)
    tf = PF.frenet(T(body), T(np.where(ok[..., None], pst, 0.0)), T(ok), T(ratio), T(off), T(dth)).numpy()
    assert np.allclose(tf[:, -1], e["F"], atol=1e-6)
    still = PF.frenet(T(np.zeros((1, P, 2))), T(np.zeros((1, O, 2))), T(np.ones((1, O))), T([1.0]), T([[50.0, 0]]), T([0.0]))
    assert np.allclose(still.numpy(), 0.0)
    d1, d2 = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
    try:
        _train_build(d1, pd.Timedelta(days=2))
        _train_build(d2, pd.Timedelta(days=3))
        SR.main([str(d1)]); SR.main([str(d2)])
        r = PF.main(["--train_build", str(d1), "--hidden", "16", "--epochs", "1", "--out_dir", str(d1 / "out")])
        assert r["tag"].startswith("m5f_") and r["versions"]["model"] == PF.VERSION and r["arch"]["transplant"] == "frenet"
        r2 = PF.main(["--train_build", str(d1), "--load_model", r["model_path"], "--eval_build", str(d2), "--out_dir", str(d2 / "out")])
        w = pd.read_parquet(d2 / "out" / f"{r2['tag']}_windows.parquet")
        assert (w.loc[w["n_nb"] == 0, "g"] == 0).all() and r2["n_params"] == r["n_params"]
    finally:
        shutil.rmtree(d1, ignore_errors=True); shutil.rmtree(d2, ignore_errors=True)


def test_multimodal_hypotheses_and_min_of_k():
    """multimodal (spec §12.29). k-means orders centres by cluster size; anchors are memory futures per unit speed
    (standing windows left out). Hypotheses: branch means of the neighbours (3 ending at (1000, 0), one at (0, 1000)),
    largest first, then anchors, skipping one whose end is within 300 m of a chosen one; at most n_max. minX@1 is
    H1; minX@K takes the first K − 1 hypotheses and never grows with K."""
    import multimodal as MM
    c, size = MM.kmeans(np.array([[0.0, 0], [0.1, 0], [0.2, 0], [10, 0]]), 2)
    assert list(size) == [3, 1] and np.allclose(c[0], [0.1, 0]) and np.allclose(c[1], [10, 0])
    P = 3
    line = lambda end: np.linspace([0, 0], end, P + 1)[1:]                       # noqa: E731
    body = np.stack([line([600, 0]), line([300, 0]), line([0, 300]), line([0, 0])])
    an = MM.anchors(body, np.array([40.0, 20.0, 20.0, 0.0]), k=2)
    assert an.shape == (2, P, 2) and np.allclose(an[0][-1], [15, 0]) and np.allclose(an[1][-1], [0, 15])
    # v0.2 regression: a near-stationary window (1 m/min, 3 km of jitter -> 3000 "minutes") is not a motion shape
    slow = np.stack([*body[:3], line([0, -3000])])
    an = MM.anchors(slow, np.array([40.0, 20.0, 20.0, 1.0]), k=2)
    assert np.allclose(an[0][-1], [15, 0]) and np.allclose(an[1][-1], [0, 15])
    nbr = np.stack([line([1000, 0]), line([1010, 0]), line([990, 0]), line([0, 1000])])
    anc = np.stack([line([1100, 0]), line([-1000, 0]), line([0, -1000])])
    h = MM.hypotheses(nbr, anc, 5)
    assert np.allclose(h[:, -1], [[1000, 0], [0, 1000], [-1000, 0], [0, -1000]])
    assert len(MM.hypotheses(nbr, anc, 2)) == 2 and np.allclose(MM.hypotheses(np.zeros((0, P, 2)), anc, 5)[:, -1], anc[:, -1])
    h1 = np.array([[10.0, 20.0], [5.0, 5.0]])
    hyp = np.array([[15.0, 8.0, np.nan], [np.nan, np.nan, np.nan]])
    assert np.array_equal(MM.min_of_k(h1, hyp, 1), h1)
    assert np.array_equal(MM.min_of_k(h1, hyp, 2), [[10, 15], [5, 5]])
    assert np.array_equal(MM.min_of_k(h1, hyp, 3), [[8, 8], [5, 5]])
    assert all((MM.min_of_k(h1, hyp, k + 1) <= MM.min_of_k(h1, hyp, k)).all() for k in range(1, 4))


def test_time_inference_bench_and_head():
    """time_inference: bench calls f warmup + reps times, syncs after each call, and returns the median of the timed
    calls only (a deterministic clock: warmup calls are not timed); head keeps the first n windows of every array."""
    import time_inference as TI
    calls, syncs = [], []
    ticks = iter([0.0, 1.0, 10.0, 13.0, 20.0, 22.0])         # timed durations 1, 3, 2 → median 2
    s = TI.bench(lambda: calls.append(1), reps=3, warmup=2, clock=lambda: next(ticks), sync=lambda: syncs.append(1))
    assert s == 2.0 and len(calls) == 5 and len(syncs) == 5
    p = {"x": np.arange(10).reshape(5, 2), "th": np.arange(5)}
    h = TI.head(p, 2)
    assert h["x"].shape == (2, 2) and list(h["th"]) == [0, 1]


def test_paper_houston_subset_independent_of_early_stopping():
    """paper_houston (spec §12.30): the train subset is the shortest prefix of whole vessels in sha1('hsub:') order
    that reaches the target window count; val/test are unchanged; the rest of train is 'unused'; the salt differs
    from the early-stopping hash, so about 10% of the subset vessels are early-stopping vessels (with the 'es:' hash
    all of them would be)."""
    import baselines as BL
    import paper_houston as H
    import stageB_manifests as SB
    rng = np.random.default_rng(0)
    n_v = 1000
    mmsi = 366000000 + np.arange(n_v)
    sp = np.where(np.arange(n_v) % 10 == 8, "val", np.where(np.arange(n_v) % 10 == 9, "test", "train"))
    per = rng.integers(5, 60, n_v)
    t = pd.DataFrame({"window_id": np.arange(per.sum()), "mmsi": np.repeat(mmsi, per), "split": np.repeat(sp, per)})
    n_target = int((t["split"] == "train").sum() * 0.25)
    s = H.subset_train(t, n_target)
    tr = s[s["split"] == "train"]
    assert len(tr) >= n_target
    kept = tr["mmsi"].unique()
    h = SB._hash01(kept, H.SALT)
    last = kept[np.argmax(h)]
    assert len(tr) - int((tr["mmsi"] == last).sum()) < n_target          # minimal: without its last vessel it is short
    assert (s.loc[s["split"].isin(["val", "test"])].equals(t.loc[t["split"].isin(["val", "test"])]))
    assert set(s["split"]) == {"train", "val", "test", "unused"} and len(s) == len(t)
    share = float((BL._hash01(kept) < 0.1).mean())
    assert 0.05 < share < 0.15, share
    assert H.subset_train(t, n_target).equals(s)                          # deterministic


def test_paper_houston_judge_unseen_only_and_count():
    """paper_houston --judge: H1 uses only windows of vessels outside the Houston train subset (seen_h = 0), and the
    verdict needs ≥ 5 of the regions to pass."""
    import paper_houston as H
    d = Path(tempfile.mkdtemp())
    try:
        rng = np.random.default_rng(1)

        def region(name, good):
            n = 400
            df = pd.DataFrame({"window_id": np.arange(n), "mmsi": np.repeat(np.arange(40), 10),
                               "seen_h": (np.repeat(np.arange(40), 10) < 10).astype(np.int8), "fde_cv": 600.0})
            for k in range(3):
                base = 500 + rng.normal(0, 5, n)
                df[f"fde_final_s{k}"] = base
                gain = np.where(df["seen_h"] == 1, -200.0, -30.0 if good else 30.0)
                df[f"fde_switch_s{k}"] = base + gain + 0.1 * k
            df.to_parquet(d / f"hval_{name}.parquet", index=False)
            (d / f"hval_{name}.json").write_text("{}", encoding="utf-8")
        for i in range(7):
            region(f"r{i}", good=i < 4)                                   # seen windows always gain: must be ignored
        j = H.judge(str(d / "hval_*.json"))
        assert j["verdict"] == {"regions": 7, "passed": 4, "pass": False}
        assert j["regions"]["r0"]["n"] == 300 and j["regions"]["r0"]["H1"]["pass"]
        assert not j["regions"]["r5"]["H1"]["pass"]
        region("r5", good=True)
        assert H.judge(str(d / "hval_*.json"))["verdict"]["pass"]
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_paper_tables_t8_cross_source_and_t9_houston():
    """paper_tables v0.7: T8 pairs the DMA-trained memory model and M0 per seed on each other source and puts the
    target-trained models beside them (not mixed in); T9 reports the Houston models on vessels outside the Houston
    training subset only, with H1 and the Southern California PAGE-Net."""
    import paper_tables as PT
    d = Path(tempfile.mkdtemp())
    try:
        (d / "xs").mkdir(), (d / "es").mkdir(), (d / "h").mkdir()
        for k, (m, a) in enumerate(((95.0, 83.0), (96.0, 83.5), (94.0, 83.1))):
            for model, v in (("m0", m), ("agree", a)):
                (d / "xs" / f"es_dma2noaa_{model}_test_s{k}.json").write_text(json.dumps(
                    {"metrics": {"ADE": v}, "gate": {"coverage": 0.155}, "reference": {"dead_reckoning": [103.65, 257.7]}}),
                    encoding="utf-8")
                (d / "es" / f"es_noaa_{model}_test_s{k}.json").write_text(json.dumps({"metrics": {"ADE": v - 3}}), encoding="utf-8")
        r = PT.t8(str(d / "xs"), str(d / "es")).iloc[0]
        assert r["target"] == "noaa" and r["seeds"] == 3 and r["memory (DMA)"] == "83.20 ± 0.26"
        assert r["memory (target)"] == "80.20 ± 0.26" and r["M0 (target)"] == "92.00 ± 1.00"
        assert r["memory − M0 (z)"].startswith("-11.80") and r["published zero-shot"] == 101.5
        rng = np.random.default_rng(2)
        n = 300
        df = pd.DataFrame({"window_id": np.arange(n), "mmsi": np.repeat(np.arange(30), 10),
                           "seen_h": (np.repeat(np.arange(30), 10) < 10).astype(np.int8), "fde_cv": 600.0})
        for s in range(3):
            for arm, base in (("m0", 550.0), ("final", 500.0), ("agree", 480.0), ("rswitch", 470.0)):
                df[f"fde_{arm}_s{s}"] = base + rng.normal(0, 3, n)
            df[f"fde_switch_s{s}"] = np.where(df["seen_h"] == 1, 100.0, 460.0) + s
        df.to_parquet(d / "h" / "hval_miss_2025-03_84fad9f6.parquet", index=False)
        r = PT.t9(str(d / "h")).iloc[0]
        u = df[df["seen_h"] == 0]
        assert r["region"] == "miss" and r["windows"] == 200
        assert r["PAGE-Net"] == round(float(u[[f"fde_switch_s{s}" for s in range(3)]].to_numpy().mean()), 2) == 461.0
        assert r["PAGE-Net − Φ3 (z) [vessel CI]"].startswith("-") and r["Houston − SoCal (z)"].startswith("-")
    finally:
        shutil.rmtree(d, ignore_errors=True)

def test_paper_docx_markdown_and_review_format():
    """paper_docx v0.1: comments and working notes leave the markdown; tables get 8 pt text and widths that keep
    numbers on one line; a wide table goes with its caption and footnotes on a landscape page; line numbers on."""
    import re
    import zipfile
    import paper_docx as PD
    md = ("# T\n\nA<sup>a,*</sup> x<sub>0</sub> <!-- note\nTODO -->\n\n![](f.png)\n\n"
          "## Remaining before this section is final\n\n- [ ] secret")
    out = PD.to_pandoc_md(md)
    assert "A^a,*^ x~0~" in out and "![](f.png){width=100%}" in out
    assert "TODO" not in out and "secret" not in out and "Remaining" not in out

    def p(t, sup=False):
        r = '<w:rPr><w:vertAlign w:val="superscript" /></w:rPr>' if sup else ""
        return f'<w:p><w:pPr><w:pStyle w:val="BodyText" /></w:pPr><w:r>{r}<w:t>{t}</w:t></w:r></w:p>'

    def tbl(rows):
        tr = "".join("<w:tr>" + "".join(f'<w:tc><w:tcPr /><w:p><w:pPr><w:pStyle w:val="Compact" /></w:pPr><w:r>'
                                          f"<w:t>{c}</w:t></w:r></w:p></w:tc>" for c in r) + "</w:tr>" for r in rows)
        return f'<w:tbl><w:tblPr><w:tblW w:type="pct" w:w="5000" /></w:tblPr><w:tblGrid></w:tblGrid>{tr}</w:tbl>'

    doc = ("<w:document><w:body>" + p("Table 1. Narrow") + tbl([["Region", "ADE"], ["socal", "576.20 ± 1.80"]])
           + p("Middle") + p("Table 2. Wide") + tbl([[f"c{k}" for k in range(12)], ["576.20 ± 1.80"] * 12])
           + p("a", sup=True) + p("Closing") + "<w:sectPr></w:sectPr>\n  </w:body></w:document>")
    sty = ('<w:styles><w:spacing w:before="180" w:after="180" /><w:tblInd w:w="0" w:type="dxa" />'
           '<w:left w:w="108" w:type="dxa" /></w:styles>')
    d = Path(tempfile.mkdtemp())
    try:
        f = str(d / "x.docx")
        with zipfile.ZipFile(f, "w") as z:
            z.writestr("word/document.xml", doc), z.writestr("word/styles.xml", sty)
        PD.format_docx(f)
        with zipfile.ZipFile(f) as z:
            t, s = z.read("word/document.xml").decode(), z.read("word/styles.xml").decode()
        assert 'w:line="480"' in s and 'w:styleId="TableText"' in s and 'w:left w:w="57"' in s
        assert "Compact" not in t and t.count("lnNumType") == 3 and t.count('w:orient="landscape"') == 1
        land = t.index('w:orient="landscape"')
        assert t.index("Middle") < t.index("Table 2. Wide") < t.index(">a<") < land < t.index("Closing")
        w = [int(x) for x in re.findall(r'<w:gridCol w:w="(\d+)" />', t[:t.index("Middle")])]
        assert len(w) == 2 and w[1] >= 14 * PD.CHAR and sum(w) <= PD.W - 2 * PD.M
    finally:
        shutil.rmtree(d, ignore_errors=True)

def test_paper_strata_join_and_switch_minus_phi3():
    """paper_strata v0.1: transceiver and gap come from the build for the given window_ids (any order) and match
    the loader; each stratum gets PAGE-Net − Φ3 as the paired per-seed difference, on the primary (unseen) set."""
    import paper_strata as PS
    d = Path(tempfile.mkdtemp())
    try:
        _stageF(d)
        wp = d / "stageB" / "windows.parquet"
        w = LD._read_tab(wp)
        ids = LD.load_split(str(d), "vessel", "val")["meta"]["window_id"].to_numpy()[::-1]
        w.loc[w["window_id"] == ids[0], "transceiver"] = "B"       # one class B window
        w.to_parquet(wp, index=False) if wp.exists() else w.to_csv(wp.with_name("windows.csv.gz"), index=False)
        x = LD.load_rows(str(d))
        r0 = int(w.loc[w["window_id"] == ids[1], "row0"].iloc[0])
        x.loc[x.index[r0 + LD.OBS + 3], "GAP_IMP"] = 1               # one bridged gap in a predicted minute
        load_rows, PS.LD.load_rows = PS.LD.load_rows, lambda b, s=None: x
        try:
            s = PS.build_strata(str(d), ids)
        finally:
            PS.LD.load_rows = load_rows
        ev = LD.load_split(str(d), "vessel", "val", x=x)
        meta = ev["meta"].set_index("window_id")
        assert set(s["transceiver"]) == {"A", "B"} and set(s["gap"]) == {"any", "none"}
        assert (s["window_id"].to_numpy() == ids).all()
        assert (s["transceiver"].to_numpy() == meta.loc[ids, "transceiver"].astype(str).to_numpy()).all()
        assert ((s["gap"] == "any").to_numpy() == (meta.loc[ids, "pred_gap_frac"] > 0).to_numpy()).all()
        df = ev["meta"][["window_id", "mmsi", "vessel_cat", "nonoverlap"]].merge(s, on="window_id")
        df["scene_group"] = "offshore"                       # no stage C in the lane build
        rng = np.random.default_rng(0)
        base = rng.uniform(100, 500, len(df))
        for k in range(3):
            df[f"fde_final_s{k}"], df[f"fde_switch_s{k}"] = base, base - (10 + k)
        df["seen_mmsi"] = 0
        df.loc[df.index[:3], "seen_mmsi"] = 1
        rows = pd.DataFrame(PS.strata_table(df, [0, 1, 2], "lane"))
        assert set(rows["stratum"]) == set(PS.STRATA) and (rows["set"] == "unseen").all()
        for st, g in rows.groupby("stratum"):
            assert g["n"].sum() == len(df) - 3, st
        multi = rows[rows["vessels"] > 1]
        assert len(multi) and np.allclose(multi["diff"], -11.0) and np.allclose(multi["se"], 0.577, atol=1e-3)
    finally:
        shutil.rmtree(d, ignore_errors=True)

def test_paper_figure_text_is_american_english():
    """Text drawn in the paper figures (string literals, not dict keys or docstrings) uses American spelling."""
    import ast, re
    bad = []
    for f in ("paper_figures.py", "paper_examples.py"):
        tree = ast.parse(Path(f).read_text(encoding="utf-8"))
        skip = {id(n.slice) for n in ast.walk(tree) if isinstance(n, ast.Subscript)}
        skip |= {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Expr)}
        for n in ast.walk(tree):
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in skip:
                if re.search(r"neighbour|colour|behaviour|harbour|grey|centre|metre", n.value, re.I):
                    bad.append((f, n.value))
    assert not bad, bad

if __name__ == "__main__":
    k = sys.argv[sys.argv.index("-k") + 1] if "-k" in sys.argv else ""
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f) and k in n]
    bad = 0
    for n, f in tests:
        try:
            f(); print(f"  ✓ {n}")
        except Exception as e:  # noqa: BLE001
            bad += 1; print(f"  ✗ {n}: {str(e).splitlines()[0] if str(e) else type(e).__name__}")
            if "-v" in sys.argv: traceback.print_exc()
    print(f"\n{len(tests) - bad} πέρασαν, {bad} απέτυχαν από {len(tests)}")
    sys.exit(1 if bad else 0)
