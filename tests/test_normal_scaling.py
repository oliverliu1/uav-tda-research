import json

import numpy as np
import pandas as pd
import pytest

from uav_tda import config, data, exact, latency, metrics, normal_scaling as ns, probe, tda


def _split_frames():
    train = pd.DataFrame({"x": [0.0, 2.0, 100.0, 300.0]})
    return train, pd.DataFrame({"x": [1.0]}), pd.DataFrame({"x": [3.0]})


def test_scaler_uses_only_masked_rows():
    train, val, test = _split_frames()
    out = data.scale_manifold(train, val, test, fit_mask=np.array([True, True, False, False]))
    assert out[3].mean_[0] == 1.0 and out[3].scale_[0] == 1.0
    assert out[0]["x"].tolist() == [-1.0, 1.0, 99.0, 299.0]
    assert out[2]["x"].tolist() == [2.0]


def test_default_scaling_is_whole_train():
    train, val, test = _split_frames()
    scaler = data.scale_manifold(train, val, test)[3]
    assert scaler.mean_[0] == train["x"].mean()
    assert scaler.scale_[0] == pytest.approx(train["x"].std(ddof=0))


def test_run_prep_rejects_unknown_fit(tmp_path):
    from uav_tda.workspace import Workspace
    with pytest.raises(ValueError, match="scaler_fit"):
        data.run_prep(Workspace.at(tmp_path), scaler_fit="attacks")


def _toy_scoring(rng):
    clouds = {m: rng.normal(size=(25, len(c))) for m, c in config.MANIFOLDS.items()}
    caps = tda.compute_max_edge_lengths(clouds)
    baselines = {}
    for m, pts in clouds.items():
        hd = config.MAX_HOM_DIM[m]
        diag = tda._persistence_for_point(pts[-1], pts[:-1], caps[m], hd + 1,
                                          config.SPARSE_RIPS_EPSILON[m])
        baselines[m] = {d: probe._slice_dim(diag, d, caps[m]) for d in range(hd + 1)}
    return clouds, caps, baselines


def test_flows_beyond_the_cap_get_one_physical_score():
    clouds, caps, baselines = _toy_scoring(np.random.default_rng(0))
    far = {m: np.stack([np.full(len(c), 50.0), np.full(len(c), 9000.0)])
           for m, c in config.MANIFOLDS.items()}
    rows = ns.score_chunk(far, clouds, caps, baselines, watchdog_s=0)
    assert rows[0]["W2_physical"] == pytest.approx(rows[1]["W2_physical"], rel=0.02)
    assert rows[0]["n_timeouts"] == 0


def _frame(rng, n, split, shift=0.0):
    labels = (np.repeat(config.EXPECTED_CLASSES, n) if split == "test"
              else np.repeat(metrics.NORMAL, n))
    df = pd.DataFrame({"row_idx": np.arange(len(labels)), "label": labels})
    for m in config.MANIFOLDS:
        df[f"W2_{m}"] = rng.random(len(df)) + shift * (df["label"] != metrics.NORMAL)
    df["n_timeouts"], df["approx_flag"] = 0, False
    for s, ms in metrics.MANIFOLD_SUBSETS.items():
        df[f"W2_{s}"] = sum(df[f"W2_{m}"] for m in ms)
    return df


def test_compare_pairs_the_arms():
    rng = np.random.default_rng(1)
    arm = {"val": _frame(rng, 60, "val"), "test": _frame(rng, 60, "test", 0.2)}
    same = ns.compare(arm, arm, B=10, n_jobs=1)
    assert (same[["diff", "diff_lo", "diff_hi"]] == 0).all().all()
    better = {"val": arm["val"], "test": _frame(rng, 60, "test", 0.9)}
    cmp = ns.compare(arm, better, B=10, n_jobs=1).set_index(["measure", "attack_class", "subset"])
    row = cmp.loc[("detection_auc", "any attack", "all_three")]
    stats = metrics.znorm_stats_from_val(arm["val"])
    assert row["published"] == pytest.approx(
        metrics.binary_auc_by_subset_znorm(arm["test"], stats)["all_three"])
    assert row["diff_lo"] > 0
    shuffled = {**arm, "test": arm["test"].iloc[::-1]}
    with pytest.raises(ValueError, match="same test flows"):
        ns.compare(arm, shuffled, B=2)


def test_resume_and_consolidate_roundtrip(tmp_path, monkeypatch):
    """Finished shards are kept, all rows land once, and exact.py can read the result."""
    from uav_tda.workspace import Workspace
    ws = Workspace.at(tmp_path / "cache")
    ws.ensure()
    rng = np.random.default_rng(2)
    clouds, caps, _ = _toy_scoring(rng)
    for split in ("train", "val", "test"):
        n = 25 if split == "train" else 7
        for m, cols in config.MANIFOLDS.items():
            pts = clouds[m] if split == "train" else rng.normal(size=(n, len(cols)))
            pd.DataFrame(pts, columns=cols).to_csv(ws.outputs_dir / f"{m}_{split}.csv", index=False)
        labels = [metrics.NORMAL] * 4 + ["Sybil Attack"] * (n - 4)
        pd.DataFrame({"label": labels}).to_csv(ws.outputs_dir / f"labels_{split}.csv", index=False)
    np.save(ws.outputs_dir / "reference_indices.npy", np.arange(25))
    (ws.outputs_dir / "max_edge_lengths.json").write_text(json.dumps(caps))
    # From the CSVs, as in `prepare`: the CSV round trip moves points by one rounding
    # unit, and hera never returns on diagrams that differ by that little.
    ns._save_baselines(latency._compute_fresh_baselines(ws), ws.root / "baselines", {})
    monkeypatch.setattr(ns, "SHARD_SIZE", 4)

    ns.score_all(ws, n_jobs=1)
    shards = sorted((ws.root / "shards").glob("*.csv"))
    assert len(shards) == 3                       # 4 val Normal + 7 test
    keep = shards[0].read_bytes()
    shards[1].unlink()
    with pytest.raises(ValueError, match="planned rows"):
        ns.consolidate(ws, tmp_path / "out")
    ns.score_all(ws, n_jobs=1)
    assert shards[0].read_bytes() == keep

    ns.consolidate(ws, tmp_path / "out")
    test = exact.assemble_distances(tmp_path / "out" / "exact", "test")
    assert test["row_idx"].tolist() == list(range(7))
    assert len(exact.assemble_distances(tmp_path / "out" / "exact", "val")) == 4
