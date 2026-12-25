import numpy as np
import pandas as pd
import pytest

from uav_tda import config, normal_scaling_windowed as nw, windowed
from uav_tda.metrics import ATTACK_CLASSES, MANIFOLD_SUBSETS, NORMAL
from uav_tda.workspace import Workspace


def _run(w, k, shift, rng, n=80):
    labels = np.repeat([NORMAL, *ATTACK_CLASSES], n // 5)
    df = pd.DataFrame({"window_idx": range(n), "start_pos": np.arange(n) * w, "majority_label": labels,
                       "attack_frac": (labels != NORMAL).astype(float)})
    for m in config.MANIFOLDS:
        df[f"W2_{m}"] = rng.normal(size=n) + shift * (labels != NORMAL)
        df[f"Z2_{m}"] = df[f"W2_{m}"]
    for subset, members in MANIFOLD_SUBSETS.items():
        df[f"Z2_{subset}"] = sum(df[f"Z2_{m}"] for m in members)
    return {"w": w, "arm": "ordered", "k": k, "window_df": df}


def test_compare_pairs_the_arms():
    rng = np.random.default_rng(0)
    weak = [_run(25, k, 0.3, rng) for k in range(2)]
    strong = [_run(25, k, 4.0, rng) for k in range(2)]
    cmp = nw.compare(weak, strong, B=30, n_jobs=1).set_index(["measure", "attack_class", "subset"])
    r = cmp.loc[("detection_auc", "any attack", "all_three")]
    assert r["diff"] == pytest.approx(r["normal_only"] - r["published"]) and r["diff_lo"] > 0
    assert len(cmp) == len(MANIFOLD_SUBSETS) + 12
    same = nw.compare(weak, weak, B=10, n_jobs=1)
    assert (same[["diff", "diff_lo", "diff_hi"]] == 0).all().all()


def test_compare_rejects_different_windows():
    rng = np.random.default_rng(1)
    a, b = _run(25, 0, 1, rng), _run(25, 0, 1, rng)
    b["window_df"]["start_pos"] += 1
    with pytest.raises(ValueError, match="same windows"):
        nw.compare([a], [b], B=5, n_jobs=1)


def test_grid_runs_only_what_is_missing(tmp_path, monkeypatch):
    ws = Workspace.at(tmp_path)
    done = windowed._run_paths(ws, 25, "ordered", 0)
    done["csv"].parent.mkdir(parents=True)
    for p in done.values():
        p.write_text("x")
    calls = []
    monkeypatch.setattr(nw, "run_entry", lambda ws, *t: calls.append(t))
    nw.run_grid(ws, n_jobs=1)
    assert len(calls) == 79 and (25, "ordered", 0) not in calls
