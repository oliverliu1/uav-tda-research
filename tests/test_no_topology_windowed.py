import numpy as np
import pandas as pd
import pytest

from uav_tda import config, no_topology_windowed as ntw
from uav_tda.metrics import NORMAL


def test_window_scores_are_means_normalized_on_validation_windows():
    rng = np.random.default_rng(0)
    frames = {"val": pd.DataFrame({"label": [NORMAL] * 45}),
              "test": pd.DataFrame({"label": [NORMAL] * 20 + ["Sybil Attack"] * 25})}
    for f in frames.values():
        for m in config.MANIFOLDS:
            f[f"W2_{m}"] = rng.normal(size=len(f)) + 5 * (f["label"] != NORMAL)
    df = ntw.window_run(frames, 10)["window_df"]
    assert list(df["majority_label"]) == [NORMAL] * 2 + ["Sybil Attack"] * 2
    v, t = frames["val"]["W2_c2"].to_numpy(), frames["test"]["W2_c2"].to_numpy()
    ref = v[:40].reshape(4, 10).mean(axis=1)
    assert df["Z2_c2"][2] == pytest.approx((t[20:30].mean() - ref.mean()) / ref.std())
    assert np.allclose(df["Z2_all_three"], sum(df[f"Z2_{m}"] for m in config.MANIFOLDS))
    shuffled = ntw.window_run(frames, 10, order_seed=3)
    order = np.random.default_rng(3).permutation(45)
    assert shuffled["window_df"]["W2_c2"][0] == pytest.approx(t[order[:10]].mean())
