import numpy as np
import pandas as pd
import pytest

from uav_tda import config, no_topology as nt
from uav_tda.metrics import NORMAL
from uav_tda.workspace import Workspace


@pytest.mark.parametrize("name", ["nearest", "iforest"])
def test_baseline_scores_far_flows_higher(tmp_path, name):
    ws = Workspace.at(tmp_path)
    ws.ensure()
    rng = np.random.default_rng(0)
    labels = {"train": [NORMAL] * 80 + ["Sybil Attack"] * 20, "val": [NORMAL] * 20 + ["Sybil Attack"] * 5,
              "test": [NORMAL] * 20 + ["Sybil Attack"] * 20}
    for split, lab in labels.items():
        pd.DataFrame({config.LABEL_COLUMN: lab}).to_csv(ws.outputs_dir / f"labels_{split}.csv", index=False)
        for m, cols in config.MANIFOLDS.items():
            x = rng.normal(size=(len(lab), len(cols))) + 8 * (np.array(lab) != NORMAL)[:, None]
            pd.DataFrame(x, columns=cols).to_csv(ws.outputs_dir / f"{m}_{split}.csv", index=False)
    np.save(ws.outputs_dir / "reference_indices.npy", np.arange(50))
    frames, seconds = nt.baseline_frames(ws, name)
    assert (frames["val"]["label"] == NORMAL).all() and len(frames["val"]) == 20 and seconds > 0
    t = frames["test"]
    for m in config.MANIFOLDS:
        assert t.loc[t.label != NORMAL, f"W2_{m}"].min() > t.loc[t.label == NORMAL, f"W2_{m}"].max()
    if name == "nearest":
        x = pd.read_csv(ws.outputs_dir / "c2_test.csv").values[0]
        ref = pd.read_csv(ws.outputs_dir / "c2_train.csv").values[:50]
        assert t["W2_c2"][0] == pytest.approx(np.sqrt(((ref - x) ** 2).sum(1)).min())
