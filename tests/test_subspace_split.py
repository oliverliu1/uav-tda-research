import numpy as np
import pandas as pd
import pytest

from uav_tda import config, subspace_split as sp
from uav_tda.metrics import NORMAL
from uav_tda.workspace import Workspace


def test_joint_scores_use_all_features(tmp_path):
    ws = Workspace.at(tmp_path)
    ws.ensure()
    rng = np.random.default_rng(0)
    data = {}
    for split, n in (("train", 60), ("val", 20), ("test", 15)):
        pd.DataFrame({config.LABEL_COLUMN: [NORMAL] * (n - 5) + ["Sybil Attack"] * 5}).to_csv(
            ws.outputs_dir / f"labels_{split}.csv", index=False)
        for m, cols in config.MANIFOLDS.items():
            data[split, m] = rng.normal(size=(n, len(cols)))
            pd.DataFrame(data[split, m], columns=cols).to_csv(ws.outputs_dir / f"{m}_{split}.csv", index=False)
    np.save(ws.outputs_dir / "reference_indices.npy", np.arange(30))
    got = sp.joint_scores(ws, "nearest")
    sq = sum(((data["train", m][:30] - data["test", m][3]) ** 2).sum(1) for m in config.MANIFOLDS)
    assert got["test"][3] == pytest.approx(np.sqrt(sq).min())
    assert len(got["val"]) == 15 and len(got["test"]) == 15
    assert len(sp.joint_scores(ws, "iforest")["test"]) == 15
    with pytest.raises(ValueError):
        sp.joint_scores(ws, "other")
