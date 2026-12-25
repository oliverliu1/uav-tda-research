import numpy as np
import pandas as pd
import pytest

from uav_tda import config, normal_scaling as ns, normal_scaling_reference as nr
from uav_tda.metrics import ATTACK_CLASSES, MANIFOLD_SUBSETS, NORMAL


def _arm(shift, rng, n=100):
    out = {}
    for split, labels in (("val", np.repeat(NORMAL, 40)),
                          ("test", np.repeat([NORMAL, *ATTACK_CLASSES], n // 5))):
        df = pd.DataFrame({"row_idx": np.arange(len(labels)), "label": labels})
        for m in config.MANIFOLDS:
            df[f"W2_{m}"] = rng.normal(size=len(df)) + shift * (labels != NORMAL)
        for subset, members in MANIFOLD_SUBSETS.items():
            df[f"W2_{subset}"] = sum(df[f"W2_{m}"] for m in members)
        out[split] = df
    return out


def test_contrasts_split_the_change_into_its_two_steps(monkeypatch):
    rng = np.random.default_rng(0)
    arms = {"published": _arm(0.2, rng), "swapped": _arm(3.0, rng), "normal_only": _arm(3.0, rng)}
    monkeypatch.setattr(ns, "_published_frames", lambda: arms["published"])
    df = nr.contrasts(arms, B=20)
    d = df[(df.measure == "detection_auc") & (df.subset == "all_three")].set_index("contrast")
    assert d.loc["scaling", "diff"] + d.loc["reference", "diff"] == pytest.approx(d.loc["both", "diff"])
    assert d.loc["scaling", "end"] == d.loc["reference", "start"]
    assert d.loc["scaling", "diff_lo"] > 0
    assert (df["block_len"] == ns.BLOCK_LEN).all()
    assert "Both" in nr.render(df, dict.fromkeys(config.MANIFOLDS, 1.0), 40, 100, 20)
