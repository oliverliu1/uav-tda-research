"""Windowed evaluation with mu and sigma from training Normal Traffic only.

Reruns the published 80-run grid (4 window sizes x 10 FlowID-order repeats and
10 shuffle controls) through the unchanged `windowed` functions, on the inputs
`normal_scaling.prepare` built: same splits, normal-only scaler and filtration
caps. The published arm is read from the committed `rebuild/windowed` runs.

Runs live in the `.cache/normal-scaling/` workspace; tables in
`results/tables/rebuild/normal_scaling/windowed/`.
"""
from __future__ import annotations

import faulthandler
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, normal_scaling as ns, windowed
from .manuscript import rank_auc
from .metrics import ATTACK_CLASSES, MANIFOLD_SUBSETS, NORMAL
from .paths import REPO_ROOT
from .provenance import write_provenance
from .workspace import Workspace

ENTRY_WATCHDOG_S = 3600.0
BLOCK_LEN = 10           # the block length reported beside the published windowed intervals
DEBUG_GRID = [(200, "ordered", 0), (200, "shuffled", 0)]
SCORE_COLUMNS = ["window_idx", "start_pos", "majority_label", "attack_frac",
                 *[f"W2_{m}" for m in config.MANIFOLDS], *[f"Z2_{m}" for m in config.MANIFOLDS],
                 "Z2_all_three"]


def run_entry(ws: Workspace, w: int, arm: str, k: int) -> None:
    """One grid entry. The timer kills this worker if hera never returns."""
    faulthandler.dump_traceback_later(ENTRY_WATCHDOG_S, exit=True, file=sys.__stderr__)
    t0 = time.perf_counter()
    try:
        windowed.run_campaign_entry(ws, w, arm, k)
    finally:
        faulthandler.cancel_dump_traceback_later()
    print(f"[windowed] {time.strftime('%m-%d %H:%M')} W={w} {arm}{k} done in "
          f"{time.perf_counter() - t0:.0f} s", flush=True)


def run_grid(ws: Workspace, n_jobs: int = 3, debug: bool = False) -> None:
    """Every missing entry; a rerun continues where the last one stopped."""
    from joblib import Parallel, delayed

    todo = windowed.missing_runs(ws)
    if debug:
        todo = [t for t in todo if t in DEBUG_GRID]
    print(f"[windowed] {len(todo)} runs to do, {n_jobs} workers", flush=True)
    Parallel(n_jobs=n_jobs, batch_size=1)(delayed(run_entry)(ws, *t) for t in todo)


def time_both_arms(ws: Workspace, sizes=config.WINDOW_SIZES) -> pd.DataFrame:
    """Seconds per window for both arms, one process, nothing else running.

    The grid's own timings are taken with several workers and are not comparable.
    """
    rows = []
    for i, w in enumerate(sizes):
        arms = [("published", Workspace.default()), ("normal_only", ws)]
        for arm, workspace in (arms if i % 2 == 0 else arms[::-1]):
            faulthandler.dump_traceback_later(ENTRY_WATCHDOG_S, exit=True, file=sys.__stderr__)
            _, _, t = windowed.run_windowed(workspace, w)
            faulthandler.cancel_dump_traceback_later()
            rows.append({"w": w, "arm": arm, "n_windows": t["n_windows"],
                         "marginal_s": (t["total_s"] - t["baseline_s"]) / t["n_windows"],
                         "baseline_s": t["baseline_s"]})
            print(f"[windowed] timed W={w} {arm}: {rows[-1]['marginal_s']:.4f} s/window", flush=True)
    return pd.DataFrame(rows)


def _ordered(runs: list, w: int) -> list:
    return [r["window_df"] for r in sorted(runs, key=lambda r: r["k"])
            if r["w"] == w and r["arm"] == "ordered"]


def _mean_auc(positive: np.ndarray):
    """Mean AUC across repeats; ``scores`` is (n_windows, n_repeats)."""
    def stat(idx, scores):
        return float(np.mean([rank_auc(positive[idx], s) for s in scores[idx].T]))
    return stat


def compare(published: list, normal_only: list, B: int = 1000, n_jobs: int = 3) -> pd.DataFrame:
    """Paired FlowID-order comparison per window size: detection and attribution AUC.

    Both arguments are `windowed.load_all_runs` lists. Window sizes missing
    from either are skipped; windows must match between the arms.
    """
    from joblib import Parallel, delayed

    jobs = []
    for w in config.WINDOW_SIZES:
        a, b = _ordered(published, w), _ordered(normal_only, w)
        if not a or not b:
            continue
        labels = a[0]["majority_label"].to_numpy()
        for df in (*a, *b):
            if not (np.array_equal(df["majority_label"], labels)
                    and np.array_equal(df["start_pos"], a[0]["start_pos"])):
                raise ValueError(f"W={w}: the arms do not contain the same windows")

        def scores(col, a=a, b=b):
            return tuple(np.column_stack([d[col].to_numpy(dtype=float) for d in x]) for x in (a, b))

        for subset in MANIFOLD_SUBSETS:
            jobs.append(((w, "detection_auc", "any attack", subset),
                         labels != NORMAL, scores(f"Z2_{subset}"), labels))
        for attack in ATTACK_CLASSES:
            if (labels == attack).any():
                for m in config.MANIFOLDS:
                    jobs.append(((w, "attribution_auc", attack, m),
                                 labels == attack, scores(f"W2_{m}"), labels))
    results = Parallel(n_jobs=n_jobs)(
        delayed(ns.paired_intervals)(_mean_auc(pos), x, y, labels, block_len=BLOCK_LEN, B=B)
        for _, pos, (x, y), labels in jobs)
    return pd.DataFrame([{"w": k[0], "measure": k[1], "attack_class": k[2], "subset": k[3],
                          "n_positive": int(pos.sum()), "n_windows": len(pos), **r}
                         for (k, pos, _, _), r in zip(jobs, results)])


def _table(df: pd.DataFrame, header: list, row) -> list:
    return ["| " + " | ".join(header) + " |", "|---" * len(header) + "|",
            *["| " + " | ".join(row(r)) + " |" for _, r in df.iterrows()], ""]


def render(cmp: pd.DataFrame, shuffled: pd.DataFrame, timing: "pd.DataFrame | None",
           B: int, debug: bool = False) -> str:
    def cells(r):
        return [*(f"{r[k]:.4f} [{r[k + '_lo']:.3f}, {r[k + '_hi']:.3f}]"
                  for k in ("published", "normal_only")),
                f"{r['diff']:+.4f} [{r['diff_lo']:+.3f}, {r['diff_hi']:+.3f}]"]

    det = cmp[cmp["measure"] == "detection_auc"]
    att = cmp[cmp["measure"] == "attribution_auc"]
    lines = ["# Normal-only feature scaling: windowed comparison", ""]
    if debug:
        lines += ["**Debug output. Do not cite.**", ""]
    lines += [
        "Generated by `uav-tda normal-scaling-windowed`; not signed off by the author.", "",
        "The published arm takes mu and sigma from the whole training split; the normal-only arm "
        "takes them from training Normal Traffic, with filtration caps, validation baselines and "
        "z-normalization recomputed. Windows, labels and all other settings are the same.", "",
        f"Intervals: 95%, within-class block bootstrap over windows (block {BLOCK_LEN}, B={B}), "
        "same resamples for both arms, AUC averaged over the FlowID-order repeats. Few "
        "independent label runs exist, so they are indicative.", "",
        "## Detection AUC (z-normalized sum, FlowID order)", "",
        *_table(det, ["W", "Subspaces", "Published", "Normal-only", "Difference"],
                lambda r: [str(r["w"]), r["subset"], *cells(r)]),
        "## Attribution: windows of one majority class against all other windows", "",
        *_table(att, ["W", "Attack", "Windows", "Subspace", "Published", "Normal-only", "Difference"],
                lambda r: [str(r["w"]), r["attack_class"], str(r["n_positive"]), r["subset"], *cells(r)]),
        "## Shuffle control (all three subspaces, mean over seeds)", "",
        *_table(shuffled, ["W", "Published", "Normal-only"],
                lambda r: [str(int(r["w"])), f"{r['published']:.4f}", f"{r['normal_only']:.4f}"])]
    if timing is not None:
        wide = timing.pivot(index="w", columns="arm", values="marginal_s").reset_index()
        lines += ["## Seconds per window", "",
                  "One run per arm in one process on this machine, baseline setup excluded.", "",
                  *_table(wide, ["W", "Published", "Normal-only"],
                          lambda r: [str(int(r["w"])), f"{r['published']:.4f}",
                                     f"{r['normal_only']:.4f}"])]
    return "\n".join(lines)


def write_report(debug: bool = False, B: int = 1000) -> Path:
    ws = ns.cache_workspace(debug)
    if not debug and windowed.missing_runs(ws):
        raise RuntimeError(f"{len(windowed.missing_runs(ws))} windowed runs are missing")
    out = ns.result_dir(ws, debug) / "windowed"
    out.mkdir(parents=True, exist_ok=True)
    published, new = (windowed.load_all_runs(x) for x in (Workspace.default(), ws))
    detection = windowed.build_detection_table(ws, B=B)
    pub_detection = pd.read_csv(Workspace.default().tables_dir / "rebuild" / "windowed"
                                / "windowed_detection.csv")
    shuffled = pd.merge(*[
        d[(d["arm"] == "shuffled") & (d["subset"] == "all_three") & (d["scoring"] == "znorm")]
        [["w", "mean"]].rename(columns={"mean": name})
        for name, d in (("published", pub_detection), ("normal_only", detection))], on="w")
    cmp = compare(published, new, B=B)
    timing_path = ws.root / "windowed_timing.csv"
    timing = pd.read_csv(timing_path) if timing_path.exists() else None
    tables = {
        "comparison": cmp, "windowed_detection": detection,
        "windowed_attribution": windowed.build_windowed_attribution_table(ws, B=B),
        "contamination_curve": windowed.build_contamination_table(ws),
        "window_dependence": windowed.build_window_dependence_table(ws, B=B),
        "window_scores": pd.concat([r["window_df"][SCORE_COLUMNS].assign(w=r["w"], arm=r["arm"], k=r["k"])
                                    for r in new], ignore_index=True),
        "run_stats": pd.DataFrame([{"w": r["w"], "arm": r["arm"], "k": r["k"], "manifold": m,
                                    "val_mean": s[0], "val_std": s[1]}
                                   for r in new for m, s in r["stats"].items()]),
    }
    if timing is not None:
        tables["timing"] = timing
    for name, df in tables.items():
        path = out / f"{name}.csv"
        df.to_csv(path, index=False)
        write_provenance(path, {"B": B, "block_len": BLOCK_LEN, "scaler_fit": "normal", "debug": debug})
    doc = (out if debug else REPO_ROOT / "paper") / "NORMAL_SCALING_WINDOWED_RESULTS.md"
    doc.write_text(render(cmp, shuffled, timing, B, debug))
    return doc


def run_campaign(n_jobs: int = 3, debug: bool = False) -> Path:
    """Grid, then timing on an idle machine, then the report. Rerun to resume."""
    ws = ns.cache_workspace(debug)
    ns.prepare(ws)
    run_grid(ws, n_jobs=n_jobs, debug=debug)
    timing_path = ws.root / "windowed_timing.csv"
    if not timing_path.exists():
        time_both_arms(ws, (200,) if debug else config.WINDOW_SIZES).to_csv(timing_path, index=False)
    path = write_report(debug=debug, B=50 if debug else 1000)
    print(f"[windowed] finished: {path}", flush=True)
    return path
