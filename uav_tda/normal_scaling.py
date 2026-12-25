"""Per-flow evaluation with mu and sigma from training Normal Traffic only.

The published detector standardizes features with statistics of the whole
training split, about 79% attack flows. This campaign refits the scaler on the
training Normal flows and recomputes everything downstream (reference cloud,
filtration caps, baseline barcodes, val-Normal z-norm, threshold) for the
0.9082 configuration (full diagrams, hera delta<=0.01), on the same splits.
The published arm is read from the committed `rebuild/exact` shards.

Rips and W2 run back to back in the worker, through the same functions as the
published campaign (`tda._persistence_for_point`, `exact.direct_w2_flow`), so
no diagrams are stored. Flows are scored in one fixed random order: whatever
has finished is an unbiased sample, usable for an interim comparison.

Intermediates live in `.cache/normal-scaling/` (gitignored); tables in
`results/tables/rebuild/normal_scaling/`.
"""
from __future__ import annotations

import dataclasses
import faulthandler
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import artifacts, config, data, exact, latency, manuscript, metrics, tda
from .metrics import ATTACK_CLASSES, MANIFOLD_SUBSETS, NORMAL
from .paths import DATA_PATH, REPO_ROOT
from .provenance import write_provenance
from .workspace import Workspace

log = logging.getLogger("uav_tda.normal_scaling")

ORDER_SEED = 0
SHARD_SIZE = 240
CHUNK_SIZE = 8            # 30 chunks per shard: divides evenly among 3, 5 or 6 workers
DEBUG_FLOWS = 60
FLOW_WATCHDOG_S = 900.0
BLOCK_LEN = 250          # the block length quoted beside 0.9082
LATENCY_BLOCKS = 3       # arms alternate block by block, so drift hits both
LATENCY_FLOWS_PER_BLOCK = 10
DISTANCE_COLUMNS = ["row_idx", "label", *[f"W2_{m}" for m in config.MANIFOLDS],
                    "n_timeouts", "approx_flag"]


def cache_workspace(debug: bool = False) -> Workspace:
    root = REPO_ROOT / ".cache" / ("normal-scaling-debug" if debug else "normal-scaling")
    return dataclasses.replace(Workspace.at(root), data_csv=DATA_PATH)


def result_dir(ws: Workspace, debug: bool = False) -> Path:
    base = ws.root if debug else REPO_ROOT / "results" / "tables" / "rebuild"
    return base / "normal_scaling"


# ---------------------------------------------------------------------------
# Setup: scaler, reference cloud, caps, baselines (computed once)
# ---------------------------------------------------------------------------


def _assert_same_splits(ws: Workspace, published: Workspace) -> None:
    for split in ("train", "val", "test"):
        a = np.load(ws.outputs_dir / f"{split}_indices.npy")
        b = np.load(published.outputs_dir / f"{split}_indices.npy")
        if not np.array_equal(a, b):
            raise AssertionError(f"{split} split differs from the published one")


def _save_baselines(baselines: dict, out_dir: Path, params: dict) -> None:
    """Same files and manifest layout as `exact.persist_baselines`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict = {"created_utc": datetime.now(timezone.utc).isoformat(), "manifolds": {}}
    for m, per_dim in baselines.items():
        manifest["manifolds"][m] = {}
        for dim, arr in per_dim.items():
            name = f"baselines_{m}_dim{dim}.npy"
            np.save(out_dir / name, arr)
            manifest["manifolds"][m][str(dim)] = {"file": name, "shape": list(arr.shape)}
    path = out_dir / exact.BASELINES_MANIFEST_NAME
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    write_provenance(path, params)


def prepare(ws: Workspace) -> None:
    """Build every normal-only input once; later calls (resumes) are no-ops."""
    done = ws.root / "prepared.json"
    if done.exists():
        return
    ws.ensure()
    data.run_prep(ws, scaler_fit="normal")
    _assert_same_splits(ws, Workspace.default())
    ref = tda.sample_reference_indices(ws, config.PRIMARY_SEED)
    np.save(ws.outputs_dir / "reference_indices.npy", ref)
    caps = tda.compute_max_edge_lengths(tda.compute_reference_clouds(ws, ref))
    (ws.outputs_dir / "max_edge_lengths.json").write_text(json.dumps(caps, indent=2))
    # Sparse Rips is nondeterministic: one realization, shared by val and test.
    _save_baselines(latency._compute_fresh_baselines(ws), ws.root / "baselines",
                    {"scaler_fit": "normal", "max_edge_lengths": caps})
    published_ref = np.load(Workspace.default().outputs_dir / "reference_indices.npy")
    done.write_text(json.dumps({
        "max_edge_lengths": caps,
        "reference_overlap_with_published": len(set(ref.tolist()) & set(published_ref.tolist())),
    }, indent=2))


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def score_chunk(points: dict, clouds: dict, caps: dict, baselines: dict,
                watchdog_s: float = FLOW_WATCHDOG_S) -> "list[dict]":
    """W2 per manifold for a few flows; ``points[m]`` is (n, d_m), already scaled.

    A hera call that never returns cannot be interrupted from Python, so each
    flow arms a C-level timer that kills this worker, which stops the campaign
    with an error (never a silent wrong value).
    """
    rows = []
    n = len(next(iter(points.values())))
    for i in range(n):
        if watchdog_s > 0:
            faulthandler.dump_traceback_later(watchdog_s, exit=True, file=sys.__stderr__)
        row: dict = {"n_timeouts": 0, "approx_flag": False}
        for m in points:
            hd = config.MAX_HOM_DIM[m]
            diagram = tda._persistence_for_point(
                points[m][i], clouds[m], caps[m], hd + 1, config.SPARSE_RIPS_EPSILON[m])
            w2, n_failed, flag = exact.direct_w2_flow(
                diagram, baselines[m], caps[m], hd, row_idx=i, manifold=m)
            row[f"W2_{m}"] = w2
            row["n_timeouts"] += n_failed
            row["approx_flag"] = row["approx_flag"] or flag
        rows.append(row)
    if watchdog_s > 0:
        faulthandler.cancel_dump_traceback_later()
    return rows


def flow_order(ws: Workspace, debug: bool = False) -> pd.DataFrame:
    """Every val Normal flow and every test flow, in one fixed random order."""
    val = tda.load_labels_for_split(ws, "val").to_numpy()
    test = tda.load_labels_for_split(ws, "test").to_numpy()
    val_idx = np.flatnonzero(val == NORMAL)
    order = pd.DataFrame({
        "split": ["val"] * len(val_idx) + ["test"] * len(test),
        "row_idx": np.concatenate([val_idx, np.arange(len(test))]),
        "label": np.concatenate([val[val_idx], test]),
    })
    order = order.iloc[np.random.default_rng(ORDER_SEED).permutation(len(order))]
    order = order.reset_index(drop=True)
    return order.iloc[:DEBUG_FLOWS] if debug else order


def _shard_path(ws: Workspace, start: int) -> Path:
    return ws.root / "shards" / f"shard_{start:05d}.csv"


def score_all(ws: Workspace, n_jobs: int = 3, debug: bool = False,
              n_flows: "int | None" = None) -> None:
    """Score every flow (or the first ``n_flows`` of the random order).

    Finished shards are skipped, so a rerun resumes.
    """
    from joblib import Parallel, delayed

    order = flow_order(ws, debug).iloc[:n_flows]
    caps = json.loads((ws.outputs_dir / "max_edge_lengths.json").read_text())
    clouds = tda.compute_reference_clouds(ws, np.load(ws.outputs_dir / "reference_indices.npy"))
    baselines = exact.load_baselines(ws.root / "baselines")
    points = {s: {m: tda.load_split_manifold(ws, m, s) for m in config.MANIFOLDS}
              for s in ("val", "test")}
    (ws.root / "shards").mkdir(exist_ok=True)

    todo = [s for s in range(0, len(order), SHARD_SIZE) if not _shard_path(ws, s).exists()]
    t_start, scored = time.time(), 0
    remaining = sum(len(order.iloc[s:s + SHARD_SIZE]) for s in todo)
    with Parallel(n_jobs=n_jobs) as parallel:
        for start in todo:
            shard = order.iloc[start:start + SHARD_SIZE].reset_index(drop=True)
            chunks = [shard.iloc[c:c + CHUNK_SIZE] for c in range(0, len(shard), CHUNK_SIZE)]
            results = parallel(delayed(score_chunk)(
                {m: np.stack([points[s][m][i] for s, i in zip(ch["split"], ch["row_idx"])])
                 for m in config.MANIFOLDS}, clouds, caps, baselines) for ch in chunks)
            out = pd.concat([shard, pd.DataFrame([r for rows in results for r in rows])], axis=1)
            path = _shard_path(ws, start)
            tmp = path.with_suffix(".tmp")
            out.to_csv(tmp, index=False)
            tmp.replace(path)
            scored += len(shard)
            rate = (time.time() - t_start) / scored
            free = exact._free_memory_mb()
            print(f"[normal-scaling] {datetime.now():%m-%d %H:%M} shard {start:05d} done, "
                  f"{rate:.2f} s/flow, {(remaining - scored) * rate / 3600:.1f} h left, "
                  f"free_mem={free if free is None else round(free)}MB", flush=True)


def load_scored(ws: Workspace) -> "dict[str, pd.DataFrame]":
    """Finished shards as {"val", "test"} frames in row order, with subset sums."""
    paths = sorted((ws.root / "shards").glob("shard_*.csv"))
    if not paths:
        raise FileNotFoundError(f"no finished shards in {ws.root / 'shards'}")
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    out = {}
    for split in ("val", "test"):
        part = df[df["split"] == split].sort_values("row_idx").reset_index(drop=True)
        for subset, ms in MANIFOLD_SUBSETS.items():
            part[f"W2_{subset}"] = sum(part[f"W2_{m}"] for m in ms)
        out[split] = part
    return out


def consolidate(ws: Workspace, out_dir: Path, debug: bool = False) -> None:
    """Write the scored flows in the layout `exact.assemble_distances` reads."""
    order = flow_order(ws, debug)
    scored = load_scored(ws)
    exact_dir = out_dir / "exact"
    _save_baselines(exact.load_baselines(ws.root / "baselines"), exact_dir,
                    {"scaler_fit": "normal"})
    manifest: dict = {"shards": {}}
    for split, df in scored.items():
        want = np.sort(order.loc[order["split"] == split, "row_idx"].to_numpy())
        if not np.array_equal(df["row_idx"].to_numpy(), want):
            raise ValueError(f"{split}: scored rows do not match the planned rows")
        path = exact_dir / f"distances_{split}.csv"
        df[DISTANCE_COLUMNS].to_csv(path, index=False)
        write_provenance(path, {"scaler_fit": "normal", "split": split,
                                "delta": exact.PRIMARY_DELTA})
        manifest["shards"][f"{split}_00000"] = {
            "split": split, "start": 0, "size": len(df), "n_rows": len(df), "path": path.name,
            "class_filter": NORMAL if split == "val" else None}
    path = exact_dir / exact.MANIFEST_NAME
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    write_provenance(path, {"scaler_fit": "normal"})
    for name in ("max_edge_lengths.json", "reference_indices.npy"):
        (out_dir / name).write_bytes((ws.outputs_dir / name).read_bytes())
        write_provenance(out_dir / name, {"scaler_fit": "normal"})


# ---------------------------------------------------------------------------
# Paired comparison
# ---------------------------------------------------------------------------


def _block_resample(positions: list, block_len: int, rng) -> np.ndarray:
    """One within-class circular block resample (as `manuscript.block_bootstrap_mean_auc_ci`)."""
    parts = []
    for pos in positions:
        starts = rng.integers(0, len(pos), -(-len(pos) // block_len))
        offs = (starts[:, None] + np.arange(block_len)).ravel()[:len(pos)]
        parts.append(pos[offs % len(pos)])
    return np.concatenate(parts)


def paired_intervals(stat, published, normal_only, labels, block_len: int = BLOCK_LEN,
                     B: int = 1000, seed: int = 0) -> dict:
    """``stat(idx, values)`` for both arms and their difference, on shared resamples."""
    positions = [np.flatnonzero(labels == c) for c in np.unique(labels)]
    rng = np.random.default_rng(seed)
    reps = np.empty((B, 2))
    for b in range(B):
        idx = _block_resample(positions, block_len, rng)
        reps[b] = stat(idx, published), stat(idx, normal_only)
    everything = np.arange(len(labels))
    pub, new = stat(everything, published), stat(everything, normal_only)
    out = {"published": pub, "normal_only": new, "diff": new - pub}
    for name, col in (("published", reps[:, 0]), ("normal_only", reps[:, 1]),
                      ("diff", reps[:, 1] - reps[:, 0])):
        out[f"{name}_lo"], out[f"{name}_hi"] = np.percentile(col, [2.5, 97.5])
    return out


def _auc_stat(positive, keep):
    def stat(idx, scores):
        idx = idx[keep[idx]]
        return manuscript.rank_auc(positive[idx], scores[idx])
    return stat


def _rate_stat(members):
    def stat(idx, flagged):
        return float(flagged[idx[members[idx]]].mean())
    return stat


def _flags(val: pd.DataFrame, test: pd.DataFrame, subset: str) -> np.ndarray:
    tau = np.quantile(val[f"W2_{subset}"].to_numpy(dtype=float), artifacts.OPERATING_QUANTILE)
    return test[f"W2_{subset}"].to_numpy(dtype=float) > tau


def compare(published: dict, normal_only: dict, B: int = 1000, n_jobs: int = 4,
            block_len: int = BLOCK_LEN) -> pd.DataFrame:
    """Every AUC, attribution and operating-point comparison, one row each.

    Both arguments are {"val", "test"} raw-distance frames holding the same
    test rows in the same order. Thresholds are held fixed in the resampling.
    """
    from joblib import Parallel, delayed

    a, b = published["test"], normal_only["test"]
    if not (np.array_equal(a["row_idx"], b["row_idx"]) and np.array_equal(a["label"], b["label"])):
        raise ValueError("the two arms do not hold the same test flows")
    labels = a["label"].to_numpy()
    scored = []
    for arm in (published, normal_only):
        stats = metrics.znorm_stats_from_val(arm["val"])
        scored.append((metrics.apply_znorm(arm["val"], stats),
                       metrics.apply_znorm(arm["test"], stats)))
    (val_a, za), (val_b, zb) = scored

    everyone = np.ones(len(labels), dtype=bool)
    is_attack = labels != NORMAL
    jobs = []
    for subset in MANIFOLD_SUBSETS:
        col = f"W2_{subset}"
        jobs.append((("detection_auc", "any attack", subset), _auc_stat(is_attack, everyone),
                     za[col].to_numpy(), zb[col].to_numpy()))
    for attack in ATTACK_CLASSES:
        pos = labels == attack
        for m in config.MANIFOLDS:
            pair = (a[f"W2_{m}"].to_numpy(), b[f"W2_{m}"].to_numpy())
            jobs.append((("attribution_auc", attack, m), _auc_stat(pos, everyone), *pair))
            jobs.append((("attack_vs_normal_auc", attack, m), _auc_stat(pos, pos | ~is_attack), *pair))
    for subset in MANIFOLD_SUBSETS:
        pair = (_flags(val_a, za, subset), _flags(val_b, zb, subset))
        jobs.append((("false_alarm_rate", NORMAL, subset), _rate_stat(~is_attack), *pair))
        jobs.append((("detection_rate", "any attack", subset), _rate_stat(is_attack), *pair))
        for attack in ATTACK_CLASSES:
            jobs.append((("detection_rate", attack, subset), _rate_stat(labels == attack), *pair))

    # Threads: the statistics are closures, and nothing large needs copying.
    results = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(paired_intervals)(stat, x, y, labels, block_len=block_len, B=B) for _, stat, x, y in jobs)
    return pd.DataFrame([{"measure": k[0], "attack_class": k[1], "subset": k[2], **r}
                         for (k, *_), r in zip(jobs, results)])


def saturation_table(ws: Workspace) -> pd.DataFrame:
    """Share of test flows farther than the filtration cap from every reference point.

    Such a flow never joins the cloud, so its distance no longer depends on
    how far away it is.
    """
    from scipy.spatial.distance import cdist

    rows = []
    for arm, w in (("published", Workspace.default()), ("normal_only", ws)):
        caps = json.loads((w.outputs_dir / "max_edge_lengths.json").read_text())
        clouds = tda.compute_reference_clouds(w, np.load(w.outputs_dir / "reference_indices.npy"))
        labels = tda.load_labels_for_split(w, "test").to_numpy()
        for m in config.MANIFOLDS:
            beyond = cdist(tda.load_split_manifold(w, m, "test"), clouds[m]).min(axis=1) > caps[m]
            for c in config.EXPECTED_CLASSES:
                rows.append({"arm": arm, "manifold": m, "cap": caps[m], "class": c,
                             "share_beyond_cap": float(beyond[labels == c].mean())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Latency
# ---------------------------------------------------------------------------


def time_both_arms(ws: Workspace, blocks: int = LATENCY_BLOCKS,
                   per_block: int = LATENCY_FLOWS_PER_BLOCK) -> pd.DataFrame:
    """Time both arms on the same flows in one session, both per-flow configurations."""
    published = Workspace.default()
    arms = {"published": (published, exact.load_baselines(
                published.tables_dir / "rebuild" / "exact")),
            "normal_only": (ws, exact.load_baselines(ws.root / "baselines"))}
    configs = {"full": {"top_k": None, "delta": exact.PRIMARY_DELTA},
               "probe": {"top_k": config.PROBE_TOP_K, "delta": config.PROBE_DELTA}}
    dog = latency.Watchdog()
    frames = []
    for block in range(blocks):
        for arm in (list(arms) if block % 2 == 0 else list(arms)[::-1]):
            for name, kwargs in configs.items():
                w, baselines = arms[arm]
                df = latency.time_per_flow_decision(
                    w, n=per_block, rng_seed=block, baselines=baselines,
                    progress=dog.step, label=f"{arm}/{name} block {block}", **kwargs)
                frames.append(df.assign(arm=arm, config=name, block=block))
    dog.cancel()
    return pd.concat(frames, ignore_index=True)


def latency_summary(raw: pd.DataFrame) -> pd.DataFrame:
    stages = [c for c in raw.columns if c.endswith("_s")]
    rows = []
    for (cfg, arm), g in raw.groupby(["config", "arm"]):
        for stage in stages:
            rows.append({"config": cfg, "arm": arm, "stage": stage, "mean_s": g[stage].mean(),
                         "median_s": g[stage].median(), "p95_s": g[stage].quantile(0.95),
                         "n": len(g)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _published_frames() -> dict:
    exact_dir = Workspace.default().tables_dir / "rebuild" / "exact"
    return {s: exact.assemble_distances(exact_dir, s) for s in ("val", "test")}


def _restrict(frame: pd.DataFrame, rows) -> pd.DataFrame:
    return frame[frame["row_idx"].isin(set(rows))].reset_index(drop=True)


def _md_comparison(df: pd.DataFrame, measure: str) -> list:
    part = df[df["measure"] == measure]
    lines = ["| Class | Subspaces | Published | Normal-only | Difference |", "|---|---|---|---|---|"]
    for _, r in part.iterrows():
        cells = [f"{r[k]:.4f} [{r[k + '_lo']:.3f}, {r[k + '_hi']:.3f}]"
                 for k in ("published", "normal_only")]
        diff = f"{r['diff']:+.4f} [{r['diff_lo']:+.3f}, {r['diff_hi']:+.3f}]"
        lines.append(f"| {r['attack_class']} | {r['subset']} | {cells[0]} | {cells[1]} | {diff} |")
    return lines + [""]


def render(cmp: pd.DataFrame, sat: pd.DataFrame, info: dict, n_val: int, n_test: int,
           lat: "pd.DataFrame | None" = None, interim: bool = False, B: int = 1000) -> str:
    lines = ["# Normal-only feature scaling: per-flow comparison", ""]
    if interim:
        lines += ["**Interim: a random subset of the flows. Do not cite.**", ""]
    lines += [
        "Generated by `uav-tda normal-scaling-report`; not signed off by the author.", "",
        "The published arm takes mu and sigma from the whole training split; the normal-only arm "
        "takes them from training Normal Traffic. Reference cloud, filtration caps, baseline "
        "barcodes, z-normalization and threshold are recomputed for the normal-only arm, so a "
        "difference is the effect of all of these together. Splits and the rest of the "
        f"configuration are the same (full diagrams, hera delta<=0.01). {n_test} test flows and "
        f"{n_val} validation Normal flows per arm.", "",
        f"Intervals: 95%, within-class block bootstrap (block {BLOCK_LEN}, B={B}), with the same "
        "resamples for both arms. They hold the thresholds and the one sparse-Rips baseline "
        "realization per arm fixed.", "",
        f"Reference flows shared with the published cloud: "
        f"{info['reference_overlap_with_published']} of {config.REFERENCE_CLOUD_SIZE}.", "",
        "## Detection AUC (z-normalized sum)", "", *_md_comparison(cmp, "detection_auc"),
        "## Attribution: one attack against all other flows", "",
        *_md_comparison(cmp, "attribution_auc"),
        "## One attack against Normal only", "",
        "Not in the paper. Shows whether a subspace still separates an attack from normal traffic "
        "when other attacks tie with it.", "", *_md_comparison(cmp, "attack_vs_normal_auc"),
        "## Rates at the threshold (95th percentile of validation Normal)", "",
        "False alarms:", "", *_md_comparison(cmp, "false_alarm_rate"),
        "Detections:", "", *_md_comparison(cmp, "detection_rate"),
        "## Share of test flows beyond the filtration cap", "",
        "| Subspace | Arm | Cap | " + " | ".join(config.EXPECTED_CLASSES) + " |",
        "|---" * (3 + len(config.EXPECTED_CLASSES)) + "|"]
    for (m, arm), g in sat.groupby(["manifold", "arm"], sort=False):
        shares = g.set_index("class")["share_beyond_cap"]
        lines.append(f"| {m} | {arm} | {g['cap'].iloc[0]:.4f} | "
                     + " | ".join(f"{shares[c]:.3f}" for c in config.EXPECTED_CLASSES) + " |")
    lines.append("")
    if lat is not None:
        lines += ["## Latency per flow, seconds", "",
                  "Both arms on the same flows, alternating, one process on this machine.", "",
                  "| Configuration | Stage | Published mean / p95 | Normal-only mean / p95 | n |",
                  "|---|---|---|---|---|"]
        for (cfg, stage), g in lat.groupby(["config", "stage"], sort=False):
            if not (stage == "total_s" or stage.endswith("_rips_s")):
                continue
            g = g.set_index("arm")
            cell = [f"{g.loc[x, 'mean_s']:.3f} / {g.loc[x, 'p95_s']:.3f}"
                    for x in ("published", "normal_only")]
            lines.append(f"| {cfg} | {stage[:-2]} | {cell[0]} | {cell[1]} | "
                         f"{int(g['n'].iloc[0])} |")
        lines.append("")
    return "\n".join(lines)


def write_report(debug: bool = False, partial: bool = False, B: int = 1000) -> Path:
    """Tables and markdown. Interim and debug output stays in `.cache/`."""
    ws = cache_workspace(debug)
    interim = debug or partial
    out_dir = ws.root / "interim" if interim else result_dir(ws)
    out_dir.mkdir(parents=True, exist_ok=True)
    published = _published_frames()
    if interim:
        new = load_scored(ws)
        published = {"val": published["val"], "test": _restrict(published["test"],
                                                              new["test"]["row_idx"])}
    else:
        consolidate(ws, out_dir)
        new = {s: exact.assemble_distances(out_dir / "exact", s) for s in ("val", "test")}
    cmp, sat = compare(published, new, B=B), saturation_table(ws)
    info = json.loads((ws.root / "prepared.json").read_text())
    params = {"B": B, "block_len": BLOCK_LEN, "scaler_fit": "normal", "interim": interim}
    tables = {"comparison": cmp, "saturation": sat}
    lat = None
    raw_path = ws.root / "latency_raw.csv"
    if raw_path.exists():
        raw = pd.read_csv(raw_path)
        lat = latency_summary(raw)
        tables.update(latency_raw=raw, latency_summary=lat)
    if not interim:
        tables["operating_points"] = artifacts.operating_point_table(out_dir)
    for name, df in tables.items():
        path = out_dir / f"{name}.csv"
        df.to_csv(path, index=False)
        write_provenance(path, params)
    doc = (out_dir if interim else REPO_ROOT / "paper") / "NORMAL_SCALING_RESULTS.md"
    doc.write_text(render(cmp, sat, info, len(new["val"]), len(new["test"]), lat, interim, B))
    return doc


def run_campaign(n_jobs: int = 3, debug: bool = False) -> Path:
    """Prepare, score, time, report. Rerun after any interruption to resume."""
    ws = cache_workspace(debug)
    prepare(ws)
    score_all(ws, n_jobs=n_jobs, debug=debug)
    raw_path = ws.root / "latency_raw.csv"
    if not raw_path.exists():
        raw = time_both_arms(ws, *((1, 1) if debug else ()))
        raw.to_csv(raw_path, index=False)
    path = write_report(debug=debug, B=50 if debug else 1000)
    print(f"[normal-scaling] finished: {path}", flush=True)
    return path
