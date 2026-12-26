"""`uav-tda` command-line entry point (probe + pipeline-phase subcommands)."""
from __future__ import annotations

import argparse
from pathlib import Path

from . import data, evaluate, features, manuscript, metrics, probe, supervised, unsupervised
from . import tda as tda_module
from . import windowed
from .config import (MANUSCRIPT_SEEDS, PROBE_DELTA, PROBE_PER_CLASS, PROBE_TOP_K,
                      WINDOW_SIZES)
from .paths import TABLES_DIR
from .provenance import write_provenance
from .workspace import Workspace

ZNORM_SEEDS = (42, 7, 123)


def _cmd_probe(args: argparse.Namespace) -> int:
    if args.znorm:
        return _run_znorm_probe(args.seed, args.w2_timeout)

    df = probe.run_probe(
        seed=args.seed, per_class=args.per_class, top_k=args.top_k,
        delta=args.delta, w2_timeout=args.w2_timeout,
    )
    # Fresh runs go to results/tables/rebuild/ — NEVER overwrite the published
    # results/tables/probe_distances*.csv oracles.
    out = Path(args.out) if args.out else (
        TABLES_DIR / "rebuild" / f"probe_distances_seed{args.seed}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    write_provenance(out, {
        "seed": args.seed, "per_class": args.per_class, "top_k": args.top_k,
        "delta": args.delta, "w2_timeout": args.w2_timeout,
    })
    for subset, auc in metrics.binary_auc_by_subset(df).items():
        print(f"  {subset:20s} binary AUC = {auc:.4f}")
    print(f"wrote {out}")
    return 0


def _run_znorm_probe(seed: int, w2_timeout: float | None,
                      per_class: int = 200, top_k: int = 50,
                      delta: float = 0.2) -> int:
    """Run the coupled test+val znorm probe for one seed; write rebuild/ artifacts."""
    paths, test_df, stats = manuscript.run_znorm_probe_and_write(
        seed=seed, w2_timeout=w2_timeout, per_class=per_class, top_k=top_k, delta=delta,
    )

    raw_auc = metrics.binary_auc_by_subset(test_df)
    znorm_auc = metrics.binary_auc_by_subset_znorm(test_df, stats)
    for subset in raw_auc:
        print(f"  {subset:20s} raw AUC = {raw_auc[subset]:.4f}  "
              f"znorm AUC = {znorm_auc[subset]:.4f}")
    print(f"wrote {paths['raw']}, {paths['znorm']}, {paths['val']}, {paths['stats']}")
    return 0


def _cmd_manuscript_report(args: argparse.Namespace) -> int:
    seeds = tuple(int(s) for s in args.seeds.split(","))
    rebuild = TABLES_DIR / "rebuild"
    manuscript.build_manuscript_stats(
        seeds=seeds, B=args.bootstrap, w2_timeout=args.w2_timeout, bootstrap_seed=0,
        rebuild_dir=rebuild,
    )

    binary_out = rebuild / "binary_auc.csv"
    attribution_out = rebuild / "manifold_attribution.csv"
    print(f"wrote {binary_out}, {attribution_out}")
    print(f"wrote {rebuild / 'paper_snippets' / 'attribution_table_rows.tex'}, "
          f"{rebuild / 'paper_snippets' / 'binary_auc_pgfplots.tex'}")
    print("wrote paper/MANUSCRIPT_STATS.md")
    return 0


def _cmd_znorm_report(args: argparse.Namespace) -> int:
    from . import znorm_report
    znorm_report.build_report()
    return 0


def _cmd_windowed(args: argparse.Namespace) -> int:
    """Phase 5: run one windowed-variant campaign-grid entry + write its artifacts."""
    ws = _workspace_for(args)
    ws.ensure()
    if args.order_seed is not None:
        arm, k = "shuffled", args.order_seed
    else:
        arm, k = "ordered", args.repeat
    paths = windowed.run_campaign_entry(ws, args.w, arm, k)
    print(f"wrote {paths['csv']}, {paths['meta']}")
    return 0


def _cmd_windowed_report(args: argparse.Namespace) -> int:
    """Phase 5: ensure the windowed campaign, build tables, write CSVs + report.

    Ensures missing campaign runs (real, slow -- run sequentially, never in
    tests), builds the four report tables + CSVs (reusing the recorded
    per-flow timing unless ``--retime``), then writes the
    windowed-frontier pgfplots snippet and `paper/WINDOWED_RESULTS.md`.
    """
    ws = _workspace_for(args)
    ws.ensure()
    windowed.run_missing_campaign(ws)
    recorded = None if args.retime else windowed.committed_per_flow_seconds(ws)
    tables = windowed.build_windowed_tables(
        ws, B=args.bootstrap,
        time_probe_fn=None if recorded is None else (lambda: recorded))
    timing = "measured" if recorded is None else "reused"
    print(f"per-flow timing: {timing}")
    paths = windowed.write_windowed_tables(ws, tables, B=args.bootstrap, bootstrap_seed=0,
                                           per_flow_timing=timing)
    for name, path in paths.items():
        print(f"wrote {path}")
    report_paths = windowed.write_windowed_report(ws, tables)
    for name, path in report_paths.items():
        print(f"wrote {path}")
    return 0


def _cmd_exact(args: argparse.Namespace) -> int:
    """Phase 6 Track A: run (or resume) the sharded high-precision-W2 (delta<=0.01) campaign.

    NOT literally exact -- hera delta=0.0 (true exact) was found intractable
    (120s timeout hit on essentially every homology dim/flow); see
    `uav_tda.exact` module docstring and `paper/EXACT_RESULTS.md` config
    header for the full rationale.
    """
    from . import exact

    ws = _workspace_for(args)
    ws.ensure()
    exact.run_exact_campaign(ws, n_jobs=args.n_jobs, shard_size=args.shard_size)
    return 0


def _cmd_exact_report(args: argparse.Namespace) -> int:
    """Phase 6 Track A: assemble campaign shards into definitive high-precision tables
    and write `paper/EXACT_RESULTS.md`.
    """
    from . import exact

    ws = _workspace_for(args)
    ws.ensure()
    exact_dir = ws.tables_dir / "rebuild" / "exact"

    tables = exact.build_exact_tables(ws, B=args.bootstrap)
    paths = exact.write_exact_tables(ws, tables)
    for name, path in paths.items():
        print(f"wrote {path}")

    test_df = exact.assemble_distances(exact_dir, "test")
    tables["_n_timeouts_total"] = int(test_df["n_timeouts"].sum())

    if args.reuse_insensitivity:
        import pandas as pd

        insens_df = pd.read_csv(exact_dir / "insensitivity_check.csv",
                                float_precision="round_trip")
    else:
        insens_df = exact.insensitivity_check(ws, exact_dir, n=500, rng_seed=0)
        insens_path = exact.write_insensitivity_check(ws, insens_df)
        print(f"wrote {insens_path}")
    tables["insensitivity_check"] = insens_df

    report_path = exact.write_exact_report(ws, tables)
    print(f"wrote {report_path}")
    return 0


def _cmd_latency(args: argparse.Namespace) -> int:
    """Phase 6 Track B: portable onboard-latency harness (full production
    inference path, per-flow + windowed arms), writes `paper/LATENCY_RESULTS.md`.
    """
    from . import latency

    ws = _workspace_for(args)
    ws.ensure()
    report_path = latency.run_latency(
        ws, n=args.n, fresh_baselines=args.fresh_baselines, exact_arm=args.exact_arm,
        watchdog_s=args.watchdog, exact_only=args.exact_only,
    )
    print(f"wrote {report_path}")
    return 0


def _cmd_latency_report(args: argparse.Namespace) -> int:
    """Re-render `paper/LATENCY_RESULTS.md` (every host) from committed CSVs; no timing."""
    from . import latency

    print(f"wrote {latency.write_latency_report(_workspace_for(args))}")
    return 0


def _cmd_hang_check(args: argparse.Namespace) -> int:
    """Count hera non-terminations, committed vs machine-built baselines."""
    from . import hangcheck

    ws = _workspace_for(args)
    ws.ensure()
    df = hangcheck.run_hang_check(ws, n=args.n)
    detail, summary = hangcheck.write_hang_check(ws, df, n=args.n)
    print(hangcheck.summarize(df).to_string(index=False))
    print(f"wrote {detail}\nwrote {summary}")
    return 0


def _cmd_artifacts(args: argparse.Namespace) -> int:
    """Phase 8: derive manuscript tables, snippets, figures and
    `paper/MANUSCRIPT_ARTIFACTS.md` purely from committed rebuild CSVs.
    """
    from . import artifacts

    ws = _workspace_for(args)
    result = artifacts.generate_artifacts(ws.root, latency_host=args.latency_host)
    for rel, source in result["inventory"]:
        print(f"  {rel}  <-  {source}")
    print(f"wrote {result['report']}")
    return 0


def _cmd_manuscript_numbers(args: argparse.Namespace) -> int:
    """Write `paper_snippets/manuscript_numbers.tex` (LaTeX macros) from committed CSVs."""
    from . import manuscript_numbers

    print(f"wrote {manuscript_numbers.write_numbers(_workspace_for(args).root)}")
    return 0


def _cmd_manuscript_bundle(args: argparse.Namespace) -> int:
    """Write a self-contained copy of the manuscript (folder + zip) for Overleaf."""
    from . import manuscript_bundle

    print(f"wrote {manuscript_bundle.build_bundle(_workspace_for(args).root)}")
    return 0


def _workspace_for(args: argparse.Namespace) -> Workspace:
    if getattr(args, "root", None):
        return Workspace.at(Path(args.root))
    return Workspace.default()


def _cmd_prep(args: argparse.Namespace) -> int:
    ws = _workspace_for(args)
    ws.ensure()
    data.run_prep(ws, debug=args.debug, seed=args.seed)
    return 0


def _cmd_tda(args: argparse.Namespace) -> int:
    ws = _workspace_for(args)
    ws.ensure()
    tda_module.run_tda(
        ws, manifold=args.manifold, split=args.split, seed=args.seed,
        debug=args.debug, n_jobs=args.n_jobs,
    )
    return 0


def _cmd_features(args: argparse.Namespace) -> int:
    ws = _workspace_for(args)
    ws.ensure()
    features.run_features(ws, debug=args.debug)
    return 0


def _cmd_supervised(args: argparse.Namespace) -> int:
    ws = _workspace_for(args)
    ws.ensure()
    supervised.run_supervised(ws, debug=args.debug)
    return 0


def _cmd_unsupervised(args: argparse.Namespace) -> int:
    ws = _workspace_for(args)
    ws.ensure()
    unsupervised.run_unsupervised(ws, debug=args.debug, n_jobs=args.n_jobs)
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    ws = _workspace_for(args)
    ws.ensure()
    evaluate.run_evaluate(ws, debug=args.debug)
    return 0


def _cmd_all(args: argparse.Namespace) -> int:
    ws = _workspace_for(args)
    ws.ensure()
    data.run_prep(ws, debug=args.debug, seed=args.seed)
    tda_module.run_tda(
        ws, manifold=args.manifold, split=args.split, seed=args.seed,
        debug=args.debug, n_jobs=args.n_jobs,
    )
    features.run_features(ws, debug=args.debug)
    supervised.run_supervised(ws, debug=args.debug)
    unsupervised.run_unsupervised(ws, debug=args.debug, n_jobs=args.n_jobs)
    evaluate.run_evaluate(ws, debug=args.debug)
    return 0


def _add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--debug", action="store_true")
    p.add_argument("--root", type=str, default=None,
                    help="Workspace root (default: repo root via Workspace.default()).")


def _cmd_normal_scaling(args: argparse.Namespace) -> int:
    from . import normal_scaling
    normal_scaling.run_campaign(n_jobs=args.n_jobs, debug=args.debug)
    return 0


def _cmd_normal_scaling_windowed(args: argparse.Namespace) -> int:
    from . import normal_scaling_windowed
    if args.report_only:
        print(normal_scaling_windowed.write_report(debug=args.debug, B=args.bootstrap))
    else:
        normal_scaling_windowed.run_campaign(n_jobs=args.n_jobs, debug=args.debug)
    return 0


def _cmd_no_topology_windowed(args: argparse.Namespace) -> int:
    from . import no_topology_windowed
    no_topology_windowed.run(B=args.bootstrap, n_jobs=args.n_jobs)
    return 0


def _cmd_subspace_split(args: argparse.Namespace) -> int:
    from . import subspace_split
    subspace_split.run(B=args.bootstrap, n_jobs=args.n_jobs)
    return 0


def _cmd_no_topology(args: argparse.Namespace) -> int:
    from . import no_topology
    no_topology.run(B=args.bootstrap, n_jobs=args.n_jobs)
    return 0


def _cmd_normal_scaling_reference(args: argparse.Namespace) -> int:
    from . import normal_scaling_reference
    normal_scaling_reference.run_check(n_jobs=args.n_jobs)
    return 0


def _cmd_normal_scaling_report(args: argparse.Namespace) -> int:
    from . import normal_scaling
    print(normal_scaling.write_report(debug=args.debug, partial=args.partial, B=args.bootstrap))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="uav-tda")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("probe", help="Run the unsupervised Wasserstein-2 probe.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--per-class", type=int, default=PROBE_PER_CLASS)
    p.add_argument("--top-k", type=int, default=PROBE_TOP_K)
    p.add_argument("--delta", type=float, default=PROBE_DELTA)
    p.add_argument("--w2-timeout", type=float, default=None)
    p.add_argument("--out", type=str, default=None)
    p.add_argument("--znorm", action="store_true",
                    help="Run the coupled test+val Z-normalized probe (paper Sec III.E) "
                         "instead of the raw sum-scored probe.")
    p.set_defaults(func=_cmd_probe)

    p = sub.add_parser("znorm-report", help="Build the 3-seed znorm-vs-raw reanalysis report.")
    p.set_defaults(func=_cmd_znorm_report)

    p = sub.add_parser("manuscript-report",
                        help="Ensure the ten-seed campaign artifacts and build "
                             "bootstrap-CI stats tables (Phase 4).")
    p.add_argument("--seeds", type=str,
                    default=",".join(str(s) for s in MANUSCRIPT_SEEDS))
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--w2-timeout", type=float, default=30.0)
    p.set_defaults(func=_cmd_manuscript_report)

    p = sub.add_parser("windowed", help="Phase 5: run one windowed-variant campaign entry.")
    _add_common_args(p)
    p.add_argument("--w", type=int, required=True, choices=list(WINDOW_SIZES))
    p.add_argument("--order-seed", type=int, default=None,
                    help="Shuffle-control seed; given -> shuffled arm. Omit for the ordered arm.")
    p.add_argument("--repeat", type=int, default=0,
                    help="Ordered-arm repeat index (metadata only; ignored if --order-seed given).")
    p.set_defaults(func=_cmd_windowed)

    p = sub.add_parser("windowed-report",
                        help="Phase 5: ensure the windowed campaign and build report tables.")
    _add_common_args(p)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--retime", action="store_true",
                   help="Re-measure the per-flow probe time instead of reusing the recorded value.")
    p.set_defaults(func=_cmd_windowed_report)

    p = sub.add_parser("exact", help="Phase 6: sharded resumable high-precision (delta<=0.01) Wasserstein-2 campaign.")
    _add_common_args(p)
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--shard-size", type=int, default=500)
    p.set_defaults(func=_cmd_exact)

    p = sub.add_parser("exact-report",
                        help="Phase 6: assemble the exact-W2 campaign into definitive tables.")
    _add_common_args(p)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--reuse-insensitivity", action="store_true",
                    help="Use the committed insensitivity_check.csv instead of re-running it.")
    p.set_defaults(func=_cmd_exact_report)

    p = sub.add_parser("latency",
                        help="Phase 6: portable onboard-latency harness (per-flow + windowed).")
    _add_common_args(p)
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--fresh-baselines", action="store_true",
                   help="Build the per-flow baselines on this machine (use on any machine "
                        "other than the one that ran the exact campaign).")
    p.add_argument("--exact-arm", action="store_true",
                   help="Also time the 0.9082 configuration (full diagrams, delta<=0.01).")
    p.add_argument("--exact-only", action="store_true",
                   help="Add just the 0.9082 arm to a host that already has a summary; "
                        "other files are left untouched.")
    p.add_argument("--watchdog", type=float, default=900.0,
                   help="Kill the run if one step exceeds this many seconds (0 = off).")
    p.set_defaults(func=_cmd_latency)

    p = sub.add_parser("normal-scaling",
                       help="Per-flow evaluation with mu/sigma from training Normal Traffic only "
                            "(resumable; ~19 h), then paired latency and the comparison report.")
    p.add_argument("--n-jobs", type=int, default=3)
    p.add_argument("--debug", action="store_true", help="60 flows, separate cache directory.")
    p.set_defaults(func=_cmd_normal_scaling)

    p = sub.add_parser("normal-scaling-report",
                       help="Compare normal-only against published scaling (no rescoring).")
    p.add_argument("--debug", action="store_true")
    p.add_argument("--partial", action="store_true",
                   help="Print an interim comparison on the flows scored so far; writes nothing "
                        "to results/ or paper/.")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.set_defaults(func=_cmd_normal_scaling_report)

    p = sub.add_parser("normal-scaling-windowed",
                       help="Windowed evaluation with normal-only scaling (80 runs, resumable), "
                            "then paired timing and the comparison report.")
    p.add_argument("--n-jobs", type=int, default=3)
    p.add_argument("--debug", action="store_true", help="Two W=200 runs, separate cache directory.")
    p.add_argument("--report-only", action="store_true", help="Rebuild tables and report only.")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.set_defaults(func=_cmd_normal_scaling_windowed)

    p = sub.add_parser("normal-scaling-reference",
                       help="Normal-only scaling with the published reference flows, on 2,880 "
                            "random flows: separates scaling from reference-cloud effects.")
    p.add_argument("--n-jobs", type=int, default=3)
    p.set_defaults(func=_cmd_normal_scaling_reference)

    p = sub.add_parser("no-topology",
                       help="Nearest-reference-distance and isolation-forest baselines, scored and "
                            "compared like the per-flow detector (needs the normal-scaling cache).")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--n-jobs", type=int, default=3)
    p.set_defaults(func=_cmd_no_topology)

    p = sub.add_parser("no-topology-windowed",
                       help="The no-topology baselines averaged over the windowed detector's windows.")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--n-jobs", type=int, default=3)
    p.set_defaults(func=_cmd_no_topology_windowed)

    p = sub.add_parser("subspace-split",
                       help="No-topology baselines: one score over all features or three subspace scores.")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--n-jobs", type=int, default=3)
    p.set_defaults(func=_cmd_subspace_split)

    p = sub.add_parser("latency-report",
                       help="Re-render LATENCY_RESULTS.md for every measured host (no timing).")
    p.add_argument("--root", type=str, default=None,
                   help="Workspace root (default: repo root via Workspace.default()).")
    p.set_defaults(func=_cmd_latency_report)

    p = sub.add_parser("hang-check",
                       help="Count hera non-terminations, committed vs machine-built baselines.")
    p.add_argument("--root", type=str, default=None,
                   help="Workspace root (default: repo root via Workspace.default()).")
    p.add_argument("--n", type=int, default=30)
    p.set_defaults(func=_cmd_hang_check)

    p = sub.add_parser("artifacts",
                        help="Phase 8: manuscript figures/tables/snippets + "
                             "MANUSCRIPT_ARTIFACTS.md from committed rebuild CSVs.")
    p.add_argument("--root", type=str, default=None,
                    help="Workspace root (default: repo root via Workspace.default()).")
    p.add_argument("--latency-host", type=str, default=None,
                    help="Select results/tables/rebuild/latency_<host>.csv when several "
                         "latency summaries exist (default: the single one present).")
    p.set_defaults(func=_cmd_artifacts)

    p = sub.add_parser("manuscript-numbers",
                       help="Write the manuscript's cited numbers as LaTeX macros "
                            "(paper_snippets/manuscript_numbers.tex) from committed CSVs.")
    p.add_argument("--root", type=str, default=None,
                   help="Workspace root (default: repo root via Workspace.default()).")
    p.set_defaults(func=_cmd_manuscript_numbers)

    p = sub.add_parser("manuscript-bundle",
                       help="Write a self-contained copy of the manuscript (folder + zip) "
                            "for Overleaf.")
    p.add_argument("--root", type=str, default=None,
                   help="Workspace root (default: repo root via Workspace.default()).")
    p.set_defaults(func=_cmd_manuscript_bundle)

    p = sub.add_parser("prep", help="Phase 2: data prep and splits.")
    _add_common_args(p)
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=_cmd_prep)

    p = sub.add_parser("tda", help="Phase 3: persistence diagrams per manifold/split.")
    _add_common_args(p)
    p.add_argument("--manifold", choices=["c2", "network", "physical", "all"], default="all")
    p.add_argument("--split", choices=["train", "val", "test", "all"], default="all")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-jobs", type=int, default=-1)
    p.set_defaults(func=_cmd_tda)

    p = sub.add_parser("features", help="Phase 4: featurize persistence diagrams.")
    _add_common_args(p)
    p.set_defaults(func=_cmd_features)

    p = sub.add_parser("supervised", help="Phase 5: supervised classification.")
    _add_common_args(p)
    p.set_defaults(func=_cmd_supervised)

    p = sub.add_parser("unsupervised", help="Phase 6: unsupervised analysis.")
    _add_common_args(p)
    p.add_argument("--n-jobs", type=int, default=-1)
    p.set_defaults(func=_cmd_unsupervised)

    p = sub.add_parser("evaluate", help="Phase 7: evaluation and ablations.")
    _add_common_args(p)
    p.set_defaults(func=_cmd_evaluate)

    p = sub.add_parser("all", help="Run all six phases in order.")
    _add_common_args(p)
    p.add_argument("--manifold", choices=["c2", "network", "physical", "all"], default="all")
    p.add_argument("--split", choices=["train", "val", "test", "all"], default="all")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-jobs", type=int, default=-1)
    p.set_defaults(func=_cmd_all)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
