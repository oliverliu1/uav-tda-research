# CLAUDE.md

Agent instructions for this repository. Humans start at `README.md`; the research framing,
settled decisions, and dated decision log are in `CLAUDE/PROJECT_BRIEF.md`; the current
manuscript-readiness status is `CLAUDE/STATUS.md`. Read the brief before making or changing
any scientific claim. Do not relitigate decisions recorded there. If new data contradicts one, say so
and log it.

## What this is

Research code for **multi-manifold persistent homology (TDA) for UAV intrusion detection** on
UAVIDS-2025, targeting AIAA SciTech 2027 (extended abstract submitted, not edited, in
`CLAUDE/SciTech2027_IntelligentSystems_Liu/`; **full manuscript submitted 2026-12-01**, source in
`CLAUDE/SciTech2027_Manuscript/`, built from `main` at `c763b77`; plan in
`docs/superpowers/plans/2026-11-23-plan9-manuscript-rewrite.md`; follow-ups in `CLAUDE/STATUS.md`). Experiment
infrastructure, not a product. The "TDA improves supervised accuracy" framing is **dead** (raw RF
hits 96.3%). The paper claims label-free Wasserstein-2 detection, per-attack manifold attribution,
and 3-of-4 agreement with Zeng et al. (2025). The core infrastructure is complete; open work,
including experiments not yet built, is listed in `CLAUDE/STATUS.md`.

## Environment (pinned; do not upgrade)

anaconda Python 3.9.7 running under **Rosetta 2** on an Apple M1 Pro, 16 GB RAM, chronically
memory-pressured, little free disk (check `df -h .`). numpy 1.20.3, gudhi 3.11.0 (conda-only; PyPI resolves 3.10.1),
scikit-learn 1.3.2. Install with `pip install -e ".[dev]"` (pyproject bounds are correct).
`requirements.txt` holds the exact pins of this env (for reproducing it, e.g. on a companion board); day-to-day install is still `pip install -e ".[dev]"`.
No new runtime dependencies (e.g. POT) without an explicit decision.

## Commands

```bash
make test        # fast suite (pytest -m "not slow"), a few minutes — run before claiming anything works
make test-all    # includes slow monolith-equivalence tests (needs .cache/monolith-debug/)
make lint        # ruff, safety tier
uav-tda --help   # all subcommands; README "Quickstart" + "Results docs" list which command regenerates which paper/*.md
uav-tda latency --fresh-baselines --exact-arm   # on any machine other than this Mac ALWAYS pass --fresh-baselines
uav-tda latency --exact-only   # add just the 0.9082 arm to a host that already has a summary
uav-tda latency-report   # re-render LATENCY_RESULTS.md for every host from committed CSVs, no timing
uav-tda hang-check   # counts hera non-terminations, committed vs machine-built baselines
uav-tda manuscript-numbers   # cited numbers as LaTeX macros (paper_snippets/manuscript_numbers.tex) from committed CSVs
make manuscript   # manuscript-numbers, then build CLAUDE/SciTech2027_Manuscript/main.tex into build/
make bundle   # manuscript-numbers, then the self-contained Overleaf copy (build/overleaf.zip)
uav-tda artifacts [--root PATH]   # Phase 8: figures/tables/snippets + paper/MANUSCRIPT_ARTIFACTS.md from committed CSVs, no recompute
```

`--debug` only changes `prep`, which then writes a small stratified sample; later pipeline phases are
fast only when they run on that sample. `exact`, `windowed`, `latency` and their reports accept the
flag but ignore it and do the full job. For a smoke run, use `uav-tda all --debug --root <scratch dir>`
with `data/` linked into that directory: without `--root`, `prep --debug` overwrites the frozen
`outputs/`. (`normal-scaling --debug` is separate: 60 flows, in its own `.cache/` directory.)
`outputs/` (32 GB, gitignored) already holds the prep CSVs and per-flow
persistence diagrams; `uav-tda tda` never needs re-running for probe/exact/windowed/latency.

## File discipline

**Frozen — never modify:** `pipeline.py` (byte-frozen equivalence oracle + historical record of
the paper's production run), `tools/` (recovered originals, verbatim), `data/`, `outputs/`,
`logs/`, `archive/` (quarantined legacy; `archive/poster_eda/` has a **known data-leakage flaw**,
see `archive/README.md`), the published `results/tables/*.csv` at top level (golden-master
oracles), and the historical `paper/{PROBE_RESULTS,MULTI_SEED_VARIANCE,C2_NORMALIZATION_DIAGNOSTIC}.md`
and `paper/historical/`.

**Write zones:** `uav_tda/`, `tests/`, `docs/`, `paper/` (new docs only), `CLAUDE/`,
`results/tables/rebuild/` (all new tables; every artifact gets a `.provenance.json` sidecar),
`results/figures/manuscript/` (generated manuscript figures, each with a sidecar).
Golden-master `metrics.py` functions and the probe default path must not change behavior.

## Scientific rules

- **Number provenance:** every number cited anywhere must trace to a committed CSV or
  machine-generated doc. Current candidates: `paper/{EXACT,WINDOWED,LATENCY}_RESULTS.md`,
  `paper/MANUSCRIPT_STATS.md`, `paper/ZNORM_RESULTS.md`, `paper/MANUSCRIPT_ARTIFACTS.md` —
  **all six signed off by the author 2026-11-23** (as committed at `68dae1b`; the reports' own
  "pending sign-off" sections are generator text and predate the approval).
- **Manuscript text:** numbers in running text are macros from `manuscript_numbers.tex` (add to
  `NUMBERS` in `uav_tda/manuscript_numbers.py`); never type a digit that comes from a result.
  Prose AUCs carry two decimals; tables may carry four. The author builds on Overleaf from the
  bundle; `main.tex` must stay byte-identical between repo and bundle (paths live in `paths.tex`).
- **Canonical score** = val-Normal z-normalized **SUM** across manifolds (`metrics.apply_znorm`,
  `probe.run_probe_with_znorm`). `uav_tda/unsupervised.py` keeps the monolith's max-pool as a
  frozen port only. Val-stats and test scores must come from the same baseline realization.
- **Seeds:** `PROBE_SEEDS=(42,7,123)` (paper §IV), `SUPERVISED_SEEDS=(42,7,2024)` (monolith
  supervised tables), `MANUSCRIPT_SEEDS` = ten seeds, `PRIMARY_SEED=42`. Live config is
  `uav_tda/config.py`, not `pipeline.py`.
- **Sparse Rips (GUDHI 3.11, ε=0.5) is nondeterministic per call.** Per-flow C2/Network and
  windowed Network diagrams are statistically, not bit, reproducible; exact-Rips surfaces
  (per-flow Physical; windowed C2/Physical) are bit-deterministic. Compare with calibrated
  tolerances, never equality. Manuscript disclosure item.
- **hera can loop forever on near-identical diagrams** (differences from one rounding unit up to
  ~1e-9; exactly equal ones return 0). Never compare diagrams built on one machine with baselines
  built on another; a hang inside hera cannot be interrupted from Python (`latency.Watchdog`).
- **Intervals:** per-flow and windowed CIs that treat rows as independent are too narrow (flows and
  windows are correlated). Quote the block-bootstrap interval with them: per-flow
  `exact/flow_dependence.csv`, windowed `windowed/window_dependence.csv`. Block versions exist for
  the all-three z-norm detection AUC only.
- **Latency hosts:** the 0.9082 AUC pairs with the full-diagram arm, 0.8930 with the probe arm. Hosts
  and their roles are in `config.LATENCY_HOSTS`; `config.LATENCY_PRIMARY_HOST` feeds the frontier.
- "Exact" Wasserstein means hera **δ≤0.01**; literal δ=0 is intractable (13/13 sampled flows
  timed out, ~30-day projection). The dataset has **no timestamps**; FlowID order is the
  temporal proxy (disclosed).

## Ops lessons (memory-pressured box)

Chunk worker payloads; never closure-capture large arrays/diagram dicts into joblib tasks.
`n_jobs<=3` for heavy campaigns. Never fork inside a loky worker (call hera in-process).
Commit all code before launching any detached run; detach anything >10 min; shard + manifest
for resumability. Check free disk before any `tda`/`features` rebuild. Git from this Python must go through
`uav_tda.provenance.run_git` (plain `git` fails under Rosetta; sidecars used to record "unknown").

## Process

Superpowers workflow: brainstorm → spec → TDD plan → implementation → final whole-branch review.
Implement in the main session by default. Use subagents only for large, independent pieces of work
whose payoff clearly exceeds the cost of re-establishing context, and have a reviewer check what they
deliver. Plans/specs live in `docs/superpowers/`. Append dated
entries to the decision log at the bottom of `CLAUDE/PROJECT_BRIEF.md` for any decision that
changes framing, numbers, or file discipline.
