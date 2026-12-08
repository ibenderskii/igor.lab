# 2026-12 reorganisation — notes

Branch `reorg/top-level-layout`, based on `main@48abbbf` (tag `pre-reorg-2026-12`). The
`codex/fix-local-coordination-statistics` branch (`30bcf68`) is kept as tag
`archive/fix-local-coordination-statistics`; its fixes are **not** ported (it edits the deleted
`fit_lattice_contact_model_2.py` and files that moved). `REORG_MAP.csv` lists every old path → new path.

| Commit | What |
|---|---|
| `reorg: move files (pure renames)` | 1610 `git mv`, all R100 |
| `reorg: delete exact duplicates` | 708 files whose blob equals the kept copy (asserted per file) |
| `reorg: restore summer-2025 diffusion work` | `diffusion_summer2025/` from `1de6321` (= `f35fd2a^`), `65814aa^`, `55d4a80` |
| `midway_data: add 2026-12-03 crossN results` | the two untracked tarballs (`add_untracked` in the map) |
| `reorg: fix paths` | path resolution, test path setup, docs |
| `fix: repoint references to the deleted fit_lattice_contact_model_2.py` | → `fit_lattice_contact_model_parallel.py` (CLI superset: all 42 old flags, same defaults; bootstrap starts differ, see below) |
| `fix: project_definitions.json model_api_version 3 -> 4` | see below |
| `reorg: READMEs, map, guards` | READMEs, `REORG_MAP.csv`, `.gitattributes`, `.gitignore`, `lattice_model/tests/` |

No physics, numerics, sampling defaults, RNG behaviour or file formats were changed. The 32 frozen
files (single-chain sampler/fitter set, multichain `SAMPLER_FILES`, `FIT_TO_DAT.py`, and the 23 files
whose blob hashes `multichain/scripts/EQUILIBRATION_V2.md` pins for the Midway deploy) are
byte-identical (V2).

## model_api_version: what actually happens

`remd_uniform_chain_2_new.py` (`MODEL_API_VERSION = 4` since `187a838`) calls
`isaw_schema.check_definitions_consistency()` first. Before the reorg that check imported
`extract_contact_motif_features` from the sibling `ISAW Project/`, which puts that folder at
`sys.path[0]`; the following `import remd_uniform_chain_2_new` then bound ISAW's **old API-3 copy**,
so the stale `model_api_version: 3` in `project_definitions.json` "matched". After the reorg the same
import binds the live API-4 copy next to the script, and the check fails
(`SchemaError: model_api_version diverges: JSON 3 != code 4`) — seen in V4 before the bump. The bump
3 → 4 (both copies) is therefore required by the move, not only a pre-existing fix. (In plan mode I
said the sampler fails on `main` today; that was wrong — on `main` it passes for the reason above.)
The old copy is only used for that version check, so sampler outputs do not depend on it (V6a).

## Fitter repoint: bootstrap warm start

`fit_lattice_contact_model_parallel.py` starts each bootstrap replicate from the full-data best fit
plus the restart points; the deleted `fit_lattice_contact_model_2.py` used the restart points only.
Bootstrap bands from the repointed configs can therefore differ from runs made with the old fitter
(e.g. the July 2026 model-suite runs). Pass `--no-bootstrap-warm-start` to reproduce the old starts.

## Verification

Environment: Windows 11, Python 3.13.0, numpy 2.1.2, scipy 1.14.1 (the brief said 1.15), numba
0.61.2, h5py 3.16.0, pytest 9.0.3. Every suite in its own process, `PYTHONDONTWRITEBYTECODE=1`,
numba cache and outputs outside the repo.

| Gate | Result |
|---|---|
| V1a | at the Phase-3 commit all 2077 distinct pre-reorg blobs are present; every pre path is in `REORG_MAP.csv` |
| V1b | at HEAD 55 pre-reorg blobs are absent, all from the 73 files edited after `222bf1b` (path/doc/test-setup edits, plus the two Phase-5 fixes) |
| V2 | 32 frozen files byte-identical (blob SHAs before/after) |
| V3 | no path-shaped reference to the old layout outside the whitelist below |
| V4 (repo root) | 5 pytest suites: 877 passed, 12 skipped (the same 12 as on `main`: `AGG_GOLDEN_DIR` not set). Of the 1070 tests that passed on `main`, the 873 not archived (the 197 archived pilot tests are listed below) all pass; 0 missing, 0 regressions; +4 new guard tests. Script-style tests: same results as on `main` (6 pass; `test_umbrella_bond_codes`, `test_pairstat_legacy_equivalence` fail on Windows in temp-dir cleanup only, see open issues) |
| V4 (cwd = each `scripts/`) | identical to the repo-root run (877 passed, 12 skipped; 0 missing, 0 regressions; script-style tests same output as on `main`) |
| V5 | umbrella `--self-test` PASSED; WL `--self-test` PASSED with **no** SKIP (20 PASS lines; baseline 19 + 1 SKIP — the fitter round trip now runs); both REMD `--quick-test`s OK; `remd_multichain --quick-test` OK; `run_model_suite_2 --quick-test` OK (failed on `main`: missing `fit_lattice_contact_model_2.py`) |
| V6a | `golden_check.sh -b pre-reorg-2026-12`: all 38 seeded cases (12 fit, 15 remd, 3 remdpl, 8 mc) bit-identical, plus 18 worker/scheme cross-checks — `RESULT: ALL IDENTICAL`. Raw JSON differences are only timestamps, wall times, `git_commit` and output-file paths (default-ignored) |
| V6b | seeded single-worker N = 44 runs of the WL and umbrella samplers from `pre-reorg-2026-12` vs the branch (default target + legacy grid): outputs bit-identical except `legacy_grid_source` (`RnBaseline.npz` → `RnBaseline44.npz`, the renamed copy of the same file), WL `target_support_npz` (path string; same blob `d32009a`) and timing fields; no "no usable target" warning. Umbrella checkpoints (all samples, chains, RNG states) identical |
| V7 | in a local clone of the branch with `lattice_model/outdated/` and `PNIPAM_FTIR/outdated/` deleted: all suites, script-style tests and the six entry points give the same results as the full tree (877 passed, 12 skipped; WL self-test lines identical). Outside `outdated/`, the word only appears in Markdown notes pointing there |
| V8 | multichain `code_hash()` identical before/after (`a7b49934…`), so existing checkpoints still `--resume` |

### Tests moved to `outdated/` (not run after the reorg)

The 21 ISAW structural-pilot test modules (197 tests, all passing on `main`) moved with the pilot
drivers they import to `lattice_model/outdated/isaw_structural_pilot_2026-07/tests/`. They are not
runnable there: their library moved to `single_chain/scripts/`.

- import `run_structural_regime_pilot`: `test_calibration`, `test_certificate_validation`,
  `test_definitions_context`, `test_docs_consistency`, `test_hierarchical_calibration`,
  `test_overlap_refinement`, `test_production_estimator`, `test_production_status`,
  `test_report_rendering`, `test_resume_validation`, `test_seed_aggregation_strict`,
  `test_seed_artifact_alignment`, `test_stage_fingerprint_embedding`, `test_tail_gate_integration`,
  `test_tail_overlap_aggregation`
- import `run_structural_regime_pilot` + ISAW's API-3 `remd_uniform_chain_2_new`:
  `test_companion_artifact_validation`, `test_model_semantic_validation`, `test_resume_fingerprint`,
  `test_seed_artifact_audit`
- `test_direct_k` (`run_direct_k_diagnostic` + API-3 sampler), `test_map_molecular_temperature_to_K`
  (`map_molecular_temperature_to_K`)

The 10 ISAW tests that import the sampler (`test_bin_propagation`, `test_compat_module`,
`test_definitions_resolution`, `test_diagnostics`, `test_geometry`, `test_remd_regression`,
`test_schema_and_features`, `test_schema_context`, `test_isaw_contact_observables`,
`test_isaw_snapshot_hamiltonian_metadata`) were first run against the live API-4 sampler with the v4
JSON; all pass, so they stay with the library in `single_chain/scripts/tests/`.

### V3 whitelist (old-layout strings left on purpose)

- frozen files: `remd_uniform_chain_2_new.py:188-194` (both copies; the `../ISAW Project` lookup is a
  no-op now); `"auto"` as a CLI choice / `shading="auto"` is not a path.
- `exact_enum_multichain.py:406` (comment; file is deploy-pinned).
- data provenance: `multichain/data/fit_summaries/fit_summary_44_*.json:4-5`
  (`/scratch/midway2/ibenderskii/auto/RnBaseline.npz`).
- historical docs with a layout note added: `CONTACT_QUADRATIC_MODELS.md`,
  `EQUILIBRATION_V2.md:212`, `LOCAL_COOPERATIVITY.md:4`, `PAIRSTAT_REFIT_PLAN.md:11`,
  `lattice_model/docs/model_suite_review.md`.
- harness layout compatibility (`validation/run_cases.py`, `golden_check.sh`, `golden_report.py`)
  accepts both layouts so old refs can serve as golden baselines.
- `midway_data/README.md` quotes archive contents; everything under `*/outdated/`; `REORG_*`.

## Deviations from the brief

1. Scratch files (manifests, logs, helper scripts) lived outside the repo in the session scratch dir
   instead of `/tmp/reorg_*` (native Windows Python cannot see Git Bash's `/tmp`).
2. V1 split into V1a/V1b (Phase 4/5 must change blobs of non-frozen files).
3. Frozen set extended by the 23 deploy-pinned multichain files (so the Midway hash check in
   `EQUILIBRATION_V2.md` stays valid); the briefed comment edit in `exact_enum_multichain.py:406` was
   therefore not made.
4. Shared copies in `multichain/scripts/` include `extract_contact_motif_features.py` as well as
   `project_definitions.json` (the consistency check imports it from its own folder).
5. The direct-K output folder is `N30_direct_K_high_v2` — the run_id in its own `run_manifest.json`
   (the brief said `direct_K_N30_high_v2`).
6. Map actions beyond the brief's set: `add_untracked` (tarballs), `restore_from` (diffusion),
   `copy_of` (shared copies), `rename`, `keep`.
7. `p2b` reads `p2`'s output from the athermal folder (`ATHERMAL=` override); `p5`'s `--target` was a
   bare file name in the submit dir and now points at `guest_data/Bongalonta_REMD/`.
8. `pairstat_common.py` imports from its own folder (it raised ImportError without `../ISAW Project`).
9. The two `git show HEAD:<path>` fingerprint checks (`test_pairstat_transfer_smoke`,
   `test_umbrella_bond_codes`) now fail loudly inside a work tree if the path is missing (they
   silently skipped before); `test_isaw_pair_stats` asserts the multichain oracle is present.
10. Golden harness: `golden_report.py` maps both layouts' code dirs to one token before comparing,
    so code paths recorded in outputs (e.g. command lines) still compare; numeric comparison is untouched.
11. Golden baseline is `pre-reorg-2026-12` itself. The plan used a throwaway commit (tag + JSON bump),
    but in the old layout the bump makes the check fail (`JSON 4 != code 3`), see above.
12. V6b added (WL and umbrella samplers are not in the golden harness). Short capped runs so that
    both sides write their output: WL `--m_flat 6 --m_cover 8 --steps_per_worker 100000
    --wl_final_log_f 0.0625`; umbrella `--tail_slope 2`, 4000 steps/window then resumed to 20000.
13. V7 was run in a local clone of the branch with the `outdated/` folders deleted (moving them out of
    the working tree failed: a file there was held open by another process).
14. New guard tests are Python 3.8 compatible and run as plain scripts (Midway3 has no pytest).
15. PR opened through the GitHub connector (`gh` is not installed).

## Open issues (pre-existing; not fixed here)

- `athermal_baseline/data/RnBaseline60.npz`: `c_vals`/`crg_prob` misaligned above m = 44 (file untouched).
- `config_local_coordination_30.json` points at a WL baseline
  (`single_chain_wang_landau_N30_workers12_steps400000000_seed42.npz`) that is in neither the tree nor
  history (listed in `lattice_model/tests/test_data_paths.py` as known missing).
- `fit_lattice_contact_model_parallel.py` and `FIT_TO_DAT.py` default `--baseline`
  (`dists_44mer_long/…`) does not exist and `--remd` defaults to a cwd file name: pass both explicitly
  (frozen files, not edited).
- Shared-copy identity was not enforced before; it is now (`lattice_model/tests/test_shared_copies_identical.py`).
- `run_model_suite_2.py` / `run_chain_length_transfer.py` job signatures contain absolute paths, so
  `--resume` on pre-reorg output folders reruns those jobs.
- `diffusion_summer2025/data/rg_kde_data_44mer.pkl` provenance is undocumented.
- `PNIPAM_FTIR/scripts/*.m` still `addpath('C:\Users\ibenderskii\Documents\MATLAB\')` for external
  functions (TODO left in the code); `checkcode` messages are identical before/after.
- `CN_Spherical Diffusion.py`: NameError (`T_sel = T` before `T` is defined) introduced by the block
  reorder in `4d67b87` (absent at `e4a4014`); restored as is.
- `p6` job usage lines do not export the required `KERNEL`.
- On Windows, `test_umbrella_bond_codes.py` and `test_pairstat_legacy_equivalence.py` exit 1 when
  `TemporaryDirectory` cleanup hits an open `.npz` (WinError 32), before and after.
- `SAWs/updated/.claude/settings.local.json` (untracked local settings) left in place; it is the only
  thing left under `SAWs/`.

## Midway notes

- Don't `git pull` this branch into a checkout that has queued or running jobs started from
  `SAWs/updated/`: their scripts and inputs move.
- Untracked run outputs under the old `SAWs/updated/auto/` (`AthermalBase/`, `mw3_umbrella_runs/`, …)
  stay where they are after a pull; move them yourself if new jobs should find them
  (`p2b` looks in `athermal_baseline/scripts/AthermalBase/`).
- The equilibration-v2 flat deploy directory is unaffected; its pinned files are byte-identical and
  `code_hash` is unchanged.
- `.py` files deploy with CRLF, `.sbatch`/`.sh` with LF (root `.gitattributes`).
