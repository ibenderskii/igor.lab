# lattice_model — coarse-grained lattice model of PNIPAM

A 3D cubic-lattice self-avoiding chain with temperature-dependent contact energies, fitted to
all-atom MD and then used for single-chain and multichain (aggregation) simulations.

```
athermal_baseline/   athermal (T-independent) chain statistics: Wang-Landau and umbrella samplers
single_chain/        fit contact models to MD targets; single-chain REMD; model suite; transfer
multichain/          multichain REMD (aggregation) driven by single-chain fit summaries
validation/          golden-output harness spanning all three (bit-identity of seeded runs)
tests/               cross-project guards (shared-copy identity, default data paths)
docs/                reviews and roadmaps (docs/roadmaps/: reference JSONs)
outdated/            superseded code and runs — deletable; nothing outside it depends on it
```

## Pipeline

1. **Athermal baseline** (`athermal_baseline/scripts/`). `single_chain_wang_landau.py` and
   `single_chain_umbrella_sampling.py` sample the contact/Rg density of states of the athermal
   chain → `RnBaseline{N}.npz`-style baselines (`athermal_baseline/data/`). With
   `--save_bond_codes` the umbrella sampler also writes per-sample bond codes for the pairstat
   observable (job: `jobs/p2_umbrella_bondcodes.sbatch`).
2. **Pairstat tables + fit** (`single_chain/scripts/`). `build_pairstat_baseline.py` turns the
   bond-code baseline into per-kernel tables; `fit_pairstat_contact_model.py` (pairstat
   observable) or `fit_lattice_contact_model_parallel.py` (legacy C_MD − (N−1) mapping) fits a
   contact model to the MD targets — Bongalonta REMD (`guest_data/Bongalonta_REMD/`) and,
   optionally, Yagasaki (`targets_yagasaki/` → `single_chain/data/targets_yagasaki/`). Output:
   `fit_summary.json` per model. See `single_chain/scripts/PAIRSTAT_PIPELINE.md`.
3. **Single-chain validation and transfer.** `remd_uniform_chain_2_new.py` runs REMD of the fitted
   model; `run_model_suite_2.py --config config{30,44,60}.json` runs fit + REMD + comparison for a
   set of models; `run_chain_length_transfer.py` tests a fit at another chain length.
4. **Multichain** (`multichain/scripts/`). `remd_multichain.py --fit-summary-json <fit_summary.json>`
   runs aggregation REMD from a single-chain fit (examples in `multichain/data/fit_summaries/`); see `EQUILIBRATION_V2.md`
   for cluster moves, checkpoint/resume and ladder optimisation.

## Where the data live

| Data | Location | Read by |
|---|---|---|
| MD targets, N = 30/44/60 | `../guest_data/Bongalonta_REMD/remd_distributions_{N}mer.npz` | configs (`target_remd`), WL/`target_support` default, harness |
| Yagasaki 48/96-mer source | `../guest_data/Yagasaki/` (zip) → generated `single_chain/data/targets_yagasaki/` (not committed) | pairstat fit/transfer |
| Legacy athermal baselines | `athermal_baseline/data/RnBaseline{30,44,60}.npz` | configs (`baselines[].path`), WL/umbrella Rg grid |
| WL/umbrella pilot outputs | `athermal_baseline/data/pilots/` | `reanalyse_tail.py`, inspection |
| Model-suite figures (Jul 2026) | `single_chain/data/figures/model_suite_2026-07/` | — |
| Model-suite run outputs | `single_chain/data/model_suite_runs/` (configs' `output_root`; not committed) | — |
| Multichain fit summaries, fits | `multichain/data/{fit_summaries,fits}/`, `multichain/data/single.dat` | examples / inputs |
| Raw Midway archives | `../midway_data/` | — |

Known data caveat: `RnBaseline60.npz` has its `c_vals`/`crg_prob` misaligned above m = 44
(pre-existing; the file is left untouched).

**Always pass `--remd` and `--baseline` explicitly** to `fit_lattice_contact_model_parallel.py`
and `multichain/scripts/FIT_TO_DAT.py`: their default `--baseline`
(`dists_44mer_long/…`) does not exist, and `--remd` defaults to a bare file name in the working
directory.

## Shared code

`single_chain/scripts/` and `multichain/scripts/` each hold their own copies of
`remd_uniform_chain_2_new.py`, `isaw_kernels.py`, `isaw_config_io.py`,
`isaw_contact_observables.py`, `isaw_schema.py`, `lattice_bending.py`, `project_definitions.json`
and `extract_contact_motif_features.py`; every script imports from its own folder.
`tests/test_shared_copies_identical.py` fails if the copies drift — edit both. The multichain
`--resume` check (`multichain_checkpoint.code_hash`) hashes file names + bytes of the sampler
files in its own folder, so a move of the whole folder does not invalidate checkpoints.

## Tests

Run each line in its own process (the single-chain and multichain folders contain same-named
modules, so one pytest session over both would import whichever copy loads first).

```bash
python -m pytest lattice_model/athermal_baseline/scripts/tests
python -m pytest lattice_model/single_chain/scripts/tests
python -m pytest lattice_model/multichain/scripts
python -m pytest lattice_model/validation
python -m pytest lattice_model/tests
# script-style tests (pytest collects nothing from them; run directly):
python lattice_model/athermal_baseline/scripts/tests/test_umbrella_bond_codes.py
python lattice_model/single_chain/scripts/tests/test_<name>.py    # analyze_long_chains, kernel_grid_long_chains,
                                                                  # pairstat_*, reptation, isaw_pair_stats
# entry points:
python lattice_model/athermal_baseline/scripts/single_chain_umbrella_sampling.py --self-test
python lattice_model/athermal_baseline/scripts/single_chain_wang_landau.py --self-test
python lattice_model/single_chain/scripts/remd_uniform_chain_2_new.py --quick-test
python lattice_model/single_chain/scripts/run_model_suite_2.py --quick-test
python lattice_model/multichain/scripts/remd_multichain.py --quick-test
# golden bit-identity check against a baseline ref (~25 min on one core):
bash lattice_model/validation/golden_check.sh -b origin/main
```

On Windows, `test_umbrella_bond_codes.py` and `test_pairstat_legacy_equivalence.py` finish their
checks but exit 1 when `TemporaryDirectory` cleanup hits an open `.npz` handle (WinError 32);
the failure is in the cleanup only (pre-existing).

## Midway notes

- Midway3 stack: Python 3.8.8, numpy 1.22.4, scipy 1.10.1, numba 0.56.4, h5py 2.10.0, no pytest
  (the guard tests in `tests/` also run as plain scripts: `python lattice_model/tests/test_<name>.py`). `.py` files are deployed with CRLF, `.sbatch`/`.sh` with LF
  (enforced by `.gitattributes`).
- Pairstat job templates run from the folder they are submitted from: `cd` into the project's
  `scripts/` folder and `sbatch jobs/<name>.sbatch`. `p2b` reads `p2`'s output from
  `../../athermal_baseline/scripts/AthermalBase/` (override with `ATHERMAL=`).
- The equilibration-v2 multichain jobs use a flat deploy directory
  (`/scratch/midway3/ibenderskii/aggregation/AggregationProject/`); copy the files listed in
  `multichain/scripts/EQUILIBRATION_V2.md` and check their blob hashes there.
- `run_model_suite_2.py` / `run_chain_length_transfer.py` job signatures contain absolute paths, so
  `--resume` on output folders created before the 2026-12 reorganisation reruns those jobs; use
  `run_chain_length_transfer.py --analyze-only` to re-analyse old transfer runs without rerunning.
