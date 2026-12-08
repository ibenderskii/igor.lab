# midway_data — raw Midway cluster archives

Raw result packages copied back from the RCC Midway clusters, kept exactly as downloaded
(not extracted). The curated inputs that scripts actually read live in the project `data/`
folders (for example `lattice_model/athermal_baseline/data/`, `guest_data/Bongalonta_REMD/`).

"Code" is the code revision that produced the package. It is filled in only where the package
records it itself; otherwise the latest commit on or before the run date is given as an
unverified hint.

| Folder / file | Run date | Code | Contents (from `unzip -l` / `tar -tzvf`) |
|---|---|---|---|
| `2026-10-17/Mw3Data_2026-10-17.zip` (43 MB) | 2026-10-16/17 | not recorded (hint: `9e21d5d`) | 551 files, 82 MB unpacked. Umbrella-baseline runs: `multichain/MC44_M16_conc_umbrella_3models/` and `MC60_…/` (121 files each, M=16 concentration sweeps), `transfer/chain_length_transfer_44_to_60_umbrella_3models/` and `60_to_44_…/` (134 files each), `inputs/fits/` (27), `job_scripts/` (6), `README.txt` (78 jobs, all COMPLETED) |
| `2026-12-02/Mw3Data_2026-12-02.zip` (17 MB) | 2026-11-29 to 12-02 | `auto/` = main `982ec8c` (per its `README.txt`; multichain = deployed AggregationProject copies, blob hashes listed there) | 2101 files, 69 MB unpacked. Pairstat refits and transfers: `long_chains/runs/` (471), `transfers/{x1,x1_legacy,x2,x3}/` (313 each), `fss/runs/` (145), `fits/refit*/` (103), `calibration/c2_candidates/` (21), `overview/` (5 tables), `job_scripts/`, `README.txt`. Treated as fixed reference outputs by `lattice_model/single_chain/scripts/PAIRSTAT_REFIT_PLAN.md`. |
| `2026-12-03/crossN_results_2026-12-03.tar.gz` (1.3 MB) | 2026-12-03 | not recorded (hint: `48abbbf`) | 393 entries, 4.2 MB unpacked. Cross-N study E1–E4: `e1/` (31), `e1_rgw/` (15), `e2/` (11), `e3/` (11), `e4/` (262), `reports/` (11 STOP reports), `scripts/` (46), `jobs/` (4), `FINDINGS_2026-12-03.md` (start here) |
| `2026-12-03/blind96_crossN_results_2026-12-03.tar.gz` (56 MB) | 2026-12-03 | not recorded (hint: `48abbbf`) | 310 entries, 91 MB unpacked. `blind96/` (291: frozen 96-mer predictions with `SHA256SUMS`, `REPORT.md`, diagnostics D1–D5), `crossN_E2_v2_addendum/` (16), an unchanged copy of the earlier crossN package (`crossN_results_2026-12-03_v2.tar.gz`), `README.md` (built 2026-12-03T22:59) |
| `model_suite_2026/quart_model_suite_output_{30,44,60}mer.zip` (14–15 MB each) | 2026-07-30 (manifest timestamp) | not recorded (hint: `0f369b5`; the manifest records sha256 of every input) | 402 files each, 19–21 MB unpacked: `final_joint_baseline_{N}mer/{hs,hs_m2_const,hs_m2_hs,saturating_cooperative_contact}/` (94 each), `comparison/` (+14 plots), `manifest.json`, `pipeline.log`. Produced by `run_model_suite_2.py` with `config{N}.json` (Midway2 software stack per the manifest); figures from these runs are in `lattice_model/single_chain/data/figures/model_suite_2026-07/`. |
| `slurm_guide.txt` | — | — | Notes on Slurm usage (moved from `PNIPAM_FTIR/data/`). |

To look inside without extracting: `unzip -l <zip>` or `tar -tzvf <tar.gz>`. To pull one file:
`unzip -p <zip> README.txt`, `tar -xzOf <tar.gz> <member>`.
