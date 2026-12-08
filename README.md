# igor.lab

A collection of scripts, data, and helpers I use in my lab work. Entirely for work.

| Folder | What |
|---|---|
| [`lattice_model/`](lattice_model/README.md) | Coarse-grained lattice model of PNIPAM: athermal baselines, single-chain fits and REMD, multichain aggregation REMD, golden-output validation harness. Start here. |
| [`guest_data/`](guest_data/README.md) | Data from other people: Bongalonta REMD targets (30/44/60-mers), Yagasaki 48/96-mer distributions, the Komatsu–Koga–Berx (2025) paper text. |
| [`midway_data/`](midway_data/README.md) | Raw result archives copied back from the Midway clusters (zips/tarballs, indexed, not extracted). |
| `PNIPAM_FTIR/` | MATLAB analysis of FTIR temperature ramps of PNIPAM in D₂O: `scripts/` (`.m`), `data/` (spectra), `outdated/`. |
| [`diffusion_summer2025/`](diffusion_summer2025/README.md) | Summer-2025 radial-diffusion work (Crank–Nicolson / Smoluchowski solvers, Rg KDEs), restored from history. |

`outdated/` folders hold superseded material; they can be deleted without breaking anything
outside them. The 2026-12 reorganisation is recorded in `REORG_MAP.csv` (every old path → new
path) and `REORG_NOTES.md` (verification, known issues, Midway notes).
