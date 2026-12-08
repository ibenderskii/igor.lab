# Yagasaki 48-/96-mer distributions

`Yagasaki_Distributions_for_Igor.zip` (13.7 MB unpacked, 100 files) — prepared by Ian
on 2026-11-15 from Yagasaki's MD simulations of PNIPAM 48- and 96-mers. This is a different
simulation set-up (force field, contact definition) from the Bongalonta REMD targets; see
`START_HERE.txt` and `Yagasaki_Rg_and_contacts.pdf` inside the zip for the definitions.

- `data/{coil,globule}.n-{48,96}.T-{280,300,320,340,360,380}/{rg_nm,contacts}.npy`: per-frame
  observables, shape (50 chains, 1501 frames, 1 ns apart); `data/time_ns.npy`.
- Contacts: isopropyl COM pairs closer than 0.70 nm with |i−j| ≥ 6, raw integer count (no N−1
  offset). Only 280–360 K (5 temperatures) are inside the lattice-model fit window.
- `run_manifest.csv`, `SHA256SUMS.txt`, `validation_npy.json`, `Load_and_plot.ipynb`,
  `plot_from_npy.py`.

## Converting to fitting targets

Unzip outside the repository, then from `lattice_model/single_chain/scripts/targets_yagasaki/`:

    python make_yagasaki_targets.py /path/to/Yagasaki_Distributions_for_Igor ../../data/targets_yagasaki

That writes `remd_distributions`-style npz files (not committed) plus a manifest; the committed
`targets_manifest.json` records the expected means so a regenerated set can be checked. Which
file to use for what is described in `targets_yagasaki/README.md`.
