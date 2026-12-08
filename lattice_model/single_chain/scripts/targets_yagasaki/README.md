# Yagasaki MD targets (48-mer, 96-mer)

These files use the same schema as `remd_distributions_<N>mer.npz` (`temps`, `ct_centers`, `ct_hists`, `rg_centers`, `rg_hists`), plus provenance keys.
- **Source:** `Yagasaki_Distributions_for_Igor` (prepared by Ian, 2026-11-15). Each condition is 50 coil-start chains × 1501 frames (1 ns apart).
- **Contacts:** isopropyl (C3H7) COM pairs closer than 0.70 nm with |i−j| ≥ 6, as a raw integer count. There is **no N−1 offset**.
  - Use `--target-definition yagasaki_step` in the pairstat pipeline.
  - In the legacy pipeline this would need `--target-contact-offset 0`, but the legacy mapping is inconsistent with this definition; see `PAIRSTAT_PIPELINE.md`.

## Which file to use

| File | Use |
|---|---|
| `yagasaki_{48,96}mer_T280-360_t500-1500ns.npz` | **Fitting and transfer** (in-window temperatures only; 500–1500 ns window) |
| `*_t0-1500ns.npz` | Sensitivity check: includes the coil-start relaxation |
| `*_T280-380_*` | Display only; 380 K lies outside the fit window |

## Data-quality notes

- At 96-mer / 300 K, the globule-start and coil-start sets have not converged by 1.5 µs (+1.4 ± 1.2 contacts, −0.13 ± 0.07 nm in the last 100 ns). Treat the 280–320 K 96-mer targets as carrying preparation bias.
- Only 5 in-window temperatures, 20 K apart. The 96-mer collapse happens between 320 and 340 K.

## Regenerating the npz files

The npz files are binary and are not committed. To regenerate them:

    python make_yagasaki_targets.py /path/to/Yagasaki_Distributions_for_Igor ../../data/targets_yagasaki

(run from this folder; the source package is `guest_data/Yagasaki/Yagasaki_Distributions_for_Igor.zip`,
unzip it somewhere outside the repo first).

`targets_manifest.json` records the means of every generated file so a regenerated set can be checked.
