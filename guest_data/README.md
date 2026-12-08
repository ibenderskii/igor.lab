# guest_data — data provided by other people

Inputs that come from collaborators or the literature, kept separate from our own runs.
Each folder has its own README with provenance.

| Folder | What | From |
|---|---|---|
| `Bongalonta_REMD/` | Single-chain PNIPAM REMD distributions (Rg, hydrophobic contacts) for N = 30, 44, 60; 64 temperatures, 280–360 K. The fitting targets for `lattice_model/`. | Ian Bongalonta |
| `Yagasaki/` | Per-frame Rg and contact counts for 48- and 96-mers (coil and globule starts, 280–380 K), as a zip. Converted to fitting targets by `lattice_model/single_chain/scripts/targets_yagasaki/make_yagasaki_targets.py`. | Yagasaki MD, packaged by Ian (2026-11-15) |
| `Komatsu/` | Text of Komatsu, Koga & Berx, J. Chem. Phys. 163, 191101 (2025) (CC BY-NC). No simulation data. | published paper |
