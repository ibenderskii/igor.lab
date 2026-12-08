# diffusion_summer2025 — radial diffusion of a collapsing chain (summer 2025)

Summer-2025 work on diffusion in the radius of gyration: a Crank–Nicolson solver for spherical
(radial) diffusion with an initial condition taken from Rg kernel-density estimates, a
Smoluchowski finite-element solver, and an early lattice Monte Carlo of polymer collapse.
Deleted from `main` in `f35fd2a` (2026-07-06) and restored here from its parent `1de6321`
during the 2026-12 reorganisation. The write-up is `Write_up_of_research_2025-08.pdf`.

| Path | What |
|---|---|
| `scripts/CN_Spherical Diffusion.py` | Crank–Nicolson radial diffusion; `--profile gaussian\|shell\|given` (`given` loads the 44-mer KDE via `kde_utils.load_kde_as_u0`) |
| `scripts/smoluchowski FEA.py` | finite-element Smoluchowski solver on a sphere |
| `scripts/kde_utils.py` | `load_kde_as_u0`: KDE {rg_points, kde_values} at T → initial condition u(r) = 4πr²p(r) |
| `scripts/KDE Data getter.py`, `scripts/KDE Data viewer.py` | load / plot `data/rg_kde_data_44mer.pkl` |
| `scripts/self_avoiding_walk_FULL_diffusion.py` | 3D lattice MC of polymer collapse (pivot / crank-shaft / end-flip moves) |
| `data/rg_kde_data_{22,44}mer.pkl` | Rg KDEs per temperature (moved from `PNIPAM_FTIR/`; **provenance unconfirmed — possibly from Ian**; identical to the copies in `C:\Users\ibend\data\` the scripts used to read) |
| `data/images/` | figures from the period; `polymer_2025-08.gif` is the 2025-08-07 animation from `55d4a80` |

Paths resolve relative to the scripts (`Path(__file__).resolve().parents[1] / "data"`).

## Known issue (not fixed)

With the default `--profile given`, `CN_Spherical Diffusion.py` raises `NameError: name 'T' is
not defined`: `T_sel = T` (line ~70) runs before `T = 297` (line ~86). The working version of
`e4a4014` (2025-08-14, "Two state potential. Working!!!") defined `T` first; commit `4d67b87`
(2025-10-18) moved the initial-condition block above the potential block. Restoring the
`e4a4014` order (or passing the temperature explicitly) fixes it; the physics was not touched.
