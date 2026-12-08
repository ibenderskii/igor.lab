# Pairstat pipeline: an MD-consistent contact observable

The full plan, motivation and review are in `PAIRSTAT_REFIT_PLAN.md`. This file is the how-to.

## Why

Both MD contact counts are distance-kernel sums over pairs of isopropyl-group centres:
- **Ian:** s(r) = 1/(1+(r/0.7 nm)^6) over **all** pairs, including bonded ones; a continuous value.
- **Yagasaki:** r < 0.70 nm with |i−j| ≥ 6; an integer.

The legacy mapping `m = C_MD − (N−1)` assumes:
- every bonded pair contributes exactly 1;
- local pairs (|i−j| = 2–5) contribute nothing;
- only lattice nearest neighbours count.

All three assumptions are wrong for these definitions. The mismatch over-compacts the lattice chain to reach the MD count, which shows up as an Rg length scale that drifts with T and N. The pairstat observable replaces the mapping, and only the mapping:

    C_model = L_local + sum_{|i-j| >= s_long} K(d^2)
    s_long  = max(s_loc, md_min_separation)
    L_local ~ Normal(lam * n_loc, v * n_loc)      (lam, v per local pair; n_loc = local pair count)
    K(d^2)  = E_u[ f_MD(| a_c * d + ell * (u_j - u_i) |) ]   (isaw_pair_stats.kernel_weights)

## Invariants (what did NOT change)

- **Hamiltonians and samplers.** u(m,T), sat, lcs, the move sets and the bias variable m are untouched. `remd_uniform_chain_2_new.py`, `remd_multichain.py` and `fit_lattice_contact_model_parallel.py` are **not modified**.
- **Umbrella sampler.** `single_chain_umbrella_sampling.py --save_bond_codes` is **opt-in**.
  - Without it, behaviour is unchanged.
  - With it, the main baseline NPZ is identical (tested), and a sidecar `<output>_samples.npz` is added.
  - A checkpoint must be resumed with the same setting it was written with.
- **Transfer script.** `run_chain_length_transfer.py` is extended with opt-in flags only. Without them the REMD commands, and therefore the run fingerprints and `--analyze-only` reuse, are identical to before (tested).
- **Multichain.** Pair statistics for periodic boxes (`isaw_pair_stats.multichain_pair_d2_histogram`) are an observable only: they use the minimum image on wrapped sites, count self-image pairs as intrachain, and apply the separation rule to same-chain pairs only. They must never feed clusters, Dc/L, lcs degrees or u.

## Files

| File | Role |
|---|---|
| `isaw_pair_stats.py` | pair counts by contour-separation class × d², bond codes, deterministic kernel quadrature, periodic-box variant |
| `../../athermal_baseline/scripts/single_chain_umbrella_sampling.py` | `--save_bond_codes`: per-sample configurations plus WHAM weights (sidecar) |
| `build_pairstat_baseline.py` | Phase 2: conditional means (kernel-independent) and per-kernel joint tables, from umbrella samples or an athermal linear-bias ladder |
| `calibrate_contact_kernel.py` | Phase 3: Rg-free calibration of (a_c, ell, s_loc) by T-flatness of the implied Rg scale |
| `fit_pairstat_contact_model.py` | Phase 4/5: fits with the legacy model contract; robustness suite |
| `pairstat_transfer.py` | Phase 6: scores transfer runs (called by the transfer script) |
| `implied_rg_scale.py` | Phase 7: recheck of the Rg length scale |
| `analyze_long_chains.py` | long-chain predictions from target-free transfer runs: Rg, Ree, Var(m)/N peak T_c(N), Rg²/N crossings vs T_θ = h/(s−0.269) (hs), MD-equivalent contacts (both definitions), Kirkwood R_h |
| `pairstat_common.py` | shared helpers |
| `targets_yagasaki/` | Yagasaki 48/96-mer targets (script, manifest, README) |
| `jobs/` (+ `../../athermal_baseline/scripts/jobs/p2_umbrella_bondcodes.sbatch`) | Midway3 sbatch templates; submit from the `scripts/` folder as `sbatch jobs/<name>.sbatch`; **submit only after review** |
| `../../athermal_baseline/scripts/tests/test_umbrella_bond_codes.py`, `tests/test_pairstat_legacy_equivalence.py`, `tests/test_pairstat_transfer_smoke.py`, `tests/test_pairstat_fit_no_local_term.py`, `tests/test_analyze_long_chains.py`, `tests/test_kernel_grid_long_chains.py`, `tests/test_isaw_pair_stats.py` | tests |

## Steps

1. **Phase 2: baselines.** Rerun the umbrella baselines at N = 30, 44, 60 with the same arguments as the Oct-2026 umbrella jobs **plus `--save_bond_codes`**, writing to new file names. Then:

       python build_pairstat_baseline.py --source umbrella \
           --samples RnBaseline44_pairstat_samples.npz --baseline RnBaseline44_pairstat.npz \
           --kernel legacy --kernel ian_switching:0.53:0.08:6 --kernel yagasaki_step:0.53:0.08:6 \
           --out pairstat/N44

   **Gate 2:** the builder raises unless P0(m) and P0(m, Rg) equal the umbrella output (tolerance 1e-10). Separately, compare the athermal ⟨m⟩ and Rg with the existing umbrella baselines. For N = 48 and 96, the athermal ladder can be used instead (`--source ladder`): run `remd_uniform_chain_2_new.py --model hs --params 1000,3` on a 32-temperature ladder with b from +0.30 to −0.97, `--save-configurations`. Cross-validate it against umbrella at N=44 first.
2. **Phase 3: calibration.**

       python calibrate_contact_kernel.py --dataset ian44:pairstat/N44_condmeans.npz:../../../guest_data/Bongalonta_REMD/remd_distributions_44mer.npz:ian_switching ... \
           --dataset yag48:pairstat/N48_condmeans.npz:targets_yagasaki/yagasaki_48mer_T280-360_t500-1500ns.npz:yagasaki_step \
           --a-c 0.45:0.65:0.01 --ell 0:0.30:0.02 --s-loc 4,5,6 --family-consistency --outdir calib

   **Gate 3:** CV ≤ 1% for every dataset at one shared geometry, not on a grid edge. Note that T-flatness alone constrains (a_c, ell) only weakly; many geometries give CV < 0.5%. Use `--family-consistency` and the distribution-level fits (step 3) to choose. Then rebuild the tables for the chosen kernel (the builder is cheap).
3. **Phase 5: refits** (64 temperatures, λ_Rg = 0.5):

       python fit_pairstat_contact_model.py --target ../../../guest_data/Bongalonta_REMD/remd_distributions_44mer.npz \
           --tables pairstat/N44_ian_switching_ac0.5300_l0.0800_s6_tables.npz --model hs --local-term fit \
           --n-restarts 8 --init-from-fit-summary <legacy fit_summary.json> \
           --bootstrap 200 --workers 32 --splits --rg-weight-scan 0,0.1,0.25,0.5,1,2,4 --hessian --outdir refit/N44/hs

   - The objective has degenerate local minima, in which the local term absorbs everything and b(T) runs to its bounds. Always keep the data-driven b*(T) start (default) and the legacy warm start, and check `restart_spread_objective`.
   - Legacy-equivalent configuration, for comparison: `--tables ..._legacy_tables.npz --local-term fixed:1,0`.
4. **Phase 6: transfer** (training λ and v are carried, never refitted):

       python run_chain_length_transfer.py --N 60 --fit-summary N44=refit/N44/hs/fit_summary.json ... \
           --target-npz ../../../guest_data/Bongalonta_REMD/remd_distributions_60mer.npz --target-observable pairstat --target-definition ian_switching \
           --seeds 1,2,3,4,5,6,7,8,9,10 --n-workers 32 --outdir transfer_pairstat_44_to_60

   For the Yagasaki 48 or 96 targets use `--target-definition yagasaki_step`. That definition has no local pairs, and the kernel geometry is taken from the fit summary. N must be > 15 when configurations are saved, because of the REMD structural-bin validation.
5. **Phase 7: scale recheck.**

       python implied_rg_scale.py --a-c A --ell L --s-loc S --dataset ian30:...:ian_switching:LAM ... --outdir scale_recheck

   Also refit with rg_scale free per N (`--rg-scale` scan) and report a_c and rg_scale as separate lengths.

## Long chains (N = 200-1000)

- The single-chain Numba grid is sized pow2 >= N + 2 (0.5 GiB per process up to N = 510, 4 GiB up to N = 1022). Pass `--kernel numba` so a failure is loud instead of a silent fall-back to the Python kernel (~130x slower).
- `local_coordination_saturation` with Numba runs up to N = 1447 (`isaw_kernels.LOCAL_MAX_N`; its cache key, hist[1..6] in base N+1, needs (N+1)^6 < 2^63). Larger N is refused.
- Add `--reptation-fraction 0.5` (opt-in slithering-snake moves; default 0 = unchanged sampler). Measured on collapsed chains: 1.7x faster decorrelation at N = 500, 8x at N = 1000, and much faster burn-in.
- Run `run_chain_length_transfer.py` without a target (`--nT 64 --Tmin 280 --Tmax 360 --save-configurations`), then `analyze_long_chains.py --run-dir ... --outdir ...`.

## Known limitations

- **Expected counts only.** C_long is each configuration's *expected* MD count under the orientation model. Per-pair orientation noise is not added. For Ian, the local-term variance v absorbs part of it; for Yagasaki, add it only if the Phase-3 distribution checks call for it.
- **Low-T Rg width.** MD Rg distributions at 280–300 K are narrower than every lattice variant. That is conformational, not a units issue.
- **Python and dependencies.** Python 3.8 compatible (checked with vermin). Tested with numpy 1.21 and scipy 1.7; the cluster has numpy 1.20 and scipy 1.6, and only long-standing APIs are used.
