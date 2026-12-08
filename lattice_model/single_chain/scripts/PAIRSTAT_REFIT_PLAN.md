# Pairstat refit plan (revision 2, 2026-11-28)

This file has three parts:

- **Part A** is the plan (2026-11-18).
- **Part B** is the pre-implementation review. Its corrections override Part A where they differ.
- **Part C** is the implementation status on branch `feature/pairstat-observable`.

How to run each phase is in `PAIRSTAT_PIPELINE.md` (same folder).

> Paths updated for the 2026-12 layout: files formerly in `auto/` and the ISAW library are in this
> folder (`lattice_model/single_chain/scripts`), the umbrella sampler is in
> `../../athermal_baseline/scripts`, the multichain code in `../../multichain/scripts`.
> `mw3_umbrella_runs/`, `yag_work/` etc. are Midway/Cowork run folders, not repo paths.

---

# Part A: plan


Prepared 2026-11-18 for `ibenderskii/igor.lab` at commit `72afa88`.

- Nothing in the repo has been changed.
- Every phase below ends with a **gate**: a pass/fail check that must succeed before the next phase starts.
- Code, numbers and figures referenced here are in `yag_work/` (see `REPORT.md` §6–9 and `contact_recount/`).

---

## 0. Why we are doing this

**The problem.** The single-chain model compares a lattice contact count with an MD contact count. The current pipeline matches them as `m_lattice = C_MD − (N−1)`, where `m` is the number of nonbonded nearest-neighbour (NN) lattice pairs. That mapping assumes the MD count consists of two parts:
- every bonded pair, contributing exactly 1;
- one unit per lattice NN contact, and nothing else.

Ian's README (`contact_recount/IAN_README_remd_distributions.md`) shows the MD count is something else:

> For each residue, take the geometric center of the 10-atom isopropyl group; evaluate `s(r) = (1 − (r/0.7)^6) / (1 − (r/0.7)^12)` over **all** N(N−1)/2 pairs and sum.

Note that `s(r) = 1/(1 + (r/0.7 nm)^6)`. It equals 1/2 at 0.70 nm and decays only as r⁻⁶. The legacy mapping is inconsistent with this definition in three ways:

1. **Bonded pairs are not worth exactly 1.** For plausible adjacent isopropyl-centre distances of 0.5–0.65 nm (an assumption; not measured here), each contributes about 0.6–0.9.
   - This is why 5.4% of the N=30 target lies below m = 0 after subtracting 29.
   - It is also why the best offset in my trial was about 0.86–0.92 (N−1), not N−1.
2. **Local pairs count too.** Pairs with |i−j| = 2–5 contribute a substantial, roughly per-bond amount that the lattice has no counterpart for.
3. **Pairs beyond the NN shell are credited.** Face-diagonal, body-diagonal and farther pairs get weights of order 0.4, 0.17, 0.08, …. The lattice NN count ignores them, and their number grows with compaction.

**What the wrong mapping does.** In this session (REPORT §6–9) it showed up as:
- an "Rg length scale" that drifts with T and N, in both Ian's and Yagasaki's data. Contact-matched implied scales are 0.44 / 0.48 / 0.52 at N = 30/44/60 (320 K), and 0.514 → 0.559 (N=48) and 0.535 → 0.622 (N=96) from 280 → 360 K;
- the lattice chain being over-compacted to reach the MD contact count. That is the "too few contacts and too small Rg" pathology at N=60;
- probably the model ranking as well. Under a consistent count the cooperative models (sat, lcs) over-collapse at N=96, while the old N=96 success of hs depended partly on the offset artifact.

**Evidence that a consistent count fixes most of this:**
- **Yagasaki** (hard 0.70 nm cutoff, |i−j| ≥ 6). Counting lattice pairs as NN + γ × face-diagonal with γ ≈ 0.2, calibrated Rg-free, makes the implied scale flat in T: CV 0.2% (N=48) and 0.8% (N=96). The scale comes out at 0.470 / 0.490, consistent with the independent 0.4632.
- **Ian.** A trial hs refit with a short-range term plus shells improved the fit from 0.079 → 0.029 bits/T (N=44) and 0.146 → 0.044–0.055 (N=60).
- **Both definitions, one geometry (Phase-0 result, §1.3).** A single geometric mapping from lattice distance to isopropyl-centre distance (a_c ≈ 0.53 nm, smearing ℓ ≈ 0.08 nm) does two things at once:
  - it reproduces the Yagasaki-calibrated shell weights;
  - applied to Ian's switching function with |i−j| ≤ 5 treated empirically, it gives T-flat implied scales (CV 0.1–0.9%) at N = 30/44/60.

**What changes and what does not.**
- The lattice Hamiltonian, the move sets, the contact count `m` used in u(m, T), the lcs coordination degrees, the clusters and Dc/L are **unchanged**.
- Only the *observable* used to compare the lattice with MD changes, and the fits that depend on it.
- The aim is to refit every model against a count that means the same thing on both sides. Then we can re-ask three questions: does b(T) transfer across N, which model wins, and is the Rg scale really constant?

---

## 1. The observable

### 1.1 MD definitions in play

| | Ian (REMD, N = 30/44/60, 64 T) | Yagasaki (MD, N = 48/96, 6 T) |
|---|---|---|
| site | geometric centre of the 10-atom isopropyl group | COM of the C3H7 group (same 10 atoms) |
| pair rule | all N(N−1)/2 pairs, including bonded | \|i−j\| ≥ 6 |
| weight | s(r) = 1/(1+(r/0.70)^6), smooth | 1 if r < 0.70 nm, else 0 |
| value type | continuous | integer |

The geometric centre and the mass-weighted COM of the same 10 atoms differ by much less than 0.1 nm, so both datasets are treated as the same site.

### 1.2 Lattice-equivalent observable

For a configuration X, split the pairs by contour separation.
- **Local pairs, 1 ≤ |i−j| < s_loc.** These are set by PNIPAM's local chemistry (tacticity, dihedrals), which a monomer-resolution lattice does not represent. A naive point-site kernel over-counts them by about 2× (§1.3). Model them **empirically** as a per-bond term L ~ Normal(λ(N−1), v(N−1)), independent of the lattice state, with λ and v as fitted nuisance parameters. Optionally test a weak dependence on compaction, λ → λ + κ·m/N.
- **Long-range pairs, |i−j| ≥ s_loc.** Use a geometric kernel on the lattice distance d:
  `K_def(d²; a_c, ℓ) = E_u[ f_def( | a_c·d + ℓ(u_j − u_i) | ) ]`, with u_i and u_j independent random unit vectors.
  - f_def is the MD weight function: the switching function for Ian, the step at 0.70 nm for Yagasaki.
  - a_c is the effective lattice spacing *for isopropyl-centre distances*. It is not the Rg scale, and it is shared by both datasets because both use the same chemical site.
  - ℓ is the side-chain displacement smearing, also shared.

The observables are then:
- Ian: `C_Ian = L + Σ_{|i−j|≥s_loc} K_sw(d²_ij)`.
- Yagasaki: `C_Y = Σ_{|i−j|≥6} K_step(d²_ij)`. There is no local term, because Yagasaki excludes |i−j| < 6.

**Legacy reproduction (used as a test).** Take K = 1 if d² = 1 and 0 otherwise, s_loc = 2, and L ≡ N−1 deterministic. This gives `C_Ian = (N−1) + m`, which is exactly the legacy mapping. The new fitter path must reproduce legacy fits bit-for-bit in this configuration.

**Sufficient statistic to store.** For every baseline sample, keep the pair counts n[class, d²]:
- separation classes |i−j| = 1, 2, 3, 4, 5, 6–10, 11–20, ≥ 21;
- every representable d² ≤ 64 (54 values; d² = 7, 15, 23, 28, 31, 39, 47, 55, 60, 63 are not sums of three squares).

Any isotropic pair kernel is then a dot product, so a_c, ℓ, s_loc or even the MD definition can change without re-simulation. The truncation is safe: s(8·0.46 nm) ≈ 5·10⁻⁵, so the tail beyond d² = 64 adds at most about 0.1 even for N=60.

### 1.3 Phase-0 results (already done, on single-seed sandbox ladders)

Script: `contact_recount/phase0_kernel_check.py`.

- **Naive point-site kernel** (a_c = 0.4632, ℓ = 0, all pairs): at N=44, athermal, the predicted ⟨C⟩ is 94, against Ian's 52 at 280 K. The |i−j| ≤ 5 classes alone give 81. So the local pairs must be modelled empirically.
- **Geometric kernel matched to the Yagasaki calibration** (w1 ≈ 1, w2/w1 ≈ 0.21, w3 ≈ 0): a_c ≈ 0.53 nm, ℓ ≈ 0.08 nm. The same geometry gives Ian's switching-function weights w(d² = 1, 2, 3, 4, 5, 6, 8) = 0.81, 0.40, 0.17, 0.08, 0.04, 0.025, 0.011. That makes w2/w1 = 0.49, consistent with the independent Ian-only shell calibration (γ ≈ 0.42).
- **Ian, s_loc = 6, Rg-free calibration of λ:**

  | N | λ per bond | T-flatness CV | implied scale |
  |---|---|---|---|
  | 30 | 0.955 | 0.1% | 0.461 |
  | 44 | 1.095 | 0.4% | 0.419 |
  | 60 | 1.055 | 0.9% | 0.450 |

  Smaller s_loc (2, 3, 4) is worse (CV 1–2%).
- **Open flag:** Ian's N=44 sits about 8% below N=30 and N=60. His MD Rg also has an odd local exponent: 0.47 for 30 → 44 but 0.70–0.78 for 44 → 60. Phase 7 checks whether this survives full baselines; if it does, ask Ian whether the 44-mer setup differed. That is a question about his setup, not a recount request.

---

## 2. Phase map

| Phase | Output | Gate |
|---|---|---|
| 1 | `isaw_pair_stats.py` (generalized contact_shells) plus tests | brute force, legacy equivalence, multichain rules |
| 2 | pair-stat baselines N = 30, 44, 60 (+48, 96) | athermal moments and P0(m) match the existing umbrella baselines |
| 3 | calibrated observable (a_c, ℓ, s_loc, λ, v) | Rg-free T-flatness on both datasets; one geometry for both |
| 4 | fitter `pairstat` mode | legacy mode bit-identical; legacy-equivalent kernel reproduces legacy fits |
| 5 | refits of all models at 30/44/60 | convergence, restarts, bootstrap, splits, λ_Rg scan |
| 6 | transferability: 44↔60, → Yagasaki 48/96, 48↔96 | REMD convergence thresholds; direct REMD agrees with reweighting |
| 7 | Rg length-scale recheck | flat in T; N-dependence quantified |
| 8 | write-up | numbers regenerated from files, not edited |

Phases 1 and 3 can start immediately. Phase 2 is the only expensive one.

---

## Phase 1: Pair-statistics module (extend `contact_shells.py`)

**Goal.** One authoritative implementation that returns n[class, d²] per configuration, for single chains (open space) and multichain boxes (periodic).

**Steps:**
1. Create `isaw_pair_stats.py`, starting from `yag_work/contact_recount/contact_shells.py`. Add `pair_d2_histogram(coords, sep_edges, d2_max=64)` for single chains, and `multichain_pair_d2_histogram(coords_unwrapped, L, sep_edges, d2_max)` returning intra (by chain) and inter counts.
2. Keep `contact_shells` as a thin view (d² = 1, 2, 3) so the existing reference scripts keep working.
3. Add `bond_codes(coords)` and `coords_from_bond_codes(codes)`: a lossless uint8 encoding (index of the unit bond vector among the 6), N−1 bytes per configuration. This is the storage format for Phase 2.
4. Add `kernel_weights(definition, a_c, ell, d2_values, n_mc, seed)`. It is deterministic (fixed seed, fixed n_mc ≥ 10⁶) and cached; its output includes the MC standard error per weight.
5. Make the multichain code use the same file, via a copy plus a checksum test (`test_isaw_copies_identical.py`), or via an import path. Stale copies caused the `model_api_version` problem before.

**Multichain rules** (already enforced in `contact_shells.py`; keep them):
- minimum image on wrapped sites only, never cross-chain unwrapped differences;
- self-image pairs count as intrachain;
- the separation rule applies only to same-chain pairs;
- each pair is counted once, in one d² bin;
- interchain pairs are globally unique, and the pairs vs incidences distinction is kept.
- **New guard:** a d² histogram up to d2_max needs L > 2·√d2_max to be unambiguous, i.e. **L ≥ 17 for d2_max = 64**. Production boxes are L = 17–25. Refuse to run otherwise, or lower d2_max automatically and record that.
- The pair statistics are observables only. They never feed `interchain_pair_counts`, clusters, Dc/L, lcs degrees, or u.

**Tests (gate 1):**
- brute-force O(N²) equality on random SAWs, compact snakes, and packed periodic boxes with wrap-around and self-images;
- d² = 1 with |i−j| ≥ 3 equals the sampler's `m`;
- the |i−j| = 2, d² = 2 bin equals `lattice_bending.count_bends`;
- multichain d² = 1 equals `multichain_contacts.full_contact_counts` and the per-chain cache;
- bond-code round trip is exact;
- `kernel_weights` reproduces the step kernel's analytic limit at ℓ = 0;
- the existing 268 checks in `test_contact_shells.py` keep passing.

---

## Phase 2: Baselines with pair statistics

**Goal.** Athermal baselines P0 that carry, per retained sample: m, Rg_lattice, bends, the coordination histogram (for lcs), the window and walker labels, the WHAM log-weight, and the bond codes. The pair statistics are recomputed from the bond codes offline.

**Sampler change** (`../../athermal_baseline/scripts/single_chain_umbrella_sampling.py`):
1. In `advance_walker`, at each sample (the `step % sample_every` branch), append `bond_codes(chain)`.
2. Add `"bond_code_samples"` to `SAMPLE_KEYS`. This uses the existing all-keys-or-none `append_samples` discipline, so a bond-code row can never slip relative to its window label.
3. Save `bond_code_samples` (uint8, n_samples × (N−1)), the per-sample WHAM log-weight, and `pair_stats_schema` metadata. Add a CLI flag `--save_bond_codes` (default on for new runs). Write to a **new** file name, `RnBaseline{N}_umbrella_pairstats.npz`; never overwrite existing baselines.
4. Storage: N=60, 7.2·10⁶ samples × 59 B ≈ 0.43 GB; N=44 ≈ 0.21 GB; N=30 ≈ 0.21 GB. That is acceptable on scratch. If memory is tight in the sampler, write in chunks to HDF5 instead of building one NPZ.

**Offline post-processing** (`build_pairstat_baseline.py`, new):
1. Reconstruct coordinates in chunks, compute n[class, d²] (uint16), and assert m(recount) == `contact_samples` for every sample.
2. Write `RnBaseline{N}_pairstats.h5` with per-sample arrays and the definition metadata. At about 0.86 kB per sample in full, either keep the full table for a thinned calibration subset (about 5·10⁵ samples) or store per-sample kernel sums for a fixed kernel (§Phase 3), or both.

**Baselines to build.**
- N = 30, 44, 60: the umbrella sampler, matching the existing fits.
- N = 48, 96: for the Yagasaki checks. The umbrella sampler is pure Python with pull moves; time it with a pilot first. A fallback is the numba linear-bias REMD ladder used in this session (32 lanes, b from +0.30 to −0.97, 6000 × 1000 steps). That took about 3.5 min at N=48 (1 worker) and 6.6 min at N=96 (2 workers) on a laptop-class CPU. Its moves are pivot, crankshaft and end only, so it must be cross-validated against the umbrella baseline at N=44 or N=60 before being trusted at 96.
- Pass `m_max` explicitly, as required by the handoff.
- For N ≥ 60, check that the compact tail is reached. The old N=60 support problem was 8.4% of target mass above the baseline range.

**Gate 2:**
- (a) The athermal ⟨m⟩, σ_m and ⟨Rg⟩ of each new baseline agree with the existing umbrella baseline to within its blocked standard error. For reference, my sandbox ladders were within 0.5% of the old values.
- (b) P0(m) agrees with the existing baseline wherever both have support. Do not use `RnBaseline60.npz` for this comparison, because of its alignment bug; use the Oct-2026 umbrella file.
- (c) The bond-code recount reproduces m for 100% of samples.
- (d) WHAM has converged and the umbrella diagnostics pass (round trips, overlap, per-level standard error).
- (e) Ladder fallback only: its P0(m, Rg) agrees with the umbrella baseline at N=44 within the statistical error.

---

## Phase 3: Calibrate the observable mapping

**Goal.** Fix (a_c, ℓ, s_loc) once, for the chemical site, using both datasets. Fix how λ and v enter.

**Steps** (on the thinned full-histogram subsets from Phase 2):
1. **Rg-free T-flatness scan.** For a grid of (a_c, ℓ, s_loc), with λ profiled out per N:
   - compute the contact-matched implied scale s(T) = ⟨Rg⟩_MD / ⟨Rg_lat⟩(b*) for Ian (64 T × N = 30/44/60) and Yagasaki (5 T × N = 48/96);
   - score each grid point by CV across T within each N.
   - This repeats `calibrate_gamma.py` and `phase0_kernel_check.py` on the production baselines.
2. **Cross-definition consistency.** Require a single (a_c, ℓ) for both datasets, since they share the site. Report how each dataset's optimum moves if the parameters are split.
3. **Distribution-level check.** At the 3–5 best grid points, run hs fits (contact JS + 0.5 Rg JS) at each N to make sure the means-based choice also gives good distributions. Prototypes: `fit_ian_trial.py`, `gamma_fit.py`.
4. **Decide:**
   - (a_c, ℓ, s_loc), fixed for production;
   - λ and v: fitted per chain length, as nuisance parameters reported alongside b(T); or shared per bond across N (fewer parameters, also a test);
   - whether a compaction term κ in λ is needed. Add it only if it improves held-out temperatures on every split, by the same guardrail as `rgmap_diag`.
5. Record the decision and its evidence in `project_definitions.json` as a new block, `md_equivalent_contact_definition`, with its own `schema_version`. Leave `contact_definition` and `model_api_version` alone, because the Hamiltonian does not change. Then confirm the resolved path with `isaw_schema.RESOLVED_DEFINITIONS_PATH`.

**Gate 3:**
- T-flatness CV ≤ 1% at every N in both datasets, at one shared (a_c, ℓ);
- the chosen point is not on a grid edge;
- the kernel MC error is below 10⁻³ per weight.
- If Ian's N=44 remains an outlier in level but not in flatness, record it and continue. Do not tune the kernel per N to hide it.

---

## Phase 4: Fitter changes (`fit_lattice_contact_model_parallel.py`)

**Design.** Add a `pairstat` contact-observable path parallel to the existing scalar and local-coordination paths. The existing paths must stay bit-identical.

1. **New module `md_contact_observable.py`:**
   - kernel definitions (`ian_switching`, `yagasaki_step`), which consume `isaw_pair_stats.kernel_weights`;
   - `long_range_sum(n_table, weights, s_loc)`;
   - the local-term model `local_kernel_on_grid(lam, v, N, grid)`, a discretized Normal convolution kernel;
   - spec and metadata helpers.
2. **New baseline loader `load_pairstat_baseline(path, kernel_spec)`.** It returns per-sample arrays m, coordination histogram, Rg_lattice, log-weight, and `obs_long` (the long-range kernel sum for the fixed kernel). Samples may be aggregated into unique (m, coordination state, obs_long bin, Rg bin) records with summed mass, like the sparse lcs tables, for speed.
3. **Prediction:**
   - weights ∝ exp(logw − u), using `make_contact_u_fn` for scalar models and `make_contact_state_u_fn` for lcs; the reweighting variables are the same as now;
   - P(obs_long | T) on the **target's own contact grid**, by cloud-in-cell binning (no integerization);
   - convolve with the local kernel for Ian's data (not for Yagasaki's);
   - extend the grid on both sides to cover the model support. This keeps the "union support, no truncation" rule;
   - P(Rg | T) from the same weights.
4. **Target handling.** In `pairstat` mode `--contact_offset` is forbidden (it is an error if given), and the target grid is used as is. For Ian's data use the native 0.40–0.56-wide bins; for Yagasaki, integer bins.
5. **Parameters.** The model parameters (hs, hs+q, poly2/3, Cp, sat, lcs) stay as they are. The nuisance parameters (λ, v) are appended with bounds (λ ∈ [0.3, 1.6], v ∈ [0, 0.5]) and recorded separately. Bootstrap, splits, the Hessian and restart diagnostics all include them, and the reports list them apart from b(T).
6. **CLI:**
   - `--contact-observable {legacy_offset, pairstat}` (default `legacy_offset`);
   - `--pairstat-baseline PATH`, `--md-definition {ian_switching, yagasaki_step}`;
   - `--kernel-ac`, `--kernel-ell`, `--s-loc`, `--local-term {fit, fixed:λ,v, none}`;
   - `--obs-grid {target, uniform:<width>}`.
7. **Fit summary.** Add a `contact_observable` block (definition, kernel parameters and MC seed, s_loc, λ, v, baseline path and sha256, schema version) and set `contact_offset: null`. Keep every key the REMD loaders read (`model`, `params`, `Tref`, `Tscale`, `kappa_bend`, `fit_chain_length`, `rg_scale`) unchanged in meaning. Check that `remd_uniform_chain_2_new.py`, `remd_multichain.py` and `run_chain_length_transfer.py` load the new summaries. They should ignore the extra block, and the multichain Hamiltonian must not use it.
8. **Gate 4 tests:**
   - (a) `legacy_offset` mode reproduces the current fit summaries for N44/N60 hs, sat and lcs bit-for-bit, using golden outputs from the present code;
   - (b) `pairstat` with the legacy-equivalent kernel (NN indicator, s_loc = 2, L ≡ N−1, v = 0) reproduces the legacy objective value to 1e-10 on the same baseline;
   - (c) the reweighted means agree with direct REMD at fixed parameters (as in `fit96/baseline_validation_vs_direct_REMD.csv`: ≤ 0.7 contacts, ≤ 0.03 nm);
   - (d) `--quick-test` is extended with a synthetic pairstat case.

---

## Phase 5: Refit the models

**Scope.**
- Ian, N = 30, 44, 60, all 64 temperatures, λ_Rg = 0.5, JS.
- Models: hs, hs+q, poly2, poly3, heat_capacity, sat, lcs.

**Steps:**
1. Primary fits: 8 restarts, with warm starts from the legacy fits. Keep heat-capacity's known 2-of-8 basin issue in mind and consider the reparameterization from handoff §8.3.
2. The robustness suite exactly as before:
   - 200 temperature bootstraps, using the parallel bootstrap patch;
   - 16 validation splits;
   - optimizer diagnostics;
   - a λ_Rg scan over {0, 0.1, 0.25, 0.5, 1, 2, 4}.
3. Sensitivity: refit hs and the winning model at kernel parameters ±1σ of the Phase-3 calibration, and at s_loc = 5 and 7.
4. Compare with the legacy fits: per-T JS, b(T) curves, parameter shifts, rank changes. **Report legacy and new side by side; do not overwrite legacy outputs.**

**Gate 5:**
- all optimizations converge;
- the restart spread is below 10⁻⁴ bits/T for the reported optimum;
- no parameter sits on a bound unless explained;
- the bootstrap 95% intervals are finite.
- N = 30 is fitted and reported, but stays out of transfer analysis under the standing scope constraint. Note in the write-up that its negative-support artifact disappears under the new mapping.

---

## Phase 6: Transferability tests

All runs use `run_chain_length_transfer.py` with 10 paired seeds, the 64-T ladder, and the production schedule.

**Script changes:**
1. Add `--save-configurations` and `--snapshot-stride` pass-through to the REMD script. This replaces the temporary wrapper `_remd_with_snapshots.py`.
2. Add `--target-observable {legacy_offset, pairstat}` with the same kernel spec as the fitter. In `pairstat` mode the default N−1 offset must be disabled; that default is the main way to silently get the wrong answer.
3. Compute the observable from snapshots with `isaw_pair_stats` (as in `recount_h5.py`), and report JS (contacts, Rg, combined), not only mean RMSE.

**Test matrix:**
- (a) **Ian ↔ Ian:** fits from N44 run at N=60 and the reverse, for every model, under the new observable. Compare with the Mw3Data legacy transfers (44 → 60: contact RMSE hs 2.34, sat 0.98, lcs 1.05).
- (b) **Ian → Yagasaki:** N44 and N60 fits run at N = 48 and 96. Compare with the Yagasaki 500–1500 ns targets using the Yagasaki kernel (same a_c and ℓ, step function, |i−j| ≥ 6, no local term). This is the cross-dataset test.
  - Trial result for hs: better at 48, worse at 96 (REPORT §9).
  - The key question is whether a cooperative model refitted under the consistent count produces the sharper 96-mer collapse.
- (c) **Within Yagasaki:** fits at 48 run at 96 and the reverse. This needs the Phase-5 machinery applied to the Yagasaki targets, using only the 5 in-window temperatures.

**Gate 6:**
- every REMD run passes the handoff thresholds: ESS ≥ 100, drift ≤ 1σ, swap ≥ 0.05, coverage ≥ 0.8, ≥ 64 round trips, split-R̂ ≤ 1.05.
- In this session some lcs-N60 seeds at N=96 had ESS 89–94, and N=96 would need more cycles.
- Direct-REMD means agree with the baseline-reweighted predictions at the same parameters.

---

## Phase 7: Recheck the Rg length scale

1. **Contact-matched implied scale** s(N, T) under the final observable, for every (N, T) in both datasets (`implied_scale.py`, generalized). Report CV in T per N and the trend in N.
2. **Free rg_scale fits.** Refit hs and the winning model with rg_scale free at each N. Report the scale with bootstrap intervals and compare with 0.4632, which was calibrated at N=44 under the legacy mapping.
3. **Joint fits across N** with one shared rg_scale (`joint_gamma.py`, generalized). Test whether the scale is N-independent within each dataset (Ian 30/44/60; Yagasaki 48/96) and across the two.
4. Report a_c (the contact geometry) and rg_scale (the Rg mapping) as **separate lengths**. They need not be equal, since isopropyl centres sit outside the backbone. The Phase-0 numbers were a_c ≈ 0.53 nm and rg_scale ≈ 0.46–0.49.
5. **Known residuals to quantify, not tune away:**
   - about 4% scale growth per doubling of N, seen in both datasets in this session;
   - MD Rg distributions at 280–300 K that are narrower than any lattice variant (sd/mean 0.135 vs ≥ 0.19 at N=48);
   - Ian's N=44 level.

**Gate 7:** the scale question has a quantitative answer (constant within X%, or a drift of Y% per doubling with an interval), with supporting figures.

---

## Phase 8: Write-up and manuscript consequences

- Regenerate every number from output files; nothing is edited by hand.
- Manuscript sections to revisit:
  - the observable-mapping section (§3.2 in the handoff numbering), including the N−1 offset and R_g = 0.4632 × R_g,lattice;
  - the support-problem discussion (§4.2);
  - the "too few contacts and too small R_g" argument (§5, conclusion 4);
  - model rankings (§4.4);
  - transferability.
- State explicitly that the Hamiltonian is unchanged and that only the observable mapping and the fits are new.

---

## Appendix A: Executing on Midway3 with Claude Code (permission tiers)

| Tier | Actions |
|---|---|
| **Never** | Modify, delete or overwrite existing baselines (`RnBaseline*.npz`, `*_umbrella.npz`), fit summaries, or Mw3Data outputs; push to `main`; change `model_api_version` or the existing `contact_definition`; touch multichain Hamiltonian code. |
| **Allowed freely** | Create a branch (`feature/pairstat-observable`); add new modules and tests; write to new output directories; run unit tests and `--quick-test` on a compute node (not the login node). |
| **With approval** | Every `sbatch` submission (state the walltime and core estimate first); edits to shared isaw_* modules; edits to the fitter, samplers or transfer script beyond the documented flags; any change to `project_definitions.json`; merging to `main`. |

Approval checkpoints: end of each gate (1–7), each with a short summary of what passed and the numbers.

## Appendix B: Compute and storage estimates

| Item | Estimate |
|---|---|
| Umbrella baselines N = 30/44/60 | Same as the Oct-2026 umbrella runs (check the Midway `mw3_umbrella_runs` logs). The bond-code overhead is negligible next to the pull-move sampler. |
| Bond-code storage | N−1 bytes per sample: ~0.2–0.45 GB per N (30–60); ~0.7 GB per 7·10⁶ samples at N=96 |
| Offline pair recount | O(N²) per sample; about 1.3·10¹⁰ pair operations at N=60. Minutes to under an hour chunked over 32 cores. |
| Fits | Like the current suite; the reweighting cost per evaluation is similar to the lcs sparse path |
| Transfer REMD | As in Mw3Data (44 → 60 took 6–6.5 h per seed). Add the N = 48/96 runs; my 5-lane N=96 runs took ~2 min per seed here, so the 64-lane production ladder is longer but fine. |

## Appendix C: Risks and open questions

1. The empirical local term (λ, v) may correlate with b(T) at low T. Watch the Hessian correlations and the split stability.
2. a_c, ℓ and λ are partly degenerate. That is why Phase 3 fixes the geometry from both datasets jointly before the b(T) fits.
3. The kernel assumes isotropic, uncorrelated side-chain orientations. If Phase 3 cannot find one (a_c, ℓ) for both datasets, fall back to free shell weights (w1, w2, w3), fitted Rg-free per dataset, and report the discrepancy.
4. Ergodicity of compact states at N=96. The REMD ladder has no pull moves, so cross-check against the umbrella sampler.
5. Ian's N=44 outlier: see the flag in §1.3.
6. The Yagasaki 96-mer at 280–320 K still carries start-state bias (REPORT §1). Use the 500–1500 ns targets and report the sensitivity.

## Appendix D: Files from this session to start from

- `contact_recount/contact_shells.py`, `test_contact_shells.py`: the Phase-1 starting point (268 checks pass).
- `contact_recount/recount_h5.py`: offline recount of saved configurations, single-chain and multichain.
- `contact_recount/calibrate_gamma.py`, `calibrate_ian.py`, `phase0_kernel_check.py`: Phase-3 prototypes.
- `contact_recount/fit_ian_trial.py`, `gamma_fit.py`, `joint_gamma.py`, `transfer_from_ian_refit.py`: Phase-4/5/7 prototypes.
- `scripts/build_baseline.py`: WHAM for the linear-bias ladder (the Phase-2 fallback).
- `baselines/`: sandbox ladder baselines at N = 30/44/48/60/96 with per-sample arrays (prototype only).
- `contact_recount/IAN_README_remd_distributions.md`: Ian's definition (provenance).

---

# Part B: review before implementation


I checked the plan against the project goals and standing constraints (handoff §1, §8.3, §9) and against the actual code paths at `72afa88`:
- the fitter's contact and Rg grids, loss and restart scheme;
- the umbrella sampler's sample store, checkpoint and WHAM;
- the REMD and transfer scripts' fit-summary consumers.

## Consistency with the project goals

- **Handoff §8.3, scientific next step 3:** "Revisit the contact mapping — estimate offsets or monotone transforms jointly across chain lengths". The plan does this with an observable model derived from Ian's and Yagasaki's written definitions, shared across chain lengths and datasets.
- **Step 1 (structural basis):** per-sample bond codes are full configurations, which is exactly what Theory.md §13.9 / §29 says is missing (contact lists).
- **Step 2 (joint P(m, Rg)):** the new tables are joint in m.
- **Framework.** The exact-reweighting framework (bias in m only) and the Stage-3 Hamiltonian u(m, T) = b(T)·m (and sat/lcs) are untouched. Only the observable changes.
- **Standing constraints kept:**
  - no claims outside 280–360 K (Yagasaki 380 K stays out of every fit);
  - N=30 is fitted but excluded from transfer;
  - paired seeds; the simpler model is preferred when two are equivalent;
  - the h/s zero crossing is never called a transition temperature.

## Corrections adopted for the implementation

1. **Observable nuisance parameters in transfer tests.** λ and v describe per-bond chemistry. In transfer runs they are taken from the *training* fit, never refitted at the target N; refitting would leak target information into a transfer test.
2. **Comparison grid.** The default is unit-width bins centred on integers in raw MD-count space. That is what the legacy fitter effectively uses after its integer shift, so new and legacy JS values stay comparable. Target-native bins are an option.
3. **Legacy-equivalence scope.** The legacy fitter compares:
   - contacts on the integer range of the shifted target (baseline mass outside it is dropped);
   - Rg on the *model* grid (rg_scale × baseline rg_edges, with the target rebinned onto it);
   - using eps-clipped JS in nats, summed over temperatures.

   The pairstat fitter reuses these exact functions (imported from the legacy module) and grids. Its grid is the union of target and model ranges, which equals the target range in the legacy-equivalent configuration. The equivalence test therefore covers the **full combined objective**, not just contacts.
4. **Separate script instead of editing the 6,000-line fitter.** `fit_pairstat_contact_model.py` imports the model contract (`MODEL_REGISTRY`, `make_contact_u_fn`, `make_contact_state_u_fn`, loss and rebin helpers) from `fit_lattice_contact_model_parallel.py` and leaves that file untouched. Legacy outputs are bit-identical by construction. The robustness suite (restarts drawn with the same scheme, temperature bootstrap, 16 splits, λ_Rg scan) is re-implemented compactly.
5. **Deterministic kernel weights.** The difference of two independent random unit vectors has magnitude density s/2 on [0, 2] and an isotropic direction. Each kernel weight is therefore a 2-D integral: Gauss–Legendre for the switching function, and analytic in the angle for the step function. This removes Monte-Carlo noise from Gate 3.
6. **Separation classes.** These must resolve s_loc ∈ {5, 6, 7}, so they are |i−j| = 1, 2, …, 7 individually, then 8–10, 11–20, ≥ 21 (10 classes).
7. **Umbrella output left byte-for-byte unchanged.** Per-sample arrays and bond codes go into a sidecar file, `<output>_samples.npz`. Bond-code recording draws no random numbers, so the Markov chain and every existing output are unchanged.
8. **Calibration needs only per-m conditional means.** The bias acts on m only, so all samples with the same m carry the same athermal weight. That means E[n_{class, d²} | m], E[Rg | m] and P0(m) are sufficient for the Rg-free T-flatness calibration, and no thinning is needed. Distribution-level checks use the per-kernel tables.
9. **Checkpoint compatibility.** In-flight umbrella runs must stay resumable. Bond-code recording can be switched off (`--no_bond_codes`), and resuming fails loudly if the checkpoint and the flag disagree.
10. **Transfer script.**
    - New flags only change the REMD command when they are given, so existing run fingerprints are unchanged.
    - In pairstat mode, `--target-contact-offset` is an error and the legacy offset-based target metrics are disabled, because they would silently apply N−1.
    - Pairwise fit-vs-fit outputs are still written.
11. **`project_definitions.json` not edited yet.** It holds frozen definitions. The new module carries a provisional, versioned definition until Phase 3 fixes the kernel geometry.
12. **Yagasaki targets** go into the repo (about 20 kB each) together with the script that makes them and their provenance.
13. **Fit summaries** gain a `contact_observable` block with `contact_offset: null`. I checked every consumer: none reads `contact_offset` from a summary. The REMD loaders read `model`, `params`, `Tref`, `Tscale`, `kappa_bend`, `fit_chain_length` and `model_api_version`; the transfer script also reads `rg_scale`.

---

# Part C: implementation status (branch `feature/pairstat-observable`, 2026-11-28)

References above to `yag_work/...`, `REPORT §…` and `contact_recount/…` point to the Cowork analysis package. That package is not in the repository.

## What is implemented

| Phase | Code | Status |
|---|---|---|
| 1 pair statistics | `isaw_pair_stats.py` | Done. Classes \|i−j\| = 1…7, [8,11), [11,21), [21,∞) × d² ≤ 64 (54 values); bond codes; deterministic quadrature kernels; periodic multichain variant. |
| 2 baselines | `../../athermal_baseline/scripts/single_chain_umbrella_sampling.py --save_bond_codes`, `build_pairstat_baseline.py` | Code done; production runs pending (Midway3). |
| 3 calibration | `calibrate_contact_kernel.py` | Code done; needs Phase-2 baselines. |
| 4 fitter | `fit_pairstat_contact_model.py` (new script; the legacy fitter is untouched) | Done. |
| 5 refits | `jobs/p5_refit_pairstat.sbatch` | Template. |
| 6 transfer | `run_chain_length_transfer.py --target-observable pairstat`, `pairstat_transfer.py` | Done. |
| 7 scale recheck | `implied_rg_scale.py` | Done. |

## Verification (sandbox: numpy 1.21 / scipy 1.7; vermin: Python ≥ 3.8)

- `tests/test_isaw_pair_stats.py`: 528 checks.
  - Brute force over separation classes, d² and the beyond-d2_max tail.
  - NN count and `lattice_bending.count_bends` cross-checks.
  - Bond-code round trip.
  - Quadrature vs Monte Carlo (5σ).
  - Multichain minimum image, self-images and box-shift invariance; d² = 1 counts equal the repo multichain oracle.
- `../../athermal_baseline/scripts/tests/test_umbrella_bond_codes.py`: 4076 checks.
  - The default output is identical to the committed sampler.
  - The output with `--save_bond_codes` is identical to the output without it.
  - Decoded configurations reproduce m, Rg, bends and coordination for every sample.
  - Weights reproduce c_prob; samples survive checkpoint/resume; mismatched resume settings are refused.
  - The existing `--self-test` also passes.
- `tests/test_pairstat_legacy_equivalence.py`.
  - The builder's P0(m) and P0(m, Rg) equal the umbrella output to 2e-15.
  - With the legacy kernel and the fixed local term, the pairstat objective equals the legacy objective (≤ 1e-10) for hs, sat and lcs at random parameters.
  - The two fitter CLIs agree to 10 digits in the objective and 6e-6 in parameters.
- `tests/test_pairstat_transfer_smoke.py`.
  - Legacy REMD commands are identical to the committed script, so fingerprints are kept.
  - The pairstat transfer runs end to end, carries the training local term, rejects an offset, and `--analyze-only` reuses the runs.
- Existing `tests/test_baseline_grids.py` and `tests/test_target_support.py` pass. A legacy-mode `--dry-run` with the Mw3Data fit summaries prints commands identical to the committed script.

## First real-data numbers (single-seed sandbox ladder baseline, N=44, hs, 64 T; not publishable)

| Observable | Objective (nats, sum) | Combined (bits/T) | Parameters |
|---|---|---|---|
| Legacy mapping (`--local-term fixed:1,0`, legacy kernel) | 3.467 | 0.078 | h = 433.1, s = 1.643 (umbrella fit: 436.4, 1.650) |
| Ian switching kernel (a_c 0.53, ell 0.08, s_loc 6), local term fitted | 0.993 | 0.022 | h = 368.1, s = 1.356, lam = 0.214 per local pair, v ≈ 0 |

**Calibration check** (Ian 44 + Yagasaki 48, sandbox baselines). T-flatness is satisfied (CV < 0.4%) over a broad (a_c, ell) valley, so T-flatness alone does not pin the geometry. Use `--family-consistency` and distribution-level fits once the N = 30/44/60 (and 48/96) baselines exist.

## Revisions made during implementation

- **Local-term scaling.** The local term scales with the number of local pairs n_loc = Σ_{k=md_min}^{s_long−1}(N−k), not with N−1, so lam is per pair and transfers across N without a length-dependent bias.
- **Separate datasets.** Yagasaki's definition (md_min_separation = 6) has no local pairs whenever s_loc ≤ 6.
- **Data-driven start.** The pairstat objective has degenerate local minima, where the local term absorbs the signal and b(T) runs to a bound. The fitter therefore adds a start from the contact-matched b*(T) line (`--no-data-start` restores the legacy start set). Use legacy warm starts as well.
- **Small chains.** Configuration saving in `remd_uniform_chain_2_new.py` requires N > 15 (structural-bin validation); transfer targets satisfy this.
- **Target files.** The Yagasaki target `.npz` files are binary and are not committed; regenerate them with `targets_yagasaki/make_yagasaki_targets.py`.
