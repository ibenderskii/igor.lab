# Equilibration v2 for the multichain aggregation sampler

This release adds five opt-in changes to `remd_multichain.py`. **If you pass no new flag, every output is bit-identical to `main` 982ec8c.** That covers `results.csv`, `swap_rates.csv`, `move_acceptance.csv`, `distributions.npz`, every diagnostics file and the HDF5 snapshots. The RNG draws and the move-counter shapes are unchanged too.

The only new file a default run writes is `<prefix>_final_state.npz`. A run summary gains its `equilibration_v2` block only when a new flag has a non-default value. Passing a flag explicitly at its default changes nothing: `--cluster-sweeps-per-swap 0`, `--observable-stride 1` and `--init-state dispersed` all leave the outputs unchanged.

| Flag | Default | Purpose |
|---|---|---|
| `--cluster-sweeps-per-swap K` | 0 (off) | K × n_clusters rigid cluster translations per lane and cycle |
| `--cluster-max-step D` | 1 | 1 = the six unit vectors; D ≥ 2 = uniform in [−D, D]³∖{0}, with D ≤ (L−1)//2 |
| `--init-state` | `dispersed` | `aggregated` (attach-growth, seeded per lane), `aggregated-compact` (melt-density serpentine globules), `mixed` |
| `--init-aggregated-above T` | – | `mixed`: lanes with T ≥ T\* start aggregated |
| `--observable-stride k` | 1 | record observables every k cycles |
| `--checkpoint-every C` | 0 (off) | write `<prefix>_checkpoint.npz` every C cycles, at a stop, and at completion |
| `--resume` | – | continue from the checkpoint up to `--n-cycles` |
| `--max-wall-hours H` | – | checkpoint and exit with code 3 once H hours have elapsed |
| `--init-from FILE` | – | start the lanes from a checkpoint or final-state file (nearest T) |
| `--allow-code-change` | – | resume even though the sampler source hash changed |
| `--print-fingerprint` | – | print the argument fingerprint (as stored in the checkpoint and final state) and exit; the sbatch template uses it to refuse a prefix that holds a different run |
| `optimize_ladder.py` | standalone | equal-acceptance ladder from `*_swap_rates.csv` |
| `profile_multichain.py` | standalone | s/cycle and main-process profile |
| `equil_v2_report.py` | standalone | round trips from a checkpoint; dispersed vs aggregated comparison |

## 1. Rigid cluster translation

**The move.** A *cluster* is a connected component of chains joined by at least one interchain nearest-neighbour contact on the wrapped lattice. This is exactly the adjacency the energy uses for `m_inter`, so the threshold is always 1. `--cluster-contact-threshold` still defines only the cluster *observables*. One block runs after the rotation block in every lane sweep:

1. Label the clusters once. Labels are canonical: clusters are numbered by their smallest chain index. If there is only one cluster, the block returns without drawing (a whole-box translation is physically a no-op).
2. Make K·n_c attempts. Each attempt draws `r = randrange(n_c)`, then a displacement index `randrange(n_d)`, where n_d = 6, or (2D+1)³−1 for D ≥ 2.
3. Run two full passes over the cluster's beads:
   - *pass 1* fails if a new site is owned by a non-member (overlap);
   - *pass 2* fails if any neighbour of a new site belongs to a non-member (the move would create a contact).
4. An accepted move removes every old member site, writes every new one, and re-bases each member chain into the primary box.

The move is implemented twice: `multichain_moves.cluster_translation_block` (the Python reference) and `multichain_kernels._cluster_block` (numba). Both run on the same RNG stream after the existing sweep, which is itself unchanged. The start-up self-check runs the block in lockstep, including one start with real multi-chain clusters; if the compiled block fails, `--kernel auto` falls back to Python. With K > 0 the move counters gain a 7th row, `cluster_translation`:

| Column | Meaning |
|---|---|
| `proposed` | attempts |
| `geometrically_valid` | no overlap |
| `state_changing` | equal to `geometrically_valid` |
| `metropolis_accepted` | no new contact; acceptance is 1 |

With D = 1 an overlap is impossible, because a non-member would have to be adjacent, which the cluster definition rules out. So in that case `geometrically_valid == proposed`.

**Detailed balance.**

1. A threshold-1 cluster has no contact with any non-member. A rigid translation preserves every wrapped relative displacement inside the cluster. It therefore preserves:
   - every intrachain contact, including contacts with a chain's own periodic image;
   - every member–member contact;
   - every bend;
   - every per-chain contact count;
   - every per-bead degree, both intra and inter.

   Pass 2 forbids new member/non-member contacts, so no contact is made or broken. As a result, an accepted move leaves the reduced potential unchanged for every model path (linear, contact-quadratic, label-blind global, local coordination, plus bending). The Metropolis factor is exactly 1, and no random number is drawn for it.
2. The threshold-1 partition is unchanged by accepted moves, so n_c and the cluster sizes are invariant.
3. Take a transition x → y produced by (cluster r, displacement d). Its proposal probability is 1/(n_c·n_d). The reverse y → x comes from (r, −d), with the same probability:
   - the displacement set is closed under negation (index i ↔ n_d−1−i);
   - n_c is the same in y;
   - 1 ≤ D ≤ (L−1)//2 means no two displacements produce the same y.

   Combined with step 1, P(x→y) = P(y→x) and π(x) = π(y), so detailed balance holds. A rejected merge leaves the chain at x, and its reverse is impossible by construction.
4. Repeating K·n_c attempts with n_c conserved is a power of a π-reversible kernel on each class of states with equal n_c, so it preserves π. Composing it with the other sweep blocks also preserves π.

**Tests (`test_cluster_moves.py`).**

- *Exact stationarity.* For (M, N, L) = (3, 3, 4) and (2, 4, 4), the sampled P(m_intra), P(m_inter), P(n_bend) and P(n_clusters) are compared with exact enumeration (`exact_enum_multichain.py`). This is done for hs, hs + bending and local coordination saturation, each with about 0.3–0.5 M cluster attempts (about half accepted), plus a K = 0 control. All give max z < 2.
- *Transition symmetry.* Direct P(x→y) = P(y→x) on states with several clusters, including D = 2.
- *Uniformity.* With only cluster moves on, the relative position of two clusters is uniform over the independently computed admissible set (χ²/dof < 1.6).
- *Labels.* The Python, compiled and oracle partitions agree.
- *Lockstep.* Python == numba over 5 models × 7 kinds of start × D ∈ {1, 2}.
- *Run level.* python == numba == 2 workers.
- *Fallback.* `--kernel auto` falls back when the compiled block fails.
- *Default.* K = 0 is the historical sampler, including the CLI outputs.
- *Mobility.* The relative chain-COM mean-squared displacement grows 3.8×.

## 2. Checkpoint, resume, warm start

**No RNG state is needed.** Every random number comes from a `random.Random` built fresh for one (seed, cycle, lane) or (seed, cycle, 1000 + pair) (`_lane_seed`). No generator outlives its cycle. The complete sampler state at a cycle boundary is therefore:

- the lane states and their caches;
- the move counters;
- the walker maps and swap counters;
- the recorded trajectories and post-burn-in accumulators;
- the next cycle index.

That is what `<prefix>_checkpoint.npz` holds.

**Checkpoint file format.** It is a plain `.npz`: no pickles, and strings are stored as numpy unicode. It is streamed one array at a time into a temporary file in the same directory, flushed, fsync'ed and atomically renamed (`os.replace`). A kill during a write leaves the previous checkpoint intact, and stale temporaries are deleted at start-up.

**Final state.** `<prefix>_final_state.npz` is always written on completion, last of all files. It holds the lane coordinates and caches, temperatures, walker maps and `cycles_done`, and doubles as the completion marker.

**Guarantees.**

- *Interrupted run.* Same `--n-cycles`, then `--resume`: bit-identical to an uninterrupted run, for every output. The run summary differs only in timestamps, wall time, kernel provenance and resume provenance.
- *Extension.* `--resume --n-cycles` larger than before: every per-cycle trajectory, swap counter, walker history, move counter, result and diagnostic is exact. The `coord_*` post-burn-in accumulators (coordination joint table, mean degree by position) are sums over a fixed window starting at cycle s·k:
  - the window is exact when it does not move, or when the new window starts at or after the checkpoint cycle (the accumulators are then reset). This covers C/2 → C at `--burnin-frac` ≥ 0.5, and any extension by a factor ≥ 1/f;
  - otherwise the old window is kept, `coord_post_burnin_start_cycle` records it, a warning is printed, and `equilibration_v2.coord_window_exact` is false.

  For exact `coord_*` windows, plan the total `--n-cycles` up front and chain jobs with `--max-wall-hours`.
- *Refusals.*
  - **Argument fingerprint differs.** The fingerprint covers M, N, L, all sweep counts including K and D, the lambdas, kappa_bend, cooperativity and weights, the model, params, Tref and Tscale, the exact ladder, the seed, burnin_frac, cluster_contact_threshold, the init options and the stride. The error lists the keys that differ.
  - **Sampler source hash changes,** unless `--allow-code-change` is given.
  - **`--n-cycles` is below the checkpoint cycle.**
  - **HDF5 snapshots** (`--save-configurations`) are combined with checkpointing, stopping or resuming. The snapshot writer cannot append after a restart.
- *Allowed to differ on resume:* `--n-cycles`, `--n-workers`, `--kernel`, the checkpoint and stop flags, and the post-processing flags (`--rg-scale`, `--rg-bins`, `--diagnostics`, plots, `--debug-contacts`).
- *Regenerating outputs.* If `--resume` finds `next_cycle == n_cycles`, it only rewrites the outputs. This also covers a job killed during the output phase.
- *`--init-from`.* M, N and L must match. Each lane starts from the saved lane with the nearest temperature (ties go to the lower one), and all caches are rebuilt from the coordinates. The run summary then reports `independent_initialization: false`. A later `--resume` does not reread the warm-start file: the lanes come from the checkpoint, and the file's recorded hash is reused. The source may move or change afterwards, but the `--init-from` argument itself must stay the same.
- *Completion check.* Before skipping a run as complete, the sbatch template compares `--print-fingerprint` with the `fingerprint` stored in the final state and checkpoint. A prefix that holds a different run is refused.

**Exit codes:** 0 = complete; 3 = checkpointed but not complete (resume); anything else = error.

## 3. Ladder optimiser (`optimize_ladder.py`)

```
python optimize_ladder.py runs/s*/run_swap_rates.csv --n-lanes 48 --out-npz ladder.npz
python optimize_ladder.py --window early_checkpoint.npz late_checkpoint.npz --n-lanes 48
```

**Pooling and checks.**

- Counts are pooled over seeds as a_j = Σacc/Σprop.
- A binomial χ² test warns when seeds disagree.
- Zero-proposal pairs and mismatched ladders or run summaries are refused.
- Acceptances of exactly 0 or 1 are clamped by half a count.

**Metrics.** The default length is the Gaussian-overlap metric, ds = 2·erfcinv(a), with predicted a = erfc(ds/2). It is exact for Metropolis swaps between Gaussian energy distributions of equal width, and it is additive along the ladder.

`--metric sqrt-ln-a` gives the formula from the request, ds = sqrt(−ln a). That form agrees with the Gaussian result only in the low-acceptance tail. At a ≈ 0.9 against a ≈ 0.2 it misjudges the lane density by a factor of 3–4.

**Placing the new lanes.** The cumulative length is interpolated piecewise-linearly in ln T. New lanes are placed uniformly in length, with Tmin and Tmax kept fixed.

**Output.** The script prints the `--temps` string and the predicted acceptance of each pair. `--target-acceptance` reports how many lanes are needed. `--window` uses the swap counts between two checkpoints, which excludes the burn-in.

Near the transition, P(E) is bimodal and the Gaussian model is only approximate. Iterate: pilot run → optimise → re-measure.

## 4. Per-cycle overhead (profile → fixes) and `--observable-stride`

**Fixes.** All of these leave the outputs bit-identical.

1. **Lazy occupancy map.** `MultiChainState.site_owner` is built from the coordinates only when something reads it. The compiled sweep, the multiprocessing reconstruction and the compiled observables never read it. This removes three O(M·N) Python dict builds per lane and cycle:
   - in the worker;
   - at the end of every numba sweep;
   - in the main process after every worker result (`build_site_owner`).
2. **Observables in the workers.** The state-only observables are computed right after each lane's sweep, in the worker when running in parallel. They cover contacts, Rg, clusters, Dc, the degree summary and S, and they travel with the state through the swaps. The main process adds only the T-dependent terms (u, eeff, u_linear, u_coop).
3. **`--observable-stride k`.** Observables are recorded on cycles with `cycle % k == 0`. Walker history, swaps and move counters stay per cycle, and every consumer uses one burn-in window starting at cycle s·k. Memory and checkpoint size scale with the number of records, about 1.8 KB per lane-record at M = 128. **Use k ≥ 10 for long M ≥ 64 runs.**

   **Per-cycle arrays become per-record with k > 1.** NPZ arrays that are per cycle at k = 1 then hold one row per *record* (cycles 0, k, 2k, ...). This covers `coord_degree_hist`, `n_bends` and every `*_post` array of the diagnostic trajectories. `coord_n_post_cycles` then counts records. Index them with `coord_post_burnin_start_record` (written only when k > 1), never with the cycle index `coord_post_burnin_start_cycle`. `observable_stride` is recorded in the NPZ, in the diagnostics (`sample_spacing_cycles`) and in the run summary. In the diagnostics, τ_int and ESS are then in units of records.

**Measured before / after.** Setup: `profile_multichain.py` at M = 128, N = 96, L = 59, 48 lanes linear over 280–360 K, hs (golden parameters), numba kernel, 100 timed cycles after 3 warm-up cycles. The machine is a laptop (Intel i7-1360P: 4 performance + 8 efficiency cores, Python 3.13). `main` runs 1.9× slower here than on caslake (4.43 vs 2.30 s/cycle, 1 worker), so **use the ratios, not the absolute times**. The aggregated start is 48 attach-growth lanes loaded into both code versions. Both versions give identical trajectories: the same ⟨f_max⟩ to all printed digits in every pair.

| Configuration (s/cycle) | `main` | this branch | speed-up |
|---|---|---|---|
| hs, 1 worker, dispersed start | 4.43 | 3.88 | 1.14× |
| hs, 8 workers, dispersed start | 2.07 | **0.595** | **3.5×** |
| hs, 1 worker, aggregated start | 3.34 | 3.05 | 1.10× |
| hs, 8 workers, aggregated start | 1.92 | **0.547** | **3.5×** |
| lcs, 8 workers, dispersed start (60 cycles) | 2.33 | 1.50 | 1.56× |
| hs, 8 workers, aggregated, `--cluster-sweeps-per-swap 2` | – | 0.707 | (+29% for the move) |
| … and `--observable-stride 10` | – | **0.465** | 4.1× vs `main` without cluster moves |

**Before the change, the main process was the bottleneck.** On `main`, 8 workers buy only 2.1× over 1 worker, which matches the Midway3 saturation near 1.2 s/cycle. The main process rebuilt the occupancy dict and computed every lane's cluster/contact observables serially, every cycle. After the change, 8 workers give 6.5× (3.88 → 0.595) and the main process is no longer the limit.

**lcs gains less** because its sweeps cost about 2.5× those of hs inside the workers. Each lane also ships its per-bead degree cache (12,288 × 2 int64 values) to and from the workers every cycle.

**Expected on caslake.** These are projections, not measurements. Each one is Midway3's measured `main` rate at 8 workers (~1.2 s/cycle, main-process bound) times the laptop after/before ratio at 8 workers. M = 128, 48 lanes, 8 workers:

| Model and options | Derivation | s/cycle |
|---|---|---|
| hs | 1.2 × 0.595/2.07 | ≈ 0.34 |
| hs, K = 2, stride 10 | 1.2 × 0.465/1.92 | ≈ 0.29 |
| lcs, K = 2, stride 10 | hs value × 2.5 (lcs/hs ratio after the change, 1.50/0.595) | ≈ 0.73 |

On `main` the same jobs ran at about 1.2 s/cycle regardless of worker count. Measure these on caslake with the P0 scan below before sizing production.

**Where the main process spent its time.** This is a cProfile of the main process, per cycle, hs, 8 workers, dispersed start, with start-up excluded. It covers 30 cycles, not 100: cProfile slows pure-Python code, the timings above come from separate unprofiled 100-cycle runs, and 30 cycles already give stable proportions. Read these as proportions.

| Main-process work per cycle | `main` | this branch |
|---|---|---|
| Lane observables (`cycle_observables`: per-chain Rg² 0.61 s, clusters 0.15 s, Dc 0.09 s) | 0.71 s | 0 (in workers) |
| Compiled pair counts + degree recount (one L³ grid each, per lane) | 0.47 s | 0 (in workers) |
| `build_site_owner` after every worker result | 0.49 s | 0 (lazy) |
| `executor.submit` + explicit result waits (IPC) | 0.65 s | 0.10 s |
| Swaps, potential, appends | < 0.01 s | < 0.01 s |
| Other: blocking in `Future.result` while workers run, profiler overhead | 0.39 s | 0.58 s |
| **Total main-process loop (profiled)** | **2.72 s** | **0.69 s**, mostly waiting for workers |

**What the workers now carry.** In serial-equivalent seconds per cycle at M = 128 hs: the numba sweeps take about 2.1 s, and the state-only observables about 0.95 s. Of the latter, per-chain Rg² (a Python loop over chains) is about 0.6 s, the compiled pair counts and degrees about 0.25 s, and Dc about 0.1 s. `--observable-stride 10` removes 90% of the observable cost, which is why stride 10 more than pays for the cluster block.

**A remaining opportunity, not taken.** Compiling the per-chain Rg² would save about 20% of a serial cycle. It was left alone because a compiled version must reproduce numpy's floating-point reduction order exactly to keep the outputs bit-identical. The stride already amortizes it.

**From the aggregated start the picture is the same.**

- The main-process loop at 8 workers falls from 2.72 to 0.55 s/cycle (profiled).
- With 1 worker, the compiled sweep step falls from 2.51 to 1.90 s/cycle, because it no longer rebuilds the Python occupancy dict after every sweep.
- The observable cost (~0.95 s/cycle serial) is the same as from the dispersed start.

**The late-cycle slowdown was not reproduced.** The ~2.4× slowdown of late cycles seen on Midway3 does not appear here: from the attach-growth aggregates, cycles are no slower than from dispersed ones. On `main` part of that slowdown probably came from the serial main-process observables. Late compact aggregates may still be slower to sweep, so the SU estimate keeps a 1.5× late-cycle factor as a margin.

## 5. Aggregated starting states

- **`aggregated` (attach-growth).** Each lane gets its own seed (the existing initialization seeds). Chains are random self-avoiding walks attached one by one to a free frontier site of the cluster. The candidate with the most contacts out of 16 is kept, which gives a local density of about 0.2–0.4. The result is one threshold-1 cluster, and lanes are independent. For M = 128 it takes about 8 s per lane; aggregated lanes are built in parallel when `--n-workers` > 1.
- **`aggregated-compact`.** Deterministic melt-density serpentine globules (4×5×5 blocks for N = 96) placed face to face. It is the strongest test, but relaxation can start only at the surface, so it is slow. All lanes start from the same state, and the run summary sets `independent_initialization: false`.
- **`mixed`.** Lanes with T ≥ T\* start aggregated; the others keep the classic dispersed states.

Tests: `test_init_states.py` covers validity, refusals, identity across kernels and workers, and a hysteresis smoke test. Validity is checked for attach-growth up to (M, N, L) = (64, 96, 47); the 48 M = 128 lanes used for profiling were also built and validated. For the compact globules it is checked up to (128, 96, 59).

**Choice of start.** `aggregated` means attach-growth, as chosen during planning. The melt-density globules, which are the literal "compact" start, are `aggregated-compact`. They make the strongest hysteresis test but relax only from the surface. The validation plan therefore adds one optional compact pair.

## Changed and new files

Branch `agg/equilibration-v2` (from `main` 982ec8c), all under `SAWs/updated/Aggregation Project/` (since the 2026-12 reorganisation: `lattice_model/multichain/scripts/`).

| File | Status | What |
|---|---|---|
| `remd_multichain.py` | changed | CLI flags; cluster block plumbing; aggregated/mixed init; parallel observables, stride; checkpoint / resume / init-from / final state; exit codes |
| `multichain_moves.py` | changed | cluster labels, displacement map, trial, apply, block (Python reference) |
| `multichain_kernels.py` | changed | `_cluster_labels` / `_cluster_block` (numba); counter-shape check; self-check covers the block; lazy occupancy |
| `multichain_state.py` | changed | lazy `site_owner`; `initialize_aggregated_state`, `initialize_clustered_state`, `initialize_compact_aggregated_state` |
| `multichain_diagnostics.py` | changed | cluster-move diagnostics when on; stride-aware trajectory NPZ |
| `multichain_checkpoint.py` | new | atomic npz IO, fingerprint, code hash, lane-state loading |
| `optimize_ladder.py` | new | ladder optimiser |
| `equil_v2_report.py` | new | progress / hysteresis reports from checkpoints |
| `profile_multichain.py` | new | s/cycle and main-process profile for any code version |
| `exact_enum_multichain.py` | new | exact enumeration of tiny systems (test helper) |
| `test_cluster_moves.py`, `test_init_states.py`, `test_checkpoint_resume.py`, `test_observable_stride.py`, `test_optimize_ladder.py`, `test_exact_enum_multichain.py`, `test_equil_v2_defaults.py` | new | tests; each runs as `python test_x.py` (no pytest needed) and under pytest |
| `jobs/jobs_equil_v2_template.sbatch` | new | validation job template (LF, enforced by `.gitattributes`) |
| `.gitattributes`, `EQUILIBRATION_V2.md` | new | `*.sbatch` stays LF; this document |
| `LOCAL_COORDINATION_SATURATION.md` | changed | note on per-record coordination arrays under `--observable-stride` |

Unchanged, and still identical to the deployed blobs: `multichain_observables.py`, `multichain_contacts.py`, `multichain_config_io.py`, `remd_uniform_chain_2_new.py`, `isaw_kernels.py`, `lattice_bending.py`. No Hamiltonian, model, potential, contact-definition or fit code changed.

**Verification on the dev machine.**

- **Golden harness.** `validation/golden_check.sh -b main -c 'mc_*'` gives ALL IDENTICAL against `main` at 1 and 2 workers. The only exception is `final_state.npz`, reported as "only in B"; with it hidden the result is ALL IDENTICAL. The worker-invariance check passes with it present.
- **Integer digests.** The digests recorded on `main` match (`test_equil_v2_defaults.py`), on both Python 3.13 and Python 3.8.8 / numpy 1.22.4 / numba 0.56.4 (a conda env pinned to the Midway3 versions).
- **Existing tests.** 293 pass and 12 skip (h5py- and golden-dir-gated), plus `--quick-test`.
- **New tests.** All pass on both interpreters.

## Deploy to Midway3

The Windows checkout has CRLF `.py` files (git `autocrlf`), which is the deploy convention. `jobs/jobs_equil_v2_template.sbatch` is LF. Check with `file *.py jobs/*.sbatch`, which should say "with CRLF line terminators" only for the `.py` files.

Copy to `/scratch/midway3/ibenderskii/aggregation/AggregationProject/`:

```
remd_multichain.py multichain_state.py multichain_moves.py multichain_kernels.py
multichain_diagnostics.py multichain_checkpoint.py optimize_ladder.py equil_v2_report.py
profile_multichain.py exact_enum_multichain.py
test_equil_v2_defaults.py test_init_states.py test_cluster_moves.py test_observable_stride.py
test_checkpoint_resume.py test_optimize_ladder.py test_exact_enum_multichain.py
EQUILIBRATION_V2.md LOCAL_COORDINATION_SATURATION.md
```

Copy `jobs/jobs_equil_v2_template.sbatch` (LF) to your jobs folder.

Blob hashes (CR-stripped, `git hash-object`, at the branch head) to check the copies:

```
0751e638572f10b34e58c285e1d820b35e0a7583  remd_multichain.py
3dab8767d417b4b51d1f7cee95ec70d9d1340028  multichain_state.py
38684298d1c56d72c13314239abc689104659da8  multichain_moves.py
ed4fe73ebab15ec3c0ab1a237f5282fb1e012b58  multichain_kernels.py
c0f9f7f3737f0357196cd91993c8e626fef995b3  multichain_diagnostics.py
4b3e243e5268383e3005d996f2550ef4cb4df412  multichain_checkpoint.py
e1af349cee140fc744688d5ed505c88c5a6f2300  optimize_ladder.py
a84a1b8ab505d662c912ed95ec42b2b2f2e9da36  equil_v2_report.py
947bd3c041bcbeeb51118f5554ac06ce88a10f62  profile_multichain.py
65cdba8276380d772a837ae05526ad90fe4cc156  exact_enum_multichain.py
8ec4bf1d1900024b11b97f7f535d25e2f15062b3  test_equil_v2_defaults.py
c6a08148f759e47e0d20dd77110c626629d13a79  test_init_states.py
6ccf14f159f36e14b8431650574a68a22dfcf9c9  test_cluster_moves.py
9db52670446fdcf1c08dab805905888dc488b6c8  test_observable_stride.py
a56cd14897b8847e0f5e979eb686e7fb3b3b8b7e  test_checkpoint_resume.py
1cb49ff22aa264d8ebd16e3f3c1f6385bc5d08dd  test_optimize_ladder.py
ccb155086032052350ba92178921d8fddc0cf483  test_exact_enum_multichain.py
```

Unchanged files that must stay at their deployed blobs:

```
b59fcb2b3c7c8f924a686dd69488eed18d10e567  multichain_observables.py
87cdb87665beda381313ca94522258e2b5543ad0  multichain_contacts.py
241f1b1bd2b19fa544d81b34a9c011ac728f77e4  multichain_config_io.py
9faad3718fe97251cc63af3db4b74d1830206759  remd_uniform_chain_2_new.py
3202699973e53ebc3eeaeae7760c7d399e86e958  isaw_kernels.py
168b33db3b6e1deffd73fd4232601b554a114c58  lattice_bending.py
```

On Midway3:

```bash
source /scratch/midway3/ibenderskii/midway3_common.sh
cd /scratch/midway3/ibenderskii/aggregation/AggregationProject
for f in *.py; do printf '%s  %s\n' "$(tr -d '\r' < "$f" | git hash-object --stdin)" "$f"; done
python -m py_compile remd_multichain.py multichain_*.py optimize_ladder.py equil_v2_report.py \
    profile_multichain.py exact_enum_multichain.py
# In sinteractive. This also fills the numba cache: the first compile under numba 0.56
# takes ~10-20 min, so do it here and not inside 48 parallel workers.
python test_equil_v2_defaults.py       # main digests still match on the cluster
python test_cluster_moves.py           # lockstep + exact stationarity + mobility (~20 min cold)
python test_checkpoint_resume.py       # bit-identical resume
python remd_multichain.py --quick-test
```

## Validation plan and SU estimate

**Goal.** Show that M = 64 and M = 128, for both hs and lcs (N = 96, φ = 0.06), equilibrate: at least 20 total low → high → low round trips per run, and dispersed-start and aggregated-start runs agreeing lane by lane. Everything below uses `jobs/jobs_equil_v2_template.sbatch`:

- 36 h jobs chained with `--dependency=afterany` + `singleton`;
- `--checkpoint-every`, `--max-wall-hours 35` and `--resume` handled by the script;
- `--kernel numba --diagnostics --no-plots`;
- `--rg-scale` read from each fit summary;
- `--cluster-sweeps-per-swap 2`, `--observable-stride 10`, `--burnin-frac 0.6`.

Boxes are L = 47 (M = 64) and L = 59 (M = 128).

**Step 0. Ladders (no SU).** Copy the existing `*_swap_rates.csv` (with their `_run_summary.json`) of the M64 and M128 runs, then:

```
python optimize_ladder.py fss/hs_M64_s*/run_swap_rates.csv  --n-lanes 32 --out-npz ladder_hs_M64.npz
python optimize_ladder.py fss/hs_M128_s*/run_swap_rates.csv --n-lanes 48 --out-npz ladder_hs_M128.npz
(same for local_coordination_saturation)
```

Pass the printed `--temps` line as `TEMPS`. Also note the total length S, and `--target-acceptance 0.3`. Total length grows like √M, so if 48 lanes cannot give a reasonable acceptance at M = 128, the script says how many would. These CSVs are cumulative, burn-in included. After the pilots, re-optimise from the post-burn-in window: `--window early_checkpoint.npz late_checkpoint.npz` (copy the checkpoint aside at the start of the window).

**Step P0. Speed and worker-count scan (≈ 30–60 SU).** Measure s/cycle at M = 128 for hs and lcs, from dispersed and aggregated starts, with W ∈ {4, 8, 16, 24, 48}:

```
python profile_multichain.py --M 128 --N 96 --L 59 --nT 48 --cycles 200 --workers W \
    --model ... --params ... --extra '{"cluster_sweeps_per_swap": 2, "observable_stride": 10}'
```

Build the aggregated starts once with `--make-init agg_M128.npz`, then pass `--init-npz agg_M128.npz`. Pick W\* = the smallest W for which the longest run below finishes in an acceptable number of chained jobs. SU per cycle = W·t(W), which rises with W once the scaling flattens. Run P0 in one 2 h job (or in sinteractive) with `--cpus-per-task` = the largest W.

**P0 go/no-go.** The SU table below assumes hs M128 runs at about 0.29 s/cycle with W = 8, K = 2 and stride 10 on caslake. If P0 measures more than about 0.6 s/cycle there, the laptop speed-up has not carried over. Work from the fallback column instead, then cut `N_CYCLES` or the seeds, or find the remaining hot spot with `profile_multichain.py --cprofile`, before any production.

**Step P1. Pilots (≈ 1,100 SU).** One run for each of the four (M, model) pairs, with `INIT=mixed` and `T_AGG` near the middle of the ladder. Each run is two chained 35 h jobs, so about 4 × 35 h × 8 cores of the first job is charged before the gate below. After job 1, keep a copy of the checkpoint (`cp run_checkpoint.npz run_checkpoint_job1.npz`); later jobs overwrite it. Then read:

- `equil_v2_report.py progress run_checkpoint.npz run_checkpoint_job1.npz` for round trips, coverage and swap rates in the window since that copy;
- the cluster-acceptance row of `run_move_acceptance.csv`;
- `optimize_ladder.py --window run_checkpoint_job1.npz run_checkpoint.npz` for the post-burn-in ladder.

**Gate.** Project the cycles needed for 20 round trips: window cycles × 20 / window round trips. If M = 128 shows no round trips at all, increase `CLUSTER_SWEEPS`, consider a larger `--cluster-max-step`, or add lanes before production.

**Step P2. Production (paired hysteresis test).** Eight runs:

| | hs | lcs |
|---|---|---|
| M = 64 | dispersed, aggregated | dispersed, aggregated |
| M = 128 | dispersed, aggregated | dispersed, aggregated |

Each pair has the same seed, ladder and `N_CYCLES` and differs only in `INIT`. Each run is one chain of 36 h jobs; the template documents the submit loop. When a pair is done, run:

```
python equil_v2_report.py hysteresis disp/run_checkpoint.npz agg/run_checkpoint.npz
```

**Optional strongest test (≈ 0.1–0.3 k SU).** Add a hs M = 64 run with `INIT=aggregated-compact` (melt-density globules) next to the dispersed hs M = 64 run. If it relaxes to the same distributions, the hysteresis result does not depend on how loose the aggregated start is.

**Pass criteria.** Every lane must have:

- |z| ≤ 3 for ⟨f_max⟩ and ⟨m_inter⟩, using ESS-based errors;
- no FROZEN or LOW-ESS flag;
- ≥ 20 round trips in each run.

A frozen aggregated lane (constant f_max) is a failure, not agreement.

**SU estimate.** Assumptions:

- SU = cores × wall hours. Check whether RCC also bills `--mem` beyond the per-core share; the template asks for 32 GB on 8 cores, which is the per-core share.
- W = 8 (the template default).
- Speeds are the projected caslake rates above (hs M128, K = 2, stride 10 at 0.29 s/cycle; lcs = 2.5 × hs). M64 is scaled by 0.31 = 0.71/2.30, your measured 1-worker M64/M128 ratio.
- Late, aggregated cycles cost 1.5×. You measured up to 2.4×, but on `main` part of that was main-process work, which now runs in the workers; the fallback column uses 2.4×.
- lcs is 2.5× hs after the change (measured here); you measured 2.1× before.
- Round-trip rates measured before the change do not transfer, so two cycle counts are shown.

| Run (per run) | s/cycle (W = 8, projected) | cycles for 20 RT: optimistic / pessimistic | SU: optimistic / pessimistic | SU fallback* (pessimistic cycles) |
|---|---|---|---|---|
| hs M64 | 0.14 | 100 k / 300 k | 31 / 94 | ≈ 0.6 k |
| lcs M64 | 0.34 | 100 k / 300 k | 76 / 227 | ≈ 1.2 k |
| hs M128 | 0.44 | 200 k / 800 k | 196 / 782 | ≈ 5.2 k |
| lcs M128 | 1.10 | 200 k / 800 k | 489 / 1,956 | ≈ 10.7 k |

\* *Fallback* is the case where the laptop speed-up does not carry over to caslake. It uses your measured rates: the 1.2 s/cycle multi-worker floor at M128 (0.37 s at M64), × 2.4 for late cycles, × 2.1 for lcs.

**Totals.**

- **Production.** The eight production runs (four paired) total about 1.6 k SU (optimistic) to 6.1 k SU (pessimistic).
- **With P0 and P1.** P0 is about 0.05 k SU and P1 about 1.1 k SU, giving about 2.8–7.3 k SU. A second seed for every pair adds 1.6–6.1 k SU, for about 4.4–13.4 k SU overall. All of this is well inside 50 k SU / 6 months.
- **Fallback.** Production alone comes to about 35 k SU, and a second seed would exceed the budget. This is why P0 is a go/no-go gate.

**Wall time.** The binding constraint is wall time, not SU. The pessimistic lcs M128 run is about 245 h at W = 8: 7 chained 35 h jobs, about 10 days plus queue waits. More workers shorten it. How much, and at what SU premium, is unknown until P0 measures the scaling beyond 8 workers.

**Memory and disk.** M = 128, 48 lanes, stride 10, 800 k cycles is 80 k records:

| Item | Size |
|---|---|
| Steady RAM | ≈ 7 GB |
| Peak RAM, output phase | ≈ 12 GB |
| Each checkpoint | ≈ 5 GB |

A resumed job frees the loaded checkpoint once its lanes are rebuilt, so the template's `--mem=32G` has a margin. Raise `--mem` together with `--cpus-per-task` if P0 favours more workers. A run needs up to twice the checkpoint size on /scratch while a checkpoint is being written, about 75 GB for all eight runs plus the kept `_job1` copies; check the quota. `CKPT_EVERY=5000` writes a checkpoint every ~0.5–1.5 h, and each write takes tens of seconds.
