#!/usr/bin/env python3
"""Equilibration v2, Change 1: rigid cluster translation.

(a) Detailed balance and stationarity
    - the displacement index map is a bijection onto the 6 unit vectors (D=1)
      or [-D, D]^3 minus 0, and index i / n_d-1-i are opposite vectors;
    - Python labels == compiled labels == an independent component oracle
      (threshold 1, canonical numbering), also across the periodic boundary;
    - direct symmetry: on states with multi-chain clusters next to other
      chains, every accepted (r, d) transition x -> y has the same multiplicity
      as y -> x, preserves the partition, every cache and the reduced potential;
    - cluster-only uniformity: with only cluster moves, the relative position
      of two clusters is uniform over the independently computed admissible
      set (D = 1 and D = 2);
    - exact stationarity: for (M, N, L) = (3, 3, 4) and (2, 4, 4) the sampled
      P(m_intra), P(m_inter), P(n_clusters), P(n_bend) match exact enumeration
      (exact_enum_multichain) for hs, hs + bending and local coordination
      saturation, with heavy cluster moves, and for a K = 0 control.
(b) Python == numba lockstep with the move on (hs, hs+bend, lcs, lcs+bend,
    hs_quadratic; D = 1, 2; dispersed, clustered, attach-growth, compact, tight
    boxes, M = 1), counter-shape refusal, run-level python == numba == 2
    workers, and the --kernel auto fallback when the compiled block fails.
(c) K = 0 is the historical sampler: explicit 0 == omitted, (6, 4) counters,
    identical CLI outputs; K > 0 output additions are present.
(d) Cluster mobility: chain centre-of-mass MSD relative to the system centre of
    mass grows with cluster moves from a state with several clusters.

Run:  python test_cluster_moves.py      (or: python -m pytest -q test_cluster_moves.py)
"""
from __future__ import annotations

import collections
import csv
import json
import os
import random
import subprocess
import sys
import tempfile
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exact_enum_multichain as ee  # noqa: E402
import multichain_contacts as mcc  # noqa: E402
import multichain_kernels as mk  # noqa: E402
import multichain_moves as mvs  # noqa: E402
import multichain_state as mcs  # noqa: E402
import remd_multichain as rm  # noqa: E402

HS = [558.879803466925, 2.0099937029926584]
LCS = [173.7070586551577, -0.7663649589655334, 2.018635667565305, 1.8024265951628209]
HSQ = [538.88498, 1.960151, 0.290520]
# Strong attraction (b(365 K) ~ -1.5): aggregates persist (mobility test).
HS_STRONG = [100.0, 1.8]
TREF, TSCALE = 320.0, 80.0
NUMBA = bool(mk.NUMBA_AVAILABLE)
KERNEL = "numba" if NUMBA else "python"
LOCAL = "local_coordination_saturation"


def _kw(model, params, M, N, kb, K, D=1, local=1, chain=1):
    return dict(model_name=model, params=params, Tref=TREF, Tscale=TSCALE,
                lambda_intra=1.0, lambda_inter=1.0, n_local=local * M * N,
                n_translation=chain * M, n_reptation=chain * M, n_rotation=chain * M,
                kappa_bend=kb, n_cluster_sweeps=K, cluster_max_step=D)


def _oracle_partition(state):
    """Components of chains linked by >= 1 interchain contact (independent code)."""
    M = state.n_chains
    adj = collections.defaultdict(set)
    for (a, b), cnt in mcc.interchain_pair_counts(state).items():
        if cnt >= 1:
            adj[a].add(b)
            adj[b].add(a)
    seen, parts = set(), set()
    for c in range(M):
        if c in seen:
            continue
        stack, comp = [c], set()
        while stack:
            x = stack.pop()
            if x not in comp:
                comp.add(x)
                stack.extend(adj[x] - comp)
        seen |= comp
        parts.add(frozenset(comp))
    return frozenset(parts)


def _partition(labels):
    groups = collections.defaultdict(set)
    for c, lab in enumerate(labels):
        groups[int(lab)].add(c)
    return frozenset(frozenset(g) for g in groups.values())


def _states(track=False):
    """A spread of states: dispersed, clustered, attach-growth, compact, tight boxes."""
    yield "dispersed", mcs.initialize_dispersed_state(6, 8, 9, seed=3, track_degrees=track)
    yield "clustered", mcs.initialize_clustered_state(8, 10, 12, 5, [3, 2], track_degrees=track)
    yield "attach", mcs.initialize_aggregated_state(5, 6, 8, seed=4, track_degrees=track)
    yield "compact", mcs.initialize_compact_aggregated_state(4, 6, 9, track_degrees=track)
    yield "tight", mcs.initialize_dispersed_state(3, 6, 4, seed=8, track_degrees=track)
    yield "tight5", mcs.initialize_dispersed_state(5, 3, 5, seed=9, track_degrees=track)
    yield "single", mcs.initialize_dispersed_state(1, 8, 6, seed=2, track_degrees=track)


# --------------------------------------------------------------------- (a)

def test_displacement_bijection_and_negation():
    assert [mvs.cluster_displacement(i, 1) for i in range(6)] == list(mcs.NN6)
    for D in (2, 3):
        n_d = mvs.n_cluster_displacements(D)
        assert n_d == (2 * D + 1) ** 3 - 1
        vecs = [mvs.cluster_displacement(i, D) for i in range(n_d)]
        cube = {(x, y, z) for x in range(-D, D + 1) for y in range(-D, D + 1)
                for z in range(-D, D + 1)} - {(0, 0, 0)}
        assert set(vecs) == cube and len(vecs) == n_d
        for i, v in enumerate(vecs):
            assert vecs[n_d - 1 - i] == (-v[0], -v[1], -v[2])
    for i in range(0, 6, 2):
        a, b = mcs.NN6[i], mcs.NN6[i + 1]
        assert b == (-a[0], -a[1], -a[2])
    for bad, L in ((0, 9), (5, 9), (2, 4), (1.5, 9)):
        try:
            mvs.validate_cluster_max_step(bad, L)
        except ValueError:
            continue
        raise AssertionError(f"accepted D={bad} at L={L}")


def test_partition_parity_python_numba_oracle():
    rng = random.Random(7)
    for name, state in _states():
        st = state.copy()
        for k in range(4):
            if k:
                kw = _kw("hs", HS, st.n_chains, st.chain_length, 0.0, 1, 1)
                rm.mc_sweep(st, mvs.new_move_counters(cluster=True), 350.0,
                            rng=random.Random(rng.randrange(10 ** 6)), kernel="python", **kw)
            labels, members = mvs.chain_cluster_labels(st)
            # canonical numbering: first appearance order of chains 0..M-1
            first = []
            for lab in labels.tolist():
                if lab not in first:
                    first.append(lab)
            assert first == list(range(len(members))), (name, labels)
            assert all(sorted(m) == m for m in members)
            assert sum(len(m) for m in members) == st.n_chains
            assert _partition(labels) == _oracle_partition(st), name
            if NUMBA:
                assert np.array_equal(mk.chain_cluster_labels(st), labels), name


def _transitions(state, D):
    labels, members = mvs.chain_cluster_labels(state)
    n_d = mvs.n_cluster_displacements(D)
    counts, ys = collections.Counter(), {}
    for r in range(len(members)):
        for i in range(n_d):
            d = mvs.cluster_displacement(i, D)
            valid, accepted = mvs.cluster_trial(state, labels, members[r], r, d)
            assert valid or not accepted
            if accepted:
                y = state.copy()
                mvs.apply_cluster_translation(y, members[r], d)
                key = y.coords_unwrapped.tobytes()
                counts[key] += 1
                ys[key] = y
    return labels, counts, ys


def test_direct_symmetry_of_transitions():
    for track, model, params in ((False, "hs", HS), (True, LOCAL, LCS)):
        u = (lambda s: rm.reduced_potential_state(s, 345.0, model, params, TREF, TSCALE,
                                                  1.0, 1.0, 0.4))
        for D in (1, 2):
            x = mcs.initialize_clustered_state(8, 6, 11, 13, [3, 2], track_degrees=track)
            labels, fwd, ys = _transitions(x, D)
            assert len(set(labels.tolist())) >= 2 and len(ys) > 10
            ux = u(x)
            for key in sorted(ys)[:: max(1, len(ys) // 25)]:  # ~25 targets, reverse-checked
                y = ys[key]
                mcs.validate_state(y, check_contacts=True)
                assert y.counts.as_tuple() == x.counts.as_tuple() and y.n_bend == x.n_bend
                assert np.array_equal(y.intra_contacts_by_chain, x.intra_contacts_by_chain)
                if track:
                    assert np.array_equal(y.degrees, x.degrees)
                    assert np.array_equal(y.degree_joint, x.degree_joint)
                assert u(y) == ux
                b0 = y.coords_unwrapped[:, 0]
                assert (b0 >= 0).all() and (b0 < y.box_size).all()
                labels_y, back, _ = _transitions(y, D)
                assert np.array_equal(labels_y, labels)              # same partition, n_c
                assert back[x.coords_unwrapped.tobytes()] == fwd[key]  # P(x->y) == P(y->x)


def _admissible_offsets(state, members):
    """Offsets of cluster 1 relative to cluster 0 that keep both separate (independent)."""
    L = state.box_size
    part = _oracle_partition(state)
    ok = set()
    for dx in range(L):
        for dy in range(L):
            for dz in range(L):
                c = state.coords_unwrapped.copy()
                c[members[1]] += np.array([dx, dy, dz])
                try:
                    s = mcs.make_state(c, L)
                except mcs.MultiChainStateError:
                    continue
                if _oracle_partition(s) == part:
                    ok.add((dx, dy, dz))
    return ok


def _offset(state, members, ref):
    L = state.box_size
    d = (state.coords_unwrapped[members[1][0], 0] - state.coords_unwrapped[members[0][0], 0]
         - ref) % L
    return tuple(int(v) for v in d)


def test_cluster_only_moves_sample_uniformly():
    for D in (1, 2):
        x = mcs.initialize_clustered_state(3, 3, 5, 3 + D, [2])
        labels, members = mvs.chain_cluster_labels(x)
        assert [len(m) for m in members] == [2, 1]
        ref = (x.coords_unwrapped[members[1][0], 0] - x.coords_unwrapped[members[0][0], 0])
        allowed = _admissible_offsets(x, members)
        kw = dict(model_name="hs", params=HS, Tref=TREF, Tscale=TSCALE, lambda_intra=1.0,
                  lambda_inter=1.0, n_local=0, n_translation=0, n_reptation=0, n_rotation=0,
                  n_cluster_sweeps=6, cluster_max_step=D)
        st, ctr = x.copy(), mvs.new_move_counters(cluster=True)
        rng = random.Random(D)
        n_rec = 20000 if NUMBA else 4000
        hits = collections.Counter()
        for i in range(n_rec * 3):
            rm.mc_sweep(st, ctr, 330.0, rng=rng, kernel=KERNEL, **kw)
            if i % 3 == 0:
                off = _offset(st, members, ref)
                assert off in allowed, off
                hits[off] += 1
        obs_ = np.array([hits[o] for o in sorted(allowed)], dtype=float)
        expected = obs_.sum() / len(allowed)
        chi2_per_dof = float(((obs_ - expected) ** 2 / expected).sum()) / (len(allowed) - 1)
        assert chi2_per_dof < 1.6, (D, chi2_per_dof, len(allowed))
        assert len(hits) == len(allowed)  # every admissible relative position visited


EXACT_CASES = [
    # (M, N, L, model, params, kb, T, K)
    (3, 3, 4, "hs", HS, 0.0, 340.0, 0),      # control: historical sampler
    (3, 3, 4, "hs", HS, 0.0, 340.0, 12),
    (3, 3, 4, "hs", HS, 0.6, 360.0, 12),
    (2, 4, 4, "hs", HS, 0.3, 340.0, 12),
    (2, 4, 4, LOCAL, LCS, 0.2, 350.0, 12),
]


def _exact_run(M, N, L, model, params, kb, T, K, n_rec, seed=11):
    track = rm._tracks_degrees(model, None)
    classes = ee.enumerate_classes(M, N, L)
    keys, p = ee.exact_weights(classes, lambda c: rm.reduced_potential_state(
        mcs.make_state(c, L, track_degrees=track), T, model, params, TREF, TSCALE, 1.0, 1.0, kb))
    st = mcs.initialize_dispersed_state(M, N, L, seed=seed, track_degrees=track)
    ctr = mvs.new_move_counters(cluster=K > 0)
    kw = _kw(model, params, M, N, kb, K, 1, local=2, chain=2)
    rng = random.Random(seed)
    for _ in range(300):
        rm.mc_sweep(st, ctr, T, rng=rng, kernel=KERNEL, **kw)
    rec = np.empty((n_rec, 4), dtype=np.int64)
    for i in range(n_rec):
        rm.mc_sweep(st, ctr, T, rng=rng, kernel=KERNEL, **kw)
        lab = mk.chain_cluster_labels(st) if NUMBA else mvs.chain_cluster_labels(st)[0]
        rec[i] = (st.counts.intra, st.counts.inter, st.n_bend, int(lab.max()) + 1)
    mcs.validate_state(st, check_contacts=True)
    z = {f: ee.zscore_vs_exact(rec[:, j], ee.marginal(keys, p, f))
         for j, f in enumerate(("m_intra", "m_inter", "n_bend", "n_clusters"))}
    return z, ctr


def test_exact_stationarity_with_heavy_cluster_moves():
    n_rec = 40000 if NUMBA else 6000
    for case in EXACT_CASES:
        z, ctr = _exact_run(*case, n_rec=n_rec)
        print(f"  exact {case[:3]} {case[3]:<31s} kb={case[5]} T={case[6]} K={case[7]}: "
              f"max z = {max(z.values()):.2f}"
              + (f", cluster accepted {int(ctr[6, 3])}/{int(ctr[6, 0])}" if case[7] else ""))
        assert max(z.values()) < 5.0, (case[:8], z)
        if case[7]:
            assert ctr[6, 3] > n_rec  # the cluster move really dominated the dynamics


# --------------------------------------------------------------------- (b)

LOCKSTEP_CONFIGS = [("hs", HS, 0.0), ("hs", HS, 0.5), (LOCAL, LCS, 0.0), (LOCAL, LCS, 0.4),
                    ("hs_quadratic", HSQ, 0.3)]


def _lockstep(state, model, params, kb, K, D, T=345.0, sweeps=3, seed=1):
    M, N = state.n_chains, state.chain_length
    kw = _kw(model, params, M, N, kb, K, D)
    sa, sb = state.copy(), state.copy()
    ca, cb = mvs.new_move_counters(cluster=True), mvs.new_move_counters(cluster=True)
    for k in range(sweeps):
        ra, rb = random.Random(seed + k), random.Random(seed + k)
        rm.mc_sweep(sa, ca, T, rng=ra, kernel="python", debug_contacts=True, **kw)
        rm.mc_sweep(sb, cb, T, rng=rb, kernel="numba", **kw)
        assert mk.snapshot(sa, ca) == mk.snapshot(sb, cb), (model, kb, D, k)
        assert ra.getstate() == rb.getstate(), (model, kb, D, k)
    return ca


def test_lockstep_python_numba_with_cluster_moves():
    if not NUMBA:
        print("  skipped (numba unavailable)")
        return
    for model, params, kb in LOCKSTEP_CONFIGS:
        track = rm._tracks_degrees(model, None)
        for name, state in _states(track):
            for D in (1, 2):
                if D > (state.box_size - 1) // 2:
                    continue
                ca = _lockstep(state, model, params, kb, 3, D)
                if name == "single":
                    assert ca[6, 0] == 0  # one chain = one cluster: the block draws nothing
                if name == "clustered" and model == "hs":
                    assert ca[6, 3] > 0 and ca[6, 1] > ca[6, 3]  # accepts and merge rejections


def test_lockstep_exercises_both_rejection_passes():
    """Dense box, D = 2: overlap (pass 1) AND merge (pass 2) rejections both occur."""
    if not NUMBA:
        print("  skipped (numba unavailable)")
        return
    state = mcs.initialize_clustered_state(12, 6, 9, 31, [3, 3, 2])
    assert len(mvs.chain_cluster_labels(state)[1]) == 7
    ca = _lockstep(state, "hs", HS, 0.2, 6, 2, sweeps=6)
    assert ca[6, 0] > ca[6, 1] > ca[6, 3] > 0, ca[6]


def test_counter_shape_refused_before_any_move():
    st = mcs.initialize_clustered_state(6, 6, 10, 2, [3])
    for kernel in (("python", "numba") if NUMBA else ("python",)):
        s = st.copy()
        ctr = mvs.new_move_counters()  # 6 rows: wrong when K > 0
        before = s.coords_unwrapped.copy()
        try:
            rm.mc_sweep(s, ctr, 330.0, rng=random.Random(0), kernel=kernel,
                        **_kw("hs", HS, 6, 6, 0.0, 2))
        except ValueError:
            assert np.array_equal(s.coords_unwrapped, before) and not ctr.any()
            continue
        raise AssertionError(f"{kernel}: K>0 with (6, 4) counters accepted")
    try:
        rm.mc_sweep(st.copy(), mvs.new_move_counters(cluster=True), 330.0,
                    rng=random.Random(0), kernel="python",
                    **_kw("hs", HS, 6, 6, 0.0, 2, D=5))  # D > (L-1)//2 = 4
    except ValueError:
        pass
    else:
        raise AssertionError("cluster max step beyond (L-1)//2 accepted")


def _run(**extra):
    kw = dict(n_chains=6, chain_length=8, box_size=11, Ts=np.array([300.0, 335.0, 370.0]),
              local_sweeps_per_swap=1, translation_sweeps_per_swap=1, n_cycles=6,
              model_name=LOCAL, params=LCS, Tref=TREF, Tscale=TSCALE, kappa_bend=0.2,
              seed=17, verbose=False, cluster_sweeps_per_swap=2, cluster_max_step=2,
              init_state="mixed", init_aggregated_above=335.0)
    kw.update(extra)
    reps, sp, sa, wh = rm.run_remd_multichain(**kw)
    return ([(r.u_traj, r.m_intra_traj, r.m_inter_traj, r.lcs_traj, r.n_clusters_traj,
              r.state.coords_unwrapped.tolist(), r.move_counters.tolist()) for r in reps],
            sp.tolist(), sa.tolist(), wh.tolist())


def test_run_level_python_numba_workers_identical():
    ref = _run(kernel="python")
    assert np.array(ref[0][0][6]).shape == (7, 4)
    if NUMBA:
        assert _run(kernel="numba") == ref
        assert rm.LAST_SAMPLER_INFO["kernel"] == "numba"
        sc = rm.LAST_SAMPLER_INFO["selfcheck"]
        assert sc["cluster_sweeps"] == 2 and sc.get("partly_aggregated_identical") is True
        assert _run(kernel="numba", n_workers=2) == ref
    # The move ignores the OBSERVABLE cluster threshold (debug checks every accept).
    _run(kernel="python", debug_contacts=True, cluster_contact_threshold=2)


def test_auto_falls_back_when_compiled_cluster_block_fails():
    if not NUMBA:
        print("  skipped (numba unavailable)")
        return
    saved = mk._cluster_block

    def broken(*args):
        raise RuntimeError("simulated compiled-cluster failure")

    common = dict(model_name="hs", params=HS, Tref=TREF, Tscale=TSCALE, M=4, N=8, L=9,
                  Ts=[300.0, 340.0], lambda_intra=1.0, lambda_inter=1.0, kappa_bend=0.0,
                  cooperativity=None, degree_weights=(1.0, 1.0), cluster_sweeps_per_swap=1)
    try:
        mk._cluster_block = broken
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            kind, info = rm.resolve_sampler_kernel("auto", **common)
        assert kind == "python" and not info["selfcheck"]["ok"]
        try:
            rm.resolve_sampler_kernel("numba", **common)
        except RuntimeError:
            pass
        else:
            raise AssertionError("--kernel numba accepted a failing cluster block")
    finally:
        mk._cluster_block = saved
    kind, info = rm.resolve_sampler_kernel("auto", **common)
    assert kind == "numba" and info["selfcheck"]["ok"]


# --------------------------------------------------------------------- (c)

def test_k0_explicit_equals_omitted_and_accepts_7_rows():
    st = mcs.initialize_clustered_state(6, 6, 10, 2, [3])
    base = _kw("hs", HS, 6, 6, 0.4, 0)
    omitted = {k: v for k, v in base.items() if k not in ("n_cluster_sweeps", "cluster_max_step")}
    for kernel in (("python", "numba") if NUMBA else ("python",)):
        a, b, c = st.copy(), st.copy(), st.copy()
        ca, cb = mvs.new_move_counters(), mvs.new_move_counters()
        cc = mvs.new_move_counters(cluster=True)
        ra, rb, rc = random.Random(5), random.Random(5), random.Random(5)
        rm.mc_sweep(a, ca, 330.0, rng=ra, kernel=kernel, **omitted)
        rm.mc_sweep(b, cb, 330.0, rng=rb, kernel=kernel, **base)
        rm.mc_sweep(c, cc, 330.0, rng=rc, kernel=kernel, **base)
        assert ca.shape == (6, 4)
        assert mk.snapshot(a, ca) == mk.snapshot(b, cb) and ra.getstate() == rb.getstate()
        assert np.array_equal(cc[:6], ca) and not cc[6].any() and rc.getstate() == ra.getstate()


def _cli(tmp, name, *extra):
    prefix = os.path.join(tmp, name)
    cmd = [sys.executable, os.path.join(HERE, "remd_multichain.py"), "--n-chains", "4",
           "--N", "8", "--box-size", "9", "--temps", "290,330,370", "--n-cycles", "6",
           "--model", "hs", "--params", ",".join(repr(v) for v in HS), "--Tref", "320",
           "--Tscale", "80", "--seed", "3", "--no-plots", "--kernel", "python",
           "--diagnostics", "--diagnostic-trajectories", "--out-prefix", prefix] + list(extra)
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE)
    return res, prefix


def _volatile_free(path):
    with open(path) as fh:
        d = json.load(fh)
    for k in ("timestamp", "wall_time_seconds", "output_files", "sampler_implementation",
              "git_commit"):
        d.pop(k, None)
    return d


def test_cli_k0_identical_and_k_on_outputs():
    with tempfile.TemporaryDirectory() as tmp:
        r0, p0 = _cli(tmp, "plain")
        r1, p1 = _cli(tmp, "zero", "--cluster-sweeps-per-swap", "0")
        r2, p2 = _cli(tmp, "on", "--cluster-sweeps-per-swap", "2", "--cluster-max-step", "2")
        for r in (r0, r1, r2):
            assert r.returncode == 0, r.stderr[-2000:]
        for suffix in ("_results.csv", "_swap_rates.csv", "_move_acceptance.csv",
                       "_convergence.csv", "_round_trips.csv", "_walker_occupancy.csv"):
            with open(p0 + suffix) as a, open(p1 + suffix) as b:
                assert a.read() == b.read(), suffix
        for suffix in ("_distributions.npz", "_diagnostic_trajectories.npz"):
            with np.load(p0 + suffix) as a, np.load(p1 + suffix) as b:
                assert a.files == b.files and all(np.array_equal(a[k], b[k]) for k in a.files)
        assert _volatile_free(p0 + "_run_summary.json") == _volatile_free(p1 + "_run_summary.json")
        assert _volatile_free(p0 + "_diagnostics.json") == _volatile_free(p1 + "_diagnostics.json")
        # K > 0: additive outputs only.
        with open(p2 + "_move_acceptance.csv") as fh:
            rows = list(csv.DictReader(fh))
        assert sum(r["move_type"] == "cluster_translation" for r in rows) == 3
        s2 = _volatile_free(p2 + "_run_summary.json")
        assert s2["equilibration_v2"]["cluster_sweeps_per_swap"] == 2
        d2 = _volatile_free(p2 + "_diagnostics.json")
        assert "min_cluster_translation_acceptance_rate" in d2["thresholds"]
        assert "cluster_translation_acceptance_rate" in d2["lane_convergence"][0]
        with np.load(p2 + "_distributions.npz") as z:
            assert int(z["cluster_sweeps_per_swap"]) == 2 and int(z["cluster_max_step"]) == 2
        bad = _cli(tmp, "bad", "--cluster-max-step", "2")[0]
        assert bad.returncode != 0 and "--cluster-max-step requires" in bad.stderr
        bad = _cli(tmp, "bad2", "--cluster-sweeps-per-swap", "1", "--cluster-max-step", "5")[0]
        assert bad.returncode != 0 and "cluster max step" in bad.stderr


# --------------------------------------------------------------------- (d)

def _relative_com_msd(K, sweeps=150):
    L = 20
    st = mcs.initialize_clustered_state(10, 8, L, 21, [3, 3])
    ctr = mvs.new_move_counters(cluster=True)
    kw = _kw("hs", HS_STRONG, 10, 8, 0.0, K, 1)
    rng = random.Random(4)
    com = st.coords_unwrapped.mean(axis=1)
    disp = np.zeros_like(com)
    for _ in range(sweeps):
        rm.mc_sweep(st, ctr, 365.0, rng=rng, kernel=KERNEL, **kw)
        new = st.coords_unwrapped.mean(axis=1)
        step = new - com
        step -= L * np.round(step / L)  # canonicalization shifts are box multiples
        assert np.abs(step).max() < L / 2
        disp += step
        com = new
    rel = disp - disp.mean(axis=0)  # remove the system centre-of-mass drift
    return float((rel ** 2).sum(axis=1).mean()), len(mvs.chain_cluster_labels(st)[1])


def test_cluster_moves_increase_relative_mobility():
    msd0, nc0 = _relative_com_msd(0)
    msd4, nc4 = _relative_com_msd(4)
    print(f"  relative chain-COM MSD after 150 sweeps: K=0 {msd0:.1f}, K=4 {msd4:.1f} "
          f"(final n_clusters {nc0}, {nc4})")
    assert msd4 > 2.0 * msd0


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"ok  {fn.__name__}", flush=True)
    print(f"{len(fns)} tests passed")
