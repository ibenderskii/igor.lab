#!/usr/bin/env python3
"""Equilibration v2, Change 5: aggregated / mixed initial states.

1. Attach-growth aggregates (--init-state aggregated) are valid one-cluster
   states with canonical coordinates, reproducible per seed and independent
   across seeds (lanes), including production shapes.
2. Compact serpentine aggregates (--init-state aggregated-compact) are valid,
   deterministic, and refused when they would not fit or would touch their own
   periodic image.
3. --init-state mixed assigns lanes by temperature; bad thresholds are refused.
4. Dispersed lanes of a mixed run are exactly the classic dispersed states, and
   runs from aggregated starts are identical across kernels and worker counts.
5. CLI provenance appears only when a v2 flag is on.
6. Hysteresis smoke test: on a small fast-mixing system, dispersed and
   aggregated starts converge to the same late <f_max>.

Run:  python test_init_states.py      (or: python -m pytest -q test_init_states.py)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import multichain_observables as obs  # noqa: E402
import multichain_state as mcs  # noqa: E402
import remd_multichain as rm  # noqa: E402

HS = [558.879803466925, 2.0099937029926584]


def _assert_one_cluster(state, L):
    mcs.validate_state(state, check_contacts=True)
    assert obs.cluster_summary(state, 1)["n_clusters"] == 1
    b0 = state.coords_unwrapped[:, 0]
    assert (b0 >= 0).all() and (b0 < L).all()


def test_attach_growth_valid_and_seeded():
    for (M, N, L) in ((1, 5, 4), (3, 4, 6), (6, 8, 10), (16, 96, 29), (32, 96, 37),
                      (64, 96, 47)):
        s = mcs.initialize_aggregated_state(M, N, L, seed=11, track_degrees=True)
        _assert_one_cluster(s, L)
        same = mcs.initialize_aggregated_state(M, N, L, seed=11, track_degrees=True)
        assert np.array_equal(s.coords_unwrapped, same.coords_unwrapped)
        if M > 1:
            other = mcs.initialize_aggregated_state(M, N, L, seed=12)
            assert not np.array_equal(s.coords_unwrapped, other.coords_unwrapped)
            assert s.counts.inter >= M - 1  # every attached chain touches the cluster


def test_compact_valid_and_deterministic():
    assert mcs.compact_block_dims(96, 59) == (4, 5, 5)
    assert mcs.compact_block_dims(60, 59) == (4, 4, 4)
    for (a, b, c) in ((1, 1, 3), (2, 3, 4), (4, 5, 5)):
        p = mcs.serpentine_path(a, b, c)
        assert len({tuple(x) for x in p.tolist()}) == a * b * c
        assert (np.abs(np.diff(p, axis=0)).sum(axis=1) == 1).all()
    for (M, N, L) in ((3, 4, 6), (6, 8, 10), (16, 96, 29), (64, 96, 47), (128, 96, 59)):
        s = mcs.initialize_compact_aggregated_state(M, N, L, track_degrees=True)
        _assert_one_cluster(s, L)
        again = mcs.initialize_compact_aggregated_state(M, N, L)
        assert np.array_equal(s.coords_unwrapped, again.coords_unwrapped)


def test_attach_growth_gives_up_instead_of_hanging():
    # every 27-bead walk overlaps its own image in a 3-box: must raise, not loop forever
    for build in (lambda: mcs.initialize_aggregated_state(1, 27, 3, seed=0,
                                                          max_attempts_per_chain=50),
                  lambda: mcs.initialize_clustered_state(1, 27, 3, 0, [1],
                                                         max_attempts_per_chain=50)):
        try:
            build()
        except mcs.PlacementError:
            continue
        raise AssertionError("impossible aggregated placement did not raise")


def test_compact_refusals():
    for (M, N, L) in ((5, 8, 5), (40, 8, 6)):  # touches its image / too many blocks
        try:
            mcs.initialize_compact_aggregated_state(M, N, L)
        except mcs.PlacementError:
            continue
        raise AssertionError(f"compact aggregate accepted for M={M} N={N} L={L}")


def test_mixed_lane_assignment_and_refusals():
    Ts = [280.0, 300.0, 320.0, 340.0]
    assert rm._lane_init_kinds(Ts, "mixed", 310.0) == [
        "dispersed", "dispersed", "aggregated", "aggregated"]
    assert rm._lane_init_kinds(Ts, "mixed", 280.0) == ["aggregated"] * 4
    assert rm._lane_init_kinds(Ts, "dispersed") == ["dispersed"] * 4
    for bad in (dict(init_state="mixed"), dict(init_state="mixed", init_aggregated_above=400.0),
                dict(init_state="aggregated", init_aggregated_above=300.0),
                dict(init_state="bogus")):
        try:
            rm._lane_init_kinds(Ts, bad["init_state"], bad.get("init_aggregated_above"))
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")


def test_mixed_replicas_reuse_classic_dispersed_states():
    Ts = np.array([290.0, 320.0, 350.0])
    classic = rm._build_independent_replicas(Ts, 4, 10, 9, 77, 1)
    mixed = rm._build_independent_replicas(Ts, 4, 10, 9, 77, 1, init_state="mixed",
                                           init_aggregated_above=320.0)
    assert [r.init_kind for r in mixed] == ["dispersed", "aggregated", "aggregated"]
    assert np.array_equal(classic[0].state.coords_unwrapped, mixed[0].state.coords_unwrapped)
    assert [r.init_seed for r in mixed] == [r.init_seed for r in classic]
    compact = rm._build_independent_replicas(Ts, 4, 10, 9, 77, 1,
                                             init_state="aggregated-compact")
    assert [r.init_seed for r in compact] == [-1, -1, -1]
    assert all(r.init_largest_cluster_size == 4 for r in compact)


def _short(**extra):
    kw = dict(n_chains=4, chain_length=10, box_size=9, Ts=np.array([290.0, 330.0, 370.0]),
              local_sweeps_per_swap=1, translation_sweeps_per_swap=1, n_cycles=6,
              model_name="hs", params=HS, Tref=320.0, Tscale=80.0, kappa_bend=0.3,
              seed=5, verbose=False, init_state="aggregated")
    kw.update(extra)
    reps, sp, sa, wh = rm.run_remd_multichain(**kw)
    return ([(r.u_traj, r.m_intra_traj, r.m_inter_traj, r.lcs_traj,
              r.state.coords_unwrapped.tolist(), r.move_counters.tolist()) for r in reps],
            sp.tolist(), sa.tolist(), wh.tolist())


def test_aggregated_runs_identical_across_kernels_and_workers():
    import multichain_kernels as mk
    ref = _short(kernel="python")
    if mk.NUMBA_AVAILABLE:
        assert _short(kernel="numba") == ref
    assert _short(kernel="python", n_workers=2) == ref  # parallel initialization path


def _cli(tmp, name, *extra):
    prefix = os.path.join(tmp, name)
    cmd = [sys.executable, os.path.join(HERE, "remd_multichain.py"), "--n-chains", "3",
           "--N", "8", "--box-size", "9", "--temps", "290,320,350", "--n-cycles", "6",
           "--model", "hs", "--params", "558.879803466925,2.0099937029926584",
           "--Tref", "320", "--Tscale", "80", "--seed", "3", "--no-plots",
           "--kernel", "python", "--out-prefix", prefix] + list(extra)
    subprocess.run(cmd, check=True, capture_output=True, text=True, cwd=HERE)
    with open(prefix + "_run_summary.json") as fh:
        summary = json.load(fh)
    with np.load(prefix + "_distributions.npz") as z:
        keys = set(z.files)
        kinds = z["lane_init_kinds"].tolist() if "lane_init_kinds" in z.files else None
    return summary, keys, kinds


def test_cli_provenance_only_when_flag_on():
    with tempfile.TemporaryDirectory() as tmp:
        s0, k0, _ = _cli(tmp, "plain")
        s1, k1, _ = _cli(tmp, "explicit", "--init-state", "dispersed")
        s2, k2, kinds = _cli(tmp, "mixed", "--init-state", "mixed",
                             "--init-aggregated-above", "320")
    assert "equilibration_v2" not in s0 and "equilibration_v2" not in s1
    assert "init_kind" not in s0["initial_states"][0] and k0 == k1
    assert s2["equilibration_v2"]["lane_init_kinds"] == ["dispersed", "aggregated", "aggregated"]
    assert [e["init_kind"] for e in s2["initial_states"]] == ["dispersed", "aggregated",
                                                              "aggregated"]
    assert kinds == ["dispersed", "aggregated", "aggregated"] and k2 - k0 == {"lane_init_kinds"}


def _late_fmax(init_state, n_cycles=2400):
    import multichain_kernels as mk
    reps, _, _, _ = rm.run_remd_multichain(
        n_chains=5, chain_length=6, box_size=7, Ts=np.array([300.0, 330.0, 360.0]),
        local_sweeps_per_swap=2, translation_sweeps_per_swap=2, n_cycles=n_cycles,
        model_name="hs", params=HS, Tref=320.0, Tscale=80.0, seed=21, verbose=False,
        init_state=init_state, kernel="numba" if mk.NUMBA_AVAILABLE else "python")
    return np.array([np.mean(r.lcf_traj[n_cycles // 2:]) for r in reps])


def test_hysteresis_smoke():
    dispersed = _late_fmax("dispersed")
    aggregated = _late_fmax("aggregated")
    assert np.all(np.abs(dispersed - aggregated) < 0.1), (dispersed, aggregated)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"ok  {fn.__name__}", flush=True)
    print(f"{len(fns)} tests passed")
