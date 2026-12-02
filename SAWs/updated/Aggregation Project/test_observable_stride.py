#!/usr/bin/env python3
"""Equilibration v2, Change 4: --observable-stride and the parallel observables.

1. Stride 1 (explicit or omitted) is the historical recording, at 1 and 2
   workers and with the python and numba kernels.
2. Stride k records exactly the stride-1 observables of cycles 0, k, 2k, ...;
   sampling (states, move counters, swaps, walker history) is unchanged.
3. One burn-in window for every consumer: with k not dividing C*f the
   coordination accumulators, the coop-sum slice, compute_statistics and the
   diagnostics all start at cycle s*k, s = floor(n_records * f), so results.csv
   (S_mean, frac_k*) agrees with the NPZ (coord_S_mean, coord_P_degree).
4. The diagnostic-trajectory walker trace is subsampled at the recorded cycles.
5. CLI: stride keys appear only for k > 1.

Run:  python test_observable_stride.py      (or: python -m pytest -q test_observable_stride.py)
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
import multichain_diagnostics as mcd  # noqa: E402
import multichain_kernels as mk  # noqa: E402
import remd_multichain as rm  # noqa: E402

LCS = [173.7070586551577, -0.7663649589655334, 2.018635667565305, 1.8024265951628209]
NUMBA = bool(mk.NUMBA_AVAILABLE)
TRAJ = ("u_traj", "eeff_traj", "m_intra_traj", "m_inter_traj", "f_inter_traj", "rg_traj",
        "rg2_traj", "std_chain_rg_traj", "lcs_traj", "lcf_traj", "n_clusters_traj",
        "dc_lattice_traj", "dc_over_L_traj", "n_bend_traj", "coop_sum_traj",
        "u_linear_traj", "u_coop_traj")


def _run(n_cycles=20, **extra):
    kw = dict(n_chains=4, chain_length=8, box_size=9, Ts=np.array([290.0, 320.0, 350.0, 380.0]),
              local_sweeps_per_swap=1, translation_sweeps_per_swap=1, n_cycles=n_cycles,
              model_name="local_coordination_saturation", params=LCS, Tref=320.0,
              Tscale=80.0, kappa_bend=0.3, seed=12, verbose=False, burnin_frac=0.5,
              kernel="python")
    kw.update(extra)
    return rm.run_remd_multichain(**kw)


def _sampling(result):
    reps, sp, sa, wh = result
    return ([r.state.coords_unwrapped.tolist() for r in reps],
            [r.move_counters.tolist() for r in reps], sp.tolist(), sa.tolist(), wh.tolist())


def _traj(rep):
    out = {name: list(getattr(rep, name)) for name in TRAJ}
    out["per_chain_rg_traj"] = [a.tolist() for a in rep.per_chain_rg_traj]
    out["degree_hist_traj"] = [a.tolist() for a in rep.degree_hist_traj]
    return out


def test_stride_one_is_historical():
    ref = _run()
    ref_t = [_traj(r) for r in ref[0]]
    variants = [dict(observable_stride=1), dict(n_workers=2)]
    if NUMBA:
        variants += [dict(kernel="numba"), dict(kernel="numba", n_workers=2)]
    for extra in variants:
        got = _run(**extra)
        assert _sampling(got) == _sampling(ref), extra
        assert [_traj(r) for r in got[0]] == ref_t, extra
        for a, b in zip(got[0], ref[0]):
            assert np.array_equal(a.coord_joint, b.coord_joint)
            assert a.coord_n_post == b.coord_n_post and a.coord_start_cycle == b.coord_start_cycle


def test_stride_k_subsamples_the_stride_one_records():
    ref = _run()
    for k in (3, 7):
        for extra in ([{}, dict(n_workers=2)] + ([dict(kernel="numba")] if NUMBA else [])):
            got = _run(observable_stride=k, **extra)
            assert _sampling(got) == _sampling(ref), (k, extra)  # sampling unchanged
            for a, b in zip(got[0], ref[0]):
                ta, tb = _traj(a), _traj(b)
                for name in ta:
                    assert ta[name] == tb[name][::k], (k, name, extra)


def test_one_burnin_window_for_every_consumer():
    C, k, f = 20, 3, 0.5          # 7 records (cycles 0..18), s = 3 -> window from cycle 9
    assert rm.coord_window_start(C, f, 1) == 10 and rm.coord_window_start(C, f, k) == 9
    reps, sp, sa, wh = _run(n_cycles=C, observable_stride=k)
    assert all(r.coord_start_cycle == 9 and r.coord_n_post == 4 for r in reps)
    results = rm.summarize_results(reps, [r.T for r in reps], f, 1.0)
    dist = rm.build_run_distributions(reps, [r.T for r in reps], burnin_frac=f, rg_bins=8,
                                      rg_scale=1.0)
    for i, r in enumerate(results):
        assert np.isclose(r["S_mean"], dist["coord_S_mean"][i], rtol=1e-12, atol=0)
        for deg in range(7):
            assert np.isclose(r[f"frac_k{deg}"], dist["coord_P_degree"][i][deg],
                              rtol=1e-12, atol=1e-15), (i, deg)
    with tempfile.TemporaryDirectory() as tmp:
        path = mcd.save_diagnostic_trajectories_npz(
            reps, wh, [r.T for r in reps], burnin_frac=f, out_prefix=os.path.join(tmp, "d"),
            observable_stride=k)
        with np.load(path) as z:
            assert int(z["burnin_start_cycle"]) == 9 and int(z["observable_stride"]) == k
            assert np.array_equal(z["walker_temp_index_post"], wh[9::k].astype(np.int16))
            assert z["u_post"].shape[1] == z["walker_temp_index_post"].shape[0] == 4


def _cli(tmp, name, *extra):
    prefix = os.path.join(tmp, name)
    cmd = [sys.executable, os.path.join(HERE, "remd_multichain.py"), "--n-chains", "3",
           "--N", "8", "--box-size", "9", "--temps", "290,330,370", "--n-cycles", "9",
           "--model", "hs", "--params", "558.879803466925,2.0099937029926584",
           "--Tref", "320", "--Tscale", "80", "--seed", "4", "--no-plots", "--kernel",
           "python", "--diagnostics", "--diagnostic-trajectories", "--out-prefix",
           prefix] + list(extra)
    subprocess.run(cmd, check=True, capture_output=True, text=True, cwd=HERE)
    with open(prefix + "_diagnostics.json") as fh:
        diag = json.load(fh)
    with open(prefix + "_run_summary.json") as fh:
        summ = json.load(fh)
    with np.load(prefix + "_distributions.npz") as z:
        keys = set(z.files)
    return diag, summ, keys


def test_cli_stride_keys_only_when_on():
    with tempfile.TemporaryDirectory() as tmp:
        d0, s0, k0 = _cli(tmp, "a")
        d1, s1, k1 = _cli(tmp, "b", "--observable-stride", "1")
        d3, s3, k3 = _cli(tmp, "c", "--observable-stride", "3")
    assert "sample_spacing_cycles" not in d0 and "sample_spacing_cycles" not in d1
    assert "equilibration_v2" not in s1 and k0 == k1
    assert d3["sample_spacing_cycles"] == 3 and s3["equilibration_v2"]["observable_stride"] == 3
    assert k3 - k0 == {"observable_stride", "coord_post_burnin_start_record"}


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"ok  {fn.__name__}", flush=True)
    print(f"{len(fns)} tests passed")
