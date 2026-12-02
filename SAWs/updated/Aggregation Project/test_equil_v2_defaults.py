#!/usr/bin/env python3
"""Equilibration v2: with no new flags the sampler is unchanged.

The digests below were recorded from ``main`` (commit 982ec8c) BEFORE any
equilibration-v2 change, with this file's ``_digest`` function.  They hash only
integer data -- coordinates, cached counts, bend counts, per-chain intrachain
counts, move counters, swap counters, walker history and the integer
trajectories (m_intra, m_inter, n_clusters, largest cluster size, n_bend,
degree histogram) -- so they are portable across platforms and numpy versions
(float observables can differ in the last bit between numpy builds; their
bit-identity is checked by validation/golden_check.sh on one machine).

Run:  python test_equil_v2_defaults.py      (or: python -m pytest -q test_equil_v2_defaults.py)
"""
from __future__ import annotations

import hashlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import remd_multichain as rm  # noqa: E402

LCS = [173.7070586551577, -0.7663649589655334, 2.018635667565305, 1.8024265951628209]
HS = [558.879803466925, 2.0099937029926584]

# name -> (run kwargs, unused); digests recorded on main 982ec8c in EXPECTED
CASES = {
    "hs": (dict(model_name="hs", params=HS, kappa_bend=0.0), None),
    "hs_bend": (dict(model_name="hs", params=HS, kappa_bend=0.5), None),
    "lcs_bend": (dict(model_name="local_coordination_saturation", params=LCS,
                      kappa_bend=0.3), None),
    "sat_global": (dict(model_name="saturating_cooperative_contact",
                        params=[200.0, 0.0, 1.0, 1.5], kappa_bend=0.0), None),
}
EXPECTED = {
    "hs": "1762c8c85f2ab71c41248e2142526b595730a1e2474d44906ca8d33364353912",
    "hs_bend": "1d84a05d83423061ff3b9e949a8c9dddde4713ab6908f389ff90e3854745d0eb",
    "lcs_bend": "8206297599b831fbd0d2745258a47079bdd0392b613ca582062fbbe3460a33c0",
    "sat_global": "51a2bfdaf4279d32732aa9e0d10abffde528f95a4c67f1115bff6f0794b2d3d4",
}


def _run(kw, kernel="python", n_workers=1, **extra):
    common = dict(n_chains=4, chain_length=10, box_size=9,
                  Ts=np.array([285.0, 310.0, 335.0, 360.0]),
                  local_sweeps_per_swap=1, translation_sweeps_per_swap=1,
                  reptation_sweeps_per_swap=1, rotation_sweeps_per_swap=1,
                  n_cycles=14, Tref=320.0, Tscale=80.0, seed=2026, verbose=False,
                  burnin_frac=0.5, kernel=kernel, n_workers=n_workers)
    common.update(kw)
    common.update(extra)
    return rm.run_remd_multichain(**common)


def _digest(result) -> str:
    reps, sp, sa, wh = result
    h = hashlib.sha256()

    def put(a):
        a = np.ascontiguousarray(np.asarray(a, dtype=np.int64))
        h.update(str(a.shape).encode())
        h.update(a.tobytes())

    for r in reps:
        s = r.state
        put(s.coords_unwrapped)
        put(s.counts.as_tuple())
        put([s.n_bend])
        put(s.intra_contacts_by_chain)
        put(r.move_counters)
        for name in ("m_intra_traj", "m_inter_traj", "n_clusters_traj", "lcs_traj",
                     "n_bend_traj"):
            put(getattr(r, name))
        put(np.asarray(r.degree_hist_traj, dtype=np.int64).reshape(-1, 7))
        put(r.coord_joint)
        put(r.coord_k_intra_by_position)
        put(r.coord_k_inter_by_position)
        put([r.coord_n_post, r.coord_start_cycle])
    put(sp)
    put(sa)
    put(wh)
    return h.hexdigest()


def test_default_runs_match_main_digest():
    for name, (kw, _) in CASES.items():
        got = _digest(_run(kw))
        assert got == EXPECTED[name], f"{name}: digest {got} != main {EXPECTED[name]}"


def test_numba_and_workers_match_main_digest():
    import multichain_kernels as mk
    for name in ("hs_bend", "lcs_bend"):
        kw = CASES[name][0]
        if mk.NUMBA_AVAILABLE:
            assert _digest(_run(kw, kernel="numba")) == EXPECTED[name], name
        assert _digest(_run(kw, n_workers=2)) == EXPECTED[name], name


def _record() -> None:  # pragma: no cover - used once, on main
    for name, (kw, _) in CASES.items():
        print(f'    "{name}": "{_digest(_run(kw))}",')


if __name__ == "__main__":
    if "--record" in sys.argv:
        _record()
        sys.exit(0)
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"{len(fns)} tests passed")
