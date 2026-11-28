#!/usr/bin/env python3
"""Long-chain occupancy grid of the single-chain Numba kernel (side LB = pow2 >= N + 2).

Checks
1. ``_grid_bits`` gives the smallest power of two >= N + 2 (memory table printed).
2. Numba == Python in lockstep (chain, occupancy, m, E, bends, coordination
   histogram, counters, RNG state) from warmed coil and compact states, for hs
   and local_coordination_saturation (degree tracking) with bending, at tight
   sizes (LB == N + 2) and above.
3. Numba with the new grid == Numba with the old 2N + 2 grid: same trajectory.
4. ``run_remd`` end to end: python == numba at N = 126 (LB = 128).
5. local_coordination_saturation cache key (hist[1..6] in base N + 1): no
   overflow and no collisions up to LOCAL_MAX_N = 1447, cached values equal
   the Python sum, and N = LOCAL_MAX_N + 1 is refused before any allocation.

The default sizes need < 1 GiB and run in a few minutes on one core.  Sizes
with LB = 1024 (N = 511..1022, a 4 GiB grid) need a compute node:

    python tests/test_kernel_grid_long_chains.py --N 600 1000 --steps 20000

(lcs lockstep is included for every N <= LOCAL_MAX_N.)
"""
from __future__ import annotations

import argparse
import copy
import random
import sys
from pathlib import Path
from unittest import mock

import numpy as np

AUTO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AUTO))
import remd_uniform_chain_2_new as R  # noqa: E402
import isaw_kernels as K  # noqa: E402

TREF, TSCALE = 320.0, 80.0
HS = [368.1, 1.356]                       # b(360 K) = -0.33 (coil side of theta)
T_COMPACT = 368.1 / (1.356 - 0.60)        # b = -0.60: compact globule
LCS = [173.7070586551577, -0.7663649589655334, 2.018635667565305, 1.8024265951628209]


def old_grid_bits(n_beads: int) -> int:
    lbits = 1
    while (1 << lbits) < 2 * int(n_beads) + 2:
        lbits += 1
    return lbits


def snap(rep):
    s = rep.state
    return (tuple(s.chain), frozenset(s.occ), s.m, s.E, s.n_bend,
            None if s.coordination_hist is None else tuple(s.coordination_hist),
            rep.local_acc, rep.local_prop, rep.move_counters.tobytes())


def warmed(model, params, N, T, kb, warm, seed):
    """Straight chain, then `warm` Numba steps (the Numba path is what is under test,
    but the comparison below starts from whatever state it produced)."""
    random.seed(seed)
    st = R.ChainState.initial_straight(N, T, model, params, TREF, TSCALE)
    rep = R.Replica(T=T, state=st)
    K.mc_sweep_numba(R, rep, warm, model, params, TREF, TSCALE, kb, N)
    return rep


def lockstep(model, params, N, T, kb, steps, warm, seed=11):
    rep = warmed(model, params, N, T, kb, warm, seed)
    a, b = copy.deepcopy(rep), copy.deepcopy(rep)
    s0 = random.getstate()
    R.mc_sweep(a, steps, model, params, TREF, TSCALE, kb, N)
    sa = random.getstate()
    random.setstate(s0)
    K.mc_sweep_numba(R, b, steps, model, params, TREF, TSCALE, kb, N)
    sb = random.getstate()
    assert snap(a) == snap(b), f"{model} N={N} T={T:.1f} kb={kb}: state differs"
    assert sa == sb, f"{model} N={N} T={T:.1f} kb={kb}: RNG state differs"
    assert R.contact_count(a.state.chain, a.state.occ) == a.state.m
    return a.state.m


def old_vs_new(model, params, N, T, kb, steps, warm, seed=5):
    rep = warmed(model, params, N, T, kb, warm, seed)
    a, b = copy.deepcopy(rep), copy.deepcopy(rep)
    s0 = random.getstate()
    with mock.patch.object(K, "_grid_bits", old_grid_bits):
        K.mc_sweep_numba(R, a, steps, model, params, TREF, TSCALE, kb, N)
    sa = random.getstate()
    random.setstate(s0)
    K.mc_sweep_numba(R, b, steps, model, params, TREF, TSCALE, kb, N)
    assert (snap(a), sa) == (snap(b), random.getstate()), f"old/new grid differ at N={N}"
    return 1 << old_grid_bits(N), 1 << K._grid_bits(N)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--N", type=int, nargs="*", default=[126, 254, 300],
                    help="lockstep chain lengths (default needs < 1 GiB)")
    ap.add_argument("--steps", type=int, default=15000, help="lockstep steps per case")
    ap.add_argument("--warm", type=int, default=1_000_000, help="Numba warm-up steps per case")
    a = ap.parse_args(argv)
    if not K.NUMBA_AVAILABLE:
        print("numba not installed: skipped")
        return 0
    n = 0
    # 1. grid rule
    print(f"{'N':>6} {'old LB':>7} {'old GiB':>8} {'new LB':>7} {'new GiB':>8}")
    for N in (44, 96, 126, 127, 199, 254, 255, 256, 300, 500, 510, 511, 700, 1000, 1022, 1023):
        lb_new, lb_old = 1 << K._grid_bits(N), 1 << old_grid_bits(N)
        assert N + 2 <= lb_new < 2 * (N + 2), N
        assert lb_new == 1 << int(np.ceil(np.log2(N + 2))), N
        print(f"{N:>6} {lb_old:>7} {4 * lb_old ** 3 / 2 ** 30:>8.3f} {lb_new:>7} {4 * lb_new ** 3 / 2 ** 30:>8.3f}")
        n += 1
    # 2. lockstep Python vs Numba
    for N in a.N:
        cases = [("hs", HS, 360.0, 0.0), ("hs", HS, T_COMPACT, 0.0), ("hs", HS, 330.0, 0.4)]
        if N <= K.LOCAL_MAX_N:   # the Numba local-coordination cache key needs (N+1)^6 < 2^63
            cases += [("local_coordination_saturation", LCS, 280.0, 0.3),
                      ("local_coordination_saturation", LCS, 360.0, 0.0)]
        for model, params, T, kb in cases:
            m = lockstep(model, params, N, T, kb, a.steps, a.warm)
            print(f"lockstep {model:31s} N={N:5d} LB={1 << K._grid_bits(N):5d} T={T:6.1f} kb={kb:.1f} "
                  f"m={m:5d}: identical")
            n += 1
    # 3. old 2N+2 grid vs new N+2 grid (old grid must fit in memory: N <= 255 -> 0.5 GiB)
    for N in (100, 200, 254):
        for model, params, T, kb in (("hs", HS, T_COMPACT, 0.0), ("local_coordination_saturation", LCS, 300.0, 0.3)):
            lo, ln = old_vs_new(model, params, N, T, kb, 200_000, 200_000)
            print(f"old grid LB={lo} == new grid LB={ln}: {model} N={N} identical over 200000 steps")
            n += 1
    # 4. run_remd end to end
    kw = dict(N=126, Ts=np.array([300.0, 340.0, 360.0]), steps_per_swap=300, n_cycles=5,
              model_name="hs", params=HS, Tref=TREF, Tscale=TSCALE, seed=5, verbose=False)
    runs = {}
    for kern in ("python", "numba"):
        reps, sp, sa = R.run_remd(**kw, kernel=kern)
        runs[kern] = ([r.E_traj + r.C_traj + r.Rg_traj for r in reps], sp.tolist(), sa.tolist())
    assert runs["python"] == runs["numba"], "run_remd differs between kernels at N=126"
    print("run_remd N=126 (LB=128): python == numba")
    n += 1
    # 5. local-coordination cache key
    assert K.LOCAL_MAX_N == 1447 and (K.LOCAL_MAX_N + 1) ** 6 < 2 ** 63 <= (K.LOCAL_MAX_N + 2) ** 6
    K._COOP_SUM_IMPL[0] = R.local_coordination_sum
    rng = np.random.default_rng(3)
    for N in (60, 510, 511, 1000, K.LOCAL_MAX_N):
        cache = K._NbDict.empty(key_type=K._nbt.int64, value_type=K._nbt.float64)
        seen = {}
        for _ in range(3000):
            h = rng.multinomial(N, rng.dirichlet(np.ones(7))).astype(np.int64)
            if rng.random() < 0.1:
                h = np.zeros(7, dtype=np.int64); h[rng.integers(7)] = N       # extreme histograms
            want = R.local_coordination_sum(h, 1.8)
            got = K._coop_sum(h, cache, N + 1, 1.8)
            assert got == want, (N, h, got, want)
            key = sum(int(h[k]) * (N + 1) ** (k - 1) for k in range(1, 7))
            assert 0 <= key < 2 ** 63
            assert seen.setdefault(key, tuple(h)) == tuple(h), f"key collision at N={N}"
        assert len(cache) == len(seen)
        print(f"lcs cache key N={N}: {len(seen)} histograms, no collisions, values == python")
        n += 1
    st = R.ChainState.initial_straight(K.LOCAL_MAX_N + 1, 300.0, "local_coordination_saturation", LCS,
                                       TREF, TSCALE)
    try:
        K.mc_sweep_numba(R, R.Replica(T=300.0, state=st), 10, "local_coordination_saturation", LCS,
                         TREF, TSCALE, 0.0, K.LOCAL_MAX_N + 1)
        raise AssertionError("N = LOCAL_MAX_N + 1 accepted")
    except ValueError as exc:
        assert str(K.LOCAL_MAX_N) in str(exc)
    print(f"lcs N={K.LOCAL_MAX_N + 1}: refused before allocating its grid")
    n += 1
    print(f"kernel grid long chains: ALL PASSED ({n} checks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
