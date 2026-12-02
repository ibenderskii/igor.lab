#!/usr/bin/env python3
"""Self-test of exact_enum_multichain against the code's own oracles.

1. enumerate_classes runtime for (M,N,L) = (3,3,4) and (2,4,4) (cold cache).
2. placements() equals an independent itertools walk enumeration.
3. Brute force: for (2,2,3), (2,3,3) and (1,4,3) EVERY labelled state is built
   with mcs.make_state and keyed with the code's observables (no symmetry
   reduction); the key -> multiplicity dict must match exactly, and for (2,2,3)
   and (1,4,3) the brute-force Boltzmann marginals must match exact_weights.
4. (3,3,4) and (2,4,4): total multiplicity == independent disjoint-tuple count;
   random valid states have enumerated keys and follow the uniform exact
   marginals; every representative has its key; all sampled members of a key
   share rm.reduced_potential_state (hs with kappa_bend, local saturation).
5. zscore_vs_exact / marginal / mean on synthetic data.

Run:  python test_exact_enum_multichain.py   (or under pytest)
"""
from __future__ import annotations

import itertools
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exact_enum_multichain as ee  # noqa: E402
import multichain_state as mcs  # noqa: E402
import remd_multichain as rm  # noqa: E402

TREF, TSCALE, T = 320.0, 80.0, 300.0
HS = ("hs", [368.1, 1.356])
LOCAL = ("local_coordination_saturation",
         [173.7070586551577, -0.7663649589655334, 2.018635667565305,
          1.8024265951628209])
KAPPA_BEND = 0.4
LARGE = ((3, 3, 4), (2, 4, 4))


def u_hs(state) -> float:
    return rm.reduced_potential_state(state, T, HS[0], HS[1], TREF, TSCALE,
                                      1.0, 0.7, kappa_bend=KAPPA_BEND)


def u_local(state) -> float:
    return rm.reduced_potential_state(state, T, LOCAL[0], LOCAL[1], TREF,
                                      TSCALE, 1.0, 1.0, kappa_bend=KAPPA_BEND)


def make(coords, L):
    return mcs.make_state(coords, L,
                          track_degrees=rm._tracks_degrees(LOCAL[0], None))


def chain_states(N, L):
    """Every canonical valid chain state, built without the enumerator."""
    out = []
    for start in itertools.product(range(L), repeat=3):
        for steps in itertools.product(mcs.NN6, repeat=N - 1):
            c = [start]
            for d in steps:
                c.append((c[-1][0] + d[0], c[-1][1] + d[1], c[-1][2] + d[2]))
            wrapped = {(x % L, y % L, z % L) for x, y, z in c}
            if len(wrapped) == N:
                out.append((np.array(c, dtype=np.int64), wrapped))
    return out


def brute_force(M, N, L, with_u=False):
    """key -> count over ALL labelled states, plus (key, u_hs, u_local) rows."""
    counts, rows = {}, []
    for combo in itertools.product(chain_states(N, L), repeat=M):
        if len(set().union(*(w for _, w in combo))) != M * N:
            continue
        coords = np.stack([c for c, _ in combo])
        state = make(coords, L) if with_u else mcs.make_state(coords, L)
        key = ee.state_key(state)
        counts[key] = counts.get(key, 0) + 1
        if with_u:
            rows.append((key, u_hs(state), u_local(state)))
    return counts, rows


def multiplicities(M, N, L):
    return {k: c.multiplicity for k, c in ee.enumerate_classes(M, N, L).items()}


def independent_total(M, N, L):
    """Ordered M-tuples of pairwise disjoint placements via incidence matrices."""
    _, sites = ee.placements(N, L)
    A = np.zeros((sites.shape[0], L ** 3), dtype=np.float32)
    A[np.arange(sites.shape[0])[:, None], sites] = 1.0
    if M == 2:
        return int(sum(int((A[a:a + 1000] @ A.T == 0).sum())
                       for a in range(0, A.shape[0], 1000)))
    assert M == 3
    D = (A @ A.T == 0).astype(np.float64)           # disjointness matrix
    return int(round(float((D * (D @ D)).sum())))


def random_states(M, N, L, n, seed):
    coords, sites = ee.placements(N, L)
    rng = np.random.RandomState(seed)
    out = []
    while len(out) < n:
        p = rng.randint(coords.shape[0], size=M)
        if np.unique(sites[p]).size == M * N:
            out.append(coords[p])
    return out


# ---------------------------------------------------------------------------

def test_enumeration_runtime():
    for M, N, L in LARGE:
        ee._TABLES.pop((N, L), None)
        ee._CLASSES.pop((M, N, L), None)
        t0 = time.perf_counter()
        classes = ee.enumerate_classes(M, N, L)
        dt = time.perf_counter() - t0
        t1 = time.perf_counter()
        assert ee.enumerate_classes(M, N, L) is classes     # in-process cache
        print(f"  enumerate_classes{(M, N, L)}: {len(classes)} classes, "
              f"{sum(c.multiplicity for c in classes.values())} states, "
              f"{dt:.2f} s cold, {time.perf_counter() - t1:.1e} s cached")
        assert dt < 60.0


def test_placements_match_independent_walks():
    for N, L, P in ((2, 3, 162), (3, 3, 810), (3, 4, 1920), (4, 4, 9600)):
        coords, sites = ee.placements(N, L)
        assert coords.shape == (P, N, 3) and sites.shape == (P, N)
        assert coords.dtype == np.int64 and sites.dtype == np.int64
        assert ((coords[:, 0] >= 0) & (coords[:, 0] < L)).all()
        w = coords % L
        assert (sites == (w[..., 0] * L + w[..., 1]) * L + w[..., 2]).all()
        assert {c.tobytes() for c in coords} == \
            {c.tobytes() for c, _ in chain_states(N, L)}


def test_brute_force_small():
    # (2, 3, 3) (476,928 states through the Python oracles, ~2-4 min) is opt-in:
    # set EQUIL_V2_SLOW_TESTS=1 to include it.
    slow = ((2, 3, 3),) if os.environ.get("EQUIL_V2_SLOW_TESTS") else ()
    for M, N, L in ((2, 2, 3), (1, 4, 3)) + slow:
        t0 = time.perf_counter()
        with_u = (M, N, L) != (2, 3, 3)
        counts, rows = brute_force(M, N, L, with_u)
        assert multiplicities(M, N, L) == counts, (M, N, L)
        msg = f"  brute force {(M, N, L)}: {sum(counts.values())} states, " \
              f"{len(counts)} keys match"
        if with_u:   # Boltzmann over every state == exact_weights by class
            classes = ee.enumerate_classes(M, N, L)
            for col, u in ((1, u_hs), (2, u_local)):
                keys, p = ee.exact_weights(classes, lambda c: u(make(c, L)))
                ub = np.array([r[col] for r in rows])
                wb = np.exp(-(ub - ub.min()))
                wb /= wb.sum()
                for field in ee.FIELDS[:4]:
                    vb = np.array([getattr(r[0], field) for r in rows])
                    pb = np.bincount(vb, weights=wb)
                    pe = ee.marginal(keys, p, field)
                    assert np.allclose(pb, pe, rtol=0, atol=1e-12), field
                    assert abs(ee.mean(keys, p, field) - wb @ vb) < 1e-12
            msg += ", Boltzmann marginals match"
        print(f"{msg} ({time.perf_counter() - t0:.1f} s)")


def test_large_systems():
    for M, N, L in LARGE:
        classes = ee.enumerate_classes(M, N, L)
        assert sum(c.multiplicity for c in classes.values()) == \
            independent_total(M, N, L)
        for key, c in classes.items():
            assert c.representative.shape == (M, N, 3)
            assert ee.state_key(mcs.make_state(c.representative, L)) == key

        samples = random_states(M, N, L, 1000, seed=M * 100 + N)
        members = {k: [c.representative] for k, c in classes.items()}
        sampled = []
        for coords in samples:
            key = ee.state_key(mcs.make_state(coords, L))
            assert key in classes, key
            sampled.append(key)
            if not any(np.array_equal(coords, x) for x in members[key]):
                members[key].append(coords)
        # uniform random valid states follow the u = 0 exact marginals
        keys, p = ee.exact_weights(classes, lambda c: 0.0)
        z = {f: ee.zscore_vs_exact([getattr(k, f) for k in sampled],
                                   ee.marginal(keys, p, f))
             for f in ee.FIELDS[:4]}
        assert max(z.values()) < 5.0, z
        # every distinct member of a sampled key (the representative and the
        # random states) has the same reduced potential
        n_multi = 0
        for key in set(sampled):
            for u in (u_hs, u_local):
                us = {u(make(x, L)) for x in members[key]}
                assert len(us) == 1, (key, us)
            n_multi += len(members[key]) >= 3      # >= 2 distinct random ones
        assert n_multi >= 10
        print(f"  {(M, N, L)}: total == independent count, {len(classes)} "
              f"representatives ok, {len(samples)} random states in "
              f"{len(set(sampled))} keys ({n_multi} with >= 2 distinct random "
              f"members, u identical), uniform max z = {max(z.values()):.2f}")


def test_zscore_and_marginals():
    rng = np.random.RandomState(3)
    p = np.array([0.1, 0.0, 0.5, 0.3, 0.1])
    x = rng.choice(p.size, size=20000, p=p)
    z = ee.zscore_vs_exact(x, p)
    assert z < 5.0, z
    assert z == ee.zscore_vs_exact(x, {0: 0.1, 2: 0.5, 3: 0.3, 4: 0.1})
    assert ee.zscore_vs_exact(x, [0.2, 0.0, 0.4, 0.3, 0.1]) > 20.0
    off = x.copy()
    off[::50] = 5                                          # off-support value
    assert ee.zscore_vs_exact(off, p) > 20.0
    keys = [ee.StateKey(0, 1, 2, 1, (0,) * 7), ee.StateKey(1, 1, 0, 2, (0,) * 7)]
    q = np.array([0.25, 0.75])
    assert np.allclose(ee.marginal(keys, q, "m_intra"), [0.25, 0.75])
    assert np.allclose(ee.marginal(keys, q, "n_clusters"), [0.0, 0.25, 0.75])
    assert ee.mean(keys, q, "n_bend") == 0.5
    assert ee.mean(keys, q, lambda k: k.m_intra + k.m_inter) == 1.75


if __name__ == "__main__":
    t_all = time.perf_counter()
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            t0 = time.perf_counter()
            fn()
            print(f"ok {name} ({time.perf_counter() - t0:.1f} s)")
    print(f"ALL PASSED ({time.perf_counter() - t_all:.1f} s)")
