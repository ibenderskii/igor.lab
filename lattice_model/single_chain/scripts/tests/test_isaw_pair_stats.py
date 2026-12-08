#!/usr/bin/env python3
"""Tests for isaw_pair_stats.py: brute force, repo cross-checks, multichain rules,
bond codes, and kernel quadrature.

Run from anywhere:  python lattice_model/single_chain/scripts/tests/test_isaw_pair_stats.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]  # single_chain/scripts
sys.path.insert(0, str(HERE))
import isaw_pair_stats as ps  # noqa: E402
import lattice_bending as lb  # noqa: E402

AGG = HERE.parents[1] / "multichain" / "scripts"
HAVE_MC = (AGG / "multichain_state.py").is_file()
# In the repo the multichain oracle must be found (a stale path silently drops those checks);
# a standalone copy without lattice_model/multichain/ still runs the rest.
assert HAVE_MC or HERE.parents[1].name != "lattice_model", f"multichain oracle missing: {AGG}"
if HAVE_MC:
    sys.path.append(str(AGG))
    import multichain_state as mst  # noqa: E402
    import multichain_contacts as mcc  # noqa: E402

rng = np.random.default_rng(20261128)
N_CHECKS = 0


def random_saw(N, tries=10000):
    steps = np.array(ps.NN6)
    for _ in range(tries):
        X = [np.zeros(3, int)]; occ = {(0, 0, 0)}; ok = True
        for _k in range(N - 1):
            cand = [X[-1] + s for s in steps if tuple(X[-1] + s) not in occ]
            if not cand:
                ok = False; break
            nxt = cand[rng.integers(len(cand))]; X.append(nxt); occ.add(tuple(nxt))
        if ok:
            return np.array(X)
    raise RuntimeError("SAW generation failed")


def snake_fill(L):
    order2d = []
    for y in range(L):
        zs = range(L) if y % 2 == 0 else range(L - 1, -1, -1)
        order2d += [(y, z) for z in zs]
    path = []
    for x in range(L):
        layer = order2d if x % 2 == 0 else order2d[::-1]
        path += [(x, y, z) for y, z in layer]
    P = np.array(path)
    assert np.all(np.abs(np.diff(P, axis=0)).sum(1) == 1)
    return P


def brute_single(X, edges, d2_max):
    d2v = ps.representable_d2(d2_max); pos = {int(v): k for k, v in enumerate(d2v)}
    nc = len(edges)
    counts = np.zeros((nc, d2v.size), int); beyond = np.zeros(nc, int)
    for a in range(len(X)):
        for b in range(a + 1, len(X)):
            sep = b - a
            c = max(k for k, e in enumerate(edges) if sep >= e) if sep >= edges[0] else -1
            if c < 0:
                continue
            d2 = int(((X[a] - X[b]) ** 2).sum())
            if d2 <= d2_max:
                counts[c, pos[d2]] += 1
                assert (d2 % 2 == 1) == (sep % 2 == 1), "open-space parity violated"
            else:
                beyond[c] += 1
    return counts, beyond


def check(cond, msg):
    global N_CHECKS
    if not cond:
        raise AssertionError(msg)
    N_CHECKS += 1


# 1. representable d^2
d2v = ps.representable_d2(64)
check(d2v.size == 54 and not set([7, 15, 23, 28, 31, 39, 47, 55, 60, 63]) & set(d2v.tolist()),
      "representable d^2 list")

# 2. single chain: brute force over classes, d^2 and beyond; NN count; bends
for trial in range(30):
    N = int(rng.integers(8, 55))
    X = random_saw(N) if trial % 3 else snake_fill(4)[:min(N, 64)]
    for edges, dmax in ((ps.DEFAULT_SEP_EDGES, 64), ((1, 3, 6), 9), ((2, 4), 3)):
        h = ps.pair_d2_histogram(X, edges, dmax)
        c_ref, b_ref = brute_single(X, edges, dmax)
        check(np.array_equal(h["counts"][0], c_ref), f"counts trial {trial}")
        check(np.array_equal(h["beyond"][0], b_ref), f"beyond trial {trial}")
        tot = int(h["counts"][0].sum() + h["beyond"][0].sum())
        n_pairs = sum(1 for a in range(len(X)) for b in range(a + 1, len(X)) if b - a >= edges[0])
        check(tot == n_pairs, "every eligible pair counted once")
    m_ref = sum(1 for a in range(len(X)) for b in range(a + 3, len(X)) if np.abs(X[a] - X[b]).sum() == 1)
    check(int(ps.nn_contacts(X)[0]) == m_ref, "NN contact count")
    h = ps.pair_d2_histogram(X)
    k2 = int(np.flatnonzero(h["d2_values"] == 2)[0])
    check(int(h["counts"][0, 1, k2]) == lb.count_bends([tuple(map(int, r)) for r in X]),
          "|i-j|=2, d^2=2 pairs == lattice_bending.count_bends")
    # kernel_sum == counts . weights
    w = rng.random(65); w[0] = 0
    ks = ps.kernel_sum(X, w, 6)[0]
    sel = h["sep_edges"] >= 6
    ref = float((h["counts"][0][sel] * w[h["d2_values"]][None, :]).sum())
    check(abs(ks - ref) < 1e-9, "kernel_sum vs table")
    # shells view
    sh = ps.contact_shells_view(h, 6)[0]
    check(sh[0] == sum(1 for a in range(len(X)) for b in range(a + 6, len(X)) if ((X[a] - X[b]) ** 2).sum() == 1),
          "shells view d^2=1")

# 3. bond codes round trip + invariances
for trial in range(20):
    X = random_saw(int(rng.integers(2, 80)))
    shift = rng.integers(-50, 50, size=3)
    codes = ps.encode_bonds(X + shift)
    check(codes.dtype == np.uint8 and codes.shape == (len(X) - 1,), "code shape")
    Y = ps.decode_bonds(codes)
    check(np.array_equal(Y + (X[0] + shift), X + shift), "bond-code round trip")
    hx = ps.pair_d2_histogram(X); hy = ps.pair_d2_histogram(Y)
    check(np.array_equal(hx["counts"], hy["counts"]), "translation invariance")
try:
    ps.encode_bonds(np.array([[0, 0, 0], [2, 0, 0]]))
    raise AssertionError("non-unit step accepted")
except ValueError:
    N_CHECKS += 1

# 4. kernel weights: ell=0 exact; quadrature vs Monte Carlo; legacy kernel
for definition, f in (("ian_switching", ps.switching_weight), ("yagasaki_step", ps.step_weight)):
    w0 = ps.kernel_weights(definition, 0.53, 0.0)
    check(np.allclose(w0[d2v], f(0.53 * np.sqrt(d2v))), f"{definition} ell=0")
    w = ps.kernel_weights(definition, 0.53, 0.08)
    nmc = 400000
    u = rng.normal(size=(2, nmc, 3)); u /= np.linalg.norm(u, axis=2, keepdims=True)
    for d2, vec in ((1, (1, 0, 0)), (2, (1, 1, 0)), (3, (1, 1, 1)), (4, (2, 0, 0)), (5, (2, 1, 0))):
        r = np.linalg.norm(0.53 * np.array(vec, float) + 0.08 * (u[1] - u[0]), axis=1)
        vals = f(r); mc = vals.mean(); se = vals.std() / np.sqrt(nmc)
        check(abs(w[d2] - mc) < 5 * se + 1e-6, f"{definition} quadrature vs MC at d2={d2}: {w[d2]} vs {mc}")
    check(np.all(np.diff(w[d2v]) <= 1e-12), f"{definition} weights non-increasing in d")
lw = ps.legacy_equivalent_weights()
check(lw[1] == 1 and lw.sum() == 1, "legacy kernel")

# 5. multichain: brute force minimum image, self-images, invariance, guard, repo oracle
def brute_multi(Xu, L, edges, d2_max):
    M, N, _ = Xu.shape
    d2v_ = ps.representable_d2(d2_max); pos = {int(v): k for k, v in enumerate(d2v_)}
    W = np.mod(Xu.reshape(M * N, 3), L)
    intra = np.zeros((len(edges), d2v_.size), int); inter = np.zeros(d2v_.size, int)
    for a in range(M * N):
        for b in range(a + 1, M * N):
            d = (W[b] - W[a]) % L; d = np.where(d > L // 2, d - L, d)
            d2 = int((d ** 2).sum())
            if not (1 <= d2 <= d2_max):
                continue
            if a // N == b // N:
                sep = abs(a % N - b % N)
                if sep >= edges[0]:
                    c = max(k for k, e in enumerate(edges) if sep >= e)
                    intra[c, pos[d2]] += 1
            else:
                inter[pos[d2]] += 1
    return intra, inter


for trial in range(6):
    L = 17
    P = snake_fill(L)
    N = int(rng.integers(10, 40)); M = int(rng.integers(2, 6))
    start = int(rng.integers(0, L ** 3 - M * N))
    chains = P[start:start + M * N].reshape(M, N, 3).copy()
    chains += rng.integers(-L, 2 * L, size=3)[None, None, :]
    chains += L * rng.integers(-3, 4, size=(M, 1, 3))
    for edges, dmax in ((ps.DEFAULT_SEP_EDGES, 64), ((2, 6), 9)):
        h = ps.multichain_pair_d2_histogram(chains, L, edges, dmax)
        ri, re = brute_multi(chains, L, edges, dmax)
        check(np.array_equal(h["intra"][0], ri), f"multichain intra trial {trial}")
        check(np.array_equal(h["inter"][0], re), f"multichain inter trial {trial}")
        check(np.array_equal(h["intra_by_chain"][0].sum(0), h["intra"][0]), "by-chain sums")
    h2 = ps.multichain_pair_d2_histogram(chains + L * rng.integers(-2, 3, size=(M, 1, 3)), L)
    h1 = ps.multichain_pair_d2_histogram(chains, L)
    check(np.array_equal(h1["intra"], h2["intra"]) and np.array_equal(h1["inter"], h2["inter"]),
          "invariance under per-chain box-multiple shifts")
    if HAVE_MC:
        st = mst.make_state(chains.astype(np.int64), L)
        hh = ps.multichain_pair_d2_histogram(chains, L, (2,), 1)
        check(int(hh["intra"][0, 0, 0]) == st.counts.intra and int(hh["inter"][0, 0]) == st.counts.inter,
              "d^2=1 counts == repo multichain oracle")
        check(np.array_equal(hh["intra_by_chain"][0, :, 0, 0], st.intra_contacts_by_chain),
              "per-chain intra == repo cache")
# self-image: a straight chain longer than the box
L = 17
X = np.array([[[i, 0, 0] for i in range(L)]])
h = ps.multichain_pair_d2_histogram(X, L, (2,), 1)
check(int(h["intra"][0, 0, 0]) == 1, "self-image pair (0, L-1) counted as intrachain")
try:
    ps.multichain_pair_d2_histogram(np.zeros((1, 1, 3), int), 16, d2_max=64)
    raise AssertionError("small box accepted")
except ValueError:
    N_CHECKS += 1
# M = 1 in a large box equals open space for pairs within d2_max
for trial in range(5):
    X = random_saw(int(rng.integers(10, 40)))
    Lb = int(2 * (X.max(0) - X.min(0)).max() + 20)
    a = ps.multichain_pair_d2_histogram(X[None], Lb)["intra"][0]
    b = ps.pair_d2_histogram(X)["counts"][0].astype(np.int64)
    check(np.array_equal(a, b), "M=1 large box == open space")

print(f"isaw_pair_stats: ALL PASSED ({N_CHECKS} checks; multichain repo oracle "
      f"{'used' if HAVE_MC else 'not available'})")
