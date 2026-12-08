#!/usr/bin/env python3
"""Exact enumeration of TINY multi-chain lattice systems (test helper).

Used to test stationarity / detailed balance of Monte Carlo moves: sampled
histograms are compared with the exact Boltzmann distribution of a system small
enough to enumerate completely.

State space (identical to the sampler's)
----------------------------------------
M labelled chains of N beads in a periodic cubic box of side L.  A chain state
is its unwrapped coordinates with bead 0 in ``[0, L)^3`` and unit bonds; it is
valid iff its N wrapped sites are distinct, and a system state is valid iff all
M*N wrapped sites are distinct.  Two system states differ iff some chain's
canonical coordinates differ (chains are labelled).  A chain state is written
as a *placement* ``p = t*S + s``: shape ``s`` (one of the S valid walks with
bead 0 at the origin) translated by ``t`` (site index of a vector in
``[0, L)^3``).

Key of a state (the code's definitions)
---------------------------------------
``StateKey(m_intra, m_inter, n_bend, n_clusters, degree_hist)``:

* ``m_intra`` -- unordered same-chain bead pairs at wrapped nearest-neighbour
  sites with ``|i - j| != 1`` (contacts with the chain's own periodic image
  included);
* ``m_inter`` -- different-chain bead pairs at wrapped nearest-neighbour sites;
* ``n_bend`` -- total 90-degree turns (unwrapped bonds);
* ``n_clusters`` -- connected components of the chain graph whose edges join
  chains sharing >= 1 interchain contact (isolated chains are singletons);
* ``degree_hist`` -- 7-bin histogram of the per-bead total nonbonded degree
  ``k = k_intra + k_inter`` (``contact_degrees_split`` row sums).

Algorithm
---------
Everything is a function of placement-level lookup tables, because every
observable is a sum of single-chain and chain-pair terms:

* per shape: ``k_intra`` per bead, ``m_intra = sum(k_intra)/2``, ``n_bend``;
* per (origin shape s, placement p): disjointness, interchain contact count,
  and the per-bead interchain degree each chain receives from the other.
  A pair (u, v) of arbitrary placements is the pair (s_u, v - t_u) by
  translation invariance, so S x P tables cover all P x P pairs.

A per-chain degree vector is stored as the base-8 integer
``sum_i k_i * 8**i`` (every ``k_i <= 6``, so contributions from different
chains add digit-wise without carries); a table maps it to the base-(M*N+1)
encoded degree histogram, which is additive over chains.  ``n_clusters`` is a
lookup on the bitmask of contacting chain pairs.  The whole key is packed into
one int64 and counted exactly (integer bincount over the codes seen so far).

Three exact symmetries shrink the sum, all of which preserve every key field:

* global translations act freely: fix chain 0's bead 0 at the origin and
  multiply by L^3;
* the 48 cubic isometries g fixing the origin map valid states with chain 0 of
  shape s bijectively onto those with chain 0 of shape g(s) (g preserves
  L Z^3, hence wrapping, contacts, degrees and bends), so chain 0 runs over one
  shape per orbit, weighted by the orbit size;
* the key is label blind, so chains 1..M-1 are enumerated as strictly
  increasing placement indices and multiplied by (M-1)!  (a valid state never
  repeats a placement).
"""
from __future__ import annotations

import itertools
import math
from collections import namedtuple
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

import multichain_contacts as mcc
import multichain_observables as mco
from multichain_state import MIN_BOX_SIZE, NN6

FIELDS = ("m_intra", "m_inter", "n_bend", "n_clusters", "degree_hist")
StateKey = namedtuple("StateKey", FIELDS)  # hashes/compares like a plain tuple
ExactClass = namedtuple("ExactClass", ("multiplicity", "representative"))

N_DEGREE_BINS = 7
_CHUNK = 1 << 21          # (partial states x placements) processed per step
_TABLES: Dict[Tuple[int, int], "_Tables"] = {}
_CLASSES: Dict[Tuple[int, int, int], Dict[StateKey, ExactClass]] = {}


def _site(w: np.ndarray, L: int) -> np.ndarray:
    """Wrapped coordinates (..., 3) -> site index x*L*L + y*L + z."""
    return (w[..., 0] * L + w[..., 1]) * L + w[..., 2]


def _shapes(N: int, L: int) -> np.ndarray:
    """All N-bead unit-step walks from the origin with distinct wrapped sites.

    Grown one bead at a time; a new bead only has to avoid the earlier ones.
    """
    steps = np.asarray(NN6, dtype=np.int64)
    walks = np.zeros((1, 1, 3), dtype=np.int64)
    for _ in range(N - 1):
        tip = walks[:, -1:, :] + steps[None]                    # (W, 6, 3)
        cand = np.concatenate([np.repeat(walks, 6, axis=0),
                               tip.reshape(-1, 1, 3)], axis=1)
        sites = _site(cand % L, L)
        walks = cand[(sites[:, :-1] != sites[:, -1:]).all(axis=1)]
    return walks


class _Tables:
    """Single-chain and (origin shape, placement) pair tables for one (N, L)."""

    def __init__(self, N: int, L: int):
        if L < MIN_BOX_SIZE or N < 2:
            raise ValueError(f"need N >= 2 and L >= {MIN_BOX_SIZE}")
        V = L ** 3
        trans = np.stack(np.unravel_index(np.arange(V), (L, L, L)), -1)
        shapes = _shapes(N, L)
        S = shapes.shape[0]
        self.N, self.L, self.V, self.S, self.P = N, L, V, S, S * V
        self.coords = (trans[:, None, None, :] + shapes[None]).reshape(-1, N, 3)
        self.sites = _site(self.coords % L, L)                  # (P, N)
        nbr = _site((trans[:, None, :] + np.asarray(NN6)) % L, L)  # (V, 6)
        sites0 = self.sites[:S]                                 # t = 0 rows

        # single chain: k_intra per bead (non-bonded, |i-j| != 1), bends
        adj = nbr[sites0][:, :, :, None] == sites0[:, None, None, :]
        i = np.arange(N)
        nonbond = np.abs(i[:, None] - i[None, :]) > 1
        k_intra = (adj & nonbond[None, :, None, :]).sum(axis=(2, 3)).astype(
            np.int64)
        bonds = np.diff(shapes, axis=1)
        self.n_bend = ((bonds[:, :-1] * bonds[:, 1:]).sum(-1) == 0).sum(
            1).astype(np.int64)
        self.m_intra = k_intra.sum(1) // 2
        pow8 = 8 ** np.arange(N, dtype=np.int64)
        self.k_enc = k_intra @ pow8                             # (S,)

        # pair tables (origin shape s, placement p)
        P = self.P
        self.valid = np.empty((S, P), dtype=bool)
        self.inter = np.empty((S, P), dtype=np.int64)
        self.d_to_s = np.empty((S, P), dtype=np.int64)  # degree enc on s beads
        self.d_to_p = np.empty((S, P), dtype=np.int64)  # degree enc on p beads
        pnbr = nbr[self.sites]                                  # (P, N, 6)
        pow8x = np.append(pow8, 0)                              # [-1] -> 0
        occ = np.full(V, -1, dtype=np.int64)
        for s in range(S):
            occ[:] = -1
            occ[sites0[s]] = i
            g = occ[pnbr]               # bead of s adjacent to (p bead, dir)
            hit = g >= 0
            self.valid[s] = (occ[self.sites] < 0).all(1)
            self.inter[s] = hit.sum((1, 2))
            self.d_to_p[s] = hit.sum(2) @ pow8
            self.d_to_s[s] = pow8x[g].sum((1, 2))
        # rel[t_u, q]: placement index of q translated by -t_u
        tsub = _site((trans[None, :, :] - trans[:, None, :]) % L, L)  # [tu,tq]
        q = np.arange(P)
        self.rel = tsub[:, q // S] * S + q % S                  # (V, P)

        # orbits of origin shapes under the 48 cubic isometries g (x -> g x)
        index = {sh.tobytes(): s for s, sh in enumerate(shapes)}
        images = np.array([[index[(sh @ g.T).tobytes()] for sh in shapes]
                           for g in _point_group()])            # (48, S)
        self.orbit_reps, self.orbit_sizes = np.unique(images.min(0),
                                                      return_counts=True)


def _point_group() -> np.ndarray:
    """The 48 signed permutation matrices: lattice isometries fixing 0."""
    mats = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            g = np.zeros((3, 3), dtype=np.int64)
            g[np.arange(3), perm] = signs
            mats.append(g)
    return np.array(mats)


def _tables(N: int, L: int) -> _Tables:
    if (N, L) not in _TABLES:
        _TABLES[(N, L)] = _Tables(N, L)
    return _TABLES[(N, L)]


def placements(N: int, L: int) -> Tuple[np.ndarray, np.ndarray]:
    """All valid single-chain states: coords (P, N, 3), wrapped sites (P, N).

    Placement ``p = t*S + s``; coordinates are canonical (bead 0 in [0, L)^3)
    and ``sites`` are the wrapped site indices ``x*L*L + y*L + z``.
    """
    T = _tables(int(N), int(L))
    return T.coords.copy(), T.sites.copy()


class _Radix:
    """Mixed-radix packing of a key into one int64 (n_clusters least significant)."""

    def __init__(self, M: int, N: int):
        self.B = M * N + 1                       # histogram bin radix
        self.radix = (3 * M * N + 1, 3 * M * N + 1, M * max(N - 2, 0) + 1, M + 1)
        w = [1]
        for r in reversed(self.radix):
            w.insert(0, w[0] * r)
        self.w_hist, self.w_mi, self.w_me, self.w_nb, self.w_cl = w
        if self.B ** N_DEGREE_BINS * self.w_hist >= 2 ** 62:
            raise ValueError("system too large for int64 key packing")

    def hist_table(self, N: int) -> np.ndarray:
        """Base-8 per-bead degree vector -> base-B histogram code (x w_hist)."""
        e = np.arange(8 ** N, dtype=np.int64)
        digits = (e[:, None] // 8 ** np.arange(N)) % 8
        bins = np.minimum(digits, N_DEGREE_BINS - 1)    # digits 7 unreachable
        return (self.B ** bins).sum(1) * self.w_hist

    def decode(self, code: int) -> StateKey:
        code, ncl = divmod(int(code), self.radix[3])
        code, nb = divmod(code, self.radix[2])
        code, me = divmod(code, self.radix[1])
        h, mi = divmod(code, self.radix[0])
        hist = []
        for _ in range(N_DEGREE_BINS):
            h, c = divmod(h, self.B)
            hist.append(c)
        return StateKey(mi, me, nb, ncl, tuple(hist))


def _n_clusters_table(M: int) -> np.ndarray:
    """Component count for every bitmask over the chain pairs (k < l)."""
    pairs = [(k, l) for l in range(M) for k in range(l)]
    out = np.empty(1 << len(pairs), dtype=np.int64)
    for mask in range(out.size):
        root = list(range(M))

        def find(x):
            while root[x] != x:
                x = root[x]
            return x

        for b, (k, l) in enumerate(pairs):
            if mask >> b & 1:
                root[find(k)] = find(l)
        out[mask] = len({find(x) for x in range(M)})
    return out


class _Counter:
    """Exact counts of packed key codes plus the first state seen with each."""

    def __init__(self, M: int):
        self.codes = np.empty(0, dtype=np.int64)
        self.counts = np.empty(0, dtype=np.int64)
        self.reps = np.empty((0, M), dtype=np.int64)

    def add(self, codes: np.ndarray, idx: np.ndarray, weight: int) -> None:
        pos = np.searchsorted(self.codes, codes)
        hit = pos < self.codes.size
        hit[hit] = self.codes[pos[hit]] == codes[hit]
        if not hit.all():
            u, first = np.unique(codes[~hit], return_index=True)
            order = np.argsort(np.concatenate([self.codes, u]))
            self.codes = np.concatenate([self.codes, u])[order]
            self.counts = np.concatenate(
                [self.counts, np.zeros(u.size, dtype=np.int64)])[order]
            self.reps = np.concatenate([self.reps, idx[~hit][first]])[order]
            pos = np.searchsorted(self.codes, codes)
        self.counts += weight * np.bincount(pos, minlength=self.codes.size)


def _enumerate(M: int, N: int, L: int) -> Dict[StateKey, ExactClass]:
    T = _tables(N, L)
    R = _Radix(M, N)
    H = R.hist_table(N)
    ncl = _n_clusters_table(M) * R.w_cl
    single = T.m_intra * R.w_mi + T.n_bend * R.w_nb        # additive per chain
    valid, inter_t, d_to_s, d_to_p = (
        a.ravel() for a in (T.valid, T.inter, T.d_to_s, T.d_to_p))
    S, P = T.S, T.P
    q_all = np.arange(P)
    counter = _Counter(M)

    def extend(idx, enc, code, edges):
        """Append one chain (placement q) to every partial state, keep valid."""
        j = idx.shape[1]                       # existing chains 0..j-1
        f = idx[:, :, None] % S * P + T.rel[idx // S]          # (K, j, P)
        if j >= 2:                             # chains 1..M-1 increasing
            ok = q_all[None, :] > idx[:, -1:]
        else:
            ok = np.ones((idx.shape[0], P), dtype=bool)
        for k in range(j):
            ok &= valid[f[:, k]]
        kk, qq = np.nonzero(ok)
        f = f[kk, :, qq]                                        # (K', j)
        inter = inter_t[f]
        enc = np.concatenate(
            [enc[kk] + d_to_s[f], (T.k_enc[qq % S] + d_to_p[f].sum(1))[:, None]],
            axis=1)
        bits = j * (j - 1) // 2 + np.arange(j)       # pairs (k, j), k < j
        edges = edges[kk] + ((inter > 0).astype(np.int64) << bits).sum(1)
        code = code[kk] + single[qq % S] + inter.sum(1) * R.w_me
        return np.concatenate([idx[kk], qq[:, None]], axis=1), enc, code, edges

    def descend(weight, idx, enc, code, edges):
        if idx.shape[1] == M:
            counter.add(code + H[enc].sum(1) + ncl[edges], idx, weight)
            return
        step = max(1, _CHUNK // (P * idx.shape[1]))
        for a in range(0, idx.shape[0], step):
            sl = slice(a, a + step)
            descend(weight, *extend(idx[sl], enc[sl], code[sl], edges[sl]))

    for s0, size in zip(T.orbit_reps.tolist(), T.orbit_sizes.tolist()):
        descend(size, np.array([[s0]]), T.k_enc[[s0]][:, None],
                single[[s0]], np.zeros(1, dtype=np.int64))
    factor = L ** 3 * math.factorial(M - 1)
    return {R.decode(c): ExactClass(n * factor, T.coords[r])
            for c, n, r in zip(counter.codes.tolist(), counter.counts.tolist(),
                               counter.reps)}


def enumerate_classes(M: int, N: int, L: int) -> Dict[StateKey, ExactClass]:
    """Exact ``{StateKey: ExactClass(multiplicity, representative)}`` for (M, N, L).

    ``multiplicity`` is the exact number of labelled valid system states with
    that key; ``representative`` is one such state, coords ``(M, N, 3)``
    canonical (do not mutate: results are cached in-process).
    """
    key = (int(M), int(N), int(L))
    if key not in _CLASSES:
        if key[0] < 1:
            raise ValueError("need M >= 1")
        _CLASSES[key] = _enumerate(*key)
    return _CLASSES[key]


def exact_weights(classes: Dict[StateKey, ExactClass],
                  u_of_representative: Callable[[np.ndarray], float]
                  ) -> Tuple[List[StateKey], np.ndarray]:
    """Boltzmann probabilities ``p_k = mult_k exp(-u_k) / Z`` of every class.

    ``u_k = u_of_representative(representative coords)``, e.g.
    ``lambda c: rm.reduced_potential_state(mcs.make_state(c, L,
    track_degrees=...), T, ...)``.  This is EXACT only when the reduced
    potential depends on the state through the key alone: linear models
    (hs, ...) with any lambda_intra / lambda_inter, label-blind global
    saturation (a function of m_total), local_coordination_saturation with
    EQUAL degree weights (a function of degree_hist and m_total), each plus
    ``kappa_bend * n_bend``.  It is NOT exact for contact-quadratic models
    (per-chain m_alpha) or unequal degree weights (k_intra/k_inter split).
    Returns keys in sorted order and probabilities as a float array.
    """
    keys = sorted(classes)
    logw = np.array([math.log(classes[k].multiplicity)
                     - float(u_of_representative(classes[k].representative))
                     for k in keys])
    w = np.exp(logw - logw.max())
    return keys, w / w.sum()


def _values(keys: Sequence[StateKey], field) -> np.ndarray:
    if callable(field):
        return np.array([field(k) for k in keys])
    if field not in FIELDS[:4]:
        raise ValueError(f"field must be one of {FIELDS[:4]} or a callable")
    return np.array([getattr(k, field) for k in keys], dtype=np.int64)


def marginal(keys: Sequence[StateKey], probs, field) -> np.ndarray:
    """Exact ``P(field = v)`` as an array indexed by the integer value v.

    ``field`` is one of "m_intra", "m_inter", "n_bend", "n_clusters" or a
    callable mapping a key to a non-negative integer.
    """
    return np.bincount(_values(keys, field).astype(np.int64),
                       weights=np.asarray(probs, dtype=float))


def mean(keys: Sequence[StateKey], probs, field) -> float:
    """Exact ``<field>`` (field name or callable of a key, as :func:`marginal`)."""
    return float(np.dot(_values(keys, field), np.asarray(probs, dtype=float)))


def state_key(state) -> StateKey:
    """Key of a live sampler state, computed with the code's own functions.

    Uses the state's ``counts`` and ``n_bend`` caches (run
    ``mcs.validate_state`` to check them against a recount), a full
    ``contact_degrees_split`` recount for the degree histogram (as
    ``split_degree_summary``'s ``degree_hist``) and ``cluster_summary`` with
    threshold 1.
    """
    hist = np.bincount(mcc.contact_degrees_split(state).sum(1),
                       minlength=N_DEGREE_BINS)
    return StateKey(int(state.counts.intra), int(state.counts.inter),
                    int(state.n_bend),
                    int(mco.cluster_summary(state, 1)["n_clusters"]),
                    tuple(int(h) for h in hist))


def zscore_vs_exact(sample_values, exact_probs_by_value, n_batches: int = 50
                    ) -> float:
    """``max_v |p_mc(v) - p_exact(v)| / se(v)`` over integer values v.

    ``sample_values`` is the (time-ordered) MC series of a non-negative integer
    observable; ``exact_probs_by_value`` is an array indexed by value (as from
    :func:`marginal`) or a ``{value: prob}`` mapping.  ``se`` is the batch-means
    standard error of the histogram over ``n_batches`` contiguous batches plus
    a 1e-4 floor (the style of auto/tests/test_reptation.py).  Values absent
    from the exact support count as p_exact = 0.
    """
    x = np.asarray(sample_values, dtype=np.int64).ravel()
    if isinstance(exact_probs_by_value, dict):
        exact = np.zeros(max(exact_probs_by_value) + 1)
        for v, p in exact_probs_by_value.items():
            exact[v] = p
    else:
        exact = np.asarray(exact_probs_by_value, dtype=float)
    K = max(exact.size, int(x.max()) + 1)
    exact = np.pad(exact, (0, K - exact.size))
    p_mc = np.bincount(x, minlength=K) / x.size
    batches = np.array([np.bincount(b, minlength=K) / b.size
                        for b in np.array_split(x, n_batches)])
    se = batches.std(0, ddof=1) / math.sqrt(n_batches) + 1e-4
    return float(np.max(np.abs(p_mc - exact) / se))
