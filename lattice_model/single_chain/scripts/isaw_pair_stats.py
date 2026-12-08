#!/usr/bin/env python3
"""Lattice pair-distance statistics for an MD-consistent contact observable.

OBSERVABLE ONLY.  Nothing in this module enters a Hamiltonian, an acceptance
rule, a cluster graph, a coordination degree, or the reduced potential.  The
sampler's contact count ``m`` (nonbonded nearest-neighbour pairs, the variable
the bias b(T) multiplies) is unchanged.

Why this exists
---------------
The MD contact observables the lattice model is fitted to are distance-kernel
sums over pairs of isopropyl-group centres:

* Ian (REMD, N = 30/44/60): s(r) = 1/(1 + (r/0.70 nm)^6) summed over ALL
  N(N-1)/2 pairs, including bonded ones (continuous value).
* Yagasaki (MD, N = 48/96): 1 if r < 0.70 nm else 0, pairs with |i-j| >= 6
  (integer value).

The legacy mapping ``m = C_MD - (N-1)`` assumes that every bonded pair counts
exactly 1 and that only lattice nearest-neighbour pairs count otherwise.  It is
inconsistent with both definitions.  The lattice-equivalent observable is

    C_eq = L_local + sum_{|i-j| >= s_loc} K(d_ij^2)

where d_ij^2 is the squared lattice distance, K a calibrated isotropic pair
kernel (see :func:`kernel_weights`), and L_local an empirical per-bond term for
the chemistry-dominated local pairs |i-j| < s_loc (modelled by the fitter, not
here).  This module provides the sufficient statistic (pair counts by
contour-separation class and squared lattice distance), a lossless compact
configuration encoding (bond codes), the kernel weights, and the periodic-box
(multichain) variant.

Conventions (frozen in schema ``pair_stats_v1``)
-----------------------------------------------
* Separation classes are half-open intervals defined by ``sep_edges``; the
  default (1, 2, 3, 4, 5, 6, 7, 8, 11, 21) gives |i-j| = 1, 2, ..., 7 resolved
  individually, then [8, 11), [11, 21), [21, inf).
* Squared distances: every representable d^2 <= d2_max (d^2 = 4^a(8b+7) is not a
  sum of three squares and never occurs).  Pairs farther than d2_max are counted
  per class in ``beyond``.
* Open-space parity: same-chain pairs at odd d^2 have odd |i-j|; at even d^2,
  even |i-j|.  This does NOT hold for self-image pairs in an odd periodic box.

Multichain (periodic box) rules -- read before changing anything
---------------------------------------------------------------
1. Distances are minimum-image distances between WRAPPED sites.  Never
   difference unwrapped coordinates of two different chains: each chain is
   canonicalized independently, so cross-chain unwrapped displacements are not
   physical.
2. A chain can be within d2_max of its own periodic image; such pairs are
   counted as intrachain with |i-j| taken from monomer indices -- the same
   convention as ``multichain_contacts.full_contact_counts_from_map``.
3. Each unordered pair is counted once.  The minimum image is unique only if
   L > 2 * sqrt(d2_max), i.e. L >= 17 for d2_max = 64; smaller boxes are refused.
4. Interchain counts are globally unique pairs; per-chain normalizations must
   keep the repo's pairs (/M) vs incidences (2/M) distinction.
5. The contour-separation rule applies only to same-chain pairs.

Python 3.8 / numpy 1.20 compatible.
"""
from __future__ import annotations

import math
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np

SCHEMA = "pair_stats_v1"
NN6 = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
_NN6_ARR = np.array(NN6, dtype=np.int64)
DEFAULT_SEP_EDGES: Tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 11, 21)
DEFAULT_D2_MAX = 64
R0_NM = 0.70

# Definitions of the two MD contact observables, quoted from their sources.
MD_DEFINITIONS: Dict[str, Dict[str, object]] = {
    "ian_switching": {
        "site": "geometric centre of the 10-atom isopropyl group CH(CH3)2",
        "pair_rule": "all pairs i<j (bonded pairs included)",
        "md_min_separation": 1,
        "weight": "s(r) = (1-(r/0.7)^6)/(1-(r/0.7)^12) = 1/(1+(r/0.7 nm)^6)",
        "value_type": "continuous",
        "source": "README_remd_distributions.md (Ian), REMD OPLS-AA/SPC/E, 64 replicas 280-360 K",
    },
    "yagasaki_step": {
        "site": "centre of mass of the C3H7 isopropyl group (10 atoms, hydrogens included)",
        "pair_rule": "pairs with repeat-index separation |i-j| >= 6",
        "md_min_separation": 6,
        "weight": "1 if r < 0.70 nm else 0",
        "value_type": "integer",
        "source": "Yagasaki_Distributions_for_Igor START_HERE.txt (prepared 2026-11-15)",
    },
}


def switching_weight(r: np.ndarray, r0: float = R0_NM) -> np.ndarray:
    """Ian's rational switching function 1/(1+(r/r0)^6) (equal to the README form)."""
    x = (np.asarray(r, dtype=float) / float(r0)) ** 6
    return 1.0 / (1.0 + x)


def step_weight(r: np.ndarray, r0: float = R0_NM) -> np.ndarray:
    """Yagasaki's hard cutoff: 1 for r < r0, else 0."""
    return (np.asarray(r, dtype=float) < float(r0)).astype(float)


def representable_d2(d2_max: int = DEFAULT_D2_MAX) -> np.ndarray:
    """All squared lattice distances 1..d2_max that are sums of three squares."""
    d2_max = int(d2_max)
    if d2_max < 1:
        raise ValueError("d2_max must be >= 1")
    top = int(math.isqrt(d2_max)) + 1
    vals = set()
    for x in range(top):
        for y in range(top):
            for z in range(top):
                d2 = x * x + y * y + z * z
                if 1 <= d2 <= d2_max:
                    vals.add(d2)
    return np.array(sorted(vals), dtype=np.int64)


def min_box_for_d2(d2_max: int) -> int:
    """Smallest periodic box with a unique minimum image for every |d|^2 <= d2_max.

    A displacement with |d|^2 <= d2_max has components |d_a| <= isqrt(d2_max);
    the minimum image is unique when every such component is < L/2.
    """
    return int(2 * math.isqrt(int(d2_max)) + 1)


# ---------------------------------------------------------------------------
# Bond codes: lossless N-1 bytes per configuration
# ---------------------------------------------------------------------------

def encode_bonds(coords: np.ndarray) -> np.ndarray:
    """(S, N, 3) or (N, 3) integer coordinates -> (S, N-1) or (N-1,) uint8 codes.

    Code k is the index of the unit bond vector chain[k+1]-chain[k] in NN6.
    """
    X = np.asarray(coords)
    single = X.ndim == 2
    if single:
        X = X[None]
    if X.ndim != 3 or X.shape[2] != 3 or X.shape[1] < 2:
        raise ValueError(f"coords must be (S, N, 3) with N >= 2, got {np.shape(coords)}")
    d = np.diff(X.astype(np.int64), axis=1)                   # (S, N-1, 3)
    if np.any(np.abs(d).sum(-1) != 1):
        raise ValueError("coordinates are not a connected unit-step lattice chain")
    # index = 2*axis + (0 if positive else 1)
    axis = np.argmax(np.abs(d), axis=-1)
    sign_neg = np.take_along_axis(d, axis[..., None], axis=-1)[..., 0] < 0
    codes = (2 * axis + sign_neg.astype(np.int64)).astype(np.uint8)
    return codes[0] if single else codes


def decode_bonds(codes: np.ndarray, dtype=np.int32) -> np.ndarray:
    """Inverse of :func:`encode_bonds`; bead 0 at the origin."""
    C = np.asarray(codes)
    single = C.ndim == 1
    if single:
        C = C[None]
    if C.ndim != 2 or np.any(C > 5):
        raise ValueError("bond codes must be (S, N-1) with values 0..5")
    steps = _NN6_ARR[C.astype(np.int64)]                      # (S, N-1, 3)
    X = np.zeros((C.shape[0], C.shape[1] + 1, 3), dtype=np.int64)
    np.cumsum(steps, axis=1, out=X[:, 1:])
    X = X.astype(dtype)
    return X[0] if single else X


# ---------------------------------------------------------------------------
# Single chain, open space
# ---------------------------------------------------------------------------

def _class_index(sep: np.ndarray, sep_edges: Sequence[int]) -> np.ndarray:
    edges = np.asarray(sep_edges, dtype=np.int64)
    if edges[0] < 1 or np.any(np.diff(edges) <= 0):
        raise ValueError("sep_edges must be strictly increasing and start at >= 1")
    cls = np.searchsorted(edges, sep, side="right") - 1
    return cls  # -1 for sep < edges[0]


def pair_d2_histogram(coords: np.ndarray, sep_edges: Sequence[int] = DEFAULT_SEP_EDGES,
                      d2_max: int = DEFAULT_D2_MAX, block: int = 256) -> Dict[str, np.ndarray]:
    """Per-configuration pair counts by separation class and squared lattice distance.

    Returns
      counts  (S, n_classes, n_d2) uint16   pairs i<j with |i-j| in class c and d^2 = d2_values[k]
      beyond  (S, n_classes)       uint16   pairs in class c with d^2 > d2_max
      d2_values, sep_edges
    """
    X = np.asarray(coords)
    if X.ndim == 2:
        X = X[None]
    S, N, _ = X.shape
    d2v = representable_d2(d2_max)
    lut = np.full(int(d2_max) + 1, -1, dtype=np.int64)
    lut[d2v] = np.arange(d2v.size)
    i, j = np.triu_indices(N, k=1)
    cls = _class_index(j - i, sep_edges)
    keep = cls >= 0
    i, j, cls = i[keep], j[keep], cls[keep]
    nc, nd = len(sep_edges), d2v.size
    if N * (N - 1) // 2 > np.iinfo(np.uint16).max:
        raise ValueError("chain too long for uint16 pair counts")
    counts = np.zeros((S, nc, nd), dtype=np.uint16)
    beyond = np.zeros((S, nc), dtype=np.uint16)
    Xi = X.astype(np.int64)
    for s0 in range(0, S, block):
        b = Xi[s0:s0 + block]
        B = b.shape[0]
        d2 = ((b[:, i, :] - b[:, j, :]) ** 2).sum(-1)          # (B, P)
        if np.any(d2 == 0):
            raise ValueError("double occupancy in a single-chain configuration")
        inr = d2 <= d2_max
        k = np.where(inr, lut[np.minimum(d2, d2_max)], 0)
        flat = (np.arange(B)[:, None] * (nc * nd) + cls[None, :] * nd + k)[inr]
        counts[s0:s0 + B] = np.bincount(flat, minlength=B * nc * nd).reshape(B, nc, nd).astype(np.uint16)
        fb = (np.arange(B)[:, None] * nc + cls[None, :])[~inr]
        beyond[s0:s0 + B] = np.bincount(fb, minlength=B * nc).reshape(B, nc).astype(np.uint16)
    return {"counts": counts, "beyond": beyond, "d2_values": d2v,
            "sep_edges": np.asarray(sep_edges, dtype=np.int64)}


def kernel_sum(coords: np.ndarray, weight_by_d2: np.ndarray, s_min: int,
               s_max: Optional[int] = None, block: int = 256) -> np.ndarray:
    """sum over pairs with s_min <= |i-j| (< s_max) of weight_by_d2[d^2] (0 beyond its length)."""
    X = np.asarray(coords)
    if X.ndim == 2:
        X = X[None]
    S, N, _ = X.shape
    w = np.asarray(weight_by_d2, dtype=float)
    i, j = np.triu_indices(N, k=int(s_min))
    if s_max is not None:
        keep = (j - i) < int(s_max)
        i, j = i[keep], j[keep]
    out = np.zeros(S, dtype=float)
    Xi = X.astype(np.int64)
    top = w.size - 1
    for s0 in range(0, S, block):
        b = Xi[s0:s0 + block]
        d2 = ((b[:, i, :] - b[:, j, :]) ** 2).sum(-1)
        out[s0:s0 + block] = np.where(d2 <= top, w[np.minimum(d2, top)], 0.0).sum(1)
    return out


def nn_contacts(coords: np.ndarray, block: int = 256) -> np.ndarray:
    """Nonbonded nearest-neighbour contact count m (|i-j| >= 3), the Hamiltonian variable."""
    w = np.zeros(2); w[1] = 1.0
    return np.rint(kernel_sum(coords, w, 3, block=block)).astype(np.int64)


def contact_shells_view(hist: Dict[str, np.ndarray], s_min: int) -> np.ndarray:
    """(S, 3) pair counts at d^2 = 1, 2, 3 summed over classes with lower edge >= s_min."""
    edges = hist["sep_edges"]; d2v = hist["d2_values"]
    sel = edges >= int(s_min)
    out = np.zeros((hist["counts"].shape[0], 3), dtype=np.int64)
    for c, d2 in enumerate((1, 2, 3)):
        k = int(np.flatnonzero(d2v == d2)[0])
        out[:, c] = hist["counts"][:, sel, k].sum(1)
    return out


# ---------------------------------------------------------------------------
# Kernel weights (deterministic quadrature)
# ---------------------------------------------------------------------------

def kernel_weights(definition: str, a_c: float, ell: float, d2_max: int = DEFAULT_D2_MAX,
                   r0: float = R0_NM, n_s: int = 400, n_mu: int = 200) -> np.ndarray:
    """K(d^2) for d^2 = 0..d2_max (entry 0 unused, = 0).

    Geometric model: an MD site sits at a_c * (lattice position) + ell * u with u a
    random unit vector, independently per bead.  w = u_j - u_i has magnitude
    density s/2 on [0, 2] and an isotropic direction, so

        K(d^2) = int_0^2 (s/2) ds  int_{-1}^{1} (1/2) dmu  f( sqrt(A^2 + ell^2 s^2 + 2 A ell s mu) ),
        A = a_c * sqrt(d^2).

    ``definition`` selects f: 'ian_switching' (smooth; Gauss-Legendre in s and mu)
    or 'yagasaki_step' (indicator; the mu integral is exact).  ell = 0 gives f(A).
    """
    if definition not in MD_DEFINITIONS:
        raise ValueError(f"unknown definition {definition!r}; known: {sorted(MD_DEFINITIONS)}")
    a_c = float(a_c); ell = float(ell)
    if not (a_c > 0 and ell >= 0):
        raise ValueError("require a_c > 0 and ell >= 0")
    out = np.zeros(int(d2_max) + 1, dtype=float)
    d2v = representable_d2(d2_max)
    A = a_c * np.sqrt(d2v.astype(float))
    if ell == 0.0:
        out[d2v] = switching_weight(A, r0) if definition == "ian_switching" else step_weight(A, r0)
        return out
    xs, ws = np.polynomial.legendre.leggauss(int(n_s))
    s = 1.0 + xs                      # map [-1,1] -> [0,2]
    ps = ws * (s / 2.0)               # ds Jacobian 1, density s/2
    if definition == "ian_switching":
        xm, wm = np.polynomial.legendre.leggauss(int(n_mu))
        for k, a in zip(d2v, A):
            r2 = a * a + (ell * s[:, None]) ** 2 + 2.0 * a * ell * s[:, None] * xm[None, :]
            f = switching_weight(np.sqrt(np.maximum(r2, 0.0)), r0)
            out[k] = float(ps @ (f @ (wm / 2.0)))
    else:
        # the mu integral of the indicator is exact; the s integrand has kinks
        # where the clip saturates, so integrate over s with composite panels
        out[d2v] = kernel_weights_step_composite(a_c, ell, d2v, r0)
    return out


def kernel_weights_step_composite(a_c: float, ell: float, d2v: np.ndarray, r0: float = R0_NM,
                                  n_panels: int = 400, order: int = 8) -> np.ndarray:
    """Step-kernel weights with composite Gauss-Legendre over s (handles the clip kinks)."""
    xs, ws = np.polynomial.legendre.leggauss(order)
    edges = np.linspace(0.0, 2.0, n_panels + 1)
    mids = 0.5 * (edges[1:] + edges[:-1]); half = 0.5 * np.diff(edges)
    s = (mids[:, None] + half[:, None] * xs[None, :]).ravel()
    w = (half[:, None] * ws[None, :]).ravel() * (s / 2.0)
    res = []
    for d2 in d2v:
        a = a_c * math.sqrt(float(d2))
        mu_star = (r0 * r0 - a * a - (ell * s) ** 2) / (2.0 * a * ell * s)
        res.append(float(w @ np.clip((mu_star + 1.0) / 2.0, 0.0, 1.0)))
    return np.array(res)


def kernel_spec(definition: str, a_c: float, ell: float, s_loc: int,
                d2_max: int = DEFAULT_D2_MAX, r0: float = R0_NM) -> Dict[str, object]:
    """JSON-safe description of a kernel, stored with every derived table / fit."""
    return dict(schema=SCHEMA, definition=definition, md_definition=MD_DEFINITIONS[definition],
                a_c_nm=float(a_c), ell_nm=float(ell), s_loc=int(s_loc), d2_max=int(d2_max),
                r0_nm=float(r0), quadrature="gauss-legendre (s: density s/2 on [0,2]; mu uniform)")


def legacy_equivalent_weights(d2_max: int = DEFAULT_D2_MAX) -> np.ndarray:
    """K = 1 at d^2 = 1 and 0 elsewhere: with s_loc = 2 and a deterministic N-1
    local term this reproduces the legacy mapping C_MD = (N-1) + m exactly."""
    w = np.zeros(int(d2_max) + 1); w[1] = 1.0
    return w


# ---------------------------------------------------------------------------
# Periodic box, many chains
# ---------------------------------------------------------------------------

def multichain_pair_d2_histogram(coords_unwrapped: np.ndarray, box_size: int,
                                 sep_edges: Sequence[int] = DEFAULT_SEP_EDGES,
                                 d2_max: int = DEFAULT_D2_MAX) -> Dict[str, np.ndarray]:
    """(S, M, N, 3) unwrapped coordinates in a periodic box of side L.

    Returns intra counts (S, n_classes, n_d2) summed over chains (self-image pairs
    included as intrachain), intra_by_chain (S, M, n_classes, n_d2), and inter
    counts (S, n_d2) of globally unique interchain pairs, all by minimum-image d^2.
    """
    X = np.asarray(coords_unwrapped)
    if X.ndim == 3:
        X = X[None]
    if X.ndim != 4 or X.shape[3] != 3:
        raise ValueError(f"coords must be (S, M, N, 3), got {X.shape}")
    L = int(box_size)
    need = min_box_for_d2(d2_max)
    if L < need:
        raise ValueError(f"box_size {L} < {need}: minimum image is ambiguous for d2_max={d2_max}")
    S, M, N, _ = X.shape
    G = M * N
    d2v = representable_d2(d2_max)
    lut = np.full(int(d2_max) + 1, -1, dtype=np.int64); lut[d2v] = np.arange(d2v.size)
    nc, nd = len(sep_edges), d2v.size
    gi, gj = np.triu_indices(G, k=1)
    ci, cj = gi // N, gj // N
    same = ci == cj
    sep = np.abs(gi % N - gj % N)
    cls = np.where(same, _class_index(sep, sep_edges), -1)
    intra = np.zeros((S, nc, nd), dtype=np.int64)
    by_chain = np.zeros((S, M, nc, nd), dtype=np.int64)
    inter = np.zeros((S, nd), dtype=np.int64)
    half = L // 2
    for s in range(S):
        W = np.mod(X[s].reshape(G, 3).astype(np.int64), L)
        lin = (W[:, 0] * L + W[:, 1]) * L + W[:, 2]
        if np.unique(lin).size != G:
            raise ValueError(f"snapshot {s}: double occupancy after wrapping")
        d = (W[gj] - W[gi] + half) % L - half
        d2 = (d * d).sum(-1)
        inr = (d2 >= 1) & (d2 <= d2_max)
        k = np.where(inr, lut[np.minimum(d2, d2_max)], 0)
        sel = inr & same & (cls >= 0)
        np.add.at(by_chain[s], (ci[sel], cls[sel], k[sel]), 1)
        sel_e = inr & ~same
        inter[s] = np.bincount(k[sel_e], minlength=nd)
    intra[:] = by_chain.sum(1)
    return {"intra": intra, "intra_by_chain": by_chain, "inter": inter, "d2_values": d2v,
            "sep_edges": np.asarray(sep_edges, dtype=np.int64), "box_size": L}
