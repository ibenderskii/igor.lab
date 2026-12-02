#!/usr/bin/env python3
"""
Re-space a multichain REMD temperature ladder so that every neighbouring pair has
the same predicted swap acceptance.

Input is either one or more ``*_swap_rates.csv`` files written by
``multichain_config_io.save_swap_csv`` for independent seeds of the SAME ladder,
or a post-burn-in window of one run, ``--window CK_A CK_B`` (two checkpoint NPZs;
the counts used are B - A).  Only the integer proposal/acceptance columns are
read -- never the rounded ``rate`` column.

Math
----
Pooling.  For pair j, a_j = sum_f acc_fj / sum_f prop_fj over the files f.  With
k >= 2 files the Pearson binomial-homogeneity statistic

    chi2_j = sum_f (acc_fj - prop_fj a_j)^2 / (prop_fj a_j (1 - a_j)),   k-1 dof,

flags pairs whose seeds disagree (p < 0.01): the pooled a_j is then suspect
(e.g. a seed stuck in a different phase).  The survival function is
Q(dof/2, chi2/2), the regularized upper incomplete gamma, evaluated with its power
series for x < s + 1 and the modified-Lentz continued fraction otherwise
(Numerical Recipes gser/gcf) -- no scipy.

Clamping.  a_j is clamped into [1/(2 n_j), 1 - 1/(2 n_j)] (n_j pooled proposals),
half a count away from 0 and n_j, so a_j = 0 or 1 still give a finite, positive
length.

Thermodynamic length (``--metric erfc``, default).  If the energy distributions
at two temperatures are Gaussian with the same width sigma, then
X = (beta_lo - beta_hi)(E_lo - E_hi) ~ N(-m, 2m) with m = (sigma dbeta)^2, and the
Metropolis swap acceptance is <min(1, e^X)> = erfc(sigma |dbeta| / 2).  Hence the
pair length ds_j = sigma |dbeta| = 2 erfcinv(a_j), and a pair of length ds has
predicted acceptance erfc(ds / 2).  ds is additive along the ladder (it
discretises the thermodynamic length int sigma(beta) dbeta).  erfcinv is computed
by bisection on math.erfc down to one ulp.

``--metric sqrt-ln-a`` is the heuristic ds_j = sqrt(-ln a_j), predicted
a = exp(-ds^2).  It matches the large-gap tail of the Gaussian result up to a
prefactor but is NOT additive for closely spaced pairs (there -ln a ~ |dbeta|).

Re-spacing.  s_0 = 0, s_k = sum_{j<k} ds_j on the original ladder, with s(T)
piecewise-linear in ln T between ladder points (strictly increasing since every
ds_j > 0).  The n-lane ladder maps the targets t_i = i S/(n-1), S = s(Tmax),
through the exact inverse of that map (piecewise-linear from s to ln T), with the
endpoints set to exactly the original Tmin and Tmax.  Every new pair then has
length S/(n-1) and predicted acceptance predicted_acceptance(S/(n-1)).

Usage
-----
    python optimize_ladder.py run_s*_swap_rates.csv --n-lanes 24 --out-npz ladder.npz
    python optimize_ladder.py --window ck_000500.npz ck_002000.npz --target-acceptance 0.3

The ``--temps`` line of the output (or the ``temps`` key of ``--out-npz``, read by
``remd_multichain --temps-from-npz``) is the new ladder.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from typing import List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

METRICS = ("erfc", "sqrt-ln-a")
CSV_HEADER = ["pair", "T_lo", "T_hi", "proposals", "acceptances", "rate"]
SUMMARY_KEYS = ("M", "N", "L", "model", "params", "lambda_intra", "lambda_inter",
                "kappa_bend", "cooperativity")
CHECKPOINT_KEYS = ("swap_props", "swap_accs", "temperatures", "next_cycle")
REL_TOL = 1e-9
CHI2_ALPHA = 0.01
_CSV_SUFFIX = "_swap_rates.csv"


class LadderError(ValueError):
    """Input problem that makes the ladder optimisation meaningless."""


def _warn(msg: str) -> None:
    print(f"WARNING: {msg}", file=sys.stderr)


def _same(x, y, rtol: float = REL_TOL) -> bool:
    """Same shape and |x - y| <= rtol * max(|x|, |y|) elementwise."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return x.shape == y.shape and bool(
        np.all(np.abs(x - y) <= rtol * np.maximum(np.abs(x), np.abs(y))))


def _check_ladder(Ts: np.ndarray, where: str) -> np.ndarray:
    Ts = np.asarray(Ts, dtype=float)
    if Ts.ndim != 1 or Ts.size < 2 or not np.all(np.isfinite(Ts)) or not np.all(Ts > 0) \
            or not np.all(np.diff(Ts) > 0):
        raise LadderError(f"{where}: temperatures must be >= 2 finite, positive, "
                          f"strictly increasing values")
    return Ts


# ----------------------------------------------------------------------------- input

def read_swap_csv(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read a ``*_swap_rates.csv``; return ``(Ts, proposals, acceptances)``.

    ``Ts`` (nT,) is rebuilt from the T_lo/T_hi columns, which must chain
    (T_hi[k] == T_lo[k+1]); the counts are int64 arrays of shape (nT-1,).
    """
    with open(path, newline="") as fh:
        rows = [r for r in csv.reader(fh) if r]
    if not rows or [c.strip() for c in rows[0]] != CSV_HEADER:
        raise LadderError(f"{path}: header must be {','.join(CSV_HEADER)}")
    body = rows[1:]
    if not body:
        raise LadderError(f"{path}: no pairs")
    try:
        pair = [int(r[0]) for r in body]
        lo = np.array([float(r[1]) for r in body])
        hi = np.array([float(r[2]) for r in body])
        props = np.array([int(r[3]) for r in body], dtype=np.int64)
        accs = np.array([int(r[4]) for r in body], dtype=np.int64)
    except (ValueError, IndexError) as exc:
        raise LadderError(f"{path}: malformed row ({exc})") from exc
    if pair != list(range(len(body))):
        raise LadderError(f"{path}: pair column must be 0..{len(body) - 1} in order")
    if not _same(hi[:-1], lo[1:]):
        raise LadderError(f"{path}: T_hi[k] != T_lo[k+1], not a contiguous ladder")
    return _check_ladder(np.append(lo, hi[-1]), path), props, accs


def read_window(path_a: str, path_b: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Counts accumulated between two checkpoints of one run: ``(Ts, dprop, dacc)``."""
    def load(path):
        with np.load(path, allow_pickle=False) as z:
            missing = [k for k in CHECKPOINT_KEYS if k not in z.files]
            if missing:
                raise LadderError(f"{path}: checkpoint lacks keys {missing}")
            Ts = _check_ladder(z["temperatures"], path)
            props = np.asarray(z["swap_props"], dtype=np.int64)
            accs = np.asarray(z["swap_accs"], dtype=np.int64)
            if props.shape != (Ts.size - 1,) or accs.shape != props.shape:
                raise LadderError(f"{path}: swap_props/swap_accs must have shape "
                                  f"({Ts.size - 1},)")
            return Ts, props, accs, int(z["next_cycle"])

    Ta, pa, aa, ca = load(path_a)
    Tb, pb, ab, cb = load(path_b)
    if not _same(Ta, Tb):
        raise LadderError("--window checkpoints have different temperature ladders")
    if cb <= ca:
        raise LadderError(f"--window needs next_cycle(B) > next_cycle(A), got {cb} <= {ca}")
    dp, da = pb - pa, ab - aa
    if np.any(dp < 0) or np.any(da < 0) or np.any(da > dp):
        raise LadderError("--window: swap counters do not grow from A to B "
                          "(not two checkpoints of the same run?)")
    return Ta, dp, da


def _summary_path(csv_path: str) -> Optional[str]:
    if not csv_path.endswith(_CSV_SUFFIX):
        return None
    return csv_path[:-len(_CSV_SUFFIX)] + "_run_summary.json"


def check_run_summaries(csv_paths: Sequence[str]) -> None:
    """Require equal SUMMARY_KEYS values across the sibling ``*_run_summary.json``.

    A key missing from a summary is skipped for that file; a missing summary only
    warns (its run cannot be checked).
    """
    ref = {}  # key -> (value, summary path)
    for path in csv_paths:
        spath = _summary_path(path)
        if spath is None or not os.path.isfile(spath):
            _warn(f"no run summary for {path} (expected {spath}); its model/box "
                  f"settings are not cross-checked")
            continue
        with open(spath) as fh:
            summary = json.load(fh)
        for key in SUMMARY_KEYS:
            if key not in summary:
                continue
            if key in ref and ref[key][0] != summary[key]:
                raise LadderError(f"run summaries disagree on {key!r}: {ref[key][0]!r} "
                                  f"({ref[key][1]}) vs {summary[key]!r} ({spath})")
            ref.setdefault(key, (summary[key], spath))


# ----------------------------------------------------------------------------- statistics

def chi2_sf(x: float, dof: int) -> float:
    """P(chi^2_dof > x) = Q(dof/2, x/2), the regularized upper incomplete gamma.

    Power series for P when x < s + 1 (then Q = 1 - P is not small), otherwise the
    modified-Lentz continued fraction for Q (Numerical Recipes gser / gcf).
    """
    if dof < 1:
        raise ValueError("dof must be >= 1")
    s, x = 0.5 * dof, 0.5 * float(x)
    if x <= 0.0:
        return 1.0
    log_pref = -x + s * math.log(x) - math.lgamma(s)
    if x < s + 1.0:
        term = total = 1.0 / s
        ap = s
        for _ in range(10000):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-16:
                break
        return max(0.0, 1.0 - total * math.exp(log_pref))
    tiny = 1e-300
    b = x + 1.0 - s
    c, d = 1.0 / tiny, 1.0 / b
    h = d
    for i in range(1, 10000):
        an = -i * (i - s)
        b += 2.0
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        h *= d * c
        if abs(d * c - 1.0) < 1e-16:
            break
    return math.exp(log_pref) * h


class Pooled(NamedTuple):
    prop: np.ndarray    # pooled proposals per pair (int64)
    acc: np.ndarray     # pooled acceptances per pair (int64)
    a: np.ndarray       # acc / prop, unclamped
    chi2: np.ndarray    # binomial-homogeneity statistic (zeros for one file)
    dof: int            # k - 1
    pvalue: np.ndarray  # chi2_sf(chi2, dof) (ones for one file)


def pool(props, accs) -> Pooled:
    """Pool (k, nP) per-file counts (a single (nP,) row is accepted) per pair."""
    P = np.atleast_2d(np.asarray(props, dtype=np.int64))
    A = np.atleast_2d(np.asarray(accs, dtype=np.int64))
    if P.shape != A.shape or P.ndim != 2:
        raise LadderError(f"proposal/acceptance shapes differ: {P.shape} vs {A.shape}")
    if np.any(P <= 0):
        bad = sorted(set(np.nonzero(P <= 0)[1].tolist()))
        raise LadderError(f"pairs {bad} have proposals == 0 (or negative); "
                          f"their acceptance is unknown")
    if np.any(A < 0) or np.any(A > P):
        raise LadderError("acceptances must lie in [0, proposals]")
    prop, acc = P.sum(axis=0), A.sum(axis=0)
    a = acc / prop
    k = P.shape[0]
    chi2, pval = np.zeros(a.shape), np.ones(a.shape)
    if k >= 2:
        var = P * (a * (1.0 - a))
        with np.errstate(divide="ignore", invalid="ignore"):
            chi2 = np.where(var > 0, (A - P * a) ** 2 / var, 0.0).sum(axis=0)
        pval = np.array([chi2_sf(x, k - 1) for x in chi2])
    return Pooled(prop, acc, a, chi2, k - 1, pval)


def clamp_acceptance(a, prop) -> Tuple[np.ndarray, np.ndarray]:
    """Clamp a into [1/(2 prop), 1 - 1/(2 prop)]; return (clamped, changed indices)."""
    a = np.asarray(a, dtype=float)
    lo = 0.5 / np.asarray(prop, dtype=float)
    out = np.clip(a, lo, 1.0 - lo)
    return out, np.nonzero(out != a)[0]


# ----------------------------------------------------------------------------- metric

def erfcinv(y: float) -> float:
    """Inverse of math.erfc on (0, 2) by bisection, converged to one ulp."""
    y = float(y)
    if not 0.0 < y < 2.0:
        raise ValueError(f"erfcinv domain is (0, 2), got {y!r}")
    if y > 1.0:
        return -erfcinv(2.0 - y)
    if y == 1.0:
        return 0.0
    lo, hi = 0.0, 1.0
    while math.erfc(hi) > y:  # erfc decreasing; erfc(32) == 0.0 ends the loop
        lo, hi = hi, 2.0 * hi
    for _ in range(2000):
        mid = 0.5 * (lo + hi)
        if mid <= lo or mid >= hi:
            break
        if math.erfc(mid) > y:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _check_metric(metric: str) -> None:
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}, got {metric!r}")


def thermodynamic_lengths(a, metric: str = "erfc") -> np.ndarray:
    """Pair lengths ds from acceptances a in (0, 1]: 2 erfcinv(a) or sqrt(-ln a)."""
    _check_metric(metric)
    a = np.asarray(a, dtype=float)
    if not np.all((a > 0.0) & (a <= 1.0)):
        raise ValueError("acceptances must lie in (0, 1] (clamp first)")
    if metric == "erfc":
        return np.array([2.0 * erfcinv(x) for x in a.ravel()]).reshape(a.shape)
    return np.sqrt(-np.log(a))


def predicted_acceptance(ds, metric: str = "erfc") -> np.ndarray:
    """Acceptance of a pair of length ds: erfc(ds / 2) or exp(-ds^2)."""
    _check_metric(metric)
    ds = np.asarray(ds, dtype=float)
    if metric == "erfc":
        return np.array([math.erfc(0.5 * x) for x in ds.ravel()]).reshape(ds.shape)
    return np.exp(-ds ** 2)


# ----------------------------------------------------------------------------- ladder

def _cumulative(Ts, ds) -> Tuple[np.ndarray, np.ndarray]:
    lnT = np.log(_check_ladder(Ts, "ladder"))
    ds = np.asarray(ds, dtype=float)
    if ds.shape != (lnT.size - 1,):
        raise ValueError(f"ds must have shape ({lnT.size - 1},), got {ds.shape}")
    if not np.all(np.isfinite(ds) & (ds > 0)):
        raise ValueError("every pair length ds must be finite and > 0")
    return lnT, np.concatenate(([0.0], np.cumsum(ds)))


def length_at(Ts, ds, T) -> np.ndarray:
    """s(T): cumulative length, piecewise-linear in ln T between ladder points."""
    lnT, s = _cumulative(Ts, ds)
    return np.interp(np.log(np.asarray(T, dtype=float)), lnT, s)


def optimize_ladder(Ts, ds, n_lanes: int) -> np.ndarray:
    """n_lanes temperatures at equal thermodynamic-length spacing S/(n_lanes-1).

    Exact inverse of the piecewise-linear (in ln T) map s(T); endpoints are exactly
    the original Tmin and Tmax.
    """
    n = int(n_lanes)
    if n < 2:
        raise ValueError("n_lanes must be >= 2")
    Ts = np.asarray(Ts, dtype=float)
    lnT, s = _cumulative(Ts, ds)
    new = np.exp(np.interp(np.arange(n) * (s[-1] / (n - 1)), s, lnT))
    new[0], new[-1] = Ts[0], Ts[-1]
    if not np.all(np.diff(new) > 0):
        raise ValueError("optimised ladder is not strictly increasing "
                         "(n_lanes too large for float resolution)")
    return new


def lanes_for_target(S: float, target: float, metric: str = "erfc") -> int:
    """Fewest lanes n >= 2 whose uniform spacing S/(n-1) predicts acceptance >= target."""
    if not 0.0 < target < 1.0:
        raise ValueError("target acceptance must lie in (0, 1)")
    ds_t = float(thermodynamic_lengths([target], metric)[0])
    gaps = max(1, int(math.ceil(S / ds_t)))
    while gaps > 1 and predicted_acceptance(S / (gaps - 1), metric) >= target:
        gaps -= 1
    return gaps + 1


# ----------------------------------------------------------------------------- CLI

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="optimize_ladder.py",
        description="Equal-acceptance REMD temperature ladder from measured swap counts.")
    p.add_argument("csvs", nargs="*", metavar="SWAP_CSV",
                   help="*_swap_rates.csv files of the same ladder (independent seeds)")
    p.add_argument("--window", nargs=2, metavar=("CK_A", "CK_B"),
                   help="use the swap counts between two checkpoints of one run "
                        "(instead of CSVs)")
    p.add_argument("--metric", choices=METRICS, default="erfc")
    p.add_argument("--n-lanes", type=int, default=None,
                   help="lanes of the new ladder (default: the --target-acceptance "
                        "lane count if given, else the original count)")
    p.add_argument("--target-acceptance", type=float, default=None,
                   help="report the lanes needed for predicted acceptance >= this")
    p.add_argument("--out-npz", default=None, help="write np.savez(PATH, temps=...)")
    p.add_argument("--out-csv", default=None, help="write the predicted new-ladder pairs")
    return p


def _fmt_list(idx, values, fmt) -> str:
    return ", ".join(f"{int(j)} ({fmt.format(v)})" for j, v in zip(idx, values))


def _run(args) -> int:
    if bool(args.csvs) == bool(args.window):
        raise LadderError("give either one or more *_swap_rates.csv files or exactly "
                          "one --window CK_A CK_B pair (not both, not neither)")
    if args.window:
        Ts, P, A = read_window(*args.window)
        P, A = P[None, :], A[None, :]
        source = f"window {args.window[0]} -> {args.window[1]}"
    else:
        data = [read_swap_csv(path) for path in args.csvs]
        Ts = data[0][0]
        for path, (T, _, _) in zip(args.csvs[1:], data[1:]):
            if not _same(T, Ts):
                raise LadderError(f"{path} has a different ladder than {args.csvs[0]} "
                                  f"(T_lo/T_hi must agree within {REL_TOL:g} relative)")
        check_run_summaries(args.csvs)
        P = np.stack([d[1] for d in data])
        A = np.stack([d[2] for d in data])
        source = f"{len(data)} swap CSV file(s)"

    pooled = pool(P, A)
    if pooled.dof >= 1:
        bad = np.nonzero(pooled.pvalue < CHI2_ALPHA)[0]
        if bad.size:
            _warn(f"seeds disagree (binomial homogeneity chi^2, {pooled.dof} dof, "
                  f"p < {CHI2_ALPHA:g}) for pairs: "
                  f"{_fmt_list(bad, pooled.pvalue[bad], 'p={:.3g}')}")
    a, clamped = clamp_acceptance(pooled.a, pooled.prop)
    if clamped.size:
        _warn(f"acceptance clamped into [1/(2 prop), 1 - 1/(2 prop)] for pairs: "
              f"{_fmt_list(clamped, pooled.a[clamped], 'a={:g}')}")
    ds = thermodynamic_lengths(a, args.metric)
    S = float(ds.sum())

    print(f"# {source}, {Ts.size} lanes, metric = {args.metric}")
    print(f"{'pair':>4} {'T_lo':>12} {'T_hi':>12} {'proposals':>11} {'acceptances':>11} "
          f"{'a':>9} {'ds':>9}")
    for j in range(ds.size):
        print(f"{j:4d} {Ts[j]:12.6g} {Ts[j + 1]:12.6g} {int(pooled.prop[j]):11d} "
              f"{int(pooled.acc[j]):11d} {a[j]:9.6f} {ds[j]:9.6f}")
    if pooled.dof >= 1:
        print(f"homogeneity chi^2 ({pooled.dof} dof): max {pooled.chi2.max():.4g}, "
              f"min p {pooled.pvalue.min():.3g}")
    print(f"total thermodynamic length S = {S:.10g}")

    n = args.n_lanes
    if args.target_acceptance is not None:
        n_t = lanes_for_target(S, args.target_acceptance, args.metric)
        a_t = float(predicted_acceptance(S / (n_t - 1), args.metric))
        print(f"lanes needed for predicted acceptance >= {args.target_acceptance:g}: "
              f"{n_t} (predicted {a_t:.6f})")
        n = n_t if n is None else n
    n = Ts.size if n is None else n
    if n < 2:
        raise LadderError("--n-lanes must be >= 2")

    new = optimize_ladder(Ts, ds, n)
    ds_new = np.diff(length_at(Ts, ds, new))
    a_new = predicted_acceptance(ds_new, args.metric)
    print(f"new ladder: {n} lanes, ds = S/(n-1) = {S / (n - 1):.6g}, "
          f"predicted acceptance {float(predicted_acceptance(S / (n - 1), args.metric)):.6f}")
    print("--temps " + ",".join(repr(float(t)) for t in new))
    print(f"{'pair':>4} {'T_lo':>12} {'T_hi':>12} {'ds':>9} {'a_pred':>9}")
    for j in range(n - 1):
        print(f"{j:4d} {new[j]:12.6g} {new[j + 1]:12.6g} {ds_new[j]:9.6f} {a_new[j]:9.6f}")

    if args.out_npz:
        np.savez(args.out_npz, temps=new)
        print(f"Saved {args.out_npz}")
    if args.out_csv:
        with open(args.out_csv, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["pair", "T_lo", "T_hi", "ds", "predicted_acceptance"])
            for j in range(n - 1):
                w.writerow([j, repr(float(new[j])), repr(float(new[j + 1])),
                            repr(float(ds_new[j])), repr(float(a_new[j]))])
        print(f"Saved {args.out_csv}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return _run(args)
    except (ValueError, OSError) as exc:  # LadderError is a ValueError
        print(f"optimize_ladder: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
