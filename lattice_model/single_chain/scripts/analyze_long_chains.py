#!/usr/bin/env python3
"""Summarize long-chain REMD predictions (run_chain_length_transfer.py runs without a target).

Input: one or more transfer output directories, typically one per chain length,
each made with ``--save-configurations`` and the same fit labels, e.g.

    python analyze_long_chains.py --run-dir long/N199_hs --run-dir long/N500_hs \
        --run-dir long/N1000_hs --outdir long_analysis

Per (N, fit, T), averaged over seeds (seed SD reported):
  rg_nm, ree_nm           from the sampler's run_results.csv (all post-burn-in samples)
  rg2_over_N_nm2          <Rg^2>/N: curves for different N cross near the theta point
  contacts_per_bead       lattice m / N
  chi_m                   Var(m)/N, the contact-number susceptibility; its peak in T is
                          the collapse temperature T_c(N).  (Var(E)/T^2 is not used:
                          with a T-dependent u = b(T) m it is b^2 Var(m), not a heat capacity.)
  C_md_yagasaki, C_md_ian MD-equivalent contact counts (pairstat observable) from saved
                          configurations, using the fit summary's kernel geometry; the Ian
                          definition adds lam * n_loc (training local term).  Means only.
  rh_nm                   Kirkwood hydrodynamic radius, 1/R_h = (1/N^2) sum_{i != j} <1/r_ij>,
                          lattice distances times rg_scale (bead size not included).
Per (fit, N): T_c from the chi_m peak.  Per fit and adjacent N pair: the temperature
where the <Rg^2>/N curves cross.  For hs fits: T_theta = h / (s - beta_theta), the
N -> infinity collapse of an ISAW with -b(T) = beta_theta (default 0.269, simple cubic).

Outputs (in --outdir): long_chain_by_temperature.csv, long_chain_by_N.csv,
rg2N_crossings.csv, long_chain_<fit>.png.  Temperatures outside the run ladder
(280-360 K in production) are never extrapolated.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pairstat_common as pc  # noqa: E402
from pairstat_common import ps  # noqa: E402
from pairstat_transfer import resolve_spec  # noqa: E402

BETA_THETA = 0.269
PAIR_BUDGET = 4_000_000      # (snapshots x pairs) per block in the O(N^2) observables


def read_csv(path: Path) -> List[Dict[str, float]]:
    with open(path) as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def write_csv(path: Path, rows: List[Dict]) -> None:
    keys = list(rows[0]) if rows else []
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def kirkwood_inverse_sum(X: np.ndarray) -> np.ndarray:
    """sum_{i<j} 1/|r_i - r_j| per configuration (lattice units); X is (S, N, 3)."""
    S, N, _ = X.shape
    i, j = np.triu_indices(N, k=1)
    out = np.empty(S)
    block = max(1, PAIR_BUDGET // i.size)
    Xi = X.astype(np.int64)
    for s0 in range(0, S, block):
        b = Xi[s0:s0 + block]
        d2 = ((b[:, i, :] - b[:, j, :]) ** 2).sum(-1)
        out[s0:s0 + b.shape[0]] = (1.0 / np.sqrt(d2)).sum(1)
    return out


def md_contacts(X: np.ndarray, spec: Dict, lam: float, N: int) -> float:
    """Mean MD-equivalent contact count: <sum_{|i-j|>=s_long} K(d^2)> + lam * n_loc."""
    K = pc.kernel_weight_vector(spec)
    s_long = pc.long_range_min_sep(spec)
    npairs = max(1, (N - s_long) * (N - s_long + 1) // 2)
    c_long = ps.kernel_sum(X, K, s_long, block=max(1, PAIR_BUDGET // npairs))
    return float(c_long.mean() + lam * pc.n_local_pairs(N, spec))


def configuration_observables(h5: Path, summary: Optional[Dict], rg_scale: float, N: int,
                              max_snaps: int, do_rh: bool, do_md: bool) -> Dict[str, np.ndarray]:
    import h5py
    out: Dict[str, np.ndarray] = {}
    with h5py.File(h5, "r") as h:
        coords = h["snapshots/coordinates"]
        S, L = coords.shape[0], coords.shape[1]
        stride = max(1, int(math.ceil(S / max_snaps)))
        specs = {}
        if do_md and summary is not None and (summary.get("contact_observable") or {}).get("kernel"):
            lt = summary["contact_observable"].get("local_term") or {}
            for name, definition in (("C_md_yagasaki", "yagasaki_step"), ("C_md_ian", "ian_switching")):
                spec = resolve_spec(summary, definition, None, None, None)
                n_loc = pc.n_local_pairs(N, spec)
                if n_loc > 0 and "lam_per_pair" not in lt:
                    continue    # no training local term: the Ian count is undefined
                specs[name] = (spec, float(lt.get("lam_per_pair", 0.0)) if n_loc > 0 else 0.0)
        for name in list(specs) + (["rh_nm"] if do_rh else []):
            out[name] = np.full(L, np.nan)
        for k in range(L):
            X = coords[::stride, k]
            for name, (spec, lam) in specs.items():
                out[name][k] = md_contacts(X, spec, lam, N)
            if do_rh:
                inv = kirkwood_inverse_sum(X).mean()          # sum over i<j
                out["rh_nm"][k] = rg_scale * N * N / (2.0 * inv)
    return out


def peak_temperature(T: np.ndarray, y: np.ndarray) -> float:
    """argmax with a parabolic refinement; NaN when the maximum is at the ladder edge."""
    k = int(np.nanargmax(y))
    if k == 0 or k == len(T) - 1:
        return float("nan")
    t0, t1, t2 = T[k - 1:k + 2]
    y0, y1, y2 = y[k - 1:k + 2]
    A = np.array([[t0 ** 2, t0, 1.0], [t1 ** 2, t1, 1.0], [t2 ** 2, t2, 1.0]])
    a, b, _ = np.linalg.solve(A, np.array([y0, y1, y2]))
    return float(-b / (2 * a)) if a < 0 else float(t1)


def crossings(T: np.ndarray, ya: np.ndarray, yb: np.ndarray) -> List[float]:
    """Temperatures where ya - yb changes sign (linear interpolation)."""
    d = ya - yb
    out = []
    for k in range(len(T) - 1):
        if d[k] == 0:
            out.append(float(T[k]))
        elif d[k] * d[k + 1] < 0:
            out.append(float(T[k] - d[k] * (T[k + 1] - T[k]) / (d[k + 1] - d[k])))
    return out


def theta_temperature(summary: Optional[Dict], beta_theta: float) -> float:
    if not summary or summary.get("model") != "hs":
        return float("nan")
    h, s = float(summary["params"]["h"]), float(summary["params"]["s"])
    return h / (s - beta_theta) if s > beta_theta else float("nan")


def analyze_run_dir(run_dir: Path, max_snaps: int, do_rh: bool, do_md: bool) -> List[Dict]:
    man = json.load(open(run_dir / "comparison_manifest.json"))
    N = int(man["evaluation_N"])
    rows = []
    for fit in man["fit_summaries"]:
        label = fit["label"]
        path = Path(fit["path"])
        summary = json.load(open(path)) if path.is_file() else None
        if summary is None:
            print(f"  [{run_dir.name}] {label}: fit summary {path} not found; no MD contacts / T_theta")
        rg_scale = float(fit["rg_scale_used"])
        per_seed = []
        for seed in man["seeds"]:
            d = run_dir / f"fit_{label}" / f"seed_{seed}"
            res = read_csv(d / "run_results.csv")
            T = np.array([r["T"] for r in res])
            q = dict(rg_nm=np.array([r["Rg_mean"] for r in res]),
                     ree_nm=np.sqrt([r["Ree2_mean"] for r in res]),
                     rg2_over_N_nm2=np.array([r["Rg2_mean"] for r in res]) / N,
                     contacts_per_bead=np.array([r["C_mean"] for r in res]) / N,
                     chi_m=np.array([r["C_std"] ** 2 for r in res]) / N)
            h5 = d / "run_configurations.h5"
            if (do_rh or do_md) and h5.is_file():
                q.update(configuration_observables(h5, summary, rg_scale, N, max_snaps, do_rh, do_md))
            per_seed.append(q)
        keys = list(per_seed[0])
        for k, t in enumerate(T):
            row = dict(N=N, fit=label, model=fit["model"], fit_chain_length=fit.get("fit_chain_length"),
                       T=float(t), n_seeds=len(per_seed))
            for key in keys:
                v = np.array([p[key][k] for p in per_seed if key in p])
                row[key] = float(np.mean(v))
                row[key + "_seed_sd"] = float(np.std(v, ddof=1)) if v.size > 1 else float("nan")
            if "rh_nm" in row:
                row["rg_over_rh"] = row["rg_nm"] / row["rh_nm"]
            row["T_theta_hs"] = theta_temperature(summary, ARGS.beta_theta)
            rows.append(row)
        print(f"  [{run_dir.name}] N={N} {label}: {len(per_seed)} seeds, {len(T)} temperatures")
    return rows


def plot(rows: List[Dict], label: str, outdir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sel = [r for r in rows if r["fit"] == label]
    Ns = sorted({r["N"] for r in sel})
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for N in Ns:
        rr = sorted((r for r in sel if r["N"] == N), key=lambda r: r["T"])
        T = [r["T"] for r in rr]
        for a, key in zip(ax, ("rg_nm", "rg2_over_N_nm2", "chi_m")):
            a.errorbar(T, [r[key] for r in rr], yerr=[r[key + "_seed_sd"] for r in rr], label=f"N={N}",
                       capsize=2)
    t_theta = sel[0]["T_theta_hs"]
    for a, yl in zip(ax, ("Rg (nm)", "<Rg^2>/N (nm^2)", "Var(m)/N")):
        a.set_xlabel("T (K)"); a.set_ylabel(yl)
        if math.isfinite(t_theta):
            a.axvline(t_theta, color="k", ls=":", lw=1)
    ax[0].legend(fontsize=8)
    ax[1].set_title(f"{label}" + (f"   (dotted: T_theta = {t_theta:.1f} K)" if math.isfinite(t_theta) else ""),
                    fontsize=9)
    fig.tight_layout()
    fig.savefig(outdir / f"long_chain_{label}.png", dpi=130)
    plt.close(fig)


def main(argv=None) -> int:
    global ARGS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, action="append", required=True)
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--max-snapshots-per-lane", type=int, default=200,
                    help="subsample saved configurations for R_h and MD contacts (O(N^2) each)")
    ap.add_argument("--no-rh", action="store_true")
    ap.add_argument("--no-md-contacts", action="store_true")
    ap.add_argument("--beta-theta", type=float, default=BETA_THETA)
    ap.add_argument("--no-plots", action="store_true")
    ARGS = a = ap.parse_args(argv)
    a.outdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for d in a.run_dir:
        rows += analyze_run_dir(d, a.max_snapshots_per_lane, not a.no_rh, not a.no_md_contacts)
    write_csv(a.outdir / "long_chain_by_temperature.csv", rows)
    by_N, cross = [], []
    for label in sorted({r["fit"] for r in rows}):
        sel = [r for r in rows if r["fit"] == label]
        curves = {}
        for N in sorted({r["N"] for r in sel}):
            rr = sorted((r for r in sel if r["N"] == N), key=lambda r: r["T"])
            T = np.array([r["T"] for r in rr])
            curves[N] = (T, np.array([r["rg2_over_N_nm2"] for r in rr]))
            by_N.append(dict(fit=label, N=N, T_c_chi_peak=peak_temperature(T, np.array([r["chi_m"] for r in rr])),
                             chi_m_max=max(r["chi_m"] for r in rr), T_theta_hs=rr[0]["T_theta_hs"],
                             T_min=float(T.min()), T_max=float(T.max())))
        Ns = sorted(curves)
        for N1, N2 in zip(Ns[:-1], Ns[1:]):
            (T1, y1), (T2, y2) = curves[N1], curves[N2]
            if T1.shape == T2.shape and np.allclose(T1, T2):
                xs = crossings(T1, y1, y2)
            else:
                print(f"  {label}: N={N1} and N={N2} use different ladders; no crossing computed")
                xs = []
            cross.append(dict(fit=label, N1=N1, N2=N2, n_crossings=len(xs),
                              T_cross=(xs[0] if xs else float("nan")),
                              all_crossings=";".join(f"{x:.2f}" for x in xs),
                              T_theta_hs=by_N[-1]["T_theta_hs"]))
        if not a.no_plots:
            plot(rows, label, a.outdir)
    write_csv(a.outdir / "long_chain_by_N.csv", by_N)
    write_csv(a.outdir / "rg2N_crossings.csv", cross)
    for r in by_N:
        print(f"{r['fit']:>12s} N={r['N']:5d}  T_c(chi peak)={r['T_c_chi_peak']:7.2f} K   T_theta(hs)={r['T_theta_hs']:7.2f} K")
    for r in cross:
        print(f"{r['fit']:>12s} Rg^2/N crossing N={r['N1']}/{r['N2']}: {r['all_crossings'] or 'none in ladder'}")
    print(f"wrote {a.outdir}")
    return 0


ARGS = None

if __name__ == "__main__":
    raise SystemExit(main())
