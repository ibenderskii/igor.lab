#!/usr/bin/env python3
"""Equilibration-v2 run reports from checkpoint files (no sampler state is touched).

``progress CKPT [CKPT_EARLIER]``
    Cycles done, total low->high->low round trips and walker temperature
    coverage (from the walker-lane history, the same analysis as the run
    diagnostics), swap rates over the whole run or, with an earlier checkpoint
    of the same run, over the window between the two, and the per-lane mean
    largest-cluster fraction over the post-burn-in records.  Use it to stop or
    extend a chain on target (e.g. >= 20 round trips).

``hysteresis CKPT_A CKPT_B``
    Compare two runs of the same system and ladder started differently (e.g.
    --init-state dispersed vs aggregated): per lane, the post-burn-in means of
    f_max (largest cluster fraction) and m_inter with autocorrelation-corrected
    standard errors (std / sqrt(ESS), Geyer ESS as in the diagnostics), and
    z = (mean_A - mean_B) / sqrt(se_A^2 + se_B^2).  A lane whose series is
    constant (an arrested lane, which the ESS of a constant series would hide)
    or whose ESS is below --min-ess is flagged FROZEN / LOW-ESS instead of being
    counted as agreement.

Both accept ``<prefix>_checkpoint.npz`` files (written with --checkpoint-every).
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import multichain_checkpoint as mcp  # noqa: E402
import remd_uniform_chain_2_new as remd  # noqa: E402


def _load(path):
    data = mcp.load_npz(path)
    if str(data.get("kind", np.array(""))[()]) != mcp.CHECKPOINT_KIND:
        raise SystemExit(f"{path}: not a multichain checkpoint")
    return data


def _series(data, lane, name):
    return np.asarray(data[mcp.lane_key(lane, name)], dtype=float)


def progress(ck, earlier=None, burnin_frac=0.6):
    Ts = np.asarray(ck["temperatures"], dtype=float)
    nT = Ts.size
    done = int(ck["next_cycle"])
    wh = np.asarray(ck["walker_lane_history"])
    start = 0 if earlier is None else int(earlier["next_cycle"])
    if not 0 <= start < done:
        raise SystemExit(f"earlier checkpoint (cycle {start}) is not before this one ({done})")
    # Round trips and coverage over the window [start, done): the whole run, or the
    # cycles since the earlier checkpoint (e.g. the second half of a pilot).
    walkers = [remd.analyze_walker_trajectory(wh[start:, w], nT) for w in range(nT)]
    trips = int(sum(w["n_round_trips_low"] for w in walkers))
    cover = [float(w["fraction_visited"]) for w in walkers]
    props = np.asarray(ck["swap_props"], dtype=float)
    accs = np.asarray(ck["swap_accs"], dtype=float)
    label = "whole run"
    if earlier is not None:
        props = props - np.asarray(earlier["swap_props"], dtype=float)
        accs = accs - np.asarray(earlier["swap_accs"], dtype=float)
        label = f"cycles {start}-{done}"
    with np.errstate(invalid="ignore", divide="ignore"):
        rates = accs / props
    print(f"cycles done {done} (of {int(ck['n_cycles_at_write'])} planned), "
          f"{nT} lanes, observable stride {int(ck['observable_stride'])}")
    print(f"round trips (low->high->low, all walkers, {label}) {trips}; walker temperature coverage "
          f"min {min(cover):.2f} median {float(np.median(cover)):.2f}")
    print(f"swap rates ({label}): min {np.nanmin(rates):.3f} at pair "
          f"{int(np.nanargmin(rates))} ({Ts[int(np.nanargmin(rates))]:.4g}-"
          f"{Ts[int(np.nanargmin(rates)) + 1]:.4g} K), median {np.nanmedian(rates):.3f}")
    print(f"{'lane':>4} {'T':>9} {'<f_max>':>8} {'<n_cl>':>7} {'records':>8}")
    for k in range(nT):
        lcf = _series(ck, k, "lcf_traj")
        ncl = _series(ck, k, "n_clusters_traj")
        s = int(math.floor(lcf.size * burnin_frac))
        print(f"{k:4d} {Ts[k]:9.4g} {lcf[s:].mean() if lcf.size > s else float('nan'):8.3f} "
              f"{ncl[s:].mean() if ncl.size > s else float('nan'):7.2f} {lcf.size - s:8d}")
    return {"cycles_done": done, "round_trips": trips, "min_coverage": min(cover),
            "swap_rates": rates}


def _mean_se(x):
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan"), float("nan"), 0.0, False
    ac = remd.integrated_autocorr_time(x)
    frozen = bool(np.ptp(x) == 0.0)
    ess = float(ac["ess"]) if np.isfinite(ac["ess"]) else 0.0
    se = float(np.std(x) / math.sqrt(ess)) if ess >= 1 else float("nan")
    return float(x.mean()), se, ess, frozen


def hysteresis(a, b, burnin_frac=0.6, min_ess=20.0, z_max=3.0):
    Ta, Tb = np.asarray(a["temperatures"]), np.asarray(b["temperatures"])
    if Ta.shape != Tb.shape or not np.allclose(Ta, Tb, rtol=1e-12, atol=0):
        raise SystemExit("the two runs use different temperature ladders")
    rows, bad = [], 0
    print(f"{'lane':>4} {'T':>8} | {'f_max A':>8} {'f_max B':>8} {'z':>6} | "
          f"{'m_inter A':>10} {'m_inter B':>10} {'z':>6} | flags")
    for k in range(Ta.size):
        line, flags = [], []
        for name in ("lcf_traj", "m_inter_traj"):
            stats = []
            for d in (a, b):
                x = _series(d, k, name)
                stats.append(_mean_se(x[int(math.floor(x.size * burnin_frac)):]))
            (ma, sa, ea, fa), (mb, sb, eb, fb) = stats
            z = (ma - mb) / math.sqrt(sa ** 2 + sb ** 2) if sa > 0 or sb > 0 else float("nan")
            if fa or fb:
                flags.append(f"FROZEN({name[:-5]}:{'A' if fa else ''}{'B' if fb else ''})")
            elif min(ea, eb) < min_ess:
                flags.append(f"LOW-ESS({name[:-5]}:{min(ea, eb):.0f})")
            elif abs(z) > z_max:
                flags.append(f"DISAGREE({name[:-5]})")
            line.append((ma, mb, z))
        bad += bool(flags)
        (fa_, fb_, zf), (ma_, mb_, zm) = line
        print(f"{k:4d} {Ta[k]:8.4g} | {fa_:8.3f} {fb_:8.3f} {zf:6.2f} | {ma_:10.1f} "
              f"{mb_:10.1f} {zm:6.2f} | {' '.join(flags)}")
        rows.append({"lane": k, "z_fmax": zf, "z_m_inter": zm, "flags": flags})
    print(f"{Ta.size - bad} of {Ta.size} lanes agree (|z| <= {z_max}, ESS >= {min_ess}, "
          f"not frozen)")
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("progress")
    p.add_argument("checkpoint")
    p.add_argument("earlier", nargs="?", default=None)
    p.add_argument("--burnin-frac", type=float, default=0.6)
    h = sub.add_parser("hysteresis")
    h.add_argument("checkpoint_a")
    h.add_argument("checkpoint_b")
    h.add_argument("--burnin-frac", type=float, default=0.6)
    h.add_argument("--min-ess", type=float, default=20.0)
    h.add_argument("--z-max", type=float, default=3.0)
    args = ap.parse_args(argv)
    if args.cmd == "progress":
        progress(_load(args.checkpoint), _load(args.earlier) if args.earlier else None,
                 args.burnin_frac)
    else:
        hysteresis(_load(args.checkpoint_a), _load(args.checkpoint_b), args.burnin_frac,
                   args.min_ess, args.z_max)
    return 0


if __name__ == "__main__":
    sys.exit(main())
