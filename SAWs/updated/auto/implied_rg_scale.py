#!/usr/bin/env python3
"""Phase 7: recheck the Rg length scale under the MD-consistent contact observable.

For a FIXED kernel geometry (a_c, ell, s_loc), compute for every dataset the
contact-matched implied scale s(T) = <Rg>_MD / <Rg_lattice>(b*(T)), where b*
reproduces the MD mean contact count.  The local-pair mean lam is either taken
from a fit (``LABEL:...:LAM``) or profiled (omit LAM).  Reports, per dataset, the
mean scale, its CV and linear slope in T, and across chain lengths of the same
dataset family an effective exponent  d ln s / d ln N  (a constant unit gives 0).

Usage
-----
python implied_rg_scale.py --a-c 0.53 --ell 0.08 --s-loc 6 \
  --dataset ian30:pairstat/N30_condmeans.npz:remd_distributions_30mer.npz:ian_switching:0.96 \
  --dataset yag96:pairstat/N96_condmeans.npz:targets_yagasaki/yagasaki_96mer_T280-360_t500-1500ns.npz:yagasaki_step \
  --outdir scale_recheck
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calibrate_contact_kernel as ck  # noqa: E402
import pairstat_common as pc  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", action="append", required=True,
                    help="LABEL:condmeans.npz:target.npz:DEFINITION[:LAM]")
    ap.add_argument("--a-c", type=float, required=True)
    ap.add_argument("--ell", type=float, required=True)
    ap.add_argument("--s-loc", type=int, required=True)
    ap.add_argument("--tmin", type=float, default=280.0)
    ap.add_argument("--tmax", type=float, default=360.0)
    ap.add_argument("--outdir", type=Path, required=True)
    a = ap.parse_args()
    a.outdir.mkdir(parents=True, exist_ok=True)
    rows, summary = [], {}
    for item in a.dataset:
        parts = item.split(":")
        label, cm, tg, df = parts[:4]
        lam = float(parts[4]) if len(parts) > 4 else None
        d = ck.Dataset(label, Path(cm), Path(tg), df, a.tmin, a.tmax)
        if lam is None:
            r = d.evaluate(a.a_c, a.ell, a.s_loc)
        else:
            K = ck.cached_kernel(df, a.a_c, a.ell)
            spec = dict(definition=df, s_loc=a.s_loc, md_min_separation=int(
                ck.ps.MD_DEFINITIONS[df]["md_min_separation"]))
            s_long = pc.long_range_min_sep(spec); n_loc = pc.n_local_pairs(d.N, spec)
            cond = (d.counts[:, d.sep_edges >= s_long, :].sum(1) * K[d.d2v][None, :]).sum(1)
            c_b = d.W @ cond; o = np.argsort(c_b)
            tgt = d.C - lam * n_loc
            s = d.R / np.interp(tgt, c_b[o], d.rg_b[o])
            s[(tgt < c_b.min()) | (tgt > c_b.max())] = np.nan
            r = dict(cv=float(np.nanstd(s) / np.nanmean(s)), lam=lam, scale_mean=float(np.nanmean(s)),
                     scale=s.tolist(), n_loc=n_loc)
        s = np.asarray(r["scale"], dtype=float)
        slope = float(np.polyfit(d.temps, s, 1)[0]) if np.all(np.isfinite(s)) else float("nan")
        summary[label] = dict(N=d.N, definition=df, lam=r["lam"], n_loc=r.get("n_loc"),
                              scale_mean=r["scale_mean"], cv=r["cv"], slope_per_K=slope,
                              rel_change_over_window=float(slope * (d.temps.max() - d.temps.min()) / np.nanmean(s)))
        for T, v in zip(d.temps, s):
            rows.append(dict(dataset=label, N=d.N, definition=df, T=float(T), implied_scale=float(v)))
        print(f"{label}: N={d.N} scale={r['scale_mean']:.4f} CV={100 * r['cv']:.2f}% "
              f"change over window {100 * summary[label]['rel_change_over_window']:+.1f}% lam={r['lam']}")
    fam = {}
    for lab, s in summary.items():
        fam.setdefault(s["definition"], []).append((s["N"], s["scale_mean"]))
    expo = {}
    for df, pts in fam.items():
        if len(pts) >= 2:
            Ns, ss = np.log([p[0] for p in pts]), np.log([p[1] for p in pts])
            expo[df] = float(np.polyfit(Ns, ss, 1)[0])
            print(f"{df}: d ln(scale)/d ln(N) = {expo[df]:+.3f} over N={sorted(p[0] for p in pts)}")
    with open(a.outdir / "implied_scale_by_temperature.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump(dict(kernel=dict(a_c=a.a_c, ell=a.ell, s_loc=a.s_loc), datasets=summary,
                   scale_exponent_in_N=expo, legacy_rg_scale=0.46320503312590167),
              open(a.outdir / "implied_scale_summary.json", "w"), indent=2, default=float)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
