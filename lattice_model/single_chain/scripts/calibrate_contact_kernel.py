#!/usr/bin/env python3
"""Phase 3: calibrate the lattice->MD contact kernel geometry, Rg-free.

A lattice-to-nm length conversion must not depend on temperature (the guardrail
also used by analyze_rg_mapping.py).  For every kernel geometry (a_c, ell, s_loc)
and every dataset, the linear bias b*(T) at which the lattice reproduces the MD
mean contact count is found, and the implied scale

    s(T) = <Rg>_MD(T) / <Rg_lattice>(b*(T))

is computed.  The geometry is scored by the coefficient of variation of s(T)
over the in-window temperatures.  For datasets whose definition includes local
pairs (Ian: all pairs), the per-pair local mean lam is profiled out per dataset.
The Rg scale is an OUTPUT: agreement between chain lengths and datasets, and with
the independent 0.4632, is a check, not an input.

Only conditional means are needed because the bias acts on m alone:
<C_long>(b) = sum_m P0(m) e^{-b m} E[C_long | m] / Z.

Usage
-----
python calibrate_contact_kernel.py \
  --dataset ian30:pairstat/N30_condmeans.npz:remd_distributions_30mer.npz:ian_switching \
  --dataset ian44:pairstat/N44_condmeans.npz:remd_distributions_44mer.npz:ian_switching \
  --dataset ian60:pairstat/N60_condmeans.npz:remd_distributions_60mer.npz:ian_switching \
  --dataset yag48:pairstat/N48_condmeans.npz:targets_yagasaki/yagasaki_48mer_T280-360_t500-1500ns.npz:yagasaki_step \
  --dataset yag96:pairstat/N96_condmeans.npz:targets_yagasaki/yagasaki_96mer_T280-360_t500-1500ns.npz:yagasaki_step \
  --a-c 0.45:0.65:0.01 --ell 0:0.20:0.02 --s-loc 4,5,6 --outdir calib
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pairstat_common as pc  # noqa: E402
from pairstat_common import ps  # noqa: E402

BGRID = np.linspace(0.6, -1.5, 2101)
_KCACHE: Dict[tuple, np.ndarray] = {}


def cached_kernel(definition: str, a_c: float, ell: float) -> np.ndarray:
    key = (definition, round(float(a_c), 10), round(float(ell), 10))
    if key not in _KCACHE:
        _KCACHE[key] = ps.kernel_weights(definition, a_c, ell)
    return _KCACHE[key]


def grid(text: str) -> np.ndarray:
    if ":" in text:
        lo, hi, st = (float(x) for x in text.split(":"))
        return np.round(np.arange(lo, hi + 0.5 * st, st), 10)
    return np.array([float(x) for x in text.split(",")])


class Dataset:
    def __init__(self, label: str, condmeans: Path, target: Path, definition: str, tmin: float, tmax: float):
        self.label, self.definition = label, definition
        z = np.load(condmeans, allow_pickle=False)
        if str(z["schema"]) != pc.CONDMEANS_SCHEMA:
            raise ValueError(f"{condmeans}: not a condmeans file")
        self.N = int(z["N"]); self.mv = z["m_values"].astype(float); P0 = z["P0_m"]
        ok = (z["n_samples_m"] > 0) & (P0 > 0)
        self.mv, self.P0 = self.mv[ok], P0[ok]
        self.counts = z["mean_pair_counts"][ok]                 # (n_m, n_class, n_d2)
        self.rg = z["mean_rg_lattice"][ok]
        self.sep_edges = z["sep_edges"]; self.d2v = z["d2_values"]
        tg = pc.load_target(target)
        sel = (tg["temps"] >= tmin - 1e-9) & (tg["temps"] <= tmax + 1e-9)
        self.temps = tg["temps"][sel]
        self.C = pc.target_contact_mean(tg)[sel]; self.R = pc.target_rg_mean(tg)[sel]
        # Boltzmann factors on the b grid (stable)
        L = np.log(self.P0)[None, :] - np.outer(BGRID, self.mv)
        L -= L.max(1, keepdims=True)
        W = np.exp(L); self.W = W / W.sum(1, keepdims=True)    # (n_b, n_m)
        self.rg_b = self.W @ self.rg

    def evaluate(self, a_c: float, ell: float, s_loc: int) -> Dict[str, object]:
        spec = dict(definition=self.definition, s_loc=int(s_loc),
                    md_min_separation=int(ps.MD_DEFINITIONS[self.definition]["md_min_separation"]))
        s_long = pc.long_range_min_sep(spec)
        if s_long not in set(self.sep_edges.tolist()):
            raise ValueError(f"s_long={s_long} is not a separation-class edge {self.sep_edges.tolist()}")
        K = cached_kernel(self.definition, a_c, ell)
        cls = self.sep_edges >= s_long
        cond = (self.counts[:, cls, :].sum(1) * K[self.d2v][None, :]).sum(1)   # E[C_long | m]
        c_b = self.W @ cond
        n_loc = pc.n_local_pairs(self.N, spec)
        order = np.argsort(c_b)
        lam_grid = np.arange(0.0, 1.0001, 0.0025) if n_loc > 0 else np.array([0.0])
        best = None
        for lam in lam_grid:
            tgt = self.C - lam * n_loc
            if tgt.min() < c_b.min() or tgt.max() > c_b.max():
                continue
            rg_lat = np.interp(tgt, c_b[order], self.rg_b[order])
            s = self.R / rg_lat
            cv = float(s.std() / s.mean())
            if best is None or cv < best["cv"]:
                best = dict(cv=cv, lam=float(lam), scale_mean=float(s.mean()), scale=s.tolist(),
                            b_star=np.interp(tgt, c_b[order], BGRID[order]).tolist())
        if best is None:
            return dict(cv=np.inf, lam=None, scale_mean=None, scale=None, b_star=None, n_loc=n_loc)
        best["n_loc"] = n_loc
        return best


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", action="append", required=True,
                    help="LABEL:condmeans.npz:target.npz:DEFINITION (repeatable)")
    ap.add_argument("--a-c", default="0.45:0.65:0.01")
    ap.add_argument("--ell", default="0:0.20:0.02")
    ap.add_argument("--s-loc", default="4,5,6")
    ap.add_argument("--tmin", type=float, default=280.0)
    ap.add_argument("--tmax", type=float, default=360.0)
    ap.add_argument("--score", choices=["max", "mean"], default="max",
                    help="combine per-dataset CVs by their maximum (default) or mean")
    ap.add_argument("--family-consistency", action="store_true",
                    help="also require one Rg scale across chain lengths of the same MD definition: "
                         "the CV of the per-dataset mean scales within each definition family enters the score")
    ap.add_argument("--outdir", type=Path, required=True)
    a = ap.parse_args()
    ds: List[Dataset] = []
    for item in a.dataset:
        label, cm, tg, df = item.split(":")
        if df not in ps.MD_DEFINITIONS:
            ap.error(f"unknown definition {df}")
        ds.append(Dataset(label, Path(cm), Path(tg), df, a.tmin, a.tmax))
    a.outdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for ac in grid(a.a_c):
        for ell in grid(a.ell):
            for sl in [int(x) for x in a.s_loc.split(",")]:
                res = {d.label: d.evaluate(float(ac), float(ell), sl) for d in ds}
                cvs = [r["cv"] for r in res.values()]
                fam_cv = {}
                if a.family_consistency:
                    for df in sorted({d.definition for d in ds}):
                        sc = [res[d.label]["scale_mean"] for d in ds if d.definition == df]
                        if len(sc) >= 2:
                            fam_cv[df] = (float(np.std(sc) / np.mean(sc))
                                          if all(x is not None for x in sc) else np.inf)
                    cvs = cvs + list(fam_cv.values())
                score = float(np.max(cvs) if a.score == "max" else np.mean(cvs))
                row = dict(a_c=float(ac), ell=float(ell), s_loc=sl, score=score)
                for df, v in fam_cv.items():
                    row[f"family_{df}_scale_cv"] = v
                for lab, r in res.items():
                    row[f"{lab}_cv"] = r["cv"]; row[f"{lab}_lam"] = r["lam"]; row[f"{lab}_scale"] = r["scale_mean"]
                rows.append((row, res))
    rows.sort(key=lambda x: x[0]["score"])
    with open(a.outdir / "kernel_scan.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0][0])); w.writeheader(); w.writerows([r for r, _ in rows])
    best_row, best_res = rows[0]
    a_grid, l_grid = grid(a.a_c), grid(a.ell)
    edge = (best_row["a_c"] in (a_grid.min(), a_grid.max())) or (best_row["ell"] in (l_grid.min(), l_grid.max()) and best_row["ell"] != 0.0)
    out = dict(best=best_row, per_dataset=best_res, on_grid_edge=bool(edge),
               temps={d.label: d.temps.tolist() for d in ds},
               gate3=dict(rule="CV <= 1% for every dataset at one shared geometry, not on a grid edge",
                          passed=bool(best_row["score"] <= 0.01 and not edge)))
    json.dump(out, open(a.outdir / "kernel_calibration.json", "w"), indent=2, default=float)
    print("best shared geometry:", {k: best_row[k] for k in ("a_c", "ell", "s_loc", "score")})
    for d in ds:
        r = best_res[d.label]
        print(f"  {d.label}: CV={r['cv']:.4f} lam={r['lam']} scale={r['scale_mean']}")
    print("gate 3 passed:", out["gate3"]["passed"], "(grid edge)" if edge else "")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for d in ds:
            r = best_res[d.label]
            if r["scale"] is not None:
                ax.plot(d.temps, r["scale"], "o-", label=f"{d.label} (CV {100 * r['cv']:.2f}%)")
        ax.axhline(0.46320503312590167, color="k", ls=":", label="legacy rg_scale 0.4632")
        ax.set(xlabel="T (K)", ylabel="implied nm per lattice unit",
               title=f"a_c={best_row['a_c']:.3f} nm, ell={best_row['ell']:.3f} nm, s_loc={best_row['s_loc']}")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout(); fig.savefig(a.outdir / "implied_scale_best_kernel.png", dpi=140)
    except Exception as exc:  # plotting is optional
        print("plot skipped:", exc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
