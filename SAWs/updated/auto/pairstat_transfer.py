#!/usr/bin/env python3
"""Phase 6: score transfer REMD runs with the MD-consistent contact observable.

Called by ``run_chain_length_transfer.py --target-observable pairstat`` (or
standalone on an existing transfer directory).  For every fit/seed run it reads
the saved configurations (``run_configurations.h5``), computes per snapshot

    C_long = sum_{|i-j| >= s_long} K_def(d^2)        (target dataset's definition)
    Rg     = rg_scale * Rg_lattice

and, if the target definition includes local pairs, convolves C_long with the
local term L ~ Normal(lam n_loc, v n_loc) using lam, v FROM THE TRAINING FIT
(never refitted at the target N).  The kernel geometry (a_c, ell, s_loc) comes
from the fit summary's ``contact_observable`` block unless overridden; it is a
property of the chemical site, so it is shared across datasets.

Outputs (in the transfer outdir)
  pairstat_summary_by_temperature.csv, pairstat_target_metrics.csv,
  pairstat_report.json
JS values are the legacy eps-clipped JS on unit contact bins (raw MD-count space)
and on the target Rg grid, reported in bits per temperature.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy.special import ndtr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pairstat_common as pc  # noqa: E402
from pairstat_common import ps  # noqa: E402
import fit_lattice_contact_model_parallel as legacy  # noqa: E402

LN2 = math.log(2.0)


def resolve_spec(summary: Dict, target_definition: str, a_c: Optional[float], ell: Optional[float],
                 s_loc: Optional[int]) -> Dict[str, object]:
    obs = summary.get("contact_observable") or {}
    kern = obs.get("kernel") or {}
    if a_c is None:
        a_c = kern.get("a_c_nm")
    if ell is None:
        ell = kern.get("ell_nm")
    if s_loc is None:
        s_loc = kern.get("s_loc")
    if a_c is None or ell is None or s_loc is None:
        raise ValueError("kernel geometry missing: the fit summary has no pairstat contact_observable "
                         "block; pass --pairstat-kernel-ac/--pairstat-kernel-ell/--pairstat-s-loc")
    spec = ps.kernel_spec(target_definition, float(a_c), float(ell), int(s_loc))
    spec["md_min_separation"] = int(ps.MD_DEFINITIONS[target_definition]["md_min_separation"])
    spec["name"] = f"{target_definition}_ac{float(a_c):.4f}_l{float(ell):.4f}_s{int(s_loc)}"
    return spec


def local_params(summary: Dict, policy: str):
    if policy == "none":
        return 0.0, 0.0
    if policy.startswith("fixed:"):
        lam, v = (float(x) for x in policy.split(":", 1)[1].split(","))
        return lam, v
    lt = ((summary.get("contact_observable") or {}).get("local_term") or {})
    if "lam_per_pair" not in lt:
        raise ValueError("training fit has no local term (lam_per_pair); use --pairstat-local-term none or fixed:LAM,V")
    return float(lt["lam_per_pair"]), float(lt["v_per_pair"])


def contact_mass(c_long: np.ndarray, n_loc: int, lam: float, v: float, c_vals: np.ndarray) -> np.ndarray:
    lo = c_vals - 0.5; hi = c_vals + 0.5
    y = c_long + lam * n_loc
    if n_loc == 0 or v <= 0.0:
        idx = np.floor(y + 0.5).astype(np.int64) - int(c_vals[0])
        ok = (idx >= 0) & (idx < c_vals.size)
        return np.bincount(idx[ok], minlength=c_vals.size)[: c_vals.size] / max(c_long.size, 1)
    sd = math.sqrt(v * n_loc)
    # histogram C_long finely, then convolve with the Gaussian local term
    fine = 0.05
    x0 = math.floor(y.min() / fine) * fine
    k = np.floor((y - x0) / fine).astype(np.int64)
    h = np.bincount(k) / y.size
    xc = x0 + fine * (np.arange(h.size) + 0.5)
    M = ndtr((hi[None, :] - xc[:, None]) / sd) - ndtr((lo[None, :] - xc[:, None]) / sd)
    return h @ M


def analyze(outdir: Path, labels: Sequence[str], summaries: Sequence[Dict], slugs: Sequence[str],
            seeds: Sequence[int], target_npz: Path, target_definition: str, N: int,
            a_c: Optional[float] = None, ell: Optional[float] = None, s_loc: Optional[int] = None,
            local_policy: str = "from-fit") -> Dict:
    import h5py
    tgt = pc.load_target(target_npz)
    temps = tgt["temps"]
    cen = tgt["ct_centers"]; ed = legacy.centers_to_edges(cen)
    t_lo, t_hi = int(np.floor(ed[0] + 0.5)), int(np.ceil(ed[-1] - 0.5))
    tC, tR = pc.target_contact_mean(tgt), pc.target_rg_mean(tgt)
    rg_w = np.diff(tgt["rg_centers"]).mean()
    rows, metrics, report = [], [], dict(target=str(target_npz), target_definition=target_definition, fits={})
    for label, summ, slug in zip(labels, summaries, slugs):
        spec = resolve_spec(summ, target_definition, a_c, ell, s_loc)
        K = pc.kernel_weight_vector(spec)
        s_long = pc.long_range_min_sep(spec)
        n_loc = pc.n_local_pairs(N, spec)
        lam, v = local_params(summ, local_policy) if n_loc > 0 else (0.0, 0.0)
        rg_scale = float(summ.get("rg_scale", 1.0))
        per_seed_C, per_seed_R, pooled_C, pooled_R = [], [], [[] for _ in temps], [[] for _ in temps]
        for seed in seeds:
            h5 = outdir / f"fit_{slug}" / f"seed_{seed}" / "run_configurations.h5"
            if not h5.is_file():
                raise FileNotFoundError(f"{h5} missing: rerun the transfer with --save-configurations")
            with h5py.File(h5, "r") as h:
                X = h["snapshots/coordinates"][...]
                Tm = h["metadata/temperatures"][...]
                saved = h["snapshots/contacts"][...]
            if Tm.shape != temps.shape or not np.allclose(Tm, temps):
                raise ValueError(f"{h5}: temperature ladder differs from the target")
            cs_, rs_ = [], []
            for k in range(temps.size):
                Xi = X[:, k]
                if not np.array_equal(ps.nn_contacts(Xi), saved[:, k]):
                    raise ValueError(f"{h5}: recount != sampler contacts at lane {k}")
                cl = ps.kernel_sum(Xi, K, s_long)
                Xf = Xi.astype(float)
                rg = rg_scale * np.sqrt(((Xf - Xf.mean(1, keepdims=True)) ** 2).sum(-1).mean(-1))
                pooled_C[k].append(cl); pooled_R[k].append(rg)
                cs_.append(cl.mean() + lam * n_loc); rs_.append(rg.mean())
            per_seed_C.append(cs_); per_seed_R.append(rs_)
        per_seed_C = np.array(per_seed_C); per_seed_R = np.array(per_seed_R)
        lo_all = min(t_lo, int(np.floor(min(np.concatenate(p).min() for p in pooled_C) + lam * n_loc - 8 * math.sqrt(max(v, 0) * max(n_loc, 1)))))
        hi_all = max(t_hi, int(np.ceil(max(np.concatenate(p).max() for p in pooled_C) + lam * n_loc + 8 * math.sqrt(max(v, 0) * max(n_loc, 1)))))
        c_vals = np.arange(lo_all, hi_all + 1, dtype=float)
        jsC, jsR = [], []
        for k, T in enumerate(temps):
            cl = np.concatenate(pooled_C[k]); rg = np.concatenate(pooled_R[k])
            pm = contact_mass(cl, n_loc, lam, v, c_vals)
            po = legacy.rebin_pdf_mass_to_integer_bins(cen, tgt["ct_hists"][k], m_min=lo_all, m_max=hi_all)[1]
            # Rg on the target grid extended to cover the model samples
            e0 = tgt["rg_centers"][0] - rg_w / 2
            k_lo = int(np.ceil(max(0.0, e0 - rg.min()) / rg_w)) + 1
            n_t = tgt["rg_centers"].size
            k_hi = int(np.ceil(max(0.0, rg.max() - (e0 + n_t * rg_w)) / rg_w)) + 1
            edges = e0 + rg_w * np.arange(-k_lo, n_t + k_hi + 1)
            qo = np.zeros(edges.size - 1); qo[k_lo:k_lo + n_t] = tgt["rg_hists"][k] * rg_w
            qm = np.histogram(rg, bins=edges)[0].astype(float)
            jc, jr = legacy.js_div(po, pm) / LN2, legacy.js_div(qo, qm) / LN2
            jsC.append(jc); jsR.append(jr)
            rows.append(dict(parameterization=label, T=float(T), n_seeds=len(seeds), n_snapshots=int(cl.size),
                             model_C_mean=float(per_seed_C[:, k].mean()),
                             model_C_seed_sd=float(per_seed_C[:, k].std(ddof=1)) if len(seeds) > 1 else float("nan"),
                             target_C_mean=float(tC[k]), model_rg_mean=float(per_seed_R[:, k].mean()),
                             target_rg_mean=float(tR[k]), js_contacts_bits=float(jc), js_rg_bits=float(jr),
                             combined_bits=float(jc + 0.5 * jr)))
        eC = per_seed_C.mean(0) - tC; eR = per_seed_R.mean(0) - tR
        metrics.append(dict(parameterization=label, fit_chain_length=summ.get("fit_chain_length"), evaluation_N=N,
                            model=summ.get("model"), target_definition=target_definition,
                            kernel=spec["name"], n_local_pairs=n_loc, lam_per_pair=lam, v_per_pair=v,
                            contacts_rmse=float(np.sqrt((eC ** 2).mean())), contacts_mean_error=float(eC.mean()),
                            rg_rmse=float(np.sqrt((eR ** 2).mean())), rg_mean_error=float(eR.mean()),
                            js_contacts_bits_per_T=float(np.mean(jsC)), js_rg_bits_per_T=float(np.mean(jsR)),
                            combined_bits_per_T=float(np.mean(jsC) + 0.5 * np.mean(jsR))))
        report["fits"][label] = dict(kernel=spec, s_long=s_long, n_local_pairs=n_loc, lam_per_pair=lam,
                                     v_per_pair=v, rg_scale=rg_scale, local_policy=local_policy)
    for name, data in (("pairstat_summary_by_temperature.csv", rows), ("pairstat_target_metrics.csv", metrics)):
        with open(outdir / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    report["metrics"] = metrics
    with open(outdir / "pairstat_report.json", "w") as f:
        json.dump(report, f, indent=2, default=float)
    for m in metrics:
        print(f"[pairstat] {m['parameterization']}: C RMSE {m['contacts_rmse']:.2f}, Rg RMSE {m['rg_rmse']:.3f} nm, "
              f"JS_C {m['js_contacts_bits_per_T']:.4f}, JS_Rg {m['js_rg_bits_per_T']:.4f}, "
              f"combined {m['combined_bits_per_T']:.4f} bits/T")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", type=Path, required=True, help="existing transfer outdir")
    ap.add_argument("--fit-summary", action="append", required=True, metavar="LABEL=PATH")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--target-npz", type=Path, required=True)
    ap.add_argument("--target-definition", choices=sorted(ps.MD_DEFINITIONS), required=True)
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--pairstat-kernel-ac", type=float, default=None)
    ap.add_argument("--pairstat-kernel-ell", type=float, default=None)
    ap.add_argument("--pairstat-s-loc", type=int, default=None)
    ap.add_argument("--pairstat-local-term", default="from-fit")
    a = ap.parse_args()
    import re
    labels, summaries, slugs = [], [], []
    for item in a.fit_summary:
        lab, path = item.split("=", 1)
        labels.append(lab); summaries.append(json.load(open(path)))
        slugs.append(re.sub(r"[^A-Za-z0-9._-]+", "_", lab.strip()).strip("._-"))
    analyze(a.outdir, labels, summaries, slugs, [int(s) for s in a.seeds.split(",")], a.target_npz,
            a.target_definition, a.N, a.pairstat_kernel_ac, a.pairstat_kernel_ell, a.pairstat_s_loc,
            a.pairstat_local_term)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
