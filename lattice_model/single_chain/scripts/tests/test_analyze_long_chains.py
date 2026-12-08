#!/usr/bin/env python3
"""analyze_long_chains.py against independent recomputations.

1. Two tiny target-free transfer runs (N=20, 28; 2 fits x 2 seeds x 4 lanes)
   with --save-configurations, then analyze_long_chains.py.
2. Rg, Ree, <Rg^2>/N, contacts per bead and Var(m)/N equal the seed means of
   run_results.csv.
3. MD-equivalent contacts equal a recount through isaw_pair_stats.pair_d2_histogram
   (class x d^2 counts times kernel weights) plus lam * n_loc with n_loc counted
   directly; Kirkwood R_h equals a scipy pdist recount.
4. Helpers: chi peak (parabola), Rg^2/N crossing (lines), T_theta = h/(s-0.269).

Run:  python lattice_model/single_chain/scripts/tests/test_analyze_long_chains.py
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.distance import pdist

AUTO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AUTO))
import analyze_long_chains as alc  # noqa: E402
import pairstat_common as pc  # noqa: E402
from pairstat_common import ps  # noqa: E402

PY = sys.executable
RG_SCALE = 0.46320503312590167
LAM, V = 0.214, 0.0036


def summary(path: Path, h: float, s: float, n_fit: int) -> Path:
    path.write_text(json.dumps({
        "model": "hs", "params": {"h": h, "s": s}, "Tref": 320.0, "Tscale": 80.0,
        "rg_scale": RG_SCALE, "fit_chain_length": n_fit, "kappa_bend": 0.0, "contact_offset": None,
        "contact_observable": {"mode": "pairstat",
                               "kernel": {"definition": "ian_switching", "a_c_nm": 0.53, "ell_nm": 0.08,
                                          "s_loc": 6, "d2_max": 64},
                               "local_term": {"mode": "fit", "lam_per_pair": LAM, "v_per_pair": V}}}))
    return path


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def main() -> int:
    n = 0
    # 4. helpers first (cheap)
    T = np.linspace(280, 360, 17)
    assert abs(alc.peak_temperature(T, -(T - 317.3) ** 2) - 317.3) < 1e-6
    assert np.isnan(alc.peak_temperature(T, T))                 # maximum at the edge
    xs = alc.crossings(T, 0.01 * (T - 280), 0.4 - 0.002 * (T - 280))
    assert len(xs) == 1 and abs(xs[0] - (280 + 0.4 / 0.012)) < 1e-9
    assert close(alc.theta_temperature({"model": "hs", "params": {"h": 368.1, "s": 1.356}}, 0.269),
                 368.1 / (1.356 - 0.269))
    n += 4
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        f1 = summary(tmp / "a.json", 368.1, 1.356, 44)
        f2 = summary(tmp / "b.json", 400.0, 1.45, 60)
        runs = []
        for N in (20, 28):
            out = tmp / f"N{N}"
            r = subprocess.run([PY, str(AUTO / "run_chain_length_transfer.py"), "--N", str(N),
                                "--fit-summary", f"A={f1}", "--fit-summary", f"B={f2}",
                                "--temps", "290,315,340,360", "--steps-per-swap", "300", "--n-cycles", "120",
                                "--burnin-frac", "0.5", "--n-workers", "1", "--save-configurations",
                                "--snapshot-stride", "3", "--seeds", "1,2", "--outdir", str(out)],
                               capture_output=True, text=True)
            assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
            runs.append(out)
        ana = tmp / "ana"
        r = subprocess.run([PY, str(AUTO / "analyze_long_chains.py"), "--run-dir", str(runs[0]),
                            "--run-dir", str(runs[1]), "--outdir", str(ana), "--max-snapshots-per-lane", "100000"],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        rows = list(csv.DictReader(open(ana / "long_chain_by_temperature.csv")))
        assert len(rows) == 2 * 2 * 4
        assert (ana / "long_chain_A.png").is_file() and (ana / "rg2N_crossings.csv").is_file()
        n += 2
        for row in rows:
            N, label, Tk = int(row["N"]), row["fit"], float(row["T"])
            run = tmp / f"N{N}" / f"fit_{label}"
            # 2. sampler means
            res = [next(r_ for r_ in csv.DictReader(open(run / f"seed_{s}" / "run_results.csv"))
                        if abs(float(r_["T"]) - Tk) < 1e-9) for s in (1, 2)]
            want = dict(rg_nm=np.mean([float(r_["Rg_mean"]) for r_ in res]),
                        ree_nm=np.mean([np.sqrt(float(r_["Ree2_mean"])) for r_ in res]),
                        rg2_over_N_nm2=np.mean([float(r_["Rg2_mean"]) for r_ in res]) / N,
                        contacts_per_bead=np.mean([float(r_["C_mean"]) for r_ in res]) / N,
                        chi_m=np.mean([float(r_["C_std"]) ** 2 for r_ in res]) / N)
            for k, v in want.items():
                assert close(float(row[k]), v), (k, row[k], v)
                n += 1
            # 3. independent recount from the configurations
            yag, ian, rh = [], [], []
            n_loc = sum(N - k for k in range(1, 6))
            for s in (1, 2):
                with h5py.File(run / f"seed_{s}" / "run_configurations.h5", "r") as h:
                    lane = int(np.argmin(np.abs(h["metadata/temperatures"][...] - Tk)))
                    X = h["snapshots/coordinates"][:, lane].astype(np.int64)
                hist = ps.pair_d2_histogram(X)
                cls_ok = hist["sep_edges"] >= 6
                for definition, store, lam in (("yagasaki_step", yag, 0.0), ("ian_switching", ian, LAM)):
                    K = ps.kernel_weights(definition, 0.53, 0.08, 64)
                    c = (hist["counts"][:, cls_ok, :].astype(float) * K[hist["d2_values"]]).sum((1, 2))
                    store.append(c.mean() + lam * (n_loc if definition == "ian_switching" else 0))
                inv = np.array([(1.0 / pdist(x.astype(float))).sum() for x in X])
                rh.append(RG_SCALE * N * N / (2.0 * inv.mean()))
            for k, v in (("C_md_yagasaki", np.mean(yag)), ("C_md_ian", np.mean(ian)), ("rh_nm", np.mean(rh))):
                assert close(float(row[k]), v, 1e-9), (k, N, label, Tk, row[k], v)
                n += 1
            assert close(float(row["T_theta_hs"]),
                         (368.1 / (1.356 - 0.269)) if label == "A" else 400.0 / (1.45 - 0.269))
            n += 1
        assert pc.n_local_pairs(20, pc.parse_kernel("ian_switching:0.53:0.08:6")) == sum(20 - k for k in range(1, 6))
        n += 1
    print(f"analyze_long_chains: ALL PASSED ({n} checks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
