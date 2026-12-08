#!/usr/bin/env python3
"""fit_pairstat_contact_model.py on tables without local pairs (yagasaki_step).

With n_loc = 0 the problem forces local_mode "none".  The CLI must follow it:
the default --local-term fit, combined with --init-from-fit-summary (a summary
that carries lam/v) and --bootstrap, used to crash (warm-start/bootstrap
vectors with 2 extra entries).

1. Tiny athermal linear-bias ladder (N=24) -> build_pairstat_baseline.py.
2. Synthetic Yagasaki-format target from the yagasaki_step tables and hs at
   known (h, s): P(C, Rg | T) = sum_m P0(m, .) exp(-b(T) m).
3. Fit with the default --local-term, a warm start carrying lam/v, and a
   bootstrap: must run, report local mode "none" and bootstrap names (h, s),
   and recover (h, s).

Run:  python lattice_model/single_chain/scripts/tests/test_pairstat_fit_no_local_term.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

AUTO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AUTO))
import fit_lattice_contact_model_parallel as legacy  # noqa: E402

PY = sys.executable
N = 24
RG_SCALE = 0.46320503312590167
TRUE = (600.0, 2.2)      # b(280) = -0.06, b(360) = -0.53: inside the ladder's b range
LADDER_T = ",".join(f"{1000.0 / (3.0 + b):.6f}" for b in np.linspace(0.30, -0.97, 16))


def run(cmd):
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:])
    return r


def synthetic_target(tables: Path, out: Path) -> Path:
    z = np.load(tables)
    m = z["m_values"].astype(float)
    x0, w = float(z["obs_fine_x0"]), float(z["obs_fine_width"])
    P_obs, P_rg = z["P0_m_obs"], z["P0_m_rg"]
    u = legacy.make_contact_u_fn("hs", 320.0, 80.0, N)
    temps = np.array([280.0, 300.0, 320.0, 340.0, 360.0])
    agg = 5                                   # target C bins = 5 fine bins
    nb = P_obs.shape[1] // agg
    ct_c = x0 + agg * w * (np.arange(nb) + 0.5)
    rg_e = RG_SCALE * z["rg_edges"]; rg_c = 0.5 * (rg_e[1:] + rg_e[:-1]); rg_w = np.diff(rg_e)
    ct, rg = [], []
    for T in temps:
        e = -u(np.array(TRUE), T, m); wm = np.exp(e - e.max())
        pc = (wm @ P_obs)[: nb * agg].reshape(nb, agg).sum(1); pc /= pc.sum()
        pr = wm @ P_rg; pr /= pr.sum()
        ct.append(pc / (agg * w)); rg.append(pr / rg_w)
    np.savez(out, temps=temps, ct_centers=ct_c, ct_hists=np.array(ct), rg_centers=rg_c, rg_hists=np.array(rg))
    return out


def main() -> int:
    n = 0
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        r = run([PY, AUTO / "remd_uniform_chain_2_new.py", "--N", N, "--model", "hs", "--params", "1000,3",
                 "--temps", LADDER_T, "--steps-per-swap", 200, "--n-cycles", 400, "--burnin-frac", 0.2,
                 "--seed", 1, "--n-workers", 1, "--save-configurations", "--snapshot-stride", 2,
                 "--snapshot-start-cycle", 80, "--out-prefix", tmp / "ladder", "--no-plots"])
        assert r.returncode == 0, "ladder run failed"
        r = run([PY, AUTO / "build_pairstat_baseline.py", "--source", "ladder",
                 "--ladder-h5", tmp / "ladder_configurations.h5",
                 "--kernel", "yagasaki_step:0.53:0.08:6", "--out", tmp / "ps" / f"N{N}"])
        assert r.returncode == 0, "builder failed"
        tables = next((tmp / "ps").glob(f"N{N}_yagasaki_step*_tables.npz"))
        assert int(np.load(tables)["n_local_pairs"]) == 0
        target = synthetic_target(tables, tmp / "target.npz")
        warm = tmp / "warm_summary.json"    # a training summary that carries a local term
        warm.write_text(json.dumps({"model": "hs", "params": {"h": 550.0, "s": 2.0},
                                    "contact_observable": {"local_term": {"mode": "fit",
                                                                          "lam_per_pair": 0.2,
                                                                          "v_per_pair": 0.02}}}))
        out = tmp / "fit"
        r = run([PY, AUTO / "fit_pairstat_contact_model.py", "--target", target, "--tables", tables,
                 "--model", "hs", "--rg-scale", RG_SCALE, "--n-restarts", 3, "--init-from-fit-summary", warm,
                 "--bootstrap", 3, "--workers", 1, "--outdir", out])
        assert r.returncode == 0, "fit with default --local-term on n_loc=0 tables failed"
        n += 1
        s = json.load(open(out / "fit_summary.json"))
        assert s["contact_observable"]["local_term"]["mode"] == "none"
        assert s["contact_observable"]["n_local_pairs"] == 0
        assert sorted(s["bootstrap"]["median"]) == ["h", "s"], s["bootstrap"]["median"]
        n += 3
        h, sv = s["params"]["h"], s["params"]["s"]
        print(f"recovered h={h:.2f} s={sv:.4f} (true {TRUE}); combined "
              f"{s['mean_combined_bits_per_T']:.2e} bits/T")
        assert abs(h / TRUE[0] - 1) < 0.02 and abs(sv / TRUE[1] - 1) < 0.02, (h, sv)
        n += 1
    print(f"pairstat fit without local term: ALL PASSED ({n} checks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
