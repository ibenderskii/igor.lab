#!/usr/bin/env python3
"""End-to-end check of the pairstat pipeline against the legacy fitter.

1. Short umbrella run (N=10) with --save_bond_codes -> main NPZ + per-sample table.
2. build_pairstat_baseline.py with kernels 'legacy' and 'ian_switching:0.53:0.08:6';
   its P0(m) and P0(m, Rg) must equal the umbrella output.
3. A synthetic Ian-format target (raw counts C = m + (N-1), continuous bins).
4. The pairstat objective with the legacy kernel and the fixed local term
   (lam=1, v=0) must equal the legacy objective (objective_combined for hs/sat,
   objective_local_coordination_combined for the local model) at random params.
5. Both CLIs (legacy fitter and fit_pairstat_contact_model.py) fit hs to the same
   inputs and must agree on parameters and objective.
6. The ian_switching tables give a self-consistent fit with the local term free.

Run:  python lattice_model/single_chain/scripts/tests/test_pairstat_legacy_equivalence.py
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
sys.path.append(str(AUTO.parents[1] / "athermal_baseline" / "scripts"))  # single_chain_umbrella_sampling
import single_chain_umbrella_sampling as us  # noqa: E402
import fit_lattice_contact_model_parallel as legacy  # noqa: E402
import fit_pairstat_contact_model as fp  # noqa: E402

N = 10
M_MAX = 7
RG_SCALE = 0.46320503312590167
PY = sys.executable


def umbrella(tmp: Path) -> Path:
    argv = ["--N", str(N), "--m_min", "0", "--m_max", str(M_MAX), "--steps_per_window", "60000",
            "--burnin", "0.2", "--sample_every", "20", "--exchange_every", "200", "--base_seed", "11",
            "--n_processes", "1", "--tail_slope", "0", "--output", str(tmp / "base.npz"),
            "--checkpoint", str(tmp / "ckpt.npz"), "--save_bond_codes"]
    args = us.parse_args(argv)
    for k, v in dict(min_samples_per_level=0, min_adjacent_overlap=0.0, min_swap_acceptance=0.0,
                     min_round_trips=0, max_level_rel_stderr=0.0).items():
        setattr(args, k, v)
    args.init = "rod"
    us.validate_args(args)
    centers = us.make_window_centers(args.m_min, args.m_max, args.window_spacing,
                                     us.center_extension(args.tail_slope, args.umbrella_k))
    sim = us.run_replica_exchange(args, centers, progress=False)
    ana = us.analyse_samples(args, centers, sim, enforce_checks=False)
    return us.write_output(args, centers, sim, ana)


def synthetic_target(tmp: Path, base: Path) -> Path:
    """Ian-format target from the legacy hs model at known parameters (raw C = m + N - 1)."""
    b = np.load(base)
    temps = np.linspace(280.0, 360.0, 9)
    c_vals = b["c_vals"].astype(float); c_prob = b["c_prob"]
    u = legacy.make_contact_u_fn("hs", 320.0, 80.0, N)
    params = np.array([600.0, 2.2])
    width = 0.4
    centers = np.arange(N - 1 - 6.0, N - 1 + M_MAX + 6.0, width) + 0.13
    ct = []
    for T in temps:
        w = c_prob * np.exp(-(u(params, T, c_vals) - u(params, T, c_vals).min()))
        w /= w.sum()
        dens = np.zeros(centers.size)
        for mval, pm in zip(c_vals, w):          # smear each integer count over +-0.5
            lo, hi = mval + N - 1 - 0.5, mval + N - 1 + 0.5
            ov = np.clip(np.minimum(centers + width / 2, hi) - np.maximum(centers - width / 2, lo), 0, None)
            dens += pm * ov
        ct.append(dens / (dens.sum() * width))
    rg_c = np.linspace(0.3, 1.6, 120)
    rgh = np.exp(-0.5 * ((rg_c[None, :] - (1.0 - 0.001 * (temps[:, None] - 280))) / 0.12) ** 2)
    rgh /= rgh.sum(1, keepdims=True) * np.diff(rg_c)[0]
    path = tmp / "target.npz"
    np.savez(path, temps=temps, ct_centers=centers, ct_hists=np.array(ct), rg_centers=rg_c, rg_hists=rgh)
    return path


def legacy_objective_pieces(target: Path, base: Path, model: str):
    d = np.load(target); b = np.load(base)
    native = d["ct_centers"] - (N - 1)
    ed = legacy.centers_to_edges(native)
    m_min, m_max = int(np.floor(ed[0] + 0.5)), int(np.ceil(ed[-1] - 0.5))
    m_centers, _ = legacy.rebin_pdf_mass_to_integer_bins(native, d["ct_hists"][0], m_min=m_min, m_max=m_max)
    p_obs = np.array([legacy.rebin_pdf_mass_to_integer_bins(native, d["ct_hists"][i], m_min=m_min, m_max=m_max)[1]
                      for i in range(d["temps"].size)])
    p0 = legacy.build_baseline_mass_on_integer(m_centers, str(base))
    rg_edges_model = RG_SCALE * b["rg_edges"]
    p_rg = np.array([legacy.rebin_pdf_to_mass(d["rg_centers"], d["rg_hists"][i], rg_edges_model)
                     for i in range(d["temps"].size)])
    Tref, Tscale = 320.0, 80.0
    if legacy.MODEL_REGISTRY[model].get("configuration_dependent"):
        lb = legacy.load_local_coordination_baseline(b, N, m_centers, b["rg_edges"])
        su = legacy.make_contact_state_u_fn(model, Tref, Tscale, N)
        f = lambda p: legacy.objective_local_coordination_combined(  # noqa: E731
            p, d["temps"], m_centers, p_obs, p0, p_rg, lb, su, legacy.js_div, 0.5)
    else:
        uf = legacy.make_contact_u_fn(model, Tref, Tscale, N)
        f = lambda p: legacy.objective_combined(  # noqa: E731
            p, d["temps"], m_centers, p_obs, p0, b["crg_prob"], b["c_edges"], p_rg, uf, legacy.js_div, 0.5)
    return f


def main() -> int:
    n_checks = 0
    with tempfile.TemporaryDirectory() as dd:
        tmp = Path(dd)
        base = umbrella(tmp)
        samples = us.sample_table_path(base)
        r = subprocess.run([PY, str(AUTO / "build_pairstat_baseline.py"), "--source", "umbrella",
                            "--samples", str(samples), "--baseline", str(base),
                            "--kernel", "legacy", "--kernel", "ian_switching:0.53:0.08:6",
                            "--out", str(tmp / "ps" / "N10")], capture_output=True, text=True)
        print(r.stdout[-1500:], r.stderr[-2000:])
        assert r.returncode == 0, "builder failed"
        tab_leg = tmp / "ps" / "N10_legacy_tables.npz"
        tab_ian = sorted((tmp / "ps").glob("N10_ian_switching*_tables.npz"))[0]
        chk = json.loads(str(np.load(tab_leg)["cross_check"]))
        assert chk["max_abs_c_prob_diff"] < 1e-12 and chk["max_abs_crg_prob_diff"] < 1e-12, chk
        n_checks += 2
        target = synthetic_target(tmp, base)
        rng = np.random.default_rng(5)
        for model in ("hs", "saturating_cooperative_contact", "local_coordination_saturation"):
            if model == "local_coordination_saturation" and "local_coord_state_mass" not in np.load(base).files:
                print("umbrella output has no local-coordination tables; skipping lcs equivalence")
                continue
            f_leg = legacy_objective_pieces(target, base, model)
            prob = fp.PairstatProblem(tab_leg, target, model, "fixed", (1.0, 0.0), RG_SCALE, 0.5, True,
                                      None, None, None)
            assert (prob.c_lo, prob.c_hi) == (prob.target_range[0], prob.target_range[1]), "grids differ"
            spec = legacy.MODEL_REGISTRY[model]
            for _ in range(6):
                p = np.array([rng.uniform(lo, hi) for lo, hi in spec["bounds"]])
                if model == "hs":
                    p = np.array([rng.uniform(300, 800), rng.uniform(1.0, 3.0)])
                elif model != "hs":
                    p[0], p[1] = rng.uniform(300, 800), rng.uniform(1.0, 3.0)
                a, bb = f_leg(p), prob.objective(p, range(prob.temps.size))
                assert abs(a - bb) <= 1e-10 * max(1.0, abs(a)), (model, p, a, bb)
                n_checks += 1
            print(f"{model}: pairstat objective == legacy objective at 6 random parameter vectors")
        # 5. CLI agreement for hs
        out_l, out_p = tmp / "fit_legacy", tmp / "fit_pairstat"
        r1 = subprocess.run([PY, str(AUTO / "fit_lattice_contact_model_parallel.py"), "--remd", str(target),
                             "--baseline", str(base), "--contact_offset", str(N - 1), "--N", str(N),
                             "--model", "hs", "--loss", "js", "--fit-rg", "--rg-weight", "0.5",
                             "--rg-scale", str(RG_SCALE), "--n_restarts", "3", "--seed", "123",
                             "--no-plots", "--outdir", str(out_l)], capture_output=True, text=True)
        assert r1.returncode == 0, r1.stderr[-3000:]
        r2 = subprocess.run([PY, str(AUTO / "fit_pairstat_contact_model.py"), "--target", str(target),
                             "--tables", str(tab_leg), "--model", "hs", "--local-term", "fixed:1,0",
                             "--rg-scale", str(RG_SCALE), "--n-restarts", "3", "--seed", "123", "--no-data-start",
                             "--outdir", str(out_p)], capture_output=True, text=True)
        assert r2.returncode == 0, r2.stderr[-3000:]
        sl = json.load(open(out_l / "fit_summary.json")); sp = json.load(open(out_p / "fit_summary.json"))
        pl = np.array([sl["params"]["h"], sl["params"]["s"]]); pp = np.array([sp["params"]["h"], sp["params"]["s"]])
        ol, op = float(sl["optimization_objective_value"]), float(sp["optimization_objective_value"])
        print(f"legacy fit {pl} obj {ol:.10f}; pairstat fit {pp} obj {op:.10f}")
        assert abs(ol - op) < 1e-7 * max(1.0, ol), "objectives differ"
        # h and s lie along a nearly flat valley (b = h/T - s): with numpy 2 / scipy 1.15 the two
        # optimizers stop 3e-4 apart at objectives equal to 1e-9, so compare parameters at 1e-3.
        assert np.allclose(pl, pp, rtol=1e-3, atol=1e-6), "parameters differ"
        n_checks += 2
        # 6. physical kernel: local term free, fit runs and reports a contact_observable block
        r3 = subprocess.run([PY, str(AUTO / "fit_pairstat_contact_model.py"), "--target", str(target),
                             "--tables", str(tab_ian), "--model", "hs", "--local-term", "fit",
                             "--n-restarts", "2", "--outdir", str(tmp / "fit_ian")], capture_output=True, text=True)
        assert r3.returncode == 0, r3.stderr[-3000:]
        s3 = json.load(open(tmp / "fit_ian" / "fit_summary.json"))
        assert s3["contact_observable"]["local_term"]["mode"] == "fit" and s3["contact_offset"] is None
        assert s3["contact_observable"]["n_local_pairs"] == sum(N - k for k in range(1, 6))
        n_checks += 2
    print(f"pairstat legacy equivalence: ALL PASSED ({n_checks} checks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
