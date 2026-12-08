#!/usr/bin/env python3
"""Smoke test of the pairstat transfer path and of command-fingerprint stability.

1. Without the new flags, run_chain_length_transfer._build_command returns exactly
   the command of the committed (pre-pairstat) script, so existing run
   fingerprints and --analyze-only directories stay valid.
2. Pipeline: tiny umbrella baseline (N=10) -> builder (ian_switching kernel) ->
   pairstat hs fit with a free local term -> transfer at N=18 with
   --target-observable pairstat on a synthetic Ian-format target, 2 seeds.
   Checks the pairstat outputs, the carried local term, and that the offset
   option is rejected in pairstat mode.

Run:  python lattice_model/single_chain/scripts/tests/test_pairstat_transfer_smoke.py
"""
from __future__ import annotations

import csv
import importlib.util
import json
import subprocess
import sys
import tempfile
from argparse import Namespace
from pathlib import Path

import numpy as np

AUTO = Path(__file__).resolve().parents[1]
REPO = AUTO.parents[2]
sys.path.insert(0, str(AUTO))
sys.path.append(str(AUTO.parents[1] / "athermal_baseline" / "scripts"))  # single_chain_umbrella_sampling
import run_chain_length_transfer as rct  # noqa: E402
import single_chain_umbrella_sampling as us  # noqa: E402

PY = sys.executable


def committed_transfer_module(tmp: Path):
    rel = "lattice_model/single_chain/scripts/run_chain_length_transfer.py"
    src = subprocess.run(["git", "-C", str(REPO), "show", f"HEAD:{rel}"],
                         capture_output=True, text=True)
    if src.returncode != 0:
        if subprocess.run(["git", "-C", str(REPO), "rev-parse", "--is-inside-work-tree"],
                          capture_output=True).returncode == 0:
            # inside a checkout the committed script must resolve; a stale path here
            # would silently skip the fingerprint comparison
            raise AssertionError(f"git show HEAD:{rel} failed: {src.stderr.strip()}")
        return None
    p = tmp / "rct_committed.py"; p.write_text(src.stdout)
    spec = importlib.util.spec_from_file_location("rct_committed", p)
    mod = importlib.util.module_from_spec(spec); sys.modules["rct_committed"] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    n_checks = 0
    with tempfile.TemporaryDirectory() as dd:
        tmp = Path(dd)
        # 1. fingerprints
        old = committed_transfer_module(tmp)
        args = Namespace(remd_script=Path("remd_uniform_chain_2_new.py"), N=60, steps_per_swap=1000,
                         n_cycles=10000, n_workers=32, burnin_frac=0.7, rg_bins=100, diagnostics=True,
                         timing=False, kernel=None, rng_scheme=None)
        spec = Namespace(rg_scale=0.4632, path=Path("fit.json"))
        paths = {"prefix": Path("out/run")}
        new_cmd = rct._build_command(args, spec, 3, Path("ladder.npz"), paths)
        if old is not None:
            old_cmd = old._build_command(args, spec, 3, Path("ladder.npz"), paths)
            assert new_cmd == old_cmd, "legacy command changed"
            print("legacy REMD command identical to the committed script")
            n_checks += 1
        else:
            print("git history unavailable; skipped committed-command comparison")
        args.save_configurations, args.snapshot_stride = True, 2
        cmd2 = rct._build_command(args, spec, 3, Path("ladder.npz"), paths)
        assert cmd2[:len(new_cmd)] == new_cmd and "--save-configurations" in cmd2 and "7000" in cmd2
        n_checks += 1
        # 2. pipeline
        argv = ["--N", "10", "--m_min", "0", "--m_max", "7", "--steps_per_window", "40000", "--burnin", "0.2",
                "--sample_every", "20", "--exchange_every", "200", "--base_seed", "3", "--n_processes", "1",
                "--tail_slope", "0", "--output", str(tmp / "b10.npz"), "--checkpoint", str(tmp / "c.npz"),
                "--save_bond_codes"]
        a = us.parse_args(argv)
        for k, v in dict(min_samples_per_level=0, min_adjacent_overlap=0.0, min_swap_acceptance=0.0,
                         min_round_trips=0, max_level_rel_stderr=0.0).items():
            setattr(a, k, v)
        a.init = "rod"; us.validate_args(a)
        cen = us.make_window_centers(a.m_min, a.m_max, a.window_spacing, us.center_extension(a.tail_slope, a.umbrella_k))
        sim = us.run_replica_exchange(a, cen, progress=False)
        out = us.write_output(a, cen, sim, us.analyse_samples(a, cen, sim, enforce_checks=False))
        r = subprocess.run([PY, str(AUTO / "build_pairstat_baseline.py"), "--source", "umbrella", "--samples",
                            str(us.sample_table_path(out)), "--kernel", "ian_switching:0.53:0.08:6",
                            "--out", str(tmp / "ps" / "N10")], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
        tab = sorted((tmp / "ps").glob("N10_ian_*_tables.npz"))[0]

        def ian_target(N, temps, path):
            centers = np.arange(N - 1.0, N - 1.0 + 60.0, 0.4) + 0.13
            ct = np.array([np.exp(-0.5 * ((centers - (N + 2.5 + 0.06 * (T - 280))) / 2.0) ** 2) for T in temps])
            ct /= ct.sum(1, keepdims=True) * 0.4
            rg_c = np.linspace(0.3, 2.0, 120)
            rgh = np.array([np.exp(-0.5 * ((rg_c - (1.0 - 0.001 * (T - 280))) / 0.12) ** 2) for T in temps])
            rgh /= rgh.sum(1, keepdims=True) * np.diff(rg_c)[0]
            np.savez(path, temps=np.asarray(temps, float), ct_centers=centers, ct_hists=ct, rg_centers=rg_c, rg_hists=rgh)
            return path

        t10 = ian_target(10, np.linspace(280, 360, 9), tmp / "t10.npz")
        r = subprocess.run([PY, str(AUTO / "fit_pairstat_contact_model.py"), "--target", str(t10), "--tables", str(tab),
                            "--model", "hs", "--local-term", "fit", "--n-restarts", "2",
                            "--outdir", str(tmp / "fit10")], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-3000:]
        fs = tmp / "fit10" / "fit_summary.json"
        lam = json.load(open(fs))["contact_observable"]["local_term"]["lam_per_pair"]
        # N=18: the REMD script's structural-bin validation needs N > 15 when saving configurations
        t12 = ian_target(18, [290.0, 320.0, 350.0], tmp / "t18.npz")
        base = [PY, str(AUTO / "run_chain_length_transfer.py"), "--N", "18",
                "--fit-summary", f"A={fs}", "--fit-summary", f"B={fs}", "--target-npz", str(t12),
                "--seeds", "1,2", "--steps-per-swap", "50", "--n-cycles", "200", "--n-workers", "1",
                "--burnin-frac", "0.5", "--outdir", str(tmp / "tr12")]

        def show_failure(res):
            logs = sorted((tmp / "tr12").glob("fit_*/seed_*/stderr.log"))
            return res.stdout[-1500:] + res.stderr[-2000:] + "".join(p.read_text()[-2000:] for p in logs[:1])
        bad = subprocess.run(base + ["--target-observable", "pairstat", "--target-definition", "ian_switching",
                                     "--target-contact-offset", "11"], capture_output=True, text=True)
        assert bad.returncode != 0 and "meaningless" in bad.stderr, "offset not rejected"
        n_checks += 1
        r = subprocess.run(base + ["--target-observable", "pairstat", "--target-definition", "ian_switching"],
                           capture_output=True, text=True)
        assert r.returncode == 0, show_failure(r)
        rows = list(csv.DictReader(open(tmp / "tr12" / "pairstat_target_metrics.csv")))
        assert len(rows) == 2 and all(float(x["lam_per_pair"]) == lam for x in rows)
        assert all(int(x["n_local_pairs"]) == sum(18 - k for k in range(1, 6)) for x in rows)
        assert not (tmp / "tr12" / "target_error_metrics.csv").exists(), "offset metrics written in pairstat mode"
        rep = json.load(open(tmp / "tr12" / "transferability_report.json"))
        assert rep["target_observable"] == "pairstat" and rep["target_contact_offset"] is None
        n_checks += 4
        # analyze-only must reuse the runs
        r = subprocess.run(base + ["--target-observable", "pairstat", "--target-definition", "ian_switching",
                                   "--analyze-only"], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
        n_checks += 1
        print(r.stdout[-600:])
    print(f"pairstat transfer smoke: ALL PASSED ({n_checks} checks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
