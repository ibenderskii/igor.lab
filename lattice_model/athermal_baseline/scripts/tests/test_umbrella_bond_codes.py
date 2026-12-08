#!/usr/bin/env python3
"""--save_bond_codes in single_chain_umbrella_sampling.py.

Checks
1. The main athermal output is identical with and without --save_bond_codes
   (same seed): bond-code recording draws no random numbers.
2. The per-sample table decodes to configurations whose contact count, Rg,
   bend count and coordination histogram equal the recorded ones, and its WHAM
   weights reproduce c_prob.
3. Checkpoint/resume: a run extended through a checkpoint carries complete bond
   codes, and identical samples to an uninterrupted run; mismatched resume
   settings fail loudly.

Run:  python lattice_model/athermal_baseline/scripts/tests/test_umbrella_bond_codes.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

AUTO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AUTO))
sys.path.append(str(AUTO.parents[1] / "single_chain" / "scripts"))  # isaw_pair_stats
import single_chain_umbrella_sampling as us  # noqa: E402
from single_chain_wang_landau import (  # noqa: E402
    contact_count, coordination_histogram, count_bends, radius_of_gyration,
)
import isaw_pair_stats as ps  # noqa: E402

N = 8
M_MAX = 5  # rigorous cubic-lattice upper bound for N=8 (validate_args)


def make_args(tmp: Path, tag: str, steps: int, bond_codes: bool, resume: bool = False):
    argv = [
        "--N", str(N), "--m_min", "0", "--m_max", str(M_MAX),
        "--steps_per_window", str(steps), "--burnin", "0.2",
        "--sample_every", "10", "--exchange_every", "50",
        "--base_seed", "7", "--n_processes", "1", "--rg_bins", "24",
        "--tail_slope", "0",
        "--output", str(tmp / f"{tag}.npz"),
    ]
    if resume:
        argv += ["--resume_checkpoint", str(tmp / f"{tag}_ckpt.npz"),
                 "--checkpoint", str(tmp / f"{tag}_ckpt.npz")]
    else:
        argv += ["--checkpoint", str(tmp / f"{tag}_ckpt.npz")]
    if bond_codes:
        argv.append("--save_bond_codes")
    args = us.parse_args(argv)
    args.min_samples_per_level = 0
    args.min_adjacent_overlap = 0.0
    args.min_swap_acceptance = 0.0
    args.min_round_trips = 0
    args.max_level_rel_stderr = 0.0
    args.init = "rod"
    return args


def run(args):
    us.validate_args(args)
    centers = us.make_window_centers(
        args.m_min, args.m_max, args.window_spacing,
        us.center_extension(args.tail_slope, args.umbrella_k))
    sim = us.run_replica_exchange(args, centers, progress=False)
    assert sim["complete"]
    ana = us.analyse_samples(args, centers, sim, enforce_checks=False)
    out = us.write_output(args, centers, sim, ana)
    return out, sim


def main() -> int:
    n_checks = 0
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        out_a, sim_a = run(make_args(tmp, "plain", 4000, False))
        out_b, sim_b = run(make_args(tmp, "codes", 4000, True))
        # 1. identical main output
        za, zb = np.load(out_a, allow_pickle=False), np.load(out_b, allow_pickle=False)
        skip = {"total_wall_seconds"}
        assert set(za.files) == set(zb.files), "output keys differ"
        for key in za.files:
            if key in skip:
                continue
            a, b = za[key], zb[key]
            assert a.shape == b.shape and (np.array_equal(a, b) or
                                           (a.dtype.kind == "f" and np.array_equal(a, b, equal_nan=True))), key
            n_checks += 1
        assert not us.sample_table_path(out_a).exists()
        # 2. sidecar table consistency
        t = np.load(us.sample_table_path(out_b), allow_pickle=False)
        assert str(t["schema"]) == us.SAMPLE_TABLE_SCHEMA
        codes = t["table_bond_codes"]
        assert codes.dtype == np.uint8 and codes.shape == (t["table_contacts"].size, N - 1)
        X = ps.decode_bonds(codes)
        for s in range(X.shape[0]):
            chain = [tuple(int(v) for v in r) for r in X[s]]
            occ = set(chain)
            assert len(occ) == N
            assert contact_count(chain, occ) == int(t["table_contacts"][s])
            assert abs(radius_of_gyration(chain) - float(t["table_rg_lattice"][s])) < 1e-12
            assert count_bends(chain) == int(t["table_bends"][s])
            assert np.array_equal(np.asarray(coordination_histogram(chain, occ)),
                                  t["table_coordination_histograms"][s])
        n_checks += 4 * X.shape[0]
        assert np.array_equal(ps.nn_contacts(X), t["table_contacts"])
        cp = np.bincount(t["table_contacts"] - int(t["m_min"]), weights=t["importance_weights"],
                         minlength=zb["c_prob"].size)[:zb["c_prob"].size]
        assert np.max(np.abs(cp - zb["c_prob"])) < 1e-11
        n_checks += 2
        # 3. resume: 2000 steps, then extend to 4000 through the checkpoint
        out_c1, _ = run(make_args(tmp, "resume", 2000, True))
        out_c2, sim_c = run(make_args(tmp, "resume", 4000, True, resume=True))
        tc = np.load(us.sample_table_path(out_c2), allow_pickle=False)
        # The sampler deliberately keeps the checkpoint's burn-in boundary (400
        # steps) when a run is extended, so the resumed run has extra early
        # samples.  The Markov chain itself is identical, so every sample after
        # the uninterrupted run's burn-in (800 steps) must match row for row.
        late = tc["table_steps"] > 800
        assert int(late.sum()) == t["table_contacts"].size
        for key in ("table_contacts", "table_bond_codes", "table_windows", "table_steps",
                    "table_rg_lattice"):
            assert np.array_equal(tc[key][late], t[key]), f"resumed run differs in {key}"
            n_checks += 1
        Xc = ps.decode_bonds(tc["table_bond_codes"])
        assert np.array_equal(ps.nn_contacts(Xc), tc["table_contacts"]), "resumed bond codes"
        n_checks += 1
        # mismatched settings fail loudly
        args_bad = make_args(tmp, "resume", 4000, False, resume=True)
        centers = us.make_window_centers(args_bad.m_min, args_bad.m_max, args_bad.window_spacing,
                                         us.center_extension(args_bad.tail_slope, args_bad.umbrella_k))
        try:
            us.load_checkpoint(Path(args_bad.resume_checkpoint), args_bad, centers)
            raise AssertionError("resume without --save_bond_codes accepted a bond-code checkpoint")
        except ValueError:
            n_checks += 1
        args_bad2 = make_args(tmp, "plain", 4000, True, resume=True)
        try:
            us.load_checkpoint(Path(args_bad2.resume_checkpoint), args_bad2, centers)
            raise AssertionError("--save_bond_codes accepted a checkpoint without bond codes")
        except ValueError:
            n_checks += 1
        # 4. regression: the default path equals the committed (pre-change) sampler
        import importlib.util
        import subprocess
        repo = AUTO.parents[2]
        rel = "lattice_model/athermal_baseline/scripts/single_chain_umbrella_sampling.py"
        src = subprocess.run(["git", "-C", str(repo), "show", f"HEAD:{rel}"],
                             capture_output=True, text=True)
        if src.returncode != 0 and subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "--is-inside-work-tree"],
                capture_output=True).returncode == 0:
            # inside a checkout the committed sampler must resolve; a stale path
            # here would silently disable this regression check
            raise AssertionError(f"git show HEAD:{rel} failed: {src.stderr.strip()}")
        if src.returncode == 0 and "save_bond_codes" not in src.stdout:
            p = tmp / "umbrella_committed.py"; p.write_text(src.stdout)
            spec = importlib.util.spec_from_file_location("umbrella_committed", p)
            old = importlib.util.module_from_spec(spec); sys.modules["umbrella_committed"] = old
            spec.loader.exec_module(old)
            saved_us = globals()["us"]
            try:
                globals()["us"] = old
                out_o, _ = run(make_args(tmp, "committed", 4000, False))
            finally:
                globals()["us"] = saved_us
            zo = np.load(out_o, allow_pickle=False)
            for key in zo.files:
                if key in {"total_wall_seconds"}:
                    continue
                assert np.array_equal(zo[key], za[key]) or (
                    zo[key].dtype.kind == "f" and np.array_equal(zo[key], za[key], equal_nan=True)), key
                n_checks += 1
            print("default output identical to the committed sampler")
        else:
            print("committed sampler unavailable (or already includes bond codes); regression check skipped")
    print(f"umbrella bond codes: ALL PASSED ({n_checks} checks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
