#!/usr/bin/env python3
"""Equilibration v2, Change 2: checkpoint, resume and warm start (CLI level).

1. Bit-identical resume.  A straight C-cycle run equals
     (a) the same run stopped at C/2 (--stop-at-cycle, exit code 3) + --resume, and
     (b) a completed C/2-cycle run extended with --resume --n-cycles C,
   for every output (CSVs, distributions / diagnostics / final-state /
   checkpoint NPZs, diagnostics JSON, run summary minus wall-clock fields), at
   1 and 2 workers, with cluster moves off and on, observable stride 1 and 3,
   and with the numba kernel.
2. A wall-time stop (--max-wall-hours) checkpoints, exits 3 and resumes exactly.
3. Refusals: different arguments (the differing keys are listed), a different
   code hash (unless --allow-code-change), a checkpoint past --n-cycles, a
   missing checkpoint, HDF5 snapshots together with checkpointing / stopping /
   resuming, --init-from with a non-dispersed --init-state.
4. Atomic writes: no temporary file survives, stale temporaries are removed.
5. --init-from maps saved lanes to the nearest temperature.
6. Extending into the old post-burn-in window warns and keeps the old window.

Run:  python test_checkpoint_resume.py      (or: python -m pytest -q test_checkpoint_resume.py)
"""
from __future__ import annotations

import csv
import glob
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import multichain_checkpoint as mcp  # noqa: E402
import multichain_kernels as mk  # noqa: E402

LCS = "173.7070586551577,-0.7663649589655334,2.018635667565305,1.8024265951628209"
BASE = ["--n-chains", "4", "--N", "8", "--box-size", "9", "--temps", "290,320,350,380",
        "--model", "local_coordination_saturation", "--params", LCS, "--Tref", "320",
        "--Tscale", "80", "--kappa-bend", "0.3", "--seed", "5", "--no-plots",
        "--diagnostics", "--diagnostic-trajectories", "--burnin-frac", "0.5"]
C = 16
TEXT = ("_results.csv", "_swap_rates.csv", "_move_acceptance.csv", "_convergence.csv",
        "_round_trips.csv", "_walker_occupancy.csv")
NPZ = ("_distributions.npz", "_diagnostic_trajectories.npz", "_final_state.npz",
       "_checkpoint.npz")
VOLATILE = {"timestamp", "wall_time_seconds", "sampler_implementation", "git_commit",
            "output_files", "resumed_from_cycle", "checkpoint_npz", "final_state_npz"}


def _run(prefix, *extra):
    cmd = [sys.executable, os.path.join(HERE, "remd_multichain.py")] + BASE + list(extra) + [
        "--out-prefix", prefix]
    return subprocess.run(cmd, capture_output=True, text=True, cwd=HERE)


def _ok(res, code=0):
    assert res.returncode == code, (res.returncode, res.stdout[-1500:], res.stderr[-3000:])
    return res


def _strip(d):
    if isinstance(d, dict):
        return {k: _strip(v) for k, v in d.items() if k not in VOLATILE}
    if isinstance(d, list):
        return [_strip(v) for v in d]
    return d


def _same_outputs(a, b):
    for suffix in TEXT:
        with open(a + suffix) as fa, open(b + suffix) as fb:
            assert fa.read() == fb.read(), suffix
    for suffix in NPZ:
        with np.load(a + suffix) as za, np.load(b + suffix) as zb:
            assert sorted(za.files) == sorted(zb.files), suffix
            for k in za.files:
                x, y = za[k], zb[k]
                assert x.dtype == y.dtype and x.shape == y.shape, (suffix, k)
                assert x.tobytes() == y.tobytes(), (suffix, k)
    for suffix in ("_diagnostics.json", "_run_summary.json"):
        with open(a + suffix) as fa, open(b + suffix) as fb:
            assert _strip(json.load(fa)) == _strip(json.load(fb)), suffix


VARIANTS = [
    ("w1_K0_s1", ["--n-workers", "1", "--kernel", "python"]),
    ("w2_K2_s3", ["--n-workers", "2", "--kernel", "python", "--cluster-sweeps-per-swap", "2",
                  "--cluster-max-step", "2", "--observable-stride", "3"]),
    ("w1_K2_s1", ["--n-workers", "1", "--kernel", "python", "--cluster-sweeps-per-swap", "1"]),
    ("w2_K0_s3", ["--n-workers", "2", "--kernel", "python", "--observable-stride", "3",
                  "--init-state", "mixed", "--init-aggregated-above", "350"]),
]
if mk.NUMBA_AVAILABLE:
    VARIANTS.append(("numba_w2_K2", ["--n-workers", "2", "--kernel", "numba",
                                     "--cluster-sweeps-per-swap", "2"]))


def test_resume_and_extension_are_bit_identical():
    for name, extra in VARIANTS:
        with tempfile.TemporaryDirectory() as tmp:
            ck = ["--checkpoint-every", "4"]
            straight = os.path.join(tmp, "straight")
            _ok(_run(straight, "--n-cycles", str(C), *ck, *extra))
            stopped = os.path.join(tmp, "stopped")
            res = _ok(_run(stopped, "--n-cycles", str(C), *ck, "--stop-at-cycle", str(C // 2),
                           *extra), code=3)
            assert not os.path.exists(stopped + "_results.csv")
            assert not os.path.exists(stopped + "_final_state.npz")
            assert "--resume" in res.stdout
            with np.load(stopped + "_checkpoint.npz") as z:
                assert int(z["next_cycle"]) == C // 2
            _ok(_run(stopped, "--n-cycles", str(C), *ck, "--resume", *extra))
            _same_outputs(straight, stopped)
            extended = os.path.join(tmp, "extended")
            _ok(_run(extended, "--n-cycles", str(C // 2), *ck, *extra))
            with np.load(extended + "_final_state.npz") as z:
                assert int(z["cycles_done"]) == C // 2
            res = _ok(_run(extended, "--n-cycles", str(C), *ck, "--resume", *extra))
            assert "post-burn-in" not in res.stderr  # window reset is exact: no warning
            _same_outputs(straight, extended)
            assert not glob.glob(os.path.join(tmp, "*" + mcp.TMP_SUFFIX))
            print(f"  {name}: straight == stopped+resumed == extended")


def test_wall_time_stop_and_resume():
    with tempfile.TemporaryDirectory() as tmp:
        straight, timed = os.path.join(tmp, "a"), os.path.join(tmp, "b")
        _ok(_run(straight, "--n-cycles", "8", "--kernel", "python", "--checkpoint-every", "100"))
        res = _ok(_run(timed, "--n-cycles", "8", "--kernel", "python", "--checkpoint-every",
                       "100", "--max-wall-hours", "1e-9"), code=3)
        with np.load(timed + "_checkpoint.npz") as z:
            assert int(z["next_cycle"]) == 1  # stopped after its first cycle
        _ok(_run(timed, "--n-cycles", "8", "--kernel", "python", "--checkpoint-every", "100",
                 "--resume"))
        _same_outputs(straight, timed)


def _rewrite(path, **changes):
    data = mcp.load_npz(path)
    for k, v in changes.items():
        data[k] = mcp.string_array(v) if isinstance(v, str) else np.asarray(v)
    mcp.write_npz_atomic(path, data.items())


def test_refusals():
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "r")
        common = ["--kernel", "python", "--checkpoint-every", "4"]
        res = _run(p, "--n-cycles", "8", "--resume", *common)
        assert res.returncode != 0 and "checkpoint" in res.stderr.lower()
        _ok(_run(p, "--n-cycles", "8", "--stop-at-cycle", "4", *common), code=3)
        res = _run(p, "--n-cycles", "8", "--resume", "--seed", "6", *common)
        assert res.returncode != 0 and "seed" in res.stderr, res.stderr[-800:]
        res = _run(p, "--n-cycles", "8", "--resume", "--cluster-sweeps-per-swap", "1", *common)
        assert res.returncode != 0 and "cluster_sweeps_per_swap" in res.stderr
        res = _run(p, "--n-cycles", "3", "--resume", *common)
        assert res.returncode != 0 and "n-cycles" in res.stderr
        _rewrite(p + "_checkpoint.npz", code_hash="0" * 64)
        res = _run(p, "--n-cycles", "8", "--resume", *common)
        assert res.returncode != 0 and "--allow-code-change" in res.stderr
        _ok(_run(p, "--n-cycles", "8", "--resume", "--allow-code-change", *common))
        for extra in (["--checkpoint-every", "2"], ["--resume"], ["--max-wall-hours", "1"],
                      ["--stop-at-cycle", "2"]):
            res = _run(os.path.join(tmp, "h5"), "--n-cycles", "4", "--kernel", "python",
                       "--save-configurations", *extra)
            assert res.returncode != 0 and "save-configurations" in res.stderr, extra
        res = _run(os.path.join(tmp, "x"), "--n-cycles", "4", "--kernel", "python",
                   "--init-from", p + "_final_state.npz", "--init-state", "aggregated")
        assert res.returncode != 0 and "--init-from" in res.stderr


def test_stale_temporaries_are_removed():
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "t")
        stale = p + "_checkpoint.npz.abc" + mcp.TMP_SUFFIX
        with open(stale, "w") as fh:
            fh.write("partial")
        _ok(_run(p, "--n-cycles", "4", "--kernel", "python", "--checkpoint-every", "2"))
        assert not os.path.exists(stale)
        assert not glob.glob(os.path.join(tmp, "*" + mcp.TMP_SUFFIX))


def test_init_from_nearest_temperature():
    with tempfile.TemporaryDirectory() as tmp:
        a, b = os.path.join(tmp, "a"), os.path.join(tmp, "b")
        _ok(_run(a, "--n-cycles", "6", "--kernel", "python"))
        with np.load(a + "_final_state.npz") as z:
            saved = {k: [z[mcp.lane_key(k, "coords")], z[mcp.lane_key(k, "counts")]]
                     for k in range(4)}
            assert z["kind"][()] == mcp.FINAL_STATE_KIND
        # 300 -> saved 290 (lane 0); 362 -> saved 350 (lane 2); 380 -> lane 3
        cmd = [sys.executable, os.path.join(HERE, "remd_multichain.py")] + [
            x if x != "290,320,350,380" else "300,362,380" for x in BASE] + [
            "--n-cycles", "2", "--kernel", "python", "--init-from", a + "_final_state.npz",
            "--out-prefix", b]
        _ok(subprocess.run(cmd, capture_output=True, text=True, cwd=HERE))
        with open(b + "_run_summary.json") as fh:
            init = json.load(fh)["initial_states"]
        for entry, lane in zip(init, (0, 2, 3)):
            assert entry["init_kind"] == "init_from"
            assert [entry["init_m_intra"], entry["init_m_inter"]] == saved[lane][1].tolist()


def test_extension_into_old_window_warns():
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "w")
        common = ["--kernel", "python", "--checkpoint-every", "5"]
        _ok(_run(p, "--n-cycles", "10", *common))           # window [5, 10)
        res = _ok(_run(p, "--n-cycles", "12", "--resume", *common))  # wants [6, 12)
        assert "post-burn-in" in res.stderr
        with np.load(p + "_distributions.npz") as z:
            assert z["coord_post_burnin_start_cycle"].tolist() == [5, 5, 5, 5]
        with open(p + "_run_summary.json") as fh:
            v2 = json.load(fh)["equilibration_v2"]
        assert v2["coord_window_exact"] is False and v2["resumed_from_cycle"] == 10


def test_resume_does_not_need_the_init_from_source():
    with tempfile.TemporaryDirectory() as tmp:
        src, b = os.path.join(tmp, "src"), os.path.join(tmp, "b")
        _ok(_run(src, "--n-cycles", "4", "--kernel", "python"))
        common = ["--n-cycles", "8", "--kernel", "python", "--checkpoint-every", "2",
                  "--init-from", src + "_final_state.npz"]
        _ok(_run(b, *common, "--stop-at-cycle", "4"), code=3)
        # The warm-start source changes (e.g. its run is extended) after the start.
        _ok(_run(src, "--n-cycles", "6", "--kernel", "python"))
        _ok(_run(b, *common, "--resume"))
        with open(b + "_run_summary.json") as fh:
            summ = json.load(fh)
        assert summ["independent_initialization"] is False  # lanes come from one run
        res = _ok(_run(b, *common, "--print-fingerprint"))
        with np.load(b + "_final_state.npz") as z:
            assert res.stdout.strip().splitlines()[-1] == str(z["fingerprint"][()])


def test_shrinking_n_cycles_before_any_accumulation():
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "s")
        common = ["--kernel", "python", "--checkpoint-every", "2"]
        _ok(_run(p, "--n-cycles", "20", "--stop-at-cycle", "4", *common), code=3)  # window 10
        res = _ok(_run(p, "--n-cycles", "6", "--resume", *common))   # wants 3, only 4.. left
        assert "post-burn-in" in res.stderr
        with np.load(p + "_distributions.npz") as z:
            assert z["coord_post_burnin_start_cycle"].tolist() == [4] * 4
            assert z["coord_n_post_cycles"].tolist() == [2] * 4      # cycles 4 and 5
            assert np.isfinite(z["coord_P_degree"]).all()
        with open(p + "_run_summary.json") as fh:
            assert json.load(fh)["equilibration_v2"]["coord_window_exact"] is False


def test_report_tools_read_checkpoints():
    import equil_v2_report as rep
    with tempfile.TemporaryDirectory() as tmp:
        a, b = os.path.join(tmp, "a"), os.path.join(tmp, "b")
        common = ["--n-cycles", "12", "--kernel", "python", "--checkpoint-every", "6"]
        _ok(_run(a, *common))
        _ok(_run(b, *common, "--init-state", "aggregated"))
        ck_a = mcp.load_npz(a + "_checkpoint.npz")
        out = rep.progress(ck_a)
        assert out["cycles_done"] == 12 and out["round_trips"] >= 0
        half = dict(ck_a, next_cycle=np.int64(6), swap_props=ck_a["swap_props"] // 2,
                    swap_accs=ck_a["swap_accs"] // 2)
        assert rep.progress(ck_a, half)["round_trips"] <= out["round_trips"]  # windowed
        rows = rep.hysteresis(ck_a, mcp.load_npz(b + "_checkpoint.npz"), burnin_frac=0.5)
        assert len(rows) == 4 and all("z_fmax" in r for r in rows)
        assert rep.main(["progress", a + "_checkpoint.npz", "--burnin-frac", "0.5"]) == 0


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"ok  {fn.__name__}", flush=True)
    print(f"{len(fns)} tests passed")
