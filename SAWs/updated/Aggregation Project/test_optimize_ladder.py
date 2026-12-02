#!/usr/bin/env python3
"""Tests for optimize_ladder.py (thermodynamic-length REMD ladder re-spacing).

Run:  python test_optimize_ladder.py      (or: python -m pytest -q test_optimize_ladder.py)
"""
from __future__ import annotations

import contextlib
import csv
import io
import math
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import multichain_config_io as mcio  # noqa: E402
import optimize_ladder as ol  # noqa: E402
import remd_uniform_chain_2_new as remd  # noqa: E402

SUMMARY = {"M": 4, "N": 30, "L": 40, "model": "hs", "params": [558.9, 2.01],
           "lambda_intra": 1.0, "lambda_inter": 1.0, "kappa_bend": 0.0,
           "cooperativity": "global", "seed": 1}
BUMP = (2.0e4, 6.0e4, 320.0, 8.0)  # sigma(T) = s0 + A exp(-(T-Tc)^2 / (2 w^2))


# ----------------------------------------------------------------------------- helpers

def _main(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = ol.main([str(a) for a in argv])
    return rc, out.getvalue(), err.getvalue()


def _write_run(d, name, Ts, props, accs, summary=None):
    prefix = os.path.join(d, name)
    with contextlib.redirect_stdout(io.StringIO()):
        path = mcio.save_swap_csv(np.asarray(props), np.asarray(accs), Ts, prefix)
        if summary is not None:
            mcio.save_run_summary(summary, prefix + "_run_summary.json")
    return path


def _temps(stdout):
    line = [ln for ln in stdout.splitlines() if ln.startswith("--temps ")]
    assert len(line) == 1, stdout
    return np.array(remd.parse_params_string(line[0].split(" ", 1)[1]))


def _sigma(T):
    s0, A, Tc, w = BUMP
    return s0 + A * np.exp(-0.5 * ((T - Tc) / w) ** 2)


def _true_acceptance(Ts):
    """Gaussian model: a = erfc(sigma(T_mid) |dbeta| / 2), sigma at the pair midpoint."""
    Ts = np.asarray(Ts, dtype=float)
    x = _sigma(0.5 * (Ts[:-1] + Ts[1:])) * np.abs(1.0 / Ts[:-1] - 1.0 / Ts[1:]) / 2.0
    return np.array([math.erfc(v) for v in x])


def _mock_counts(Ts, prop=200000):
    a = _true_acceptance(Ts)
    return np.full(a.size, prop, dtype=np.int64), np.round(a * prop).astype(np.int64)


def _lengths_from_counts(props, accs, metric="erfc"):
    pooled = ol.pool(props, accs)
    a, _ = ol.clamp_acceptance(pooled.a, pooled.prop)
    return ol.thermodynamic_lengths(a, metric)


# ----------------------------------------------------------------------------- math

def test_chi2_sf_closed_forms():
    for x in (1e-3, 0.5, 1.0, 3.0, 9.21034037197618, 40.0, 200.0):
        assert abs(ol.chi2_sf(x, 2) - math.exp(-x / 2)) <= 1e-13 * max(1.0, math.exp(-x / 2)) + 1e-300
        assert abs(ol.chi2_sf(x, 1) - math.erfc(math.sqrt(x / 2))) <= 1e-12 * math.erfc(math.sqrt(x / 2)) + 1e-15
        q4 = math.exp(-x / 2) * (1 + x / 2)
        assert abs(ol.chi2_sf(x, 4) - q4) <= 1e-12 * q4 + 1e-15
    assert abs(ol.chi2_sf(3.841458820694124, 1) - 0.05) < 1e-12
    assert ol.chi2_sf(0.0, 3) == 1.0


def test_erfcinv_roundtrip():
    for y in (1e-300, 1e-12, 1e-4, 0.05, 0.3, 0.5, 0.9, 1.0 - 1e-12, 1.0, 1.5):
        x = ol.erfcinv(y)
        assert abs(math.erfc(x) - y) <= 1e-14 * y, (y, x)
    assert abs(ol.erfcinv(math.erfc(1.2345)) - 1.2345) < 1e-14


def test_identity_ladder_uniform_in_lnT():
    Ts = np.geomspace(280.0, 360.0, 16)
    props, accs = np.full(15, 100000), np.full(15, 40000)
    new = ol.optimize_ladder(Ts, _lengths_from_counts(props, accs), 16)
    assert np.allclose(new, Ts, rtol=1e-9, atol=0.0)
    assert new[0] == Ts[0] and new[-1] == Ts[-1]


def test_mock_transition_equalises_true_acceptance():
    Ts = np.linspace(280.0, 360.0, 24)
    a_orig = _true_acceptance(Ts)
    assert a_orig.max() / a_orig.min() > 10.0  # the bump makes the linear ladder bad
    new = ol.optimize_ladder(Ts, _lengths_from_counts(*_mock_counts(Ts)), 24)
    a_new = _true_acceptance(new)
    assert np.all(np.diff(new) > 0) and new[0] == 280.0 and new[-1] == 360.0
    assert a_new.max() / a_new.min() <= 1.15, a_new
    assert np.all(np.abs(a_new / a_new.mean() - 1.0) <= 0.15), a_new


def test_coarsen_refine_consistency():
    Ts = np.linspace(280.0, 360.0, 24)
    for metric in ol.METRICS:
        ds = _lengths_from_counts(*_mock_counts(Ts), metric=metric)
        S = ds.sum()
        coarse, fine = ol.optimize_ladder(Ts, ds, 12), ol.optimize_ladder(Ts, ds, 23)
        assert np.allclose(fine[::2], coarse, rtol=1e-12, atol=0.0)
        ds_c = np.diff(ol.length_at(Ts, ds, coarse))
        ds_f = np.diff(ol.length_at(Ts, ds, fine))
        assert np.allclose(ds_c, S / 11, rtol=1e-9) and np.allclose(ds_f, S / 22, rtol=1e-9)
        assert np.allclose(ds_f[0::2] + ds_f[1::2], ds_c, rtol=1e-9)
        a_c = ol.predicted_acceptance(ds_c, metric)
        a_f = ol.predicted_acceptance(ds_f, metric)
        if metric == "erfc":  # erfcinv(a_f) = erfcinv(a_c) / 2
            expect = np.array([math.erfc(ol.erfcinv(v) / 2) for v in a_c])
        else:                 # exp(-(ds/2)^2) = a_c^(1/4)
            expect = a_c ** 0.25
        for half in (a_f[0::2], a_f[1::2]):  # both halves of each coarse pair
            assert np.allclose(half, expect, rtol=1e-9)
            assert np.all(half > a_c)


def test_sqrt_ln_a_formula():
    a = np.array([0.02, 0.2, 0.5, 0.9])
    ds = ol.thermodynamic_lengths(a, "sqrt-ln-a")
    assert np.allclose(ds, np.sqrt(-np.log(a)), rtol=1e-15)
    assert np.allclose(ol.predicted_acceptance(ds, "sqrt-ln-a"), np.exp(-ds ** 2), rtol=1e-15)
    assert np.allclose(ol.predicted_acceptance(ds, "sqrt-ln-a"), a, rtol=1e-14)
    with tempfile.TemporaryDirectory() as d:
        Ts = np.linspace(280.0, 360.0, 12)
        props, accs = _mock_counts(Ts)
        path = _write_run(d, "r", Ts, props, accs, SUMMARY)
        out_csv = os.path.join(d, "pred.csv")
        rc, out, err = _main([path, "--metric", "sqrt-ln-a", "--n-lanes", 9, "--out-csv", out_csv])
        assert rc == 0, err
        with open(out_csv, newline="") as fh:
            rows = list(csv.DictReader(fh))
        S = np.sqrt(-np.log(accs / props)).sum()
        ds_new = np.array([float(r["ds"]) for r in rows])
        a_pred = np.array([float(r["predicted_acceptance"]) for r in rows])
        assert len(rows) == 8 and np.allclose(ds_new, S / 8, rtol=1e-9)
        assert np.allclose(a_pred, np.exp(-ds_new ** 2), rtol=1e-14)


# ----------------------------------------------------------------------------- refusals & warnings

def test_clamping_warning():
    Ts = np.geomspace(280.0, 360.0, 6)
    props = np.full(5, 1000)
    accs = np.array([0, 1000, 400, 400, 400])
    a, idx = ol.clamp_acceptance(accs / props, props)
    assert list(idx) == [0, 1] and a[0] == 0.5 / 1000 and a[1] == 1.0 - 0.5 / 1000
    with tempfile.TemporaryDirectory() as d:
        rc, out, err = _main([_write_run(d, "r", Ts, props, accs, SUMMARY)])
    assert rc == 0, err
    assert "clamped" in err and "0 (a=0)" in err and "1 (a=1)" in err
    assert len(_temps(out)) == 6


def test_zero_proposals_refused():
    Ts = np.geomspace(280.0, 360.0, 6)
    props, accs = np.array([100, 100, 100, 0, 100]), np.array([40, 40, 40, 0, 40])
    try:
        ol.pool(props, accs)
        raise AssertionError("pool accepted proposals == 0")
    except ol.LadderError as exc:
        assert "[3]" in str(exc)
    with tempfile.TemporaryDirectory() as d:
        rc, out, err = _main([_write_run(d, "r", Ts, props, accs, SUMMARY)])
    assert rc == 2 and "proposals == 0" in err


def test_ladder_mismatch_refused():
    Ts = np.geomspace(280.0, 360.0, 8)
    props, accs = np.full(7, 1000), np.full(7, 400)
    shifted = Ts.copy()
    shifted[3] *= 1.0 + 1e-7
    tiny = Ts.copy()
    tiny[3] *= 1.0 + 1e-12
    with tempfile.TemporaryDirectory() as d:
        a = _write_run(d, "a", Ts, props, accs, SUMMARY)
        b = _write_run(d, "b", shifted, props, accs, SUMMARY)
        c = _write_run(d, "c", np.geomspace(280.0, 360.0, 9), np.full(8, 1000), np.full(8, 400), SUMMARY)
        t = _write_run(d, "t", tiny, props, accs, SUMMARY)
        for other in (b, c):
            rc, out, err = _main([a, other])
            assert rc == 2 and "different ladder" in err, err
        rc, out, err = _main([a, t])  # within 1e-9 relative
        assert rc == 0, err


def test_chi2_warning_only_for_heterogeneous_seeds():
    Ts = np.geomspace(280.0, 360.0, 10)
    props = np.full(9, 100000)
    with tempfile.TemporaryDirectory() as d:
        het = [_write_run(d, f"h{s}", Ts, props, np.where(np.arange(9) == 5, 40000 + 4000 * (s == 2), 40000), SUMMARY)
               for s in range(3)]
        hom = [_write_run(d, f"o{s}", Ts, props, np.full(9, 40000 + s - 1), SUMMARY) for s in range(3)]
        rc, out, err = _main(het)
        assert rc == 0 and "seeds disagree" in err and "5 (p=" in err, err
        assert "4 (p=" not in err
        rc, out, err = _main(hom)
        assert rc == 0 and "seeds disagree" not in err, err
    pooled = ol.pool(np.full((3, 9), 100000), np.full((3, 9), 40000))
    assert pooled.dof == 2 and np.all(pooled.chi2 == 0.0) and np.all(pooled.pvalue == 1.0)


def test_run_summary_checks():
    Ts = np.geomspace(280.0, 360.0, 6)
    props, accs = np.full(5, 1000), np.full(5, 400)
    no_coop = {k: v for k, v in SUMMARY.items() if k != "cooperativity"}
    with tempfile.TemporaryDirectory() as d:
        a = _write_run(d, "a", Ts, props, accs, SUMMARY)
        bend = _write_run(d, "bend", Ts, props, accs, dict(SUMMARY, kappa_bend=0.5))
        par = _write_run(d, "par", Ts, props, accs, dict(SUMMARY, params=[558.9, 2.02]))
        tol = _write_run(d, "tol", Ts, props, accs, dict(no_coop, seed=2))
        bare = _write_run(d, "bare", Ts, props, accs, None)
        rc, out, err = _main([a, bend])
        assert rc == 2 and "kappa_bend" in err, err
        rc, out, err = _main([a, par])
        assert rc == 2 and "'params'" in err, err
        rc, out, err = _main([a, tol])  # missing key and differing seed tolerated
        assert rc == 0 and "WARNING" not in err, err
        rc, out, err = _main([a, bare])
        assert rc == 0 and "no run summary" in err, err


def test_window_and_csvs_are_exclusive():
    with tempfile.TemporaryDirectory() as d:
        Ts = np.geomspace(280.0, 360.0, 4)
        path = _write_run(d, "r", Ts, np.full(3, 10), np.full(3, 4), SUMMARY)
        rc, out, err = _main([path, "--window", path, path])
        assert rc == 2 and "either" in err
        rc, out, err = _main([])
        assert rc == 2 and "either" in err


# ----------------------------------------------------------------------------- CLI

def test_cli_round_trip():
    Ts = np.linspace(280.0, 360.0, 24)
    props, accs = _mock_counts(Ts)
    with tempfile.TemporaryDirectory() as d:
        csvs = [_write_run(d, f"seed{s}", Ts, props, accs + (s - 1), dict(SUMMARY, seed=s))
                for s in range(3)]
        npz, out_csv = os.path.join(d, "ladder.npz"), os.path.join(d, "pred.csv")
        rc, out, err = _main(csvs + ["--n-lanes", 20, "--out-npz", npz, "--out-csv", out_csv])
        assert rc == 0 and "WARNING" not in err, err
        temps = remd.validate_temperature_ladder(_temps(out))
        assert temps.size == 20 and temps[0] == 280.0 and temps[-1] == 360.0
        with np.load(npz) as z:
            assert np.array_equal(z["temps"], temps)  # repr(float) round-trips exactly
        assert np.array_equal(remd.load_temperatures_from_npz(npz), temps)
        with open(out_csv, newline="") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == 19
        assert np.array_equal([float(r["T_lo"]) for r in rows], temps[:-1])
        assert np.array_equal([float(r["T_hi"]) for r in rows], temps[1:])
        a_pred = np.array([float(r["predicted_acceptance"]) for r in rows])
        assert np.allclose(a_pred, a_pred.mean(), rtol=1e-9)
        assert "total thermodynamic length S" in out


def test_target_acceptance():
    Ts = np.geomspace(280.0, 360.0, 11)
    with tempfile.TemporaryDirectory() as d:
        path = _write_run(d, "r", Ts, np.full(10, 100000), np.full(10, 20000), SUMMARY)
        rc, out, err = _main([path, "--target-acceptance", 0.45])
    assert rc == 0, err
    S = 10 * 2.0 * ol.erfcinv(0.2)
    n = ol.lanes_for_target(S, 0.45)
    assert ol.predicted_acceptance(S / (n - 1)) >= 0.45 > ol.predicted_acceptance(S / (n - 2))
    assert f"acceptance >= 0.45: {n} " in out
    assert _temps(out).size == n  # --n-lanes defaults to the target lane count
    assert ol.lanes_for_target(S, 0.2) == 11  # the measured spacing itself


def test_window_checkpoints():
    Ts = np.linspace(280.0, 360.0, 16)
    win_p, win_a = _mock_counts(Ts)
    base_p = 1000 + 7 * np.arange(15, dtype=np.int64)
    base_a = base_p // 3
    with tempfile.TemporaryDirectory() as d:
        def ck(name, props, accs, cycle, temps=Ts):
            path = os.path.join(d, name)
            np.savez(path, swap_props=np.asarray(props, np.int64), swap_accs=np.asarray(accs, np.int64),
                     temperatures=np.asarray(temps, np.float64), next_cycle=np.int64(cycle))
            return path
        A = ck("A.npz", base_p, base_a, 500)
        B = ck("B.npz", base_p + win_p, base_a + win_a, 2500)
        rc, out, err = _main(["--window", A, B, "--n-lanes", 10])
        assert rc == 0, err
        ref = _write_run(d, "win", Ts, win_p, win_a, SUMMARY)
        rc2, out2, err2 = _main([ref, "--n-lanes", 10])
        assert rc2 == 0 and np.array_equal(_temps(out), _temps(out2))
        rc, out, err = _main(["--window", B, A])
        assert rc == 2 and "next_cycle" in err, err
        C = ck("C.npz", base_p + win_p, base_a + win_a, 2500, temps=Ts * (1 + 1e-6))
        rc, out, err = _main(["--window", A, C])
        assert rc == 2 and "different temperature ladders" in err, err


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"{len(fns)} tests passed")
