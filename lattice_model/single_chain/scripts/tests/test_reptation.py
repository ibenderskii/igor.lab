#!/usr/bin/env python3
"""Opt-in reptation (slithering-snake) moves in the single-chain sampler.

1. Off by default: reptation_fraction = 0 draws nothing extra (3 counter rows,
   identical run_remd output); invalid fractions are refused.
2. Python == Numba in lockstep with reptation on, for every model in
   test_isaw_kernels.MODELS, with and without bending (state, counters, RNG).
3. Exact stationary distribution: for N = 8 every SAW is enumerated and the
   sampled P(m) and <n_bend> (Numba kernel, reptation fraction 0.5 and 0.9)
   must match exp(-u) weights, for hs and local_coordination_saturation.
4. run_remd with reptation: python == numba == 2 workers; the move-acceptance
   CSV gets a "reptation" row per lane.
5. run_chain_length_transfer.py forwards --reptation-fraction only when given.

Run:  python lattice_model/single_chain/scripts/tests/test_reptation.py
"""
from __future__ import annotations

import copy
import csv
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

AUTO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AUTO))
sys.path.insert(0, str(AUTO / "tests"))
import remd_uniform_chain_2_new as R  # noqa: E402
import isaw_kernels as K  # noqa: E402
from test_isaw_kernels import MODELS, _snap  # noqa: E402

TREF, TSCALE = 320.0, 80.0


def lockstep(model, params, N, T, kb, f, steps=3000, warm=1500):
    random.seed(N)
    rep = R.Replica(T=T, state=R.ChainState.initial_straight(N, T, model, params, TREF, TSCALE))
    R.mc_sweep(rep, warm, model, params, TREF, TSCALE, kb, N, reptation_fraction=f)
    a, b = copy.deepcopy(rep), copy.deepcopy(rep)
    s0 = random.getstate()
    R.mc_sweep(a, steps, model, params, TREF, TSCALE, kb, N, reptation_fraction=f)
    sa = random.getstate()
    random.setstate(s0)
    K.mc_sweep_numba(R, b, steps, model, params, TREF, TSCALE, kb, N, reptation_fraction=f)
    assert (_snap(a), sa) == (_snap(b), random.getstate()), (model, N, T, kb, f)
    assert R.contact_count(a.state.chain, a.state.occ) == a.state.m
    assert R.count_bends(a.state.chain) == a.state.n_bend
    return a.move_counters


def enumerate_saws(N):
    """Every N-bead SAW with bead 0 at the origin (= all SAWs up to translation)."""
    out, chain, occ = [], [(0, 0, 0)], {(0, 0, 0)}

    def grow():
        if len(chain) == N:
            out.append(list(chain))
            return
        x, y, z = chain[-1]
        for dx, dy, dz in R.NN_VECS:
            p = (x + dx, y + dy, z + dz)
            if p not in occ:
                chain.append(p); occ.add(p)
                grow()
                chain.pop(); occ.discard(p)
    grow()
    return out


_SAW_STATES = {}


def saw_states(N):
    """(m, coordination histogram, n_bend) of every SAW, grouped with multiplicities."""
    if N not in _SAW_STATES:
        groups = {}
        for c in enumerate_saws(N):
            m, hist = R.contact_count_and_coordination_histogram(c, set(c))
            key = (int(m), tuple(int(h) for h in hist), int(R.count_bends(c)))
            groups[key] = groups.get(key, 0) + 1
        _SAW_STATES[N] = groups
    return _SAW_STATES[N]


def exact_check(model, params, T, kb, f, N=8, n_rec=150_000, every=25):
    groups = saw_states(N)
    local = R.configuration_dependent_model(model)
    ms, bends, logw = [], [], []
    for (m, hist, nb), mult in groups.items():
        u = R.reduced_contact_potential_state(m, hist if local else None,
                                              T, model, params, TREF, TSCALE, N) + kb * nb
        ms.append(m); bends.append(nb); logw.append(np.log(mult) - u)
    ms, bends, logw = np.array(ms), np.array(bends), np.array(logw)
    w = np.exp(logw - logw.max()); w /= w.sum()
    p_exact = np.bincount(ms, weights=w)
    nb_exact = float((w * bends).sum())
    random.seed(17)
    rep = R.Replica(T=T, state=R.ChainState.initial_straight(N, T, model, params, TREF, TSCALE))
    K.mc_sweep_numba(R, rep, 20_000, model, params, TREF, TSCALE, kb, N, reptation_fraction=f)
    rec_m = np.empty(n_rec, dtype=np.int64); rec_b = np.empty(n_rec)
    for i in range(n_rec):
        K.mc_sweep_numba(R, rep, every, model, params, TREF, TSCALE, kb, N, reptation_fraction=f)
        rec_m[i] = rep.state.m; rec_b[i] = rep.state.n_bend
    p_mc = np.bincount(rec_m, minlength=p_exact.size)[: p_exact.size] / n_rec
    # batch-means standard errors (50 batches)
    batches = np.array([np.bincount(b_, minlength=p_exact.size)[: p_exact.size] / b_.size
                        for b_ in np.array_split(rec_m, 50)])
    se = batches.std(0, ddof=1) / np.sqrt(50) + 1e-4
    z = np.abs(p_mc - p_exact) / se
    nb_se = np.array([b_.mean() for b_ in np.array_split(rec_b, 50)]).std(ddof=1) / np.sqrt(50)
    assert z.max() < 5.0, (model, T, kb, f, p_mc.round(4), p_exact.round(4), z.round(1))
    assert abs(rec_b.mean() - nb_exact) < 5 * nb_se + 1e-3, (rec_b.mean(), nb_exact, nb_se)
    print(f"exact N={N} {model:31s} T={T:5.1f} kb={kb} f={f}: {sum(groups.values())} SAWs, "
          f"max |P_mc-P_exact|/se = {z.max():.2f}, <n_bend> {rec_b.mean():.3f} vs {nb_exact:.3f}")


def main() -> int:
    n = 0
    # 1. off by default
    for bad in (-0.1, 1.0, float("nan")):
        try:
            R.validate_reptation_fraction(bad)
            raise AssertionError(f"accepted reptation_fraction={bad}")
        except ValueError:
            n += 1
    kw = dict(N=16, Ts=np.array([290.0, 330.0, 360.0]), steps_per_swap=200, n_cycles=6,
              model_name="hs", params=MODELS["hs"], Tref=TREF, Tscale=TSCALE, seed=3,
              verbose=False, kernel="python")
    r0, sp0, sa0 = R.run_remd(**kw)
    r1, sp1, sa1 = R.run_remd(**kw, reptation_fraction=0.0)
    assert all(a.move_counters.shape == (3, 4) for a in r0 + r1)
    assert [a.E_traj + a.C_traj + a.Rg_traj for a in r0] == [a.E_traj + a.C_traj + a.Rg_traj for a in r1]
    assert sp0.tolist() == sp1.tolist() and sa0.tolist() == sa1.tolist()
    print("reptation_fraction=0: identical to the default sweep, 3 counter rows")
    n += 2
    if not K.NUMBA_AVAILABLE:
        print("numba not installed: lockstep and exact checks skipped")
    else:
        # 2. lockstep
        for model, params in MODELS.items():
            for N in (5, 12, 40):
                for T, kb, f in ((280.0, 0.0, 0.3), (360.0, 0.6, 0.5), (320.0, 0.2, 0.9)):
                    c = lockstep(model, params, N, T, kb, f)
                    assert c.shape == (4, 4) and c[3, 0] > 0 and c[3, 3] > 0
                    n += 1
        print(f"lockstep python == numba with reptation: {len(MODELS)} models x 3 N x 3 settings")
        # 3. exact stationary distribution
        for model, params, T, kb, f in (("hs", [415.59484, 1.582392], 360.0, 0.0, 0.5),
                                        ("hs", [600.0, 2.6], 400.0, 0.5, 0.9),
                                        ("local_coordination_saturation", MODELS["local_coordination_saturation"],
                                         300.0, 0.3, 0.5)):
            exact_check(model, params, T, kb, f)
            n += 1
    # 4. run_remd with reptation, all execution paths
    kw = dict(N=16, Ts=np.array([290.0, 320.0, 350.0]), steps_per_swap=150, n_cycles=6,
              model_name="local_coordination_saturation", params=MODELS["local_coordination_saturation"],
              Tref=TREF, Tscale=TSCALE, seed=5, verbose=False, kappa_bend=0.3, reptation_fraction=0.4)

    def run(**extra):
        reps, sp, sa = R.run_remd(**kw, **extra)
        assert all(r.move_counters.shape == (4, 4) and r.move_counters[3, 0] > 0 for r in reps)
        return reps, ([r.E_traj + r.C_traj + r.Rg_traj for r in reps], sp.tolist(), sa.tolist())

    reps, py = run(kernel="python", rng_scheme="per-lane")
    if K.NUMBA_AVAILABLE:
        assert py == run(kernel="numba", rng_scheme="per-lane")[1]
        assert py == run(kernel="numba", n_workers=2)[1]
        print("run_remd with reptation: python == numba == 2 workers")
        n += 2
    with tempfile.TemporaryDirectory() as d:
        path = R.save_move_acceptance_csv(reps, kw["Ts"], str(Path(d) / "run"))
        rows = list(csv.DictReader(open(path)))
        assert [r["move_type"] for r in rows] == ["pivot", "crankshaft", "end", "reptation"] * 3
        n += 1
    # 5. transfer script forwarding (dry run)
    with tempfile.TemporaryDirectory() as d:
        fs = []
        for i in (1, 2):
            f = Path(d) / f"fit{i}.json"
            f.write_text(json.dumps({"model": "hs", "params": {"h": 368.1, "s": 1.356}, "Tref": 320.0,
                                     "Tscale": 80.0, "rg_scale": 0.4632, "fit_chain_length": 44}))
            fs += ["--fit-summary", f"F{i}={f}"]
        for extra, want in (([], False), (["--reptation-fraction", "0.5"], True)):
            r = subprocess.run([sys.executable, str(AUTO / "run_chain_length_transfer.py"), "--N", "30", *fs,
                                "--nT", "4", "--seeds", "1", "--outdir", str(Path(d) / "out"), "--dry-run",
                                *extra], capture_output=True, text=True)
            assert r.returncode == 0, r.stderr[-2000:]
            cmds = [ln for ln in r.stdout.splitlines() if "remd_uniform_chain_2_new.py" in ln]
            assert len(cmds) == 2 and all(("--reptation-fraction 0.5" in c) == want for c in cmds), cmds
            n += 1
    print("transfer script forwards --reptation-fraction only when given")
    print(f"reptation: ALL PASSED ({n} checks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
