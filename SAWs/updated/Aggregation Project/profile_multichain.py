#!/usr/bin/env python3
"""Profile the multichain REMD cycle (equilibration v2, Change 4).

Measures seconds per cycle of ``remd_multichain.run_remd_multichain`` for one
configuration, from a dispersed start or from saved starting states, and
optionally a cProfile breakdown of the MAIN process (the serial part that caps
multi-worker speed).  The sampler is imported from ``--code-root`` so the same
driver measures any version of the code (e.g. ``main`` extracted with git
archive, or this working tree) on identical inputs.

Per-cycle wall times are taken from the first swap attempt of every cycle
(``attempt_swap`` is wrapped), so start-up (self-check, initialization, pool
spawn) is excluded and the first ``--warmup`` cycles are dropped.

Examples
--------
  # build 48 aggregated starting states once (new code only), in parallel
  python profile_multichain.py --make-init agg_M128.npz --M 128 --N 96 --L 59 --nT 48
  # time 100 cycles, 8 workers, from those states
  python profile_multichain.py --M 128 --N 96 --L 59 --nT 48 --cycles 100 --workers 8 \
      --init-npz agg_M128.npz
  # main-process breakdown
  python profile_multichain.py ... --cprofile out.prof --top 30
"""
from __future__ import annotations

import argparse
import cProfile
import json
import os
import pstats
import sys
import time

import numpy as np

HS = "558.879803466925,2.0099937029926584"


def _init_lane(args):
    """Worker: attach-growth state of one lane (new code only)."""
    code_root, M, N, L, seed = args
    sys.path.insert(0, code_root)
    import multichain_state as mcs
    return mcs.initialize_aggregated_state(M, N, L, seed=seed).coords_unwrapped


def make_init(path, code_root, M, N, L, nT, seed, workers):
    from multiprocessing import get_context
    sys.path.insert(0, code_root)
    import remd_multichain as rm
    jobs = [(code_root, M, N, L, rm._init_lane_seed(seed, k)) for k in range(nT)]
    with get_context("spawn").Pool(max(1, workers)) as pool:
        coords = pool.map(_init_lane, jobs)
    np.savez(path, coords=np.array(coords, dtype=np.int64), M=M, N=N, L=L, seed=seed)
    print(f"wrote {path}: {nT} aggregated lanes of M={M} N={N} L={L}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--code-root", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--M", type=int, default=128)
    ap.add_argument("--N", type=int, default=96)
    ap.add_argument("--L", type=int, default=59)
    ap.add_argument("--nT", type=int, default=48)
    ap.add_argument("--Tmin", type=float, default=280.0)
    ap.add_argument("--Tmax", type=float, default=360.0)
    ap.add_argument("--model", default="hs")
    ap.add_argument("--params", default=HS)
    ap.add_argument("--Tref", type=float, default=320.0)
    ap.add_argument("--Tscale", type=float, default=80.0)
    ap.add_argument("--cycles", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--kernel", default="numba")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--init-npz", default=None,
                    help="start every lane from saved coordinates (key 'coords', (nT,M,N,3))")
    ap.add_argument("--make-init", default=None, metavar="NPZ",
                    help="build attach-growth starting states into NPZ and exit")
    ap.add_argument("--extra", default="{}",
                    help="JSON dict of extra run_remd_multichain keyword arguments")
    ap.add_argument("--cprofile", default=None, help="write main-process cProfile stats here")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--json", default=None, help="append a JSON result line to this file")
    args = ap.parse_args(argv)

    if args.make_init:
        make_init(args.make_init, args.code_root, args.M, args.N, args.L, args.nT, args.seed,
                  args.workers)
        return 0

    sys.path.insert(0, args.code_root)
    import multichain_state as mcs
    import remd_multichain as rm

    Ts = np.linspace(args.Tmin, args.Tmax, args.nT)
    track = rm._tracks_degrees(args.model, None)
    if args.init_npz:
        with np.load(args.init_npz) as z:
            saved = z["coords"].copy()
        assert saved.shape == (args.nT, args.M, args.N, 3), saved.shape
        stride = rm.INITIALIZATION_SEED_STRIDE
        orig_dispersed = mcs.initialize_dispersed_state

        def from_npz(M, N, L, seed, track_degrees=False, **kw):
            # Only this run's lane seeds map to saved states; anything else (e.g.
            # the kernel self-check's own state) keeps the original initializer.
            lane, rem = divmod(int(seed) - args.seed, stride)
            if rem or not 0 <= lane < len(saved):
                return orig_dispersed(M, N, L, seed=seed, track_degrees=track_degrees, **kw)
            return mcs.make_state(saved[lane], L, track_degrees=track_degrees)
        rm.mcs.initialize_dispersed_state = from_npz

    stamps = []
    left = {"n": 0}
    orig_swap = rm.attempt_swap
    n_pairs = args.nT - 1

    def timed_swap(*a, **k):
        # Stamp the first swap call of every cycle; cycle c (parity c % 2) makes
        # ceil(n_pairs / 2) calls when even and floor(n_pairs / 2) when odd.
        if left["n"] == 0:
            c = len(stamps)
            stamps.append(time.perf_counter())
            left["n"] = (n_pairs + 1) // 2 if c % 2 == 0 else n_pairs // 2
        left["n"] -= 1
        return orig_swap(*a, **k)

    rm.attempt_swap = timed_swap
    kw = dict(n_chains=args.M, chain_length=args.N, box_size=args.L, Ts=Ts,
              local_sweeps_per_swap=1, translation_sweeps_per_swap=1,
              reptation_sweeps_per_swap=1, rotation_sweeps_per_swap=1,
              n_cycles=args.cycles + args.warmup, model_name=args.model,
              params=[float(v) for v in args.params.split(",")], Tref=args.Tref,
              Tscale=args.Tscale, seed=args.seed, n_workers=args.workers, verbose=False,
              burnin_frac=0.5, kernel=args.kernel)
    kw.update(json.loads(args.extra))
    prof = cProfile.Profile() if args.cprofile else None
    t0 = time.perf_counter()
    if prof:
        prof.enable()
    reps, sp, sa, wh = rm.run_remd_multichain(**kw)
    if prof:
        prof.disable()
    t_end = time.perf_counter()
    stamps.append(t_end)
    dt = np.diff(np.array(stamps))[args.warmup:]
    lcf = float(np.mean([np.mean(r.lcf_traj[-10:]) for r in reps]))
    res = {
        "code_root": args.code_root, "M": args.M, "N": args.N, "L": args.L, "nT": args.nT,
        "model": args.model, "workers": args.workers, "kernel": rm.LAST_SAMPLER_INFO.get("kernel"),
        "init": os.path.basename(args.init_npz) if args.init_npz else "dispersed",
        "cycles_timed": int(dt.size), "s_per_cycle_mean": float(dt.mean()),
        "s_per_cycle_median": float(np.median(dt)), "s_per_cycle_last20": float(dt[-20:].mean()),
        "startup_s": float(stamps[0] - t0), "mean_fmax_last10": lcf,
        "profiled": bool(prof), "extra": json.loads(args.extra),
    }
    print(json.dumps(res))
    if args.json:
        with open(args.json, "a") as fh:
            fh.write(json.dumps(res) + "\n")
    if prof:
        prof.dump_stats(args.cprofile)
        st = pstats.Stats(args.cprofile)
        st.sort_stats("tottime").print_stats(args.top)
    return 0


if __name__ == "__main__":
    sys.exit(main())
