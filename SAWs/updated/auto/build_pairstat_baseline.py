#!/usr/bin/env python3
"""Build pairstat baselines (Phase 2) from per-sample athermal configurations.

Sources
-------
umbrella : the per-sample table ``<baseline>_samples.npz`` written by
           ``single_chain_umbrella_sampling.py --save_bond_codes`` (WHAM weights
           included).  ``--baseline`` (the main umbrella NPZ) is optional and, if
           given, is used to cross-check P0(m) and P0(m, Rg) exactly.
ladder   : one or more ``remd_uniform_chain_2_new.py --save-configurations``
           files of an athermal linear-bias ladder (model hs, u = b_l * m, no
           bending); WHAM in m is solved here.  Fallback for long chains.

Outputs
-------
<out>_condmeans.npz   kernel-independent: P0(m), E[n(class, d^2) | m], E[beyond | m],
                      E[Rg | m], E[Rg^2 | m] (calibrate_contact_kernel.py uses this)
<out>_<kernel>_tables.npz   for every --kernel:
      P0_m_obs (n_m, n_fine)   joint athermal mass of m and C_long on a fine grid
      P0_m_rg  (n_m, n_rg)     joint athermal mass of m and Rg_lattice (rg_edges)
      sparse coordination-state tables for local_coordination_saturation
      kernel spec, weights K(d^2), provenance
Because the bias acts on m only, every sample with the same m carries the same
athermal weight, so conditional statistics need no reweighting.

The Hamiltonian contact count m is recomputed from each decoded configuration
and asserted equal to the recorded one; Rg is asserted equal too.

Usage
-----
python build_pairstat_baseline.py --source umbrella --samples RnBaseline44_umbrella_samples.npz \
    --baseline RnBaseline44_umbrella.npz --kernel legacy --kernel ian_switching:0.53:0.08:6 \
    --kernel yagasaki_step:0.53:0.08:6 --out pairstat/N44
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pairstat_common as pc  # noqa: E402
from pairstat_common import ps  # noqa: E402

COORD_BINS = 7


def logsumexp(a, axis=None):
    a = np.asarray(a, dtype=float)
    mx = np.max(a, axis=axis, keepdims=True)
    out = mx + np.log(np.sum(np.exp(a - mx), axis=axis, keepdims=True))
    return np.squeeze(out, axis=axis) if axis is not None else float(out)


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------

def load_umbrella(samples_path: Path) -> Dict[str, np.ndarray]:
    z = np.load(samples_path, allow_pickle=False)
    if str(z["schema"]) != "umbrella_sample_table_v1":
        raise ValueError(f"{samples_path}: unexpected schema {z['schema']}")
    if float(z["kappa_bend"]) != 0.0:
        raise ValueError("bending baselines are not supported by the pairstat builder yet")
    w = np.asarray(z["importance_weights"], dtype=float)
    return dict(N=int(z["N"]), m=np.asarray(z["table_contacts"], dtype=np.int64),
                rg=np.asarray(z["table_rg_lattice"], dtype=float),
                coord=np.asarray(z["table_coordination_histograms"], dtype=np.int64),
                codes=np.asarray(z["table_bond_codes"], dtype=np.uint8),
                logw=np.log(np.where(w > 0, w, np.finfo(float).tiny)),
                c_edges=np.asarray(z["c_edges"], dtype=float),
                rg_edges=np.asarray(z["rg_edges"], dtype=float),
                source=dict(kind="umbrella", samples=str(samples_path), sha256=pc.sha256(samples_path),
                            baseline_output=str(z["baseline_output"]),
                            baseline_output_sha256=str(z["baseline_output_sha256"])))


def load_ladder(paths: List[Path], rg_bins: int) -> Dict[str, np.ndarray]:
    import h5py
    ms, rgs, codes, lanes, b_all = [], [], [], [], None
    N = None
    for f in paths:
        with h5py.File(f, "r") as h:
            if h["snapshots"].attrs.get("status", "complete") != "complete":
                raise ValueError(f"{f}: snapshot file not complete")
            X = h["snapshots/coordinates"][...]                       # (S, L, N, 3)
            saved = h["snapshots/contacts"][...]
            meta = h["metadata"]
            b = np.asarray(meta["linear_coefficient_by_temperature"][...], dtype=float)
            q = np.asarray(meta["quadratic_coefficient_by_temperature"][...], dtype=float)
            kb = float(meta.attrs.get("kappa_bend", 0.0))
        if np.any(q != 0.0) or kb != 0.0:
            raise ValueError(f"{f}: ladder must be linear in m with no bending (got quadratic/bend terms)")
        if b_all is None:
            b_all = b
        elif not np.allclose(b, b_all):
            raise ValueError("ladder files use different bias ladders")
        S, L, n, _ = X.shape
        N = n if N is None else N
        for lane in range(L):
            c = ps.encode_bonds(X[:, lane])
            m = ps.nn_contacts(X[:, lane])
            if not np.array_equal(m, saved[:, lane]):
                raise ValueError(f"{f}: recount != sampler contacts in lane {lane}")
            Xc = X[:, lane].astype(float)
            rg = np.sqrt(((Xc - Xc.mean(1, keepdims=True)) ** 2).sum(-1).mean(-1))
            ms.append(m); rgs.append(rg); codes.append(c); lanes.append(np.full(S, lane))
    m = np.concatenate(ms); lane = np.concatenate(lanes)
    # WHAM in m for biases u_l = b_l m
    Lb = b_all.size
    N_l = np.bincount(lane, minlength=Lb).astype(float)
    mv, inv = np.unique(m, return_inverse=True)
    H = np.bincount(inv).astype(float)
    f = np.zeros(Lb)
    for it in range(200000):
        logD = logsumexp(np.log(N_l)[None, :] + f[None, :] - np.outer(mv, b_all), axis=1)
        fn = -logsumexp(np.log(H)[:, None] - logD[:, None] - np.outer(mv, b_all), axis=0)
        fn -= fn[0]
        if np.max(np.abs(fn - f)) < 1e-11:
            f = fn; break
        f = fn
    else:
        raise RuntimeError("ladder WHAM did not converge")
    logD = logsumexp(np.log(N_l)[None, :] + f[None, :] - np.outer(mv, b_all), axis=1)
    logw = -logD[inv]
    logw -= logsumexp(logw)
    codes_all = np.concatenate(codes)
    X = ps.decode_bonds(codes_all)
    coord = coordination_histograms(X)
    rg_all = np.concatenate(rgs)
    c_edges = np.arange(-0.5, int(m.max()) + 1.5, 1.0)
    pad = 0.02 * (rg_all.max() - rg_all.min())
    rg_edges = np.linspace(rg_all.min() - pad, rg_all.max() + pad, int(rg_bins) + 1)
    return dict(N=int(N), m=m, rg=rg_all, coord=coord, codes=codes_all, logw=logw,
                c_edges=c_edges, rg_edges=rg_edges,
                source=dict(kind="ladder", files=[str(p) for p in paths],
                            sha256=[pc.sha256(p) for p in paths], bias_ladder=b_all.tolist(),
                            wham_iterations=it))


def coordination_histograms(X: np.ndarray, block: int = 512) -> np.ndarray:
    """(S, 7) histogram of nonbonded nearest-neighbour degree k_i (0..6) per configuration."""
    S, N, _ = X.shape
    i, j = np.triu_indices(N, k=3)
    out = np.zeros((S, COORD_BINS), dtype=np.int64)
    Xi = X.astype(np.int64)
    for s0 in range(0, S, block):
        b = Xi[s0:s0 + block]; B = b.shape[0]
        nn = np.abs(b[:, i, :] - b[:, j, :]).sum(-1) == 1
        deg = np.zeros((B, N), dtype=np.int64)
        rows, cols = np.nonzero(nn)
        np.add.at(deg, (rows, i[cols]), 1); np.add.at(deg, (rows, j[cols]), 1)
        for k in range(COORD_BINS):
            out[s0:s0 + B, k] = (deg == k).sum(1)
    return out


# ---------------------------------------------------------------------------
# Main pass
# ---------------------------------------------------------------------------

def build(data: Dict[str, np.ndarray], kernels: List[Dict[str, object]], out: Path,
          fine_width: float, chunk: int, baseline_npz: Path = None) -> None:
    t0 = time.time()
    N = data["N"]; m = data["m"]; rg = data["rg"]; codes = data["codes"]
    S = m.size
    if codes.shape != (S, N - 1):
        raise ValueError("bond codes do not match the sample arrays")
    m_min, m_max = int(m.min()), int(m.max())
    mv = np.arange(m_min, m_max + 1)
    mi = m - m_min
    w = np.exp(data["logw"] - np.max(data["logw"]))
    w /= w.sum()
    # weights must depend on m only (bias acts on m only)
    wmax = np.zeros(mv.size); wmin = np.full(mv.size, np.inf)
    np.maximum.at(wmax, mi, w); np.minimum.at(wmin, mi, w)
    seen = np.bincount(mi, minlength=mv.size) > 0
    if np.any(np.abs(wmax[seen] - wmin[seen]) > 1e-9 * np.maximum(wmax[seen], 1e-300)):
        raise ValueError("athermal weights are not a function of m alone")
    P0_m = np.bincount(mi, weights=w, minlength=mv.size)
    n_m = np.bincount(mi, minlength=mv.size).astype(float)
    sep_edges = np.asarray(ps.DEFAULT_SEP_EDGES); d2v = ps.representable_d2(ps.DEFAULT_D2_MAX)
    nc, nd = sep_edges.size, d2v.size
    sum_counts = np.zeros((mv.size, nc, nd)); sum_beyond = np.zeros((mv.size, nc))
    sum_rg = np.bincount(mi, weights=rg, minlength=mv.size)
    sum_rg2 = np.bincount(mi, weights=rg * rg, minlength=mv.size)
    weights_K = [pc.kernel_weight_vector(k) for k in kernels]
    s_long = [pc.long_range_min_sep(k) for k in kernels]
    obs = [np.zeros(S) for _ in kernels]
    i, j = np.triu_indices(N, k=1)
    sep = j - i
    lut = np.full(ps.DEFAULT_D2_MAX + 1, -1); lut[d2v] = np.arange(nd)
    cls = np.searchsorted(sep_edges, sep, side="right") - 1
    for s0 in range(0, S, chunk):
        X = ps.decode_bonds(codes[s0:s0 + chunk]).astype(np.int64)
        B = X.shape[0]
        d2 = ((X[:, i, :] - X[:, j, :]) ** 2).sum(-1)
        mm = ((d2 == 1) & (sep >= 3)).sum(1)
        if not np.array_equal(mm, m[s0:s0 + B]):
            raise ValueError(f"chunk at {s0}: recounted m differs from the recorded contacts")
        Xf = X.astype(float)
        rgc = np.sqrt(((Xf - Xf.mean(1, keepdims=True)) ** 2).sum(-1).mean(-1))
        if np.max(np.abs(rgc - rg[s0:s0 + B])) > 1e-9:
            raise ValueError(f"chunk at {s0}: recomputed Rg differs from the recorded Rg")
        inr = d2 <= ps.DEFAULT_D2_MAX
        k = np.where(inr, lut[np.minimum(d2, ps.DEFAULT_D2_MAX)], 0)
        flat = (np.arange(B)[:, None] * (nc * nd) + cls[None, :] * nd + k)[inr]
        cnt = np.bincount(flat, minlength=B * nc * nd).reshape(B, nc, nd).astype(float)
        fb = (np.arange(B)[:, None] * nc + cls[None, :])[~inr]
        bey = np.bincount(fb, minlength=B * nc).reshape(B, nc).astype(float)
        np.add.at(sum_counts, mi[s0:s0 + B], cnt)
        np.add.at(sum_beyond, mi[s0:s0 + B], bey)
        for kk, (K, sl) in enumerate(zip(weights_K, s_long)):
            sel = sep >= sl
            obs[kk][s0:s0 + B] = np.where(inr[:, sel], K[np.minimum(d2[:, sel], ps.DEFAULT_D2_MAX)], 0.0).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cond_counts = sum_counts / n_m[:, None, None]
        cond_beyond = sum_beyond / n_m[:, None]
        mean_rg = sum_rg / n_m; mean_rg2 = sum_rg2 / n_m
    out.parent.mkdir(parents=True, exist_ok=True)
    src_json = json.dumps(data["source"], default=str)
    np.savez_compressed(f"{out}_condmeans.npz", schema=np.array(pc.CONDMEANS_SCHEMA), N=np.array(N),
                        m_values=mv, P0_m=P0_m, n_samples_m=n_m, sep_edges=sep_edges, d2_values=d2v,
                        mean_pair_counts=cond_counts, mean_beyond=cond_beyond,
                        mean_rg_lattice=mean_rg, mean_rg2_lattice=mean_rg2,
                        c_edges=data["c_edges"], rg_edges=data["rg_edges"], source=np.array(src_json))
    print(f"wrote {out}_condmeans.npz  (N={N}, {S} samples, m {m_min}..{m_max})")
    # joint (m, Rg) on the baseline's own Rg grid -- the legacy crg_prob construction
    rg_edges = data["rg_edges"]
    ridx = np.searchsorted(rg_edges, rg, side="right") - 1
    ridx = np.where(rg == rg_edges[-1], rg_edges.size - 2, ridx)   # numpy histogram: last bin closed
    if np.any(ridx < 0) or np.any(ridx >= rg_edges.size - 1):
        raise ValueError("Rg samples fall outside rg_edges")
    n_rg = rg_edges.size - 1
    P0_m_rg = np.bincount(mi * n_rg + ridx, weights=w, minlength=mv.size * n_rg).reshape(mv.size, n_rg)
    # cross-check against the umbrella output if available
    check = {}
    if baseline_npz is not None:
        b = np.load(baseline_npz, allow_pickle=False)
        top = max(int(b["c_vals"].max()), m_max) + 1
        cp = np.zeros(top); cp[b["c_vals"].astype(int)] = b["c_prob"]
        mine = np.zeros(top); mine[mv] = P0_m
        check["max_abs_c_prob_diff"] = float(np.max(np.abs(mine - cp)))
        if "crg_prob" in b.files and b["crg_prob"].size and np.array_equal(b["rg_edges"], rg_edges):
            crg = np.asarray(b["crg_prob"])
            ce = np.asarray(b["c_edges"])
            ref = np.zeros((mv.size, n_rg))
            lo = int(round(ce[0] + 0.5))
            for r, mval in enumerate(range(lo, lo + crg.shape[0])):
                if m_min <= mval <= m_max:
                    ref[mval - m_min] = crg[r]
            check["max_abs_crg_prob_diff"] = float(np.max(np.abs(ref - P0_m_rg)))
        print("cross-check vs umbrella output:", check)
        if check.get("max_abs_c_prob_diff", 0) > 1e-10 or check.get("max_abs_crg_prob_diff", 0) > 1e-10:
            raise ValueError(f"pairstat baseline disagrees with the umbrella output: {check}")
    # coordination states for the local model
    coord = np.asarray(data["coord"], dtype=np.int64)
    key = np.concatenate([m[:, None], coord], axis=1)
    states, sidx = np.unique(key, axis=0, return_inverse=True)
    sidx = np.asarray(sidx).ravel()
    state_mass = np.bincount(sidx, weights=w, minlength=states.shape[0])
    for kk, spec in enumerate(kernels):
        x = obs[kk]
        x0 = np.floor(x.min() / fine_width) * fine_width - fine_width
        n_fine = int(np.ceil((x.max() - x0) / fine_width)) + 2
        pos = (x - x0) / fine_width
        f0 = np.floor(pos + 1e-12).astype(np.int64); fr = np.clip(pos - f0, 0.0, 1.0)
        fr[fr < 1e-9] = 0.0
        idx_lo = mi * n_fine + f0; idx_hi = mi * n_fine + np.minimum(f0 + 1, n_fine - 1)
        P0_m_obs = (np.bincount(idx_lo, weights=w * (1 - fr), minlength=mv.size * n_fine)
                    + np.bincount(idx_hi, weights=w * fr, minlength=mv.size * n_fine)).reshape(mv.size, n_fine)
        # sparse (state, fine) and (state, rg) records
        so_lo = sidx * n_fine + f0; so_hi = sidx * n_fine + np.minimum(f0 + 1, n_fine - 1)
        keys = np.concatenate([so_lo, so_hi]); vals = np.concatenate([w * (1 - fr), w * fr])
        uk, inv = np.unique(keys, return_inverse=True)
        mass_obs = np.bincount(np.asarray(inv).ravel(), weights=vals)
        keep = mass_obs > 0
        sr = sidx * n_rg + ridx
        uk2, inv2 = np.unique(sr, return_inverse=True)
        mass_rg = np.bincount(np.asarray(inv2).ravel(), weights=w)
        mean_obs_m = np.bincount(mi, weights=x, minlength=mv.size) / np.maximum(n_m, 1)
        path = Path(f"{out}_{spec['name']}_tables.npz")
        np.savez_compressed(
            path, schema=np.array(pc.PAIRSTAT_TABLE_SCHEMA), N=np.array(N),
            kernel_spec=np.array(pc.spec_to_json(spec)), kernel_weights=weights_K[kk],
            s_long=np.array(s_long[kk]), n_local_pairs=np.array(pc.n_local_pairs(N, spec)),
            m_values=mv, P0_m=P0_m, obs_fine_x0=np.array(x0), obs_fine_width=np.array(fine_width),
            P0_m_obs=P0_m_obs, mean_obs_by_m=mean_obs_m,
            c_edges=data["c_edges"], rg_edges=rg_edges, P0_m_rg=P0_m_rg,
            mean_rg_lattice_by_m=mean_rg,
            state_contacts=states[:, 0], state_histograms=states[:, 1:], state_mass=state_mass,
            state_obs_state=(uk[keep] // n_fine), state_obs_bin=(uk[keep] % n_fine), state_obs_mass=mass_obs[keep],
            state_rg_state=(uk2 // n_rg), state_rg_bin=(uk2 % n_rg), state_rg_mass=mass_rg,
            kappa_bend=np.array(0.0), source=np.array(src_json), cross_check=np.array(json.dumps(check)))
        print(f"wrote {path}  (C_long {x.min():.3f}..{x.max():.3f}, fine bins {n_fine}, "
              f"states {states.shape[0]}, local pairs {pc.n_local_pairs(N, spec)})")
    print(f"done in {time.time() - t0:.1f} s")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["umbrella", "ladder"], required=True)
    ap.add_argument("--samples", type=Path, help="umbrella per-sample table (<baseline>_samples.npz)")
    ap.add_argument("--baseline", type=Path, default=None, help="umbrella main NPZ (cross-check)")
    ap.add_argument("--ladder-h5", type=Path, nargs="*", default=[], help="ladder configuration files")
    ap.add_argument("--rg-bins", type=int, default=60, help="ladder source only")
    ap.add_argument("--kernel", action="append", required=True,
                    help="'legacy' or DEF:a_c:ell:s_loc, e.g. ian_switching:0.53:0.08:6 (repeatable)")
    ap.add_argument("--fine-width", type=float, default=0.05)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--out", type=Path, required=True, help="output prefix")
    a = ap.parse_args()
    if a.source == "umbrella":
        if a.samples is None:
            ap.error("--samples is required for --source umbrella")
        data = load_umbrella(a.samples)
    else:
        if not a.ladder_h5:
            ap.error("--ladder-h5 is required for --source ladder")
        data = load_ladder(a.ladder_h5, a.rg_bins)
        if a.baseline is not None:
            ap.error("--baseline cross-check applies to the umbrella source only")
    if not (0 < a.fine_width <= 1.0) or abs(1.0 / a.fine_width - round(1.0 / a.fine_width)) > 1e-9:
        ap.error("--fine-width must be 1/k for an integer k (keeps integer observables on grid nodes)")
    kernels = [pc.parse_kernel(k) for k in a.kernel]
    names = [k["name"] for k in kernels]
    if len(set(names)) != len(names):
        ap.error("duplicate kernels")
    build(data, kernels, a.out, a.fine_width, a.chunk, a.baseline)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
