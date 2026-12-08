"""Convert the Yagasaki per-frame arrays into the remd_distributions_<N>mer.npz schema.

Input: the extracted package Yagasaki_Distributions_for_Igor (prepared 2026-11-15 by Ian;
per-frame rg_nm.npy / contacts.npy, 50 chains x 1501 frames per condition).  Coil-start
runs only; the globule-start 96-mer/300 K set is kept out on purpose (different preparation).
Default window 500-1500 ns: the first ~200-400 ns are relaxation from the coil start.
Targets for fitting/transfer use 280-360 K only (no claims outside the fit window); the
280-380 K files are for display.

Schema consumed by run_chain_length_transfer.py / the fitter:
  temps (nT,), ct_centers (nC,), ct_hists (nT,nC) density, rg_centers (nR,), rg_hists (nT,nR) density
Contacts are integers -> unit-width bins centred on integers, so density == mass.

Usage: python make_yagasaki_targets.py <Yagasaki_Distributions_for_Igor dir> <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np

PKG, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
t = np.load(PKG / "data" / "time_ns.npy", allow_pickle=False)
manifest = {}


def build(n, temps, t0, t1, rg_bin):
    sel = (t >= t0) & (t <= t1)
    rgs, cts = [], []
    for T in temps:
        d = PKG / "data" / f"coil.n-{n}.T-{T}"
        rgs.append(np.load(d / "rg_nm.npy", allow_pickle=False)[:, sel].ravel())
        cts.append(np.load(d / "contacts.npy", allow_pickle=False)[:, sel].ravel())
    cmax = int(max(c.max() for c in cts))
    ct_centers = np.arange(0, cmax + 1, dtype=float)
    ct_edges = np.arange(-0.5, cmax + 1.0, 1.0)
    lo = np.floor(min(r.min() for r in rgs) / rg_bin) * rg_bin - rg_bin
    hi = np.ceil(max(r.max() for r in rgs) / rg_bin) * rg_bin + rg_bin
    rg_edges = np.arange(lo, hi + 0.5 * rg_bin, rg_bin)
    rg_centers = 0.5 * (rg_edges[1:] + rg_edges[:-1])
    ct_h = np.array([np.histogram(c, bins=ct_edges)[0] for c in cts], float)
    rg_h = np.array([np.histogram(r, bins=rg_edges)[0] for r in rgs], float)
    assert np.all(ct_h.sum(1) == sel.sum() * 50) and np.all(rg_h.sum(1) == sel.sum() * 50)
    ct_h /= ct_h.sum(1, keepdims=True)            # width 1 -> density == mass
    rg_h /= rg_h.sum(1, keepdims=True) * rg_bin   # density in nm^-1
    tag = f"yagasaki_{n}mer_T{temps[0]}-{temps[-1]}_t{t0}-{t1}ns"
    path = OUT / f"{tag}.npz"
    np.savez(
        path,
        temps=np.asarray(temps, float), Ts=np.asarray(temps, float),
        ct_centers=ct_centers, ct_hists=ct_h, rg_centers=rg_centers, rg_hists=rg_h,
        ct_mean_direct=np.array([c.mean() for c in cts]),
        rg_mean_direct=np.array([r.mean() for r in rgs]),
        n_frames_per_T=np.array(sel.sum() * 50),
        window_ns=np.array([t0, t1], float),
        contact_definition=np.array("Yagasaki: isopropyl C3H7 COM < 0.70 nm, |i-j|>=6, raw whole-chain count"),
        recommended_contact_offset=np.array(0.0),
        source=np.array("Yagasaki_Distributions_for_Igor (prepared 2026-11-15), coil-start runs only"),
    )
    manifest[tag] = dict(path=path.name, temps=list(temps), window_ns=[t0, t1],
                         n_ct_bins=int(ct_centers.size), n_rg_bins=int(rg_centers.size),
                         rg_bin_nm=rg_bin, ct_mean=[float(c.mean()) for c in cts],
                         rg_mean=[float(r.mean()) for r in rgs])
    return path


for n, rgb in [(96, 0.02), (48, 0.012)]:
    for temps in [(280, 300, 320, 340, 360), (280, 300, 320, 340, 360, 380)]:
        for t0 in (500, 0):
            build(n, temps, t0, 1500, rgb)
json.dump(manifest, open(OUT / "targets_manifest.json", "w"), indent=2)
print(json.dumps({k: (v["ct_mean"], v["rg_mean"]) for k, v in manifest.items()}, indent=0)[:3000])
