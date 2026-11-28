#!/usr/bin/env python3
"""Shared helpers for the pairstat (MD-consistent contact observable) pipeline.

* kernel parsing / naming
* local-term pair counts
* target loading (Ian REMD npz and Yagasaki-format npz share one schema)

The observable model (see isaw_pair_stats.py for the physics):

    C_model = L_local + C_long,
    C_long  = sum over lattice pairs with |i-j| >= s_long of K(d^2),
    s_long  = max(s_loc, md_min_separation),
    L_local ~ Normal(lam * n_loc, v * n_loc),  n_loc = #pairs with md_min_sep <= |i-j| < s_long

With the 'legacy' kernel (K = 1 at d^2 = 1 only, s_loc = 2) and lam = 1, v = 0,
C_model = (N-1) + m, i.e. exactly the legacy mapping C_MD - (N-1) = m.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

_HERE = Path(__file__).resolve().parent
_ISAW = _HERE.parent / "ISAW Project"
if _ISAW.is_dir() and str(_ISAW) not in sys.path:
    sys.path.append(str(_ISAW))
try:
    import isaw_pair_stats as ps  # noqa: E402
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "isaw_pair_stats.py not found; it lives in 'SAWs/updated/ISAW Project' next to "
        "this 'auto' directory. Keep the two directories siblings when copying to scratch."
    ) from exc

PAIRSTAT_TABLE_SCHEMA = "pairstat_tables_v1"
CONDMEANS_SCHEMA = "pairstat_condmeans_v1"


def parse_kernel(text: str) -> Dict[str, object]:
    """'legacy' or 'DEF:a_c:ell:s_loc' (DEF in isaw_pair_stats.MD_DEFINITIONS)."""
    text = text.strip()
    if text == "legacy":
        return dict(name="legacy", definition="legacy", a_c_nm=None, ell_nm=None, s_loc=2,
                    md_min_separation=1, d2_max=ps.DEFAULT_D2_MAX,
                    note="K=1 at d^2=1 only, s_loc=2: reproduces C_MD-(N-1)=m with lam=1, v=0")
    parts = text.split(":")
    if len(parts) != 4:
        raise ValueError(f"kernel {text!r}: expected 'legacy' or DEF:a_c:ell:s_loc")
    definition, a_c, ell, s_loc = parts[0], float(parts[1]), float(parts[2]), int(parts[3])
    if definition not in ps.MD_DEFINITIONS:
        raise ValueError(f"unknown definition {definition!r}")
    spec = ps.kernel_spec(definition, a_c, ell, s_loc)
    spec["md_min_separation"] = int(ps.MD_DEFINITIONS[definition]["md_min_separation"])
    spec["name"] = f"{definition}_ac{a_c:.4f}_l{ell:.4f}_s{s_loc}"
    return spec


def kernel_weight_vector(spec: Dict[str, object]) -> np.ndarray:
    d2_max = int(spec.get("d2_max", ps.DEFAULT_D2_MAX))
    if spec["definition"] == "legacy":
        return ps.legacy_equivalent_weights(d2_max)
    return ps.kernel_weights(str(spec["definition"]), float(spec["a_c_nm"]), float(spec["ell_nm"]), d2_max,
                             float(spec.get("r0_nm", ps.R0_NM)))


def long_range_min_sep(spec: Dict[str, object]) -> int:
    return max(int(spec["s_loc"]), int(spec["md_min_separation"]))


def n_local_pairs(N: int, spec: Dict[str, object]) -> int:
    """Number of pairs handled by the empirical local term for chain length N."""
    lo, hi = int(spec["md_min_separation"]), long_range_min_sep(spec)
    return int(sum(max(N - k, 0) for k in range(lo, hi)))


def spec_to_json(spec: Dict[str, object]) -> str:
    return json.dumps(spec, sort_keys=True, default=str)


def load_target(path: Path) -> Dict[str, np.ndarray]:
    """REMD-distribution schema: temps, ct_centers, ct_hists (density), rg_centers, rg_hists."""
    with np.load(path, allow_pickle=False) as z:
        for key in ("ct_centers", "ct_hists", "rg_centers", "rg_hists"):
            if key not in z.files:
                raise ValueError(f"target {path} is missing {key!r}")
        tkey = "temps" if "temps" in z.files else "Ts"
        out = {k: np.asarray(z[k], dtype=float) for k in ("ct_centers", "ct_hists", "rg_centers", "rg_hists")}
        out["temps"] = np.asarray(z[tkey], dtype=float)
    cen = out["ct_centers"]
    if cen.ndim != 1 or np.any(np.diff(cen) <= 0) or not np.allclose(np.diff(cen), np.diff(cen)[0], rtol=1e-6):
        raise ValueError("ct_centers must be evenly spaced and increasing")
    return out


def target_contact_mass_on_unit_bins(target: Dict[str, np.ndarray], lo: int, hi: int) -> np.ndarray:
    """Integrate each target contact density (piecewise constant on its own bins) onto
    unit bins [n-1/2, n+1/2), n = lo..hi.  Same rule as the legacy fitter's
    rebin_pdf_mass_to_integer_bins (mass outside [lo-1/2, hi+1/2) is dropped, rows renormalized)."""
    cen = target["ct_centers"]; w = np.diff(cen)[0]
    e_lo = cen - w / 2; e_hi = cen + w / 2
    n = np.arange(lo, hi + 1)
    ov = np.clip(np.minimum(e_hi[None, :], n[:, None] + 0.5) - np.maximum(e_lo[None, :], n[:, None] - 0.5), 0, None)
    mass = target["ct_hists"] @ ov.T                      # (nT, n_bins)
    mass /= mass.sum(1, keepdims=True)
    return mass


def target_contact_mean(target: Dict[str, np.ndarray]) -> np.ndarray:
    w = np.diff(target["ct_centers"])[0]
    p = target["ct_hists"] * w
    return (p @ target["ct_centers"]) / p.sum(1)


def target_rg_mean(target: Dict[str, np.ndarray]) -> np.ndarray:
    w = np.gradient(target["rg_centers"])
    p = target["rg_hists"] * w
    return (p @ target["rg_centers"]) / p.sum(1)


def sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()
