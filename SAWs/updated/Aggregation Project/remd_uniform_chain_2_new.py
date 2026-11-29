#!/usr/bin/env python3
"""
Self-contained replica exchange Monte Carlo for the lattice polymer model.

Sampling rule:  P(C|T) ∝ exp[-u(C,T)]
Implied energy: H(C;T) = T * u(C,T)

where m(C) is the nonbonded contact count and b(T) is a model-specific reduced
contact bias.  Every historical linear model has u(C,T)=m(C)*b(T).  The model
registry mirrors fit_lattice_contact_model.py and the default model is hs:

    b(T) = h/T - s

Nonlinear and configuration-dependent contact potentials
--------------------------------------------------------
Four registry entries do not stop at u = b(T)*m.  Their full potentials are:

    hs_m2_const, hs_m2_hs      u = b(T)*m + kappa(T)*m^2/(2N)
    saturating_cooperative_contact
                               u = N*[b(T)*q - A0*q^2/(1 + (q/q_sat)^2)],
                               q = m/N,  m_ref = 0,  b(T) = h_b/T - s_b
    local_coordination_saturation
                               u = b(T)*m - A0*sum_i q_i^2/[1+(q_i/q_sat)^2],
                               q_i = k_i/2,  m = (1/2)*sum_i k_i

A0 >= 0 and q_sat > 0 are temperature-independent; A0 = 0 reproduces hs bit for
bit in both saturation models.  The three scalar nonlinear models use runtime N
for m^2/(2N) or q=m/N.  The local model instead uses the complete degree state
and q_i=k_i/2, without a global m/N denominator.  Local-move acceptance, the
generalized swap criterion, recorded energies and derived observables all
evaluate the full potential -- never a b(T)*delta_m shortcut.  The bending term
kappa_bend*n_bend stays a separate additive term and is never folded into a
contact model.

Loading fitted models
---------------------
The preferred way to reproduce a fitted contact-energy model is
--fit-summary-json, which loads the model name, parameters, Tref, Tscale (and
the effective heat_capacity T0) directly from fit_summary.json.  Alternatively
--fit-params-csv loads fit_params.csv and, when a companion fit_summary.json is
present in the same directory, automatically infers and validates the model,
Tref, Tscale, and heat_capacity T0 from it.

For backward compatibility, when --model hs is used without --params /
--fit-params-csv, the legacy --dh/--ds flags supply (h, s) = (dh, ds), so
H(C;T) = m(C)*(dh - T*ds) exactly as before.

Because u depends explicitly on T, the REMD swap criterion uses the reduced
potential rather than a temperature-independent energy:

    log_accept = u(C_i,T_i) + u(C_j,T_j) - u(C_j,T_i) - u(C_i,T_j)

Accept if random() < exp(min(0, log_accept)).

Usage:
    python remd_uniform_chain_2_new.py --N 50 --nT 8 --Tmin 280 --Tmax 380 \\
        --steps-per-swap 500 --n-cycles 4000 --seed 42

Output NPZ keys (distributions file)
-------------------------------------
Canonical (existing):
    Ts          temperatures, shape (nT,)
    c_vals      integer contact counts [0, maxC], shape (maxC+1,)
    Pc          P(m|T) probability mass, shape (nT, maxC+1), rows sum to 1
    rg_edges    Rg histogram edges (output units = rg_scale*lattice), shape (rg_bins+1,)
    rg_centers  Rg bin centers (output units = rg_scale*lattice), shape (rg_bins,)
    Prg         P(Rg|T) probability mass, shape (nT, rg_bins), rows sum to 1

Rg scaling (rg_scale; default 1.0 = lattice units):
    rg_scale            scalar conversion factor, Rg_output = rg_scale*Rg_lattice
    rg_edges_lattice    raw lattice-unit Rg histogram edges, shape (rg_bins+1,)
    rg_centers_lattice  raw lattice-unit Rg bin centers, shape (rg_bins,)

Model metadata:
    model_name          name of the b(T) model used for sampling
    param_names         parameter names for the model, shape (n_params,)
    model_params        parameter values, shape (n_params,)
    Tref, Tscale        reference/scale for x=(T-Tref)/Tscale (polynomial models)

Compatibility aliases for fit_lattice_contact_model.py:
    temps       = Ts
    ct_centers  = c_vals.astype(float)   (use --contact_offset 0 when fitting)
    ct_hists    = Pc                      (sum per row = 1; bin_width = 1)
    rg_hists    = Prg                     (sum per row = 1)

Chain-length convention
-----------------------
``--N`` is the NUMBER OF BEADS (unchanged).  Every new output records both
``n_beads = N`` and ``n_steps = N - 1`` so downstream tools cannot make an
off-by-one error.  ``N`` is preserved in the NPZ for backward compatibility and
means ``n_beads``.

Canonical vs optional outputs
-----------------------------
Canonical (always written, backward compatible):
    <prefix>_results.csv, <prefix>_swap_rates.csv,
    <prefix>_distributions.npz, <prefix>_run_summary.json
Always written (new, additive — small):
    <prefix>_move_acceptance.csv   (per-lane, per-move-type accept breakdown)
Optional structural diagnostics (opt-in flags):
    <prefix>_configurations.h5            (--save-configurations)
    <prefix>_diagnostic_trajectories.npz (--diagnostics --diagnostic-trajectories;
                                          also carries structural traces)
    plus the existing diagnostics CSV/JSON under --diagnostics.

Structural observables (new; opt-in cadence)
--------------------------------------------
Scalar m, Rg, Rg^2, Ree^2 are recorded EVERY cycle.  Contact-map-derived
observables (the full contour-separation vector m_r, m_long, S_max, and the
largest-component fraction) are recorded every ``--structural-stride`` cycles
and use a SEPARATE trajectory length; the two cadences are never aligned by
index.  ``m_r`` is the authoritative contour-separation representation; the
short/medium/long bins are a convenience derived from it, and their definitions
are stored in the output metadata (``structural_bin_definitions``).  Full
pair-motif (disjoint/nested/interleaved/shared-endpoint) classification is
O(m^2) and runs OFFLINE in extract_contact_motif_features.py, never per cycle.

Sampling identities (do not conflate)
-------------------------------------
* Temperature lane: a fixed temperature slot (array index along the ladder).
* Walker identity:  a configuration that migrates between lanes via swaps.
* Independent seed: a SEPARATE REMD run.  Eight seeds = eight separate runs;
  ``--n-workers`` only parallelizes the lanes of ONE run and produces no
  independent seeds.
* Multiprocessing worker: an OS process evolving one lane's local sweeps for a
  cycle; it returns only the chain state and bounded counters.

Saved snapshots are correlated.  Use the integrated autocorrelation time / ESS
reported in the diagnostics (NOT the raw snapshot count) to estimate the number
of statistically independent configurations.

Contact susceptibility Var(m) and Cov(A, m) are model-independent diagnostics
and are generally valid.  The thermodynamic readings U = h<m> and
C_V = h^2 Var(m)/T^2 are PHYSICAL only under the constant-(h, s) model; they are
not labeled physical heat capacity for effective polynomial b(T) models.

Example commands (PowerShell)
-----------------------------
The canonical production script name is ``remd_uniform_chain_2_new.py``
(``remd_uniform_chain_2.py`` is a thin compatibility SHIM that re-exports this
module by object identity -- NOT a byte-identical copy -- kept for the existing
suite/test imports).

Quick test:
    python .\\remd_uniform_chain_2_new.py --quick-test

Short structural smoke test:
    python .\\remd_uniform_chain_2_new.py `
      --N 30 --Tmin 280 --Tmax 360 --nT 8 `
      --steps-per-swap 50 --n-cycles 100 --n-workers 2 `
      --diagnostics --diagnostic-trajectories `
      --structural-observables --structural-stride 1 `
      --save-configurations --snapshot-stride 5 `
      --out-prefix .\\test_outputs\\remd_structural_test

Offline feature extraction (reads the authoritative saved coordinates):
    python .\\extract_contact_motif_features.py `
      --input .\\test_outputs\\remd_structural_test_configurations.h5 `
      --output .\\test_outputs\\remd_structural_test_features.h5 --validate
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import random
import time
import multiprocessing as _mp
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations, product
from pathlib import Path
from typing import List, Tuple

import numpy as np

# Reusable, REMD-independent structural observables (contact maps, geometry,
# contact graph, pair motifs, contour-separation bins).  Co-located with this
# script; the script's own directory is on sys.path[0] when run directly, but
# add it explicitly so the module also imports cleanly when this file is
# imported from another working directory.
import os as _os
import sys as _sys
_HERE_DIR = Path(__file__).resolve().parent
_sys.path.insert(0, str(_HERE_DIR))
# The authoritative project-definitions JSON and the offline
# ``extract_contact_motif_features`` module live in the sibling ``ISAW Project``
# directory (this "Aggregation Project" tree carries only runtime copies of the
# shared isaw_* modules).  Resolve that directory RELATIVE TO THIS FILE so the
# script runs from the repository root without ISAW_PROJECT_DEFINITIONS or
# PYTHONPATH set by hand.  Append (never prepend) so the co-located isaw_*
# modules stay authoritative here; reuse -- not duplicate -- what lives only there.
_ISAW_DIR = _HERE_DIR.parent / "ISAW Project"
if _ISAW_DIR.is_dir():
    if str(_ISAW_DIR) not in _sys.path:
        _sys.path.append(str(_ISAW_DIR))
    _defs_json = _ISAW_DIR / "project_definitions.json"
    if _defs_json.is_file():
        _os.environ.setdefault("ISAW_PROJECT_DEFINITIONS", str(_defs_json))
import isaw_contact_observables as ico  # noqa: E402
import isaw_config_io as cio  # noqa: E402
from isaw_config_io import SnapshotWriter  # noqa: E402,F401  (run_remd annotation)
from lattice_bending import (  # noqa: E402
    BEND_DEFINITION, count_bends, delta_bends,
)
# The compiled local-move kernel (isaw_kernels, bit-identical to mc_sweep) is
# imported lazily by _kernel_module(), so importing this module -- e.g. from the
# multichain sampler, which only uses the model registry and potentials -- does
# not import numba.
_IK_MODULE: list = []


def _kernel_module():
    """isaw_kernels, or None when it (or numba) cannot be imported."""
    if not _IK_MODULE:
        try:
            import isaw_kernels as _ik_mod
        except Exception:  # pragma: no cover - environment dependent
            _ik_mod = None
        _IK_MODULE.append(_ik_mod)
    return _IK_MODULE[0]

# Matplotlib is imported LAZILY inside the plotting functions only.  Importing
# it at module import time would initialize a GUI/Agg backend in every spawned
# worker process (the module is re-imported under the 'spawn' start method) and
# risks fork-related state on POSIX; keeping the REMD/worker import path free of
# matplotlib avoids that.  ``_import_matplotlib`` returns (cm, mcolors, plt) or
# (None, None, None) when matplotlib is unavailable.
def _import_matplotlib():
    try:
        import matplotlib.cm as cm
        import matplotlib.colors as mcolors
        import matplotlib.pyplot as plt
        return cm, mcolors, plt
    except Exception:  # pragma: no cover - depends on local plotting stack
        return None, None, None


# ---------------------------------------------------------------------------
# Lattice polymer physics (self-contained, no external import required)
# ---------------------------------------------------------------------------

Vec = Tuple[int, int, int]
NN_VECS: List[Vec] = [(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)]


def _add(a: Vec, b: Vec) -> Vec:
    return (a[0]+b[0], a[1]+b[1], a[2]+b[2])


def _sub(a: Vec, b: Vec) -> Vec:
    return (a[0]-b[0], a[1]-b[1], a[2]-b[2])


def _generate_cubic_rotations() -> list:
    """Return the 23 proper cubic rotations excluding the identity."""
    def _det3(M):
        (a,b,c),(d,e,f),(g,h,i) = M
        return a*(e*i-f*h) - b*(d*i-f*g) + c*(d*h-e*g)

    rots = []
    for perm in permutations([0, 1, 2]):
        for signs in product([-1, 1], repeat=3):
            M = [[0,0,0],[0,0,0],[0,0,0]]
            for r, c in enumerate(perm):
                M[r][c] = signs[r]
            Mt = (tuple(M[0]), tuple(M[1]), tuple(M[2]))
            if _det3(Mt) == 1:
                rots.append(Mt)
    I = ((1,0,0),(0,1,0),(0,0,1))
    return [M for M in rots if M != I]   # 23 matrices


ROT_MATS = _generate_cubic_rotations()


def _apply_rot(M, v: Vec) -> Vec:
    x, y, z = v
    return (
        M[0][0]*x + M[0][1]*y + M[0][2]*z,
        M[1][0]*x + M[1][1]*y + M[1][2]*z,
        M[2][0]*x + M[2][1]*y + M[2][2]*z,
    )


# ---------------------------------------------------------------------------
# Reduced-bias model registry (self-contained; mirrors fit_lattice_contact_model.py)
# ---------------------------------------------------------------------------
# Each entry defines b(T) = the reduced contact bias.
# Sampling weight:  P(C|T) ∝ exp[-u(C,T)],  u(C,T) = m(C) * b(T)

def _b_hs(params, T, Tref, Tscale):
    return float(params[0]) / T - float(params[1])


def _b_tc_scale(params, T, Tref, Tscale):
    return float(params[0]) * (float(params[1]) / T - 1.0)


def _b_hs_quadratic(params, T, Tref, Tscale):
    x = (T - Tref) / Tscale
    return float(params[0]) / T - float(params[1]) + float(params[2]) * x * x


def _b_poly2(params, T, Tref, Tscale):
    x = (T - Tref) / Tscale
    return float(params[0]) + float(params[1]) * x + float(params[2]) * x * x


def _b_poly3(params, T, Tref, Tscale):
    x = (T - Tref) / Tscale
    return (
        float(params[0])
        + float(params[1]) * x
        + float(params[2]) * x * x
        + float(params[3]) * x * x * x
    )


def _b_heat_capacity(params, T, Tref, Tscale):
    T0 = Tref
    dh0, ds0, dCp = float(params[0]), float(params[1]), float(params[2])
    dg = dh0 - T * ds0 + dCp * ((T - T0) - T * math.log(T / T0))
    return dg / T

# Exact normalization of the contact-quadratic term.  Must match the fitters'
# QUADRATIC_NORMALIZATION exactly: it defines what a fitted kappa means.
QUADRATIC_NORMALIZATION = "m^2/(2N)"

# Contact-fraction normalization used by the saturating-cooperative family.
# Must match the fitters' Q_NORMALIZATION exactly.
Q_NORMALIZATION = "q = m/N"

# Reference contact number.  Every potential defined here is measured from m = 0,
# so q = (m - m_ref)/N = m/N; recorded explicitly rather than left implicit.
M_REF_DEFAULT = 0

# The exact saturating-cooperative potential, verbatim from the fitters.  Recorded
# in the distributions and the run summary so a sampled parameter can never be
# reinterpreted against a different convention.
SATURATING_COOPERATIVE_DEFINITION = (
    "u(m,T;N) = N*[b(T)*q - A0*q^2/(1 + (q/q_sat)^2)],  b(T) = h_b/T - s_b,  "
    "q = m/N,  m_ref = 0,  A0 >= 0 and q_sat > 0 (both temperature-independent)"
)

# Configuration-local cooperative potential.  Unlike the historical
# saturating_cooperative_contact model, this model never reduces a conformation
# to the global contact fraction m/N.  Each bead contributes according to its
# own non-bonded nearest-neighbour coordination k_i (0..6), with q_i = k_i/2.
# A0 = 0 removes the local term exactly and recovers the hs potential.
LOCAL_COORDINATION_DEFINITION = (
    "u(X,T) = (h_b/T - s_b)*m(X) - A0*sum_i["
    "q_i^2/(1 + (q_i/q_sat)^2)],  q_i = k_i/2,  "
    "k_i = nonbonded nearest-neighbour degree of bead i,  A0 >= 0, q_sat > 0"
)
LOCAL_COORDINATION_OBSERVABLE = "nonbonded_contact_degree_histogram_0_6"


def _q_zero(params, T, Tref, Tscale):
    """Quadratic coefficient of a purely linear contact potential: exactly 0."""
    return 0.0


def _q_hs_m2_const(params, T, Tref, Tscale):
    return float(params[2])


def _q_hs_m2_hs(params, T, Tref, Tscale):
    return float(params[2]) / T - float(params[3])



MODEL_REGISTRY = {
    "hs": {
        "param_names": ["h", "s"],
        "raw_b_fn": _b_hs,
        "description": "b(T) = h/T - s",
    },
    "tc_scale": {
        "param_names": ["A", "Tc"],
        "raw_b_fn": _b_tc_scale,
        "description": "b(T) = A*(Tc/T - 1)",
    },
    "hs_quadratic": {
        "param_names": ["h", "s", "a2"],
        "raw_b_fn": _b_hs_quadratic,
        "description": "b(T) = h/T - s + a2*x(T)^2",
    },
    "poly2": {
        "param_names": ["a0", "a1", "a2"],
        "raw_b_fn": _b_poly2,
        "description": "b(T) = a0 + a1*x + a2*x^2",
    },
    "poly3": {
        "param_names": ["a0", "a1", "a2", "a3"],
        "raw_b_fn": _b_poly3,
        "description": "b(T) = a0 + a1*x + a2*x^2 + a3*x^3",
    },
    "heat_capacity": {
        "param_names": ["dh0", "ds0", "dCp"],
        "raw_b_fn": _b_heat_capacity,
        "description": "b(T) = [dh0 - T*ds0 + dCp*((T-T0) - T*ln(T/T0))] / T",
    },
    "hs_m2_const": {
        "param_names": ["h1", "s1", "kappa2"],
        "raw_b_fn": _b_hs,
        "raw_q_fn": _q_hs_m2_const,
        "potential_kind": "contact_quadratic",
        "quadratic_normalization": QUADRATIC_NORMALIZATION,
        "requires_chain_length": True,
        "description": "u(m,T;N) = (h1/T - s1)*m + kappa2*m^2/(2N)",
    },
    "hs_m2_hs": {
        "param_names": ["h1", "s1", "h2", "s2"],
        "raw_b_fn": _b_hs,
        "raw_q_fn": _q_hs_m2_hs,
        "potential_kind": "contact_quadratic",
        "quadratic_normalization": QUADRATIC_NORMALIZATION,
        "requires_chain_length": True,
        "description": "u(m,T;N) = (h1/T - s1)*m + (h2/T - s2)*m^2/(2N)",
    },
    # --- saturating-cooperative model ---------------------------------------
    # Written in the contact fraction q = m/N rather than in m, so the
    # cooperative attraction saturates: it deepens the well at low contact
    # density but its marginal contribution dies off once q >> q_sat, and the
    # marginal slope du/dm returns to b(T).  A0 = 0 recovers hs exactly (bit for
    # bit), so a run with A0 = 0 reproduces the seeded hs trajectory.
    "saturating_cooperative_contact": {
        "param_names": ["h_b", "s_b", "A0", "q_sat"],
        "raw_b_fn": _b_hs,
        # No raw_q_fn: this potential has no m^2/(2N) term, so kappa(T) is
        # identically zero and the _q_zero default is the honest answer.
        "potential_kind": "saturating_cooperative",
        "quadratic_normalization": None,
        "potential_normalization": Q_NORMALIZATION,
        "potential_definition": SATURATING_COOPERATIVE_DEFINITION,
        "m_ref": M_REF_DEFAULT,
        "requires_chain_length": True,
        "description": (
            "u(m,T;N) = N*[(h_b/T - s_b)*q - A0*q^2/(1+(q/q_sat)^2)],  q = m/N  "
            "(saturating cooperative attraction; A0 >= 0, q_sat > 0)"
        ),
    },
    "local_coordination_saturation": {
        "param_names": ["h_b", "s_b", "A0", "q_sat"],
        "raw_b_fn": _b_hs,
        "potential_kind": "local_coordination_saturation",
        "quadratic_normalization": None,
        "potential_normalization": "q_i = k_i/2",
        "potential_definition": LOCAL_COORDINATION_DEFINITION,
        "m_ref": M_REF_DEFAULT,
        "requires_chain_length": False,
        "configuration_dependent": True,
        "state_observable": LOCAL_COORDINATION_OBSERVABLE,
        "description": (
            "u(X,T) = (h_b/T - s_b)*m(X) - A0*sum_i "
            "q_i^2/(1+(q_i/q_sat)^2), q_i=k_i/2"
        ),
    },
}

# Linear models carry no curvature in m and need no chain length.  Filling the
# defaults here keeps the eight historical entries textually unchanged.
for _spec in MODEL_REGISTRY.values():
    _spec.setdefault("raw_q_fn", _q_zero)
    _spec.setdefault("potential_kind", "linear")
    _spec.setdefault("quadratic_normalization", None)
    _spec.setdefault("requires_chain_length", False)
    # Every potential defined so far is measured from m = 0.
    _spec.setdefault("m_ref", M_REF_DEFAULT)
    # For the pre-existing models the description already IS the exact potential
    # definition, and m^2/(2N) is the only normalization that ever needed N.
    _spec.setdefault("potential_definition", _spec["description"])
    _spec.setdefault("potential_normalization", _spec["quadratic_normalization"])
    _spec.setdefault("configuration_dependent", False)
    _spec.setdefault("state_observable", "contact_count")
del _spec



# Shared model-contract version.  Bump only when the model set, parameter names,
# or contact-potential semantics change in a way that breaks cross-script
# compatibility.
#   v2: registry gains raw_q_fn / potential_kind / quadratic_normalization and
#       the contact-number-quadratic models hs_m2_const and hs_m2_hs. Every v1
#       model is potential_kind "linear", so their sampling weight is unchanged.
#   v3: potential_kind gains "saturating_cooperative" and the model
#       saturating_cooperative_contact; the full potential is built by
#       POTENTIAL_BUILDERS[potential_kind] instead of being hard-coded as
#       b*m + kappa*m^2/(2N), and the registry/contract gain
#       potential_definition, potential_normalization and m_ref.  Every v1 and
#       v2 model keeps its parameters, its potential, and its sampled
#       trajectories bit for bit; the four pre-existing contract keys are
#       unchanged, so a v2-era comparator that reads only those keys still works.
#   v4: adds local_coordination_saturation, whose state observable is the
#       per-bead nonbonded degree histogram rather than contact_count alone.
#       Existing potential kernels and parameter orderings are unchanged.
MODEL_API_VERSION = 4

# Output-schema version for the distributions NPZ / run summary / snapshot files.
# Bump when the set of stored keys or their semantics change.
#   v2: independent fixed/scaled contour-bin schemes; move counters gain a
#       state_changing column (null moves excluded from acceptance);
#       diagnostics report tau_int_samples/tau_int_cycles; q stored alongside
#       authoritative K with overflow handled.
#   v3: authoritative resolved bin definitions threaded online->HDF5->extractor;
#       results CSV gains m_long_fixed_*/m_global_scaled_*/state_changing rate;
#       diagnostics gate structural warnings + dedup ESS types; configured vs
#       observed structural stride; definitions_version 1.1.0 (closed local bin).
SCHEMA_VERSION = 3


def get_model_contract() -> dict:
    """Return a callable-free description of the supported contact-bias models.

    Used to verify that this script and fit_lattice_contact_model.py agree on the
    model API version, model names, parameter ordering, and the exact potential
    each model defines.

    ``potential_definition`` is the authoritative statement of the potential;
    ``quadratic_normalization`` names the m^2/(2N) convention specifically and is
    None for every model that does not use it, while ``potential_normalization``
    names the model's generic state normalization (which need not involve N).
    """
    return {
        "model_api_version": MODEL_API_VERSION,
        "models": {
            name: {
                "param_names": list(spec["param_names"]),
                "description": str(spec["description"]),
                "potential_kind": str(spec["potential_kind"]),
                "quadratic_normalization": spec["quadratic_normalization"],
                "potential_definition": str(spec["potential_definition"]),
                "potential_normalization": spec["potential_normalization"],
                "m_ref": int(spec["m_ref"]),
                "configuration_dependent": bool(spec["configuration_dependent"]),
                "state_observable": str(spec["state_observable"]),
            }
            for name, spec in MODEL_REGISTRY.items()
        },
    }


def reduced_bias(model_name, params, T, Tref, Tscale) -> float:
    """b(T) for the selected model."""
    return float(MODEL_REGISTRY[model_name]["raw_b_fn"](params, float(T), Tref, Tscale))


def quadratic_bias(model_name, params, T, Tref, Tscale) -> float:
    """kappa(T), the coefficient of m^2/(2N); exactly 0 for linear models."""
    return float(MODEL_REGISTRY[model_name]["raw_q_fn"](params, float(T), Tref, Tscale))


def make_b_fn(model_name, Tref, Tscale):
    """Return b(params, T) with Tref and Tscale captured by closure."""
    raw = MODEL_REGISTRY[model_name]["raw_b_fn"]

    def b_fn(params, T):
        return float(raw(params, float(T), Tref, Tscale))

    return b_fn


def make_q_fn(model_name, Tref, Tscale):
    """Return kappa(params, T) with Tref and Tscale captured by closure."""
    raw = MODEL_REGISTRY[model_name]["raw_q_fn"]

    def q_fn(params, T):
        return float(raw(params, float(T), Tref, Tscale))

    return q_fn


def validate_chain_length(model_name, n_beads):
    """Return a usable chain length, or raise when the model requires one and it is absent."""
    spec = MODEL_REGISTRY[model_name]
    if not spec.get("requires_chain_length"):
        return None if n_beads is None else int(n_beads)
    if n_beads is None:
        raise ValueError(
            f"model {model_name!r} needs a chain length for its "
            f"{spec.get('potential_normalization') or 'normalization'} "
            f"normalization; none was supplied."
        )
    n = int(n_beads)
    if n < 2:
        raise ValueError(f"chain length must be >= 2, got {n_beads!r}")
    return n


def validated_saturating_params(params):
    """Return (A0, q_sat) for the saturating-cooperative model, or raise.

    The potential is only defined for A0 >= 0 (an attraction, never a repulsion
    dressed up as one) and q_sat > 0 (a saturation scale; q_sat = 0 would divide
    by zero).  Mirrors the fitter's validator exactly, so a parameter set the
    fitter accepts is one this sampler accepts and vice versa.
    """
    A0 = float(params[2])
    q_sat = float(params[3])
    if not math.isfinite(A0) or not math.isfinite(q_sat):
        raise ValueError(
            f"saturating_cooperative needs finite A0 and q_sat, got "
            f"A0={A0!r}, q_sat={q_sat!r}"
        )
    if A0 < 0.0:
        raise ValueError(f"saturating_cooperative requires A0 >= 0, got {A0!r}")
    if q_sat <= 0.0:
        raise ValueError(f"saturating_cooperative requires q_sat > 0, got {q_sat!r}")
    return A0, q_sat


def local_coordination_sum(coordination_hist, q_sat: float) -> float:
    """Return sum_i q_i^2/[1+(q_i/q_sat)^2] from a k=0..6 histogram."""
    hist = np.asarray(coordination_hist)
    if hist.shape != (7,):
        raise ValueError(
            "local_coordination_saturation requires a length-7 nonbonded "
            f"degree histogram for k=0..6, got shape {hist.shape}"
        )
    if not np.issubdtype(hist.dtype, np.integer):
        if not np.all(np.isfinite(hist)) or not np.all(hist == np.rint(hist)):
            raise ValueError("coordination histogram entries must be finite integers")
        hist = np.rint(hist).astype(np.int64)
    else:
        hist = hist.astype(np.int64, copy=False)
    if np.any(hist < 0):
        raise ValueError("coordination histogram entries must be nonnegative")
    q = 0.5 * np.arange(7, dtype=float)
    r = q / float(q_sat)
    return float(np.dot(hist, (q * q) / (1.0 + r * r)))


# ---------------------------------------------------------------------------
# Scalar potential kernels, one per potential_kind
# ---------------------------------------------------------------------------
# Each takes the already-resolved coefficients and returns u as a float.  Both
# reduced_contact_potential (the hot scalar path used by every local move, swap,
# observable and energy) and the closures returned by make_contact_u_fn go
# through these, so the two can never drift apart.  The arithmetic expressions
# for "linear" and "contact_quadratic" are the historical ones, operand for
# operand, so every pre-existing model keeps its sampled trajectory bit for bit.

def _u_linear_value(b, m):
    """u = b(T) * m."""
    return b * float(m)


def _u_contact_quadratic_value(b, kappa, m, n):
    """u = b(T)*m + kappa(T)*m^2/(2N)."""
    return b * float(m) + kappa * (float(m) * float(m)) / (2.0 * float(n))


def _u_saturating_cooperative_value(b, A0, q_sat, m, n):
    """u = N*[b(T)*q - A0*q^2/(1 + (q/q_sat)^2)] with q = m/N and m_ref = 0.

    The linear part is evaluated as ``b(T)*m``, not as ``N*(b(T)*(m/N))``.  The
    two are the same number in exact arithmetic, but the round trip through m/N
    and back through *N is exactly the avoidable rounding: writing it as b(T)*m
    makes A0 = 0 reproduce the hs potential bit for bit, so an A0 = 0 run
    reproduces the seeded hs trajectory exactly rather than approximately.  Only
    the cooperative term, which has no linear counterpart to agree with, is
    evaluated in q.
    """
    u_lin = b * float(m)
    if A0 == 0.0:
        return u_lin
    n = float(n)
    q = float(m) / n
    r = q / q_sat
    return u_lin - n * A0 * (q * q) / (1.0 + r * r)


def reduced_contact_potential(
    m, T, model_name, params, Tref, Tscale, n_beads=None
) -> float:
    """u_contact(m, T; N) for the selected model.

    Linear models return exactly ``b(T) * m``, i.e. :func:`reduced_potential`.
    Contact-quadratic models add ``kappa(T)*m^2/(2N)``; the saturating-cooperative
    model subtracts ``N*A0*q^2/(1 + (q/q_sat)^2)`` with ``q = m/N``.  This is the
    single scalar authority for the sampled potential: local-move acceptance,
    the generalized swap criterion, the recorded energies and every derived
    observable all evaluate it directly rather than differencing ``b(T)*dm``.
    """
    spec = MODEL_REGISTRY[model_name]
    kind = str(spec["potential_kind"])
    if bool(spec.get("configuration_dependent")):
        raise ValueError(
            f"model {model_name!r} cannot be evaluated from contact count m alone; "
            f"it requires {spec['state_observable']}. Use "
            "reduced_contact_potential_state instead."
        )
    b = reduced_bias(model_name, params, float(T), Tref, Tscale)
    if kind == "linear":
        return _u_linear_value(b, m)
    n = validate_chain_length(model_name, n_beads)
    if kind == "contact_quadratic":
        kappa = quadratic_bias(model_name, params, float(T), Tref, Tscale)
        return _u_contact_quadratic_value(b, kappa, m, n)
    if kind == "saturating_cooperative":
        A0, q_sat = validated_saturating_params(params)
        return _u_saturating_cooperative_value(b, A0, q_sat, m, n)
    raise ValueError(
        f"model {model_name!r} declares potential_kind {kind!r}, which this "
        f"sampler cannot evaluate. Known kinds: {sorted(POTENTIAL_BUILDERS)}"
    )


def reduced_contact_potential_state(
    m, coordination_hist, T, model_name, params, Tref, Tscale, n_beads=None
) -> float:
    """State-aware contact potential for both scalar and local models.

    Legacy models delegate to :func:`reduced_contact_potential` unchanged.  The
    local model additionally validates the exact graph identity
    ``sum_k k*h_k == 2*m`` before evaluating its per-bead saturation term.
    """
    spec = MODEL_REGISTRY[model_name]
    if not bool(spec.get("configuration_dependent")):
        return reduced_contact_potential(
            m, T, model_name, params, Tref, Tscale, n_beads
        )
    if str(spec["potential_kind"]) != "local_coordination_saturation":
        raise ValueError(
            f"no state-aware kernel for potential_kind {spec['potential_kind']!r}"
        )
    hist = np.asarray(coordination_hist)
    if hist.shape != (7,):
        raise ValueError(
            "local_coordination_saturation requires a length-7 nonbonded "
            f"degree histogram, got shape {hist.shape}"
        )
    if not np.all(np.isfinite(hist)) or not np.all(hist == np.rint(hist)):
        raise ValueError("coordination histogram entries must be finite integers")
    hist = np.rint(hist).astype(np.int64)
    if np.any(hist < 0):
        raise ValueError("coordination histogram entries must be nonnegative")
    if n_beads is not None and int(hist.sum()) != int(n_beads):
        raise ValueError(
            f"coordination histogram contains {int(hist.sum())} beads, expected "
            f"{int(n_beads)}"
        )
    degree_sum = int(np.dot(np.arange(7, dtype=np.int64), hist))
    m_int = int(round(float(m)))
    if float(m) != float(m_int) or degree_sum != 2 * m_int:
        raise ValueError(
            "coordination histogram/contact mismatch: "
            f"sum(k*h_k)={degree_sum}, 2*m={2 * float(m):g}"
        )
    A0, q_sat = validated_saturating_params(params)
    b = reduced_bias(model_name, params, float(T), Tref, Tscale)
    u_lin = _u_linear_value(b, m)
    if A0 == 0.0:
        return u_lin
    return u_lin - A0 * local_coordination_sum(hist, q_sat)


# ---------------------------------------------------------------------------
# Potential builders
# ---------------------------------------------------------------------------
# One builder per potential_kind.  Each takes the registry spec plus the
# temperature reference/scale and the (already validated) chain length, and
# returns u_fn(params, T, m).  Adding a potential family means adding a kernel,
# a builder and a registry entry -- no caller of u_fn needs to know which family
# it got.

def _build_u_linear(spec, Tref, Tscale, n):
    """u = b(T) * m.  Needs no chain length."""
    raw_b = spec["raw_b_fn"]

    def u_fn_linear(params, T, m):
        return _u_linear_value(float(raw_b(params, float(T), Tref, Tscale)), m)

    return u_fn_linear


def _build_u_contact_quadratic(spec, Tref, Tscale, n):
    """u = b(T)*m + kappa(T)*m^2/(2N)."""
    raw_b = spec["raw_b_fn"]
    raw_q = spec["raw_q_fn"]

    def u_fn_quadratic(params, T, m):
        b = float(raw_b(params, float(T), Tref, Tscale))
        kappa = float(raw_q(params, float(T), Tref, Tscale))
        return _u_contact_quadratic_value(b, kappa, m, n)

    return u_fn_quadratic


def _build_u_saturating_cooperative(spec, Tref, Tscale, n):
    """u = N*[b(T)*q - A0*q^2/(1 + (q/q_sat)^2)],  q = m/N,  m_ref = 0."""
    raw_b = spec["raw_b_fn"]

    def u_fn_saturating(params, T, m):
        A0, q_sat = validated_saturating_params(params)
        b = float(raw_b(params, float(T), Tref, Tscale))
        return _u_saturating_cooperative_value(b, A0, q_sat, m, n)

    return u_fn_saturating


POTENTIAL_BUILDERS = {
    "linear": _build_u_linear,
    "contact_quadratic": _build_u_contact_quadratic,
    "saturating_cooperative": _build_u_saturating_cooperative,
}


def make_contact_u_fn(model_name, Tref, Tscale, n_beads=None):
    """Return u(params, T, m) with Tref, Tscale and N captured by closure.

    Dispatch is by potential_kind through POTENTIAL_BUILDERS, so an unknown kind
    fails loudly here instead of silently sampling some other potential.
    """
    spec = MODEL_REGISTRY[model_name]
    if bool(spec.get("configuration_dependent")):
        raise ValueError(
            f"model {model_name!r} requires {spec['state_observable']} and cannot "
            "be represented by u(params, T, m). Use make_contact_state_u_fn."
        )
    kind = str(spec["potential_kind"])
    try:
        build = POTENTIAL_BUILDERS[kind]
    except KeyError:
        raise ValueError(
            f"model {model_name!r} declares potential_kind {kind!r}, which has "
            f"no builder. Known kinds: {sorted(POTENTIAL_BUILDERS)}"
        ) from None
    n = validate_chain_length(model_name, n_beads)
    return build(spec, Tref, Tscale, None if n is None else float(n))


def make_contact_state_u_fn(model_name, Tref, Tscale, n_beads=None):
    """Return ``u(params, T, m, coordination_hist)`` for any model."""
    validate_chain_length(model_name, n_beads)

    def u_fn(params, T, m, coordination_hist=None):
        return reduced_contact_potential_state(
            m, coordination_hist, T, model_name, params, Tref, Tscale, n_beads
        )

    return u_fn


def require_linear_contact_potential(model_name: str) -> None:
    """Reject a model nonlinear in m on a genuinely linear-only code path.

    This single-chain sampler now samples the full contact potential (linear,
    contact-quadratic and saturating-cooperative alike) through
    :func:`reduced_contact_potential` and no longer calls this guard.  The helper
    is retained as a generic validator for callers that evaluate only
    u = b(T)*m and therefore cannot represent any nonlinearity in m: it lets such
    a path refuse a nonlinear model loudly at setup instead of silently dropping
    the nonlinear term and writing distributions mislabelled with a model that
    was not the one sampled.  (The multi-chain sampler does NOT use this guard;
    it has its own aggregate-only guard and otherwise samples the nonlinear
    models per chain.)
    """
    spec = MODEL_REGISTRY[model_name]
    kind = str(spec["potential_kind"])
    if kind != "linear":
        raise NotImplementedError(
            f"model {model_name!r} has a contact potential that is nonlinear in "
            f"m (potential_kind={kind!r}): {spec['potential_definition']}. This "
            f"code path implements only the linear contact potential u = b(T)*m "
            f"and would silently drop the nonlinear term. Evaluate it through a "
            f"full contact potential instead."
        )


def reduced_potential(m, T, model_name, params, Tref, Tscale) -> float:
    """Linear reduced potential u(C,T) = m(C) * b(T).

    Retained as the exact linear-only form (no chain-length dependence) for
    backward-compatible callers and tests.  Production sampling in this module
    uses the generic :func:`reduced_contact_potential`, which reduces to this
    bit-for-bit for every linear model and additionally carries the
    contact-quadratic m^2/(2N) term.
    """
    return float(m) * reduced_bias(model_name, params, float(T), Tref, Tscale)


def reduced_potential_bending(
    m, T, model_name, params, Tref, Tscale, kappa_bend=0.0, n_bend=0,
    n_beads=None, coordination_hist=None,
) -> float:
    """Full reduced potential u(X,T) = u_contact(m,T;N) + kappa_bend*n_bend.

    ``u_contact`` is the generic contact potential: exactly ``b(T)*m`` for linear
    models, ``b(T)*m + kappa(T)*m^2/(2N)`` for the contact-quadratic models, and
    ``N*[b(T)*q - A0*q^2/(1+(q/q_sat)^2)]`` for the saturating-cooperative one
    (see :func:`reduced_contact_potential`).  The optional fixed reduced bending
    penalty is a SEPARATE additive term: it is temperature-independent, depends
    only on the bend count, and is deliberately NOT folded into any contact
    model.  With ``kappa_bend == 0`` and a linear model this equals
    :func:`reduced_potential` exactly, so the athermal / no-bending behaviour is
    unchanged.  ``n_beads`` (the runtime chain length) is ignored by linear
    models and required by every model whose normalization needs N.
    """
    return (
        reduced_contact_potential_state(
            m, coordination_hist, T, model_name, params, Tref, Tscale, n_beads
        )
        + float(kappa_bend) * float(n_bend)
    )


def _metropolis_accept(du: float) -> bool:
    """Metropolis rule for a reduced-potential change ``du``.

    Accept unconditionally when ``du <= 0``; otherwise accept with probability
    exp(-du).  A single random number is drawn, and only when ``du > 0`` -- so a
    proposal with ``du == 0`` (e.g. a neutral bend change at ``kappa_bend == 0``)
    never perturbs the RNG stream, preserving seed reproducibility.
    """
    return du <= 0.0 or random.random() < math.exp(-du)


def energy_from_contacts(m, T, model_name, params, Tref, Tscale, n_beads=None) -> float:
    """Model-implied temperature-dependent energy H = T * u_contact(m,T;N).

    For hs this is exactly H = m*(h - T*s), preserving old behavior.  For linear
    models it is the effective H corresponding to u = m*b(T); for the
    contact-quadratic models it also carries the T*kappa(T)*m^2/(2N) term, and
    for the saturating-cooperative model the T*N*A0*q^2/(1+(q/q_sat)^2) term.
    ``n_beads`` (runtime chain length) is ignored by linear models.  The fixed
    reduced bending penalty is deliberately NOT part of H (it is dimensionless
    and temperature-independent); H remains the contact energy in model units.
    """
    return float(T) * reduced_contact_potential(
        m, T, model_name, params, Tref, Tscale, n_beads
    )


def energy_from_state(
    m, coordination_hist, T, model_name, params, Tref, Tscale, n_beads=None
) -> float:
    """Model-implied contact energy from the complete required state."""
    return float(T) * reduced_contact_potential_state(
        m, coordination_hist, T, model_name, params, Tref, Tscale, n_beads
    )


def energy(
    chain: List[Vec],
    occ: set,
    T: float,
    model_name: str,
    params,
    Tref: float,
    Tscale: float,
) -> float:
    """H(C;T) = T * u_contact(m(C),T;N), generic over the contact-bias model.

    m(C) = number of unique non-bonded nearest-neighbour contacts.  The sampled
    weight is exp(-u) = exp(-u_contact(m,T;N)).  For model hs with params (h, s)
    this reduces to H = m*(h - T*s), i.e. the legacy --dh/--ds behavior; the
    contact-quadratic models add the T*kappa(T)*m^2/(2N) term.  The runtime chain
    length N is taken from ``chain`` for the m^2/(2N) normalization.
    """
    if MODEL_REGISTRY[model_name]["configuration_dependent"]:
        m, hist = contact_count_and_coordination_histogram(chain, occ)
        return energy_from_state(
            m, hist, T, model_name, params, Tref, Tscale, n_beads=len(chain)
        )
    m = contact_count(chain, occ)
    return energy_from_contacts(m, T, model_name, params, Tref, Tscale, len(chain))


def contact_count(chain: List[Vec], occ: set) -> float:
    """Number of unique non-bonded nearest-neighbour contacts."""
    m = 0
    N = len(chain)
    for i, r in enumerate(chain):
        prev = chain[i-1] if i > 0   else None
        nxt  = chain[i+1] if i < N-1 else None
        for v in NN_VECS:
            nbr = _add(r, v)
            if nbr in occ and nbr not in (prev, nxt):
                m += 1
    return 0.5 * m


def contact_count_and_coordination_histogram(
    chain: List[Vec], occ: set
) -> tuple[int, tuple[int, ...]]:
    """Return contact count and the per-bead nonbonded degree histogram k=0..6.

    Covalent predecessor/successor sites are excluded exactly as in
    :func:`contact_count`.  Each nonbonded edge contributes to the degrees of
    both endpoint beads, so ``sum(k*h_k) == 2*m`` by construction.
    """
    hist = [0] * 7
    degree_sum = 0
    N = len(chain)
    for i, r in enumerate(chain):
        prev = chain[i - 1] if i > 0 else None
        nxt = chain[i + 1] if i < N - 1 else None
        degree = 0
        for v in NN_VECS:
            nbr = _add(r, v)
            if nbr in occ and nbr not in (prev, nxt):
                degree += 1
        hist[degree] += 1
        degree_sum += degree
    if degree_sum % 2:
        raise RuntimeError(
            f"nonbonded coordination degree sum must be even, got {degree_sum}"
        )
    return degree_sum // 2, tuple(hist)


def coordination_histogram(chain: List[Vec], occ: set) -> tuple[int, ...]:
    """Per-bead nonbonded nearest-neighbour degree histogram for k=0..6."""
    return contact_count_and_coordination_histogram(chain, occ)[1]


def radius_of_gyration(chain: List[Vec]) -> float:
    """Lattice-unit Rg.  Implemented from R_g^2 for a single source of truth."""
    return math.sqrt(ico.radius_of_gyration_squared(chain))


# --- MC move functions (must be top-level for pickling on Windows spawn) ---

# Each move returns ``(ok, new_chain, new_occ, changed)`` where ``changed`` lists
# the bead indices whose bend bookkeeping must be revisited; it is fed straight to
# ``delta_bends``.  Rejected proposals return an empty ``changed``.

def attempt_pivot(chain, occ) -> Tuple[bool, list, set, tuple]:
    """Global pivot move: rotate tail around a randomly chosen pivot monomer."""
    n = len(chain)
    i = random.randrange(1, n-1)
    head = chain[:i+1]
    tail = chain[i+1:]
    M = random.choice(ROT_MATS)
    new_occ = set(head)
    new_tail = []
    pivot = chain[i]
    for r in tail:
        r2 = _add(pivot, _apply_rot(M, _sub(r, pivot)))
        if r2 in new_occ:
            return False, chain, occ, ()
        new_tail.append(r2)
        new_occ.add(r2)
    # A pivot rotates the whole tail RIGIDLY: every bond from index i onwards is
    # rotated by the same matrix M, so all interior tail angles are preserved and
    # only the angle at center i can change.  Reporting bead i+1 (the first bead
    # that actually moved) makes delta_bends inspect centers {i, i+1, i+2}, which
    # covers center i exactly; the other two contribute 0.  This keeps the pivot's
    # bend bookkeeping O(1) instead of O(N), and ISAW_DEBUG_CONTACTS verifies it
    # against a full count_bends recount.
    return True, head + new_tail, new_occ, (i + 1,)


def attempt_crankshaft(chain, occ) -> Tuple[bool, list, set, tuple]:
    """Local 90° kink flip (crankshaft move)."""
    n = len(chain)
    i = random.randrange(1, n-1)
    a, b, c = chain[i-1], chain[i], chain[i+1]
    u1 = _sub(b, a)
    u2 = _sub(c, b)
    if u1 not in NN_VECS or u2 not in NN_VECS:
        return False, chain, occ, ()
    if u1 == u2 or u1 == (-u2[0], -u2[1], -u2[2]):
        return False, chain, occ, ()
    if u1[0]*u2[0] + u1[1]*u2[1] + u1[2]*u2[2] != 0:
        return False, chain, occ, ()
    b_new = _add(a, u2)
    if b_new in occ:
        return False, chain, occ, ()
    if _sub(b_new, a) not in NN_VECS or _sub(c, b_new) not in NN_VECS:
        return False, chain, occ, ()
    new_chain = chain.copy()
    new_chain[i] = b_new
    return True, new_chain, (occ - {b}) | {b_new}, (i,)


def attempt_end_move(chain, occ) -> Tuple[bool, list, set, tuple]:
    """Symmetric end move: move one end to a random empty neighbor of its anchor."""
    n = len(chain)
    end = 0 if random.random() < 0.5 else n - 1
    anchor = 1 if end == 0 else n - 2

    old = chain[end]
    occ_without_old = occ - {old}

    v = random.choice(NN_VECS)
    r_new = _add(chain[anchor], v)

    if r_new == old:
        return False, chain, occ, ()
    if r_new in occ_without_old:
        return False, chain, occ, ()

    new_chain = chain.copy()
    new_chain[end] = r_new
    new_occ = occ_without_old | {r_new}
    return True, new_chain, new_occ, (end,)


def attempt_reptation(chain, occ) -> Tuple[bool, list, set, None]:
    """Slithering-snake (reptation) move, opt-in via ``reptation_fraction``.

    Remove the bead at one end (chosen with probability 1/2) and regrow it at the
    other end along one of the 6 lattice directions (probability 1/6).  The
    reverse move has the same proposal probability, so plain Metropolis on the
    reduced potential is exact.  Bead labels shift by one; the new chain is
    ``chain[1:] + [r_new]`` or ``[r_new] + chain[:-1]``.  The regrown bead may
    take the vacated site (the two ends were lattice neighbours).  Returns
    ``changed=None``: every label moved, so the caller recounts bends.
    """
    n = len(chain)
    if random.random() < 0.5:
        removed, anchor = 0, n - 1      # drop the head, grow after the tail
    else:
        removed, anchor = n - 1, 0      # drop the tail, grow before the head
    v = random.choice(NN_VECS)
    r_new = _add(chain[anchor], v)
    old = chain[removed]
    if r_new != old and r_new in occ:
        return False, chain, occ, None
    if removed == 0:
        new_chain = chain[1:] + [r_new]
    else:
        new_chain = [r_new] + chain[:-1]
    return True, new_chain, (occ - {old}) | {r_new}, None


MOVE_FUNCS = [attempt_pivot, attempt_crankshaft, attempt_end_move]
MOVE_NAMES = ["pivot", "crankshaft", "end"]
# Reptation is not in MOVE_FUNCS: with reptation_fraction == 0 (the default) the
# move draw, the counters (3 rows) and every output are exactly the historical
# ones.  With reptation_fraction > 0 each step first draws random() < fraction,
# and reptation gets counter row 3.
REPTATION_MOVE_NAME = "reptation"
# Counter columns per move type (move-resolved acceptance diagnostics).
#   proposed            : move type selected
#   geometrically_valid : proposal preserves lattice connectivity / self-avoidance
#   state_changing      : proposed chain actually differs from the current chain
#   metropolis_accepted : a STATE-CHANGING proposal accepted by Metropolis
# A null proposal (geometrically valid but identical to the current chain) is
# counted as proposed and geometrically_valid but NOT as state_changing and NOT
# as a meaningful accepted move.  This prevents null moves from inflating the
# acceptance rate and weakening move-freezing diagnostics.
MOVE_COUNTER_COLS = [
    "proposed", "geometrically_valid", "state_changing", "metropolis_accepted",
]
_N_MOVES = len(MOVE_FUNCS)
_N_MOVE_COLS = len(MOVE_COUNTER_COLS)


_REPTATION_IDX = _N_MOVES


def new_move_counters(reptation: bool = False) -> np.ndarray:
    """Zeroed (n_moves, 4) counter block: proposed/valid/state_changing/accepted.
    One extra row (index 3) for reptation when ``reptation`` is True."""
    return np.zeros((_N_MOVES + int(bool(reptation)), _N_MOVE_COLS), dtype=np.int64)


def validate_reptation_fraction(fraction) -> float:
    """Reptation proposal probability per step, in [0, 1).  Reptation alone is
    not ergodic, so the other moves must keep a nonzero share."""
    f = float(fraction)
    if not (math.isfinite(f) and 0.0 <= f < 1.0):
        raise ValueError(f"reptation_fraction must be in [0, 1), got {fraction!r}")
    return f


def ensure_reptation_counters(replica: "Replica") -> np.ndarray:
    """Give ``replica`` a reptation counter row (row 3) if it lacks one."""
    c = np.asarray(replica.move_counters, dtype=np.int64)
    if c.shape[0] < _N_MOVES + 1:
        c = np.vstack([c, np.zeros((_N_MOVES + 1 - c.shape[0], _N_MOVE_COLS), dtype=np.int64)])
        replica.move_counters = np.ascontiguousarray(c)
    return replica.move_counters


def _seed_all(seed: int) -> None:
    """Seed Python and NumPy RNGs without NumPy's unsigned-32-bit limitation."""
    random.seed(int(seed))
    np.random.seed(int(seed) % (2 ** 32))


def _parse_bool_env(name: str, default: bool = False) -> bool:
    """Parse a boolean environment variable.

    Values "0", "false", "no", "off", "" (case-insensitive) are False; "1",
    "true", "yes", "on" are True.  Any other value falls back to ``default``.
    """
    raw = _os.environ.get(name)
    if raw is None:
        return default
    v = raw.strip().lower()
    if v in ("0", "false", "no", "off", ""):
        return False
    if v in ("1", "true", "yes", "on"):
        return True
    return default


# Optional development cross-check: when ISAW_DEBUG_CONTACTS is truthy in the
# environment, mc_sweep asserts state.m == contact_count(...) after every
# accepted move.  Off by default so the expensive recount never runs in
# production.  Values like "0"/"false"/"no" explicitly disable it.
_DEBUG_CONTACTS = _parse_bool_env("ISAW_DEBUG_CONTACTS", False)


@dataclasses.dataclass
class ChainState:
    """Mutable MC state: chain positions, occupied-site set, energy, contacts.

    ``m`` is the cached non-bonded contact count, kept in sync with ``chain``/
    ``occ`` so the MC hot loop never recounts the *old* configuration.  The
    independent :func:`contact_count` remains available for validation.

    ``n_bend`` is the cached 90-degree-turn count, maintained the same way for
    the optional bending penalty.  It defaults to 0 so states pickled by older
    code (and every kappa_bend=0 run) behave exactly as before.
    """
    chain: List[Vec]
    occ:   set
    E:     float
    m:     int
    n_bend: int = 0
    # Populated only for configuration-dependent contact models.  Keeping it
    # None for every legacy model preserves their state, hot path and RNG use.
    coordination_hist: tuple[int, ...] | None = None

    @classmethod
    def initial_straight(
        cls, N: int, T: float, model_name: str, params, Tref: float, Tscale: float
    ) -> "ChainState":
        chain = [(i, 0, 0) for i in range(N)]
        occ   = set(chain)
        needs_hist = bool(MODEL_REGISTRY[model_name]["configuration_dependent"])
        if needs_hist:
            m, coordination_hist = contact_count_and_coordination_histogram(chain, occ)
        else:
            m = int(round(contact_count(chain, occ)))  # straight chain => 0
            coordination_hist = None
        return cls(
            chain=chain, occ=occ,
            E=energy_from_state(
                m, coordination_hist, T, model_name, params, Tref, Tscale,
                n_beads=N,
            ),
            m=m,
            n_bend=0,  # straight chain => no bends
            coordination_hist=coordination_hist,
        )


# ---------------------------------------------------------------------------
# Swap criterion (reduced_potential/reduced_bias defined with the model registry)
# ---------------------------------------------------------------------------

def swap_log_accept(
    m_i: float, m_j: float,
    T_i: float, T_j: float,
    model_name: str, params,
    Tref: float, Tscale: float,
    n_beads=None,
) -> float:
    """
    Log Metropolis ratio for swapping configs C_i (at T_i) and C_j (at T_j).

    log_accept = u(C_i,T_i) + u(C_j,T_j) - u(C_j,T_i) - u(C_i,T_j)

    Uses the generalized full contact potential ``u_contact(m,T;N)`` -- linear,
    contact-quadratic or saturating-cooperative -- evaluated at each of the four
    (m, T) pairs.  It is NOT a b(T)*delta_m expression, so a potential nonlinear
    in m contributes exactly.  ``n_beads`` (the runtime chain length) feeds the
    m^2/(2N) or q = m/N normalization and is ignored by linear models; for linear
    models every term is bit-identical to the historical ``b(T)*m`` criterion.

    The optional bending penalty kappa_bend*n_bend is temperature-INDEPENDENT, so
    its contribution to this expression is kappa*(n_i + n_j - n_j - n_i) = 0.  It
    cancels exactly and the swap criterion is unchanged for any kappa_bend --
    hence it never enters here and no separate bending-aware swap rule exists.
    """
    return (
        reduced_contact_potential(m_i, T_i, model_name, params, Tref, Tscale, n_beads)
        + reduced_contact_potential(m_j, T_j, model_name, params, Tref, Tscale, n_beads)
        - reduced_contact_potential(m_j, T_i, model_name, params, Tref, Tscale, n_beads)
        - reduced_contact_potential(m_i, T_j, model_name, params, Tref, Tscale, n_beads)
    )


def swap_log_accept_state(
    m_i: float, hist_i, m_j: float, hist_j,
    T_i: float, T_j: float,
    model_name: str, params, Tref: float, Tscale: float, n_beads=None,
) -> float:
    """Generalized swap ratio using every observable required by the model."""
    return (
        reduced_contact_potential_state(
            m_i, hist_i, T_i, model_name, params, Tref, Tscale, n_beads)
        + reduced_contact_potential_state(
            m_j, hist_j, T_j, model_name, params, Tref, Tscale, n_beads)
        - reduced_contact_potential_state(
            m_j, hist_j, T_i, model_name, params, Tref, Tscale, n_beads)
        - reduced_contact_potential_state(
            m_i, hist_i, T_j, model_name, params, Tref, Tscale, n_beads)
    )


# ---------------------------------------------------------------------------
# Replica dataclass
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class Replica:
    """One thermostat lane: fixed temperature, evolving chain configuration.

    Trajectories recorded every cycle (backward compatible):
        E_traj, C_traj, Rg_traj
    Scalar structural trajectories recorded every cycle (cheap):
        Rg2_traj, Ree2_traj
    Contact-map-derived structural trajectories recorded every
    ``structural_stride`` cycles (see :func:`run_remd`):
        m_long_traj, Smax_traj, largest_component_fraction_traj,
        m_r_traj (full contour-separation vectors), structural_cycles
    ``move_counters`` is an (n_moves, 3) block of proposed/valid/accepted counts.
    """
    T:     float
    state: ChainState
    local_acc:  int = 0
    local_prop: int = 0
    E_traj:  list = dataclasses.field(default_factory=list)
    C_traj:  list = dataclasses.field(default_factory=list)
    Rg_traj: list = dataclasses.field(default_factory=list)
    # Scalar structural observables (every cycle).
    Rg2_traj:  list = dataclasses.field(default_factory=list)
    Ree2_traj: list = dataclasses.field(default_factory=list)
    # Cached 90-degree-turn count, recorded every cycle (additive; only the
    # optional bending penalty depends on it).  Left empty for replicas that
    # never ran through the sampler, exactly like the structural traces below.
    n_bend_traj: list = dataclasses.field(default_factory=list)
    # Contact-map-derived structural observables (every structural_stride cycle;
    # only populated when structural observables are explicitly enabled).
    # m_long_traj stores m_long_fixed (the fixed-scheme long count).
    m_long_traj: list = dataclasses.field(default_factory=list)
    m_global_scaled_traj: list = dataclasses.field(default_factory=list)
    Smax_traj:   list = dataclasses.field(default_factory=list)
    largest_component_fraction_traj: list = dataclasses.field(default_factory=list)
    # Full m_r vectors are retained ONLY when --save-m-r-trajectories is set.
    m_r_traj:    list = dataclasses.field(default_factory=list)
    structural_cycles: list = dataclasses.field(default_factory=list)
    # Move-resolved acceptance counters: shape (n_moves, 4).
    move_counters: np.ndarray = dataclasses.field(default_factory=new_move_counters)

    @property
    def local_acc_rate(self) -> float:
        # LEGACY metric: all accepted Metropolis outcomes / proposed (includes
        # accepted null moves).  Kept for backward compatibility.
        return self.local_acc / self.local_prop if self.local_prop else float("nan")

    @property
    def legacy_local_acceptance_rate(self) -> float:
        return self.local_acc_rate

    @property
    def state_changing_acceptance_rate(self) -> float:
        # State-changing accepted moves (move-counter column 3) / proposed.
        # Null moves are excluded; this is the freezing-diagnostic metric.
        if not self.local_prop:
            return float("nan")
        accepted_state_changing = int(np.asarray(self.move_counters)[:, 3].sum())
        return accepted_state_changing / self.local_prop


# ---------------------------------------------------------------------------
# MC sweep and swap
# ---------------------------------------------------------------------------

def mc_sweep(
    replica: Replica, steps: int,
    model_name: str, params, Tref: float, Tscale: float,
    kappa_bend: float = 0.0, n_beads=None, reptation_fraction: float = 0.0,
) -> None:
    """Run `steps` local Metropolis moves on `replica` in-place.

    Acceptance uses the generic reduced contact potential u_contact(m,T;N) plus
    the optional fixed reduced bending penalty kappa_bend*n_bend:
        du_contact = u_contact(m_new,T;N) - u_contact(m_old,T;N),
        du_bend    = kappa_bend*dn_bend,
        du         = du_contact + du_bend,
        accept if du <= 0 or rand < exp(-du).
    The contact difference is evaluated through the full potential -- it is NOT
    approximated as b(T)*dm -- so the m^2/(2N) curvature of the contact-quadratic
    models, the saturating q-dependence of saturating_cooperative_contact, and
    the complete degree state of local_coordination_saturation are honoured
    exactly.  ``n_beads`` is the runtime chain length used by scalar nonlinear
    normalizations and to validate the local degree histogram; when omitted it
    defaults to the current chain length.
    For linear models it is ignored and du is bit-identical to the historical
    du = u_new - u_old criterion, so kappa_bend = 0 reproduces old seeded sampling
    exactly (the bend term contributes 0.0 and draws no extra random numbers) and
    kappa_bend > 0 preserves the existing bending-enabled behaviour.

    ``reptation_fraction`` (default 0) is the per-step probability of a
    reptation proposal (:func:`attempt_reptation`); otherwise one of the three
    historical moves is drawn as before.  At 0 no extra random number is drawn,
    so the sweep is bit-for-bit the historical one.
    """
    T     = replica.T
    state = replica.state
    rep_frac = validate_reptation_fraction(reptation_fraction)
    if rep_frac > 0.0:
        ensure_reptation_counters(replica)
    counters = replica.move_counters
    kappa_bend = float(kappa_bend)
    # Runtime chain length for m^2/(2N), q=m/N, or validation that a local degree
    # histogram contains one entry per bead.  It is invariant under every local
    # move, so the cached value is stable for the whole sweep.
    N = int(n_beads) if n_beads is not None else len(state.chain)
    needs_hist = bool(MODEL_REGISTRY[model_name]["configuration_dependent"])

    for _ in range(steps):
        replica.local_prop += 1
        if rep_frac > 0.0 and random.random() < rep_frac:
            move_idx = _REPTATION_IDX
            counters[move_idx, 0] += 1                   # proposed
            ok, chain_new, occ_new, changed = attempt_reptation(state.chain, state.occ)
        else:
            move_idx = random.randrange(_N_MOVES)
            counters[move_idx, 0] += 1                   # proposed
            ok, chain_new, occ_new, changed = MOVE_FUNCS[move_idx](state.chain, state.occ)
        if not ok:
            continue
        counters[move_idx, 1] += 1                       # geometrically valid

        # A geometrically valid proposal that leaves every bead in place (e.g. a
        # pivot rotation about the tail's own axis) is a NULL move: it is tracked
        # but does not count as state-changing or as a meaningful accepted move.
        # The RNG call sequence below is unchanged by this bookkeeping.
        state_changing = chain_new != state.chain
        if state_changing:
            counters[move_idx, 2] += 1                   # state changing

        # state.m is the *old* contact count; recompute only the trial config.
        m_old = state.m
        if needs_hist:
            hist_old = state.coordination_hist
            if hist_old is None:
                raise RuntimeError(
                    "configuration-dependent ChainState is missing coordination_hist"
                )
            m_new, hist_new = contact_count_and_coordination_histogram(
                chain_new, occ_new
            )
        else:
            hist_old = None
            hist_new = None
            m_new = int(round(contact_count(chain_new, occ_new)))
        u_old = reduced_contact_potential_state(
            m_old, hist_old, T, model_name, params, Tref, Tscale, N)
        u_new = reduced_contact_potential_state(
            m_new, hist_new, T, model_name, params, Tref, Tscale, N)

        # Bending penalty is a fixed reduced (dimensionless) term; it is NOT
        # folded into state.E, which stays the contact energy in model units.
        if changed is None:          # reptation relabels every bead: full recount
            dn_bend = count_bends(chain_new) - state.n_bend
        else:
            dn_bend = delta_bends(state.chain, chain_new, changed)

        du = u_new - u_old + kappa_bend * dn_bend
        if _metropolis_accept(du):
            state.chain = chain_new
            state.occ   = occ_new
            state.m     = m_new
            state.coordination_hist = hist_new
            state.n_bend = state.n_bend + dn_bend
            state.E     = energy_from_state(
                m_new, hist_new, T, model_name, params, Tref, Tscale, N)
            replica.local_acc += 1
            if state_changing:
                counters[move_idx, 3] += 1               # accepted (state-changing)
            if _DEBUG_CONTACTS:
                assert state.m == int(round(contact_count(state.chain, state.occ))), (
                    "state.m out of sync with contact_count after accepted move"
                )
                assert state.n_bend == count_bends(state.chain), (
                    "state.n_bend out of sync with count_bends after accepted move"
                )


def attempt_swap(
    rep_a: Replica, rep_b: Replica,
    model_name: str, params, Tref: float, Tscale: float,
    n_beads=None,
) -> bool:
    """
    Attempt a configuration swap between two adjacent replicas.

    Temperatures stay fixed; configurations (and energies) are exchanged.
    ``n_beads`` (runtime chain length) feeds the generalized swap criterion's
    m^2/(2N) normalization and is ignored by linear models.  Returns True if
    accepted.
    """
    N = int(n_beads) if n_beads is not None else len(rep_a.state.chain)
    m_a = rep_a.state.m
    m_b = rep_b.state.m
    log_acc = swap_log_accept_state(
        m_a, rep_a.state.coordination_hist,
        m_b, rep_b.state.coordination_hist,
        rep_a.T, rep_b.T, model_name, params, Tref, Tscale, N,
    )

    accepted = log_acc >= 0 or random.random() < math.exp(log_acc)
    if accepted:
        rep_a.state.chain, rep_b.state.chain = rep_b.state.chain, rep_a.state.chain
        rep_a.state.occ,   rep_b.state.occ   = rep_b.state.occ,   rep_a.state.occ
        rep_a.state.m,     rep_b.state.m     = rep_b.state.m,     rep_a.state.m
        rep_a.state.coordination_hist, rep_b.state.coordination_hist = (
            rep_b.state.coordination_hist, rep_a.state.coordination_hist
        )
        # n_bend travels with the configuration, exactly like m.  (The bending
        # term itself is temperature-independent and cancels in swap_log_accept,
        # so it never enters the swap criterion -- but the cached count must
        # follow its chain or the incremental bookkeeping desynchronizes.)
        rep_a.state.n_bend, rep_b.state.n_bend = rep_b.state.n_bend, rep_a.state.n_bend
        # Recompute each lane's energy from the (now swapped) stored contact
        # number rather than recounting contacts.
        rep_a.state.E = energy_from_state(
            rep_a.state.m, rep_a.state.coordination_hist,
            rep_a.T, model_name, params, Tref, Tscale, N)
        rep_b.state.E = energy_from_state(
            rep_b.state.m, rep_b.state.coordination_hist,
            rep_b.T, model_name, params, Tref, Tscale, N)
    return accepted


# ---------------------------------------------------------------------------
# Local-sweep kernels.  "python" is mc_sweep above (the reference).  "numba"
# is isaw_kernels.mc_sweep_numba, which reproduces it bit for bit (same state,
# counters and random-number stream).  "auto" uses numba when it imports AND a
# start-up lockstep self-check on this machine shows the two kernels agree,
# otherwise python.
# ---------------------------------------------------------------------------

SAMPLER_KERNELS = ("auto", "numba", "python")
RNG_SCHEMES = ("auto", "per-lane")


def sweep_replica(kernel: str, replica: Replica, steps: int, model_name: str, params,
                  Tref: float, Tscale: float, kappa_bend: float = 0.0, n_beads=None,
                  reptation_fraction: float = 0.0) -> None:
    """Run ``steps`` local moves on ``replica`` with the resolved kernel."""
    if kernel == "numba":
        _kernel_module().mc_sweep_numba(_sys.modules[__name__], replica, steps, model_name,
                                        params, Tref, Tscale, kappa_bend, n_beads,
                                        reptation_fraction=reptation_fraction)
        if _DEBUG_CONTACTS:
            st = replica.state
            if configuration_dependent_model(model_name):
                m_chk, h_chk = contact_count_and_coordination_histogram(st.chain, st.occ)
                assert tuple(h_chk) == tuple(st.coordination_hist), "numba kernel: hist out of sync"
            else:
                m_chk = int(round(contact_count(st.chain, st.occ)))
            assert st.m == m_chk, "numba kernel: state.m out of sync with contact_count"
            assert st.n_bend == count_bends(st.chain), "numba kernel: n_bend out of sync"
        return
    if kernel != "python":
        raise ValueError(f"unresolved sampler kernel {kernel!r}")
    mc_sweep(replica, steps, model_name, params, Tref, Tscale, kappa_bend, n_beads,
             reptation_fraction=reptation_fraction)


def configuration_dependent_model(model_name: str) -> bool:
    return bool(MODEL_REGISTRY[model_name]["configuration_dependent"])


def resolve_sampler_kernel(requested: str, model_name: str, params, Tref: float,
                           Tscale: float, kappa_bend: float, N: int, Ts,
                           verbose: bool = False,
                           reptation_fraction: float = 0.0) -> tuple[str, dict]:
    """Return (kernel, info).  ``info`` records the choice and the self-check."""
    requested = str(requested)
    if requested not in SAMPLER_KERNELS:
        raise ValueError(f"--kernel must be one of {SAMPLER_KERNELS}, got {requested!r}")
    if requested == "python":
        return "python", {"requested": requested, "kernel": "python", "reason": "requested"}
    _ik = _kernel_module()
    info: dict = {"requested": requested,
                  "numba_version": getattr(_ik, "NUMBA_VERSION", None) if _ik else None}
    if _ik is None or not _ik.NUMBA_AVAILABLE:
        if requested == "numba":
            raise RuntimeError("--kernel numba requested but numba (or isaw_kernels) is unavailable")
        info.update(kernel="python", reason="numba unavailable")
        return "python", info
    # A Numba compilation/runtime error inside the self-check comes back as a
    # failed check (check["_exception"] holds it); errors from the Python
    # reference sweep propagate.  The check runs once, before any sampling.
    check = _ik.selfcheck(_sys.modules[__name__], model_name, params, Tref, Tscale,
                          float(kappa_bend), int(N), list(np.asarray(Ts, dtype=float)),
                          reptation_fraction=float(reptation_fraction))
    exc = check.pop("_exception", None)
    info["selfcheck"] = check
    if not check.get("ok"):
        if requested == "numba":
            raise RuntimeError(
                f"--kernel numba: the numba kernel failed its start-up self-check "
                f"({check.get('reason')}); use --kernel python, or --kernel auto to "
                f"fall back automatically") from exc
        info.update(kernel="python", reason=f"self-check failed: {check.get('reason')}")
        import warnings as _warnings
        _warnings.warn(f"--kernel auto: numba self-check failed ({check.get('reason')}); "
                       f"using the python kernel", RuntimeWarning, stacklevel=2)
        if verbose:
            print(f"  [kernel] numba self-check FAILED ({check.get('reason')}); using python")
        return "python", info
    info.update(kernel="numba", reason="self-check passed")
    if verbose:
        print(f"  [kernel] numba {info['numba_version']} (self-check: identical to python "
              f"at {len(check['temperatures'])} temperatures x {check['steps']} steps)")
    return "numba", info


# ---------------------------------------------------------------------------
# Parallel worker (top-level for pickling on Windows spawn)
# ---------------------------------------------------------------------------

def evolve_replica_worker(
    state: "ChainState",
    temperature: float,
    local_acc: int,
    local_prop: int,
    move_counters: np.ndarray,
    steps: int,
    model_name: str,
    params: list,
    Tref: float,
    Tscale: float,
    seed: int,
    kappa_bend: float = 0.0,
    n_beads=None,
    kernel: str = "python",
    reptation_fraction: float = 0.0,
) -> tuple["ChainState", int, int, np.ndarray]:
    """Deterministically sweep one lane without transferring trajectories.

    Only the mutable chain state and bounded acceptance counters (scalar
    accept/propose totals plus the small fixed-size move-counter block) cross
    the process boundary.  Sending the full Replica would also pickle its
    ever-growing trajectories every cycle, causing O(n_cycles^2) serialization
    overhead.  ``n_beads`` (the runtime chain length) is forwarded to the sweep
    for the contact-quadratic m^2/(2N) normalization; it matches ``len(chain)``.
    """
    _seed_all(seed)
    replica = Replica(
        T=float(temperature), state=state,
        local_acc=int(local_acc), local_prop=int(local_prop),
        move_counters=np.asarray(move_counters, dtype=np.int64).copy(),
    )
    sweep_replica(kernel, replica, steps, model_name, params, Tref, Tscale,
                  kappa_bend, n_beads, reptation_fraction=reptation_fraction)
    return (replica.state, replica.local_acc, replica.local_prop,
            replica.move_counters)


# ---------------------------------------------------------------------------
# Structural-observable recording (main process only; never in the MC hot loop)
# ---------------------------------------------------------------------------

def _record_scalar_observables(rep: Replica) -> tuple[float, float]:
    """Append per-cycle scalar observables; return (Rg2, Ree2) in lattice units.

    Records E, contacts (from the cached state.m), Rg, Rg^2, and Ree^2 every
    cycle.  These are cheap (O(N)) and recorded at full cadence so the canonical
    distributions and backward-compatible trajectories are unchanged.
    """
    rg2 = ico.radius_of_gyration_squared(rep.state.chain)
    ree2 = ico.end_to_end_distance_squared(rep.state.chain)
    rep.E_traj.append(rep.state.E)
    rep.C_traj.append(float(rep.state.m))
    rep.Rg_traj.append(math.sqrt(rg2))
    rep.Rg2_traj.append(rg2)
    rep.Ree2_traj.append(ree2)
    # Cached bend count (O(1) read); additive, never alters sampling.
    rep.n_bend_traj.append(int(rep.state.n_bend))
    return rg2, ree2


def _record_structural_sample(
    rep: Replica, cycle: int, n_beads: int, save_m_r: bool = False,
    fixed_defs: dict | None = None, scaled_defs: dict | None = None,
) -> None:
    """Append contact-map-derived structural observables for one replica.

    Builds the contact map, verifies its count against the cached ``state.m``,
    and stores m_long_fixed, m_global_scaled, S_max, largest-component fraction,
    and the originating cycle index, using the EXACT resolved bin definitions
    (``fixed_defs``/``scaled_defs``) rather than module defaults.  The full m_r
    vector is retained in memory ONLY when ``save_m_r`` is True.  Raises if the
    recomputed count disagrees with ``state.m``.
    """
    cp, _seps = ico.build_contact_map(rep.state.chain)
    if cp.shape[0] != int(rep.state.m):
        raise RuntimeError(
            f"structural sample: contact-map count {cp.shape[0]} disagrees with "
            f"state.m={rep.state.m} (lane T={rep.T}, cycle={cycle})"
        )
    m_r = ico.contact_separation_counts(cp, n_beads)
    fixed = ico.bin_contact_separations_fixed(m_r, n_beads, fixed_defs)
    scaled = ico.bin_contact_separations_scaled(m_r, n_beads, scaled_defs)
    graph = ico.contact_graph_summary(cp, n_beads)
    rep.m_long_traj.append(int(fixed["m_long_fixed"]))
    rep.m_global_scaled_traj.append(int(scaled["m_global_scaled"]))
    rep.Smax_traj.append(int(graph["largest_component_vertices"]))
    rep.largest_component_fraction_traj.append(
        float(graph["largest_component_fraction_of_N"])
    )
    if save_m_r:
        rep.m_r_traj.append(m_r.astype(np.int32))
    rep.structural_cycles.append(int(cycle))


def _validate_stride(name: str, value: int) -> int:
    v = int(value)
    if v < 1:
        raise ValueError(f"{name} must be >= 1, got {value!r}")
    return v


# ---------------------------------------------------------------------------
# Main REMD loop
# ---------------------------------------------------------------------------

def run_remd(
    N: int,
    Ts: np.ndarray,
    steps_per_swap: int,
    n_cycles: int,
    model_name: str,
    params: list,
    Tref: float,
    Tscale: float,
    seed: int | None = None,
    verbose: bool = True,
    n_workers: int = 1,
    timing: bool = False,
    diagnostics: bool = False,
    diag_store: dict | None = None,
    structural_observables: bool = False,
    structural_stride: int = 1,
    save_m_r: bool = False,
    bin_defs: dict | None = None,
    snapshot_writer: "SnapshotWriter | None" = None,
    snapshot_stride: int = 1,
    snapshot_start_cycle: int = 0,
    kappa_bend: float = 0.0,
    kernel: str = "python",
    rng_scheme: str = "auto",
    reptation_fraction: float = 0.0,
) -> tuple[list[Replica], np.ndarray, np.ndarray]:
    """
    Run REMD.

    Each cycle:
      1. Every replica runs `steps_per_swap` local Metropolis steps.
      2. Adjacent pairs attempt swaps with even/odd alternation.
      3. Scalar observables (E, m, Rg, Rg^2, Ree^2) are recorded for every lane.
      4. Every ``structural_stride`` cycles, contact-map-derived structural
         observables (m_r, m_long, S_max, largest-component fraction) are
         recorded.  These use a separate trajectory length; missing cycles are
         not index-aligned with the scalar trajectories.
      5. When a ``snapshot_writer`` is supplied, coordinates and per-lane scalars
         are streamed to disk every ``snapshot_stride`` cycles, starting at
         ``snapshot_start_cycle``.

    ``kernel`` selects the local-sweep implementation ("python", "numba" or
    "auto"; see :func:`resolve_sampler_kernel`) -- the sampled trajectory is the
    same either way.  ``rng_scheme`` selects the random-number stream of the
    local sweeps: "auto" keeps the historical behaviour (one global stream when
    n_workers == 1, a fresh seed per cycle and lane in worker mode);
    "per-lane" uses the worker-mode seeding even when n_workers == 1, so a
    one-process run reproduces an n_workers >= 2 run exactly.

    ``kappa_bend`` adds the fixed reduced bending penalty kappa_bend*n_bend to the
    LOCAL Metropolis rule only.  Being temperature-independent it cancels exactly
    in the swap criterion (see :func:`swap_log_accept`), so swap acceptance is
    unaffected.  At the default 0.0 the sampler is bit-for-bit the original.

    ``reptation_fraction`` (default 0.0 = off, bit-for-bit the original) adds
    slithering-snake moves to the local sweeps with that per-step probability;
    see :func:`attempt_reptation`.

    The target ensemble, local Metropolis rule, and swap criterion are
    unchanged by structural recording or snapshotting; all of that work happens
    in the main process after the sweeps/swaps for a cycle complete.

    Returns:
        replicas   — list of Replica objects with full trajectories
        swap_props — (nT-1,) array: swap proposals per adjacent pair
        swap_accs  — (nT-1,) array: swap acceptances per adjacent pair
    """
    # Explicit seed=None behavior (serial and multiprocessing): draw one fresh
    # nondeterministic base seed, seed all RNGs with it, and use it as the base
    # for deterministic per-cycle/per-lane worker seeds.  This makes both modes
    # well-defined; previously seed=None left the global RNG unseeded.
    if seed is None:
        seed = random.SystemRandom().randrange(1, 2 ** 31)
    if str(rng_scheme) not in RNG_SCHEMES:
        raise ValueError(f"rng_scheme must be one of {RNG_SCHEMES}, got {rng_scheme!r}")
    # Resolve the kernel before seeding: the self-check restores the global
    # random state it uses, and is followed by the run's own seeding below.
    reptation_fraction = validate_reptation_fraction(reptation_fraction)
    kernel, kernel_info = resolve_sampler_kernel(
        kernel, model_name, params, Tref, Tscale, kappa_bend, N, Ts, verbose=verbose,
        reptation_fraction=reptation_fraction)
    per_lane = (n_workers > 1) or (str(rng_scheme) == "per-lane")
    kernel_info["rng_scheme"] = "per-lane" if per_lane else "serial"
    if diag_store is not None:
        diag_store["sampler_implementation"] = kernel_info
    _seed_all(seed)

    structural_stride = _validate_stride("structural_stride", structural_stride)
    if save_m_r and not structural_observables:
        raise ValueError("save_m_r requires structural_observables to be enabled")
    save_configurations = snapshot_writer is not None
    if save_configurations:
        snapshot_stride = _validate_stride("snapshot_stride", snapshot_stride)
        if snapshot_start_cycle < 0:
            raise ValueError("snapshot_start_cycle must be >= 0")

    nT = len(Ts)
    n_beads = int(N)
    # Normalize + validate bin definitions ONCE at entry, even for direct
    # Python-API callers (not only via the CLI).  The result is a deep copy, so
    # the run never mutates module constants or the caller's dict, and the
    # definitions are validated semantically + as exhaustive partitions for N.
    # Phase 13: a direct API caller with bin_defs=None uses the RESOLVED schema
    # context (the JSON project definitions), NOT the isaw_contact_observables
    # compatibility constants -- so the online run and the CLI agree on one
    # authoritative definitions source.
    if bin_defs is None:
        import isaw_schema as _sch
        _ctx = _sch.active_definitions_context()
        # Thaw the recursively-frozen context bins to plain dicts before handing
        # them to normalize_bin_definitions (which deep-copies its inputs).
        _fixed_in = _sch._thaw(_ctx.fixed_bins)
        _scaled_in = _sch._thaw(_ctx.scaled_bins)
        _src = _sch.PROV_JSON
    elif isinstance(bin_defs, dict):
        _fixed_in = bin_defs.get("fixed")
        _scaled_in = bin_defs.get("scaled")
        _src = bin_defs.get("bin_definition_source", "explicit_caller_definitions")
    else:
        _fixed_in = _scaled_in = None
        _src = "compatibility_fallback"
    bin_defs = ico.normalize_bin_definitions(
        _fixed_in, _scaled_in, n_beads=n_beads, source=_src,
    )
    _fixed_defs = bin_defs["fixed"]
    _scaled_defs = bin_defs["scaled"]

    replicas: list[Replica] = [
        Replica(
            T=float(T),
            state=ChainState.initial_straight(
                N, float(T), model_name, params, Tref, Tscale
            ),
            move_counters=new_move_counters(reptation=reptation_fraction > 0.0),
        )
        for T in Ts
    ]

    swap_props = np.zeros(nT - 1, dtype=int)
    swap_accs  = np.zeros(nT - 1, dtype=int)

    # Optional walker (configuration) identity tracking.  Lanes are temperature-
    # fixed; a "walker" is a configuration that migrates between lanes via swaps.
    # lane_walker[k] = walker currently in lane k; walker_lane[w] = lane of w.
    # Both are plain NumPy integer arrays (bounded memory, no Python objects).
    # Walker identity is tracked when *either* diagnostics or configuration
    # saving is active, because each saved snapshot must record its walker.
    track_walkers = bool(diagnostics) or save_configurations
    if track_walkers:
        lane_walker = np.arange(nT, dtype=np.int64)
        walker_lane = np.arange(nT, dtype=np.int64)
    # walker_temp_index (one row per cycle) is a diagnostics artifact only.
    if diagnostics:
        walker_temp_index = np.empty((n_cycles, nT), dtype=np.int32)
    else:
        walker_temp_index = None

    report_every = max(1, n_cycles // 20)
    base_seed = seed if seed is not None else 0
    # Use an explicit 'spawn' start method so worker startup is deterministic
    # and identical across platforms (Windows already defaults to spawn), and so
    # no forked parent state (e.g. an initialized plotting backend) leaks into
    # workers.  Worker seeds are supplied explicitly per cycle, so sampling is
    # unchanged by the start method.
    executor = (
        ProcessPoolExecutor(
            max_workers=min(n_workers, nT),
            mp_context=_mp.get_context("spawn"),
        )
        if n_workers > 1 else None
    )
    t_sweep_total = t_swap_total = t_struct_total = 0.0

    try:
        for cycle in range(n_cycles):
            t0 = time.perf_counter()

            if executor is not None:
                worker_seeds = [base_seed + 100_000 * cycle + k for k in range(nT)]
                futures = [
                    executor.submit(
                        evolve_replica_worker,
                        replicas[k].state, replicas[k].T,
                        replicas[k].local_acc, replicas[k].local_prop,
                        replicas[k].move_counters,
                        steps_per_swap, model_name, params, Tref, Tscale,
                        worker_seeds[k], kappa_bend, n_beads, kernel,
                        reptation_fraction,
                    )
                    for k in range(nT)
                ]
                for k, fut in enumerate(futures):
                    state, local_acc, local_prop, move_counters = fut.result()
                    replicas[k].state = state
                    replicas[k].local_acc = local_acc
                    replicas[k].local_prop = local_prop
                    replicas[k].move_counters = move_counters
            elif per_lane:
                # Worker-mode seeding in this process: each lane's sweep draws
                # from a fresh stream seeded exactly as evolve_replica_worker
                # seeds it, and the main process's stream (swaps) is untouched,
                # as it is when the sweeps run in worker processes.
                for k, rep in enumerate(replicas):
                    saved_state = random.getstate()
                    try:
                        random.seed(int(base_seed + 100_000 * cycle + k))
                        sweep_replica(kernel, rep, steps_per_swap, model_name, params,
                                      Tref, Tscale, kappa_bend, n_beads,
                                      reptation_fraction=reptation_fraction)
                    finally:
                        random.setstate(saved_state)
            else:
                for rep in replicas:
                    sweep_replica(kernel, rep, steps_per_swap, model_name, params,
                                  Tref, Tscale, kappa_bend, n_beads,
                                  reptation_fraction=reptation_fraction)

            t1 = time.perf_counter()
            t_sweep_total += t1 - t0

            start = cycle % 2
            for k in range(start, nT - 1, 2):
                swap_props[k] += 1
                if attempt_swap(
                    replicas[k], replicas[k + 1], model_name, params, Tref, Tscale,
                    n_beads
                ):
                    swap_accs[k] += 1
                    if track_walkers:
                        wa = lane_walker[k]
                        wb = lane_walker[k + 1]
                        lane_walker[k] = wb
                        lane_walker[k + 1] = wa
                        walker_lane[wa] = k + 1
                        walker_lane[wb] = k

            t2 = time.perf_counter()
            t_swap_total += t2 - t1

            # --- observable recording (main process) ---------------------------
            do_structural = (
                structural_observables and (cycle % structural_stride) == 0
            )
            do_snapshot = (
                save_configurations
                and cycle >= snapshot_start_cycle
                and ((cycle - snapshot_start_cycle) % snapshot_stride) == 0
            )
            snap_coords = snap_contacts = snap_rg2 = snap_ree2 = None
            if do_snapshot:
                snap_coords = np.empty((nT, n_beads, 3), dtype=np.int64)
                snap_contacts = np.empty(nT, dtype=np.int64)
                snap_rg2 = np.empty(nT, dtype=np.float64)
                snap_ree2 = np.empty(nT, dtype=np.float64)

            for k, rep in enumerate(replicas):
                rg2, ree2 = _record_scalar_observables(rep)
                if do_structural:
                    _record_structural_sample(
                        rep, cycle, n_beads, save_m_r, _fixed_defs, _scaled_defs)
                if do_snapshot:
                    snap_coords[k] = np.asarray(rep.state.chain, dtype=np.int64)
                    snap_contacts[k] = int(rep.state.m)
                    snap_rg2[k] = rg2
                    snap_ree2[k] = ree2

            if do_snapshot:
                snapshot_writer.append(
                    cycle=cycle,
                    coordinates=snap_coords,
                    walker_id=lane_walker.astype(np.int64),
                    contacts=snap_contacts,
                    rg2_lattice=snap_rg2,
                    ree2_lattice=snap_ree2,
                )

            if diagnostics:
                walker_temp_index[cycle] = walker_lane

            t_struct_total += time.perf_counter() - t2

            if verbose and (cycle + 1) % report_every == 0:
                rates = " ".join(
                    (
                        f"{swap_accs[k]/swap_props[k]:.2f}"
                        if swap_props[k] > 0 else "n/a"
                    )
                    for k in range(nT - 1)
                )
                print(f"  cycle {cycle+1:>6}/{n_cycles}  swap rates: {rates}")

    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    if timing:
        total = t_sweep_total + t_swap_total + t_struct_total
        print(
            f"Timing:  sweeps {t_sweep_total:.2f}s  |"
            f"  swaps {t_swap_total:.2f}s  |"
            f"  structural {t_struct_total:.2f}s  |"
            f"  total {total:.2f}s"
        )

    if diagnostics and diag_store is not None:
        diag_store["walker_temp_index"] = walker_temp_index

    return replicas, swap_props, swap_accs


# ---------------------------------------------------------------------------
# Post-processing: statistics and distributions
# ---------------------------------------------------------------------------

def compute_statistics(
    replicas: list[Replica],
    burnin_frac: float = 0.7,
    rg_scale: float = 1.0,
) -> list[dict]:
    """Compute means and stds over the last (1-burnin_frac) of each trajectory.

    Rg is sampled in lattice units.  ``rg_scale`` converts it to output units:
    Rg_output = rg_scale * Rg_lattice.  Both the raw lattice values
    (Rg_mean_lattice, Rg_std_lattice) and the scaled output values
    (Rg_mean, Rg_std) are returned.  Physics is unaffected (rg_scale only
    rescales the reported Rg).
    """
    def _ms(arr):
        a = np.asarray(arr, dtype=float)
        if a.size == 0:
            return float("nan"), float("nan")
        return float(np.nanmean(a)), float(np.nanstd(a, ddof=0))

    results = []
    for rep in replicas:
        n = len(rep.E_traj)
        s = int(math.floor(n * burnin_frac))

        E_arr  = np.array(rep.E_traj[s:],  dtype=float)
        C_arr  = np.array(rep.C_traj[s:],  dtype=float)
        Rg_arr = np.array(rep.Rg_traj[s:], dtype=float)
        Rg2_arr  = np.array(rep.Rg2_traj[s:],  dtype=float)
        Ree2_arr = np.array(rep.Ree2_traj[s:], dtype=float)

        Rg_mean_lattice, Rg_std_lattice = _ms(Rg_arr)
        Rg2_mean_lat, Rg2_std_lat = _ms(Rg2_arr)
        Ree2_mean_lat, Ree2_std_lat = _ms(Ree2_arr)

        # Structural (contact-map) trajectories use their own burn-in slice
        # because they may be sampled at a coarser stride than the scalars.
        ns = len(rep.m_long_traj)
        ss = int(math.floor(ns * burnin_frac))
        m_long_mean, m_long_std = _ms(rep.m_long_traj[ss:])
        m_global_mean, m_global_std = _ms(rep.m_global_scaled_traj[ss:])
        smax_mean, smax_std = _ms(rep.Smax_traj[ss:])
        lcf_mean, lcf_std = _ms(rep.largest_component_fraction_traj[ss:])

        results.append({
            "T":        rep.T,
            "E_mean":   float(np.nanmean(E_arr)) if E_arr.size else float("nan"),
            "E_std":    float(np.nanstd(E_arr,  ddof=0)) if E_arr.size else float("nan"),
            "C_mean":   float(np.nanmean(C_arr)) if C_arr.size else float("nan"),
            "C_std":    float(np.nanstd(C_arr,  ddof=0)) if C_arr.size else float("nan"),
            "Rg_mean_lattice": Rg_mean_lattice,
            "Rg_std_lattice":  Rg_std_lattice,
            "Rg_mean":  rg_scale * Rg_mean_lattice,
            "Rg_std":   rg_scale * Rg_std_lattice,
            # R_g^2 / R_ee^2: squared lengths scale by rg_scale**2.
            "Rg2_mean_lattice": Rg2_mean_lat,
            "Rg2_std_lattice":  Rg2_std_lat,
            "Rg2_mean":  (rg_scale ** 2) * Rg2_mean_lat,
            "Rg2_std":   (rg_scale ** 2) * Rg2_std_lat,
            "Ree2_mean_lattice": Ree2_mean_lat,
            "Ree2_std_lattice":  Ree2_std_lat,
            "Ree2_mean":  (rg_scale ** 2) * Ree2_mean_lat,
            "Ree2_std":   (rg_scale ** 2) * Ree2_std_lat,
            # Contact/graph observables: never rescaled by rg_scale.
            # m_long_mean/std are the compatibility aliases for the FIXED scheme.
            "m_long_mean": m_long_mean,
            "m_long_std":  m_long_std,
            "m_long_fixed_mean": m_long_mean,
            "m_long_fixed_std":  m_long_std,
            "m_global_scaled_mean": m_global_mean,
            "m_global_scaled_std":  m_global_std,
            "Smax_mean":   smax_mean,
            "Smax_std":    smax_std,
            "largest_component_fraction_mean": lcf_mean,
            "largest_component_fraction_std":  lcf_std,
            "n_structural_samples": int(ns),
            # local_acc_rate is the LEGACY (null-inclusive) acceptance rate.
            "local_acc_rate": rep.local_acc_rate,
            "state_changing_acceptance_rate": rep.state_changing_acceptance_rate,
        })
    return results


def build_distributions(
    replicas: list[Replica],
    rg_bins: int = 80,
    burnin_frac: float = 0.7,
    rg_scale: float = 1.0,
) -> dict:
    """
    Build P(m|T) and P(Rg|T) from post-burnin replica trajectories.

    Rg is sampled and histogrammed in lattice units; ``rg_scale`` converts the
    saved Rg axis to output units (Rg_output = rg_scale * Rg_lattice).  The
    histogram is probability mass and is unchanged by scaling the axis.

    Returns a dict with the canonical keys (Ts, c_vals, Pc, rg_edges,
    rg_centers, Prg) carrying scaled/output Rg units, the raw lattice Rg grid
    (rg_edges_lattice, rg_centers_lattice), the scale metadata (rg_scale), and
    compatibility aliases for fit_lattice_contact_model.py (temps, ct_centers,
    ct_hists, rg_hists).
    """
    nT = len(replicas)
    Ts = np.array([rep.T for rep in replicas], dtype=float)

    C_arrs:        list[np.ndarray] = []
    Rg_arrs_lattice: list[np.ndarray] = []
    for rep in replicas:
        n = len(rep.C_traj)
        s = int(math.floor(n * burnin_frac))
        C_arrs.append(np.array(rep.C_traj[s:],  dtype=float))
        Rg_arrs_lattice.append(np.array(rep.Rg_traj[s:], dtype=float))

    maxC = max(
        (int(np.nanmax(a)) for a in C_arrs if a.size > 0),
        default=0,
    )

    # Build the Rg grid from the raw lattice Rg samples.
    rg_all = np.concatenate([a[np.isfinite(a)] for a in Rg_arrs_lattice if a.size > 0])
    if rg_all.size > 0:
        rg_lo, rg_hi = float(rg_all.min()), float(rg_all.max())
        pad = 0.02 * (rg_hi - rg_lo) if rg_hi > rg_lo else 1e-9
    else:
        rg_lo, rg_hi, pad = 0.0, 1.0, 0.0
    rg_edges_lattice   = np.linspace(rg_lo - pad, rg_hi + pad, rg_bins + 1)
    rg_centers_lattice = 0.5 * (rg_edges_lattice[:-1] + rg_edges_lattice[1:])

    Pc  = np.full((nT, maxC + 1), np.nan, dtype=float)
    Prg = np.full((nT, rg_bins),  np.nan, dtype=float)

    for i, (C_arr, Rg_arr) in enumerate(zip(C_arrs, Rg_arrs_lattice)):
        if C_arr.size > 0:
            c_int = np.rint(C_arr).astype(int)
            row   = np.zeros(maxC + 1, dtype=float)
            valid = (c_int >= 0) & (c_int <= maxC)
            np.add.at(row, c_int[valid], 1)
            s = row.sum()
            if s > 0:
                Pc[i] = row / s

        rg = Rg_arr[np.isfinite(Rg_arr)]
        if rg.size > 0:
            counts, _ = np.histogram(rg, bins=rg_edges_lattice)
            s = counts.sum()
            if s > 0:
                Prg[i] = counts.astype(float) / s

    # Scaled / output-unit Rg axis.  Probability mass (Prg) is unchanged.
    rg_edges_scaled   = rg_scale * rg_edges_lattice
    rg_centers_scaled = rg_scale * rg_centers_lattice

    c_vals = np.arange(maxC + 1, dtype=int)

    return {
        # Canonical keys (Rg axis in scaled/output units)
        "Ts":         Ts,
        "c_vals":     c_vals,
        "Pc":         Pc,
        "rg_edges":   rg_edges_scaled,
        "rg_centers": rg_centers_scaled,
        "Prg":        Prg,
        # Raw lattice-unit Rg grid
        "rg_edges_lattice":   rg_edges_lattice,
        "rg_centers_lattice": rg_centers_lattice,
        # Scale metadata
        "rg_scale":   float(rg_scale),
        # Aliases for fit_lattice_contact_model.py
        "temps":      Ts,
        "ct_centers": c_vals.astype(float),
        "ct_hists":   Pc,
        "rg_hists":   Prg,
    }


def _bend_fraction_by_temp(
    replicas: list, N: int, burnin_frac: float = 0.0
) -> np.ndarray:
    """Post-burn-in mean bend fraction n_bend/(N-2) for each temperature lane.

    Additive summary of the cached bend-count trajectory.  Returns NaN for lanes
    with no post-burn-in samples and, for every lane, when the chain is too
    short to bend (N <= 2).
    """
    denom = int(N) - 2
    out = np.full(len(replicas), np.nan, dtype=float)
    if denom <= 0:
        return out
    for i, rep in enumerate(replicas):
        arr = np.asarray(rep.n_bend_traj, dtype=float)
        s = int(math.floor(arr.size * float(burnin_frac)))
        post = arr[s:]
        if post.size:
            out[i] = float(post.mean()) / denom
    return out


# ---------------------------------------------------------------------------
# Convergence and mixing diagnostics (optional; never alters canonical output)
# ---------------------------------------------------------------------------
# These diagnostics are computed in the main process from data the REMD loop
# already produces (per-lane post-burn-in observable trajectories and, when
# diagnostics are enabled, a walker temperature-index trajectory).  They do not
# touch the sampling rule, the swap criterion, the canonical distributions, or
# the multiprocessing path.

# Default thresholds for convergence/mixing warnings.  Every threshold is
# overridable from the CLI (and therefore from the suite config) and is recorded
# verbatim in run_diagnostics.json so a run is self-describing.
DEFAULT_DIAG_THRESHOLDS = {
    "min_round_trips": 1,        # warn if total low->high->low round trips < this
    "min_temp_coverage": 0.5,    # warn if any walker visits < this fraction of T
    "min_ess": 50.0,             # warn if any lane/observable ESS < this
    "max_drift": 1.0,            # warn if |early-late drift| / std > this
    "min_swap_rate": 0.05,       # warn if any adjacent swap rate < this
    "min_structural_samples": 20,  # warn if post-burn-in structural samples < this
    "min_state_changing_move_rate": 0.01,  # warn if state-changing accept rate < this
}
DEFAULT_DIAG_N_BLOCKS = 5


def _autocovariance(x: np.ndarray) -> np.ndarray:
    """Biased autocovariance (lags 0..n-1) via FFT; acov[0] is the variance."""
    x = np.asarray(x, dtype=float)
    n = x.size
    x = x - x.mean()
    size = 1
    while size < 2 * n:
        size *= 2
    f = np.fft.rfft(x, n=size)
    acov = np.fft.irfft(f * np.conjugate(f), n=size)[:n].real
    acov /= float(n)
    return acov


def integrated_autocorr_time(x) -> dict:
    """Integrated autocorrelation time via Geyer's initial-positive-sequence rule.

    Estimator (Geyer 1992): with normalized autocorrelations rho_k, form the
    paired sums Gamma_m = rho_{2m} + rho_{2m+1}.  The initial positive sequence
    truncates at the first m with Gamma_m <= 0, and

        tau_int = 2 * sum_{m=0..M} Gamma_m - 1,   ESS = n / tau_int.

    This is a documented, robust, monotone truncation that avoids summing noisy
    high-lag autocorrelations.  Returns a dict with tau_int, ess, n_samples and
    the method label.  A (near-)constant series is reported as tau_int = 1.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    if n < 2:
        return {"tau_int": float("nan"), "ess": float("nan"),
                "n_samples": int(n), "method": "insufficient_samples"}
    acov = _autocovariance(x)
    var = acov[0]
    if not np.isfinite(var) or var <= 0.0:
        return {"tau_int": 1.0, "ess": float(n), "n_samples": int(n),
                "method": "constant_series"}
    rho = acov / var
    gamma_sum = 0.0
    m = 0
    max_m = (n - 1) // 2
    while m <= max_m:
        idx = 2 * m
        g = rho[idx] + (rho[idx + 1] if (idx + 1) < n else 0.0)
        if g <= 0.0:
            break
        gamma_sum += g
        m += 1
    tau = 2.0 * gamma_sum - 1.0
    if not np.isfinite(tau) or tau < 1.0:
        tau = 1.0
    ess = n / tau
    if ess > n:
        ess = float(n)
    return {"tau_int": float(tau), "ess": float(ess), "n_samples": int(n),
            "method": "geyer_initial_positive_sequence"}


def early_late_drift(x) -> dict:
    """Compare the mean of the first half vs the second half of a series.

    Returns the raw drift (late - early) and the drift expressed in units of the
    series standard deviation (drift_in_std), which is the scale used for the
    configurable drift warning.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    if n < 2:
        return {"early_mean": float("nan"), "late_mean": float("nan"),
                "drift": float("nan"), "drift_in_std": float("nan")}
    half = n // 2
    early = float(x[:half].mean())
    late = float(x[half:].mean())
    drift = late - early
    sd = float(x.std(ddof=0))
    return {"early_mean": early, "late_mean": late, "drift": float(drift),
            "drift_in_std": float(drift / sd) if sd > 0.0 else 0.0}


def block_mean_stability(x, n_blocks: int) -> dict:
    """Stability of block means over `n_blocks` contiguous blocks.

    Reports the block means, their standard deviation, and the block-mean range
    normalized by the overall standard deviation (a scale-free stability index).
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    nb = max(1, int(n_blocks))
    if n < 1:
        return {"n_blocks": int(nb), "block_means": [],
                "block_mean_std": float("nan"),
                "block_mean_range_over_std": float("nan")}
    nb = min(nb, n)
    blocks = np.array_split(x, nb)
    bm = np.array([float(b.mean()) for b in blocks if b.size > 0], dtype=float)
    overall = float(x.std(ddof=0))
    bms = float(bm.std(ddof=0)) if bm.size > 1 else 0.0
    rng = float(bm.max() - bm.min()) if bm.size > 0 else 0.0
    return {"n_blocks": int(bm.size),
            "block_means": [float(v) for v in bm],
            "block_mean_std": bms,
            "block_mean_range_over_std": (rng / overall) if overall > 0.0 else 0.0}


def analyze_walker_trajectory(path, nT: int) -> dict:
    """Mixing diagnostics for one walker's temperature-index trajectory.

    `path` is the sequence of temperature indices (0 = lowest T, nT-1 = highest)
    occupied by a single walker across cycles.  Computes:
      - temperature-occupancy histogram and fraction of states visited;
      - first-passage times low->high and high->low;
      - complete L->H->L and H->L->H round-trip counts and durations.
    Round trips are counted on the sequence of extreme-temperature touches, so
    an alternating L,H,L,H,... record yields overlapping (shared-endpoint) trips
    in the conventional REMD sense.
    """
    path = np.asarray(path).astype(int)
    n = path.size
    occ = np.bincount(path, minlength=nT)[:nT] if nT > 0 else np.array([], dtype=int)
    visited = int(np.count_nonzero(occ))
    frac = (visited / float(nT)) if nT > 0 else 0.0

    bottom, top = 0, nT - 1
    events = []  # (cycle, 'L'|'H') at each *change* of extreme touched
    cur = None
    for c in range(n):
        v = int(path[c])
        if v == bottom:
            lab = "L"
        elif v == top:
            lab = "H"
        else:
            continue
        if lab != cur:
            events.append((c, lab))
            cur = lab

    lh, hl = [], []
    for i in range(len(events) - 1):
        a, b = events[i], events[i + 1]
        if a[1] == "L" and b[1] == "H":
            lh.append(b[0] - a[0])
        elif a[1] == "H" and b[1] == "L":
            hl.append(b[0] - a[0])

    dur_lhl, dur_hlh = [], []
    for i in range(len(events) - 2):
        a, b, c2 = events[i], events[i + 1], events[i + 2]
        if a[1] == "L" and b[1] == "H" and c2[1] == "L":
            dur_lhl.append(c2[0] - a[0])
        elif a[1] == "H" and b[1] == "L" and c2[1] == "H":
            dur_hlh.append(c2[0] - a[0])

    all_dur = dur_lhl + dur_hlh
    return {
        "occupancy": occ.astype(int),
        "n_visited": visited,
        "fraction_visited": float(frac),
        "first_passage_low_to_high": (int(lh[0]) if lh else None),
        "first_passage_high_to_low": (int(hl[0]) if hl else None),
        "n_round_trips_low": int(len(dur_lhl)),    # complete low->high->low
        "n_round_trips_high": int(len(dur_hlh)),   # complete high->low->high
        "n_round_trips": int(len(dur_lhl) + len(dur_hlh)),
        "round_trip_durations_low": [int(d) for d in dur_lhl],
        "round_trip_durations_high": [int(d) for d in dur_hlh],
        "mean_round_trip_duration": (float(np.mean(all_dur)) if all_dur else None),
    }


def _post_burnin_slice(n: int, burnin_frac: float) -> int:
    return int(math.floor(n * burnin_frac))


def compute_run_diagnostics(
    replicas: list,
    swap_props: np.ndarray,
    swap_accs: np.ndarray,
    walker_temp_index: np.ndarray,
    Ts: np.ndarray,
    burnin_frac: float,
    n_blocks: int,
    thresholds: dict,
    rg_scale: float = 1.0,
    structural_observables_enabled: bool = False,
) -> dict:
    """Assemble per-lane convergence and per-walker mixing diagnostics + warnings.

    When ``structural_observables_enabled`` is False, structural ESS/drift and
    insufficient-sample warnings are suppressed and the disabled state is
    recorded; per-cycle observables (contacts, Rg, Rg2, Ree2, energy) are always
    diagnosed.  Each observable emits at most one canonical ESS warning type
    (no duplicate ``low_ess`` + ``low_ess_contacts``).

    Lane convergence (autocorrelation/ESS/drift/block stability) is computed on
    the post-burn-in segment of each temperature lane (matching the canonical
    distributions).  Walker mixing (round trips, coverage) uses the full
    temperature-index trajectory, because burn-in is part of mixing.
    """
    nT = len(replicas)
    Ts = np.asarray(Ts, dtype=float)
    thr = dict(DEFAULT_DIAG_THRESHOLDS)
    thr.update(thresholds or {})

    lane_conv = []
    for i, rep in enumerate(replicas):
        n = len(rep.C_traj)
        s = _post_burnin_slice(n, burnin_frac)
        C = np.asarray(rep.C_traj[s:], dtype=float)
        E = np.asarray(rep.E_traj[s:], dtype=float)
        Rg = np.asarray(rep.Rg_traj[s:], dtype=float) * float(rg_scale)
        # Scalar structural observables share the per-cycle slice; squared
        # lengths scale by rg_scale**2.
        Rg2 = np.asarray(rep.Rg2_traj[s:], dtype=float) * float(rg_scale) ** 2
        Ree2 = np.asarray(rep.Ree2_traj[s:], dtype=float) * float(rg_scale) ** 2
        # Cached bend count (per-cycle, dimensionless -> never rescaled).  Empty
        # for replicas that did not track bends; diagnosed but never warned on.
        NB = np.asarray(rep.n_bend_traj[s:], dtype=float)
        # Contact-map structural observables use their own (coarser) sample
        # count and cycle spacing; never rescaled by rg_scale.
        ns = len(rep.m_long_traj)
        ss = _post_burnin_slice(ns, burnin_frac)
        m_long = np.asarray(rep.m_long_traj[ss:], dtype=float)
        m_global = np.asarray(rep.m_global_scaled_traj[ss:], dtype=float)
        Smax = np.asarray(rep.Smax_traj[ss:], dtype=float)
        lcf = np.asarray(rep.largest_component_fraction_traj[ss:], dtype=float)
        struct_cycles = np.asarray(rep.structural_cycles[ss:], dtype=int)
        struct_spacing = (
            int(np.median(np.diff(struct_cycles)))
            if struct_cycles.size >= 2 else 1
        )
        # structural_burnin_start_index is a sample index into the structural
        # trajectory; structural_burnin_start_cycle is the originating REMD cycle.
        struct_start_cycle = (
            int(rep.structural_cycles[ss])
            if ns > 0 and ss < ns else None
        )
        entry = {
            "temperature_index": int(i),
            "temperature": float(Ts[i]) if i < Ts.size else float("nan"),
            "n_post_burnin": int(C.size),
            "n_post_burnin_structural": int(m_long.size),
            "structural_cycle_spacing": struct_spacing,
            "structural_burnin_start_index": int(ss),
            "structural_burnin_start_cycle": struct_start_cycle,
        }
        # spacing: per-cycle observables have cycle-spacing 1; structural
        # observables (sampled at structural_stride) use struct_spacing so that
        # tau_int_cycles is expressed in REMD cycles, not in sample steps.
        for name, arr, spacing in (
            ("contacts", C, 1), ("rg", Rg, 1), ("rg2", Rg2, 1),
            ("ree2", Ree2, 1), ("energy", E, 1), ("n_bend", NB, 1),
            ("m_long_fixed", m_long, struct_spacing),
            ("m_global_scaled", m_global, struct_spacing),
            ("smax", Smax, struct_spacing),
            ("largest_component_fraction", lcf, struct_spacing),
        ):
            ac = integrated_autocorr_time(arr)
            dr = early_late_drift(arr)
            bl = block_mean_stability(arr, n_blocks)
            tau_samples = ac["tau_int"]
            tau_cycles = (
                tau_samples * float(spacing)
                if np.isfinite(tau_samples) else float("nan")
            )
            entry[name] = {
                "mean": float(np.nanmean(arr)) if arr.size else float("nan"),
                "std": float(np.nanstd(arr, ddof=0)) if arr.size else float("nan"),
                # tau_int kept as a compatibility alias (== tau_int_samples).
                "tau_int": tau_samples,
                "tau_int_samples": tau_samples,
                "tau_int_cycles": tau_cycles,
                "sample_cycle_spacing": int(spacing),
                "ess": ac["ess"],
                "n_samples": ac["n_samples"],
                "acf_method": ac["method"],
                "drift": dr["drift"],
                "drift_in_std": dr["drift_in_std"],
                "early_mean": dr["early_mean"],
                "late_mean": dr["late_mean"],
                "block_mean_std": bl["block_mean_std"],
                "block_mean_range_over_std": bl["block_mean_range_over_std"],
                "block_means": bl["block_means"],
            }
        # Backward-compatible alias: keep "m_long" pointing at m_long_fixed.
        entry["m_long"] = entry["m_long_fixed"]
        lane_conv.append(entry)

    wti = np.asarray(walker_temp_index)
    n_walkers = wti.shape[1] if wti.ndim == 2 else 0
    walker_diag = []
    for w in range(n_walkers):
        wd = analyze_walker_trajectory(wti[:, w], nT)
        wd["walker"] = int(w)
        walker_diag.append(wd)

    swap_rates = []
    for k in range(len(swap_props)):
        p = int(swap_props[k])
        a = int(swap_accs[k])
        swap_rates.append((a / p) if p > 0 else float("nan"))
    swap_rates_arr = np.array(swap_rates, dtype=float)
    finite_swap = swap_rates_arr[np.isfinite(swap_rates_arr)]

    # --- summary scalars used for warnings and cross-run aggregation ---
    def _obs_esss(name):
        return [lane[name]["ess"] for lane in lane_conv
                if np.isfinite(lane[name]["ess"])]

    def _obs_taus(name):
        return [lane[name]["tau_int"] for lane in lane_conv
                if np.isfinite(lane[name]["tau_int"])]

    ess_contacts = _obs_esss("contacts")
    drift_contacts = [abs(lane["contacts"]["drift_in_std"]) for lane in lane_conv
                      if np.isfinite(lane["contacts"]["drift_in_std"])]
    coverage = [w["fraction_visited"] for w in walker_diag]
    rt_low = [w["n_round_trips_low"] for w in walker_diag]
    total_round_trips = int(sum(rt_low))

    # Structural-observable ESS (separate stride; report per observable).
    # Canonical observable keys (no aliases): contact-map structural observables
    # are m_long_fixed / m_global_scaled / smax / largest_component_fraction.
    struct_obs = ("m_long_fixed", "m_global_scaled", "smax",
                  "largest_component_fraction")
    struct_min_ess = {}
    for name in struct_obs:
        vals = _obs_esss(name)
        struct_min_ess[name] = float(min(vals)) if vals else float("nan")
    # rg2/ree2 are per-cycle scalars (always available) -> reported separately.
    for name in ("rg2", "ree2"):
        vals = _obs_esss(name)
        struct_min_ess[name] = float(min(vals)) if vals else float("nan")
    key_struct = ("contacts", "rg2", "m_long_fixed", "smax")
    key_struct_ess = []
    for name in key_struct:
        vals = _obs_esss(name)
        if vals:
            key_struct_ess.append(min(vals))
    min_ess_key_structural = float(min(key_struct_ess)) if key_struct_ess else float("nan")
    n_struct_samples = [lane["n_post_burnin_structural"] for lane in lane_conv]
    min_struct_samples = int(min(n_struct_samples)) if n_struct_samples else 0
    struct_drift = [
        abs(lane["m_long_fixed"]["drift_in_std"]) for lane in lane_conv
        if np.isfinite(lane["m_long_fixed"]["drift_in_std"])
    ]

    summary = {
        "n_temperatures": int(nT),
        "n_walkers": int(n_walkers),
        "total_round_trips_low": total_round_trips,
        "min_round_trips_per_walker": int(min(rt_low)) if rt_low else 0,
        "median_round_trips_per_walker": float(np.median(rt_low)) if rt_low else 0.0,
        "min_temp_coverage": float(min(coverage)) if coverage else float("nan"),
        "median_temp_coverage": float(np.median(coverage)) if coverage else float("nan"),
        "min_ess_contacts": float(min(ess_contacts)) if ess_contacts else float("nan"),
        "median_ess_contacts": float(np.median(ess_contacts)) if ess_contacts else float("nan"),
        "total_ess_contacts": float(sum(ess_contacts)) if ess_contacts else float("nan"),
        "max_autocorr_contacts": float(max(_obs_taus("contacts"))) if _obs_taus("contacts") else float("nan"),
        "max_autocorr_rg": float(max(_obs_taus("rg"))) if _obs_taus("rg") else float("nan"),
        "max_drift_contacts": float(max(drift_contacts)) if drift_contacts else float("nan"),
        "min_swap_rate": float(finite_swap.min()) if finite_swap.size else float("nan"),
        "median_swap_rate": float(np.median(finite_swap)) if finite_swap.size else float("nan"),
        # Structural-observable summary (separate sampling stride).
        "structural_observables_enabled": bool(structural_observables_enabled),
        "min_ess_rg2": struct_min_ess["rg2"],
        "min_ess_ree2": struct_min_ess["ree2"],
        "min_ess_m_long_fixed": struct_min_ess["m_long_fixed"],
        "min_ess_m_global_scaled": struct_min_ess["m_global_scaled"],
        "min_ess_smax": struct_min_ess["smax"],
        "min_ess_largest_component_fraction": struct_min_ess["largest_component_fraction"],
        "min_ess_key_structural": min_ess_key_structural,
        "min_structural_samples": min_struct_samples,
        "max_drift_m_long_fixed": float(max(struct_drift)) if struct_drift else float("nan"),
        # Supplementary bending observable (informational only; drives no warning
        # and shares the existing thresholds -- nothing new can fail because of it).
        "min_ess_n_bend": float(min(_obs_esss("n_bend"))) if _obs_esss("n_bend") else float("nan"),
        "median_ess_n_bend": float(np.median(_obs_esss("n_bend"))) if _obs_esss("n_bend") else float("nan"),
    }

    # --- threshold-driven warnings (structured + recorded) ---
    warnings = []

    def _warn(kind, message, value, threshold):
        warnings.append({"type": kind, "message": message,
                         "value": (None if value is None or (isinstance(value, float)
                                   and not math.isfinite(value)) else value),
                         "threshold": threshold})

    if total_round_trips < int(thr["min_round_trips"]):
        _warn("round_trips",
              f"total low->high->low round trips {total_round_trips} < "
              f"{thr['min_round_trips']}",
              total_round_trips, thr["min_round_trips"])
    if coverage and min(coverage) < float(thr["min_temp_coverage"]):
        _warn("temperature_coverage",
              f"minimum walker temperature coverage {min(coverage):.3f} < "
              f"{thr['min_temp_coverage']}",
              float(min(coverage)), thr["min_temp_coverage"])
    if drift_contacts and max(drift_contacts) > float(thr["max_drift"]):
        _warn("drift",
              f"maximum |contact drift|/std {max(drift_contacts):.3f} > "
              f"{thr['max_drift']}",
              float(max(drift_contacts)), thr["max_drift"])
    if finite_swap.size and float(finite_swap.min()) < float(thr["min_swap_rate"]):
        _warn("swap_rate",
              f"minimum adjacent swap rate {float(finite_swap.min()):.3f} < "
              f"{thr['min_swap_rate']}",
              float(finite_swap.min()), thr["min_swap_rate"])

    # --- per-observable ESS warnings: exactly one canonical type each --------
    # Always-on per-cycle observables.
    always_on = (
        ("low_ess_contacts", "contacts", "contact"),
        ("low_ess_rg2", "rg2", "Rg^2"),
        ("low_ess_ree2", "ree2", "Ree^2"),
    )
    # Structural observables only diagnosed when explicitly enabled.
    structural_ess = (
        ("low_ess_m_long_fixed", "m_long_fixed", "m_long_fixed"),
        ("low_ess_m_global_scaled", "m_global_scaled", "m_global_scaled"),
        ("low_ess_smax", "smax", "S_max"),
        ("low_ess_largest_component_fraction", "largest_component_fraction",
         "largest-component fraction"),
    )
    ess_specs = list(always_on)
    if structural_observables_enabled:
        ess_specs += list(structural_ess)
    for warn_kind, obs_name, label in ess_specs:
        vals = _obs_esss(obs_name)
        if vals and min(vals) < float(thr["min_ess"]):
            _warn(warn_kind,
                  f"minimum {label} ESS {min(vals):.1f} < {thr['min_ess']}",
                  float(min(vals)), thr["min_ess"])

    if structural_observables_enabled:
        if struct_drift and max(struct_drift) > float(thr["max_drift"]):
            _warn("structural_drift",
                  f"maximum |m_long_fixed drift|/std {max(struct_drift):.3f} > "
                  f"{thr['max_drift']}",
                  float(max(struct_drift)), thr["max_drift"])
        min_struct_thr = int(thr.get("min_structural_samples",
                                     DEFAULT_DIAG_THRESHOLDS["min_structural_samples"]))
        if n_struct_samples and min_struct_samples < min_struct_thr:
            _warn("insufficient_structural_samples",
                  f"minimum post-burn-in structural samples {min_struct_samples} < "
                  f"{min_struct_thr}",
                  int(min_struct_samples), min_struct_thr)
    # Local-move freezing (state-changing acceptance, null moves excluded).
    for w in detect_local_move_freezing(
        replicas, Ts,
        float(thr.get("min_state_changing_move_rate",
                      DEFAULT_DIAG_THRESHOLDS["min_state_changing_move_rate"])),
    ):
        warnings.append(w)

    return {
        "thresholds": {k: thr[k] for k in DEFAULT_DIAG_THRESHOLDS},
        "n_blocks": int(n_blocks),
        "burnin_frac": float(burnin_frac),
        "summary": summary,
        "swap_rates": swap_rates,
        "lane_convergence": lane_conv,
        "walkers": walker_diag,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------

def save_results_csv(results: list[dict], out_prefix: str) -> str:
    path = f"{out_prefix}_results.csv"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    keys = [
        # Existing columns (unchanged order for backward compatibility).
        "T", "E_mean", "E_std", "C_mean", "C_std",
        "Rg_mean", "Rg_std", "Rg_mean_lattice", "Rg_std_lattice",
        "local_acc_rate",
        # New structural columns appended at the end.
        "Rg2_mean", "Rg2_std", "Rg2_mean_lattice", "Rg2_std_lattice",
        "Ree2_mean", "Ree2_std", "Ree2_mean_lattice", "Ree2_std_lattice",
        "m_long_mean", "m_long_std", "Smax_mean", "Smax_std",
        "largest_component_fraction_mean", "largest_component_fraction_std",
        "n_structural_samples",
        # Newest columns appended at the very end (compat: old readers ignore).
        # m_long_*_fixed are explicit aliases of the m_long_* (fixed-scheme)
        # columns above; m_global_scaled_* are new.
        "m_long_fixed_mean", "m_long_fixed_std",
        "m_global_scaled_mean", "m_global_scaled_std",
        "state_changing_acceptance_rate",
    ]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for r in results:
            w.writerow([r.get(k, math.nan) for k in keys])
    print(f"Saved {path}")
    return path


def save_swap_csv(
    swap_props: np.ndarray,
    swap_accs:  np.ndarray,
    Ts: np.ndarray,
    out_prefix: str,
) -> str:
    path = f"{out_prefix}_swap_rates.csv"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pair", "T_lo", "T_hi", "proposals", "acceptances", "rate"])
        for k in range(len(swap_props)):
            prop = int(swap_props[k])
            acc  = int(swap_accs[k])
            rate = acc / prop if prop > 0 else float("nan")
            w.writerow([k, float(Ts[k]), float(Ts[k + 1]), prop, acc, f"{rate:.4f}"])
    print(f"Saved {path}")
    return path


MOVE_ACCEPTANCE_CSV_COLUMNS = [
    # Existing leading columns (kept for backward compatibility), then new ones
    # appended.  metropolis_accepted now counts STATE-CHANGING accepted moves.
    "temperature_index", "temperature", "move_type",
    "proposed", "geometrically_valid", "metropolis_accepted",
    "a_geometry", "a_metropolis", "a_total",
    "state_changing", "a_state_changing",
]


def save_move_acceptance_csv(
    replicas: list[Replica], Ts: np.ndarray, out_prefix: str,
) -> str:
    """Per-lane, per-move-type acceptance breakdown (null moves excluded from
    state-changing acceptance).

    a_geometry        = geometrically_valid / proposed
    a_state_changing  = state_changing / proposed
    a_metropolis      = accepted / state_changing   (accepted == state-changing accepted)
    a_total           = accepted / proposed
    """
    path = f"{out_prefix}_move_acceptance.csv"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(MOVE_ACCEPTANCE_CSV_COLUMNS)
        for i, rep in enumerate(replicas):
            counters = np.asarray(rep.move_counters, dtype=np.int64)
            names = (MOVE_NAMES + [REPTATION_MOVE_NAME])[:counters.shape[0]]
            for mi, mname in enumerate(names):
                prop = int(counters[mi, 0])
                valid = int(counters[mi, 1])
                state_changing = int(counters[mi, 2])
                acc = int(counters[mi, 3])
                a_geom = (valid / prop) if prop > 0 else float("nan")
                a_state = (state_changing / prop) if prop > 0 else float("nan")
                a_met = (acc / state_changing) if state_changing > 0 else float("nan")
                a_tot = (acc / prop) if prop > 0 else float("nan")
                w.writerow([
                    i, float(Ts[i]), mname, prop, valid, acc,
                    f"{a_geom:.6f}", f"{a_met:.6f}", f"{a_tot:.6f}",
                    state_changing, f"{a_state:.6f}",
                ])
    print(f"Saved {path}")
    return path


def detect_local_move_freezing(
    replicas: list[Replica], Ts: np.ndarray,
    min_state_changing_rate: float = 0.01,
) -> list[dict]:
    """Flag lanes where state-changing local moves are nearly frozen.

    Uses STATE-CHANGING accepted moves / proposed (null acceptances excluded).
    A frozen lane is not assumed to be in the collapsed phase; it is only a
    local-move-mixing warning.
    """
    warnings = []
    for i, rep in enumerate(replicas):
        counters = np.asarray(rep.move_counters, dtype=np.int64)
        prop = int(counters[:, 0].sum())
        acc = int(counters[:, 3].sum())   # state-changing accepted
        rate = (acc / prop) if prop > 0 else float("nan")
        if prop > 0 and rate < min_state_changing_rate:
            warnings.append({
                "type": "local_move_freezing",
                "temperature_index": int(i),
                "temperature": float(Ts[i]),
                "state_changing_acceptance_rate": float(rate),
                "threshold": float(min_state_changing_rate),
                "message": (
                    f"lane T={float(Ts[i]):.3g} state-changing move acceptance "
                    f"{rate:.4f} < {min_state_changing_rate} (local move freezing; "
                    f"not necessarily collapsed phase)"
                ),
            })
    return warnings


# Backward-compatible alias.
def detect_move_freezing(replicas, Ts, min_total_acc_rate: float = 0.01):
    return detect_local_move_freezing(replicas, Ts, min_total_acc_rate)


def save_distributions(dist: dict, out_prefix: str) -> str:
    """Save distributions NPZ with canonical keys and fitting-script aliases."""
    path = f"{out_prefix}_distributions.npz"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **dist)
    print(f"Saved {path}")
    return path


# ---------------------------------------------------------------------------
# Saving: diagnostics (separate files; canonical outputs untouched)
# ---------------------------------------------------------------------------

def save_diagnostics_json(diagnostics: dict, out_prefix: str) -> str:
    path = f"{out_prefix}_diagnostics.json"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(_json_safe(diagnostics), fh, indent=2, allow_nan=False)
    print(f"Saved {path}")
    return path


CONVERGENCE_CSV_COLUMNS = [
    "temperature_index", "temperature", "observable", "n_samples", "mean", "std",
    "tau_int", "tau_int_samples", "tau_int_cycles", "sample_cycle_spacing",
    "ess", "drift", "drift_in_std", "block_mean_std",
    "block_mean_range_over_std", "acf_method",
]


def save_convergence_csv(diagnostics: dict, out_prefix: str) -> str:
    path = f"{out_prefix}_convergence.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(CONVERGENCE_CSV_COLUMNS)
        for lane in diagnostics["lane_convergence"]:
            for obs in ("contacts", "rg", "rg2", "ree2", "m_long_fixed",
                        "m_global_scaled", "smax",
                        "largest_component_fraction", "energy"):
                if obs not in lane:
                    continue
                d = lane[obs]
                w.writerow([
                    lane["temperature_index"], lane["temperature"], obs,
                    d["n_samples"], d["mean"], d["std"], d["tau_int"],
                    d.get("tau_int_samples", d["tau_int"]),
                    d.get("tau_int_cycles", d["tau_int"]),
                    d.get("sample_cycle_spacing", 1), d["ess"],
                    d["drift"], d["drift_in_std"], d["block_mean_std"],
                    d["block_mean_range_over_std"], d["acf_method"],
                ])
    print(f"Saved {path}")
    return path


ROUND_TRIPS_CSV_COLUMNS = [
    "walker", "fraction_visited", "n_visited", "first_passage_low_to_high",
    "first_passage_high_to_low", "n_round_trips_low", "n_round_trips_high",
    "n_round_trips", "mean_round_trip_duration",
]


def save_round_trips_csv(diagnostics: dict, out_prefix: str) -> str:
    path = f"{out_prefix}_round_trips.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(ROUND_TRIPS_CSV_COLUMNS)
        for wd in diagnostics["walkers"]:
            w.writerow([
                wd["walker"], wd["fraction_visited"], wd["n_visited"],
                wd["first_passage_low_to_high"], wd["first_passage_high_to_low"],
                wd["n_round_trips_low"], wd["n_round_trips_high"],
                wd["n_round_trips"], wd["mean_round_trip_duration"],
            ])
    print(f"Saved {path}")
    return path


def save_walker_occupancy_csv(diagnostics: dict, out_prefix: str) -> str:
    path = f"{out_prefix}_walker_occupancy.csv"
    nT = int(diagnostics["summary"]["n_temperatures"])
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        header = ["walker", "fraction_visited"] + [
            f"occupancy_T{i}" for i in range(nT)
        ]
        w.writerow(header)
        for wd in diagnostics["walkers"]:
            occ = list(wd["occupancy"])
            occ = occ + [0] * (nT - len(occ))
            w.writerow([wd["walker"], wd["fraction_visited"]]
                       + [int(v) for v in occ[:nT]])
    print(f"Saved {path}")
    return path


def save_diagnostic_trajectories_npz(
    replicas: list,
    walker_temp_index: np.ndarray,
    Ts: np.ndarray,
    burnin_frac: float,
    out_prefix: str,
    rg_scale: float = 1.0,
    configured_structural_stride: int | None = None,
    bin_definitions: dict | None = None,
) -> str:
    """Save compressed post-burn-in C/Rg/E and walker temperature-index traces.

    Arrays are stored as compact NumPy arrays (not Python objects):
        contacts_post  (nT, n_post)
        rg_post        (nT, n_post)   in output units (rg_scale applied)
        energy_post    (nT, n_post)
        rg2_post       (nT, n_post)   in output units (rg_scale**2 applied)
        ree2_post      (nT, n_post)   in output units (rg_scale**2 applied)
        walker_temp_index_post (n_post, n_walkers)

    Structural (coarser-stride) trajectories use a separate length n_struct:
        m_long_post                    (nT, n_struct)   (== m_long_fixed)
        m_global_scaled_post           (nT, n_struct)
        smax_post                      (nT, n_struct)
        largest_component_fraction_post (nT, n_struct)
        structural_sample_cycles       (n_struct,)   originating cycle indices
        structural_burnin_start_index  scalar (sample-index burn-in start)
        structural_burnin_start_cycle  scalar (originating REMD cycle, -1 if none)
        structural_stride              scalar
    When m_r trajectories were retained (--save-m-r-trajectories), the full
    contour-separation vectors are persisted (not merely kept in memory):
        m_r_post                       (nT, n_struct, n_beads)  compact int dtype
        m_r_index_definition           string
        fixed_bin_definitions          JSON string
        scaled_bin_definitions         JSON string

    The existing arrays are preserved; new arrays are added.  Scalar and
    structural arrays are NOT index-aligned because they use different strides.
    """
    path = f"{out_prefix}_diagnostic_trajectories.npz"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n_cycles = max((len(r.C_traj) for r in replicas), default=0)
    s = _post_burnin_slice(n_cycles, burnin_frac)
    C = np.array([np.asarray(r.C_traj[s:], dtype=np.float32) for r in replicas])
    E = np.array([np.asarray(r.E_traj[s:], dtype=np.float32) for r in replicas])
    Rg = np.array(
        [np.asarray(r.Rg_traj[s:], dtype=np.float32) * np.float32(rg_scale)
         for r in replicas]
    )
    rg2f = np.float32(rg_scale) ** 2
    Rg2 = np.array(
        [np.asarray(r.Rg2_traj[s:], dtype=np.float32) * rg2f for r in replicas]
    )
    Ree2 = np.array(
        [np.asarray(r.Ree2_traj[s:], dtype=np.float32) * rg2f for r in replicas]
    )
    # Structural trajectories (own stride / burn-in).
    ns = max((len(r.m_long_traj) for r in replicas), default=0)
    ss = _post_burnin_slice(ns, burnin_frac)
    m_long = np.array([np.asarray(r.m_long_traj[ss:], dtype=np.float32)
                       for r in replicas])
    m_global = np.array([np.asarray(r.m_global_scaled_traj[ss:], dtype=np.float32)
                         for r in replicas])
    smax = np.array([np.asarray(r.Smax_traj[ss:], dtype=np.float32)
                     for r in replicas])
    lcf = np.array([np.asarray(r.largest_component_fraction_traj[ss:],
                               dtype=np.float32) for r in replicas])
    struct_cycles = (
        np.asarray(replicas[0].structural_cycles[ss:], dtype=np.int64)
        if replicas else np.empty(0, dtype=np.int64)
    )
    struct_start_cycle = (
        int(replicas[0].structural_cycles[ss])
        if replicas and ss < len(replicas[0].structural_cycles) else -1
    )
    # Observed spacing is INFERRED from the saved sample cycles; it is -1 when
    # there are fewer than two structural samples (cannot be inferred).  The
    # configured stride is the value the run was launched with and is the
    # authoritative one; never infer the configured stride from observed gaps.
    observed_spacing = (
        int(np.median(np.diff(struct_cycles))) if struct_cycles.size >= 2 else -1
    )
    cfg_stride = (int(configured_structural_stride)
                  if configured_structural_stride is not None else -1)
    wti = np.asarray(walker_temp_index)
    wti_post = wti[s:].astype(np.int16) if wti.ndim == 2 else wti

    payload = dict(
        Ts=np.asarray(Ts, dtype=float),
        burnin_start_cycle=int(s),
        contacts_post=C,
        rg_post=Rg,
        energy_post=E,
        rg2_post=Rg2,
        ree2_post=Ree2,
        m_long_post=m_long,
        m_global_scaled_post=m_global,
        smax_post=smax,
        largest_component_fraction_post=lcf,
        structural_sample_cycles=struct_cycles,
        structural_burnin_start_index=int(ss),
        structural_burnin_start_cycle=int(struct_start_cycle),
        configured_structural_stride=int(cfg_stride),
        observed_structural_cycle_spacing=int(observed_spacing),
        # Compatibility key == the CONFIGURED stride (falls back to observed
        # only when the configured value was not supplied).
        structural_stride=int(cfg_stride if cfg_stride > 0 else observed_spacing),
        walker_temp_index_post=wti_post,
    )

    # Always record the EXACT resolved bin definitions used by this run (not the
    # current module defaults), because the NPZ carries m_long_post and
    # m_global_scaled_post which were binned with these definitions.
    if bin_definitions is not None:
        rec = bin_definitions
        fixed_d = rec.get("fixed", ico.FIXED_BIN_DEFINITIONS)
        scaled_d = rec.get("scaled", ico.SCALED_BIN_DEFINITIONS)
        defs_ver = rec.get("definitions_version", ico.DEFINITIONS_VERSION)
        src = rec.get("bin_definition_source", "unknown")
    else:
        fixed_d, scaled_d = ico.FIXED_BIN_DEFINITIONS, ico.SCALED_BIN_DEFINITIONS
        defs_ver, src = ico.DEFINITIONS_VERSION, "module_default"
    payload["definitions_version"] = str(defs_ver)
    payload["bin_definition_source"] = str(src)
    payload["fixed_bin_definitions"] = json.dumps(fixed_d)
    payload["scaled_bin_definitions"] = json.dumps(scaled_d)
    payload["structural_bin_definitions"] = json.dumps(
        bin_definitions if bin_definitions is not None
        else {"fixed": fixed_d, "scaled": scaled_d})

    # Persist full m_r vectors only if they were retained.
    if replicas and len(replicas[0].m_r_traj) > 0:
        n_beads = int(len(replicas[0].m_r_traj[0]))
        mr_max = 0
        for r in replicas:
            for v in r.m_r_traj[ss:]:
                mr_max = max(mr_max, int(np.asarray(v).max(initial=0)))
        mr_dtype = np.uint8 if mr_max <= 255 else (
            np.uint16 if mr_max <= 65535 else np.int32)
        m_r_post = np.array(
            [np.asarray(r.m_r_traj[ss:], dtype=mr_dtype) for r in replicas]
        )
        payload["m_r_post"] = m_r_post
        payload["m_r_index_definition"] = (
            "m_r_post[lane, sample, r] = number of contacts with contour "
            "separation r (0 <= r < n_beads); even r are zero; sum_r == m"
        )
        payload["n_beads"] = int(n_beads)

    np.savez_compressed(path, **payload)
    print(f"Saved {path}")
    return path


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def _make_colormap(Ts: np.ndarray):
    cm, mcolors, _plt = _import_matplotlib()
    cmap = cm.coolwarm
    norm = mcolors.Normalize(vmin=float(np.nanmin(Ts)), vmax=float(np.nanmax(Ts)))
    sm   = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    return cmap, norm, sm


def plot_observables(results: list[dict], out_prefix: str) -> None:
    _cm, _mcolors, plt = _import_matplotlib()
    Ts      = np.array([r["T"]      for r in results])
    E_means = np.array([r["E_mean"] for r in results])
    E_errs  = np.array([r["E_std"]  for r in results])
    C_means = np.array([r["C_mean"] for r in results])
    C_errs  = np.array([r["C_std"]  for r in results])
    Rg_means = np.array([r["Rg_mean"] for r in results])
    Rg_errs  = np.array([r["Rg_std"]  for r in results])

    for (y, ye, ylabel, title, tag) in [
        (E_means,  E_errs,  "Energy E (mean ± std)",           "E vs T",        "E_vs_T"),
        (C_means,  C_errs,  "Contacts m (mean ± std)",          "Contacts vs T", "contacts_vs_T"),
        (Rg_means, Rg_errs, "Radius of gyration Rg (output units)", "Rg vs T",       "Rg_vs_T"),
    ]:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.errorbar(Ts, y, yerr=ye, marker="o", linestyle="-", capsize=3)
        ax.set_xlabel("Temperature T")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        fig.tight_layout()
        out = f"{out_prefix}_{tag}.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"Saved {out}")


def plot_distributions(dist: dict, out_prefix: str) -> None:
    _cm, _mcolors, plt = _import_matplotlib()
    Ts         = dist["Ts"]
    c_vals     = dist["c_vals"]
    Pc         = dist["Pc"]
    rg_centers = dist["rg_centers"]
    Prg        = dist["Prg"]

    cmap, norm, sm = _make_colormap(Ts)

    fig, (ax_rg, ax_c) = plt.subplots(1, 2, figsize=(14, 5))
    for i, T in enumerate(Ts):
        col = cmap(norm(T))
        if np.any(np.isfinite(Prg[i])):
            ax_rg.plot(rg_centers, Prg[i], color=col, alpha=0.7, linewidth=1.0)
        if np.any(np.isfinite(Pc[i])):
            ax_c.plot(c_vals, Pc[i], color=col, alpha=0.7, linewidth=1.0)
    ax_rg.set_xlabel("Rg (output units)");      ax_rg.set_ylabel("P(Rg)");  ax_rg.set_title("P(Rg) by temperature")
    ax_c.set_xlabel("Contacts"); ax_c.set_ylabel("P(m)");    ax_c.set_title("P(m) by temperature")
    fig.colorbar(sm, ax=ax_rg, label="T")
    fig.colorbar(sm, ax=ax_c,  label="T")
    fig.tight_layout()
    out = f"{out_prefix}_distributions_overlay.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved {out}")

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for i, T in enumerate(Ts):
        if np.any(np.isfinite(Prg[i])):
            ax.plot(rg_centers, Prg[i], color=cmap(norm(T)), alpha=0.7, linewidth=1.0)
    ax.set_xlabel("Rg (output units)"); ax.set_ylabel("P(Rg)"); ax.set_title("P(Rg) colored by T")
    fig.colorbar(sm, ax=ax, label="T")
    fig.tight_layout()
    out = f"{out_prefix}_Prg_vs_T.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved {out}")

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for i, T in enumerate(Ts):
        if np.any(np.isfinite(Pc[i])):
            ax.plot(c_vals, Pc[i], color=cmap(norm(T)), alpha=0.7, linewidth=1.0)
    ax.set_xlabel("Contacts"); ax.set_ylabel("P(m)"); ax.set_title("P(m) colored by T")
    fig.colorbar(sm, ax=ax, label="T")
    fig.tight_layout()
    out = f"{out_prefix}_Pc_vs_T.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# Quick smoke-test
# ---------------------------------------------------------------------------

def run_quick_test() -> None:
    """Smoke-test: serial and 2-worker runs; checks normalisation and outputs."""
    import os
    import tempfile

    # --- hs model via legacy dh/ds (params = [h, s]) ---
    Ts_hs = np.linspace(300, 360, 4)
    hs_params = [378.96, 1.39686]
    Tref_hs = 0.5 * (float(Ts_hs.min()) + float(Ts_hs.max()))
    Tscale_hs = max(float(Ts_hs.max()) - float(Ts_hs.min()), 1.0)

    for n_workers in (1, 2):
        with tempfile.TemporaryDirectory() as tmpdir:
            prefix = os.path.join(tmpdir, f"qt_w{n_workers}")
            reps, sp, sa = run_remd(
                N=20, Ts=Ts_hs, steps_per_swap=50, n_cycles=20,
                model_name="hs", params=hs_params, Tref=Tref_hs, Tscale=Tscale_hs,
                seed=7, n_workers=n_workers, verbose=False,
            )

            save_swap_csv(sp, sa, Ts_hs, prefix)
            assert os.path.exists(f"{prefix}_swap_rates.csv"), "swap rates CSV missing"

            dist = build_distributions(reps, rg_bins=40, burnin_frac=0.5)
            attach_model_metadata(dist, "hs", ["h", "s"], hs_params, Tref_hs, Tscale_hs)

            # Verify model metadata keys
            for key in ("model_name", "param_names", "model_params", "Tref", "Tscale"):
                assert key in dist, f"Missing model metadata key: {key}"
            assert str(dist["model_name"]) == "hs"
            np.testing.assert_array_equal(dist["param_names"], np.array(["h", "s"]))
            np.testing.assert_allclose(dist["model_params"], np.array(hs_params))

            # Verify canonical keys present
            for key in ("Ts", "c_vals", "Pc", "rg_edges", "rg_centers", "Prg"):
                assert key in dist, f"Missing canonical key: {key}"

            # Verify compatibility alias keys present
            for key in ("temps", "ct_centers", "ct_hists", "rg_hists"):
                assert key in dist, f"Missing alias key: {key}"

            # Verify ct_centers == c_vals.astype(float)
            np.testing.assert_array_equal(dist["ct_centers"], dist["c_vals"].astype(float))

            for i, row in enumerate(dist["Pc"]):
                finite = row[np.isfinite(row)]
                if finite.size > 0:
                    s = float(finite.sum())
                    assert abs(s - 1.0) < 1e-6, f"Pc[{i}] not normalised: sum={s}"
            for i, row in enumerate(dist["Prg"]):
                finite = row[np.isfinite(row)]
                if finite.size > 0:
                    s = float(finite.sum())
                    assert abs(s - 1.0) < 1e-6, f"Prg[{i}] not normalised: sum={s}"

            # --- rg_scale != 1.0 mini-check ---
            dist_scaled = build_distributions(
                reps, rg_bins=40, burnin_frac=0.5, rg_scale=0.5
            )
            np.testing.assert_allclose(
                dist_scaled["rg_centers"], 0.5 * dist_scaled["rg_centers_lattice"]
            )
            np.testing.assert_allclose(
                dist_scaled["rg_edges"], 0.5 * dist_scaled["rg_edges_lattice"]
            )
            assert float(dist_scaled["rg_scale"]) == 0.5, "rg_scale metadata mismatch"
            # rg_hists rows still sum to 1 (probability mass unchanged by scaling)
            for i, row in enumerate(dist_scaled["rg_hists"]):
                finite = row[np.isfinite(row)]
                if finite.size > 0:
                    s = float(finite.sum())
                    assert abs(s - 1.0) < 1e-6, f"scaled rg_hists[{i}] not normalised: sum={s}"
            # contact aliases unchanged by rg_scale
            np.testing.assert_array_equal(dist_scaled["c_vals"], dist["c_vals"])
            np.testing.assert_array_equal(
                dist_scaled["ct_centers"], dist_scaled["c_vals"].astype(float)
            )
            for i in range(dist["Pc"].shape[0]):
                a, b = dist["Pc"][i], dist_scaled["Pc"][i]
                fa, fb = np.isfinite(a), np.isfinite(b)
                np.testing.assert_array_equal(fa, fb)
                np.testing.assert_allclose(a[fa], b[fb])

            stats = compute_statistics(reps, burnin_frac=0.5)
            for r in stats:
                assert not math.isnan(r["E_mean"]),  f"NaN E_mean at T={r['T']}"
                assert not math.isnan(r["C_mean"]),  f"NaN C_mean at T={r['T']}"
                assert not math.isnan(r["Rg_mean"]), f"NaN Rg_mean at T={r['T']}"

            # compute_statistics rg_scale consistency
            stats_scaled = compute_statistics(reps, burnin_frac=0.5, rg_scale=0.5)
            for r in stats_scaled:
                if not math.isnan(r["Rg_mean_lattice"]):
                    np.testing.assert_allclose(r["Rg_mean"], 0.5 * r["Rg_mean_lattice"])
                    np.testing.assert_allclose(r["Rg_std"], 0.5 * r["Rg_std_lattice"])

        # Sanity check: attempt_end_move accepts at least occasionally
        chain5 = [(0,0,0),(1,0,0),(2,0,0),(3,0,0),(4,0,0)]
        occ5 = set(chain5)
        n_accepted = sum(attempt_end_move(chain5, occ5)[0] for _ in range(200))
        assert n_accepted > 0, "attempt_end_move never accepted in 200 trials (bug?)"

        print(f"  quick-test n_workers={n_workers}: PASSED")

    # --- tiny serial REMD run for every supported model ---
    def _check_model_run(model_name, model_params, Ts, Tref, Tscale, seed):
        param_names = MODEL_REGISTRY[model_name]["param_names"]

        # b(T) and the swap criterion must stay finite across the ladder.
        for T in Ts:
            assert math.isfinite(
                reduced_bias(model_name, model_params, float(T), Tref, Tscale)
            ), f"[{model_name}] non-finite reduced_bias at T={T}"
        for (Ti, Tj) in zip(Ts[:-1], Ts[1:]):
            la = swap_log_accept(
                3.0, 7.0, float(Ti), float(Tj),
                model_name, model_params, Tref, Tscale,
            )
            assert math.isfinite(la), f"[{model_name}] non-finite swap_log_accept"

        reps, _sp, _sa = run_remd(
            N=20, Ts=Ts, steps_per_swap=30, n_cycles=15,
            model_name=model_name, params=model_params, Tref=Tref, Tscale=Tscale,
            seed=seed, n_workers=1, verbose=False,
        )

        # Every recorded trajectory value must be finite.
        for rep in reps:
            assert all(math.isfinite(e) for e in rep.E_traj), f"[{model_name}] non-finite E"
            assert all(math.isfinite(c) for c in rep.C_traj), f"[{model_name}] non-finite C"
            assert all(math.isfinite(r) for r in rep.Rg_traj), f"[{model_name}] non-finite Rg"

        dist = build_distributions(reps, rg_bins=40, burnin_frac=0.5)
        attach_model_metadata(dist, model_name, param_names, model_params, Tref, Tscale)

        for key in ("model_name", "param_names", "model_params", "Tref", "Tscale"):
            assert key in dist, f"[{model_name}] missing metadata key: {key}"
        assert str(dist["model_name"]) == model_name
        np.testing.assert_array_equal(dist["param_names"], np.array(param_names))
        np.testing.assert_allclose(dist["model_params"], np.array(model_params, dtype=float))
        assert float(dist["Tref"]) == float(Tref)
        assert float(dist["Tscale"]) == float(Tscale)

        for i, row in enumerate(dist["Pc"]):
            finite = row[np.isfinite(row)]
            if finite.size > 0:
                assert abs(float(finite.sum()) - 1.0) < 1e-6, f"[{model_name}] Pc[{i}] not normalised"
        for i, row in enumerate(dist["Prg"]):
            finite = row[np.isfinite(row)]
            if finite.size > 0:
                assert abs(float(finite.sum()) - 1.0) < 1e-6, f"[{model_name}] Prg[{i}] not normalised"
        print(f"  quick-test model={model_name}: PASSED")

    model_cases = [
        {"model": "hs",            "params": [300.0, 1.0],            "Tref": 300.0, "Tscale": 80.0},
        {"model": "tc_scale",      "params": [1.0, 300.0],           "Tref": 300.0, "Tscale": 80.0},
        {"model": "hs_quadratic",  "params": [300.0, 1.0, 0.1],      "Tref": 300.0, "Tscale": 80.0},
        {"model": "poly2",         "params": [0.0, -0.5, 0.05],      "Tref": 300.0, "Tscale": 80.0},
        {"model": "poly3",         "params": [0.0, -0.5, 0.05, 0.01], "Tref": 300.0, "Tscale": 80.0},
        {"model": "heat_capacity", "params": [300.0, 1.0, 0.1],      "Tref": 300.0, "Tscale": 80.0},
    ]
    Ts_models = np.linspace(260.0, 340.0, 4)
    for k, case in enumerate(model_cases):
        _check_model_run(
            case["model"], case["params"], Ts_models,
            case["Tref"], case["Tscale"], seed=11 + k,
        )

    # -----------------------------------------------------------------------
    # fit_summary.json loading and resolve_model_params precedence tests
    # -----------------------------------------------------------------------
    def _make_args(**overrides):
        """Build a CLI-like namespace with the same defaults resolve uses."""
        defaults = dict(
            model=None, params=None, fit_params_csv=None, fit_summary_json=None,
            dh=312.109, ds=1.23278, Tref=None, Tscale=None, T0=None,
        )
        defaults.update(overrides)
        return argparse.Namespace(**defaults)

    def _write_summary(dirpath, obj, name="fit_summary.json"):
        path = os.path.join(dirpath, name)
        with open(path, "w") as fh:
            json.dump(obj, fh)
        return path

    Ts_resolve = np.linspace(220.0, 320.0, 8)

    # Test 1: poly2 summary loading
    with tempfile.TemporaryDirectory() as tmp:
        p = _write_summary(tmp, {
            "model": "poly2",
            "param_names": ["a0", "a1", "a2"],
            "params": {"a0": 0.1, "a1": -0.5, "a2": 0.03},
            "Tref": 300.0,
            "Tscale": 80.0,
        })
        (model_name, params, param_names, Tref, Tscale,
         src, summ) = resolve_model_params(_make_args(fit_summary_json=p), Ts_resolve)
        assert model_name == "poly2", model_name
        assert param_names == ["a0", "a1", "a2"], param_names
        np.testing.assert_allclose(params, [0.1, -0.5, 0.03])
        assert Tref == 300.0 and Tscale == 80.0, (Tref, Tscale)
        assert src == "fit_summary_json", src
        assert summ == p, summ
    print("  quick-test fit_summary poly2 loading: PASSED")

    # Test 2: heat_capacity summary loading (Tref -> T0, and future T0 override)
    with tempfile.TemporaryDirectory() as tmp:
        p = _write_summary(tmp, {
            "model": "heat_capacity",
            "params": {"dh0": 500.0, "ds0": 1.5, "dCp": 0.2},
            "Tref": 300.0,
            "Tscale": 80.0,
        })
        _, _, _, Tref, _, _, _ = resolve_model_params(
            _make_args(fit_summary_json=p), Ts_resolve
        )
        assert Tref == 300.0, Tref

        p2 = _write_summary(tmp, {
            "model": "heat_capacity",
            "params": {"dh0": 500.0, "ds0": 1.5, "dCp": 0.2},
            "Tref": 300.0,
            "T0": 305.0,
            "Tscale": 80.0,
        }, name="fit_summary_t0.json")
        _, _, _, Tref2, _, _, _ = resolve_model_params(
            _make_args(fit_summary_json=p2), Ts_resolve
        )
        assert Tref2 == 305.0, Tref2
    print("  quick-test fit_summary heat_capacity T0: PASSED")

    # Test 3: parameter ordering independent of JSON insertion order
    with tempfile.TemporaryDirectory() as tmp:
        p = _write_summary(tmp, {
            "model": "poly3",
            "params": {"a2": 2.0, "a0": 0.0, "a3": 3.0, "a1": 1.0},
            "Tref": 300.0,
            "Tscale": 80.0,
        })
        _, params, param_names, _, _, _, _ = resolve_model_params(
            _make_args(fit_summary_json=p), Ts_resolve
        )
        assert param_names == ["a0", "a1", "a2", "a3"], param_names
        np.testing.assert_allclose(params, [0.0, 1.0, 2.0, 3.0])
    print("  quick-test fit_summary param ordering: PASSED")

    # Test 4: model mismatch between --model and summary
    with tempfile.TemporaryDirectory() as tmp:
        p = _write_summary(tmp, {
            "model": "poly2",
            "params": {"a0": 0.1, "a1": -0.5, "a2": 0.03},
            "Tref": 300.0, "Tscale": 80.0,
        })
        try:
            resolve_model_params(
                _make_args(fit_summary_json=p, model="poly3"), Ts_resolve
            )
            raise AssertionError("expected model mismatch error")
        except ValueError as e:
            assert "conflicts with model" in str(e), str(e)
    print("  quick-test fit_summary model mismatch: PASSED")

    # Test 5: conflicting Tref
    with tempfile.TemporaryDirectory() as tmp:
        p = _write_summary(tmp, {
            "model": "poly2",
            "params": {"a0": 0.1, "a1": -0.5, "a2": 0.03},
            "Tref": 300.0, "Tscale": 80.0,
        })
        try:
            resolve_model_params(
                _make_args(fit_summary_json=p, Tref=310.0), Ts_resolve
            )
            raise AssertionError("expected Tref conflict error")
        except ValueError as e:
            assert "Tref" in str(e), str(e)
        # Agreeing Tref within tolerance is accepted.
        _, _, _, Tref, _, _, _ = resolve_model_params(
            _make_args(fit_summary_json=p, Tref=300.0), Ts_resolve
        )
        assert Tref == 300.0
    print("  quick-test fit_summary Tref conflict: PASSED")

    # Test 6: ambiguous sources
    with tempfile.TemporaryDirectory() as tmp:
        p = _write_summary(tmp, {
            "model": "poly2",
            "params": {"a0": 0.1, "a1": -0.5, "a2": 0.03},
            "Tref": 300.0, "Tscale": 80.0,
        })
        for extra in (dict(params="0,0,0"), dict(fit_params_csv="x.csv")):
            try:
                resolve_model_params(
                    _make_args(fit_summary_json=p, **extra), Ts_resolve
                )
                raise AssertionError("expected ambiguous-source error")
            except ValueError as e:
                assert "only one model parameter source" in str(e), str(e)
    print("  quick-test ambiguous sources: PASSED")

    # Test 7: missing parameter (poly3 summary missing a3)
    with tempfile.TemporaryDirectory() as tmp:
        p = _write_summary(tmp, {
            "model": "poly3",
            "params": {"a0": 0.0, "a1": 1.0, "a2": 2.0},
            "Tref": 300.0, "Tscale": 80.0,
        })
        try:
            resolve_model_params(_make_args(fit_summary_json=p), Ts_resolve)
            raise AssertionError("expected missing-parameter error")
        except ValueError as e:
            assert "missing parameter" in str(e).lower(), str(e)
    print("  quick-test missing parameter: PASSED")

    # Test 8: old hs fallback (no summary, no csv, no params, no model)
    (model_name, params, param_names, Tref, Tscale,
     src, summ) = resolve_model_params(_make_args(), Ts_resolve)
    assert model_name == "hs", model_name
    np.testing.assert_allclose(params, [312.109, 1.23278])
    assert src == "legacy_dh_ds", src
    assert summ is None
    print("  quick-test legacy hs fallback: PASSED")

    # Companion-summary discovery for --fit-params-csv
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = os.path.join(tmp, "fit_params.csv")
        with open(csv_path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["parameter", "value"])
            for n, v in zip(["a0", "a1", "a2"], [0.1, -0.5, 0.03]):
                w.writerow([n, v])
        _write_summary(tmp, {
            "model": "poly2",
            "params": {"a0": 0.1, "a1": -0.5, "a2": 0.03},
            "Tref": 300.0, "Tscale": 80.0,
        })
        (model_name, params, _, Tref, Tscale,
         src, summ) = resolve_model_params(
            _make_args(fit_params_csv=csv_path, model="poly2"), Ts_resolve
        )
        assert src == "fit_params_csv_with_summary", src
        assert Tref == 300.0 and Tscale == 80.0, (Tref, Tscale)
        assert summ is not None
    print("  quick-test companion summary discovery: PASSED")

    # Test 9: small REMD run loaded from a summary file
    with tempfile.TemporaryDirectory() as tmp:
        p = _write_summary(tmp, {
            "model": "poly2",
            "param_names": ["a0", "a1", "a2"],
            "params": {"a0": 0.0, "a1": -0.5, "a2": 0.0},
            "Tref": 300.0,
            "Tscale": 80.0,
        })
        Ts_run = np.linspace(260, 340, 4)
        (model_name, params, param_names, Tref, Tscale,
         src, summ) = resolve_model_params(
            _make_args(fit_summary_json=p), Ts_run
        )
        reps, _sp, _sa = run_remd(
            N=20, Ts=Ts_run, steps_per_swap=50, n_cycles=20,
            model_name=model_name, params=params, Tref=Tref, Tscale=Tscale,
            seed=5, n_workers=1, verbose=False,
        )
        dist = build_distributions(reps, rg_bins=20, burnin_frac=0.5)
        attach_model_metadata(
            dist, model_name, param_names, params, Tref, Tscale,
            parameter_source=src, fit_summary_json=summ,
        )
        for i, row in enumerate(dist["Pc"]):
            finite = row[np.isfinite(row)]
            if finite.size > 0:
                assert abs(float(finite.sum()) - 1.0) < 1e-6, f"Pc[{i}] not normalised"
        for i, row in enumerate(dist["Prg"]):
            finite = row[np.isfinite(row)]
            if finite.size > 0:
                assert abs(float(finite.sum()) - 1.0) < 1e-6, f"Prg[{i}] not normalised"
        assert str(dist["model_name"]) == "poly2"
        np.testing.assert_array_equal(dist["param_names"], np.array(["a0", "a1", "a2"]))
        np.testing.assert_allclose(dist["model_params"], np.array([0.0, -0.5, 0.0]))
        assert float(dist["Tref"]) == 300.0
        assert float(dist["Tscale"]) == 80.0
        assert str(dist["parameter_source"]) == "fit_summary_json"
        assert str(dist["fit_summary_json"]) == p
    print("  quick-test REMD-from-summary: PASSED")

    # -----------------------------------------------------------------------
    # Part J: CSV companion-summary tests
    # -----------------------------------------------------------------------
    def _write_csv(dirpath, rows, name="fit_params.csv"):
        path = os.path.join(dirpath, name)
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["parameter", "value"])
            for n, v in rows:
                w.writerow([n, v])
        return path

    poly2_summary = {
        "model": "poly2",
        "params": {"a0": 0.1, "a1": -0.5, "a2": 0.03},
        "Tref": 300.0, "Tscale": 80.0,
    }
    poly2_rows = [("a0", 0.1), ("a1", -0.5), ("a2", 0.03)]

    # J1: infer poly2 from companion summary, no --model supplied
    with tempfile.TemporaryDirectory() as tmp:
        csvp = _write_csv(tmp, poly2_rows)
        _write_summary(tmp, poly2_summary)
        (model_name, params, _, Tref, Tscale, src, summ) = resolve_model_params(
            _make_args(fit_params_csv=csvp), Ts_resolve
        )
        assert model_name == "poly2", model_name
        assert src == "fit_params_csv_with_summary", src
        assert Tref == 300.0 and Tscale == 80.0, (Tref, Tscale)
        assert summ is not None
    print("  quick-test CSV infer poly2 from summary: PASSED")

    # J2: explicit matching model succeeds
    with tempfile.TemporaryDirectory() as tmp:
        csvp = _write_csv(tmp, poly2_rows)
        _write_summary(tmp, poly2_summary)
        (model_name, _, _, _, _, src, _) = resolve_model_params(
            _make_args(fit_params_csv=csvp, model="poly2"), Ts_resolve
        )
        assert model_name == "poly2" and src == "fit_params_csv_with_summary"
    print("  quick-test CSV explicit matching model: PASSED")

    # J3: explicit conflicting model raises
    with tempfile.TemporaryDirectory() as tmp:
        csvp = _write_csv(tmp, poly2_rows)
        _write_summary(tmp, poly2_summary)
        try:
            resolve_model_params(
                _make_args(fit_params_csv=csvp, model="poly3"), Ts_resolve
            )
            raise AssertionError("expected model conflict error")
        except ValueError as e:
            assert "conflicts with model" in str(e), str(e)
    print("  quick-test CSV conflicting model: PASSED")

    # J4: CSV/summary parameter mismatch raises
    with tempfile.TemporaryDirectory() as tmp:
        csvp = _write_csv(tmp, [("a0", 0.1), ("a1", -0.4), ("a2", 0.03)])
        _write_summary(tmp, poly2_summary)
        try:
            resolve_model_params(_make_args(fit_params_csv=csvp), Ts_resolve)
            raise AssertionError("expected CSV/summary param mismatch error")
        except ValueError as e:
            assert "do not match" in str(e), str(e)
    print("  quick-test CSV/summary param mismatch: PASSED")

    # J5: CLI Tref conflict raises
    with tempfile.TemporaryDirectory() as tmp:
        csvp = _write_csv(tmp, poly2_rows)
        _write_summary(tmp, poly2_summary)
        try:
            resolve_model_params(
                _make_args(fit_params_csv=csvp, Tref=310.0), Ts_resolve
            )
            raise AssertionError("expected Tref conflict error")
        except ValueError as e:
            assert "Tref" in str(e), str(e)
    print("  quick-test CSV CLI Tref conflict: PASSED")

    # J6: CLI Tscale conflict raises
    with tempfile.TemporaryDirectory() as tmp:
        csvp = _write_csv(tmp, poly2_rows)
        _write_summary(tmp, poly2_summary)
        try:
            resolve_model_params(
                _make_args(fit_params_csv=csvp, Tscale=100.0), Ts_resolve
            )
            raise AssertionError("expected Tscale conflict error")
        except ValueError as e:
            assert "Tscale" in str(e), str(e)
    print("  quick-test CSV CLI Tscale conflict: PASSED")

    # J7: heat_capacity T0 conflict raises
    with tempfile.TemporaryDirectory() as tmp:
        csvp = _write_csv(tmp, [("dh0", 500.0), ("ds0", 1.5), ("dCp", 0.2)])
        _write_summary(tmp, {
            "model": "heat_capacity",
            "params": {"dh0": 500.0, "ds0": 1.5, "dCp": 0.2},
            "Tref": 300.0, "Tscale": 80.0,
        })
        try:
            resolve_model_params(
                _make_args(fit_params_csv=csvp, T0=310.0), Ts_resolve
            )
            raise AssertionError("expected T0 conflict error")
        except ValueError as e:
            assert "T0" in str(e), str(e)
    print("  quick-test CSV heat_capacity T0 conflict: PASSED")

    # J8: no companion summary -> CSV-only path still works
    with tempfile.TemporaryDirectory() as tmp:
        csvp = _write_csv(tmp, poly2_rows)
        (model_name, _, _, Tref, Tscale, src, summ) = resolve_model_params(
            _make_args(fit_params_csv=csvp, model="poly2", Tref=300.0, Tscale=80.0),
            Ts_resolve,
        )
        assert model_name == "poly2"
        assert src == "fit_params_csv", src
        assert summ is None
        assert Tref == 300.0 and Tscale == 80.0
    print("  quick-test CSV-only (no companion): PASSED")

    # -----------------------------------------------------------------------
    # Part K: validation regression tests
    # -----------------------------------------------------------------------
    def _expect_value_error(thunk, needle, label):
        try:
            thunk()
            raise AssertionError(f"{label}: expected ValueError")
        except ValueError as e:
            assert needle in str(e), f"{label}: {e}"

    _expect_value_error(
        lambda: resolve_model_params(
            _make_args(model="poly2", params="0.1,nan,0.3"), Ts_resolve
        ),
        "finite float", "params nan",
    )
    _expect_value_error(
        lambda: resolve_model_params(
            _make_args(model="poly2", params="0.1,inf,0.3"), Ts_resolve
        ),
        "finite float", "params inf",
    )
    _expect_value_error(
        lambda: resolve_model_params(
            _make_args(model="poly2", params="0,-0.5,0.05", Tscale=0.0), Ts_resolve
        ),
        "Tscale", "Tscale=0",
    )
    _expect_value_error(
        lambda: resolve_model_params(
            _make_args(model="poly2", params="0,-0.5,0.05", Tscale=-1.0), Ts_resolve
        ),
        "Tscale", "Tscale=-1",
    )
    _expect_value_error(
        lambda: resolve_model_params(
            _make_args(model="poly2", params="0,-0.5,0.05", Tscale=float("nan")),
            Ts_resolve,
        ),
        "Tscale", "Tscale=nan",
    )
    _expect_value_error(
        lambda: resolve_model_params(
            _make_args(model="heat_capacity", params="500,1.5,0.2", T0=0.0),
            Ts_resolve,
        ),
        "T0", "heat_capacity T0=0",
    )
    _expect_value_error(
        lambda: resolve_model_params(
            _make_args(model="heat_capacity", params="500,1.5,0.2", T0=-5.0),
            Ts_resolve,
        ),
        "T0", "heat_capacity T0<0",
    )
    _expect_value_error(
        lambda: resolve_model_params(
            _make_args(model="poly2", params="0,-0.5,0.05", T0=300.0), Ts_resolve
        ),
        "--T0 is only valid", "T0 for poly2",
    )

    with tempfile.TemporaryDirectory() as tmp:
        dupcsv = _write_csv(
            tmp, [("a0", 0.1), ("a1", -0.5), ("a1", -0.6), ("a2", 0.03)],
            name="dup.csv",
        )
        _expect_value_error(
            lambda: load_fit_params_csv(dupcsv, "poly2"),
            "Duplicate", "duplicate CSV param",
        )
        nfcsv = _write_csv(
            tmp, [("a0", 0.1), ("a1", "nan"), ("a2", 0.03)], name="nf.csv",
        )
        _expect_value_error(
            lambda: load_fit_params_csv(nfcsv, "poly2"),
            "finite", "nonfinite CSV value",
        )
    print("  quick-test validation regressions: PASSED")

    # -----------------------------------------------------------------------
    # Part 3 regressions: temperature loading, ladder validation, api-version
    # -----------------------------------------------------------------------
    # Exact temperature loading from 'temps'
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "from_temps.npz")
        np.savez(p, temps=np.array([260.0, 280.0, 300.0, 320.0]))
        Ts_loaded = load_temperatures_from_npz(p)
        np.testing.assert_allclose(Ts_loaded, [260.0, 280.0, 300.0, 320.0])
        # Exact temperature loading from 'Ts' (fallback key)
        p2 = os.path.join(tmp, "from_Ts.npz")
        np.savez(p2, Ts=np.array([250.0, 275.0, 305.0]))
        np.testing.assert_allclose(load_temperatures_from_npz(p2), [250.0, 275.0, 305.0])
        # Missing both keys -> error
        p3 = os.path.join(tmp, "no_temps.npz")
        np.savez(p3, foo=np.array([1.0, 2.0]))
        _expect_value_error(
            lambda: load_temperatures_from_npz(p3), "neither", "missing temps key"
        )
    print("  quick-test temps-from-npz (temps/Ts): PASSED")

    # Ladder validation: reject non-increasing, duplicates, too-short, nonpositive
    _expect_value_error(
        lambda: validate_temperature_ladder(np.array([300.0, 280.0, 320.0])),
        "increasing", "non-increasing ladder",
    )
    _expect_value_error(
        lambda: validate_temperature_ladder(np.array([300.0, 300.0])),
        "increasing", "duplicate ladder",
    )
    _expect_value_error(
        lambda: validate_temperature_ladder(np.array([300.0])),
        "at least two", "too-short ladder",
    )
    _expect_value_error(
        lambda: validate_temperature_ladder(np.array([-1.0, 300.0])),
        "positive", "nonpositive ladder",
    )
    np.testing.assert_allclose(
        validate_temperature_ladder(np.array([260.0, 280.0, 300.0])),
        [260.0, 280.0, 300.0],
    )
    print("  quick-test temperature-ladder validation: PASSED")

    # Summary model_api_version handling: absent OK, future version rejected
    with tempfile.TemporaryDirectory() as tmp:
        base = {
            "model": "poly2",
            "params": {"a0": 0.1, "a1": -0.5, "a2": 0.03},
            "Tref": 300.0, "Tscale": 80.0,
        }
        p_nover = _write_summary(tmp, base, name="no_ver.json")
        assert load_fit_summary_json(p_nover)["model_name"] == "poly2"
        p_curr = _write_summary(
            tmp, {**base, "model_api_version": MODEL_API_VERSION}, name="cur.json"
        )
        assert load_fit_summary_json(p_curr)["model_name"] == "poly2"
        p_future = _write_summary(
            tmp, {**base, "model_api_version": MODEL_API_VERSION + 1}, name="fut.json"
        )
        _expect_value_error(
            lambda: load_fit_summary_json(p_future), "newer", "future api version"
        )
    print("  quick-test summary api-version handling: PASSED")

    run_bending_quick_test()
    run_contact_quadratic_quick_test()
    run_saturating_cooperative_quick_test()
    run_diagnostics_quick_test()
    run_structural_quick_test()

    print("quick-test complete.")


def run_bending_quick_test() -> None:
    """Tests for the optional fixed reduced bending penalty kappa_bend*n_bend.

    Covers: the full reduced potential, the Metropolis helper, kappa=0
    reproducibility and RNG neutrality, cached-vs-recount bend bookkeeping,
    exact cancellation of the bending term from replica exchange, fit-summary
    metadata loading/validation, serial/multiprocessing equivalence, and the
    physical expectation that a positive penalty straightens the chain.
    """
    import os
    import tempfile

    model = "hs"
    params = [378.96, 1.39686]
    Tref, Tscale = 330.0, 60.0

    # -- Test 1: full reduced potential includes kappa_bend * n_bend -----------
    u_contact = reduced_potential(5, 300.0, model, params, Tref, Tscale)
    u_full = reduced_potential_bending(
        5, 300.0, model, params, Tref, Tscale, kappa_bend=0.4, n_bend=3)
    assert abs(u_full - (u_contact + 0.4 * 3)) < 1e-12, (u_full, u_contact)
    # kappa_bend = 0 collapses exactly onto the contact-only reduced potential.
    assert reduced_potential_bending(
        5, 300.0, model, params, Tref, Tscale, kappa_bend=0.0, n_bend=3
    ) == u_contact
    print("  quick-test bending reduced-potential: PASSED")

    # -- Test 2: Metropolis helper for favorable/neutral/unfavorable bends -----
    kappa = 0.5
    # Favorable: two fewer bends (du < 0) -> always accepted, no random draw.
    random.seed(1); st = random.getstate()
    assert _metropolis_accept(kappa * (-2)) is True
    assert random.getstate() == st, "favorable move must not draw a random number"
    # Neutral: no bend change (du == 0) -> always accepted, no random draw.
    assert _metropolis_accept(kappa * 0) is True
    assert random.getstate() == st, "neutral move must not draw a random number"
    # Unfavorable: three extra bends (du = 1.5 > 0) -> probabilistic accept.
    random.seed(1)
    acc = sum(_metropolis_accept(kappa * 3) for _ in range(4000))
    assert 500 < acc < 1400, acc            # exp(-1.5) ~ 0.223 -> ~892
    print("  quick-test bending Metropolis helper: PASSED")

    Ts = np.linspace(300.0, 360.0, 4)
    run_kw = dict(
        N=18, Ts=Ts, steps_per_swap=40, n_cycles=16,
        model_name=model, params=params, Tref=Tref, Tscale=Tscale,
        verbose=False,
    )

    # -- Test 3: kappa_bend = 0 is bit-for-bit reproducible for a fixed seed ---
    repsA, spA, saA = run_remd(seed=2024, n_workers=1, kappa_bend=0.0, **run_kw)
    repsB, spB, saB = run_remd(seed=2024, n_workers=1, kappa_bend=0.0, **run_kw)
    for a, b in zip(repsA, repsB):
        assert a.C_traj == b.C_traj, "kappa=0 contact trajectory not reproducible"
        assert a.E_traj == b.E_traj
        assert a.Rg_traj == b.Rg_traj
        assert a.n_bend_traj == b.n_bend_traj
    np.testing.assert_array_equal(spA, spB)
    np.testing.assert_array_equal(saA, saB)
    print("  quick-test bending kappa=0 reproducibility: PASSED")

    # -- Test 4: the bending machinery draws no random number when kappa = 0 ---
    # _metropolis_accept draws exactly one number iff du > 0, none otherwise, so
    # with kappa_bend = 0 (du == contact-only du) the RNG stream is identical to
    # the original contact-only sampler.
    random.seed(0); st0 = random.getstate()
    _metropolis_accept(0.0);  assert random.getstate() == st0
    _metropolis_accept(-2.0); assert random.getstate() == st0
    _metropolis_accept(1.0);  assert random.getstate() != st0
    random.seed(0); _metropolis_accept(1.0); one = random.getstate()
    random.seed(0); random.random()
    assert random.getstate() == one, "du>0 must draw exactly one random number"
    # delta_bends itself consumes no randomness.
    straight = [(i, 0, 0) for i in range(6)]
    kinked = straight[:3] + [(2, 1, 0)] + [(3, 1, 0), (4, 1, 0)]
    random.seed(0); st_db = random.getstate()
    _ = delta_bends(straight, kinked, (3,))
    assert random.getstate() == st_db, "delta_bends must not draw random numbers"
    print("  quick-test bending kappa=0 RNG neutrality: PASSED")

    # -- Test 5: cached bend count == full recount (also under debug mode) -----
    global _DEBUG_CONTACTS
    saved_debug = _DEBUG_CONTACTS
    try:
        _DEBUG_CONTACTS = True   # exercises the in-loop count_bends cross-check
        reps_dbg, _, _ = run_remd(seed=99, n_workers=1, kappa_bend=0.6, **run_kw)
    finally:
        _DEBUG_CONTACTS = saved_debug
    for rep in reps_dbg:
        assert rep.state.n_bend == count_bends(rep.state.chain), (
            "cached n_bend disagrees with full recount")
        assert 0 <= rep.state.n_bend <= run_kw["N"] - 2
    print("  quick-test bending cached-count vs recount: PASSED")

    # -- Test 6: the fixed bending term cancels exactly from replica exchange ---
    # swap_log_accept is contact-only; adding kappa*n_bend to the full reduced
    # potential of each participating configuration leaves the swap criterion
    # unchanged for ANY kappa and ANY (different) bend counts.
    for kap in (0.0, 0.3, 2.5):
        for (m_i, m_j, n_i, n_j) in ((4, 9, 2, 11), (7, 7, 0, 5), (1, 12, 8, 3)):
            Ti, Tj = 305.0, 345.0
            u_ii = reduced_potential_bending(m_i, Ti, model, params, Tref, Tscale, kap, n_i)
            u_jj = reduced_potential_bending(m_j, Tj, model, params, Tref, Tscale, kap, n_j)
            u_ji = reduced_potential_bending(m_j, Ti, model, params, Tref, Tscale, kap, n_j)
            u_ij = reduced_potential_bending(m_i, Tj, model, params, Tref, Tscale, kap, n_i)
            log_acc_full = u_ii + u_jj - u_ji - u_ij
            log_acc_contact = swap_log_accept(
                m_i, m_j, Ti, Tj, model, params, Tref, Tscale)
            assert abs(log_acc_full - log_acc_contact) < 1e-9, (
                kap, m_i, m_j, n_i, n_j, log_acc_full, log_acc_contact)
    print("  quick-test bending cancels from exchange: PASSED")

    # -- Test 7: fit-summary kappa_bend metadata + resolution rules ------------
    def _write_summary(dirpath, obj, name="fit_summary.json"):
        path = os.path.join(dirpath, name)
        with open(path, "w") as fh:
            json.dump(obj, fh)
        return path

    def _expect_value_error(thunk, needle):
        try:
            thunk()
        except ValueError as exc:
            assert needle in str(exc), (needle, str(exc))
            return
        raise AssertionError(f"expected ValueError containing {needle!r}")

    base_summary = {
        "model": "hs", "params": {"h": 400.0, "s": 1.5},
        "Tref": 320.0, "Tscale": 80.0,
    }
    with tempfile.TemporaryDirectory() as tmp:
        p_k = _write_summary(tmp, {**base_summary, "kappa_bend": 0.3})
        assert load_fit_summary_json(p_k)["kappa_bend"] == 0.3
        p_legacy = _write_summary(tmp, dict(base_summary), name="legacy.json")
        assert load_fit_summary_json(p_legacy)["kappa_bend"] is None
        p_neg = _write_summary(tmp, {**base_summary, "kappa_bend": -1.0}, name="neg.json")
        _expect_value_error(lambda: load_fit_summary_json(p_neg), "kappa_bend must be >= 0")
        p_nan = _write_summary(
            tmp, {**base_summary, "kappa_bend": float("inf")}, name="nan.json")
        _expect_value_error(lambda: load_fit_summary_json(p_nan), "kappa_bend must be finite")
    # resolve_kappa_bend rule table:
    assert resolve_kappa_bend(None, 0.3, True) == 0.3        # rule 1: summary value
    assert resolve_kappa_bend(None, None, True) == 0.0       # rule 2: legacy -> 0
    assert resolve_kappa_bend(0.3, 0.3, True) == 0.3         # rule 3: matching CLI ok
    _expect_value_error(lambda: resolve_kappa_bend(0.5, 0.3, True), "does not match")
    _expect_value_error(lambda: resolve_kappa_bend(0.5, None, True), "does not match")  # legacy=0
    assert resolve_kappa_bend(0.6, None, False) == 0.6       # rule 4: CLI, no summary
    assert resolve_kappa_bend(None, None, False) == 0.0      # rule 4: default 0
    _expect_value_error(lambda: resolve_kappa_bend(-0.1, None, False), "must be >= 0")
    _expect_value_error(
        lambda: resolve_kappa_bend(float("nan"), None, False), "must be finite")
    print("  quick-test bending fit-summary metadata: PASSED")

    # -- Test 8: multiprocessing stays deterministic with bending enabled ------
    # The parallel path seeds each lane/cycle deterministically, so runs with
    # different worker counts are bit-identical; kappa_bend is threaded to every
    # worker, so enabling bending does not break this.  The serial and parallel
    # paths use distinct, each-reproducible RNG schemes that predate this patch
    # (serial draws one continuous stream; workers reseed per lane/cycle), so the
    # two modes are NOT mutually identical -- unchanged existing behaviour.  What
    # this test guarantees is that bending preserves determinism within each mode.
    reps_w2, sp2, sa2 = run_remd(seed=555, n_workers=2, kappa_bend=0.5, **run_kw)
    reps_w3, sp3, sa3 = run_remd(seed=555, n_workers=3, kappa_bend=0.5, **run_kw)
    for a, b in zip(reps_w2, reps_w3):
        assert a.C_traj == b.C_traj, "worker-count changed the contact trajectory"
        assert a.Rg_traj == b.Rg_traj
        assert a.n_bend_traj == b.n_bend_traj
        assert a.state.n_bend == b.state.n_bend
    np.testing.assert_array_equal(sp2, sp3)
    np.testing.assert_array_equal(sa2, sa3)
    # Serial is itself reproducible run-to-run for a fixed seed.
    reps_s1, _, _ = run_remd(seed=555, n_workers=1, kappa_bend=0.5, **run_kw)
    reps_s2, _, _ = run_remd(seed=555, n_workers=1, kappa_bend=0.5, **run_kw)
    for a, b in zip(reps_s1, reps_s2):
        assert a.C_traj == b.C_traj and a.n_bend_traj == b.n_bend_traj
    print("  quick-test bending multiprocessing determinism: PASSED")

    # -- Test 9: a positive penalty yields fewer bends on average -------------
    long_kw = dict(
        N=24, Ts=Ts, steps_per_swap=60, n_cycles=80,
        model_name=model, params=params, Tref=Tref, Tscale=Tscale,
        verbose=False,
    )
    reps0, _, _ = run_remd(seed=321, n_workers=1, kappa_bend=0.0, **long_kw)
    repsK, _, _ = run_remd(seed=321, n_workers=1, kappa_bend=1.0, **long_kw)
    bf0 = _bend_fraction_by_temp(reps0, long_kw["N"], 0.5)
    bfK = _bend_fraction_by_temp(repsK, long_kw["N"], 0.5)
    mean0 = float(np.nanmean(bf0))
    meanK = float(np.nanmean(bfK))
    assert meanK < mean0, (
        f"positive kappa did not reduce bends: mean bend fraction "
        f"kappa=1.0 -> {meanK:.4f} vs kappa=0 -> {mean0:.4f}")
    print(f"  quick-test bending positive-kappa straightens "
          f"(bend fraction {meanK:.3f} < {mean0:.3f}): PASSED")


def run_contact_quadratic_quick_test() -> None:
    """Tests for sampling the contact-quadratic models hs_m2_const / hs_m2_hs.

    The sampled contact potential is the full generic form
        u_contact(m,T;N) = b(T)*m + kappa(T)*m^2/(2N)
    (with the fixed bending penalty kappa_bend*n_bend added in local moves only).
    Covers: direct potential values, manual local-move differences, the manual
    generalized swap criterion, the exact zero-curvature regression onto hs,
    nonzero curvature combined with nonzero bending, cached contact/bend
    consistency, serial/multiprocessing determinism, a fit-summary round-trip
    with chain-length transfer, and old (linear) output compatibility.
    """
    import os
    import tempfile
    import types

    Tref, Tscale = 320.0, 80.0
    N = 20
    hs_p = [700.0, 2.4]
    const_p = [700.0, 2.4, 0.9]          # hs_m2_const: h1, s1, kappa2
    hshs_p = [700.0, 2.4, 300.0, 0.8]    # hs_m2_hs:    h1, s1, h2, s2

    # -- Test 1: direct potential values (curvature is exactly kappa(T)*m^2/2N) --
    for model, p in (("hs_m2_const", const_p), ("hs_m2_hs", hshs_p)):
        for T in (300.0, 335.0, 360.0):
            b = reduced_bias(model, p, T, Tref, Tscale)
            kap = quadratic_bias(model, p, T, Tref, Tscale)
            for m in (0, 3, 7, 12):
                u = reduced_contact_potential(m, T, model, p, Tref, Tscale, N)
                expect = b * m + kap * (m * m) / (2.0 * N)
                assert abs(u - expect) < 1e-12, (model, T, m, u, expect)
    # runtime N actually scales the curvature term: halving N doubles the excess.
    m0 = 10
    lin = reduced_contact_potential(m0, 330.0, "hs", hs_p, Tref, Tscale)
    exc_N = reduced_contact_potential(m0, 330.0, "hs_m2_const", const_p, Tref, Tscale, N) - lin
    exc_2N = reduced_contact_potential(m0, 330.0, "hs_m2_const", const_p, Tref, Tscale, 2 * N) - lin
    assert abs(exc_N - 2.0 * exc_2N) < 1e-12, (exc_N, exc_2N)
    print("  quick-test contact-quadratic direct potential values: PASSED")

    # -- Test 2: manual local-move difference uses the FULL potential -----------
    # du_contact must be u(m_new) - u(m_old) through the quadratic form, NOT the
    # linear b(T)*dm approximation; the two differ by kappa(T)*(m_new^2-m_old^2)/2N.
    T = 330.0
    m_old, m_new = 6, 9
    kap = quadratic_bias("hs_m2_const", const_p, T, Tref, Tscale)
    du_full = (
        reduced_contact_potential(m_new, T, "hs_m2_const", const_p, Tref, Tscale, N)
        - reduced_contact_potential(m_old, T, "hs_m2_const", const_p, Tref, Tscale, N)
    )
    b = reduced_bias("hs_m2_const", const_p, T, Tref, Tscale)
    du_linear = b * (m_new - m_old)
    assert abs((du_full - du_linear)
               - kap * (m_new * m_new - m_old * m_old) / (2.0 * N)) < 1e-12
    assert abs(du_full - du_linear) > 1e-6, "curvature term vanished from the move"
    # With a fixed bending change the total move du adds kappa_bend*dn_bend exactly.
    kb, dn = 0.5, 2
    du_move = du_full + kb * dn
    assert abs(du_move - (du_full + 1.0)) < 1e-12
    print("  quick-test contact-quadratic manual move difference: PASSED")

    # -- Test 3: manual generalized swap through the shared potential helper -----
    # swap_log_accept must equal the 4-term full-potential expression evaluated at
    # the runtime N, and the fixed bending term still cancels exactly.
    for model, p in (("hs_m2_const", const_p), ("hs_m2_hs", hshs_p)):
        for (m_i, m_j) in ((4, 11), (7, 7), (2, 13)):
            Ti, Tj = 305.0, 350.0
            manual = (
                reduced_contact_potential(m_i, Ti, model, p, Tref, Tscale, N)
                + reduced_contact_potential(m_j, Tj, model, p, Tref, Tscale, N)
                - reduced_contact_potential(m_j, Ti, model, p, Tref, Tscale, N)
                - reduced_contact_potential(m_i, Tj, model, p, Tref, Tscale, N)
            )
            got = swap_log_accept(m_i, m_j, Ti, Tj, model, p, Tref, Tscale, N)
            assert abs(manual - got) < 1e-12, (model, m_i, m_j, manual, got)
            # Fixed bending penalty cancels for any bend counts.
            for (n_i, n_j, kap_b) in ((3, 9, 0.7), (0, 5, 2.1)):
                full = (
                    reduced_potential_bending(m_i, Ti, model, p, Tref, Tscale, kap_b, n_i, N)
                    + reduced_potential_bending(m_j, Tj, model, p, Tref, Tscale, kap_b, n_j, N)
                    - reduced_potential_bending(m_j, Ti, model, p, Tref, Tscale, kap_b, n_j, N)
                    - reduced_potential_bending(m_i, Tj, model, p, Tref, Tscale, kap_b, n_i, N)
                )
                assert abs(full - got) < 1e-9, (model, n_i, n_j, kap_b, full, got)
    print("  quick-test contact-quadratic manual generalized swap: PASSED")

    Ts = np.linspace(300.0, 360.0, 4)
    run_kw = dict(N=N, Ts=Ts, steps_per_swap=30, n_cycles=20,
                  Tref=Tref, Tscale=Tscale, verbose=False)

    # -- Test 4: zero curvature regresses EXACTLY onto hs (bit-for-bit) ---------
    reps_hs, sp_hs, sa_hs = run_remd(model_name="hs", params=hs_p,
                                     seed=4242, n_workers=1, **run_kw)
    reps_c0, sp_c0, sa_c0 = run_remd(model_name="hs_m2_const",
                                     params=[700.0, 2.4, 0.0],
                                     seed=4242, n_workers=1, **run_kw)
    reps_h0, _, _ = run_remd(model_name="hs_m2_hs", params=[700.0, 2.4, 0.0, 0.0],
                             seed=4242, n_workers=1, **run_kw)
    for a, c, h in zip(reps_hs, reps_c0, reps_h0):
        assert a.C_traj == c.C_traj == h.C_traj, "zero-curvature diverged from hs"
        assert a.Rg_traj == c.Rg_traj == h.Rg_traj
        assert a.n_bend_traj == c.n_bend_traj == h.n_bend_traj
    np.testing.assert_array_equal(sp_hs, sp_c0)
    np.testing.assert_array_equal(sa_hs, sa_c0)
    # A genuinely nonzero curvature must, in contrast, change the sampling.
    reps_cur, _, _ = run_remd(model_name="hs_m2_const", params=[700.0, 2.4, 6.0],
                              seed=4242, n_workers=1, **run_kw)
    assert any(a.C_traj != b.C_traj for a, b in zip(reps_hs, reps_cur)), (
        "nonzero curvature left the sampling identical to hs")
    print("  quick-test contact-quadratic zero-curvature regression: PASSED")

    # -- Test 5 & 6: nonzero curvature + bending, cached count/energy consistency -
    global _DEBUG_CONTACTS
    saved_debug = _DEBUG_CONTACTS
    try:
        _DEBUG_CONTACTS = True
        reps_q, _, _ = run_remd(model_name="hs_m2_hs", params=hshs_p,
                                kappa_bend=0.6, seed=77, n_workers=1, **run_kw)
    finally:
        _DEBUG_CONTACTS = saved_debug
    for rep in reps_q:
        assert rep.state.m == int(round(contact_count(rep.state.chain, rep.state.occ)))
        assert rep.state.n_bend == count_bends(rep.state.chain)
        assert 0 <= rep.state.n_bend <= N - 2
        expect_E = energy_from_contacts(
            rep.state.m, rep.T, "hs_m2_hs", hshs_p, Tref, Tscale, N)
        assert abs(rep.state.E - expect_E) < 1e-9
        # recorded per-cycle energy matches the full contact potential (curvature
        # included), and stays distinct from the linear-only reconstruction.
        for m_c, e_c in zip(rep.C_traj, rep.E_traj):
            assert abs(e_c - energy_from_contacts(
                m_c, rep.T, "hs_m2_hs", hshs_p, Tref, Tscale, N)) < 1e-9
    print("  quick-test contact-quadratic curvature+bending consistency: PASSED")

    # -- Test 7: serial/multiprocessing determinism (matches linear guarantees) -
    det_kw = dict(model_name="hs_m2_const", params=const_p, kappa_bend=0.4,
                  seed=808, **run_kw)
    reps_w2, sp2, sa2 = run_remd(n_workers=2, **det_kw)
    reps_w3, sp3, sa3 = run_remd(n_workers=3, **det_kw)
    for a, b in zip(reps_w2, reps_w3):
        assert a.C_traj == b.C_traj and a.n_bend_traj == b.n_bend_traj
        assert a.state.n_bend == b.state.n_bend
    np.testing.assert_array_equal(sp2, sp3)
    np.testing.assert_array_equal(sa2, sa3)
    reps_s1, _, _ = run_remd(n_workers=1, **det_kw)
    reps_s2, _, _ = run_remd(n_workers=1, **det_kw)
    for a, b in zip(reps_s1, reps_s2):
        assert a.C_traj == b.C_traj and a.n_bend_traj == b.n_bend_traj
    print("  quick-test contact-quadratic serial/mp determinism: PASSED")

    # -- Test 8: fit-summary round-trip with chain-length transfer -------------
    with tempfile.TemporaryDirectory() as tmp:
        summ = {
            "model_api_version": MODEL_API_VERSION,
            "model": "hs_m2_const",
            "params": {"kappa2": 0.5, "h1": 700.0, "s1": 2.4},  # scrambled order
            "Tref": Tref, "Tscale": Tscale,
            "kappa_bend": 0.25,
            "fit_chain_length": 30,
            "potential_kind": "contact_quadratic",
            "quadratic_normalization": QUADRATIC_NORMALIZATION,
        }
        path = os.path.join(tmp, "fit_summary.json")
        with open(path, "w") as fh:
            json.dump(summ, fh)
        loaded = load_fit_summary_json(path)
        assert loaded["model_name"] == "hs_m2_const"
        # params come back in registry order regardless of JSON order.
        assert list(loaded["param_names"]) == ["h1", "s1", "kappa2"]
        assert np.allclose(loaded["params"], [700.0, 2.4, 0.5])
        assert loaded["kappa_bend"] == 0.25
        assert loaded["fit_chain_length"] == 30
        # A -1 sentinel (fitter "not recorded") normalizes back to None.
        summ_sentinel = {**summ, "fit_chain_length": -1}
        p2 = os.path.join(tmp, "sentinel.json")
        with open(p2, "w") as fh:
            json.dump(summ_sentinel, fh)
        assert load_fit_summary_json(p2)["fit_chain_length"] is None
        # Legacy summary (no field) also reads as None.
        summ_legacy = {k: v for k, v in summ.items() if k != "fit_chain_length"}
        p3 = os.path.join(tmp, "legacy.json")
        with open(p3, "w") as fh:
            json.dump(summ_legacy, fh)
        assert load_fit_summary_json(p3)["fit_chain_length"] is None

        # resolve_model_params (Case A) recovers the quadratic model + params.
        args_ns = types.SimpleNamespace(
            fit_summary_json=path, fit_params_csv=None, params=None,
            model=None, T0=None, Tref=None, Tscale=None, dh=None, ds=None,
        )
        (m_name, m_params, m_names, m_Tref, m_Tscale, m_src, m_summary) = \
            resolve_model_params(args_ns, Ts)
        assert m_name == "hs_m2_const" and m_src == "fit_summary_json"
        assert np.allclose(m_params, [700.0, 2.4, 0.5])

        # Chain-length transfer: run at runtime N (20) != fit_chain_length (30);
        # metadata records BOTH and the run uses the runtime N in m^2/(2N).
        dist = {}
        attach_run_metadata(
            dist, seed=1, N=N, steps_per_swap=1, n_cycles=1,
            burnin_frac=0.5, n_workers=1, kappa_bend=0.25,
            fit_chain_length=loaded["fit_chain_length"],
        )
        assert dist["N"] == N and dist["n_beads"] == N
        assert dist["fit_chain_length"] == 30
        reps_xfer, _, _ = run_remd(
            model_name=m_name, params=m_params, kappa_bend=0.25,
            seed=5, n_workers=1, **run_kw)
        assert len(reps_xfer) == len(Ts)
    print("  quick-test contact-quadratic fit-summary round-trip: PASSED")

    # -- Test 9: old (linear) output compatibility -----------------------------
    # The generic potential reduces to the historical b(T)*m for every linear
    # model, bit-for-bit, and the new metadata is purely additive.
    for model, p in (("hs", hs_p), ("poly2", [0.1, -0.5, 0.03])):
        for T in Ts:
            for m in (0, 1, 5, 13):
                assert (reduced_contact_potential(m, float(T), model, p, Tref, Tscale, N)
                        == reduced_potential(m, float(T), model, p, Tref, Tscale))
                assert (energy_from_contacts(m, float(T), model, p, Tref, Tscale, N)
                        == float(T) * reduced_potential(m, float(T), model, p, Tref, Tscale))
    dist = {}
    attach_model_metadata(dist, "hs", ["h", "s"], hs_p, Tref, Tscale)
    dist.update(temperature_bias_arrays(Ts, "hs", hs_p, Tref, Tscale))
    assert dist["potential_kind"] == "linear"
    # npz-safe sentinel for "no curvature normalization" (empty string, not None).
    assert dist["quadratic_normalization"] == ""
    # reduced_bias_by_temperature is retained AND equals the new alias; the
    # quadratic coefficient is exactly zero for a linear model.
    assert np.array_equal(dist["reduced_bias_by_temperature"],
                          dist["linear_coefficient_by_temperature"])
    assert np.all(dist["quadratic_coefficient_by_temperature"] == 0.0)
    # For a contact-quadratic model the recorded curvature is nonzero and matches
    # kappa(T), while reduced_bias_by_temperature still carries b(T).
    distq = {}
    attach_model_metadata(distq, "hs_m2_const", ["h1", "s1", "kappa2"], const_p,
                          Tref, Tscale)
    distq.update(temperature_bias_arrays(Ts, "hs_m2_const", const_p, Tref, Tscale))
    assert distq["potential_kind"] == "contact_quadratic"
    assert distq["quadratic_normalization"] == QUADRATIC_NORMALIZATION
    assert np.allclose(
        distq["quadratic_coefficient_by_temperature"],
        [quadratic_bias("hs_m2_const", const_p, float(T), Tref, Tscale) for T in Ts])
    assert np.all(distq["quadratic_coefficient_by_temperature"] != 0.0)
    print("  quick-test contact-quadratic old-output compatibility: PASSED")


def run_saturating_cooperative_quick_test() -> None:
    """Tests for sampling saturating_cooperative_contact.

    The sampled contact potential is

        u_contact(m,T;N) = N * [ b(T)*q - A0*q^2/(1 + (q/q_sat)^2) ],
        q = m/N,  m_ref = 0,  b(T) = h_b/T - s_b

    with the fixed bending penalty kappa_bend*n_bend added in local moves only --
    it is a separate additive term and is never folded into the contact model.
    Covers: direct potential values against an independently transcribed formula,
    manual local-move differences (which must NOT be b(T)*dm), the manual
    generalized swap criterion, the exact A0 = 0 regression onto hs, nonzero A0
    combined with nonzero bending, cached contact/bend consistency,
    serial/multiprocessing determinism, a fit-summary round-trip including the
    v3/v4 API-version gate, and the additive output metadata.
    """
    import os
    import tempfile
    import types

    MODEL = "saturating_cooperative_contact"
    Tref, Tscale = 320.0, 80.0
    N = 20
    hs_p = [700.0, 2.4]
    A0_t, qs_t = 3.0, 0.30
    sat_p = [700.0, 2.4, A0_t, qs_t]      # h_b, s_b, A0, q_sat
    sat_zero = [700.0, 2.4, 0.0, qs_t]    # A0 = 0 => exactly hs

    def coop(m, A0=A0_t, q_sat=qs_t, n=N):
        """The cooperative term alone, transcribed from the definition."""
        q = m / n
        return -n * A0 * q * q / (1.0 + (q / q_sat) ** 2)

    # -- Test 1: direct potential values against the transcribed definition ----
    for T in (300.0, 335.0, 360.0):
        b = reduced_bias(MODEL, sat_p, T, Tref, Tscale)
        # the model contributes no m^2/(2N) curvature at all
        assert quadratic_bias(MODEL, sat_p, T, Tref, Tscale) == 0.0
        for m in (0, 3, 7, 12, 19):
            u = reduced_contact_potential(m, T, MODEL, sat_p, Tref, Tscale, N)
            q = m / N
            expect = N * (b * q - A0_t * q * q / (1.0 + (q / qs_t) ** 2))
            assert abs(u - expect) < 1e-12, (T, m, u, expect)
    # Extensive at fixed contact FRACTION: u/N depends on q only, not on N.
    per_bead = [
        reduced_contact_potential(0.25 * n, 330.0, MODEL, sat_p, Tref, Tscale, n) / n
        for n in (20, 40, 80)
    ]
    assert max(per_bead) - min(per_bead) < 1e-12, per_bead
    # Saturation: the cooperative term flattens to the finite -N*A0*q_sat^2 as
    # q/q_sat -> inf, and the marginal slope du/dm returns to b(T).  The residual
    # is exactly 1/(1 + r^2) of the plateau with r = q/q_sat, so it must fall by
    # 100x per decade in r rather than merely "get small".
    b330 = reduced_bias(MODEL, sat_p, 330.0, Tref, Tscale)
    plateau = -float(N) * A0_t * qs_t * qs_t
    slope_errs = []
    for r in (10.0, 100.0, 1000.0):
        m_big = r * qs_t * N                     # q = r*q_sat, so q/q_sat = r
        excess = (
            reduced_contact_potential(m_big, 330.0, MODEL, sat_p, Tref, Tscale, N)
            - b330 * m_big
        )
        assert abs(excess) < abs(plateau), (r, excess, plateau)   # bounded
        assert abs(excess / plateau - r * r / (1.0 + r * r)) < 1e-9, (r, excess)
        secant = (
            reduced_contact_potential(m_big + 1.0, 330.0, MODEL, sat_p, Tref, Tscale, N)
            - reduced_contact_potential(m_big, 330.0, MODEL, sat_p, Tref, Tscale, N)
        )
        slope_errs.append(abs(secant - b330))
    assert slope_errs[0] > slope_errs[1] > slope_errs[2], slope_errs
    assert slope_errs[-1] < 1e-8, slope_errs                       # b(T) recovered
    # Invalid parameters are refused, at potential evaluation and at load time.
    for bad in ([700.0, 2.4, -1e-9, 0.3], [700.0, 2.4, 1.0, 0.0],
                [700.0, 2.4, 1.0, -0.3]):
        try:
            reduced_contact_potential(5, 330.0, MODEL, bad, Tref, Tscale, N)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid parameters accepted: {bad}")
        try:
            validate_model_params(MODEL, bad, "quick test")
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid parameters loaded: {bad}")
    print("  quick-test saturating-cooperative direct potential values: PASSED")

    # -- Test 2: manual local-move difference uses the FULL potential ----------
    # du_contact must be u(m_new) - u(m_old) through the saturating form, NOT the
    # linear b(T)*dm approximation; the two differ by the cooperative difference.
    T = 330.0
    m_old, m_new = 6, 9
    du_full = (
        reduced_contact_potential(m_new, T, MODEL, sat_p, Tref, Tscale, N)
        - reduced_contact_potential(m_old, T, MODEL, sat_p, Tref, Tscale, N)
    )
    b = reduced_bias(MODEL, sat_p, T, Tref, Tscale)
    du_linear = b * (m_new - m_old)
    assert abs((du_full - du_linear) - (coop(m_new) - coop(m_old))) < 1e-12
    assert abs(du_full - du_linear) > 1e-6, "cooperative term vanished from the move"
    # With a fixed bending change the total move du adds kappa_bend*dn_bend exactly.
    kb, dn = 0.5, 2
    assert abs((du_full + kb * dn) - (du_full + 1.0)) < 1e-12
    print("  quick-test saturating-cooperative manual move difference: PASSED")

    # -- Test 3: manual generalized swap through the shared potential helper ---
    for (m_i, m_j) in ((4, 11), (7, 7), (2, 13)):
        Ti, Tj = 305.0, 350.0
        manual = (
            reduced_contact_potential(m_i, Ti, MODEL, sat_p, Tref, Tscale, N)
            + reduced_contact_potential(m_j, Tj, MODEL, sat_p, Tref, Tscale, N)
            - reduced_contact_potential(m_j, Ti, MODEL, sat_p, Tref, Tscale, N)
            - reduced_contact_potential(m_i, Tj, MODEL, sat_p, Tref, Tscale, N)
        )
        got = swap_log_accept(m_i, m_j, Ti, Tj, MODEL, sat_p, Tref, Tscale, N)
        assert abs(manual - got) < 1e-12, (m_i, m_j, manual, got)
        # The temperature-INDEPENDENT cooperative term cancels from the exchange,
        # leaving the same value the linear part alone would give -- but only
        # because A0 and q_sat are temperature-independent, which is the point.
        b_i = reduced_bias(MODEL, sat_p, Ti, Tref, Tscale)
        b_j = reduced_bias(MODEL, sat_p, Tj, Tref, Tscale)
        assert abs(got - (b_i - b_j) * (m_i - m_j)) < 1e-9, (m_i, m_j, got)
        # Fixed bending penalty cancels for any bend counts, as for every model.
        for (n_i, n_j, kap_b) in ((3, 9, 0.7), (0, 5, 2.1)):
            full = (
                reduced_potential_bending(m_i, Ti, MODEL, sat_p, Tref, Tscale, kap_b, n_i, N)
                + reduced_potential_bending(m_j, Tj, MODEL, sat_p, Tref, Tscale, kap_b, n_j, N)
                - reduced_potential_bending(m_j, Ti, MODEL, sat_p, Tref, Tscale, kap_b, n_j, N)
                - reduced_potential_bending(m_i, Tj, MODEL, sat_p, Tref, Tscale, kap_b, n_i, N)
            )
            assert abs(full - got) < 1e-9, (n_i, n_j, kap_b, full, got)
    print("  quick-test saturating-cooperative manual generalized swap: PASSED")

    Ts = np.linspace(300.0, 360.0, 4)
    run_kw = dict(N=N, Ts=Ts, steps_per_swap=30, n_cycles=20,
                  Tref=Tref, Tscale=Tscale, verbose=False)

    # -- Test 4: A0 = 0 regresses EXACTLY onto hs (bit-for-bit, same seed) -----
    # Every potential value is bit-identical, so the Metropolis decisions, the
    # RNG stream and therefore the whole seeded trajectory coincide with hs.
    for T in (300.0, 330.0, 360.0):
        for m in (0, 1, 5, 13, 19):
            assert (
                reduced_contact_potential(m, T, MODEL, sat_zero, Tref, Tscale, N)
                == reduced_contact_potential(m, T, "hs", hs_p, Tref, Tscale, N)
            ), (T, m)
    reps_hs, sp_hs, sa_hs = run_remd(model_name="hs", params=hs_p,
                                     seed=4242, n_workers=1, **run_kw)
    reps_a0, sp_a0, sa_a0 = run_remd(model_name=MODEL, params=sat_zero,
                                     seed=4242, n_workers=1, **run_kw)
    for a, z in zip(reps_hs, reps_a0):
        assert a.C_traj == z.C_traj, "A0=0 diverged from hs"
        assert a.E_traj == z.E_traj
        assert a.Rg_traj == z.Rg_traj
        assert a.n_bend_traj == z.n_bend_traj
    np.testing.assert_array_equal(sp_hs, sp_a0)
    np.testing.assert_array_equal(sa_hs, sa_a0)
    # A genuinely nonzero A0 must, in contrast, change the sampling.
    reps_sat, _, _ = run_remd(model_name=MODEL, params=sat_p,
                              seed=4242, n_workers=1, **run_kw)
    assert any(a.C_traj != s.C_traj for a, s in zip(reps_hs, reps_sat)), (
        "nonzero A0 left the sampling identical to hs")
    print("  quick-test saturating-cooperative A0=0 regression: PASSED")

    # -- Test 5: A0 = 0 with bending also regresses onto hs with bending -------
    # The bending penalty is a separate additive term, so it is orthogonal to the
    # contact model: turning it on must not disturb the nesting.
    bend_kw = dict(kappa_bend=0.6, seed=515, n_workers=1, **run_kw)
    reps_hs_b, _, _ = run_remd(model_name="hs", params=hs_p, **bend_kw)
    reps_a0_b, _, _ = run_remd(model_name=MODEL, params=sat_zero, **bend_kw)
    for a, z in zip(reps_hs_b, reps_a0_b):
        assert a.C_traj == z.C_traj and a.n_bend_traj == z.n_bend_traj
        assert a.state.n_bend == z.state.n_bend
    # -- Test 6: nonzero A0 + bending, cached count/energy consistency ---------
    global _DEBUG_CONTACTS
    saved_debug = _DEBUG_CONTACTS
    try:
        _DEBUG_CONTACTS = True
        reps_q, _, _ = run_remd(model_name=MODEL, params=sat_p,
                                kappa_bend=0.6, seed=77, n_workers=1, **run_kw)
    finally:
        _DEBUG_CONTACTS = saved_debug
    for rep in reps_q:
        assert rep.state.m == int(round(contact_count(rep.state.chain, rep.state.occ)))
        assert rep.state.n_bend == count_bends(rep.state.chain)
        assert 0 <= rep.state.n_bend <= N - 2
        expect_E = energy_from_contacts(
            rep.state.m, rep.T, MODEL, sat_p, Tref, Tscale, N)
        assert abs(rep.state.E - expect_E) < 1e-9
        # The recorded per-cycle energy is the FULL contact potential times T,
        # cooperative term included, and stays distinct from the linear-only
        # reconstruction wherever the chain actually has contacts.
        differs = False
        for m_c, e_c in zip(rep.C_traj, rep.E_traj):
            assert abs(e_c - energy_from_contacts(
                m_c, rep.T, MODEL, sat_p, Tref, Tscale, N)) < 1e-9
            lin_only = rep.T * reduced_bias(MODEL, sat_p, rep.T, Tref, Tscale) * m_c
            differs = differs or abs(e_c - lin_only) > 1e-9
        assert differs, "recorded energy never differed from the linear-only form"
    print("  quick-test saturating-cooperative bending + energy consistency: PASSED")

    # -- Test 7: serial/multiprocessing determinism ---------------------------
    det_kw = dict(model_name=MODEL, params=sat_p, kappa_bend=0.4,
                  seed=808, **run_kw)
    reps_w2, sp2, sa2 = run_remd(n_workers=2, **det_kw)
    reps_w3, sp3, sa3 = run_remd(n_workers=3, **det_kw)
    for a, c in zip(reps_w2, reps_w3):
        assert a.C_traj == c.C_traj and a.n_bend_traj == c.n_bend_traj
        assert a.state.n_bend == c.state.n_bend
    np.testing.assert_array_equal(sp2, sp3)
    np.testing.assert_array_equal(sa2, sa3)
    # Serial runs are reproducible run-to-run.  Serial and multiprocessing are
    # NOT expected to coincide -- the worker split lays out the RNG stream
    # differently, which is a pre-existing property of the sampler and holds for
    # every model, hs included; what must hold is that the result does not depend
    # on HOW MANY workers are used, which is the w2 == w3 check above.
    reps_s1, _, _ = run_remd(n_workers=1, **det_kw)
    reps_s2, _, _ = run_remd(n_workers=1, **det_kw)
    for a, c in zip(reps_s1, reps_s2):
        assert a.C_traj == c.C_traj and a.n_bend_traj == c.n_bend_traj
    print("  quick-test saturating-cooperative serial/mp determinism: PASSED")

    # -- Test 8: fit-summary round-trip + explicit old/future API-version gate --
    with tempfile.TemporaryDirectory() as tmp:
        summ = {
            "model_api_version": 3,
            "model": MODEL,
            # scrambled order: the loader must use the registry order, not this
            "params": {"q_sat": qs_t, "h_b": 700.0, "A0": A0_t, "s_b": 2.4},
            "Tref": Tref, "Tscale": Tscale,
            "kappa_bend": 0.25,
            "fit_chain_length": 30,
            "potential_kind": "saturating_cooperative",
            "quadratic_normalization": None,
            "potential_normalization": Q_NORMALIZATION,
            "potential_definition": SATURATING_COOPERATIVE_DEFINITION,
            "m_ref": 0,
            "A0": A0_t,
            "q_sat": qs_t,
        }
        path = os.path.join(tmp, "fit_summary.json")
        with open(path, "w") as fh:
            json.dump(summ, fh)
        loaded = load_fit_summary_json(path)
        assert loaded["model_name"] == MODEL
        assert list(loaded["param_names"]) == ["h_b", "s_b", "A0", "q_sat"]
        assert np.allclose(loaded["params"], [700.0, 2.4, A0_t, qs_t])
        assert loaded["kappa_bend"] == 0.25
        assert loaded["fit_chain_length"] == 30
        # A v3 summary remains supported; a v5 summary is newer than this v4
        # sampler and must be refused.
        assert MODEL_API_VERSION == 4
        p4 = os.path.join(tmp, "v5.json")
        with open(p4, "w") as fh:
            json.dump({**summ, "model_api_version": 5}, fh)
        try:
            load_fit_summary_json(p4)
        except ValueError as exc:
            assert "newer" in str(exc), str(exc)
        else:
            raise AssertionError("a v5 fit summary was accepted")
        # An out-of-domain parameter set is refused at load time.
        p_bad = os.path.join(tmp, "bad.json")
        with open(p_bad, "w") as fh:
            json.dump({**summ, "params": {**summ["params"], "A0": -1.0}}, fh)
        try:
            load_fit_summary_json(p_bad)
        except ValueError as exc:
            assert "A0 >= 0" in str(exc), str(exc)
        else:
            raise AssertionError("a negative A0 fit summary was accepted")

        # resolve_model_params (Case A) recovers the model + params.
        args_ns = types.SimpleNamespace(
            fit_summary_json=path, fit_params_csv=None, params=None,
            model=None, T0=None, Tref=None, Tscale=None, dh=None, ds=None,
        )
        (m_name, m_params, m_names, m_Tref, m_Tscale, m_src, m_summary) = \
            resolve_model_params(args_ns, Ts)
        assert m_name == MODEL and m_src == "fit_summary_json"
        assert np.allclose(m_params, [700.0, 2.4, A0_t, qs_t])

        # Chain-length transfer: run at runtime N (20) != fit_chain_length (30);
        # metadata records BOTH and the run uses the runtime N in q = m/N.
        dist = {}
        attach_run_metadata(
            dist, seed=1, N=N, steps_per_swap=1, n_cycles=1,
            burnin_frac=0.5, n_workers=1, kappa_bend=0.25,
            fit_chain_length=loaded["fit_chain_length"],
        )
        assert dist["N"] == N and dist["n_beads"] == N
        assert dist["fit_chain_length"] == 30
        assert dist["model_api_version"] == 4
        reps_xfer, _, _ = run_remd(
            model_name=m_name, params=m_params, kappa_bend=0.25,
            seed=5, n_workers=1, **run_kw)
        assert len(reps_xfer) == len(Ts)
    print("  quick-test saturating-cooperative fit-summary round-trip: PASSED")

    # -- Test 9: output metadata is complete and purely additive ---------------
    dist = {}
    attach_model_metadata(dist, MODEL, ["h_b", "s_b", "A0", "q_sat"], sat_p,
                          Tref, Tscale)
    dist.update(temperature_bias_arrays(Ts, MODEL, sat_p, Tref, Tscale))
    assert dist["potential_kind"] == "saturating_cooperative"
    assert dist["potential_definition"] == SATURATING_COOPERATIVE_DEFINITION
    assert dist["potential_normalization"] == Q_NORMALIZATION
    assert dist["m_ref"] == 0
    assert dist["A0"] == A0_t and dist["q_sat"] == qs_t
    # No m^2/(2N) term exists for this model: the curvature normalization stays
    # the npz-safe empty sentinel and kappa(T) is identically zero.
    assert dist["quadratic_normalization"] == ""
    assert np.all(dist["quadratic_coefficient_by_temperature"] == 0.0)
    # b(T) is still recorded under its historical name; the alias exists only in
    # the variants of this module that define it.
    assert np.array_equal(
        dist["reduced_bias_by_temperature"],
        [reduced_bias(MODEL, sat_p, float(T), Tref, Tscale) for T in Ts])
    if "linear_coefficient_by_temperature" in dist:
        assert np.array_equal(dist["reduced_bias_by_temperature"],
                              dist["linear_coefficient_by_temperature"])
    # Every value is npz-safe (no object arrays, so no allow_pickle on read).
    with tempfile.TemporaryDirectory() as tmp:
        p_npz = os.path.join(tmp, "meta.npz")
        np.savez_compressed(p_npz, **dist)
        with np.load(p_npz, allow_pickle=False) as z:
            assert str(z["potential_definition"]) == SATURATING_COOPERATIVE_DEFINITION
            assert str(z["potential_normalization"]) == Q_NORMALIZATION
            assert int(z["m_ref"]) == 0
            assert float(z["A0"]) == A0_t and float(z["q_sat"]) == qs_t
    # The pre-existing models gain the same additive keys and lose nothing.
    for model, names, p in (("hs", ["h", "s"], hs_p),
                            ("hs_m2_const", ["h1", "s1", "kappa2"],
                             [700.0, 2.4, 0.9])):
        d = {}
        attach_model_metadata(d, model, names, p, Tref, Tscale)
        assert d["m_ref"] == 0
        assert d["potential_definition"] == MODEL_REGISTRY[model]["description"]
        assert "A0" not in d and "q_sat" not in d
    assert attach_model_metadata({}, "hs", ["h", "s"], hs_p, Tref,
                                 Tscale)["potential_normalization"] == ""
    assert attach_model_metadata({}, "hs_m2_const", ["h1", "s1", "kappa2"],
                                 [700.0, 2.4, 0.9], Tref,
                                 Tscale)["potential_normalization"] == \
        QUADRATIC_NORMALIZATION
    print("  quick-test saturating-cooperative output metadata: PASSED")


def run_structural_quick_test() -> None:
    """Smoke + invariant tests for the structural-observable additions."""
    import os
    import tempfile

    # state.m stays in sync with contact_count; structural trajectories finite.
    Ts = np.linspace(300.0, 360.0, 5)
    hs_params = [378.96, 1.39686]
    Tref = 0.5 * (float(Ts.min()) + float(Ts.max()))
    Tscale = max(float(Ts.max()) - float(Ts.min()), 1.0)

    for n_workers in (1, 2):
        reps, _sp, _sa = run_remd(
            N=16, Ts=Ts, steps_per_swap=30, n_cycles=24,
            model_name="hs", params=hs_params, Tref=Tref, Tscale=Tscale,
            seed=9, n_workers=n_workers, verbose=False,
            structural_observables=True, structural_stride=2,
        )
        for rep in reps:
            assert rep.state.m == int(round(contact_count(rep.state.chain,
                                                          rep.state.occ)))
            # scalar trajectories every cycle, structural at stride 2.
            assert len(rep.C_traj) == 24
            assert len(rep.m_long_traj) == 12
            assert all(math.isfinite(v) for v in rep.Rg2_traj)
            assert all(math.isfinite(v) for v in rep.Ree2_traj)
            c = np.asarray(rep.move_counters)
            # accepted <= state_changing <= valid <= proposed
            assert np.all(c[:, 3] <= c[:, 2]) and np.all(c[:, 2] <= c[:, 1])
            assert np.all(c[:, 1] <= c[:, 0])
            # contact map count matches state.m for the final config.
            cp, _ = ico.build_contact_map(rep.state.chain)
            assert cp.shape[0] == rep.state.m
        stats = compute_statistics(reps, burnin_frac=0.5, rg_scale=2.0)
        for r in stats:
            # squared lengths scale by rg_scale**2
            if math.isfinite(r["Rg2_mean_lattice"]):
                np.testing.assert_allclose(r["Rg2_mean"],
                                           4.0 * r["Rg2_mean_lattice"])
        # move-acceptance CSV writes and round-trips.
        with tempfile.TemporaryDirectory() as tmp:
            prefix = os.path.join(tmp, "run")
            path = save_move_acceptance_csv(reps, Ts, prefix)
            assert os.path.exists(path)
    print("  structural quick-test (state.m, trajectories, scaling): PASSED")

    # Snapshot writer round-trip + contact-count agreement.
    if cio.h5py_available():
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "cfg.h5")
            writer = SnapshotWriter(
                path, n_beads=16, n_temperatures=len(Ts),
                metadata={"run_id": "qt",
                          "temperatures": [float(t) for t in Ts], "seed": 9},
                flush_interval=2,
            )
            reps, _, _ = run_remd(
                N=16, Ts=Ts, steps_per_swap=25, n_cycles=12,
                model_name="hs", params=hs_params, Tref=Tref, Tscale=Tscale,
                seed=9, n_workers=1, verbose=False,
                snapshot_writer=writer, snapshot_stride=3,
            )
            writer.close()
            import h5py as _h5
            with _h5.File(path, "r") as f:
                s = f["snapshots"]
                assert s["coordinates"].shape == (4, len(Ts), 16, 3)
                for si in range(s["coordinates"].shape[0]):
                    for k in range(len(Ts)):
                        coords = s["coordinates"][si, k].astype(np.int64)
                        cp, _ = ico.build_contact_map(coords)
                        assert cp.shape[0] == int(s["contacts"][si, k])
        print("  structural quick-test (HDF5 snapshot round-trip): PASSED")
    else:
        print("  structural quick-test (HDF5): SKIPPED (h5py unavailable)")


def run_diagnostics_quick_test() -> None:
    """Unit + smoke tests for the convergence/mixing diagnostics."""
    import os
    import tempfile

    rng = np.random.RandomState(0)

    # --- Integrated autocorrelation time on IID noise: tau ~ 1, ESS ~ n ----
    iid = rng.standard_normal(4000)
    ac = integrated_autocorr_time(iid)
    assert 0.5 < ac["tau_int"] < 2.0, ac
    assert ac["ess"] > 0.4 * iid.size, ac
    assert ac["method"] == "geyer_initial_positive_sequence"

    # --- AR(1): tau_int should approach (1+phi)/(1-phi) ---------------------
    phi = 0.8
    n = 60000
    x = np.empty(n)
    x[0] = 0.0
    noise = rng.standard_normal(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + noise[t]
    ac_ar = integrated_autocorr_time(x)
    tau_expected = (1.0 + phi) / (1.0 - phi)  # = 9.0
    assert abs(ac_ar["tau_int"] - tau_expected) < 0.25 * tau_expected, (
        ac_ar, tau_expected
    )
    assert ac_ar["ess"] < 0.5 * n, ac_ar  # correlated -> far fewer eff. samples

    # --- constant series is reported cleanly --------------------------------
    ac_const = integrated_autocorr_time(np.full(100, 3.0))
    assert ac_const["method"] == "constant_series"
    assert ac_const["tau_int"] == 1.0 and ac_const["ess"] == 100.0
    print("  diagnostics quick-test autocorr/ESS (IID, AR1, constant): PASSED")

    # --- drift / block stability --------------------------------------------
    drift_series = np.concatenate([np.zeros(500), np.ones(500)])
    dr = early_late_drift(drift_series)
    assert abs(dr["drift"] - 1.0) < 1e-9, dr
    assert dr["drift_in_std"] > 0.5, dr
    bl = block_mean_stability(np.arange(100, dtype=float), n_blocks=5)
    assert len(bl["block_means"]) == 5 and bl["block_mean_std"] > 0
    print("  diagnostics quick-test drift/block stability: PASSED")

    # --- walker analysis: known round trips ---------------------------------
    nT = 4
    # Build a path: bottom -> top -> bottom -> top -> bottom = 2 L->H->L trips.
    up = list(range(0, nT))            # 0,1,2,3
    down = list(range(nT - 1, -1, -1))  # 3,2,1,0
    path = np.array([0] + up[1:] + down[1:] + up[1:] + down[1:], dtype=int)
    wd = analyze_walker_trajectory(path, nT)
    assert wd["n_round_trips_low"] == 2, wd
    assert wd["n_round_trips_high"] == 1, wd
    assert wd["fraction_visited"] == 1.0, wd
    assert wd["first_passage_low_to_high"] is not None
    assert wd["mean_round_trip_duration"] is not None

    # --- walker analysis: no round trips (stuck near the bottom) ------------
    stuck = np.array([0, 0, 1, 0, 1, 1, 0, 0], dtype=int)  # never reaches top
    wd0 = analyze_walker_trajectory(stuck, nT)
    assert wd0["n_round_trips_low"] == 0 and wd0["n_round_trips"] == 0, wd0
    assert wd0["first_passage_low_to_high"] is None, wd0
    assert wd0["fraction_visited"] < 1.0, wd0
    print("  diagnostics quick-test walker round trips (known/none): PASSED")

    # --- deterministic 1-worker vs 2-worker diagnostics smoke ---------------
    Ts = np.linspace(300.0, 360.0, 5)
    hs_params = [378.96, 1.39686]
    Tref = 0.5 * (float(Ts.min()) + float(Ts.max()))
    Tscale = max(float(Ts.max()) - float(Ts.min()), 1.0)
    thresholds = dict(DEFAULT_DIAG_THRESHOLDS)
    for n_workers in (1, 2):
        diag_store: dict = {}
        reps, sp, sa = run_remd(
            N=18, Ts=Ts, steps_per_swap=40, n_cycles=60,
            model_name="hs", params=hs_params, Tref=Tref, Tscale=Tscale,
            seed=3, n_workers=n_workers, verbose=False,
            diagnostics=True, diag_store=diag_store,
        )
        wti = diag_store["walker_temp_index"]
        assert wti.shape == (60, len(Ts)), wti.shape
        # Each cycle's walker->lane mapping must be a permutation of 0..nT-1.
        for c in range(wti.shape[0]):
            assert sorted(wti[c].tolist()) == list(range(len(Ts))), c
        diag = compute_run_diagnostics(
            reps, sp, sa, wti, Ts, burnin_frac=0.5, n_blocks=4,
            thresholds=thresholds, rg_scale=1.0,
        )
        assert diag["summary"]["n_walkers"] == len(Ts)
        assert len(diag["lane_convergence"]) == len(Ts)
        assert len(diag["walkers"]) == len(Ts)
        # Occupancy histograms must sum to the number of cycles for each walker.
        for w in diag["walkers"]:
            assert int(np.sum(w["occupancy"])) == wti.shape[0]
        # Round-trip count is the conservation: total cycles spent at each lane.
        lane_totals = np.zeros(len(Ts), dtype=int)
        for w in diag["walkers"]:
            lane_totals += np.asarray(w["occupancy"], dtype=int)
        assert int(lane_totals.sum()) == wti.size

        # Saving the diagnostics files round-trips through JSON (no NaN/Inf).
        with tempfile.TemporaryDirectory() as tmp:
            prefix = os.path.join(tmp, "run")
            save_diagnostics_json(diag, prefix)
            save_convergence_csv(diag, prefix)
            save_round_trips_csv(diag, prefix)
            save_walker_occupancy_csv(diag, prefix)
            save_diagnostic_trajectories_npz(
                reps, wti, Ts, burnin_frac=0.5, out_prefix=prefix
            )
            for suffix in ("_diagnostics.json", "_convergence.csv",
                           "_round_trips.csv", "_walker_occupancy.csv",
                           "_diagnostic_trajectories.npz"):
                assert os.path.exists(prefix + suffix), suffix
            reloaded = json.loads(
                open(prefix + "_diagnostics.json", encoding="utf-8").read()
            )
            assert "summary" in reloaded and "warnings" in reloaded
        print(f"  diagnostics quick-test smoke n_workers={n_workers}: PASSED")


# ---------------------------------------------------------------------------
# Model parameter resolution
# ---------------------------------------------------------------------------

def validate_temperature_ladder(Ts: np.ndarray) -> np.ndarray:
    """Validate an explicit REMD temperature ladder.

    Requires a one-dimensional array of at least two finite, positive,
    strictly increasing temperatures with no duplicates.  Returns the array as
    float64.
    """
    Ts = np.asarray(Ts, dtype=float)
    if Ts.ndim != 1:
        raise ValueError("Temperature ladder must be one-dimensional")
    if Ts.size < 2:
        raise ValueError("Temperature ladder must have at least two entries")
    if not np.all(np.isfinite(Ts)):
        raise ValueError("Temperature ladder must contain only finite values")
    if not np.all(Ts > 0.0):
        raise ValueError("Temperature ladder must contain only positive temperatures")
    diffs = np.diff(Ts)
    if not np.all(diffs > 0.0):
        raise ValueError(
            "Temperature ladder must be strictly increasing with no duplicates"
        )
    return Ts


def load_temperatures_from_npz(path: str) -> np.ndarray:
    """Load an exact temperature ladder from an NPZ, trying 'temps' then 'Ts'."""
    with np.load(path) as data:
        for key in ("temps", "Ts"):
            if key in data:
                return validate_temperature_ladder(np.asarray(data[key], dtype=float))
        raise ValueError(
            f"{path!r} contains neither 'temps' nor 'Ts' temperature key "
            f"(found: {list(data.keys())})"
        )


def validate_temperature_metadata(
    model_name: str,
    Tref: float,
    Tscale: float,
    source_description: str,
) -> None:
    """Validate resolved temperature metadata (finite Tref/Tscale, positive scale).

    For heat_capacity the reference temperature additionally serves as the
    thermodynamic T0 and must be positive.  ``source_description`` is used to
    make error messages point at the originating parameter source.
    """
    if not math.isfinite(Tref):
        raise ValueError(
            f"{source_description}: Tref/T0 must be finite, got {Tref!r}"
        )

    if not math.isfinite(Tscale):
        raise ValueError(
            f"{source_description}: Tscale must be finite, got {Tscale!r}"
        )

    if Tscale <= 0.0:
        raise ValueError(
            f"{source_description}: Tscale must be positive, got {Tscale!r}"
        )

    if model_name == "heat_capacity" and Tref <= 0.0:
        raise ValueError(
            f"{source_description}: heat_capacity T0 must be positive, "
            f"got {Tref!r}"
        )


def validate_model_params(
    model_name: str,
    params,
    source_description: str,
) -> list[float]:
    """Validate parameter count and finiteness; return floats in registry order.

    The parameter order always comes from MODEL_REGISTRY[model_name];
    ``params`` is expected to already be in that order.  Models whose potential
    is only defined on part of parameter space are additionally checked against
    their own domain here, so an out-of-domain parameter set is rejected at load
    time rather than at the first potential evaluation inside the sampler.
    """
    param_names = MODEL_REGISTRY[model_name]["param_names"]

    if len(params) != len(param_names):
        raise ValueError(
            f"{source_description}: model {model_name!r} expects "
            f"{len(param_names)} parameters {param_names}, "
            f"but received {len(params)} values: {params}"
        )

    checked = []
    for name, value in zip(param_names, params):
        try:
            value_float = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{source_description}: parameter {name!r} could not be "
                f"converted to float: {value!r}"
            ) from exc

        if not math.isfinite(value_float):
            raise ValueError(
                f"{source_description}: parameter {name!r} must be finite, "
                f"got {value_float!r}"
            )

        checked.append(value_float)

    if str(MODEL_REGISTRY[model_name]["potential_kind"]) in {
        "saturating_cooperative", "local_coordination_saturation"
    }:
        try:
            validated_saturating_params(checked)
        except ValueError as exc:
            raise ValueError(f"{source_description}: {exc}") from None

    return checked


def validate_cli_against_summary(
    args,
    model_name: str,
    summary_Tref: float,
    summary_Tscale: float,
    summary_path: str,
) -> None:
    """Ensure explicit CLI Tref/Tscale/T0 agree with companion summary metadata.

    summary_Tref is the effective reference temperature (== T0 for the
    heat_capacity model).  Conflicting values are rejected rather than silently
    overridden.  --T0 is only meaningful for heat_capacity.
    """
    if args.Tscale is not None and not np.isclose(
        float(args.Tscale), summary_Tscale, rtol=1e-10, atol=1e-12
    ):
        raise ValueError(
            f"--Tscale {args.Tscale} conflicts with Tscale {summary_Tscale} "
            f"stored in {summary_path}"
        )

    if model_name == "heat_capacity":
        # --T0 and --Tref (if given) are both compared against the effective
        # reference temperature; they are not applied independently.
        if args.T0 is not None and not np.isclose(
            float(args.T0), summary_Tref, rtol=1e-10, atol=1e-12
        ):
            raise ValueError(
                f"--T0 {args.T0} conflicts with heat_capacity reference "
                f"temperature {summary_Tref} stored in {summary_path}"
            )
        if args.Tref is not None and not np.isclose(
            float(args.Tref), summary_Tref, rtol=1e-10, atol=1e-12
        ):
            raise ValueError(
                f"--Tref {args.Tref} conflicts with heat_capacity reference "
                f"temperature {summary_Tref} stored in {summary_path}"
            )
    else:
        if args.T0 is not None:
            raise ValueError("--T0 is only valid for the heat_capacity model")
        if args.Tref is not None and not np.isclose(
            float(args.Tref), summary_Tref, rtol=1e-10, atol=1e-12
        ):
            raise ValueError(
                f"--Tref {args.Tref} conflicts with Tref {summary_Tref} stored "
                f"in {summary_path}"
            )


def parse_params_string(params_str: str) -> list[float]:
    """Parse a comma-separated --params string into finite floats.

    Rejects an empty string and any value that is not a finite float (nan/inf),
    reporting the offending 1-based position.  The model-specific count check is
    performed separately via validate_model_params.
    """
    vals = [x.strip() for x in params_str.split(",") if x.strip()]
    if not vals:
        raise ValueError("--params was provided but no values were found")
    out: list[float] = []
    for i, x in enumerate(vals, start=1):
        try:
            v = float(x)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"--params value {i} is not a finite float: {x!r}"
            ) from exc
        if not math.isfinite(v):
            raise ValueError(f"--params value {i} is not a finite float: {x!r}")
        out.append(v)
    return out


def load_fit_params_csv(path: str, model_name: str) -> list[float]:
    import csv

    if not Path(path).exists():
        raise FileNotFoundError(f"fit_params.csv not found: {path}")

    needed = MODEL_REGISTRY[model_name]["param_names"]
    found: dict[str, float] = {}

    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        if (
            reader.fieldnames is None
            or "parameter" not in reader.fieldnames
            or "value" not in reader.fieldnames
        ):
            raise ValueError("fit_params.csv must contain columns: parameter,value")
        for row in reader:
            name = row["parameter"]
            if name not in needed:
                # Ignore derived/extra rows (e.g. Tc) that are not parameters.
                continue
            if name in found:
                raise ValueError(f"Duplicate parameter {name!r} in {path}")
            raw = row["value"]
            try:
                found[name] = float(raw)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Parameter {name!r} in {path} is not numeric: {raw!r}"
                ) from exc

    missing = [name for name in needed if name not in found]
    if missing:
        raise ValueError(
            f"Missing parameters for model {model_name!r} in {path}: {missing}"
        )

    # Registry order + finite-value validation.
    return validate_model_params(
        model_name, [found[name] for name in needed], f"fit_params.csv {path!r}"
    )


def load_fit_summary_json(path: str) -> dict:
    """Load and validate fit_summary.json from fit_lattice_contact_model.py.

    Returns a normalized dictionary carrying the model name, parameters in
    registry order, parameter names, Tref, Tscale, and the source path.  The
    parameter order is always taken from MODEL_REGISTRY (never from JSON
    insertion order).  For the heat_capacity model the thermodynamic reference
    temperature is taken from a future ``T0`` field if present, otherwise from
    ``Tref`` (where the fitter currently stores it).
    """
    with open(path) as fh:
        summary = json.load(fh)

    if not isinstance(summary, dict):
        raise ValueError(
            f"fit_summary.json {path!r} must contain a JSON object/dictionary "
            f"at the root."
        )

    # Model-API-version handshake: absent is accepted for backward compatibility;
    # a version newer than we support is a hard error.
    api_version = summary.get("model_api_version", None)
    if api_version is not None:
        try:
            api_version_int = int(api_version)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"fit_summary.json {path!r} has non-integer "
                f"model_api_version: {api_version!r}"
            ) from exc
        if api_version_int > MODEL_API_VERSION:
            raise ValueError(
                f"fit_summary.json {path!r} model_api_version "
                f"{api_version_int} is newer than supported version "
                f"{MODEL_API_VERSION}. Update remd_uniform_chain_2_new.py."
            )

    required = ("model", "params", "Tref", "Tscale")
    missing_fields = [k for k in required if k not in summary]
    if missing_fields:
        raise ValueError(
            f"fit_summary.json {path!r} is missing required field(s): "
            f"{missing_fields}"
        )

    model_name = summary["model"]
    if model_name not in MODEL_REGISTRY:
        raise ValueError(
            f"fit_summary.json {path!r} specifies unknown model "
            f"{model_name!r}. Known models: {list(MODEL_REGISTRY.keys())}"
        )

    raw_params = summary["params"]
    if not isinstance(raw_params, dict):
        raise ValueError(
            f"fit_summary.json {path!r} field 'params' must be a dictionary "
            f"mapping parameter name -> value."
        )

    param_names = MODEL_REGISTRY[model_name]["param_names"]
    missing_params = [name for name in param_names if name not in raw_params]
    if missing_params:
        raise ValueError(
            f"fit_summary.json {path!r} is missing parameter(s) for model "
            f"{model_name!r}: {missing_params}. Expected: {param_names}"
        )

    # Registry order (NOT JSON insertion order) + finite-value validation.
    params = validate_model_params(
        model_name,
        [raw_params[name] for name in param_names],
        f"fit_summary.json {path!r}",
    )

    if model_name == "heat_capacity":
        Tref = float(summary.get("T0", summary["Tref"]))
    else:
        Tref = float(summary["Tref"])
    Tscale = float(summary["Tscale"])

    validate_temperature_metadata(
        model_name, Tref, Tscale, f"fit_summary.json {path!r}"
    )

    # Optional fixed reduced bending penalty.  A bending-aware fitter records it;
    # legacy summaries predate the field and read as None (resolved to 0.0 by
    # resolve_kappa_bend, i.e. no bending penalty).
    kappa_bend = summary.get("kappa_bend", None)
    if kappa_bend is not None:
        kappa_bend = float(kappa_bend)
        if not math.isfinite(kappa_bend):
            raise ValueError(
                f"fit_summary.json {path!r} kappa_bend must be finite, "
                f"got {kappa_bend!r}"
            )
        if kappa_bend < 0.0:
            raise ValueError(
                f"fit_summary.json {path!r} kappa_bend must be >= 0, "
                f"got {kappa_bend!r}"
            )

    # Optional chain length the model was FIT at.  Scalar nonlinear models use
    # runtime N in their normalization when transferred; local coordination
    # keeps q_i=k_i/2 unchanged.  The fit-time value is retained as provenance.
    # Legacy summaries lack the field and read as None.  A value of -1 is the
    # fitter's "not recorded" sentinel and is normalized back to None.
    fit_chain_length = summary.get("fit_chain_length", None)
    if fit_chain_length is not None:
        fit_chain_length = int(fit_chain_length)
        if fit_chain_length < 0:
            fit_chain_length = None
        elif fit_chain_length < 2:
            raise ValueError(
                f"fit_summary.json {path!r} fit_chain_length must be >= 2 "
                f"(or absent), got {fit_chain_length!r}"
            )

    return {
        "model_name": model_name,
        "param_names": list(param_names),
        "params": params,
        "Tref": Tref,
        "Tscale": Tscale,
        "kappa_bend": kappa_bend,
        "fit_chain_length": fit_chain_length,
        "source_path": str(path),
    }


KAPPA_BEND_TOL = 1e-9


def resolve_kappa_bend(
    cli_kappa,
    summary_kappa,
    summary_loaded: bool,
    *,
    source: str = "",
    tol: float = KAPPA_BEND_TOL,
) -> float:
    """Resolve the effective fixed reduced bending penalty kappa_bend.

    Rules (mirroring the fitter's baseline reconciliation):

    1. When a fit summary is loaded and carries ``kappa_bend`` (``summary_kappa``
       is not None), that value is authoritative.
    2. A legacy summary that lacks the key (``summary_kappa is None`` while
       ``summary_loaded``) counts as 0.0 -- no bending penalty.
    3. A CLI ``--kappa-bend`` supplied alongside a fit summary is a consistency
       check: it must match the summary value within ``tol`` or this raises.
    4. Without a fit summary the CLI value is used, defaulting to 0.0.
    5. Negative or non-finite values are rejected wherever they appear.

    ``kappa_bend`` is dimensionless; ``kappa_bend > 0`` means enabled, ``0``
    disabled.  There is deliberately no separate enable flag.
    """
    if cli_kappa is not None:
        cli_kappa = float(cli_kappa)
        if not math.isfinite(cli_kappa):
            raise ValueError(f"--kappa-bend must be finite, got {cli_kappa!r}")
        if cli_kappa < 0.0:
            raise ValueError(f"--kappa-bend must be >= 0, got {cli_kappa!r}")

    if summary_loaded:
        effective = 0.0 if summary_kappa is None else float(summary_kappa)
        if cli_kappa is not None and abs(cli_kappa - effective) > tol:
            where = f" ({source})" if source else ""
            raise ValueError(
                f"--kappa-bend {cli_kappa!r} does not match the fit summary"
                f"{where} kappa_bend {effective!r} (tolerance {tol:g}). The "
                "bending penalty is recorded in the fit summary; pass a matching "
                "--kappa-bend or omit the flag."
            )
        return effective

    return 0.0 if cli_kappa is None else cli_kappa


def resolve_model_params(
    args, Ts: np.ndarray
) -> tuple[str, list[float], list[str], float, float, str, str | None]:
    """Resolve the contact-bias model and its parameters.

    Precedence of explicit parameter sources (mutually exclusive):
        1. --fit-summary-json
        2. --fit-params-csv  (with optional companion fit_summary.json)
        3. --params
        4. legacy --dh/--ds (hs only)

    Returns (model_name, params, param_names, Tref, Tscale, parameter_source,
    fit_summary_json) where fit_summary_json is the summary path when one was
    used, else None.
    """
    # Reject ambiguous combinations of explicit sources.
    explicit = [
        ("--fit-summary-json", args.fit_summary_json is not None),
        ("--fit-params-csv", args.fit_params_csv is not None),
        ("--params", args.params is not None),
    ]
    n_explicit = sum(1 for _, present in explicit if present)
    if n_explicit > 1:
        raise ValueError(
            "Choose only one model parameter source: --fit-summary-json, "
            "--fit-params-csv, or --params."
        )

    # Defensive validation of the temperature ladder (for automated workflows).
    Ts = np.asarray(Ts, dtype=float)
    if Ts.ndim != 1:
        raise ValueError("Ts (temperature ladder) must be one-dimensional")
    if Ts.size == 0:
        raise ValueError("Ts (temperature ladder) must be nonempty")
    if not np.all(np.isfinite(Ts)):
        raise ValueError("Ts (temperature ladder) must contain only finite values")
    if not np.all(Ts > 0.0):
        raise ValueError("Ts (temperature ladder) must contain only positive temperatures")

    Tmin = float(np.min(Ts))
    Tmax = float(np.max(Ts))

    def _default_Tref_Tscale() -> tuple[float, float]:
        Tref = float(args.Tref) if args.Tref is not None else 0.5 * (Tmin + Tmax)
        Tscale = (
            float(args.Tscale) if args.Tscale is not None else max(Tmax - Tmin, 1.0)
        )
        return Tref, Tscale

    # --- Case A: --fit-summary-json supplied -------------------------------
    if args.fit_summary_json is not None:
        summary = load_fit_summary_json(args.fit_summary_json)
        model_name = summary["model_name"]
        param_names = summary["param_names"]
        params = summary["params"]
        Tref = summary["Tref"]
        Tscale = summary["Tscale"]

        if args.model is not None and args.model != model_name:
            raise ValueError(
                f"--model {args.model} conflicts with model {model_name} "
                f"stored in fit_summary.json"
            )

        # Any explicitly supplied Tref/Tscale/T0 must agree with the summary.
        validate_cli_against_summary(
            args, model_name, Tref, Tscale, summary["source_path"]
        )

        return (
            model_name, params, param_names, Tref, Tscale,
            "fit_summary_json", summary["source_path"],
        )

    # --- Case B: --fit-params-csv supplied ---------------------------------
    if args.fit_params_csv is not None:
        csv_path = Path(args.fit_params_csv)
        candidate_summary = csv_path.with_name("fit_summary.json")

        if candidate_summary.exists():
            # Companion summary is authoritative for model + temperature metadata.
            companion = load_fit_summary_json(str(candidate_summary))
            summary_model = companion["model_name"]
            if args.model is None:
                model_name = summary_model
            elif args.model != summary_model:
                raise ValueError(
                    f"--model {args.model} conflicts with model {summary_model} "
                    f"stored in companion fit_summary.json"
                )
            else:
                model_name = args.model

            param_names = MODEL_REGISTRY[model_name]["param_names"]
            csv_params = load_fit_params_csv(str(csv_path), model_name)

            if not np.allclose(
                np.asarray(csv_params, dtype=float),
                np.asarray(companion["params"], dtype=float),
                rtol=1e-10, atol=1e-12,
            ):
                raise ValueError(
                    f"CSV parameters {csv_params} do not match companion "
                    f"fit_summary.json parameters {companion['params']} "
                    f"({companion['source_path']})."
                )

            validate_cli_against_summary(
                args, model_name, companion["Tref"], companion["Tscale"],
                companion["source_path"],
            )
            Tref = companion["Tref"]
            Tscale = companion["Tscale"]
            validate_temperature_metadata(
                model_name, Tref, Tscale,
                f"companion fit_summary.json {companion['source_path']!r}",
            )
            print(f"Loaded companion metadata from {companion['source_path']}")
            return (
                model_name, csv_params, param_names, Tref, Tscale,
                "fit_params_csv_with_summary", companion["source_path"],
            )

        # No companion summary: preserve original CSV-only behavior.
        model_name = args.model if args.model is not None else "hs"
        if args.T0 is not None and model_name != "heat_capacity":
            raise ValueError(
                "--T0 is only valid when --model heat_capacity is used"
            )
        param_names = MODEL_REGISTRY[model_name]["param_names"]
        Tref, Tscale = _default_Tref_Tscale()
        if model_name == "heat_capacity" and args.T0 is not None:
            Tref = float(args.T0)
        csv_params = load_fit_params_csv(str(csv_path), model_name)
        validate_temperature_metadata(
            model_name, Tref, Tscale, "CSV-only pathway (CLI/default Tref/Tscale)"
        )
        return (
            model_name, csv_params, param_names, Tref, Tscale,
            "fit_params_csv", None,
        )

    # Resolve model for the remaining (non-CSV, non-summary) cases.
    model_name = args.model if args.model is not None else "hs"
    if args.T0 is not None and model_name != "heat_capacity":
        raise ValueError("--T0 is only valid when --model heat_capacity is used")
    param_names = MODEL_REGISTRY[model_name]["param_names"]
    Tref, Tscale = _default_Tref_Tscale()
    if model_name == "heat_capacity" and args.T0 is not None:
        Tref = float(args.T0)

    # --- Case C: --params supplied -----------------------------------------
    if args.params is not None:
        params = parse_params_string(args.params)
        parameter_source = "params_cli"
        source_desc = "--params"
    # --- Case D: no explicit source ----------------------------------------
    elif model_name == "hs":
        # Backward compatibility: old --dh/--ds flags define h and s.
        params = [args.dh, args.ds]
        parameter_source = "legacy_dh_ds"
        source_desc = "legacy --dh/--ds"
    else:
        raise ValueError(
            f"Model {model_name!r} requires one of --params, --fit-params-csv, "
            f"or --fit-summary-json. Expected parameters: {param_names}"
        )

    params = validate_model_params(model_name, params, source_desc)
    validate_temperature_metadata(
        model_name, Tref, Tscale, f"{source_desc} (CLI/default Tref/Tscale)"
    )

    return model_name, params, param_names, Tref, Tscale, parameter_source, None


def attach_model_metadata(
    dist: dict,
    model_name: str,
    param_names: list[str],
    model_params: list[float],
    Tref: float,
    Tscale: float,
    parameter_source: str | None = None,
    fit_summary_json: str | None = None,
) -> dict:
    """Inject contact-bias model metadata into a distributions dict in place.

    The existing metadata keys (model_name, param_names, model_params, Tref,
    Tscale) are preserved unchanged.  Optional provenance keys parameter_source
    and fit_summary_json are added when supplied.  The model's potential class
    (``potential_kind``) and, for contact-quadratic models, the curvature
    normalization (``quadratic_normalization``) are recorded so consumers can
    tell whether the m^2/(2N) term was part of the sampled potential.

    Additively, every distributions file also carries the exact potential that
    was sampled (``potential_definition``), the normalization the chain length
    served (``potential_normalization``, "" when N was not needed) and the
    reference contact number (``m_ref``).  For the saturating-cooperative model
    the two shape parameters are additionally written out by name (``A0``,
    ``q_sat``), mirroring the fitter's outputs, so a consumer never has to know
    the registry parameter order to read them back.
    """
    dist["model_name"] = model_name
    dist["param_names"] = np.array(param_names)
    dist["model_params"] = np.array(model_params, dtype=float)
    dist["Tref"] = float(Tref)
    dist["Tscale"] = float(Tscale)
    spec = MODEL_REGISTRY[model_name]
    dist["potential_kind"] = str(spec["potential_kind"])
    # Stored as a string ("" for linear models, which have no curvature
    # normalization) so the distributions .npz never needs allow_pickle; the
    # run summary JSON keeps the human-readable null.
    dist["quadratic_normalization"] = str(spec["quadratic_normalization"] or "")
    dist["potential_definition"] = str(spec["potential_definition"])
    dist["potential_normalization"] = str(spec["potential_normalization"] or "")
    dist["m_ref"] = int(spec["m_ref"])
    dist["configuration_dependent"] = bool(spec["configuration_dependent"])
    dist["state_observable"] = str(spec["state_observable"])
    if str(spec["potential_kind"]) in {
        "saturating_cooperative", "local_coordination_saturation"
    }:
        A0, q_sat = validated_saturating_params(model_params)
        dist["A0"] = float(A0)
        dist["q_sat"] = float(q_sat)
    if parameter_source is not None:
        dist["parameter_source"] = str(parameter_source)
    if fit_summary_json is not None:
        dist["fit_summary_json"] = str(fit_summary_json)
    return dist


def attach_run_metadata(
    dist: dict,
    *,
    seed: int,
    N: int,
    steps_per_swap: int,
    n_cycles: int,
    burnin_frac: float,
    n_workers: int,
    kappa_bend: float = 0.0,
    fit_chain_length: int | None = None,
) -> dict:
    """Inject simulation provenance into a distributions dict in place.

    Adds run/seed metadata, the bending-penalty metadata, and the model API
    version without removing or altering any existing canonical or
    model-metadata keys.  ``N``/``n_beads`` is the RUNTIME chain length actually
    used in the m^2/(2N) normalization; ``fit_chain_length`` records the (possibly
    different) chain length the model was fit at, or None when unknown -- both are
    kept so a contact-quadratic model transferred across chain lengths is fully
    traceable.
    """
    dist["seed"] = int(seed)
    # N is preserved for backward compatibility and means the number of beads.
    dist["N"] = int(N)
    dist["n_beads"] = int(N)
    dist["n_steps"] = int(N) - 1
    dist["steps_per_swap"] = int(steps_per_swap)
    dist["n_cycles"] = int(n_cycles)
    dist["burnin_frac"] = float(burnin_frac)
    dist["n_workers"] = int(n_workers)
    dist["model_api_version"] = int(MODEL_API_VERSION)
    dist["schema_version"] = int(SCHEMA_VERSION)
    dist["kappa_bend"] = float(kappa_bend)
    dist["bending_enabled"] = bool(float(kappa_bend) != 0.0)
    dist["bend_definition"] = BEND_DEFINITION
    # -1 is the "not recorded" sentinel (matches the fitter's fit_results.npz) so
    # the distributions .npz stays free of pickled object arrays; the run summary
    # JSON keeps None.  Runtime N is always dist["N"]/dist["n_beads"].
    dist["fit_chain_length"] = int(-1 if fit_chain_length is None else fit_chain_length)
    return dist


def temperature_bias_arrays(
    Ts: np.ndarray, model_name: str, params, Tref: float, Tscale: float,
) -> dict:
    """Per-temperature reduced bias b(T), coupling K(T)=-b(T), weight q=exp(K).

    These are model-independent bookkeeping quantities used downstream; they do
    not assume the constant-(h, s) interpretation.  The linear coefficient b(T)
    is also exposed as ``linear_coefficient_by_temperature`` and, for the
    contact-quadratic models, the curvature coefficient kappa(T) (coefficient of
    m^2/(2N)) as ``quadratic_coefficient_by_temperature`` -- 0 for linear models,
    and also 0 for saturating_cooperative_contact, which has no m^2/(2N) term at
    all (its cooperative attraction is written in q = m/N and does not reduce to
    a curvature coefficient; read ``potential_definition`` for that model).
    ``reduced_bias_by_temperature`` is retained unchanged as the historical name.
    """
    Ts = np.asarray(Ts, dtype=float)
    b = np.array([reduced_bias(model_name, params, float(T), Tref, Tscale)
                  for T in Ts], dtype=float)
    kappa = np.array([quadratic_bias(model_name, params, float(T), Tref, Tscale)
                      for T in Ts], dtype=float)
    K = -b
    # K is authoritative.  q = exp(K) can overflow to +inf for large couplings;
    # keep the inf as a sentinel (serialized as null in JSON via _json_safe) and
    # warn rather than silently producing a misleading finite value.
    with np.errstate(over="ignore"):
        q = np.exp(K)
    if not np.all(np.isfinite(q)):
        n_overflow = int(np.count_nonzero(~np.isfinite(q)))
        print(
            f"  [warning] contact weight q=exp(K) overflowed for {n_overflow} "
            f"temperature(s); K is authoritative, q stored as inf/null."
        )
    return {
        "reduced_bias_by_temperature": b,
        "linear_coefficient_by_temperature": b,
        "quadratic_coefficient_by_temperature": kappa,
        "coupling_K_by_temperature": K,
        "contact_weight_q_by_temperature": q,
    }


def attach_structural_metadata(
    dist: dict,
    *,
    Ts: np.ndarray,
    model_name: str,
    params,
    Tref: float,
    Tscale: float,
    structural_stride: int,
    bin_defs: dict,
    save_configurations: bool,
    configuration_path: str | None,
    snapshot_stride: int,
    snapshot_start_cycle: int,
) -> dict:
    """Inject structural-analysis provenance into a distributions dict in place.

    All additive; existing canonical keys are untouched.  The bin definitions
    are stored as a JSON string (never a pickled object array).
    """
    bias = temperature_bias_arrays(Ts, model_name, params, Tref, Tscale)
    dist.update(bias)
    dist["structural_stride"] = int(structural_stride)
    dist["snapshot_stride"] = int(snapshot_stride)
    dist["snapshot_start_cycle"] = int(snapshot_start_cycle)
    dist["save_configurations"] = bool(save_configurations)
    dist["configuration_path"] = (
        str(configuration_path) if configuration_path else ""
    )
    dist["structural_bin_definitions"] = json.dumps(bin_defs)
    return dist


def _git_commit() -> str:
    """Best-effort current git commit hash, or 'unknown'."""
    try:
        import subprocess
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=_os.path.dirname(_os.path.abspath(__file__)),
            capture_output=True, text=True, timeout=5,
        )
        if out.returncode == 0:
            return out.stdout.strip() or "unknown"
    except Exception:
        pass
    return "unknown"


def _file_sha256(path: str | None) -> str:
    """SHA-256 of a file, or 'unknown' when unavailable."""
    if not path:
        return "unknown"
    try:
        import hashlib
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return "unknown"


def _package_versions() -> dict:
    versions = {"numpy_version": np.__version__}
    try:
        import h5py as _h5
        versions["h5py_version"] = _h5.__version__
    except Exception:
        versions["h5py_version"] = "unknown"
    return versions


def _json_safe(obj):
    """Recursively convert NumPy scalars/arrays to plain Python for json.dump."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_json_safe(v) for v in obj.tolist()]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        value = float(obj)
        return value if math.isfinite(value) else None
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def save_run_summary(summary: dict, path: str) -> str:
    """Write the REMD run-summary JSON (NumPy-safe)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(_json_safe(summary), fh, indent=2, allow_nan=False)
    print(f"Saved {path}")
    return path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Self-contained REMD for lattice polymer with T-dependent Hamiltonian.",
    )
    ap.add_argument("--N",              type=int,   default=44,     help="chain length")
    ap.add_argument("--Tmin",           type=float, default=280.0,   help="lowest temperature")
    ap.add_argument("--Tmax",           type=float, default=360.0,   help="highest temperature")
    ap.add_argument("--nT",             type=int,   default=30,       help="number of replicas")
    ap.add_argument("--steps-per-swap", type=int,   default=500,     help="local MC steps per replica per swap cycle")
    ap.add_argument("--n-cycles",       type=int,   default=4000,    help="number of swap cycles")
    ap.add_argument("--dh",             type=float, default=312.109,  help="contact enthalpy dh; used as h when --model hs and --params/--fit-params-csv are not supplied")
    ap.add_argument("--ds",             type=float, default=1.23278, help="contact entropy ds; used as s when --model hs and --params/--fit-params-csv are not supplied")
    ap.add_argument("--seed",           type=int,   default=42,      help="RNG seed")
    ap.add_argument("--out-prefix",     type=str,   default="remd_out", help="prefix for all output files")
    ap.add_argument("--rg-bins",        type=int,   default=64,      help="bins for P(Rg) histograms")
    ap.add_argument("--kappa-bend",     dest="kappa_bend", type=float, default=None,
                    help="fixed reduced bending penalty: u_bend = kappa_bend * n_bend "
                         "(n_bend = number of 90-degree turns). Applies to local moves "
                         "only; it is temperature-independent and cancels in the swap "
                         "criterion. When --fit-summary-json is used the penalty is "
                         "taken from the summary (legacy summaries count as 0) and this "
                         "flag, if given, must match it. Otherwise defaults to 0 = "
                         "original behaviour.")
    ap.add_argument("--reptation-fraction", dest="reptation_fraction", type=float, default=0.0,
                    help="per-step probability of a reptation (slithering-snake) proposal, "
                         "in [0, 1). 0 (default) = the historical pivot/crankshaft/end sweep, "
                         "bit for bit. Speeds up collapsed long chains; e.g. 0.25-0.5.")
    ap.add_argument("--burnin-frac",    type=float, default=0.7,     help="fraction of trajectory to discard as burnin")
    ap.add_argument("--n-workers",      type=int,   default=6,       help="parallel workers for local sweeps (1 = serial)")
    ap.add_argument(
        "--kernel", choices=list(SAMPLER_KERNELS), default="auto",
        help=("local-sweep implementation: 'numba' (compiled, bit-identical to "
              "'python'), 'python' (reference), or 'auto' = numba when it imports "
              "and passes a start-up lockstep self-check against python, else python. "
              "The sampled trajectory does not depend on this choice."),
    )
    ap.add_argument(
        "--rng-scheme", dest="rng_scheme", choices=list(RNG_SCHEMES), default="auto",
        help=("random-number stream of the local sweeps: 'auto' = historical "
              "behaviour (one global stream with --n-workers 1; per-cycle, per-lane "
              "seeds with more workers); 'per-lane' = the worker-mode seeding even "
              "with --n-workers 1, so a 1-core run reproduces an --n-workers >= 2 "
              "run exactly (use this to move multi-core runs onto one core)."),
    )
    ap.add_argument(
        "--rg-scale", type=float, default=1.0,
        help=(
            "Scale factor for reporting/outputting Rg. "
            "Rg_output = rg_scale * Rg_lattice. Default 1.0 preserves lattice units."
        ),
    )
    ap.add_argument(
        "--model",
        type=str,
        default=None,
        choices=list(MODEL_REGISTRY.keys()),
        help=(
            "Contact-bias model b(T). If --fit-summary-json is supplied, the "
            "model is loaded from the summary (and --model, if given, must "
            "match it). Otherwise the default model is hs, which preserves the "
            "old --dh/--ds behavior."
        ),
    )
    ap.add_argument(
        "--fit-summary-json",
        type=str,
        default=None,
        dest="fit_summary_json",
        help=(
            "Load the fitted model, parameters, Tref, and Tscale directly from "
            "fit_summary.json produced by fit_lattice_contact_model.py. "
            "This is the preferred input for hs_quadratic, poly2, poly3, and "
            "heat_capacity models."
        ),
    )
    ap.add_argument(
        "--params",
        type=str,
        default=None,
        help=(
            "Comma-separated model parameters in the order expected by --model. "
            "Examples: hs='h,s', tc_scale='A,Tc', poly2='a0,a1,a2'. "
            "If omitted for hs, --dh and --ds are used."
        ),
    )
    ap.add_argument(
        "--fit-params-csv",
        type=str,
        default=None,
        dest="fit_params_csv",
        help=(
            "Load fitted parameters from fit_params.csv. If a companion "
            "fit_summary.json exists in the same directory, the model, Tref, "
            "Tscale, and heat-capacity T0 are inferred and validated automatically."
        ),
    )
    ap.add_argument(
        "--Tref",
        type=float,
        default=None,
        help=(
            "Reference temperature for polynomial models x=(T-Tref)/Tscale. "
            "Default: midpoint of the REMD temperature range."
        ),
    )
    ap.add_argument(
        "--Tscale",
        type=float,
        default=None,
        help="Scale for x=(T-Tref)/Tscale. Default: Tmax-Tmin.",
    )
    ap.add_argument(
        "--T0",
        type=float,
        default=None,
        help=(
            "Reference temperature T0 for heat_capacity model. "
            "Overrides Tref for heat_capacity only."
        ),
    )
    temp_group = ap.add_mutually_exclusive_group()
    temp_group.add_argument(
        "--temps-from-npz",
        type=str,
        default=None,
        dest="temps_from_npz",
        help=(
            "Load the exact REMD temperature ladder from an NPZ file. "
            "The loader checks keys 'temps' and then 'Ts'. "
            "When supplied, this overrides Tmin, Tmax, and nT."
        ),
    )
    temp_group.add_argument(
        "--temps",
        type=str,
        default=None,
        help="Explicit comma-separated temperature ladder.",
    )
    ap.add_argument(
        "--no-plots",
        action="store_true",
        dest="no_plots",
        help="Skip all plot generation (CSV and NPZ outputs are still written).",
    )
    ap.add_argument(
        "--run-summary-json",
        type=str,
        default=None,
        dest="run_summary_json",
        help=(
            "Optional path for the REMD run summary JSON. "
            "Default: <out-prefix>_run_summary.json."
        ),
    )
    ap.add_argument("--timing",         action="store_true",         help="print sweep/swap/total wall times")
    ap.add_argument("--quick-test",     action="store_true",         help="run smoke-test and exit")

    # --- Optional convergence/mixing diagnostics (off by default) -----------
    ap.add_argument(
        "--diagnostics", action="store_true", dest="diagnostics",
        help=(
            "Compute and save REMD convergence/mixing diagnostics "
            "(walker round trips, ESS/autocorrelation, drift, block stability). "
            "Off by default; canonical outputs are unchanged either way."
        ),
    )
    ap.add_argument(
        "--diagnostic-trajectories", action="store_true",
        dest="diagnostic_trajectories",
        help=(
            "Also save post-burn-in C/Rg/E and walker temperature-index traces "
            "to <out-prefix>_diagnostic_trajectories.npz (enables cross-seed "
            "Rhat downstream). Requires --diagnostics."
        ),
    )
    ap.add_argument("--diag-n-blocks", type=int, default=DEFAULT_DIAG_N_BLOCKS,
                    dest="diag_n_blocks",
                    help="number of blocks for block-mean stability")
    ap.add_argument("--diag-min-round-trips", type=int,
                    default=DEFAULT_DIAG_THRESHOLDS["min_round_trips"],
                    dest="diag_min_round_trips",
                    help="warn if total low->high->low round trips is below this")
    ap.add_argument("--diag-min-temp-coverage", type=float,
                    default=DEFAULT_DIAG_THRESHOLDS["min_temp_coverage"],
                    dest="diag_min_temp_coverage",
                    help="warn if any walker visits less than this fraction of T")
    ap.add_argument("--diag-min-ess", type=float,
                    default=DEFAULT_DIAG_THRESHOLDS["min_ess"],
                    dest="diag_min_ess",
                    help="warn if any lane/observable ESS is below this")
    ap.add_argument("--diag-max-drift", type=float,
                    default=DEFAULT_DIAG_THRESHOLDS["max_drift"],
                    dest="diag_max_drift",
                    help="warn if |early-late drift|/std exceeds this")
    ap.add_argument("--diag-min-swap-rate", type=float,
                    default=DEFAULT_DIAG_THRESHOLDS["min_swap_rate"],
                    dest="diag_min_swap_rate",
                    help="warn if any adjacent swap rate is below this")
    ap.add_argument("--diag-min-structural-samples", type=int,
                    default=DEFAULT_DIAG_THRESHOLDS["min_structural_samples"],
                    dest="diag_min_structural_samples",
                    help="warn if post-burn-in structural samples is below this")
    ap.add_argument("--diag-min-state-changing-move-rate", type=float,
                    default=DEFAULT_DIAG_THRESHOLDS["min_state_changing_move_rate"],
                    dest="diag_min_state_changing_move_rate",
                    help=("warn if a lane's state-changing local-move acceptance "
                          "rate (null moves excluded) is below this"))

    # --- Structural observables (opt-in; off by default) --------------------
    ap.add_argument(
        "--structural-observables", action="store_true",
        dest="structural_observables",
        help=(
            "Enable online contact-map-derived structural observables "
            "(m_long_fixed, m_global_scaled, S_max, largest-component fraction) "
            "recorded every --structural-stride cycles. OFF by default: ordinary "
            "REMD records only cheap scalars (m, Rg, Rg2, Ree2) every cycle and "
            "leaves full motif analysis to the offline extractor, which reads "
            "the authoritative saved coordinates."
        ),
    )
    ap.add_argument(
        "--structural-stride", type=int, default=1, dest="structural_stride",
        help=(
            "Record contact-map-derived structural observables every this many "
            "cycles (requires --structural-observables). A value of 0 disables "
            "structural observables. Default 1."
        ),
    )
    ap.add_argument(
        "--save-m-r-trajectories", action="store_true", dest="save_m_r_trajectories",
        help=(
            "Retain and persist the full per-sample m_r contour-separation "
            "vectors to the diagnostic-trajectories NPZ (requires "
            "--structural-observables and --diagnostic-trajectories). Off by "
            "default to avoid retaining large m_r histories in memory; the saved "
            "coordinates remain the authoritative source for offline motifs."
        ),
    )
    ap.add_argument(
        "--structural-bins-json", type=str, default=None,
        dest="structural_bins_json",
        help=(
            "Path to a JSON file overriding the fixed/scaled contour-separation "
            "bin definitions (keys: fixed.short_fixed.r_min/r_max, "
            "fixed.medium_fixed.r_min, fixed.long_threshold_fixed, "
            "scaled.local_max_ratio, scaled.meso_max_ratio)."
        ),
    )

    # --- Streaming coordinate snapshots (Phase 5; opt-in) -------------------
    ap.add_argument(
        "--save-configurations", action="store_true", dest="save_configurations",
        help=(
            "Stream per-cycle coordinate snapshots to a chunked HDF5 file "
            "(requires h5py). Off by default."
        ),
    )
    ap.add_argument(
        "--configuration-path", type=str, default=None, dest="configuration_path",
        help="Output path for snapshots. Default: <out-prefix>_configurations.h5",
    )
    ap.add_argument(
        "--snapshot-stride", type=int, default=1, dest="snapshot_stride",
        help="Save a coordinate snapshot every this many cycles. Default 1.",
    )
    ap.add_argument(
        "--snapshot-start-cycle", type=int, default=0, dest="snapshot_start_cycle",
        help="First cycle (0-based) eligible for snapshotting. Default 0.",
    )
    ap.add_argument(
        "--snapshot-flush-interval", type=int, default=50,
        dest="snapshot_flush_interval",
        help="Flush the HDF5 file every this many snapshots. Default 50.",
    )
    ap.add_argument(
        "--overwrite-configurations", action="store_true",
        dest="overwrite_configurations",
        help="Overwrite an existing configuration HDF5 file instead of failing.",
    )
    args = ap.parse_args()

    # Phase 11.3: refuse to begin a simulation when the authoritative JSON
    # definitions and the compatibility constants disagree.
    import isaw_schema as _sch
    _sch.check_definitions_consistency()

    if args.N < 3:
        raise ValueError("--N must be >= 3")
    if args.steps_per_swap < 1:
        raise ValueError("--steps-per-swap must be >= 1")
    if args.n_cycles < 1:
        raise ValueError("--n-cycles must be >= 1")
    if args.rg_bins < 1:
        raise ValueError("--rg-bins must be >= 1")
    if args.n_workers < 1:
        raise ValueError("--n-workers must be >= 1")
    if not (0.0 <= args.burnin_frac < 1.0):
        raise ValueError("--burnin-frac must be in [0, 1)")
    validate_reptation_fraction(args.reptation_fraction)
    if not math.isfinite(args.rg_scale) or args.rg_scale <= 0:
        raise ValueError("--rg-scale must be finite and positive")
    # --kappa-bend (default None) is validated and reconciled against any fit
    # summary by resolve_kappa_bend, after the model parameters are resolved.
    if args.diagnostic_trajectories and not args.diagnostics:
        raise ValueError("--diagnostic-trajectories requires --diagnostics")
    if args.diagnostics and args.diag_n_blocks < 1:
        raise ValueError("--diag-n-blocks must be >= 1")
    if args.structural_stride < 0:
        raise ValueError("--structural-stride must be >= 0 (0 disables)")
    # --structural-stride 0 disables structural observables entirely.
    structural_observables = bool(args.structural_observables) and args.structural_stride >= 1
    structural_stride_eff = max(1, int(args.structural_stride))
    if args.save_m_r_trajectories:
        if not structural_observables:
            raise ValueError(
                "--save-m-r-trajectories requires --structural-observables and "
                "--structural-stride >= 1"
            )
        if not args.diagnostic_trajectories:
            raise ValueError(
                "--save-m-r-trajectories requires --diagnostic-trajectories "
                "(m_r vectors are persisted into that NPZ)"
            )
    if args.save_configurations:
        if args.snapshot_stride < 1:
            raise ValueError("--snapshot-stride must be >= 1")
        if args.snapshot_start_cycle < 0:
            raise ValueError("--snapshot-start-cycle must be >= 0")
        if args.snapshot_flush_interval < 1:
            raise ValueError("--snapshot-flush-interval must be >= 1")
        if args.snapshot_start_cycle >= args.n_cycles:
            raise ValueError(
                f"--snapshot-start-cycle ({args.snapshot_start_cycle}) >= "
                f"--n-cycles ({args.n_cycles}) would write an empty snapshot "
                f"file; lower the start cycle or omit --save-configurations."
            )
        if not cio.h5py_available():
            raise RuntimeError(
                "--save-configurations requires the 'h5py' package, which is "
                "not installed. Install h5py or drop --save-configurations."
            )
    elif args.configuration_path is not None:
        raise ValueError(
            "--configuration-path requires --save-configurations"
        )

    if args.quick_test:
        run_quick_test()
        return

    # Standalone runs should be able to use a nested output prefix without
    # requiring the caller to create the directory first. The suite already
    # creates it, so this is harmless there.
    Path(args.out_prefix).parent.mkdir(parents=True, exist_ok=True)

    # Temperature ladder resolution: --temps-from-npz > --temps > linspace.
    if args.temps_from_npz is not None:
        Ts = load_temperatures_from_npz(args.temps_from_npz)
        temp_source = f"npz:{args.temps_from_npz}"
    elif args.temps is not None:
        Ts = validate_temperature_ladder(
            np.array(parse_params_string(args.temps), dtype=float)
        )
        temp_source = "cli:--temps"
    else:
        if args.nT < 2:
            raise ValueError("--nT must be >= 2")
        if not math.isfinite(args.Tmin) or not math.isfinite(args.Tmax):
            raise ValueError("Temperatures must be finite")
        if args.Tmin <= 0 or args.Tmax <= 0:
            raise ValueError("Temperatures must be positive")
        if args.Tmax <= args.Tmin:
            raise ValueError("--Tmax must be greater than --Tmin")
        Ts = np.linspace(args.Tmin, args.Tmax, args.nT)
        temp_source = "linspace"

    nT = len(Ts)
    Tmin_resolved, Tmax_resolved = float(Ts.min()), float(Ts.max())
    diffs = np.diff(Ts)
    temperature_uniform = bool(nT >= 2 and np.allclose(diffs, diffs[0]))
    total_steps = args.steps_per_swap * args.n_cycles
    print(
        f"Temperature ladder ({temp_source}): {nT} replicas, "
        f"min={Tmin_resolved:.6g}, max={Tmax_resolved:.6g}, "
        f"uniform={temperature_uniform}"
    )

    (
        model_name, model_params, param_names, Tref, Tscale,
        parameter_source, fit_summary_json,
    ) = resolve_model_params(args, Ts)

    # The sampler implements the full generic contact potential
    # u_contact(m,T;N) = b(T)*m + kappa(T)*m^2/(2N) (plus the fixed bending
    # penalty), so both linear and contact-quadratic models are sampled exactly.
    # The contact-quadratic models normalize their curvature by the RUNTIME chain
    # length; require it to be present and valid here so the m^2/(2N) term is
    # well defined (linear models return N unchanged / accept None).
    validate_chain_length(model_name, args.N)

    # Resolve the fixed reduced bending penalty.  A fit summary (when used) is
    # authoritative: re-read it for kappa_bend -- the file was already validated
    # by resolve_model_params, so this second read only extracts the penalty and
    # cross-checks any CLI --kappa-bend.  Without a summary the CLI value applies
    # (default 0.0).  kappa_bend > 0 enables bending; there is no separate flag.
    fit_chain_length = None
    if fit_summary_json is not None:
        _summary = load_fit_summary_json(fit_summary_json)
        summary_kappa = _summary["kappa_bend"]
        # Chain length the model was fit at (None for legacy summaries).  This
        # is provenance and a mismatch is permitted.  Scalar nonlinear models
        # use runtime --N in their normalization; the local coordination model
        # instead uses q_i=k_i/2, which is independent of chain length.
        fit_chain_length = _summary["fit_chain_length"]
        kappa_bend = resolve_kappa_bend(
            args.kappa_bend, summary_kappa, True, source=fit_summary_json)
    else:
        kappa_bend = resolve_kappa_bend(args.kappa_bend, None, False)
    bending_enabled = bool(kappa_bend != 0.0)
    _model_spec = MODEL_REGISTRY[model_name]
    if (
        fit_chain_length is not None
        and int(fit_chain_length) != int(args.N)
        and _model_spec["potential_kind"] != "linear"
    ):
        if bool(_model_spec["configuration_dependent"]):
            print(
                f"  [note] model {model_name} fit at chain length "
                f"{fit_chain_length} is being run at N={int(args.N)}; its "
                "per-monomer q_i=k_i/2 definition and fitted parameters are "
                "unchanged. Both chain lengths are recorded in the run summary."
            )
        else:
            _norm = _model_spec["potential_normalization"] or "normalization"
            print(
                f"  [note] model {model_name} (nonlinear in m) fit at chain length "
                f"{fit_chain_length} is being run at N={int(args.N)}; the runtime N "
                f"is used in {_norm}. Both are recorded in the run summary."
            )

    print(
        f"REMD: {nT} replicas, T in [{Tmin_resolved:.6g}, {Tmax_resolved:.6g}], "
        f"{args.n_cycles} cycles x {args.steps_per_swap} steps = {total_steps} steps/replica"
    )
    print(f"Model: {model_name} — {MODEL_REGISTRY[model_name]['description']}")
    if str(MODEL_REGISTRY[model_name]["potential_kind"]) in {
        "saturating_cooperative", "local_coordination_saturation"
    }:
        print(f"Potential: {MODEL_REGISTRY[model_name]['potential_definition']}")
        print(f"m_ref = {int(MODEL_REGISTRY[model_name]['m_ref'])}")
    print(f"Parameter source: {parameter_source}")
    if fit_summary_json is not None:
        print(f"Fit summary: {fit_summary_json}")
    print(f"Bending penalty: kappa_bend = {kappa_bend:g} "
          f"({'enabled' if bending_enabled else 'disabled'}; {BEND_DEFINITION})")
    if args.reptation_fraction > 0.0:
        print(f"Reptation moves: fraction {args.reptation_fraction:g} of local steps")
    print("Parameters:")
    for name, val in zip(param_names, model_params):
        print(f"  {name} = {val:.8g}")
    if model_name == "heat_capacity":
        print(f"T0 = {Tref:.8g}")
        print(f"Tscale = {Tscale:.8g}")
    else:
        print(f"Tref = {Tref:.8g}, Tscale = {Tscale:.8g}")
    if model_name == "hs" and abs(model_params[1]) > 1e-15:
        print(f"Derived Tc = {model_params[0] / model_params[1]:.8g}")
    elif model_name == "tc_scale":
        print(f"Tc = {model_params[1]:.8g}")

    # Contour-separation bin definitions (two independent schemes; optional
    # JSON override of either).  Both the requested override and the resolved
    # definitions are recorded in the run summary for provenance.
    requested_bin_definitions = None
    # Phase 11.2: default runtime bin definitions come from the authoritative
    # project-definitions JSON (via isaw_schema), not the compatibility fallback
    # constants in isaw_contact_observables.  A consistency check at CLI entry
    # (below, in the ladder-resolution block) refuses to run when they diverge.
    import isaw_schema as _sch
    fixed_defs = _sch.get_fixed_bin_definitions()
    scaled_defs = _sch.get_scaled_bin_definitions()
    if args.structural_bins_json is not None:
        with open(args.structural_bins_json, encoding="utf-8") as fh:
            override = json.load(fh)
        requested_bin_definitions = override
        if "fixed" in override:
            fixed_defs.update(override["fixed"])
        if "scaled" in override:
            scaled_defs.update(override["scaled"])
    bin_check = ico.validate_bin_definitions(int(args.N), fixed_defs, scaled_defs)
    for msg in bin_check["warnings"]:
        print(f"  [bin warning] {msg}")
    bin_defs = ico.project_bin_definitions(int(args.N))
    bin_defs["fixed"] = fixed_defs
    bin_defs["scaled"] = scaled_defs
    # Phase 13: the default bins are JSON-sourced (via isaw_schema), so label
    # them accordingly -- NOT "module_default" (which would misattribute the
    # authoritative JSON definitions to the compatibility constants).
    bin_defs["bin_definition_source"] = (
        "cli_override" if requested_bin_definitions is not None
        else _sch.PROV_JSON)

    # Optional streaming coordinate-snapshot writer (opt-in).
    snapshot_writer = None
    configuration_path = None
    if args.save_configurations:
        configuration_path = (
            args.configuration_path
            if args.configuration_path is not None
            else f"{args.out_prefix}_configurations.h5"
        )
        import socket as _socket
        snap_meta = {
            "schema_version": int(cio.SNAPSHOT_SCHEMA_VERSION),
            "run_id": Path(args.out_prefix).name,
            "n_beads": int(args.N),
            "n_steps": int(args.N) - 1,
            "seed": int(args.seed),
            "model_name": model_name,
            "param_names": list(param_names),
            "model_params": [float(v) for v in model_params],
            "Tref": float(Tref),
            "Tscale": float(Tscale),
            "temperatures": [float(t) for t in Ts],
            "temperature_source": temp_source,
            "rg_scale": float(args.rg_scale),
            "steps_per_swap": int(args.steps_per_swap),
            "n_cycles": int(args.n_cycles),
            "burnin_frac": float(args.burnin_frac),
            "n_workers": int(args.n_workers),
            "structural_observables_enabled": bool(structural_observables),
            "structural_stride": int(structural_stride_eff),
            "snapshot_stride": int(args.snapshot_stride),
            "snapshot_start_cycle": int(args.snapshot_start_cycle),
            "snapshot_flush_interval": int(args.snapshot_flush_interval),
            # Hamiltonian provenance describing the potential actually sampled.
            # The fixed bending penalty and the contact-potential contract
            # (potential_kind, the exact definition, and whatever normalization
            # the chain length served) are recorded, with the fit-time chain
            # length kept alongside the runtime n_beads.  Follows the multichain
            # snapshot metadata conventions.
            "kappa_bend": float(kappa_bend),
            "bending_enabled": bool(bending_enabled),
            "bend_definition": BEND_DEFINITION,
            "potential_kind": str(MODEL_REGISTRY[model_name]["potential_kind"]),
            "quadratic_normalization": (
                str(MODEL_REGISTRY[model_name]["quadratic_normalization"])
                if MODEL_REGISTRY[model_name]["quadratic_normalization"] is not None
                else "null"),
            "potential_definition": str(
                MODEL_REGISTRY[model_name]["potential_definition"]),
            "potential_normalization": (
                str(MODEL_REGISTRY[model_name]["potential_normalization"])
                if MODEL_REGISTRY[model_name]["potential_normalization"] is not None
                else "null"),
            "m_ref": int(MODEL_REGISTRY[model_name]["m_ref"]),
            "fit_chain_length": (
                int(fit_chain_length) if fit_chain_length is not None else "null"),
            "fixed_bin_definitions": json.dumps(fixed_defs),
            "scaled_bin_definitions": json.dumps(scaled_defs),
            "structural_bin_definitions": bin_defs,
            "command_line": " ".join(_sys.argv),
            "python_version": _sys.version.split()[0],
            "hostname": _socket.gethostname(),
            "git_commit": _git_commit(),
            "start_time": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime()),
            "end_time": "unknown",
            "input_fit_summary_path": str(fit_summary_json) if fit_summary_json else "unknown",
            "input_fit_summary_sha256": _file_sha256(fit_summary_json),
        }
        snap_meta.update(_package_versions())
        snap_meta.update(
            {k: [float(v) for v in arr] for k, arr in
             temperature_bias_arrays(Ts, model_name, model_params,
                                     Tref, Tscale).items()}
        )
        snapshot_writer = SnapshotWriter(
            configuration_path,
            n_beads=int(args.N), n_temperatures=int(nT),
            metadata=snap_meta,
            flush_interval=int(args.snapshot_flush_interval),
            overwrite=bool(args.overwrite_configurations),
        )

    diag_store: dict = {}
    t_run_start = time.perf_counter()
    try:
        replicas, swap_props, swap_accs = run_remd(
            N=args.N, Ts=Ts,
            steps_per_swap=args.steps_per_swap,
            n_cycles=args.n_cycles,
            model_name=model_name, params=model_params,
            Tref=Tref, Tscale=Tscale,
            seed=args.seed, verbose=True,
            n_workers=args.n_workers,
            timing=args.timing,
            diagnostics=args.diagnostics,
            diag_store=diag_store,
            structural_observables=structural_observables,
            structural_stride=structural_stride_eff,
            save_m_r=bool(args.save_m_r_trajectories),
            bin_defs=bin_defs,
            snapshot_writer=snapshot_writer,
            snapshot_stride=int(args.snapshot_stride),
            snapshot_start_cycle=int(args.snapshot_start_cycle),
            kappa_bend=float(kappa_bend),
            kernel=str(args.kernel),
            rng_scheme=str(args.rng_scheme),
            reptation_fraction=float(args.reptation_fraction),
        )
        # Mark the snapshot file complete ONLY after run_remd returns normally.
        if snapshot_writer is not None:
            snapshot_writer.update_metadata({
                "end_time": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime()),
            })
            snapshot_writer.mark_complete()
    finally:
        if snapshot_writer is not None:
            snapshot_writer.close()
    wall_time_seconds = time.perf_counter() - t_run_start
    if snapshot_writer is not None:
        print(
            f"Saved {configuration_path} "
            f"({snapshot_writer.n_snapshots} snapshots)"
        )

    print("\nSwap acceptance rates by pair:")
    swap_rates = []
    for k in range(len(swap_props)):
        rate = (
            float(swap_accs[k] / swap_props[k])
            if swap_props[k] > 0 else float("nan")
        )
        swap_rates.append(float(rate))
        rate_text = f"{rate:.3f}" if math.isfinite(rate) else "n/a"
        print(
            f"  T={Ts[k]:.1f} <-> T={Ts[k+1]:.1f}  "
            f"{swap_accs[k]}/{swap_props[k]} = {rate_text}"
        )

    results = compute_statistics(
        replicas, burnin_frac=args.burnin_frac, rg_scale=args.rg_scale
    )
    local_acceptance_rates = [float(r["local_acc_rate"]) for r in results]
    legacy_local_acceptance_rates = list(local_acceptance_rates)
    state_changing_acceptance_rates = [
        float(r["state_changing_acceptance_rate"]) for r in results]
    dist    = build_distributions(
        replicas, rg_bins=args.rg_bins, burnin_frac=args.burnin_frac,
        rg_scale=args.rg_scale,
    )
    attach_model_metadata(
        dist, model_name, param_names, model_params, Tref, Tscale,
        parameter_source=parameter_source, fit_summary_json=fit_summary_json,
    )
    attach_run_metadata(
        dist,
        seed=args.seed, N=args.N,
        steps_per_swap=args.steps_per_swap, n_cycles=args.n_cycles,
        burnin_frac=args.burnin_frac, n_workers=args.n_workers,
        kappa_bend=kappa_bend, fit_chain_length=fit_chain_length,
    )
    # Additive bending observables (never touch canonical Pc/Prg).  n_bend_traj
    # is the per-lane per-cycle 90-degree-turn count; bend_fraction is the
    # post-burn-in mean n_bend/(N-2) per lane (NaN for N <= 2).
    dist["n_bend_traj"] = np.array(
        [np.asarray(r.n_bend_traj, dtype=np.int64) for r in replicas],
        dtype=np.int64,
    )
    bend_fraction = _bend_fraction_by_temp(
        replicas, int(args.N), float(args.burnin_frac))
    dist["bend_fraction"] = bend_fraction
    attach_structural_metadata(
        dist,
        Ts=Ts, model_name=model_name, params=model_params,
        Tref=Tref, Tscale=Tscale,
        structural_stride=int(structural_stride_eff),
        bin_defs=bin_defs,
        save_configurations=bool(args.save_configurations),
        configuration_path=configuration_path,
        snapshot_stride=int(args.snapshot_stride),
        snapshot_start_cycle=int(args.snapshot_start_cycle),
    )
    dist["structural_observables_enabled"] = bool(structural_observables)

    results_path = save_results_csv(results, args.out_prefix)
    swap_path = save_swap_csv(swap_props, swap_accs, Ts, args.out_prefix)
    move_acc_path = save_move_acceptance_csv(replicas, Ts, args.out_prefix)
    dist_path = save_distributions(dist, args.out_prefix)
    output_files = {
        "results_csv": results_path,
        "swap_rates_csv": swap_path,
        "move_acceptance_csv": move_acc_path,
        "distributions_npz": dist_path,
    }
    if args.save_configurations:
        output_files["configuration_hdf5"] = configuration_path
    # Warn about local-move freezing (state-changing acceptance; null moves
    # excluded). A frozen lane is not assumed to be collapsed.
    for w in detect_local_move_freezing(
        replicas, Ts, float(args.diag_min_state_changing_move_rate)
    ):
        print(f"  [move warning] {w['message']}")

    # --- Optional diagnostics (computed/saved separately from canonical output) -
    diagnostics_result = None
    diagnostics_overhead_seconds = 0.0
    if args.diagnostics:
        t_diag = time.perf_counter()
        thresholds = {
            "min_round_trips": args.diag_min_round_trips,
            "min_temp_coverage": args.diag_min_temp_coverage,
            "min_ess": args.diag_min_ess,
            "max_drift": args.diag_max_drift,
            "min_swap_rate": args.diag_min_swap_rate,
            "min_structural_samples": args.diag_min_structural_samples,
            "min_state_changing_move_rate": args.diag_min_state_changing_move_rate,
        }
        walker_temp_index = diag_store.get("walker_temp_index")
        if walker_temp_index is None:
            raise RuntimeError(
                "diagnostics requested but walker trajectory was not recorded"
            )
        diagnostics_result = compute_run_diagnostics(
            replicas, swap_props, swap_accs, walker_temp_index, Ts,
            burnin_frac=args.burnin_frac, n_blocks=args.diag_n_blocks,
            thresholds=thresholds, rg_scale=args.rg_scale,
            structural_observables_enabled=structural_observables,
        )
        output_files["diagnostics_json"] = save_diagnostics_json(
            diagnostics_result, args.out_prefix
        )
        output_files["convergence_csv"] = save_convergence_csv(
            diagnostics_result, args.out_prefix
        )
        output_files["round_trips_csv"] = save_round_trips_csv(
            diagnostics_result, args.out_prefix
        )
        output_files["walker_occupancy_csv"] = save_walker_occupancy_csv(
            diagnostics_result, args.out_prefix
        )
        if args.diagnostic_trajectories:
            traj_path = save_diagnostic_trajectories_npz(
                replicas, walker_temp_index, Ts,
                burnin_frac=args.burnin_frac, out_prefix=args.out_prefix,
                rg_scale=args.rg_scale,
                configured_structural_stride=(
                    structural_stride_eff if structural_observables else None),
                bin_definitions=bin_defs,
            )
            output_files["diagnostic_trajectories_npz"] = traj_path
            # The diagnostic-trajectories NPZ also carries the post-burn-in
            # structural (m_long/S_max/largest-component-fraction) traces.
            output_files["structural_trajectories_npz"] = traj_path
        diagnostics_overhead_seconds = time.perf_counter() - t_diag
        for w in diagnostics_result["warnings"]:
            print(f"  [diagnostic warning] {w['message']}")
        print(
            f"Diagnostics: {len(diagnostics_result['warnings'])} warning(s); "
            f"computed in {diagnostics_overhead_seconds:.2f}s"
        )

    if not args.no_plots:
        _cm, _mcolors, _plt = _import_matplotlib()
        if _plt is None or _cm is None or _mcolors is None:
            raise RuntimeError(
                "matplotlib is required for plots; install it or use --no-plots"
            )
        plot_observables(results, args.out_prefix)
        plot_distributions(dist, args.out_prefix)

    swap_rates_arr = np.array(swap_rates, dtype=float) if swap_rates else np.array([])
    swap_rates_finite = swap_rates_arr[np.isfinite(swap_rates_arr)]
    run_summary = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime()),
        "model_api_version": MODEL_API_VERSION,
        "model": model_name,
        "param_names": list(param_names),
        "params": [float(v) for v in model_params],
        "Tref": float(Tref),
        "Tscale": float(Tscale),
        "potential_kind": str(MODEL_REGISTRY[model_name]["potential_kind"]),
        "quadratic_normalization": MODEL_REGISTRY[model_name]["quadratic_normalization"],
        # Additive: the exact potential sampled, its state normalization, and
        # the reference contact number the potential is measured from.
        "potential_definition": str(MODEL_REGISTRY[model_name]["potential_definition"]),
        "potential_normalization": MODEL_REGISTRY[model_name]["potential_normalization"],
        "m_ref": int(MODEL_REGISTRY[model_name]["m_ref"]),
        "configuration_dependent": bool(
            MODEL_REGISTRY[model_name]["configuration_dependent"]
        ),
        "state_observable": str(MODEL_REGISTRY[model_name]["state_observable"]),
        "fit_chain_length": (
            None if fit_chain_length is None else int(fit_chain_length)
        ),
        "parameter_source": parameter_source,
        "fit_summary_json": fit_summary_json,
        "temperatures": [float(t) for t in Ts],
        "temperature_count": int(nT),
        "temperature_min": float(Tmin_resolved),
        "temperature_max": float(Tmax_resolved),
        "temperature_uniform": temperature_uniform,
        "temperature_source": temp_source,
        "N": int(args.N),
        "n_beads": int(args.N),
        "n_steps": int(args.N) - 1,
        "schema_version": int(SCHEMA_VERSION),
        "steps_per_swap": int(args.steps_per_swap),
        "n_cycles": int(args.n_cycles),
        "total_steps_per_replica": int(total_steps),
        "seed": int(args.seed),
        "n_workers": int(args.n_workers),
        # Implementation provenance (kernel, its self-check, RNG scheme); the
        # sampled trajectory is determined by seed + rng_scheme, not by kernel.
        "sampler_implementation": diag_store.get("sampler_implementation"),
        "burnin_frac": float(args.burnin_frac),
        "rg_bins": int(args.rg_bins),
        "rg_scale": float(args.rg_scale),
        "kappa_bend": float(kappa_bend),
        "bending_enabled": bool(bending_enabled),
        "bend_definition": BEND_DEFINITION,
        "bend_fraction": [float(v) for v in bend_fraction],
        "reptation_fraction": float(args.reptation_fraction),
        "structural_observables_enabled": bool(structural_observables),
        "structural_stride": int(structural_stride_eff),
        "save_m_r_trajectories": bool(args.save_m_r_trajectories),
        "structural_bin_definitions": bin_defs,
        "requested_bin_definitions": requested_bin_definitions,
        "resolved_bin_definitions": {"fixed": fixed_defs, "scaled": scaled_defs,
                                     "definitions_version": ico.DEFINITIONS_VERSION},
        "git_commit": _git_commit(),
        "diag_min_state_changing_move_rate": float(args.diag_min_state_changing_move_rate),
        "save_configurations": bool(args.save_configurations),
        "configuration_path": configuration_path,
        "snapshot_stride": int(args.snapshot_stride),
        "snapshot_start_cycle": int(args.snapshot_start_cycle),
        "reduced_bias_by_temperature": dist["reduced_bias_by_temperature"].tolist(),
        "linear_coefficient_by_temperature": dist["linear_coefficient_by_temperature"].tolist(),
        "quadratic_coefficient_by_temperature": dist["quadratic_coefficient_by_temperature"].tolist(),
        "coupling_K_by_temperature": dist["coupling_K_by_temperature"].tolist(),
        "contact_weight_q_by_temperature": dist["contact_weight_q_by_temperature"].tolist(),
        "wall_time_seconds": float(wall_time_seconds),
        "swap_rates": swap_rates,
        "swap_rate_min": float(swap_rates_finite.min()) if swap_rates_finite.size else None,
        "swap_rate_mean": float(swap_rates_finite.mean()) if swap_rates_finite.size else None,
        "swap_rate_median": float(np.median(swap_rates_finite)) if swap_rates_finite.size else None,
        "local_acceptance_rates": local_acceptance_rates,
        "legacy_local_acceptance_rates": legacy_local_acceptance_rates,
        "state_changing_acceptance_rates": state_changing_acceptance_rates,
        "output_files": output_files,
        "diagnostics_enabled": bool(args.diagnostics),
    }
    if diagnostics_result is not None:
        run_summary["diagnostics_overhead_seconds"] = float(
            diagnostics_overhead_seconds
        )
        run_summary["diagnostics_summary"] = diagnostics_result["summary"]
        run_summary["diagnostics_thresholds"] = diagnostics_result["thresholds"]
        run_summary["diagnostics_warnings"] = diagnostics_result["warnings"]
    if model_name == "heat_capacity":
        run_summary["T0"] = float(Tref)
    if str(MODEL_REGISTRY[model_name]["potential_kind"]) in {
        "saturating_cooperative", "local_coordination_saturation"
    }:
        # Named alongside the positional params list, mirroring the fitter's
        # fit_summary.json, so a consumer never has to know the registry order.
        _A0, _q_sat = validated_saturating_params(model_params)
        run_summary["A0"] = float(_A0)
        run_summary["q_sat"] = float(_q_sat)

    run_summary_path = (
        args.run_summary_json
        if args.run_summary_json is not None
        else f"{args.out_prefix}_run_summary.json"
    )
    output_files["run_summary_json"] = run_summary_path
    save_run_summary(run_summary, run_summary_path)


if __name__ == "__main__":
    main()
