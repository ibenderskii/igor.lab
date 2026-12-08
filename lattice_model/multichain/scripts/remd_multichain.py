#!/usr/bin/env python3
"""
Replica-exchange Monte Carlo for the multi-chain lattice aggregation model.

Simulateses M identical connected self-avoiding chains (N beads each) in a
periodic cubic box of side L, reusing the validated single-chain contact free
energy from ``remd_uniform_chain_2_new.py`` WITHOUT refitting.  The reduced
LINEAR models (hs, poly2, ...) use the intra/inter split with INDEPENDENT
scales, which is what the three-control pilot needs:

    u(X, T) = b(T) * [lambda_intra * m_intra + lambda_inter * m_inter]
              + kappa_bend * n_bend_total(X)

(1, 1) is the equal-contact null model, (1, 0) is collapse-only and (0, 1) is
association-only.

The ``saturating_cooperative_contact`` model is NONLINEAR in the contact count,
so the intra/inter split cannot be carried through it: it requires
``lambda_intra == lambda_inter`` and offers two multichain rules.

``cooperativity="global"`` (default, unchanged) applies the fitted single-chain
Hamiltonian once to the total contact count:

    u(X, T) = lambda_contact * u_contact(m_total(X), T; M*N)
              + kappa_bend * n_bend_total(X)
    m_total = m_intra + m_inter

At small q this contains -A0 * m_total^2 / (M*N), an all-to-all coupling between
every pair of contacts in the box: it is non-additive over non-interacting
chains and is completely blind to WHERE the contacts are.

``cooperativity="local"`` replaces the box-average density with each monomer's
own nonbonded contact degree k_i, which counts intra- AND interchain neighbours
alike so the two boost each other:

    u(X, T) = lambda_contact * [b(T)*m_total - A0 * sum_i g(k_i)]
              + kappa_bend * n_bend_total(X)
    g(k) = kappa^2 / (1 + (kappa/q_sat)^2),   kappa = k/2

Since sum_i k_i = 2*m_total exactly, kappa is the local analogue of q = m/N, and
when every degree is equal (k_i = 2m/N) the sum reproduces the fitted
single-chain cooperative term EXACTLY with the same A0 and q_sat -- no refit.
Being a sum of strictly local terms it is exactly additive over separated
chains.  The contact-quadratic models keep their existing per-chain-intrachain
plus linear-interchain definition.

where ``u_contact(m, T; N)`` is the generic single-chain contact potential from
the model API, in whichever of the three families the fitted model belongs to:

    linear                  u = b(T)*m
    contact_quadratic       u = b(T)*m + kappa(T)*m^2/(2N)
    saturating_cooperative  u = N*[b(T)*q - A0*q^2/(1 + (q/q_sat)^2)],  q = m/N

where ``b(T)`` is the model's own linear coefficient (``h_b/T - s_b`` for the
hs family, which includes ``saturating_cooperative_contact``) and ``m_ref = 0``
for every model, so ``q = m/N`` exactly.  In the multichain saturation model,
``m`` is the globally unique total contact count and ``N`` in that formula is the
total bead count ``M*N``.  Thus intrachain and interchain contacts enter only
through their sum and receive the same fitted cooperative Hamiltonian.  The
single molecular-to-lattice contact offset is NOT applied.  Setting both lambda
values to zero disables contact interactions but does not disable bending when
``kappa_bend != 0``.

Sampling weight P(X|T) ∝ exp(-u).  The REMD swap uses the generalized full-state
reduced-potential rule (evaluated through the shared state-aware potential):

    log_accept = u(X_i,T_i) + u(X_j,T_j) - u(X_j,T_i) - u(X_i,T_j)

Sweep convention:
    1 local sweep       = M * N local move proposals
    1 translation sweep = M whole-chain translation proposals
    1 reptation sweep   = M whole-chain reptation (slithering-snake) proposals
    1 rotation sweep    = M whole-chain rigid-rotation proposals
Each REMD cycle performs local_sweeps_per_swap local sweeps, then
translation_sweeps_per_swap translation sweeps, then reptation_sweeps_per_swap
reptation sweeps, then rotation_sweeps_per_swap rotation sweeps, then one
even/odd swap stage.

Quick test:  python remd_multichain.py --quick-test
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import multiprocessing as _mp
import os
import random
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import remd_uniform_chain_2_new as remd  # model registry + fitted-model loading
import multichain_state as mcs
import multichain_contacts as mcc
import multichain_moves as mvs
import multichain_observables as obs
import multichain_config_io as mcio
import multichain_diagnostics as mcd
import multichain_checkpoint as mcp
from lattice_bending import BEND_DEFINITION
from multichain_state import MultiChainState, ContactCounts

SCHEMA_VERSION = mcio.MULTICHAIN_OUTPUT_SCHEMA_VERSION
MODEL_API_VERSION = remd.MODEL_API_VERSION

# The exact label-blind potential used by hs and saturating_cooperative_contact.
# The two retained lambda arguments must be equal and therefore form one common
# contact scale.  Contact-quadratic models retain the older split definition.
MULTICHAIN_POTENTIAL_DEFINITION = (
    "u(X,T) = lambda_contact * u_contact(m_total, T; M*N) "
    "+ kappa_bend * n_bend_total;  m_total = m_intra + m_inter;  "
    "lambda_contact = lambda_intra = lambda_inter;  intra- and interchain "
    "contacts are energetically indistinguishable")

SPLIT_MULTICHAIN_POTENTIAL_DEFINITION = (
    "u(X,T) = lambda_intra * sum_alpha u_contact(m_intra_alpha, T; N) "
    "+ lambda_inter * b(T) * m_inter + kappa_bend * n_bend_total;  "
    "u_contact is evaluated per chain and the interchain term is linear")

LINEAR_SPLIT_MULTICHAIN_POTENTIAL_DEFINITION = (
    "u(X,T) = b(T) * [lambda_intra * m_intra + lambda_inter * m_inter] "
    "+ kappa_bend * n_bend_total;  lambda_intra and lambda_inter are "
    "INDEPENDENT (lambda_intra = lambda_inter = 1 is the equal-contact null "
    "model; (1,0) and (0,1) are the collapse-only and association-only "
    "controls)")

LOCAL_MULTICHAIN_POTENTIAL_DEFINITION = (
    "u(X,T) = lambda_contact * [b(T)*m_total - A0*sum_i g(k_i)] "
    "+ kappa_bend * n_bend_total;  g(k) = kappa^2/(1 + (kappa/q_sat)^2) with "
    "kappa = k/2;  k_i is the nonbonded contact degree of monomer i counting "
    "BOTH intra- and interchain neighbours;  sum_i k_i = 2*m_total;  "
    "lambda_contact = lambda_intra = lambda_inter")

# Same Hamiltonian with non-default per-bead degree weights.  The default
# weights (1, 1) are exactly LOCAL_MULTICHAIN_POTENTIAL_DEFINITION.
LOCAL_WEIGHTED_MULTICHAIN_POTENTIAL_DEFINITION = (
    "u(X,T) = lambda_contact * [b(T)*m_total - A0*sum_i g(k_eff_i)] "
    "+ kappa_bend * n_bend_total;  g(k) = kappa^2/(1 + (kappa/q_sat)^2) with "
    "kappa = k/2;  k_eff_i = w_intra*k_intra_i + w_inter*k_inter_i, the "
    "nonbonded contact degree of monomer i split into intra- and interchain "
    "neighbours;  the linear term is unweighted;  "
    "lambda_contact = lambda_intra = lambda_inter")

# Per-bead degree weights (w_intra, w_inter) of the local cooperative term.  The
# default (1, 1) counts intra- and interchain neighbours identically.
DEFAULT_DEGREE_WEIGHTS = mcc.DEFAULT_DEGREE_WEIGHTS

# Only the SATURATING model is label blind: it is nonlinear in the contact
# count, so the intra/inter split cannot be carried through it and one common
# contact scale is required.  hs is LINEAR, so u = b(T)*(l_i*m_intra +
# l_e*m_inter) is well defined for independent lambdas and is exactly what the
# three-control pilot (equal / collapse-only / association-only) needs.
LABEL_BLIND_CONTACT_MODELS = frozenset((
    "saturating_cooperative_contact",
    "local_coordination_saturation",
))

# Multichain rule for the saturating-cooperative family:
#   "global" (default, unchanged): u = u_contact(m_total, T; M*N).  The
#       cooperative term is -A0*m_total^2/(M*N) at small q, an all-to-all
#       coupling between every pair of contacts in the box.
#   "local": the cooperativity acts through each monomer's own contact degree,
#       so it is short ranged and exactly additive over non-interacting chains.
COOPERATIVITY_MODES = ("global", "local")
DEFAULT_COOPERATIVITY = None


def _validate_cooperativity(mode, model_name: str) -> str:
    """Resolve the multichain cooperativity rule without changing legacy defaults.

    Omitted mode means global for the historical saturation model and local for
    local_coordination_saturation.  The new model has no global interpretation:
    an explicit request for one is rejected instead of silently changing its
    fitted Hamiltonian.
    """
    name = str(model_name)
    if mode is None:
        return "local" if name == "local_coordination_saturation" else "global"
    m = str(mode)
    if m not in COOPERATIVITY_MODES:
        raise ValueError(
            f"cooperativity must be one of {COOPERATIVITY_MODES}, got {mode!r}")
    if name == "local_coordination_saturation" and m != "local":
        raise ValueError(
            "local_coordination_saturation requires cooperativity='local'; "
            "it must not be replaced by the global m/N saturation rule"
        )
    if m == "local" and name not in LABEL_BLIND_CONTACT_MODELS:
        raise ValueError(
            f"cooperativity='local' applies only to a local-capable saturation "
            f"model, not {model_name!r}")
    return m

def _tracks_degrees(model_name: str, cooperativity) -> bool:
    """True when the Hamiltonian needs the per-bead degree cache (local rule)."""
    return (_uses_label_blind_contacts(model_name)
            and _validate_cooperativity(cooperativity, model_name) == "local")


def _validate_degree_weights(weights, model_name: str, cooperativity
                             ) -> Tuple[float, float]:
    """Return ``(w_intra, w_inter)`` as floats, rejecting invalid combinations.

    Weights must be finite and >= 0.  They act only on the local cooperative
    term, so non-default weights are rejected for every other Hamiltonian.
    """
    w = (float(weights[0]), float(weights[1]))
    if not all(math.isfinite(x) and x >= 0.0 for x in w):
        raise ValueError(f"degree weights must be finite and >= 0, got {w!r}")
    if w != DEFAULT_DEGREE_WEIGHTS and not _tracks_degrees(model_name,
                                                           cooperativity):
        raise ValueError(
            "degree weights apply only to the local cooperative term "
            "(a saturation model with cooperativity='local')")
    return w


# Scope retained by the contact-quadratic models.  The saturation model reports
# ``all_contacts_global`` through :func:`_contact_scope` instead.
NONLINEAR_CONTACT_SCOPE = "intra_per_chain"


def _uses_label_blind_contacts(model_name: str) -> bool:
    return str(model_name) in LABEL_BLIND_CONTACT_MODELS


def _label_blind_contact_scale(lambda_intra: float, lambda_inter: float) -> float:
    """Return the common contact scale, rejecting intra/inter discrimination."""
    li = float(lambda_intra)
    lin = float(lambda_inter)
    if li != lin:
        raise ValueError(
            "label-blind saturation models require "
            "lambda_intra == lambda_inter so all contacts use one Hamiltonian")
    return li


def _multichain_potential_definition(
    model_name: str, cooperativity=DEFAULT_COOPERATIVITY,
    degree_weights=DEFAULT_DEGREE_WEIGHTS,
) -> str:
    cooperativity = _validate_cooperativity(cooperativity, model_name)
    if _uses_label_blind_contacts(model_name):
        if str(cooperativity) == "local":
            if tuple(degree_weights) != DEFAULT_DEGREE_WEIGHTS:
                return LOCAL_WEIGHTED_MULTICHAIN_POTENTIAL_DEFINITION
            return LOCAL_MULTICHAIN_POTENTIAL_DEFINITION
        return MULTICHAIN_POTENTIAL_DEFINITION
    if str(remd.MODEL_REGISTRY[model_name]["potential_kind"]) == "linear":
        return LINEAR_SPLIT_MULTICHAIN_POTENTIAL_DEFINITION
    return SPLIT_MULTICHAIN_POTENTIAL_DEFINITION


def _contact_scope(model_name: str,
                   cooperativity=DEFAULT_COOPERATIVITY) -> str:
    cooperativity = _validate_cooperativity(cooperativity, model_name)
    if _uses_label_blind_contacts(model_name):
        return "all_contacts_local_degree" if str(cooperativity) == "local" \
            else "all_contacts_global"
    if str(remd.MODEL_REGISTRY[model_name]["potential_kind"]) == "linear":
        return "linear_intra_inter_split"
    return NONLINEAR_CONTACT_SCOPE


def _interchain_contact_model(model_name: str) -> str:
    if _uses_label_blind_contacts(model_name):
        return "same_single_chain_potential"
    if str(remd.MODEL_REGISTRY[model_name]["potential_kind"]) == "linear":
        return "same_linear_coefficient_independent_lambda"
    return "linear_coefficient_only"


def _import_matplotlib():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except Exception:  # pragma: no cover - depends on local plotting stack
        return None


# ---------------------------------------------------------------------------
# Reduced potential and swap rule (both contact counts)
# ---------------------------------------------------------------------------

def _require_linear_for_aggregate(model_name: str, where: str) -> None:
    """Reject EVERY nonlinear model for the aggregate-count compatibility helpers.

    The contact-quadratic family needs the per-chain allocation, while the
    saturating-cooperative family needs the total bead count M*N for q.  Neither
    is available from ``ContactCounts`` alone, so these helpers remain linear-only.
    """
    kind = str(remd.MODEL_REGISTRY[model_name]["potential_kind"])
    if kind != "linear":
        raise NotImplementedError(
            f"{where} received model {model_name!r}, which is nonlinear in m "
            f"(potential_kind={kind!r}); the aggregate ContactCounts carries only "
            f"contact totals without the state information needed by this "
            f"model. Use the state-aware potential "
            f"(reduced_potential_state / reduced_contact_potential_state)."
        )


def reduced_potential_counts(
    counts: ContactCounts, temperature: float, model_name: str, params,
    Tref: float, Tscale: float, lambda_intra: float, lambda_inter: float,
) -> float:
    """u = reduced_bias(T) * (lambda_intra * m_intra + lambda_inter * m_inter).

    Aggregate-count compatibility helper for LINEAR models only (every nonlinear
    model is rejected because aggregate totals cannot supply the per-chain
    allocation that ``sum_alpha u_contact(m_alpha)`` depends on).
    """
    _require_linear_for_aggregate(model_name, "reduced_potential_counts")
    b = remd.reduced_bias(model_name, params, float(temperature), Tref, Tscale)
    if _uses_label_blind_contacts(model_name):
        scale = _label_blind_contact_scale(lambda_intra, lambda_inter)
        return scale * float(b) * (int(counts.intra) + int(counts.inter))
    return float(b) * (
        float(lambda_intra) * int(counts.intra)
        + float(lambda_inter) * int(counts.inter))


def local_cooperative_potential_state(
    state: MultiChainState, temperature: float, model_name: str, params,
    Tref: float, Tscale: float, degree_weights=DEFAULT_DEGREE_WEIGHTS,
) -> float:
    """Contacts-only saturating potential with LOCAL (per-monomer) cooperativity.

    ``u = b(T)*m_total - A0 * sum_i g(k_i)`` with ``g(k) = kappa^2/(1 +
    (kappa/q_sat)^2)``, ``kappa = k/2``, and ``k_i`` the nonbonded contact degree
    of monomer ``i`` counting BOTH intra- and interchain neighbours.  The
    identity ``sum_i k_i = 2*m_total`` ties the cooperative term to the same
    authoritative contact pairs as the linear term.

    Reduces to the fitted single-chain potential EXACTLY (same A0, same q_sat)
    whenever the contact degree is uniform, ``k_i = 2m/N``: then ``kappa = q``
    and ``sum_i g(k_i) = N*q^2/(1 + (q/q_sat)^2)``.  Unlike the global form it is
    a sum of strictly local terms, so it is exactly additive over
    non-interacting chains and it does distinguish states that concentrate their
    contacts on a few monomers from states that spread them out.

    ``degree_weights = (w_intra, w_inter)`` evaluates g at the weighted degree
    ``w_intra*k_intra_i + w_inter*k_inter_i``; the default (1, 1) is the
    label-blind degree.  The sum is read from the per-bead degree cache when the
    state carries one and from the full oracle otherwise (same float).
    """
    A0, q_sat = remd.validated_saturating_params(params)
    b = remd.reduced_bias(model_name, params, float(temperature), Tref, Tscale)
    m_total = int(state.counts.intra) + int(state.counts.inter)
    if A0 == 0.0:
        return float(b) * m_total  # exact hs nesting; q_sat cannot matter
    return float(b) * m_total - A0 * mcc.cooperative_sum_state(
        state, q_sat, degree_weights)


def reduced_contact_potential_state(
    state: MultiChainState, temperature: float, model_name: str, params,
    Tref: float, Tscale: float, lambda_intra: float, lambda_inter: float,
    cooperativity: str = DEFAULT_COOPERATIVITY,
    degree_weights=DEFAULT_DEGREE_WEIGHTS,
) -> float:
    """State-aware contacts-only reduced potential.

    For saturating_cooperative_contact the contact classification is absent from
    the energy and one common contact scale applies.  Two multichain rules are
    available: ``cooperativity="global"`` (default, unchanged) applies the
    single-chain Hamiltonian once to ``m_total`` using ``M*N`` beads, while
    ``cooperativity="local"`` routes the cooperative term through each monomer's
    own contact degree (see :func:`local_cooperative_potential_state`).

    Linear models use the split form ``b(T) * (lambda_intra * m_intra +
    lambda_inter * m_inter)`` with INDEPENDENT lambdas.  The contact-quadratic
    models keep

        lambda_intra * sum_alpha u_contact(m_intra_alpha, T; N)
        + lambda_inter * b(T) * m_inter

    ``degree_weights`` applies only to the local rule (see
    :func:`local_cooperative_potential_state`); other rules ignore it, and the
    sampler entry points reject non-default weights for them.
    """
    spec = remd.MODEL_REGISTRY[model_name]
    if _uses_label_blind_contacts(model_name):
        scale = _label_blind_contact_scale(lambda_intra, lambda_inter)
        if _validate_cooperativity(cooperativity, model_name) == "local":
            return scale * local_cooperative_potential_state(
                state, temperature, model_name, params, Tref, Tscale,
                degree_weights)
        m_total = int(state.counts.intra) + int(state.counts.inter)
        total_beads = int(state.n_chains) * int(state.chain_length)
        return scale * remd.reduced_contact_potential(
            m_total, float(temperature), model_name, params, Tref, Tscale,
            total_beads)
    _validate_cooperativity(cooperativity, model_name)
    b = remd.reduced_bias(model_name, params, float(temperature), Tref, Tscale)
    if spec["potential_kind"] == "linear":
        # Aggregate form: identical to the historical contacts-only potential.
        return float(b) * (
            float(lambda_intra) * int(state.counts.intra)
            + float(lambda_inter) * int(state.counts.inter))
    N = state.chain_length
    intra_u = 0.0
    for m_alpha in state.intra_contacts_by_chain:
        intra_u += remd.reduced_contact_potential(
            int(m_alpha), float(temperature), model_name, params, Tref, Tscale, N)
    return (float(lambda_intra) * intra_u
            + float(lambda_inter) * float(b) * int(state.counts.inter))


def reduced_potential_state(
    state: MultiChainState, temperature: float, model_name: str, params,
    Tref: float, Tscale: float, lambda_intra: float, lambda_inter: float,
    kappa_bend: float = 0.0, cooperativity: str = DEFAULT_COOPERATIVITY,
    degree_weights=DEFAULT_DEGREE_WEIGHTS,
) -> float:
    """Full state-aware reduced potential: contacts + kappa_bend * n_bend_total.

    ``u(state, T) = reduced_contact_potential_state(state, T, ...) + kappa_bend *
    n_bend_total``.  This is the AUTHORITATIVE reduced potential used by the
    production sampler for observables and (through :func:`swap_log_accept_state`)
    the REMD swaps.  With ``kappa_bend == 0`` it is exactly the contacts-only
    potential; for a linear model it additionally reduces to
    :func:`reduced_potential_bending_counts` bit-for-bit.
    """
    return reduced_contact_potential_state(
        state, temperature, model_name, params, Tref, Tscale,
        lambda_intra, lambda_inter, cooperativity=cooperativity,
        degree_weights=degree_weights) + float(kappa_bend) * int(state.n_bend)


def reduced_potential_bending_counts(
    counts: ContactCounts, temperature: float, model_name: str, params,
    Tref: float, Tscale: float, lambda_intra: float, lambda_inter: float,
    kappa_bend: float = 0.0, n_bend: int = 0,
) -> float:
    """Full reduced potential u(X,T) = contact term + kappa_bend * n_bend_total.

    Adds the optional fixed (temperature-independent) bending penalty to the
    contact reduced potential.  With ``kappa_bend == 0`` this is exactly
    :func:`reduced_potential_counts`, so the contacts-only behaviour is unchanged.
    ``n_bend`` is the total 90-degree-turn count summed over all chains.

    Aggregate-count compatibility helper for LINEAR models only (inherits the
    nonlinear-model rejection from :func:`reduced_potential_counts`); the
    per-chain :func:`reduced_potential_state` is authoritative for every
    nonlinear model.
    """
    return reduced_potential_counts(
        counts, temperature, model_name, params, Tref, Tscale,
        lambda_intra, lambda_inter) + float(kappa_bend) * int(n_bend)


def swap_log_accept_counts(
    counts_i: ContactCounts, counts_j: ContactCounts, T_i: float, T_j: float,
    model_name: str, params, Tref: float, Tscale: float,
    lambda_intra: float, lambda_inter: float,
) -> float:
    """Generalized swap log-acceptance using BOTH intra/inter counts.

    log_accept = u(C_i,T_i) + u(C_j,T_j) - u(C_j,T_i) - u(C_i,T_j).

    The optional fixed bending penalty kappa_bend * n_bend is the SAME reduced
    (temperature-independent) parameter in every lane, so its contribution is
    kappa_bend * (n_i + n_j - n_j - n_i) = 0: it cancels exactly and never enters
    the swap criterion.  The swap therefore stays contacts-only for any kappa_bend.

    Aggregate-count compatibility helper for LINEAR models only (inherits the
    nonlinear-model rejection from :func:`reduced_potential_counts`); the
    production swap uses the per-chain :func:`swap_log_accept_state`.
    """
    def u(c, T):
        return reduced_potential_counts(
            c, T, model_name, params, Tref, Tscale, lambda_intra, lambda_inter)
    return (u(counts_i, T_i) + u(counts_j, T_j)
            - u(counts_j, T_i) - u(counts_i, T_j))


def swap_log_accept_state(
    state_i: MultiChainState, state_j: MultiChainState, T_i: float, T_j: float,
    model_name: str, params, Tref: float, Tscale: float,
    lambda_intra: float, lambda_inter: float,
    cooperativity: str = DEFAULT_COOPERATIVITY,
    degree_weights=DEFAULT_DEGREE_WEIGHTS,
) -> float:
    """Generalized full-state swap log-acceptance.

    log_accept = u(X_i,T_i) + u(X_j,T_j) - u(X_j,T_i) - u(X_i,T_j)

    evaluated through the shared state-aware contacts-only potential
    :func:`reduced_contact_potential_state`, so whatever nonlinear structure the
    model carries is evaluated with its authoritative scope: global total
    contacts for historical saturation, local degree state for the new model,
    and per-chain intrachain contacts for the quadratic family. The fixed reduced bending penalty is
    temperature-independent and identical within each state, so it cancels
    exactly (kappa_bend * (n_i + n_j - n_j - n_i) = 0) and is omitted -- there is
    a single swap rule for all four potential families. For linear models every
    term is bit-for-bit identical to :func:`swap_log_accept_counts`.
    """
    def u(state, T):
        return reduced_contact_potential_state(
            state, T, model_name, params, Tref, Tscale, lambda_intra,
            lambda_inter, cooperativity=cooperativity,
            degree_weights=degree_weights)
    return (u(state_i, T_i) + u(state_j, T_j)
            - u(state_j, T_i) - u(state_i, T_j))


def metropolis_accept_delta(
    delta_intra: int, delta_inter: int, reduced_bias_value: float,
    lambda_intra: float, lambda_inter: float, random_value: float,
    kappa_bend: float = 0.0, delta_bends: int = 0,
) -> bool:
    """Metropolis decision for a proposed contact-count (and bend-count) change.

    ``delta_u = b(T) * (lambda_intra * delta_intra + lambda_inter * delta_inter)
    + kappa_bend * delta_bends`` where ``b(T)`` is the (precomputed) reduced
    contact bias and ``kappa_bend * delta_bends`` is the optional fixed bending
    penalty change.  Accept when ``delta_u <= 0`` (favorable / neutral) or
    ``random_value < exp(-delta_u)``.  ``random_value`` is supplied by the caller
    so the decision is pure and directly testable; the caller draws it only for
    unfavorable moves.  ``kappa_bend`` and ``delta_bends`` default to 0, so
    contacts-only callers keep the previous behaviour exactly.
    """
    delta_u = float(reduced_bias_value) * (
        float(lambda_intra) * int(delta_intra)
        + float(lambda_inter) * int(delta_inter)) \
        + float(kappa_bend) * int(delta_bends)
    if delta_u <= 0.0:
        return True
    return float(random_value) < math.exp(-delta_u)


def attempt_swap(
    replica_a: "MultiReplica", replica_b: "MultiReplica",
    model_name: str, params, Tref: float, Tscale: float,
    lambda_intra: float, lambda_inter: float, rng: random.Random,
    cooperativity: str = DEFAULT_COOPERATIVITY,
    degree_weights=DEFAULT_DEGREE_WEIGHTS,
) -> bool:
    """Attempt a generalized REMD state exchange between two lanes.

    Computes the generalized swap log-acceptance from both cached contact counts
    at the two (fixed) lane temperatures, applies the Metropolis decision, and on
    acceptance exchanges the complete :class:`MultiChainState` objects.
    Temperatures stay pinned to their lanes; walker bookkeeping is the caller's
    responsibility.  Returns ``True`` iff the states were exchanged.

    The favorable branch (``log_accept >= 0``) short-circuits WITHOUT drawing a
    random number, matching the sampler's lazy-draw convention so run
    reproducibility (serial vs multiprocessing) is preserved.

    The generalized rule is evaluated through the shared state-aware potential
    :func:`swap_log_accept_state`, so it is correct for all four potential
    families (for linear models it is bit-for-bit identical to the historical
    aggregate-count swap).
    """
    log_accept = swap_log_accept_state(
        replica_a.state, replica_b.state, replica_a.T, replica_b.T,
        model_name, params, Tref, Tscale, lambda_intra, lambda_inter,
        cooperativity=cooperativity, degree_weights=degree_weights)
    if log_accept >= 0.0 or rng.random() < math.exp(log_accept):
        replica_a.state, replica_b.state = replica_b.state, replica_a.state
        return True
    return False


# ---------------------------------------------------------------------------
# Sweep kernels.  "python" is mc_sweep below (the reference); "numba" runs the
# same lane sweep in multichain_kernels, bit for bit (same state, counters and
# RNG stream); "auto" uses numba when it imports and a start-up lockstep
# self-check on this machine shows the two agree (sweep and compiled
# observables), otherwise python -- including when numba raises while
# compiling or running during that check.
# ---------------------------------------------------------------------------

SAMPLER_KERNELS = ("auto", "numba", "python")
_MCK_MODULE: list = []
LAST_SAMPLER_INFO: dict = {}


def _kernel_module():
    """multichain_kernels, or None when it (or numba) cannot be imported."""
    if not _MCK_MODULE:
        try:
            import multichain_kernels as _m
            if not _m.NUMBA_AVAILABLE:
                _m = None
            else:
                _m.check_move_tables(mvs, remd)
        except Exception:  # pragma: no cover - environment dependent
            _m = None
        _MCK_MODULE.append(_m)
    return _MCK_MODULE[0]


def resolve_sampler_kernel(requested, *, model_name, params, Tref, Tscale, M, N, L, Ts,
                           lambda_intra, lambda_inter, kappa_bend, cooperativity,
                           degree_weights, local_sweeps_per_swap=1,
                           translation_sweeps_per_swap=1, reptation_sweeps_per_swap=1,
                           rotation_sweeps_per_swap=1, verbose=False,
                           cluster_sweeps_per_swap=0, cluster_max_step=1):
    """Return (kernel, info); ``info`` records the choice and the self-check.

    With cluster moves on, the self-check also runs (and compiles) the compiled
    cluster block, so a failure there falls back / raises exactly like a failure
    of the lane sweep.
    """
    requested = str(requested)
    if requested not in SAMPLER_KERNELS:
        raise ValueError(f"--kernel must be one of {SAMPLER_KERNELS}, got {requested!r}")
    if requested == "python":
        return "python", {"requested": requested, "kernel": "python", "reason": "requested"}
    mck = _kernel_module()
    info = {"requested": requested,
            "numba_version": getattr(mck, "NUMBA_VERSION", None) if mck else None}
    if mck is None:
        if requested == "numba":
            raise RuntimeError("--kernel numba requested but numba (or multichain_kernels) "
                               "is unavailable")
        info.update(kernel="python", reason="numba unavailable")
        return "python", info
    # A Numba compilation/runtime error inside the self-check (lane sweep or
    # compiled observables) comes back as a failed check (check["_exception"]
    # holds it); errors from the Python reference sweep propagate.  The check
    # runs once, before any sampling.
    cluster_kw = ({} if int(cluster_sweeps_per_swap) <= 0 else
                  dict(n_cluster_sweeps=int(cluster_sweeps_per_swap),
                       cluster_max_step=int(cluster_max_step)))
    check = mck.selfcheck(
        sys.modules[__name__], model_name, params, Tref, Tscale, int(M), int(N), int(L),
        list(np.asarray(Ts, dtype=float)), lambda_intra, lambda_inter, kappa_bend,
        cooperativity, degree_weights, local_sweeps_per_swap, translation_sweeps_per_swap,
        reptation_sweeps_per_swap, rotation_sweeps_per_swap, **cluster_kw)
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
              f"at {len(check['temperatures'])} temperatures x {check['sweeps']} sweeps)")
    return "numba", info


# ---------------------------------------------------------------------------
# Local MC sweep (one lane)
# ---------------------------------------------------------------------------

def mc_sweep(
    state: MultiChainState, counters: np.ndarray, temperature: float,
    model_name: str, params, Tref: float, Tscale: float,
    lambda_intra: float, lambda_inter: float,
    n_local: int, n_translation: int, rng: random.Random,
    n_reptation: int = 1, n_rotation: int = 1,
    debug_contacts: bool = False, kappa_bend: float = 0.0,
    cooperativity: str = DEFAULT_COOPERATIVITY,
    degree_weights=DEFAULT_DEGREE_WEIGHTS,
    kernel: str = "python",
    n_cluster_sweeps: int = 0, cluster_max_step: int = 1,
) -> None:
    """Run one lane's local + translation + reptation + rotation proposals in place.

    With ``n_cluster_sweeps`` K > 0 (equilibration v2, opt-in) a block of
    ``K * n_clusters`` rigid cluster translations (max step ``cluster_max_step``)
    follows the rotation block; it needs the 7-row counter block.  K = 0 (the
    default) draws nothing extra, so the historical sweep is unchanged.

    For saturating_cooperative_contact under the default ``cooperativity=
    "global"`` rule, the contact contribution is the exact difference
    ``lambda_contact * [u_contact(m_total + d_total; M*N) - u_contact(m_total;
    M*N)]``, where ``d_total = d_intra + d_inter``.  Under
    ``cooperativity="local"`` it is instead ``lambda_contact * [b(T)*d_total -
    A0*delta_S]`` with ``delta_S`` the O(len(moved)) change in the local
    cooperative sum ``sum_i g(k_i)``.  Linear models (including hs) use the exact
    historical ``b(T)*(lambda_intra*d_intra + lambda_inter*d_inter)`` with
    INDEPENDENT lambdas; the contact-quadratic models retain their per-chain
    intrachain and linear interchain scoring.  Accept if ``du <= 0`` or
    ``random() < exp(-du)``.  The fixed bending
    penalty
    ``kappa_bend * d_bends`` defaults off (``kappa_bend == 0``): the bend delta is
    still cached, but it contributes exactly 0 to ``du`` and draws no random
    number, so kappa_bend=0 runs are bit-for-bit identical to the contacts-only
    sampler.  Move counters are the shared (n_moves, 4) block: proposed /
    geometrically_valid / state_changing / metropolis_accepted (null proposals
    never count as state-changing).

    Under the local rule the per-bead degree cache drives the move: it is
    attached to ``state`` if absent, the contact and ``delta_S`` changes come
    from the changed beads' cached vs trial split degrees, and the cache is
    committed only on acceptance.  ``degree_weights`` weights k_intra/k_inter
    inside g (local rule only; the default (1, 1) is label blind).
    """
    # Environment-controlled contact debugging works even without the CLI flag.
    debug_contacts = bool(debug_contacts or mcc.DEBUG_CONTACTS)
    n_cluster_sweeps = int(n_cluster_sweeps)
    if n_cluster_sweeps < 0:
        raise ValueError("n_cluster_sweeps must be >= 0")
    if n_cluster_sweeps > 0:  # fail before any move, identically for both kernels
        cluster_max_step = mvs.validate_cluster_max_step(cluster_max_step, state.box_size)
        mvs.check_cluster_counters(counters)
    b = remd.reduced_bias(model_name, params, float(temperature), Tref, Tscale)
    li = float(lambda_intra)
    lin = float(lambda_inter)
    kb = float(kappa_bend)
    label_blind = _uses_label_blind_contacts(model_name)
    contact_scale = _label_blind_contact_scale(li, lin) if label_blind else 0.0
    coop = _validate_cooperativity(cooperativity, model_name)
    local_coop = label_blind and coop == "local"
    # A0 and q_sat are read once per sweep (they are temperature independent and
    # invariant under every move).  A0 == 0 nests hs exactly, so the cooperative
    # sum is never evaluated in that case.
    weights = _validate_degree_weights(degree_weights, model_name, coop)
    if local_coop:
        A0_coop, q_sat_coop = remd.validated_saturating_params(params)
        if state.degrees is None:
            mcc.attach_degree_cache(state)  # the local Hamiltonian needs it
    else:
        A0_coop, q_sat_coop = 0.0, 1.0
    # Runtime chain length for per-chain m^2/(2N), global q=m/(M*N), and local
    # degree bookkeeping.  It is invariant under every move, so it is read once
    # per sweep.  Scalar nonlinear models score the relevant cached contact
    # count; local coordination uses the exact changed degrees; linear models
    # keep the exact historical b*delta arithmetic (bit-for-bit).
    N = state.chain_length
    total_beads = int(state.n_chains) * int(N)
    nonlinear = remd.MODEL_REGISTRY[model_name]["potential_kind"] != "linear"

    if kernel == "numba" and not debug_contacts:
        # Same coefficients as the Python branches below, resolved here once.
        mck = _kernel_module()
        kind = mck._ik.KIND_CODES[str(remd.MODEL_REGISTRY[model_name]["potential_kind"])]
        kappa = 0.0
        A0 = 0.0
        q_sat = 1.0
        n_f = float(N)
        gtab = None
        equal_w = True
        if local_coop:
            path = mck.PATH_LOCAL
            A0, q_sat = A0_coop, q_sat_coop
            w_intra, w_inter = float(weights[0]), float(weights[1])
            equal_w = w_intra == w_inter
            gtab = (mcc._g_total_table(float(q_sat), w_intra) if equal_w
                    else mcc._g_split_table(float(q_sat), w_intra, w_inter))
        elif label_blind:
            path = mck.PATH_GLOBAL
            if kind == 2:
                A0, q_sat = remd.validated_saturating_params(params)
            n_f = float(remd.validate_chain_length(model_name, total_beads))
        elif nonlinear:
            path = mck.PATH_QUADRATIC
            if kind != 1:
                raise ValueError(f"unsupported nonlinear potential kind for {model_name!r}")
            kappa = remd.quadratic_bias(model_name, params, float(temperature), Tref, Tscale)
            n_f = float(remd.validate_chain_length(model_name, N))
        else:
            path = mck.PATH_LINEAR
        mck.mc_sweep_numba(
            state, counters, rng, n_local=int(n_local), n_translation=int(n_translation),
            n_reptation=int(n_reptation), n_rotation=int(n_rotation), path=path, kind=kind,
            b=float(b), kappa=float(kappa), A0=float(A0), q_sat=float(q_sat), n_f=n_f,
            li=li, lin=lin, cs=float(contact_scale), kb=kb, gtab=gtab, equal_w=equal_w,
            n_cluster_sweeps=n_cluster_sweeps, cluster_max_step=cluster_max_step)
        return
    if kernel not in ("python", "numba"):
        raise ValueError(f"unresolved sampler kernel {kernel!r}")

    def _attempt(prop):
        idx = mvs.MOVE_INDEX[prop.move_type]
        counters[idx, 0] += 1  # proposed
        if not prop.ok:
            return
        counters[idx, 1] += 1  # geometrically valid
        if prop.state_changing:
            counters[idx, 2] += 1  # state changing
        if local_coop:
            # Only beads that moved, or whose neighbourhood gained/lost an
            # occupant, can change degree; their cached vs trial split degrees
            # give the exact contact deltas (sum_i k_i = 2*m) and delta_S.
            changes = mcc.trial_degree_changes(state, prop.moved, prop.new_sites)
            d_intra, d_inter = mcc.contact_delta_from_degree_changes(
                state, changes)
        else:
            changes = None
            d_intra, d_inter = mvs.proposal_delta(state, prop)
        d_bends = mvs.proposal_delta_bends(state, prop)
        if local_coop:
            # Local cooperativity: the linear term is exact in the contact
            # delta, and the cooperative term uses the O(moved) change in
            # sum_i g(k_eff_i).
            d_total = int(d_intra) + int(d_inter)
            if A0_coop == 0.0:
                d_contact = b * d_total
            else:
                d_S = mcc.delta_cooperative_sum_cached(
                    state, changes, q_sat_coop, weights)
                d_contact = b * d_total - A0_coop * d_S
            du = contact_scale * d_contact + kb * int(d_bends)
            accept = (du <= 0.0) or (rng.random() < math.exp(-du))
        elif label_blind:
            m_old = int(state.counts.intra) + int(state.counts.inter)
            m_new = m_old + int(d_intra) + int(d_inter)
            u_old = remd.reduced_contact_potential(
                m_old, temperature, model_name, params, Tref, Tscale,
                total_beads)
            u_new = remd.reduced_contact_potential(
                m_new, temperature, model_name, params, Tref, Tscale,
                total_beads)
            du = contact_scale * (u_new - u_old) + kb * int(d_bends)
            accept = (du <= 0.0) or (rng.random() < math.exp(-du))
        elif nonlinear:
            # Nonlinear intra term: evaluate the full per-chain contact potential
            # at the moved chain's OWN old and new intrachain count (never
            # approximate it as b*delta, and never evaluate it at the total
            # intrachain count).  Only the moved chain's m_alpha can change, so
            # every other chain's contribution cancels out of the difference.
            # The interchain term stays linear (b(T)*d_inter).
            alpha = int(prop.chain)
            m_old = int(state.intra_contacts_by_chain[alpha])
            m_new = m_old + int(d_intra)
            u_old = remd.reduced_contact_potential(
                m_old, temperature, model_name, params, Tref, Tscale, N)
            u_new = remd.reduced_contact_potential(
                m_new, temperature, model_name, params, Tref, Tscale, N)
            du = (li * (u_new - u_old) + lin * b * int(d_inter)
                  + kb * int(d_bends))
            # Draw a random number only for an unfavorable move (du > 0).
            accept = (du <= 0.0) or (rng.random() < math.exp(-du))
        else:
            du = b * (li * d_intra + lin * d_inter) + kb * d_bends
            # Draw a random number only for an unfavorable move (du > 0); the pure
            # helper then makes the identical decision on that draw.
            accept = (du <= 0.0) or metropolis_accept_delta(
                d_intra, d_inter, b, li, lin, rng.random(), kb, d_bends)
        if accept:
            mvs.apply_proposal(state, prop, (d_intra, d_inter), delta_bends=d_bends,
                               degree_changes=changes)
            if prop.state_changing:
                counters[idx, 3] += 1  # accepted (state-changing)
            if debug_contacts:
                mcc.assert_counts_match(state, f"after {prop.move_type}")
                mcs.assert_bends_match(state, f"after {prop.move_type}")

    for _ in range(int(n_local)):
        _attempt(mvs.propose_local(state, rng))
    for _ in range(int(n_translation)):
        _attempt(mvs.propose_translation(state, rng))
    for _ in range(int(n_reptation)):
        _attempt(mvs.propose_reptation(state, rng))
    for _ in range(int(n_rotation)):
        _attempt(mvs.propose_chain_rotation(state, rng))
    if n_cluster_sweeps > 0:
        mvs.cluster_translation_block(state, counters, rng, n_cluster_sweeps,
                                      cluster_max_step, debug=debug_contacts)


# ---------------------------------------------------------------------------
# Replica
# ---------------------------------------------------------------------------

@dataclass
class MultiReplica:
    """One temperature lane: fixed T, evolving multi-chain state, trajectories."""
    T: float
    state: MultiChainState
    move_counters: np.ndarray = field(default_factory=mvs.new_move_counters)
    u_traj: list = field(default_factory=list)
    eeff_traj: list = field(default_factory=list)
    m_intra_traj: list = field(default_factory=list)
    m_inter_traj: list = field(default_factory=list)
    f_inter_traj: list = field(default_factory=list)
    rg_traj: list = field(default_factory=list)          # mean per-chain Rg (lattice)
    rg2_traj: list = field(default_factory=list)         # mean per-chain Rg^2 (lattice)
    per_chain_rg_traj: list = field(default_factory=list)  # full (M,) Rg vector/cycle (lattice)
    std_chain_rg_traj: list = field(default_factory=list)  # std of per-chain Rg (lattice)
    lcs_traj: list = field(default_factory=list)         # largest cluster size
    lcf_traj: list = field(default_factory=list)         # largest cluster fraction
    n_clusters_traj: list = field(default_factory=list)  # number of chain clusters
    dc_lattice_traj: list = field(default_factory=list)  # degree of cohesion Dc (lattice)
    dc_over_L_traj: list = field(default_factory=list)   # dimensionless Dc / L
    n_bend_traj: list = field(default_factory=list)      # cached total 90-degree turns/cycle
    # Coordination observables (additive).  Per cycle: the total-degree
    # histogram h_0..h_6 (every model) and, for local-rule runs, S =
    # sum_i g(k_eff_i) with the split u_linear + u_coop = u - kappa_bend*n_bend.
    degree_hist_traj: list = field(default_factory=list)  # (7,) int64 per cycle
    coop_sum_traj: list = field(default_factory=list)
    u_linear_traj: list = field(default_factory=list)
    u_coop_traj: list = field(default_factory=list)
    # Post-burn-in accumulators (integer sums; never stored per cycle).
    coord_start_cycle: int = 0        # first accumulated cycle (_post_burnin)
    coord_n_post: int = 0             # number of accumulated cycles
    coord_joint: np.ndarray = field(  # bead counts by (k_intra, k_inter)
        default_factory=lambda: np.zeros((7, 7), dtype=np.int64))
    coord_k_intra_by_position: np.ndarray = None  # (N,) sums over chains+cycles
    coord_k_inter_by_position: np.ndarray = None
    # Independent-initialization provenance (recorded per lane; Change 2).
    init_seed: int = 0
    init_m_intra: int = 0
    init_m_inter: int = 0
    init_mean_chain_rg_lattice: float = 0.0  # lattice units (rg_scale applied downstream)
    init_largest_cluster_size: int = 0
    # Initial-state kind (equilibration v2): "dispersed", "aggregated",
    # "aggregated-compact" or "init_from"; reported only when not all dispersed.
    init_kind: str = "dispersed"
    # Cycles between recorded observables (--observable-stride; 1 = every cycle).
    obs_stride: int = 1

    def local_acceptance_rate(self) -> float:
        c = np.asarray(self.move_counters, dtype=np.int64)
        prop = int(c[:3, 0].sum())   # pivot, crankshaft, end
        acc = int(c[:3, 3].sum())
        return acc / prop if prop else float("nan")

    def translation_acceptance_rate(self) -> float:
        c = np.asarray(self.move_counters, dtype=np.int64)
        idx = mvs.MOVE_INDEX["chain_translation"]
        prop = int(c[idx, 0])
        acc = int(c[idx, 3])
        return acc / prop if prop else float("nan")

    def reptation_acceptance_rate(self) -> float:
        c = np.asarray(self.move_counters, dtype=np.int64)
        idx = mvs.MOVE_INDEX["reptation"]
        prop = int(c[idx, 0])
        acc = int(c[idx, 3])
        return acc / prop if prop else float("nan")

    def rotation_acceptance_rate(self) -> float:
        c = np.asarray(self.move_counters, dtype=np.int64)
        idx = mvs.MOVE_INDEX["rotation"]
        prop = int(c[idx, 0])
        acc = int(c[idx, 3])
        return acc / prop if prop else float("nan")

    def cluster_acceptance_rate(self) -> float:
        """Accepted / proposed cluster translations (NaN without the cluster row)."""
        c = np.asarray(self.move_counters, dtype=np.int64)
        idx = mvs.CLUSTER_MOVE_INDEX
        if c.shape[0] <= idx or not int(c[idx, 0]):
            return float("nan")
        return int(c[idx, 3]) / int(c[idx, 0])


# ---------------------------------------------------------------------------
# Worker (top-level, pickleable under Windows 'spawn')
# ---------------------------------------------------------------------------

def evolve_lane_worker(
    coords_unwrapped: np.ndarray, counts_tuple: Tuple[int, int], n_bend: int,
    intra_by_chain: np.ndarray,
    box_size: int, temperature: float, move_counters: np.ndarray,
    n_local: int, n_translation: int, n_reptation: int, n_rotation: int,
    model_name: str, params, Tref: float, Tscale: float,
    lambda_intra: float, lambda_inter: float, kappa_bend: float, seed: int,
    debug_contacts: bool, cooperativity: str = DEFAULT_COOPERATIVITY,
    degrees: np.ndarray = None, degree_weights=DEFAULT_DEGREE_WEIGHTS,
    kernel: str = "python", n_cluster_sweeps: int = 0, cluster_max_step: int = 1,
    obs_spec=None,
) -> Tuple[np.ndarray, Tuple[int, int], np.ndarray, int, np.ndarray, np.ndarray]:
    """Evolve one lane for a cycle without transferring trajectories.

    Only the bounded coordinate array, the two cached counts, the cached bend
    count, the per-chain intrachain cache, the optional per-bead degree cache, and
    the small move-counter block cross the process boundary (no growing trajectory
    lists, no shared mutable occupancy; the occupancy map is rebuilt lazily from
    the coordinates only if the Python kernel needs it).  These caches are carried
    exactly like the aggregate counts so serial and multiprocessing runs stay
    bit-identical.  With ``obs_spec`` (the arguments of
    :func:`_lane_structural_observables` after the state) the lane's state-only
    observables are computed here, in parallel, and appended to the result.
    """
    coords = np.asarray(coords_unwrapped, dtype=np.int64).copy()
    state = MultiChainState(
        coords_unwrapped=coords, site_owner=None,
        counts=ContactCounts.from_tuple(counts_tuple), box_size=int(box_size),
        n_bend=int(n_bend),
        intra_contacts_by_chain=np.asarray(intra_by_chain, dtype=np.int64).copy(),
        degrees=None if degrees is None else np.array(degrees, dtype=np.int64))
    counters = np.asarray(move_counters, dtype=np.int64).copy()
    rng = random.Random(int(seed))
    mc_sweep(state, counters, temperature, model_name, params, Tref, Tscale,
             lambda_intra, lambda_inter, n_local, n_translation, rng,
             n_reptation=n_reptation, n_rotation=n_rotation,
             debug_contacts=debug_contacts, kappa_bend=kappa_bend,
             cooperativity=cooperativity, degree_weights=degree_weights,
             kernel=kernel, n_cluster_sweeps=n_cluster_sweeps,
             cluster_max_step=cluster_max_step)
    out = (state.coords_unwrapped, state.counts.as_tuple(), counters,
           int(state.n_bend), state.intra_contacts_by_chain, state.degrees)
    if obs_spec is None:
        return out
    return out + (_lane_structural_observables(state, *obs_spec),)


# Keys of obs.cycle_observables that the cycle loop records.
_RECORDED_CYC_KEYS = (
    "m_intra", "m_inter", "m_total", "f_inter", "mean_chain_rg_lattice",
    "mean_chain_rg2_lattice", "per_chain_rg_lattice", "std_chain_rg_lattice",
    "largest_cluster_size", "largest_cluster_fraction", "n_clusters",
    "dc_lattice", "dc_over_L")


def _lane_structural_observables(state: MultiChainState, cluster_contact_threshold: int,
                                 kernel: str, track_degrees: bool, coop_q_sat: float,
                                 degree_weights):
    """Every recorded per-cycle observable that is a pure function of the STATE.

    Returns ``(cyc, coord, S)``: the recorded :func:`obs.cycle_observables` keys,
    the :func:`obs.split_degree_summary` of the per-bead degrees (cached for
    local-rule runs, else one oracle pass -- compiled when ``kernel`` is numba),
    and the local cooperative sum S (local-rule runs; else None).  Nothing here
    depends on the lane temperature, so the bundle is computed right after the
    lane sweep (in a worker when running in parallel) and travels with its state
    through the swaps; the main process adds the temperature-dependent terms.
    """
    mck = _kernel_module() if kernel == "numba" else None
    cyc = obs.cycle_observables(
        state, cluster_contact_threshold,
        pair_counts=(mck.interchain_pair_counts(state) if mck is not None else None))
    degrees = (state.degrees if state.degrees is not None
               else (mck.contact_degrees_split(state) if mck is not None
                     else mcc.contact_degrees_split(state)))
    coord = obs.split_degree_summary(degrees, state.n_chains, state.chain_length)
    S = (mcc.cooperative_sum_from_joint(coord["joint"], coop_q_sat, degree_weights)
         if track_degrees else None)
    return {k: cyc[k] for k in _RECORDED_CYC_KEYS}, coord, S


# Per-lane recorded trajectories: (attribute, dtype, rank).  A checkpoint stores
# each as one array and restores the Python list (1-D: Python ints / floats via
# tolist; 2-D: one ndarray row per record), exactly what the cycle loop builds.
TRAJECTORY_FIELDS = (
    ("u_traj", np.float64, 1), ("eeff_traj", np.float64, 1),
    ("m_intra_traj", np.int64, 1), ("m_inter_traj", np.int64, 1),
    ("f_inter_traj", np.float64, 1), ("rg_traj", np.float64, 1),
    ("rg2_traj", np.float64, 1), ("per_chain_rg_traj", np.float64, 2),
    ("std_chain_rg_traj", np.float64, 1), ("lcs_traj", np.int64, 1),
    ("lcf_traj", np.float64, 1), ("n_clusters_traj", np.int64, 1),
    ("dc_lattice_traj", np.float64, 1), ("dc_over_L_traj", np.float64, 1),
    ("n_bend_traj", np.int64, 1), ("degree_hist_traj", np.int64, 2),
    ("coop_sum_traj", np.float64, 1), ("u_linear_traj", np.float64, 1),
    ("u_coop_traj", np.float64, 1),
)

# How the last run_remd_multichain call ended (next cycle, early stop, resume
# provenance, burn-in window exactness, final walker maps).  Like
# LAST_SAMPLER_INFO, it keeps the 4-tuple return of run_remd_multichain intact.
LAST_RUN_INFO: dict = {}


def _traj_array(values, dtype, rank: int, width: int) -> np.ndarray:
    a = np.asarray(values, dtype=dtype)
    return a.reshape(-1) if rank == 1 else a.reshape(-1, width)


def _checkpoint_items(replicas, *, next_cycle, n_cycles, base_seed, swap_props, swap_accs,
                      lane_walker, walker_lane, walker_lane_history, obs_stride, M, N, L, Ts):
    """(name, array-or-callable) items of the full run state at a cycle boundary.

    Large per-lane arrays are callables so multichain_checkpoint.write_npz_atomic
    materializes one at a time.  Key names ``temperatures``, ``swap_props``,
    ``swap_accs`` and ``next_cycle`` are also read by optimize_ladder.py --window.
    """
    yield "next_cycle", np.int64(next_cycle)
    yield "n_cycles_at_write", np.int64(n_cycles)
    yield "base_seed", np.int64(base_seed)
    yield "observable_stride", np.int64(obs_stride)
    yield "M", np.int64(M)
    yield "N", np.int64(N)
    yield "L", np.int64(L)
    yield "temperatures", np.asarray(Ts, dtype=np.float64)
    yield "swap_props", np.array(swap_props, dtype=np.int64)
    yield "swap_accs", np.array(swap_accs, dtype=np.int64)
    yield "lane_walker", np.array(lane_walker, dtype=np.int64)
    yield "walker_lane", np.array(walker_lane, dtype=np.int64)
    yield "walker_lane_history", np.ascontiguousarray(walker_lane_history[:next_cycle])
    yield "coord_start_cycle", np.int64(replicas[0].coord_start_cycle if replicas else 0)
    for k, rep in enumerate(replicas):
        s = rep.state
        yield mcp.lane_key(k, "coords"), s.coords_unwrapped
        yield mcp.lane_key(k, "counts"), np.array(s.counts.as_tuple(), dtype=np.int64)
        yield mcp.lane_key(k, "n_bend"), np.int64(s.n_bend)
        yield mcp.lane_key(k, "intra_by_chain"), s.intra_contacts_by_chain
        if s.degrees is not None:
            yield mcp.lane_key(k, "degrees"), s.degrees
        yield mcp.lane_key(k, "move_counters"), rep.move_counters
        yield mcp.lane_key(k, "coord_joint"), rep.coord_joint
        yield mcp.lane_key(k, "coord_k_intra_by_position"), rep.coord_k_intra_by_position
        yield mcp.lane_key(k, "coord_k_inter_by_position"), rep.coord_k_inter_by_position
        yield mcp.lane_key(k, "coord_n_post"), np.int64(rep.coord_n_post)
        yield mcp.lane_key(k, "init_seed"), np.int64(rep.init_seed)
        yield mcp.lane_key(k, "init_m_intra"), np.int64(rep.init_m_intra)
        yield mcp.lane_key(k, "init_m_inter"), np.int64(rep.init_m_inter)
        yield (mcp.lane_key(k, "init_mean_chain_rg_lattice"),
               np.float64(rep.init_mean_chain_rg_lattice))
        yield mcp.lane_key(k, "init_largest_cluster_size"), np.int64(rep.init_largest_cluster_size)
        yield mcp.lane_key(k, "init_kind"), mcp.string_array(rep.init_kind)
        for attr, dtype, rank in TRAJECTORY_FIELDS:
            width = M if attr == "per_chain_rg_traj" else 7
            yield mcp.lane_key(k, attr), (
                lambda v=getattr(rep, attr), d=dtype, r=rank, w=width: _traj_array(v, d, r, w))


def _final_state_items(replicas, *, cycles_done, n_cycles, lane_walker, walker_lane,
                       M, N, L, Ts, fingerprint):
    """Lane states only (no trajectories): warm-start source and completion marker.

    Independent of worker count, kernel and paths, so serial and parallel runs
    write the same bytes.
    """
    yield "kind", mcp.string_array(mcp.FINAL_STATE_KIND)
    yield "format_version", np.int64(mcp.FINAL_STATE_FORMAT_VERSION)
    yield "fingerprint", mcp.string_array(fingerprint)
    yield "M", np.int64(M)
    yield "N", np.int64(N)
    yield "L", np.int64(L)
    yield "temperatures", np.asarray(Ts, dtype=np.float64)
    yield "cycles_done", np.int64(cycles_done)
    yield "n_cycles", np.int64(n_cycles)
    yield "lane_walker", np.array(lane_walker, dtype=np.int64)
    yield "walker_lane", np.array(walker_lane, dtype=np.int64)
    for k, rep in enumerate(replicas):
        s = rep.state
        yield mcp.lane_key(k, "coords"), s.coords_unwrapped
        yield mcp.lane_key(k, "counts"), np.array(s.counts.as_tuple(), dtype=np.int64)
        yield mcp.lane_key(k, "n_bend"), np.int64(s.n_bend)
        yield mcp.lane_key(k, "intra_by_chain"), s.intra_contacts_by_chain
        if s.degrees is not None:
            yield mcp.lane_key(k, "degrees"), s.degrees


def _replicas_from_checkpoint(ck: dict, Ts, M: int, N: int, L: int) -> List[MultiReplica]:
    """Rebuild every lane (state, caches, counters, trajectories, accumulators)."""
    if (int(ck["M"]), int(ck["N"]), int(ck["L"])) != (int(M), int(N), int(L)):
        raise mcp.CheckpointError("checkpoint M, N, L differ from the run")
    if not np.array_equal(np.asarray(ck["temperatures"], dtype=np.float64),
                          np.asarray(Ts, dtype=np.float64)):
        raise mcp.CheckpointError("checkpoint temperature ladder differs from the run")
    replicas: List[MultiReplica] = []
    for k, T in enumerate(Ts):
        def get(name, _k=k):
            return ck[mcp.lane_key(_k, name)]
        c = get("counts")
        deg_key = mcp.lane_key(k, "degrees")
        state = MultiChainState(
            coords_unwrapped=np.array(get("coords"), dtype=np.int64), site_owner=None,
            counts=ContactCounts(int(c[0]), int(c[1])), box_size=int(L),
            n_bend=int(get("n_bend")),
            intra_contacts_by_chain=np.array(get("intra_by_chain"), dtype=np.int64),
            degrees=np.array(ck[deg_key], dtype=np.int64) if deg_key in ck else None)
        mcs.validate_state(state, check_contacts=True)  # the caches must equal a recount
        rep = MultiReplica(T=float(T), state=state,
                           move_counters=np.array(get("move_counters"), dtype=np.int64))
        for attr, dtype, rank in TRAJECTORY_FIELDS:
            arr = np.asarray(get(attr), dtype=dtype)
            setattr(rep, attr, arr.tolist() if rank == 1 else [row.copy() for row in arr])
        rep.coord_start_cycle = int(ck["coord_start_cycle"])
        rep.coord_n_post = int(get("coord_n_post"))
        rep.coord_joint = np.array(get("coord_joint"), dtype=np.int64)
        rep.coord_k_intra_by_position = np.array(get("coord_k_intra_by_position"), dtype=np.int64)
        rep.coord_k_inter_by_position = np.array(get("coord_k_inter_by_position"), dtype=np.int64)
        rep.init_seed = int(get("init_seed"))
        rep.init_m_intra = int(get("init_m_intra"))
        rep.init_m_inter = int(get("init_m_inter"))
        rep.init_mean_chain_rg_lattice = float(get("init_mean_chain_rg_lattice"))
        rep.init_largest_cluster_size = int(get("init_largest_cluster_size"))
        rep.init_kind = str(get("init_kind")[()])
        rep.obs_stride = int(ck["observable_stride"])
        replicas.append(rep)
    return replicas


def coord_window_start(n_cycles: int, burnin_frac: float, stride: int = 1) -> int:
    """First cycle of the post-burn-in window shared by every consumer.

    With observables recorded every ``stride`` cycles there are
    ``ceil(n_cycles / stride)`` records; compute_statistics, the bend fraction
    and the diagnostics drop the first ``s = floor(n_records * burnin_frac)``,
    i.e. the cycles before ``s * stride``.  For stride 1 this is
    ``floor(n_cycles * burnin_frac)``, the historical value.
    """
    k = int(stride)
    n_records = -(-int(n_cycles) // k)
    return obs._post_burnin(n_records, burnin_frac) * k


def _lane_seed(base_seed: int, cycle: int, lane: int) -> int:
    """Deterministic per-lane, per-cycle seed (base, cycle, temperature lane)."""
    return int(base_seed) + 100_003 * int(cycle) + 131 * int(lane)


# Stride for independent per-lane INITIALIZATION seeds.  Chosen large and
# distinct from the per-cycle stride (100_003) and lane stride (131) used by
# ``_lane_seed`` so an initialization seed never coincides with any per-cycle
# sweep seed, and initialization RNG (numpy RandomState) is a different family
# from the sweep RNG (random.Random) besides.
INITIALIZATION_SEED_STRIDE = 1_000_003


def _init_lane_seed(base_seed: int, lane: int) -> int:
    """Deterministic per-lane initialization seed (independent starting states)."""
    return int(base_seed) + INITIALIZATION_SEED_STRIDE * int(lane)


INIT_STATES = ("dispersed", "aggregated", "aggregated-compact", "mixed")


def _lane_init_kinds(Ts, init_state: str, init_aggregated_above=None) -> List[str]:
    """Per-lane initial-state kind for ``--init-state`` (``mixed``: T >= T* aggregated)."""
    if init_state not in INIT_STATES:
        raise ValueError(f"init_state must be one of {INIT_STATES}, got {init_state!r}")
    Ts = [float(t) for t in Ts]
    if init_state == "mixed":
        if init_aggregated_above is None:
            raise ValueError("--init-state mixed requires --init-aggregated-above")
        tstar = float(init_aggregated_above)
        if not (min(Ts) <= tstar <= max(Ts)):
            raise ValueError(
                f"--init-aggregated-above {tstar:g} lies outside the ladder "
                f"[{min(Ts):g}, {max(Ts):g}]")
        return ["aggregated" if T >= tstar else "dispersed" for T in Ts]
    if init_aggregated_above is not None:
        raise ValueError("--init-aggregated-above applies only to --init-state mixed")
    return [init_state] * len(Ts)


def _init_lane_state(kind: str, M: int, N: int, L: int, seed: int,
                     track_degrees: bool) -> MultiChainState:
    """Build one lane's starting state (top level: runs in pool workers too)."""
    if kind == "dispersed":
        return mcs.initialize_dispersed_state(M, N, L, seed=seed, track_degrees=track_degrees)
    if kind == "aggregated":
        return mcs.initialize_aggregated_state(M, N, L, seed=seed, track_degrees=track_degrees)
    if kind == "aggregated-compact":
        return mcs.initialize_compact_aggregated_state(M, N, L, track_degrees=track_degrees)
    raise ValueError(f"unknown initial-state kind {kind!r}")


def _build_independent_replicas(
    Ts: np.ndarray, M: int, N: int, L: int, base_seed: int,
    cluster_contact_threshold: int, track_degrees: bool = False,
    init_state: str = "dispersed", init_aggregated_above=None, init_states=None,
    cluster_counters: bool = False, executor=None,
) -> List[MultiReplica]:
    """One independently initialized :class:`MultiReplica` per temperature lane.

    Each lane is grown from its own deterministic seed so REMD walkers do not all
    start from a single shared configuration.  Per-lane initial observables are
    recorded on the replica for the run summary.  Starting states are a pure
    function of (seed, lane, init options), so serial and multiprocessing runs
    share identical starting states; ``executor`` only parallelizes building them.

    ``init_state`` selects dispersed (default, unchanged), ``aggregated``
    (attach-growth, seeded per lane), ``aggregated-compact`` (deterministic
    serpentine globules; ``init_seed`` -1) or ``mixed`` (aggregated for lanes with
    T >= ``init_aggregated_above``).  ``init_states`` (a list of (M, N, 3) unwrapped
    coordinate arrays, one per lane) overrides it (``--init-from``); caches are
    rebuilt from the coordinates.  ``cluster_counters`` allocates the 7-row move
    counter block used when cluster moves are on.
    """
    nT = len(Ts)
    if init_states is not None:
        if len(init_states) != nT:
            raise ValueError(f"init_states has {len(init_states)} lanes, need {nT}")
        kinds = ["init_from"] * nT
        seeds = [-1] * nT
        states = [mcs.make_state(np.asarray(c, dtype=np.int64), L, track_degrees=track_degrees)
                  for c in init_states]
        for s in states:
            if s.coords_unwrapped.shape != (M, N, 3):
                raise ValueError(f"init state shape {s.coords_unwrapped.shape} != {(M, N, 3)}")
            mcs.validate_state(s)
    else:
        kinds = _lane_init_kinds(Ts, init_state, init_aggregated_above)
        seeds = [(-1 if kind == "aggregated-compact" else _init_lane_seed(base_seed, lane))
                 for lane, kind in enumerate(kinds)]
        args = [(kind, M, N, L, seed, track_degrees) for kind, seed in zip(kinds, seeds)]
        if executor is not None and any(k != "dispersed" for k in kinds):
            states = [f.result() for f in [executor.submit(_init_lane_state, *a) for a in args]]
        else:
            states = [_init_lane_state(*a) for a in args]
    replicas: List[MultiReplica] = []
    for lane, T in enumerate(Ts):
        state = states[lane]
        clu = obs.cluster_summary(state, cluster_contact_threshold)
        rep = MultiReplica(T=float(T), state=state)
        if cluster_counters:
            rep.move_counters = mvs.new_move_counters(cluster=True)
        rep.coord_k_intra_by_position = np.zeros(N, dtype=np.int64)
        rep.coord_k_inter_by_position = np.zeros(N, dtype=np.int64)
        rep.init_seed = int(seeds[lane])
        rep.init_kind = str(kinds[lane])
        rep.init_m_intra = int(state.counts.intra)
        rep.init_m_inter = int(state.counts.inter)
        rep.init_mean_chain_rg_lattice = float(mcs.per_chain_rg(state).mean())
        rep.init_largest_cluster_size = int(clu["largest_cluster_size"])
        replicas.append(rep)
    return replicas


# ---------------------------------------------------------------------------
# Main REMD loop
# ---------------------------------------------------------------------------

def run_remd_multichain(
    *, n_chains: int, chain_length: int, box_size: int, Ts: np.ndarray,
    local_sweeps_per_swap: int, translation_sweeps_per_swap: int, n_cycles: int,
    reptation_sweeps_per_swap: int = 1, rotation_sweeps_per_swap: int = 1,
    model_name: str, params, Tref: float, Tscale: float,
    lambda_intra: float = 1.0, lambda_inter: float = 1.0,
    kappa_bend: float = 0.0, cooperativity: str = DEFAULT_COOPERATIVITY,
    cluster_contact_threshold: int = 1,
    seed: int | None = None, n_workers: int = 1, verbose: bool = True,
    debug_contacts: bool = False,
    snapshot_writer=None, snapshot_stride: int = 1, snapshot_start_cycle: int = 0,
    degree_weights=DEFAULT_DEGREE_WEIGHTS, burnin_frac: float = 0.5,
    kernel: str = "python",
    init_state: str = "dispersed", init_aggregated_above=None, init_states=None,
    cluster_sweeps_per_swap: int = 0, cluster_max_step: int = 1,
    observable_stride: int = 1,
    resume: dict = None, checkpoint_every: int = 0, checkpoint_writer=None,
    stop_at_cycle: int = None, deadline: float = None,
) -> Tuple[List[MultiReplica], np.ndarray, np.ndarray, np.ndarray]:
    """Run multi-chain REMD.

    ``kappa_bend`` is the optional fixed reduced bending penalty applied to the
    total 90-degree-turn count (``kappa_bend == 0`` reproduces the contacts-only
    sampler exactly).  Returns ``(replicas, swap_props, swap_accs,
    walker_lane_history)`` where the last is ``(n_cycles, nT)`` giving each
    walker's lane index per cycle (for round-trip diagnostics).

    ``degree_weights`` weights k_intra/k_inter in the local cooperative term
    (local rule only).  ``burnin_frac`` sets the post-burn-in window of the
    coordination accumulators, with the same index rule as
    :func:`multichain_observables.compute_statistics` (default 0.5, the CLI
    default); it never affects sampling.

    ``init_state`` / ``init_aggregated_above`` / ``init_states`` choose the
    starting states (see :func:`_build_independent_replicas`); the default
    ``"dispersed"`` is the historical initialization, unchanged.

    ``cluster_sweeps_per_swap`` K > 0 adds K * n_clusters rigid cluster
    translations per lane and cycle (max step ``cluster_max_step``, see
    :func:`multichain_moves.cluster_translation_block`) after the rotation block,
    with a 7-row move-counter block; K = 0 (default) is the historical sampler.

    ``observable_stride`` k records the per-cycle observables only on cycles
    with ``cycle % k == 0`` (walker history, swaps and counters stay per cycle);
    k = 1 (default) records every cycle, as historically.

    Checkpoint / resume (equilibration v2): ``resume`` is a loaded checkpoint
    (multichain_checkpoint.load_npz) -- the lanes, counters, trajectories,
    accumulators, walker maps and swap counters are restored and sampling
    continues at its ``next_cycle`` (RNG streams are per (cycle, lane), so the
    continuation is bit-identical).  ``checkpoint_writer(next_cycle, items_fn)``,
    when given, is called after every ``checkpoint_every``-th cycle, before an
    early stop and at completion; ``items_fn()`` yields the run-state arrays.  The
    loop stops early (after a checkpoint) once ``stop_at_cycle`` cycles are done or
    ``time.perf_counter() >= deadline``.  How the call ended is reported in
    :data:`LAST_RUN_INFO`; after an early stop the walker history returned covers
    the cycles done.
    """
    obs_stride = int(observable_stride)
    if obs_stride < 1:
        raise ValueError("observable_stride must be >= 1")
    if seed is None:
        seed = random.SystemRandom().randrange(1, 2 ** 31)
    base_seed = int(seed)
    kappa_bend = float(kappa_bend)
    if not math.isfinite(kappa_bend) or kappa_bend < 0.0:
        raise ValueError(f"kappa_bend must be finite and >= 0, got {kappa_bend!r}")
    if _uses_label_blind_contacts(model_name):
        _label_blind_contact_scale(lambda_intra, lambda_inter)
    cooperativity = _validate_cooperativity(cooperativity, model_name)
    degree_weights = _validate_degree_weights(degree_weights, model_name,
                                              cooperativity)
    # The per-bead degree cache is populated only when the Hamiltonian needs it.
    track_degrees = _tracks_degrees(model_name, cooperativity)
    if track_degrees:
        coop_A0, coop_q_sat = remd.validated_saturating_params(params)
        coop_scale = _label_blind_contact_scale(lambda_intra, lambda_inter)
    # Environment-controlled contact debugging works even without the CLI flag.
    debug_contacts = bool(debug_contacts or mcc.DEBUG_CONTACTS)

    M = int(n_chains)
    N = int(chain_length)
    L = int(box_size)
    nT = len(Ts)
    n_cluster_sweeps = int(cluster_sweeps_per_swap)
    if n_cluster_sweeps < 0:
        raise ValueError("cluster_sweeps_per_swap must be >= 0")
    if n_cluster_sweeps > 0:
        cluster_max_step = mvs.validate_cluster_max_step(cluster_max_step, L)
    # Resolve the sweep kernel ("auto" runs a lockstep self-check; it uses its own
    # RNGs and states, so the run below is unaffected).  The sampled trajectory
    # does not depend on the kernel.
    kernel, kernel_info = resolve_sampler_kernel(
        kernel, model_name=model_name, params=params, Tref=Tref, Tscale=Tscale,
        M=M, N=N, L=L, Ts=Ts, lambda_intra=lambda_intra, lambda_inter=lambda_inter,
        kappa_bend=kappa_bend, cooperativity=cooperativity, degree_weights=degree_weights,
        local_sweeps_per_swap=local_sweeps_per_swap,
        translation_sweeps_per_swap=translation_sweeps_per_swap,
        reptation_sweeps_per_swap=reptation_sweeps_per_swap,
        rotation_sweeps_per_swap=rotation_sweeps_per_swap, verbose=verbose,
        cluster_sweeps_per_swap=n_cluster_sweeps, cluster_max_step=cluster_max_step)
    LAST_SAMPLER_INFO.clear()
    LAST_SAMPLER_INFO.update(kernel_info)
    n_local = int(local_sweeps_per_swap) * M * N
    n_translation = int(translation_sweeps_per_swap) * M
    n_reptation = int(reptation_sweeps_per_swap) * M
    n_rotation = int(rotation_sweeps_per_swap) * M

    executor = (
        ProcessPoolExecutor(max_workers=min(n_workers, nT),
                            mp_context=_mp.get_context("spawn"))
        if n_workers > 1 else None)

    try:
        if resume is None:
            # Each REMD lane begins from its OWN independently generated state
            # (deterministic per-lane seeds); no shared starting configuration.
            # The pool only parallelizes building non-dispersed starting states.
            replicas = _build_independent_replicas(
                Ts, M, N, L, base_seed, cluster_contact_threshold,
                track_degrees=track_degrees, init_state=init_state,
                init_aggregated_above=init_aggregated_above, init_states=init_states,
                cluster_counters=n_cluster_sweeps > 0, executor=executor)
            start_cycle = 0
        else:
            replicas = _replicas_from_checkpoint(resume, Ts, M, N, L)
            start_cycle = int(resume["next_cycle"])
            if int(resume["observable_stride"]) != obs_stride:
                raise mcp.CheckpointError("checkpoint observable stride differs")
            if int(resume["base_seed"]) != base_seed:
                raise mcp.CheckpointError("checkpoint seed differs")
            if start_cycle > n_cycles:
                raise mcp.CheckpointError(
                    f"checkpoint is at cycle {start_cycle} > --n-cycles {n_cycles}")
        # Coordination accumulators use exactly compute_statistics' burn-in index
        # (in recorded samples; with an observable stride k the window starts at
        # cycle s*k, s = floor(n_records * burnin_frac) -- floor(n_cycles *
        # burnin_frac) for k = 1).
        coord_start = coord_window_start(n_cycles, burnin_frac, obs_stride)
        window_exact = True
        if resume is not None and coord_start != int(resume["coord_start_cycle"]):
            # --n-cycles changed: the window moved.  Exact if nothing of the new
            # window has been sampled yet (reset the sums); otherwise keep the
            # window already being accumulated and say so.
            old = int(resume["coord_start_cycle"])
            if start_cycle <= coord_start or old >= start_cycle:
                # Nothing of the new window was sampled yet, or nothing has been
                # accumulated at all: start the sums afresh.
                for rep in replicas:
                    rep.coord_joint = np.zeros((7, 7), dtype=np.int64)
                    rep.coord_k_intra_by_position = np.zeros(N, dtype=np.int64)
                    rep.coord_k_inter_by_position = np.zeros(N, dtype=np.int64)
                    rep.coord_n_post = 0
                if coord_start < start_cycle:
                    # The new window began before the checkpoint, which never
                    # accumulated it: the earliest cycle still available is the first
                    # recorded cycle >= start_cycle.
                    window_exact = False
                    later = -(-start_cycle // obs_stride) * obs_stride
                    warnings.warn(
                        f"--n-cycles changed on resume: the coordination post-burn-in "
                        f"window should start at cycle {coord_start}, but the checkpoint "
                        f"(cycle {start_cycle}) has not accumulated it; it starts at cycle "
                        f"{later} instead.  Only the coord_* NPZ keys are affected.",
                        RuntimeWarning, stacklevel=2)
                    coord_start = later
            else:
                window_exact = False
                warnings.warn(
                    f"--n-cycles changed on resume: the coordination post-burn-in window "
                    f"would start at cycle {coord_start}, but the checkpoint (cycle "
                    f"{start_cycle}) already accumulates from cycle {old}; keeping {old}. "
                    f"Only the coord_* NPZ keys are affected.", RuntimeWarning, stacklevel=2)
                coord_start = old
        for rep in replicas:
            rep.coord_start_cycle = int(coord_start)
            rep.obs_stride = int(obs_stride)

        if resume is None:
            swap_props = np.zeros(max(nT - 1, 0), dtype=np.int64)
            swap_accs = np.zeros(max(nT - 1, 0), dtype=np.int64)
            lane_walker = np.arange(nT, dtype=np.int64)   # walker currently in lane k
            walker_lane = np.arange(nT, dtype=np.int64)   # lane of walker w
        else:
            swap_props = np.array(resume["swap_props"], dtype=np.int64)
            swap_accs = np.array(resume["swap_accs"], dtype=np.int64)
            lane_walker = np.array(resume["lane_walker"], dtype=np.int64)
            walker_lane = np.array(resume["walker_lane"], dtype=np.int64)
        walker_lane_history = np.empty((n_cycles, nT), dtype=np.int32)
        if resume is not None:
            walker_lane_history[:start_cycle] = resume["walker_lane_history"]
            # Everything was copied out: free the loaded arrays (they can be GBs)
            # for the rest of the run, including the caller's reference.
            resume.clear()

        save_configurations = snapshot_writer is not None
        report_every = max(1, n_cycles // 10)
        obs_spec = (cluster_contact_threshold, kernel, track_degrees,
                    coop_q_sat if track_degrees else 1.0, degree_weights)
        t_report = time.perf_counter()
        next_cycle = start_cycle
        stopped = False

        def items_fn(nc):
            return _checkpoint_items(
                replicas, next_cycle=nc, n_cycles=n_cycles, base_seed=base_seed,
                swap_props=swap_props, swap_accs=swap_accs, lane_walker=lane_walker,
                walker_lane=walker_lane, walker_lane_history=walker_lane_history,
                obs_stride=obs_stride, M=M, N=N, L=L, Ts=Ts)

        for cycle in range(start_cycle, n_cycles):
            record = cycle % obs_stride == 0
            do_snapshot = (
                save_configurations and cycle >= snapshot_start_cycle
                and ((cycle - snapshot_start_cycle) % snapshot_stride) == 0)
            need_obs = record or do_snapshot
            # State-only observables per lane, computed right after its sweep
            # and carried with the state through the swaps below.
            pending = [None] * nT
            if executor is not None:
                futures = [
                    executor.submit(
                        evolve_lane_worker,
                        replicas[k].state.coords_unwrapped,
                        replicas[k].state.counts.as_tuple(),
                        int(replicas[k].state.n_bend),
                        replicas[k].state.intra_contacts_by_chain,
                        L, replicas[k].T, replicas[k].move_counters,
                        n_local, n_translation, n_reptation, n_rotation,
                        model_name, params, Tref, Tscale,
                        lambda_intra, lambda_inter, kappa_bend,
                        _lane_seed(base_seed, cycle, k), debug_contacts,
                        cooperativity, replicas[k].state.degrees, degree_weights, kernel,
                        n_cluster_sweeps, cluster_max_step,
                        obs_spec if need_obs else None)
                    for k in range(nT)]
                for k, fut in enumerate(futures):
                    res = fut.result()
                    (coords, counts_tuple, counters, n_bend, intra_by_chain,
                     degrees) = res[:6]
                    if need_obs:
                        pending[k] = res[6]
                    rep = replicas[k]
                    rep.state = MultiChainState(
                        coords_unwrapped=np.asarray(coords, dtype=np.int64),
                        site_owner=None,  # built lazily if a Python reader needs it
                        counts=ContactCounts.from_tuple(counts_tuple), box_size=L,
                        n_bend=int(n_bend),
                        intra_contacts_by_chain=np.asarray(
                            intra_by_chain, dtype=np.int64),
                        degrees=degrees)
                    rep.move_counters = counters
            else:
                for k, rep in enumerate(replicas):
                    rng = random.Random(_lane_seed(base_seed, cycle, k))
                    mc_sweep(rep.state, rep.move_counters, rep.T, model_name,
                             params, Tref, Tscale, lambda_intra, lambda_inter,
                             n_local, n_translation, rng,
                             n_reptation=n_reptation, n_rotation=n_rotation,
                             debug_contacts=debug_contacts, kappa_bend=kappa_bend,
                             cooperativity=cooperativity,
                             degree_weights=degree_weights, kernel=kernel,
                             n_cluster_sweeps=n_cluster_sweeps,
                             cluster_max_step=cluster_max_step)
                    if need_obs:
                        pending[k] = _lane_structural_observables(rep.state, *obs_spec)

            # Even/odd adjacent swaps (temperatures fixed to lanes).  The actual
            # production swap operation is attempt_swap; the deterministic
            # per-(cycle, pair) RNG keeps serial and multiprocessing runs
            # identical (swaps always run in the main process).
            start = cycle % 2
            for k in range(start, nT - 1, 2):
                swap_props[k] += 1
                swap_rng = random.Random(_lane_seed(base_seed, cycle, 1000 + k))
                if attempt_swap(replicas[k], replicas[k + 1], model_name, params,
                                Tref, Tscale, lambda_intra, lambda_inter,
                                swap_rng, cooperativity=cooperativity,
                                degree_weights=degree_weights):
                    swap_accs[k] += 1
                    wa, wb = lane_walker[k], lane_walker[k + 1]
                    lane_walker[k], lane_walker[k + 1] = wb, wa
                    walker_lane[wa], walker_lane[wb] = k + 1, k
                    pending[k], pending[k + 1] = pending[k + 1], pending[k]
            walker_lane_history[cycle] = walker_lane

            # Observable recording (main process: only the temperature-dependent
            # terms are evaluated here).
            if do_snapshot:
                snap_coords = np.empty((nT, M, N, 3), dtype=np.int64)
                snap_mi = np.empty(nT, dtype=np.int64)
                snap_me = np.empty(nT, dtype=np.int64)
                snap_rg2 = np.empty(nT, dtype=np.float64)
                snap_lcs = np.empty(nT, dtype=np.int64)
                snap_hist = np.empty((nT, 7), dtype=np.int64)
                snap_S = np.empty(nT, dtype=np.float64)

            for k, rep in (enumerate(replicas) if need_obs else ()):
                cyc, coord, S = pending[k]
                if record:
                    u = reduced_potential_state(
                        rep.state, rep.T, model_name, params, Tref, Tscale,
                        lambda_intra, lambda_inter, kappa_bend,
                        cooperativity=cooperativity, degree_weights=degree_weights)
                    rep.u_traj.append(u)
                    rep.eeff_traj.append(rep.T * u)
                    rep.m_intra_traj.append(cyc["m_intra"])
                    rep.m_inter_traj.append(cyc["m_inter"])
                    rep.f_inter_traj.append(cyc["f_inter"])
                    rep.rg_traj.append(cyc["mean_chain_rg_lattice"])
                    rep.rg2_traj.append(cyc["mean_chain_rg2_lattice"])
                    rep.per_chain_rg_traj.append(
                        np.asarray(cyc["per_chain_rg_lattice"], dtype=np.float64))
                    rep.std_chain_rg_traj.append(cyc["std_chain_rg_lattice"])
                    rep.lcs_traj.append(cyc["largest_cluster_size"])
                    rep.lcf_traj.append(cyc["largest_cluster_fraction"])
                    rep.n_clusters_traj.append(cyc["n_clusters"])
                    rep.dc_lattice_traj.append(cyc["dc_lattice"])
                    rep.dc_over_L_traj.append(cyc["dc_over_L"])
                    # Cached total bend count (O(1) read); additive supplementary
                    # observable, never alters sampling.
                    rep.n_bend_traj.append(int(rep.state.n_bend))
                    # Coordination observables (additive; never alter sampling).
                    # Per-bead split degrees come from the cache when the run
                    # tracks them, otherwise from one O(M*N) oracle pass.
                    rep.degree_hist_traj.append(coord["degree_hist"])
                    if cycle >= coord_start:
                        rep.coord_joint += coord["joint"]
                        rep.coord_k_intra_by_position += coord["k_intra_by_position"]
                        rep.coord_k_inter_by_position += coord["k_inter_by_position"]
                        rep.coord_n_post += 1
                    if track_degrees:
                        b_T = remd.reduced_bias(model_name, params, rep.T, Tref, Tscale)
                        rep.coop_sum_traj.append(S)
                        rep.u_linear_traj.append(
                            coop_scale * float(b_T) * cyc["m_total"])
                        rep.u_coop_traj.append(-coop_scale * coop_A0 * S)
                if do_snapshot:
                    snap_coords[k] = rep.state.coords_unwrapped
                    snap_mi[k] = cyc["m_intra"]
                    snap_me[k] = cyc["m_inter"]
                    snap_rg2[k] = cyc["mean_chain_rg2_lattice"]
                    snap_lcs[k] = cyc["largest_cluster_size"]
                    snap_hist[k] = coord["degree_hist"]
                    if track_degrees:
                        snap_S[k] = S

            if do_snapshot:
                snapshot_writer.append(
                    cycle=cycle, coordinates=snap_coords,
                    walker_id=lane_walker.astype(np.int64),
                    m_intra=snap_mi, m_inter=snap_me,
                    mean_chain_rg2=snap_rg2, largest_cluster_size=snap_lcs,
                    degree_histogram=snap_hist,
                    cooperative_sum=snap_S if track_degrees else None)

            if verbose and (cycle + 1) % report_every == 0:
                rates = " ".join(
                    f"{swap_accs[k] / swap_props[k]:.2f}" if swap_props[k] else "n/a"
                    for k in range(nT - 1))
                now = time.perf_counter()
                print(f"  cycle {cycle + 1:>5}/{n_cycles}  swap: {rates}  "
                      f"[{(now - t_report) / report_every:.3f} s/cycle]", flush=True)
                t_report = now

            # Cycle boundary: checkpoint / early stop (equilibration v2).
            next_cycle = cycle + 1
            stopped = next_cycle < n_cycles and (
                (stop_at_cycle is not None and next_cycle >= int(stop_at_cycle))
                or (deadline is not None and time.perf_counter() >= deadline))
            if checkpoint_writer is not None and (
                    stopped or next_cycle == n_cycles
                    or (int(checkpoint_every) > 0 and next_cycle % int(checkpoint_every) == 0)):
                checkpoint_writer(next_cycle, lambda nc=next_cycle: items_fn(nc))
            if stopped:
                break
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    LAST_RUN_INFO.clear()
    LAST_RUN_INFO.update(
        next_cycle=int(next_cycle), n_cycles=int(n_cycles), stopped=bool(stopped),
        resumed_from=(None if resume is None else int(start_cycle)),
        coord_window_exact=bool(window_exact),
        lane_walker=lane_walker.copy(), walker_lane=walker_lane.copy())
    if stopped:
        return replicas, swap_props, swap_accs, walker_lane_history[:next_cycle]
    return replicas, swap_props, swap_accs, walker_lane_history


# ---------------------------------------------------------------------------
# Post-processing helpers
# ---------------------------------------------------------------------------

def _traj_dicts(replicas: List[MultiReplica]) -> List[dict]:
    return [{
        "u": rep.u_traj, "effective_energy": rep.eeff_traj,
        "m_intra": rep.m_intra_traj, "m_inter": rep.m_inter_traj,
        "f_inter": rep.f_inter_traj,
        "mean_chain_rg_lattice": rep.rg_traj,
        "mean_chain_rg2_lattice": rep.rg2_traj,
        "std_chain_rg_lattice": rep.std_chain_rg_traj,
        "per_chain_rg_lattice": rep.per_chain_rg_traj,
        "largest_cluster_size": rep.lcs_traj,
        "largest_cluster_fraction": rep.lcf_traj,
        "n_clusters": rep.n_clusters_traj,
        "dc_lattice": rep.dc_lattice_traj,
        "dc_over_L": rep.dc_over_L_traj,
        # M carried per lane so contact normalization uses an explicit chain
        # count (never inferred from cluster sizes).
        "n_chains": rep.state.n_chains,
        # Coordination observables (the local-rule series are empty otherwise).
        "degree_hist": rep.degree_hist_traj,
        "coop_sum": rep.coop_sum_traj,
        "u_linear": rep.u_linear_traj,
        "u_coop": rep.u_coop_traj,
    } for rep in replicas]


def _coordination_distributions(replicas, M: int, N: int) -> dict:
    """``coord_*`` distribution keys from the per-lane coordination observables.

    Everything except the per-cycle histogram trajectory uses the run's
    post-burn-in accumulators (window start ``coord_post_burnin_start_cycle``).
    Probabilities are bead fractions; lanes without post-burn-in samples are NaN.
    """
    nT = len(replicas)
    n_post = np.array([int(r.coord_n_post) for r in replicas], dtype=np.int64)
    joint = np.array([r.coord_joint for r in replicas], dtype=np.int64).reshape(
        nT, 7, 7)
    k_intra = np.array([r.coord_k_intra_by_position for r in replicas],
                       dtype=np.int64).reshape(nT, N)
    k_inter = np.array([r.coord_k_inter_by_position for r in replicas],
                       dtype=np.int64).reshape(nT, N)
    degree_counts = np.zeros((nT, 7), dtype=np.int64)  # by total k = a + e
    for a in range(7):
        for e in range(7 - a):
            degree_counts[:, a + e] += joint[:, a, e]
    with np.errstate(invalid="ignore", divide="ignore"):
        bead_samples = (n_post * M * N).astype(float)[:, None]
        chain_samples = (n_post * M).astype(float)[:, None]
        P_degree = degree_counts / bead_samples
        out = {
            "coord_degree_values": obs.DEGREE_VALUES.copy(),
            "coord_degree_hist": np.array(
                [np.asarray(r.degree_hist_traj, dtype=np.int64).reshape(-1, 7)
                 for r in replicas], dtype=np.int64),
            "coord_post_burnin_start_cycle": np.array(
                [int(r.coord_start_cycle) for r in replicas], dtype=np.int64),
            "coord_n_post_cycles": n_post,
            "coord_P_degree": P_degree,
            "coord_joint_counts": joint,
            "coord_P_joint": joint / bead_samples[:, :, None],
            "coord_mean_degree_by_position": (k_intra + k_inter) / chain_samples,
            "coord_mean_degree_intra_by_position": k_intra / chain_samples,
            "coord_mean_degree_inter_by_position": k_inter / chain_samples,
        }
    if replicas and replicas[0].coop_sum_traj:
        S_mean, S_std = [], []
        for r in replicas:
            # coord_start_cycle is a cycle index; records are every obs_stride cycles
            # and coord_start_cycle is a multiple of it (coord_window_start).
            first = int(r.coord_start_cycle) // max(1, int(r.obs_stride))
            post = np.asarray(r.coop_sum_traj, dtype=float)[first:]
            S_mean.append(float(post.mean()) if post.size else float("nan"))
            S_std.append(float(post.std(ddof=0)) if post.size else float("nan"))
        out["coord_S_mean"] = np.array(S_mean, dtype=float)
        out["coord_S_std"] = np.array(S_std, dtype=float)
    return out


def _bend_fraction_by_temp(replicas, M: int, N: int, burnin_frac: float
                           ) -> np.ndarray:
    """Post-burn-in mean bend fraction n_bend_total / (M * (N - 2)) per lane.

    ``n_bend_total`` is the total 90-degree-turn count summed over all M chains,
    and each chain has ``N - 2`` interior angle centers, so the maximally-bent
    reference is ``M * (N - 2)``.  Additive summary of the cached bend-count
    trajectory; NaN for lanes with no post-burn-in samples and, for every lane,
    when the chains are too short to bend (N <= 2).
    """
    denom = int(M) * (int(N) - 2)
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


def summarize_results(replicas, Ts, burnin_frac, rg_scale):
    traj = _traj_dicts(replicas)
    n_chains = replicas[0].state.n_chains if replicas else None
    results = obs.compute_statistics(traj, Ts, burnin_frac=burnin_frac,
                                     rg_scale=rg_scale, n_chains=n_chains)
    for rep, r in zip(replicas, results):
        r["local_acceptance_rate"] = rep.local_acceptance_rate()
        r["translation_acceptance_rate"] = rep.translation_acceptance_rate()
        r["reptation_acceptance_rate"] = rep.reptation_acceptance_rate()
        r["rotation_acceptance_rate"] = rep.rotation_acceptance_rate()
    return results


def build_run_distributions(replicas, Ts, *, burnin_frac, rg_bins, rg_scale):
    dist = obs.build_distributions(
        _traj_dicts(replicas), Ts, burnin_frac=burnin_frac, rg_bins=rg_bins,
        rg_scale=rg_scale)
    # Additive bending trajectories/observables (never touch the canonical
    # contact/Rg distributions).  ``n_bends`` is the per-lane per-cycle total
    # 90-degree-turn count; ``bend_fraction`` is its post-burn-in mean divided by
    # the maximally-bent reference M*(N-2) (NaN for N <= 2).
    M = replicas[0].state.n_chains if replicas else 0
    N = replicas[0].state.chain_length if replicas else 0
    dist["n_bends"] = np.array(
        [np.asarray(r.n_bend_traj, dtype=np.int64) for r in replicas],
        dtype=np.int64) if replicas else np.zeros((0, 0), dtype=np.int64)
    dist["bend_fraction"] = _bend_fraction_by_temp(replicas, M, N, burnin_frac)
    if replicas:
        dist.update(_coordination_distributions(replicas, M, N))
    return dist


def _coordination_metadata(model_name, cooperativity, degree_weights) -> dict:
    """Shared NPZ / run-summary / snapshot provenance of the coordination layer."""
    return {
        "degree_cache_enabled": bool(_tracks_degrees(model_name, cooperativity)),
        "degree_weight_intra": float(degree_weights[0]),
        "degree_weight_inter": float(degree_weights[1]),
        "coordination_observables_schema_version":
            int(mcio.COORDINATION_OBSERVABLES_SCHEMA_VERSION),
    }


def attach_metadata(dist: dict, *, M, N, L, Ts, seed, model_name, param_names,
                    model_params, Tref, Tscale, lambda_intra, lambda_inter,
                    local_sweeps_per_swap, translation_sweeps_per_swap, n_cycles,
                    burnin_frac, cluster_contact_threshold, parameter_source,
                    fit_summary_json, reptation_sweeps_per_swap=1,
                    rotation_sweeps_per_swap=1, kappa_bend=0.0,
                    fit_chain_length=None,
                    cooperativity=DEFAULT_COOPERATIVITY,
                    degree_weights=DEFAULT_DEGREE_WEIGHTS) -> dict:
    """Inject full model + run provenance into a distributions/summary dict."""
    cooperativity = _validate_cooperativity(cooperativity, model_name)
    degree_weights = _validate_degree_weights(degree_weights, model_name,
                                              cooperativity)
    dist["schema_version"] = int(SCHEMA_VERSION)
    dist["model_api_version"] = int(MODEL_API_VERSION)
    dist["model_name"] = str(model_name)
    dist["param_names"] = np.array(list(param_names))
    dist["model_params"] = np.array([float(v) for v in model_params], dtype=float)
    dist["Tref"] = float(Tref)
    dist["Tscale"] = float(Tscale)
    dist["lambda_intra"] = float(lambda_intra)
    dist["lambda_inter"] = float(lambda_inter)
    # Contact-potential contract.  hs and saturating_cooperative_contact use one
    # label-blind total-contact Hamiltonian; the other models retain the split
    # per-chain-intra / linear-inter definition.
    # potential_definition is the single-chain u_contact actually sampled and
    # multichain_potential_definition is the assembled multi-chain potential;
    # potential_normalization names the model's state normalization ("" for
    # linear models) and m_ref is the contact-number reference (0 everywhere).
    spec = remd.MODEL_REGISTRY[model_name]
    dist["potential_kind"] = str(spec["potential_kind"])
    dist["quadratic_contact_scope"] = _contact_scope(model_name, cooperativity)
    dist["nonlinear_contact_scope"] = _contact_scope(model_name, cooperativity)
    dist["cooperativity"] = str(cooperativity)
    dist["interchain_contact_model"] = _interchain_contact_model(model_name)
    dist["quadratic_normalization"] = (
        "m_chain^2/(2*N)" if spec["potential_kind"] == "contact_quadratic" else "")
    dist["potential_definition"] = str(spec["potential_definition"])
    dist["potential_normalization"] = str(spec["potential_normalization"] or "")
    dist["m_ref"] = int(spec["m_ref"])
    dist["configuration_dependent"] = bool(spec["configuration_dependent"])
    dist["state_observable"] = str(spec["state_observable"])
    dist["multichain_potential_definition"] = \
        _multichain_potential_definition(model_name, cooperativity, degree_weights)
    dist.update(_coordination_metadata(model_name, cooperativity, degree_weights))
    if str(spec["potential_kind"]) in {
        "saturating_cooperative", "local_coordination_saturation"
    }:
        # Named saturating parameters alongside the packed model_params vector,
        # mirroring the single-chain sampler's convention.
        _A0, _q_sat = remd.validated_saturating_params(model_params)
        dist["A0"] = float(_A0)
        dist["q_sat"] = float(_q_sat)
    dist["runtime_chain_length"] = int(N)
    dist["fit_chain_length"] = int(-1 if fit_chain_length is None
                                   else fit_chain_length)
    # Additive bending-penalty provenance (metadata only; the trajectories
    # ``n_bends`` / ``bend_fraction`` are attached in build_run_distributions).
    dist["kappa_bend"] = float(kappa_bend)
    dist["bending_enabled"] = bool(float(kappa_bend) != 0.0)
    dist["bend_definition"] = BEND_DEFINITION
    dist["M"] = int(M)
    dist["N"] = int(N)
    dist["L"] = int(L)
    dist["n_beads"] = int(M * N)
    dist["volume_fraction"] = float(M * N) / float(L ** 3)
    dist["seed"] = int(seed)
    dist["temperatures"] = np.asarray(Ts, dtype=float)
    dist["local_sweeps_per_swap"] = int(local_sweeps_per_swap)
    dist["translation_sweeps_per_swap"] = int(translation_sweeps_per_swap)
    dist["reptation_sweeps_per_swap"] = int(reptation_sweeps_per_swap)
    dist["rotation_sweeps_per_swap"] = int(rotation_sweeps_per_swap)
    dist["local_proposals_per_cycle"] = int(local_sweeps_per_swap) * M * N
    dist["translation_proposals_per_cycle"] = int(translation_sweeps_per_swap) * M
    dist["reptation_proposals_per_cycle"] = int(reptation_sweeps_per_swap) * M
    dist["rotation_proposals_per_cycle"] = int(rotation_sweeps_per_swap) * M
    dist["n_cycles"] = int(n_cycles)
    dist["burnin_frac"] = float(burnin_frac)
    dist["cluster_contact_threshold"] = int(cluster_contact_threshold)
    dist["parameter_source"] = str(parameter_source)
    dist["fit_summary_json"] = str(fit_summary_json) if fit_summary_json else ""
    # Per-temperature reduced bias (model-independent bookkeeping).  The potential
    # is no longer described by a single b(T) curve once the model is nonlinear in
    # m, so the linear coefficient b(T) and the quadratic coefficient kappa(T)
    # (coefficient of m^2/(2N); exactly 0 for linear models AND for the
    # saturating-cooperative model, which has no m^2/(2N) term at all -- read
    # potential_definition, A0 and q_sat for that one) are stored separately.
    # reduced_bias_by_temperature is retained (== the linear coefficient) for
    # backward compatibility.
    linear_coeff = np.array(
        [remd.reduced_bias(model_name, model_params, float(T), Tref, Tscale)
         for T in Ts], dtype=float)
    quadratic_coeff = np.array(
        [remd.quadratic_bias(model_name, model_params, float(T), Tref, Tscale)
         for T in Ts], dtype=float)
    dist["reduced_bias_by_temperature"] = linear_coeff
    dist["linear_coefficient_by_temperature"] = linear_coeff
    dist["quadratic_coefficient_by_temperature"] = quadratic_coeff
    return dist


# ---------------------------------------------------------------------------
# Plotting (lazy; minimal smoke plots)
# ---------------------------------------------------------------------------

def make_plots(results, dist, out_prefix: str) -> None:
    plt = _import_matplotlib()
    if plt is None:
        print("  [plot] matplotlib unavailable; skipping plots")
        return
    Ts = [r["T"] for r in results]

    def col(key):
        return [r.get(key, float("nan")) for r in results]

    # Error bars are standard errors of the mean (std/sqrt(ESS), autocorrelation
    # corrected) -- NOT the *_std ensemble fluctuation widths, which measure the
    # physical spread of the distribution rather than the uncertainty on its mean.
    fig, axes = plt.subplots(1, 4, figsize=(20, 4))
    axes[0].errorbar(Ts, col("Rg_mean"), yerr=col("Rg_sem"), fmt="o-", capsize=3)
    axes[0].set_xlabel("T"); axes[0].set_ylabel("mean per-chain Rg")
    axes[1].errorbar(Ts, col("m_intra_mean"), yerr=col("m_intra_sem"),
                     fmt="o-", capsize=3, label="m_intra")
    axes[1].errorbar(Ts, col("m_inter_mean"), yerr=col("m_inter_sem"),
                     fmt="s-", capsize=3, label="m_inter")
    axes[1].set_xlabel("T"); axes[1].set_ylabel("mean contacts"); axes[1].legend()
    axes[2].errorbar(Ts, col("largest_cluster_fraction_mean"),
                     yerr=col("largest_cluster_fraction_sem"), fmt="o-", capsize=3)
    axes[2].set_xlabel("T"); axes[2].set_ylabel("largest cluster fraction")
    axes[3].errorbar(Ts, col("Dc_over_L_mean"), yerr=col("Dc_over_L_sem"),
                     fmt="o-", capsize=3)
    # Uncorrelated uniform chain COMs give Dc/L = 0.4803; aggregation falls below it.
    axes[3].axhline(0.4803, ls="--", color="gray", label="uncorrelated")
    axes[3].set_xlabel("T"); axes[3].set_ylabel("Dc / L"); axes[3].legend()
    fig.tight_layout()
    path = f"{out_prefix}_observables.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"Saved {path}")


# ---------------------------------------------------------------------------
# CLI helpers
# ---------------------------------------------------------------------------

def _resolve_temperatures(args) -> Tuple[np.ndarray, str]:
    if args.temps_from_npz is not None:
        return remd.load_temperatures_from_npz(args.temps_from_npz), \
            f"npz:{args.temps_from_npz}"
    if args.temps is not None:
        Ts = remd.validate_temperature_ladder(
            np.array(remd.parse_params_string(args.temps), dtype=float))
        return Ts, "cli:--temps"
    if args.nT < 2:
        raise ValueError("--nT must be >= 2")
    if args.Tmax <= args.Tmin:
        raise ValueError("--Tmax must be greater than --Tmin")
    return np.linspace(args.Tmin, args.Tmax, args.nT), "linspace"


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Replica-exchange MC for the multi-chain lattice aggregation model.")
    ap.add_argument("--n-chains", type=int, default=4, dest="n_chains")
    ap.add_argument("--N", type=int, default=20, help="beads per chain")
    ap.add_argument("--box-size", type=int, default=16, dest="box_size")
    ap.add_argument("--local-sweeps-per-swap", type=int, default=1,
                    dest="local_sweeps_per_swap")
    ap.add_argument("--translation-sweeps-per-swap", type=int, default=1,
                    dest="translation_sweeps_per_swap")
    ap.add_argument("--reptation-sweeps-per-swap", type=int, default=1,
                    dest="reptation_sweeps_per_swap")
    ap.add_argument("--rotation-sweeps-per-swap", type=int, default=1,
                    dest="rotation_sweeps_per_swap")
    ap.add_argument("--n-cycles", type=int, default=200, dest="n_cycles")
    ap.add_argument("--lambda-intra", type=float, default=1.0, dest="lambda_intra")
    ap.add_argument("--lambda-inter", type=float, default=1.0, dest="lambda_inter")
    ap.add_argument("--kappa-bend", type=float, default=None, dest="kappa_bend",
                    help="fixed reduced bending penalty: u_bend = kappa_bend * "
                         "n_bend_total (n_bend_total = total 90-degree turns over "
                         "all chains). Loaded from the fit summary when present "
                         "(a supplied value must match it); kappa_bend > 0 enables "
                         "bending, 0 (default) disables it.")
    ap.add_argument("--cooperativity", type=str, default=DEFAULT_COOPERATIVITY,
                    choices=list(COOPERATIVITY_MODES),
                    help="multichain rule for saturation models. If omitted, "
                         "the historical model remains global and "
                         "local_coordination_saturation is local. 'global' "
                         "evaluates the historical fitted "
                         "single-chain potential once at m_total with M*N beads, "
                         "which couples every contact in the box to every other. "
                         "'local' routes the cooperative term through each "
                         "monomer's own nonbonded contact degree (intra AND "
                         "inter), giving a short-ranged, exactly additive "
                         "cooperativity with the same fitted A0 and q_sat.")
    ap.add_argument("--degree-weight-intra", type=float, default=1.0,
                    dest="degree_weight_intra",
                    help="local cooperativity only: weight of intrachain "
                         "neighbours in each monomer's degree, k_eff = "
                         "w_intra*k_intra + w_inter*k_inter, inside g(k_eff). "
                         "The linear b(T)*m_total term is unweighted. The "
                         "default (1, 1) treats intra- and interchain "
                         "neighbours identically.")
    ap.add_argument("--degree-weight-inter", type=float, default=1.0,
                    dest="degree_weight_inter",
                    help="local cooperativity only: weight of interchain "
                         "neighbours in k_eff (see --degree-weight-intra).")
    ap.add_argument("--cluster-contact-threshold", type=int, default=1,
                    dest="cluster_contact_threshold")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-workers", type=int, default=1, dest="n_workers")
    ap.add_argument(
        "--kernel", choices=list(SAMPLER_KERNELS), default="auto",
        help=("lane-sweep implementation: 'numba' (compiled, bit-identical to "
              "'python'), 'python' (reference), or 'auto' = numba when it imports "
              "and passes a start-up lockstep self-check against python, else "
              "python.  The sampled trajectory does not depend on this choice."))
    ap.add_argument("--out-prefix", type=str, default="remd_multichain_out",
                    dest="out_prefix")
    ap.add_argument("--rg-scale", type=float, default=1.0, dest="rg_scale")
    ap.add_argument("--rg-bins", type=int, default=40, dest="rg_bins")
    ap.add_argument("--burnin-frac", type=float, default=0.5, dest="burnin_frac")
    # Model / parameter sources (reuse the single-chain resolution semantics).
    ap.add_argument("--model", type=str, default=None,
                    choices=list(remd.MODEL_REGISTRY.keys()))
    ap.add_argument("--fit-summary-json", type=str, default=None,
                    dest="fit_summary_json",
                    help="preferred production parameter source")
    ap.add_argument("--fit-params-csv", type=str, default=None,
                    dest="fit_params_csv")
    ap.add_argument("--params", type=str, default=None)
    ap.add_argument("--Tref", type=float, default=None)
    ap.add_argument("--Tscale", type=float, default=None)
    ap.add_argument("--T0", type=float, default=None)
    ap.add_argument("--dh", type=float, default=312.109,
                    help="legacy hs enthalpy (used only for --model hs default)")
    ap.add_argument("--ds", type=float, default=1.23278,
                    help="legacy hs entropy (used only for --model hs default)")
    # Temperatures.
    ap.add_argument("--Tmin", type=float, default=300.0)
    ap.add_argument("--Tmax", type=float, default=360.0)
    ap.add_argument("--nT", type=int, default=8)
    tg = ap.add_mutually_exclusive_group()
    tg.add_argument("--temps-from-npz", type=str, default=None,
                    dest="temps_from_npz")
    tg.add_argument("--temps", type=str, default=None)
    # Optional outputs.
    ap.add_argument("--diagnostics", action="store_true")
    ap.add_argument("--diagnostic-trajectories", action="store_true",
                    dest="diagnostic_trajectories")
    ap.add_argument("--save-configurations", action="store_true",
                    dest="save_configurations")
    ap.add_argument("--snapshot-stride", type=int, default=1,
                    dest="snapshot_stride")
    ap.add_argument("--configuration-path", type=str, default=None,
                    dest="configuration_path")
    ap.add_argument("--overwrite-configurations", action="store_true",
                    dest="overwrite_configurations")
    ap.add_argument("--debug-contacts", action="store_true", dest="debug_contacts",
                    help="assert cached counts == full oracle after every accepted move")
    ap.add_argument("--no-plots", action="store_true", dest="no_plots")
    ap.add_argument("--quick-test", action="store_true", dest="quick_test")
    # Equilibration v2 (all opt-in; the defaults reproduce the historical run).
    eq = ap.add_argument_group("equilibration v2")
    eq.add_argument(
        "--init-state", choices=list(INIT_STATES), default="dispersed", dest="init_state",
        help="starting states: 'dispersed' (historical), 'aggregated' (attach-growth: "
             "per-lane seeded chains grown onto one cluster), 'aggregated-compact' "
             "(deterministic melt-density serpentine globules), or 'mixed' (aggregated "
             "for lanes with T >= --init-aggregated-above, dispersed below)")
    eq.add_argument("--init-aggregated-above", type=float, default=None,
                    dest="init_aggregated_above",
                    help="temperature threshold for --init-state mixed (inside the ladder)")
    eq.add_argument(
        "--cluster-sweeps-per-swap", type=int, default=0, dest="cluster_sweeps_per_swap",
        help="K > 0 enables rigid cluster translations: after the rotation block, "
             "K * n_clusters attempts per lane and cycle, each translating one uniformly "
             "chosen threshold-1 cluster (chains linked by interchain contacts) by a "
             "random displacement; moves that overlap or touch another chain are "
             "rejected, the rest are accepted (no energy change). 0 = off")
    eq.add_argument(
        "--cluster-max-step", type=int, default=1, dest="cluster_max_step",
        help="cluster displacement: 1 = the six unit lattice vectors; D >= 2 = uniform "
             "in [-D, D]^3 without 0 (requires D <= (L-1)//2)")
    eq.add_argument(
        "--observable-stride", type=int, default=1, dest="observable_stride",
        help="record the per-cycle observables every k cycles (cycles with "
             "cycle %% k == 0); swaps, walker history and move counters stay per "
             "cycle. 1 = every cycle (historical). Use >= 10 for long M >= 64 runs: "
             "memory and checkpoint size scale with the number of records")
    eq.add_argument(
        "--checkpoint-every", type=int, default=0, dest="checkpoint_every",
        help="write <prefix>_checkpoint.npz (full run state, atomic) every C cycles, "
             "at a --max-wall-hours stop and at completion; 0 = off")
    eq.add_argument(
        "--resume", action="store_true",
        help="continue from <prefix>_checkpoint.npz up to --n-cycles (which may be "
             "larger than before).  Every other sampling argument must be unchanged "
             "(checked by fingerprint); the continuation is bit-identical")
    eq.add_argument(
        "--max-wall-hours", type=float, default=None, dest="max_wall_hours",
        help="after this many hours (from process start) write a checkpoint and exit "
             "with code 3 (resume with --resume); e.g. 35 under a 36 h Slurm limit")
    eq.add_argument("--stop-at-cycle", type=int, default=None, dest="stop_at_cycle",
                    help=argparse.SUPPRESS)  # tests: stop (exit 3) once N cycles are done
    eq.add_argument(
        "--init-from", type=str, default=None, dest="init_from",
        help="start every lane from a saved state (a <prefix>_checkpoint.npz or "
             "<prefix>_final_state.npz with the same M, N, L): each lane takes the saved "
             "lane of nearest temperature")
    eq.add_argument(
        "--allow-code-change", action="store_true", dest="allow_code_change",
        help="--resume even though the sampler source changed since the checkpoint")
    eq.add_argument(
        "--print-fingerprint", action="store_true", dest="print_fingerprint",
        help="print the run's argument fingerprint (the 'fingerprint' key of its "
             "checkpoint and final state) and exit without sampling")
    return ap


def _validate_cli(args) -> None:
    if args.n_chains < 1:
        raise ValueError("--n-chains must be >= 1")
    if args.N < 3:
        raise ValueError("--N must be >= 3")
    if args.box_size < mcs.MIN_BOX_SIZE:
        raise ValueError(f"--box-size must be >= {mcs.MIN_BOX_SIZE}")
    if args.n_chains * args.N > args.box_size ** 3:
        raise ValueError(
            f"volume fraction > 1: M*N={args.n_chains * args.N} > "
            f"L^3={args.box_size ** 3}")
    if (args.local_sweeps_per_swap < 0 or args.translation_sweeps_per_swap < 0
            or args.reptation_sweeps_per_swap < 0
            or args.rotation_sweeps_per_swap < 0):
        raise ValueError("sweeps-per-swap must be >= 0")
    if (args.local_sweeps_per_swap + args.translation_sweeps_per_swap
            + args.reptation_sweeps_per_swap + args.rotation_sweeps_per_swap) < 1:
        raise ValueError(
            "need at least one local, translation, reptation, or rotation sweep "
            "per swap")
    if args.n_cycles < 1:
        raise ValueError("--n-cycles must be >= 1")
    if not (0.0 <= args.burnin_frac < 1.0):
        raise ValueError("--burnin-frac must be in [0, 1)")
    if args.n_workers < 1:
        raise ValueError("--n-workers must be >= 1")
    if not math.isfinite(args.rg_scale) or args.rg_scale <= 0:
        raise ValueError("--rg-scale must be finite and positive")
    if args.rg_bins < 1:
        raise ValueError("--rg-bins must be >= 1")
    if args.cluster_contact_threshold < 1:
        raise ValueError("--cluster-contact-threshold must be >= 1")
    for name in ("lambda_intra", "lambda_inter"):
        v = getattr(args, name)
        if not math.isfinite(v):
            raise ValueError(f"--{name.replace('_', '-')} must be finite")
    # Snapshot / diagnostic flag consistency (reject before initialization).
    if args.save_configurations and args.snapshot_stride < 1:
        raise ValueError("--snapshot-stride must be >= 1 when saving configurations")
    if args.diagnostic_trajectories and not args.diagnostics:
        raise ValueError("--diagnostic-trajectories requires --diagnostics")
    if args.configuration_path is not None and not args.save_configurations:
        raise ValueError("--configuration-path requires --save-configurations")
    if args.cluster_sweeps_per_swap < 0:
        raise ValueError("--cluster-sweeps-per-swap must be >= 0")
    if args.cluster_max_step != 1 and args.cluster_sweeps_per_swap == 0:
        raise ValueError("--cluster-max-step requires --cluster-sweeps-per-swap > 0")
    if args.cluster_sweeps_per_swap > 0:
        mvs.validate_cluster_max_step(args.cluster_max_step, args.box_size)
    if args.observable_stride < 1:
        raise ValueError("--observable-stride must be >= 1")
    if args.checkpoint_every < 0:
        raise ValueError("--checkpoint-every must be >= 0")
    if args.max_wall_hours is not None and not (math.isfinite(args.max_wall_hours)
                                                and args.max_wall_hours > 0):
        raise ValueError("--max-wall-hours must be positive")
    if args.stop_at_cycle is not None and args.stop_at_cycle < 1:
        raise ValueError("--stop-at-cycle must be >= 1")
    if args.save_configurations and (
            args.checkpoint_every > 0 or args.resume or args.max_wall_hours is not None
            or args.stop_at_cycle is not None):
        raise ValueError(
            "--save-configurations cannot be combined with --checkpoint-every, --resume, "
            "--max-wall-hours or --stop-at-cycle: the HDF5 snapshot writer cannot append "
            "to its file after a restart")
    if args.init_from is not None and args.init_state != "dispersed":
        raise ValueError("--init-from replaces --init-state; do not combine it with "
                         f"--init-state {args.init_state}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    """CLI entry point; returns the process exit code (0 complete, 3 checkpointed)."""
    t_process = time.perf_counter()  # --max-wall-hours counts from here
    args = build_arg_parser().parse_args(argv)
    if args.quick_test:
        run_quick_test()
        return

    _validate_cli(args)
    Ts, temp_source = _resolve_temperatures(args)
    # Final guard: the resolved ladder must be 1-D, >= 2 entries, finite,
    # positive, and strictly increasing regardless of how it was produced.
    Ts = remd.validate_temperature_ladder(Ts)
    _lane_init_kinds(Ts, args.init_state, args.init_aggregated_above)  # reject early
    (model_name, model_params, param_names, Tref, Tscale,
     parameter_source, fit_summary_json) = remd.resolve_model_params(args, Ts)

    if _uses_label_blind_contacts(model_name):
        _label_blind_contact_scale(args.lambda_intra, args.lambda_inter)
    cooperativity = _validate_cooperativity(args.cooperativity, model_name)
    # Store the resolved rule so snapshot/run-summary helpers do not serialize
    # the argparse sentinel None.
    args.cooperativity = cooperativity
    degree_weights = _validate_degree_weights(
        (args.degree_weight_intra, args.degree_weight_inter), model_name,
        cooperativity)

    # Validate the fitted single-chain normalization.  The label-blind saturation
    # Hamiltonian uses M*N total beads at evaluation time, while N remains the
    # physical chain length and the fit-transfer provenance value.
    remd.validate_chain_length(model_name, args.N)

    # Resolve the fixed reduced bending penalty AFTER the model, reusing the
    # single-chain rules: a fit summary is authoritative (re-read for kappa_bend,
    # already validated in resolve_model_params) and cross-checks any CLI value;
    # without a summary the CLI value applies (default 0.0).  kappa_bend > 0
    # enables bending; there is no separate flag.  The fit summary also carries
    # ``fit_chain_length`` for provenance.  Transfer to another N is permitted:
    # scalar nonlinear models use runtime N in their normalization, while local
    # coordination uses q_i=k_i/2 independent of N.  A mismatch is noted below.
    fit_chain_length = None
    if fit_summary_json:
        _summary = remd.load_fit_summary_json(fit_summary_json)
        summary_kappa = _summary["kappa_bend"]
        fit_chain_length = _summary["fit_chain_length"]
        kappa_bend = remd.resolve_kappa_bend(
            args.kappa_bend, summary_kappa, True, source=fit_summary_json)
    else:
        kappa_bend = remd.resolve_kappa_bend(args.kappa_bend, None, False)
    bending_enabled = bool(kappa_bend != 0.0)

    M, N, L = args.n_chains, args.N, args.box_size
    _spec = remd.MODEL_REGISTRY[model_name]
    if (_spec["potential_kind"] != "linear"
            and fit_chain_length is not None and int(fit_chain_length) != int(N)):
        if bool(_spec["configuration_dependent"]):
            print(f"Note: model {model_name} fit at chain length "
                  f"{int(fit_chain_length)} is being run at N={int(N)}; its "
                  "per-monomer q_i=k_i/2 definition and fitted parameters are "
                  "unchanged. Both chain lengths are recorded.")
        else:
            print(f"Note: model {model_name} (nonlinear in m) fit at chain length "
                  f"{int(fit_chain_length)} is being run at N={int(N)}; the "
                  f"{_spec['potential_normalization'] or 'normalization'} uses the "
                  f"runtime N (chain-length transfer).")
    phi = M * N / L ** 3
    print(f"Multi-chain REMD: M={M} N={N} L={L} phi={phi:.4f}, {len(Ts)} lanes "
          f"T in [{Ts.min():.4g}, {Ts.max():.4g}] ({temp_source})")
    print(f"Model: {model_name} — {_spec['description']}")
    print(f"Single-chain contact potential: {_spec['potential_definition']}")
    print(f"Multichain potential: "
          f"{_multichain_potential_definition(model_name, cooperativity, degree_weights)}")
    if _uses_label_blind_contacts(model_name):
        print(f"Cooperativity rule: {cooperativity}")
    if _tracks_degrees(model_name, cooperativity):
        print(f"Local degree weights: w_intra={degree_weights[0]:g} "
              f"w_inter={degree_weights[1]:g} (per-bead degree cache enabled)")
    print(f"m_ref = {int(_spec['m_ref'])}")
    print(f"Parameter source: {parameter_source}"
          + (f" ({fit_summary_json})" if fit_summary_json else ""))
    print(f"lambda_intra={args.lambda_intra} lambda_inter={args.lambda_inter} "
          f"cluster_contact_threshold={args.cluster_contact_threshold}")
    print(f"Bending penalty: kappa_bend = {kappa_bend:g} "
          f"({'enabled' if bending_enabled else 'disabled'}; {BEND_DEFINITION})")

    Path(args.out_prefix).parent.mkdir(parents=True, exist_ok=True)

    # Equilibration v2: warm start, resume, checkpoint writer, wall-time budget.
    checkpoint_path = f"{args.out_prefix}_checkpoint.npz"
    final_state_path = f"{args.out_prefix}_final_state.npz"
    resume_payload = mcp.load_npz(_require_checkpoint(checkpoint_path)) if args.resume else None
    init_states, init_from_sha = None, None
    stored = None  # configuration recorded by this prefix's run, when it matters
    if args.init_from is not None and resume_payload is not None:
        stored = _stored_config(resume_payload)
    elif args.init_from is not None and args.print_fingerprint \
            and os.path.isfile(checkpoint_path):
        stored = _stored_config(
            {"config_json": mcp.read_npz_key(checkpoint_path, "config_json")})
    if stored is not None:
        # The lanes come from the checkpoint; the warm-start source is not reread
        # (it may have moved or changed since).  Its recorded hash enters the
        # fingerprint; a different --init-from path still makes it differ.
        init_from_sha = (stored.get("init_from_sha256")
                         if stored.get("init_from") == args.init_from else None)
    elif args.init_from is not None and args.print_fingerprint:
        init_from_sha = mcp.file_sha256(args.init_from)
    elif args.init_from is not None:
        init_from_sha = mcp.file_sha256(args.init_from)
        saved_Ts, saved_coords = mcp.read_lane_states(args.init_from, M, N, L)
        lane_map = mcp.nearest_lane_map(saved_Ts, Ts)
        init_states = [saved_coords[j] for j in lane_map]
        print(f"Initial states from {args.init_from}: lane <- saved lane {lane_map}")
    fp_config = _fingerprint_config(args, Ts, model_name, model_params, Tref, Tscale,
                                    kappa_bend, cooperativity, degree_weights, init_from_sha)
    fingerprint = mcp.fingerprint(fp_config)
    if args.print_fingerprint:
        print(fingerprint)
        return 0
    if resume_payload is not None:
        _check_resume_checkpoint(resume_payload, checkpoint_path, fp_config, fingerprint, args)
        print(f"Resuming {checkpoint_path} at cycle {int(resume_payload['next_cycle'])} "
              f"of {args.n_cycles}")
    checkpoint_writer = None
    if args.checkpoint_every > 0 or args.max_wall_hours is not None \
            or args.stop_at_cycle is not None:
        mcp.remove_stale_temporaries(checkpoint_path)
        header = [("kind", mcp.string_array(mcp.CHECKPOINT_KIND)),
                  ("format_version", np.int64(mcp.CHECKPOINT_FORMAT_VERSION)),
                  ("fingerprint", mcp.string_array(fingerprint)),
                  ("config_json", mcp.string_array(mcp.canonical_json(fp_config))),
                  ("code_hash", mcp.string_array(mcp.code_hash()))]

        def checkpoint_writer(next_cycle, items_fn):
            t = time.perf_counter()
            mcp.write_npz_atomic(checkpoint_path, list(header) + list(items_fn()))
            print(f"  [checkpoint] cycle {next_cycle} -> {checkpoint_path} "
                  f"({time.perf_counter() - t:.1f} s)", flush=True)
    mcp.remove_stale_temporaries(final_state_path)
    deadline = (None if args.max_wall_hours is None
                else t_process + 3600.0 * float(args.max_wall_hours))

    snapshot_writer = None
    configuration_path = None
    if args.save_configurations:
        if not mcio.h5py_available():
            raise RuntimeError("--save-configurations requires h5py")
        configuration_path = (args.configuration_path
                              or f"{args.out_prefix}_configurations.h5")
        snap_meta = _snapshot_metadata(
            args, Ts, model_name, param_names, model_params, Tref, Tscale,
            temp_source, phi, fit_summary_json, kappa_bend, bending_enabled,
            fit_chain_length)
        snapshot_writer = mcio.MultiChainSnapshotWriter(
            configuration_path, n_chains=M, chain_length=N,
            n_temperatures=len(Ts), metadata=snap_meta,
            overwrite=args.overwrite_configurations)

    t0 = time.perf_counter()
    try:
        replicas, swap_props, swap_accs, walker_hist = run_remd_multichain(
            n_chains=M, chain_length=N, box_size=L, Ts=Ts,
            local_sweeps_per_swap=args.local_sweeps_per_swap,
            translation_sweeps_per_swap=args.translation_sweeps_per_swap,
            reptation_sweeps_per_swap=args.reptation_sweeps_per_swap,
            rotation_sweeps_per_swap=args.rotation_sweeps_per_swap,
            n_cycles=args.n_cycles, model_name=model_name, params=model_params,
            Tref=Tref, Tscale=Tscale,
            lambda_intra=args.lambda_intra, lambda_inter=args.lambda_inter,
            kappa_bend=kappa_bend, cooperativity=cooperativity,
            cluster_contact_threshold=args.cluster_contact_threshold,
            seed=args.seed, n_workers=args.n_workers, verbose=True,
            debug_contacts=args.debug_contacts,
            snapshot_writer=snapshot_writer, snapshot_stride=args.snapshot_stride,
            degree_weights=degree_weights, burnin_frac=args.burnin_frac,
            kernel=args.kernel, init_state=args.init_state,
            init_aggregated_above=args.init_aggregated_above,
            cluster_sweeps_per_swap=args.cluster_sweeps_per_swap,
            cluster_max_step=args.cluster_max_step,
            observable_stride=args.observable_stride,
            init_states=init_states, resume=resume_payload,
            checkpoint_every=args.checkpoint_every, checkpoint_writer=checkpoint_writer,
            stop_at_cycle=args.stop_at_cycle, deadline=deadline)
        if snapshot_writer is not None:
            snapshot_writer.update_metadata({
                "end_time": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())})
            snapshot_writer.mark_complete()
    finally:
        if snapshot_writer is not None:
            snapshot_writer.close()
    wall = time.perf_counter() - t0
    run_info = dict(LAST_RUN_INFO)
    if run_info["stopped"] or (deadline is not None and time.perf_counter() >= deadline):
        print(f"STOPPED after cycle {run_info['next_cycle']} of {args.n_cycles} "
              f"({'stop requested' if args.stop_at_cycle is not None else 'wall-time budget'}); "
              f"checkpoint {checkpoint_path} written.  Rerun the same command with --resume "
              f"to continue; outputs are written when the run completes.", flush=True)
        return EXIT_CHECKPOINTED

    results = summarize_results(replicas, Ts, args.burnin_frac, args.rg_scale)
    dist = build_run_distributions(replicas, Ts, burnin_frac=args.burnin_frac,
                                   rg_bins=args.rg_bins, rg_scale=args.rg_scale)
    attach_metadata(
        dist, M=M, N=N, L=L, Ts=Ts, seed=args.seed, model_name=model_name,
        param_names=param_names, model_params=model_params, Tref=Tref,
        Tscale=Tscale, lambda_intra=args.lambda_intra,
        lambda_inter=args.lambda_inter,
        local_sweeps_per_swap=args.local_sweeps_per_swap,
        translation_sweeps_per_swap=args.translation_sweeps_per_swap,
        reptation_sweeps_per_swap=args.reptation_sweeps_per_swap,
        rotation_sweeps_per_swap=args.rotation_sweeps_per_swap,
        n_cycles=args.n_cycles, burnin_frac=args.burnin_frac,
        cluster_contact_threshold=args.cluster_contact_threshold,
        parameter_source=parameter_source, fit_summary_json=fit_summary_json,
        kappa_bend=kappa_bend, fit_chain_length=fit_chain_length,
        cooperativity=cooperativity, degree_weights=degree_weights)
    if any(r.init_kind != "dispersed" for r in replicas) or args.init_state != "dispersed":
        # additive v2 provenance, absent from classic (dispersed-start) runs
        dist["lane_init_kinds"] = np.array([str(r.init_kind) for r in replicas])
    if _cluster_moves_on(args):
        dist["cluster_sweeps_per_swap"] = int(args.cluster_sweeps_per_swap)
        dist["cluster_max_step"] = int(args.cluster_max_step)
    if args.observable_stride != 1:
        # Per-cycle arrays (coord_degree_hist, n_bends, ...) are then per RECORD
        # (cycles 0, k, 2k, ...); the window's record index is start_cycle // k.
        dist["observable_stride"] = int(args.observable_stride)
        dist["coord_post_burnin_start_record"] = (
            dist["coord_post_burnin_start_cycle"] // int(args.observable_stride))
    move_names = (tuple(mvs.MOVE_TYPES) + (mvs.CLUSTER_MOVE_NAME,)
                  if _cluster_moves_on(args) else mvs.MOVE_TYPES)

    out_files = {
        "results_csv": mcio.save_results_csv(results, args.out_prefix),
        "swap_rates_csv": mcio.save_swap_csv(swap_props, swap_accs, Ts, args.out_prefix),
        "move_acceptance_csv": mcio.save_move_acceptance_csv(
            [r.move_counters for r in replicas], move_names, Ts, args.out_prefix),
        "distributions_npz": mcio.save_distributions_npz(dist, args.out_prefix),
    }
    if configuration_path is not None:
        out_files["configuration_hdf5"] = configuration_path
        print(f"Saved {configuration_path} ({snapshot_writer.n_snapshots} snapshots)")

    # Convergence / mixing diagnostics (reuse the validated single-chain
    # primitives via the multi-chain adapter).
    diagnostics = None
    if args.diagnostics:
        diagnostics = mcd.compute_multichain_diagnostics(
            replicas, swap_props, swap_accs, walker_hist, Ts,
            burnin_frac=args.burnin_frac, rg_scale=args.rg_scale,
            **({"cluster": True} if _cluster_moves_on(args) else {}),
            observable_stride=args.observable_stride)
        diag_files = mcd.save_all_diagnostics(
            diagnostics, replicas, walker_hist, Ts, out_prefix=args.out_prefix,
            burnin_frac=args.burnin_frac, rg_scale=args.rg_scale,
            save_trajectories=args.diagnostic_trajectories,
            observable_stride=args.observable_stride)
        out_files.update(diag_files)
        nwarn = len(diagnostics["warnings"])
        print(f"Diagnostics: {nwarn} warning(s)"
              + (":" if nwarn else "."))
        for w in diagnostics["warnings"]:
            print(f"  [warn:{w['type']}] {w['message']}")

    if not args.no_plots:
        make_plots(results, dist, args.out_prefix)

    run_summary = _run_summary(
        args, Ts, temp_source, model_name, param_names, model_params, Tref,
        Tscale, parameter_source, fit_summary_json, phi, swap_props, swap_accs,
        results, wall, out_files, replicas, diagnostics,
        configuration_path is not None, kappa_bend, bending_enabled,
        fit_chain_length, cooperativity)
    # Implementation provenance (kernel, self-check); the data do not depend on it.
    run_summary["sampler_implementation"] = dict(LAST_SAMPLER_INFO)
    v2_block = _equilibration_v2_summary(args, replicas)
    if v2_block is None and run_info["resumed_from"] is not None:
        # A resumed run always records it (and an inexact window), flags or not.
        v2_block = {"lane_init_kinds": [str(r.init_kind) for r in replicas]}
    if v2_block is not None:
        v2_block["final_state_npz"] = final_state_path
        if checkpoint_writer is not None:
            v2_block["checkpoint_npz"] = checkpoint_path
        if run_info["resumed_from"] is not None:
            v2_block["resumed_from_cycle"] = int(run_info["resumed_from"])
        if not run_info["coord_window_exact"]:
            v2_block["coord_window_exact"] = False
        run_summary["equilibration_v2"] = v2_block
    summary_path = f"{args.out_prefix}_run_summary.json"
    out_files["run_summary_json"] = summary_path
    mcio.save_run_summary(run_summary, summary_path)
    # Written LAST and atomically: its presence (with cycles_done == n_cycles)
    # marks a complete run, and it seeds --init-from.
    mcp.write_npz_atomic(final_state_path, _final_state_items(
        replicas, cycles_done=run_info["next_cycle"], n_cycles=args.n_cycles,
        lane_walker=run_info["lane_walker"], walker_lane=run_info["walker_lane"],
        M=M, N=N, L=L, Ts=Ts, fingerprint=fingerprint))
    print(f"Saved {final_state_path}")
    return 0


def _args_degree_weights(args) -> Tuple[float, float]:
    """(w_intra, w_inter) from parsed CLI args (default 1, 1)."""
    return (float(getattr(args, "degree_weight_intra", 1.0)),
            float(getattr(args, "degree_weight_inter", 1.0)))


def _snapshot_metadata(args, Ts, model_name, param_names, model_params, Tref,
                       Tscale, temp_source, phi, fit_summary_json,
                       kappa_bend=0.0, bending_enabled=False,
                       fit_chain_length=None) -> dict:
    spec = remd.MODEL_REGISTRY[model_name]
    meta = {
        "schema_version": int(mcio.MULTICHAIN_SNAPSHOT_SCHEMA_VERSION),
        "run_id": Path(args.out_prefix).name,
        "M": int(args.n_chains), "N": int(args.N), "L": int(args.box_size),
        "volume_fraction": float(phi),
        "lambda_intra": float(args.lambda_intra),
        "lambda_inter": float(args.lambda_inter),
        # Additive bending-penalty provenance (does not change coordinate storage).
        "kappa_bend": float(kappa_bend),
        "bending_enabled": bool(bending_enabled),
        "bend_definition": BEND_DEFINITION,
        # Contact-potential contract: the Hamiltonian this snapshot file was
        # produced under, stated in full rather than implied by the model name.
        "potential_kind": str(spec["potential_kind"]),
        "quadratic_contact_scope": _contact_scope(model_name,
                                                  args.cooperativity),
        "nonlinear_contact_scope": _contact_scope(model_name,
                                                  args.cooperativity),
        "interchain_contact_model": _interchain_contact_model(model_name),
        "quadratic_normalization": (
            "m_chain^2/(2*N)"
            if spec["potential_kind"] == "contact_quadratic" else "null"),
        "potential_definition": str(spec["potential_definition"]),
        "potential_normalization": (
            str(spec["potential_normalization"])
            if spec["potential_normalization"] is not None else "null"),
        "m_ref": int(spec["m_ref"]),
        "configuration_dependent": bool(spec["configuration_dependent"]),
        "state_observable": str(spec["state_observable"]),
        "multichain_potential_definition":
            _multichain_potential_definition(model_name, args.cooperativity,
                                             _args_degree_weights(args)),
        "cooperativity": str(args.cooperativity),
        "runtime_chain_length": int(args.N),
        "fit_chain_length": (int(fit_chain_length)
                             if fit_chain_length is not None else "null"),
        "cluster_contact_threshold": int(args.cluster_contact_threshold),
        "model_name": model_name, "param_names": list(param_names),
        "model_params": [float(v) for v in model_params],
        "Tref": float(Tref), "Tscale": float(Tscale),
        "temperatures": [float(t) for t in Ts], "temperature_source": temp_source,
        "seed": int(args.seed),
        "local_sweeps_per_swap": int(args.local_sweeps_per_swap),
        "translation_sweeps_per_swap": int(args.translation_sweeps_per_swap),
        "reptation_sweeps_per_swap": int(args.reptation_sweeps_per_swap),
        "rotation_sweeps_per_swap": int(args.rotation_sweeps_per_swap),
        "n_cycles": int(args.n_cycles),
        "snapshot_stride": int(args.snapshot_stride),
        "fit_summary_json": str(fit_summary_json) if fit_summary_json else "null",
        "git_commit": remd._git_commit(),
        "start_time": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime()),
        "end_time": "unknown",
    }
    meta.update(_coordination_metadata(model_name, args.cooperativity,
                                       _args_degree_weights(args)))
    if str(spec["potential_kind"]) in {
        "saturating_cooperative", "local_coordination_saturation"
    }:
        _A0, _q_sat = remd.validated_saturating_params(model_params)
        meta["A0"] = float(_A0)
        meta["q_sat"] = float(_q_sat)
    for key, value in _v2_options(args).items():  # equilibration v2, only when on
        meta[key] = value
    return meta


def _initial_states_metadata(replicas, rg_scale: float = 1.0,
                             include_kind: bool = False) -> list:
    """Per-lane independent-initialization provenance (seed + initial observables).

    ``init_mean_chain_rg`` is a length: the lattice value is stored explicitly
    and the scaled output value is ``rg_scale * init_mean_chain_rg_lattice``.
    ``include_kind`` adds the per-lane ``init_kind`` (non-default initialization
    only, so default run summaries are unchanged).
    """
    out = [{
        "temperature_index": int(k),
        "temperature": float(rep.T),
        "init_seed": int(rep.init_seed),
        "init_m_intra": int(rep.init_m_intra),
        "init_m_inter": int(rep.init_m_inter),
        "init_mean_chain_rg_lattice": float(rep.init_mean_chain_rg_lattice),
        "init_mean_chain_rg": float(rg_scale) * float(rep.init_mean_chain_rg_lattice),
        "init_largest_cluster_size": int(rep.init_largest_cluster_size),
    } for k, rep in enumerate(replicas)]
    if include_kind:
        for entry, rep in zip(out, replicas):
            entry["init_kind"] = str(rep.init_kind)
    return out


def _v2_options(args) -> dict:
    """Equilibration-v2 options that differ from their defaults (empty = classic run).

    A flag counts as "on" only when its VALUE is non-default, so passing a default
    explicitly (e.g. ``--init-state dispersed``) leaves every output unchanged.
    """
    opts = {}
    if getattr(args, "init_state", "dispersed") != "dispersed":
        opts["init_state"] = str(args.init_state)
    if getattr(args, "init_aggregated_above", None) is not None:
        opts["init_aggregated_above"] = float(args.init_aggregated_above)
    if int(getattr(args, "cluster_sweeps_per_swap", 0)) > 0:
        opts["cluster_sweeps_per_swap"] = int(args.cluster_sweeps_per_swap)
        opts["cluster_max_step"] = int(args.cluster_max_step)
    if int(getattr(args, "observable_stride", 1)) != 1:
        opts["observable_stride"] = int(args.observable_stride)
    if int(getattr(args, "checkpoint_every", 0)) > 0:
        opts["checkpoint_every"] = int(args.checkpoint_every)
    if getattr(args, "init_from", None) is not None:
        opts["init_from"] = str(args.init_from)
    return opts


def _cluster_moves_on(args) -> bool:
    return int(getattr(args, "cluster_sweeps_per_swap", 0)) > 0


# Process exit code of a run that stopped early with a checkpoint (resume it);
# 0 = complete, anything else = error.
EXIT_CHECKPOINTED = 3


def _fingerprint_config(args, Ts, model_name, model_params, Tref, Tscale, kappa_bend,
                        cooperativity, degree_weights, init_from_sha256=None) -> dict:
    """Every argument that shapes the sampled trajectory or the recorded windows.

    A checkpoint can only be resumed under the same values.  Excluded on purpose
    (may change between jobs): --n-cycles, --n-workers, --kernel, the checkpoint /
    stop flags and the post-processing flags (rg scale and bins, diagnostics,
    plots, debug), none of which changes what is sampled or recorded.
    """
    return {
        "format": int(mcp.CHECKPOINT_FORMAT_VERSION),
        "M": int(args.n_chains), "N": int(args.N), "L": int(args.box_size),
        "temperatures": [float(t) for t in Ts],
        "model": str(model_name), "params": [float(v) for v in model_params],
        "Tref": float(Tref), "Tscale": float(Tscale),
        "lambda_intra": float(args.lambda_intra), "lambda_inter": float(args.lambda_inter),
        "kappa_bend": float(kappa_bend), "cooperativity": str(cooperativity),
        "degree_weights": [float(w) for w in degree_weights],
        "local_sweeps_per_swap": int(args.local_sweeps_per_swap),
        "translation_sweeps_per_swap": int(args.translation_sweeps_per_swap),
        "reptation_sweeps_per_swap": int(args.reptation_sweeps_per_swap),
        "rotation_sweeps_per_swap": int(args.rotation_sweeps_per_swap),
        "cluster_sweeps_per_swap": int(args.cluster_sweeps_per_swap),
        "cluster_max_step": int(args.cluster_max_step),
        "seed": int(args.seed), "burnin_frac": float(args.burnin_frac),
        "cluster_contact_threshold": int(args.cluster_contact_threshold),
        "init_state": str(args.init_state),
        "init_aggregated_above": (None if args.init_aggregated_above is None
                                  else float(args.init_aggregated_above)),
        "init_from": None if args.init_from is None else str(args.init_from),
        "init_from_sha256": init_from_sha256,
        "observable_stride": int(args.observable_stride),
    }


def _require_checkpoint(path: str) -> str:
    if not os.path.isfile(path):
        raise mcp.CheckpointError(f"--resume: no checkpoint {path} (run without --resume "
                                  f"to start, with --checkpoint-every to write one)")
    return path


def _stored_config(ck: dict) -> dict:
    try:
        return json.loads(str(ck["config_json"][()]))
    except (KeyError, ValueError) as exc:
        raise mcp.CheckpointError(f"checkpoint has no readable run configuration ({exc})")


def _check_resume_checkpoint(ck: dict, path: str, config: dict, fingerprint: str, args) -> dict:
    """Refuse the loaded checkpoint ``ck`` unless it belongs to exactly this run."""
    kind = str(ck.get("kind", np.array(""))[()])
    if kind != mcp.CHECKPOINT_KIND or int(ck["format_version"]) != mcp.CHECKPOINT_FORMAT_VERSION:
        raise mcp.CheckpointError(f"{path}: not a format-{mcp.CHECKPOINT_FORMAT_VERSION} "
                                  f"multichain checkpoint")
    if str(ck["fingerprint"][()]) != fingerprint:
        stored = _stored_config(ck)
        diffs = "\n  ".join(mcp.config_differences(stored, config))
        raise mcp.CheckpointError(
            f"--resume: {path} was written by a run with different arguments:\n  {diffs}\n"
            f"(only --n-cycles, --n-workers, --kernel, checkpoint/stop and "
            f"post-processing flags may change)")
    stored_code, here = str(ck["code_hash"][()]), mcp.code_hash()
    if stored_code != here and not args.allow_code_change:
        raise mcp.CheckpointError(
            f"--resume: the sampler source changed since {path} was written (code hash "
            f"{stored_code[:12]} != {here[:12]}); continuing would splice two samplers. "
            f"Pass --allow-code-change if the change cannot affect sampling.")
    if int(ck["next_cycle"]) > int(args.n_cycles):
        raise mcp.CheckpointError(
            f"--resume: {path} is at cycle {int(ck['next_cycle'])}, beyond --n-cycles "
            f"{args.n_cycles}")
    return ck


def _equilibration_v2_summary(args, replicas) -> dict:
    """The run summary's ``equilibration_v2`` block, or None for a classic run."""
    opts = _v2_options(args)
    if not opts:
        return None
    block = dict(opts)
    block["lane_init_kinds"] = [str(r.init_kind) for r in replicas]
    if _cluster_moves_on(args):
        block["cluster_translation_acceptance_rates"] = [
            r.cluster_acceptance_rate() for r in replicas]
        block["cluster_move_counter_columns"] = {
            "proposed": "attempts", "geometrically_valid": "no overlap with a non-member",
            "state_changing": "= geometrically_valid",
            "metropolis_accepted": "no new contact with a non-member (acceptance 1)"}
    return block


def _run_summary(args, Ts, temp_source, model_name, param_names, model_params,
                 Tref, Tscale, parameter_source, fit_summary_json, phi,
                 swap_props, swap_accs, results, wall, out_files, replicas,
                 diagnostics, snapshots_saved, kappa_bend=0.0,
                 bending_enabled=False, fit_chain_length=None,
                 cooperativity=DEFAULT_COOPERATIVITY) -> dict:
    swap_rates = [float(swap_accs[k] / swap_props[k]) if swap_props[k] else float("nan")
                  for k in range(len(swap_props))]
    M = int(args.n_chains)
    N = int(args.N)
    bend_fraction = _bend_fraction_by_temp(replicas, M, N, float(args.burnin_frac))
    spec = remd.MODEL_REGISTRY[model_name]
    linear_coeff = [remd.reduced_bias(model_name, model_params, float(T), Tref, Tscale)
                    for T in Ts]
    quadratic_coeff = [remd.quadratic_bias(model_name, model_params, float(T), Tref, Tscale)
                       for T in Ts]
    summary = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime()),
        "schema_version": int(SCHEMA_VERSION),
        "multichain_output_schema_version": int(mcio.MULTICHAIN_OUTPUT_SCHEMA_VERSION),
        "snapshot_schema_version": int(mcio.MULTICHAIN_SNAPSHOT_SCHEMA_VERSION),
        "model_api_version": int(MODEL_API_VERSION),
        "model": model_name, "param_names": list(param_names),
        "params": [float(v) for v in model_params],
        "Tref": float(Tref), "Tscale": float(Tscale),
        "parameter_source": parameter_source, "fit_summary_json": fit_summary_json,
        "M": int(args.n_chains), "N": int(args.N), "L": int(args.box_size),
        "n_beads": int(args.n_chains * args.N), "volume_fraction": float(phi),
        "lambda_intra": float(args.lambda_intra),
        "lambda_inter": float(args.lambda_inter),
        # Optional fixed reduced bending penalty (additive; kappa_bend == 0
        # reproduces the contacts-only run exactly).  bend_fraction is the
        # post-burn-in mean n_bend_total/(M*(N-2)) per temperature lane.
        "kappa_bend": float(kappa_bend),
        "bending_enabled": bool(bending_enabled),
        "bend_definition": BEND_DEFINITION,
        "bend_fraction": [float(v) for v in bend_fraction],
        # Contact-potential contract.  The runtime N and fit chain length remain
        # chain-level provenance; for a label-blind nonlinear model the exact
        # M*N normalization is stated in multichain_potential_definition.  The
        # potential is no longer one b(T) curve once the model is nonlinear in m,
        # so the linear coefficient b(T) and quadratic coefficient kappa(T) (0 for
        # linear models and for the saturating-cooperative model, which has no
        # m^2/(2N) term) are listed separately; potential_definition states the
        # single-chain u_contact and multichain_potential_definition the assembled
        # multi-chain potential.
        "potential_kind": str(spec["potential_kind"]),
        "quadratic_contact_scope": _contact_scope(model_name, cooperativity),
        "nonlinear_contact_scope": _contact_scope(model_name, cooperativity),
        "cooperativity": str(cooperativity),
        "interchain_contact_model": _interchain_contact_model(model_name),
        "quadratic_normalization": (
            "m_chain^2/(2*N)"
            if spec["potential_kind"] == "contact_quadratic" else None),
        "potential_definition": str(spec["potential_definition"]),
        "potential_normalization": spec["potential_normalization"],
        "m_ref": int(spec["m_ref"]),
        "configuration_dependent": bool(spec["configuration_dependent"]),
        "state_observable": str(spec["state_observable"]),
        "multichain_potential_definition":
            _multichain_potential_definition(model_name, cooperativity,
                                             _args_degree_weights(args)),
        "runtime_chain_length": int(N),
        "fit_chain_length": (int(fit_chain_length)
                             if fit_chain_length is not None else None),
        "linear_coefficient_by_temperature": [float(v) for v in linear_coeff],
        "quadratic_coefficient_by_temperature": [float(v) for v in quadratic_coeff],
        "cluster_contact_threshold": int(args.cluster_contact_threshold),
        "temperatures": [float(t) for t in Ts], "temperature_count": int(len(Ts)),
        "temperature_source": temp_source,
        "local_sweeps_per_swap": int(args.local_sweeps_per_swap),
        "translation_sweeps_per_swap": int(args.translation_sweeps_per_swap),
        "reptation_sweeps_per_swap": int(args.reptation_sweeps_per_swap),
        "rotation_sweeps_per_swap": int(args.rotation_sweeps_per_swap),
        "local_proposals_per_cycle": int(args.local_sweeps_per_swap) * args.n_chains * args.N,
        "translation_proposals_per_cycle": int(args.translation_sweeps_per_swap) * args.n_chains,
        "reptation_proposals_per_cycle": int(args.reptation_sweeps_per_swap) * args.n_chains,
        "rotation_proposals_per_cycle": int(args.rotation_sweeps_per_swap) * args.n_chains,
        "n_cycles": int(args.n_cycles), "seed": int(args.seed),
        "n_workers": int(args.n_workers), "burnin_frac": float(args.burnin_frac),
        "rg_scale": float(args.rg_scale),
        # Independent-initialization provenance (Change 2).
        "initialization_seed_stride": int(INITIALIZATION_SEED_STRIDE),
        # Deterministic compact aggregates are identical in every lane they seed, and
        # --init-from lanes come from one earlier run (several may share a state).
        "independent_initialization": not any(
            r.init_kind in ("aggregated-compact", "init_from") for r in replicas),
        "initialization_seeds": [int(rep.init_seed) for rep in replicas],
        "initial_states": _initial_states_metadata(
            replicas, float(args.rg_scale), include_kind=bool(_v2_options(args))),
        # Representation provenance (Change 1 / Change 9).
        "coordinate_canonicalization_enabled": True,
        "snapshot_coordinate_dtype": "int32",
        "snapshots_saved": bool(snapshots_saved),
        # effective_energy is a TEMPERATURE-DEPENDENT effective energy, T * u,
        # NOT a temperature-independent microscopic energy.
        "effective_energy_definition": "effective_energy = T * u (temperature-dependent)",
        "swap_rates": swap_rates,
        "local_acceptance_rates": [r["local_acceptance_rate"] for r in results],
        "translation_acceptance_rates": [r["translation_acceptance_rate"] for r in results],
        "reptation_acceptance_rates": [r["reptation_acceptance_rate"] for r in results],
        "rotation_acceptance_rates": [r["rotation_acceptance_rate"] for r in results],
        "diagnostics_enabled": bool(diagnostics is not None),
        "wall_time_seconds": float(wall),
        "git_commit": remd._git_commit(),
        "output_files": out_files,
    }
    summary.update(_coordination_metadata(model_name, cooperativity,
                                          _args_degree_weights(args)))
    if str(spec["potential_kind"]) in {
        "saturating_cooperative", "local_coordination_saturation"
    }:
        # Named saturating parameters alongside the packed params list.
        _A0, _q_sat = remd.validated_saturating_params(model_params)
        summary["A0"] = float(_A0)
        summary["q_sat"] = float(_q_sat)
    if diagnostics is not None:
        summary["diagnostic_thresholds"] = diagnostics["thresholds"]
        summary["diagnostic_summary"] = diagnostics["summary"]
        summary["diagnostic_warnings"] = diagnostics["warnings"]
        summary["diagnostic_trajectories_saved"] = bool(
            args.diagnostic_trajectories)
    return summary


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------

def _qt_unit_invariants() -> None:
    state = mcs.initialize_dispersed_state(3, 8, 12, seed=5)
    mcs.validate_state(state)
    # Athermal reduced potential is identically zero.
    u = reduced_potential_counts(state.counts, 300.0, "hs", [300.0, 1.0],
                                 300.0, 80.0, 0.0, 0.0)
    assert u == 0.0
    print("  quick-test unit invariants: PASSED")


def _qt_m1_regression() -> None:
    rng = np.random.RandomState(99)
    for _ in range(10):
        saw = mcs.generate_saw(18, rng)
        state = mcs.make_state(np.stack([saw]), 60)
        c = mcc.full_contact_counts(state)
        chain = [tuple(int(v) for v in row) for row in saw]
        m_ref = int(round(remd.contact_count(chain, set(chain))))
        assert c.inter == 0 and c.intra == m_ref
        # Reduced potential matches the single-chain u = m*b(T) at lambda_intra=1.
        for T in (300.0, 340.0):
            u_mc = reduced_potential_counts(c, T, "hs", [400.0, 1.3], 320.0, 80.0,
                                            1.0, 1.0)
            u_ref = remd.reduced_potential(m_ref, T, "hs", [400.0, 1.3], 320.0, 80.0)
            assert abs(u_mc - u_ref) < 1e-9
    print("  quick-test M=1 regression vs single-chain: PASSED")


def _qt_lambda_modes() -> None:
    # Build a state with both intra and inter contacts.
    hp = np.array([(0, 0, 0), (1, 0, 0), (2, 0, 0), (2, 1, 0), (1, 1, 0), (0, 1, 0)],
                  dtype=np.int64)
    state = mcs.make_state(np.stack([hp, hp + np.array([0, 0, 1])]), 20)
    c = state.counts
    args_common = ("hs", [400.0, 1.3], 320.0, 80.0)
    b = remd.reduced_bias(*(("hs", [400.0, 1.3], 340.0, 320.0, 80.0)))
    # (0,0): athermal -> u == 0 for any counts.
    assert reduced_potential_counts(c, 340.0, *args_common, 0.0, 0.0) == 0.0
    # hs is LINEAR, so the intra/inter split carries through exactly and the two
    # scales are INDEPENDENT: (1,0) is the collapse-only control and (0,1) the
    # association-only control of the three-model pilot.
    u10 = reduced_potential_counts(c, 340.0, *args_common, 1.0, 0.0)
    assert abs(u10 - b * c.intra) < 1e-9
    u01 = reduced_potential_counts(c, 340.0, *args_common, 0.0, 1.0)
    assert abs(u01 - b * c.inter) < 1e-9
    for li, lin in ((1.0, 0.0), (0.0, 1.0), (0.5, 0.25), (1.0, 1.0)):
        u = reduced_potential_counts(c, 340.0, *args_common, li, lin)
        assert abs(u - b * (li * c.intra + lin * c.inter)) < 1e-12
    # (1,1): the equal-contact null model.
    u11 = reduced_potential_counts(c, 340.0, *args_common, 1.0, 1.0)
    assert abs(u11 - b * (c.intra + c.inter)) < 1e-9
    # The nonlinear saturating model still requires one common scale.
    sat_args = ("saturating_cooperative_contact", [400.0, 1.3, 0.6, 0.35],
                320.0, 80.0)
    for li, lin in ((1.0, 0.0), (0.0, 1.0)):
        try:
            reduced_contact_potential_state(state, 340.0, *sat_args, li, lin)
        except ValueError:
            pass
        else:  # pragma: no cover - the guard is the point of this check
            raise AssertionError("saturating accepted unequal contact scales")
    print("  quick-test lambda control modes (hs split, saturating common): "
          "PASSED")


def _qt_generalized_swap() -> None:
    # Manual generalized swap with UNEQUAL intra/inter counts.
    ci = ContactCounts(3, 5)
    cj = ContactCounts(7, 2)
    Ti, Tj = 300.0, 350.0
    mp = ("poly2", [0.1, -0.4, 0.2], 320.0, 80.0)
    li, lin = 1.0, 0.6

    def u(c, T):
        return reduced_potential_counts(c, T, *mp, li, lin)
    expect = u(ci, Ti) + u(cj, Tj) - u(cj, Ti) - u(ci, Tj)
    got = swap_log_accept_counts(ci, cj, Ti, Tj, *mp, li, lin)
    assert abs(got - expect) < 1e-12
    print("  quick-test generalized swap (unequal intra/inter): PASSED")


def _qt_bending() -> None:
    # (1) Full reduced potential adds kappa_bend * n_bend; kappa=0 collapses onto
    # the contacts-only reduced potential exactly.
    c = ContactCounts(4, 2)
    mp = ("hs", [400.0, 1.3], 320.0, 80.0)
    u_full = reduced_potential_bending_counts(c, 330.0, *mp, 1.0, 1.0,
                                              kappa_bend=0.5, n_bend=6)
    u_contacts = reduced_potential_counts(c, 330.0, *mp, 1.0, 1.0)
    assert abs(u_full - (u_contacts + 0.5 * 6)) < 1e-12
    assert reduced_potential_bending_counts(
        c, 330.0, *mp, 1.0, 1.0, kappa_bend=0.0, n_bend=6) == u_contacts

    # (2) Metropolis helper includes the bending contribution.  Favorable bends
    # (delta_bends < 0) always accept without a draw; an unfavorable pure bend
    # change is probabilistic.
    assert metropolis_accept_delta(0, 0, 1.0, 1.0, 1.0, 0.99,
                                   kappa_bend=0.5, delta_bends=-2) is True
    assert metropolis_accept_delta(0, 0, 1.0, 1.0, 1.0, 0.90,
                                   kappa_bend=1.0, delta_bends=1) is False  # du=1
    assert metropolis_accept_delta(0, 0, 1.0, 1.0, 1.0, 0.10,
                                   kappa_bend=1.0, delta_bends=1) is True

    # (3) Total bend count equals the sum of per-chain counts, and periodic chains
    # crossing the box boundary are counted from contiguous unwrapped coordinates.
    from lattice_bending import count_bends
    state = mcs.initialize_dispersed_state(3, 8, 12, seed=5)
    total = mcs.total_bend_count(state.coords_unwrapped)
    per_chain = sum(count_bends(state.coords_unwrapped[k])
                    for k in range(state.n_chains))
    assert total == per_chain == state.n_bend

    # (4) The fixed bending term cancels exactly from the REMD swap for any kappa
    # and any (different) bend counts.
    ci, cj = ContactCounts(3, 5), ContactCounts(7, 2)
    base = swap_log_accept_counts(ci, cj, 300.0, 350.0, *mp, 1.0, 1.0)
    for kap in (0.0, 0.7, 2.0):
        for ni, nj in ((0, 5), (4, 4), (6, 1)):
            def u(cc, T, n):
                return reduced_potential_bending_counts(
                    cc, T, *mp, 1.0, 1.0, kappa_bend=kap, n_bend=n)
            la = (u(ci, 300.0, ni) + u(cj, 350.0, nj)
                  - u(cj, 300.0, nj) - u(ci, 350.0, ni))
            assert abs(la - base) < 1e-9

    # (5) A positive penalty straightens the chains: mean bend fraction drops.
    long_kw = dict(n_chains=3, chain_length=8, box_size=12,
                   Ts=np.linspace(320, 340, 3), local_sweeps_per_swap=3,
                   translation_sweeps_per_swap=1, n_cycles=160, model_name="hs",
                   params=[0.0, 0.0], Tref=330.0, Tscale=40.0, seed=321,
                   n_workers=1, verbose=False)
    reps0, *_ = run_remd_multichain(kappa_bend=0.0, **long_kw)
    repsK, *_ = run_remd_multichain(kappa_bend=1.5, **long_kw)
    bf0 = np.nanmean(_bend_fraction_by_temp(reps0, 3, 8, 0.5))
    bfK = np.nanmean(_bend_fraction_by_temp(repsK, 3, 8, 0.5))
    assert bfK < bf0, (
        f"positive kappa did not reduce bend fraction: {bfK:.3f} !< {bf0:.3f}")
    print(f"  quick-test bending (potential/Metropolis/total/swap-cancel/"
          f"straightens {bfK:.3f}<{bf0:.3f}): PASSED")


def _qt_saturating_cooperative() -> None:
    """Check the label-blind all-contact saturation Hamiltonian."""
    model = "saturating_cooperative_contact"
    p = [700.0, 2.4, 5.0, 0.15]
    p0 = [700.0, 2.4, 0.0, 0.15]
    Tref, Tscale = 320.0, 80.0
    T = 335.0

    def u_sat(m, n_beads, temperature=T):
        b = 700.0 / T - 2.4
        if temperature != T:
            b = 700.0 / float(temperature) - 2.4
        q = float(m) / float(n_beads)
        r = q / 0.15
        return float(n_beads) * (b * q - 5.0 * q * q / (1.0 + r * r))

    # The exact single-chain formula is evaluated at the total contact count and
    # total bead count.
    state = mcs.initialize_dispersed_state(3, 8, 12, seed=6)
    m_total = int(state.counts.intra) + int(state.counts.inter)
    total_beads = state.n_chains * state.chain_length
    got = reduced_contact_potential_state(
        state, T, model, p, Tref, Tscale, 1.0, 1.0)
    assert abs(got - u_sat(m_total, total_beads)) < 1e-9

    # Reclassifying contacts without changing their total cannot change u.
    state_a = state.copy()
    state_b = state.copy()
    state_a.counts = ContactCounts(2, 5)
    state_b.counts = ContactCounts(5, 2)
    ua = reduced_contact_potential_state(
        state_a, T, model, p, Tref, Tscale, 1.0, 1.0)
    ub = reduced_contact_potential_state(
        state_b, T, model, p, Tref, Tscale, 1.0, 1.0)
    assert ua == ub

    # Unequal contact scales are invalid; equal zero disables contacts only.
    for li, lin in ((1.0, 0.0), (0.0, 1.0), (0.5, 0.25)):
        try:
            reduced_contact_potential_state(
                state, T, model, p, Tref, Tscale, li, lin)
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError("saturation model accepted unequal contact scales")
    assert reduced_contact_potential_state(
        state, T, model, p, Tref, Tscale, 0.0, 0.0) == 0.0
    u_bend = reduced_potential_state(state, T, model, p, Tref, Tscale, 0.0, 0.0,
                                     kappa_bend=0.5)
    assert abs(u_bend - 0.5 * state.n_bend) < 1e-12

    # Every proposal delta equals the exact change in the total-contact potential.
    st = mcs.initialize_dispersed_state(3, 8, 12, seed=23)
    rng = random.Random(11)
    kb = 0.4
    n_checked = 0
    for _ in range(600):
        prop = mvs.propose_local(st, rng)
        if not prop.ok:
            continue
        d_intra, d_inter = mvs.proposal_delta(st, prop)
        d_bends = mvs.proposal_delta_bends(st, prop)
        m_old = int(st.counts.intra) + int(st.counts.inter)
        d_total = int(d_intra) + int(d_inter)
        u_before = reduced_potential_state(st, T, model, p, Tref, Tscale,
                                           1.0, 1.0, kappa_bend=kb)
        du = (u_sat(m_old + d_total, st.n_chains * st.chain_length)
              - u_sat(m_old, st.n_chains * st.chain_length)
              + kb * int(d_bends))
        mvs.apply_proposal(st, prop, (d_intra, d_inter), delta_bends=d_bends)
        u_after = reduced_potential_state(st, T, model, p, Tref, Tscale,
                                          1.0, 1.0, kappa_bend=kb)
        assert abs((u_after - u_before) - du) < 1e-9
        n_checked += 1
    assert n_checked > 50

    # The generalized swap uses the same total-contact Hamiltonian.
    sa = mcs.initialize_dispersed_state(3, 8, 12, seed=21)
    sb = mcs.initialize_dispersed_state(3, 8, 12, seed=22)
    Ti, Tj = 305.0, 350.0

    def u_state(s, t):
        return reduced_contact_potential_state(s, t, model, p, Tref, Tscale,
                                               1.0, 1.0)
    manual = (u_state(sa, Ti) + u_state(sb, Tj)
              - u_state(sb, Ti) - u_state(sa, Tj))
    got = swap_log_accept_state(sa, sb, Ti, Tj, model, p, Tref, Tscale, 1.0, 1.0)
    assert abs(got - manual) < 1e-9

    # M = 1 reproduces the original single-chain Hamiltonian exactly.
    saw_rng = np.random.RandomState(4)
    for _ in range(4):
        one = mcs.make_state(np.stack([mcs.generate_saw(18, saw_rng)]), 60)
        assert int(one.counts.inter) == 0
        for kap in (0.0, 0.8):
            u_mc = reduced_potential_state(one, T, model, p, Tref, Tscale,
                                           1.0, 1.0, kappa_bend=kap)
            u_ref = remd.reduced_potential_bending(
                int(one.counts.intra), T, model, p, Tref, Tscale, kappa_bend=kap,
                n_bend=one.n_bend, n_beads=one.chain_length)
            assert abs(u_mc - u_ref) < 1e-9

    # A0 = 0 nests the label-blind hs model.
    u_lin = reduced_contact_potential_state(
        state, T, "hs", [700.0, 2.4], Tref, Tscale, 1.0, 1.0)
    u_a0 = reduced_contact_potential_state(
        state, T, model, p0, Tref, Tscale, 1.0, 1.0)
    assert abs(u_a0 - u_lin) < 1e-9

    # Bending disabled / enabled, and serial vs multiprocessing determinism.
    run_kw = dict(n_chains=2, chain_length=8, box_size=10,
                  Ts=np.linspace(305, 350, 4), local_sweeps_per_swap=1,
                  translation_sweeps_per_swap=1, n_cycles=10, model_name=model,
                  params=p, Tref=Tref, Tscale=Tscale, lambda_intra=1.0,
                  lambda_inter=1.0, seed=13, verbose=False, debug_contacts=True)
    for kap in (0.0, 0.5):
        reps1, sp1, sa1, wh1 = run_remd_multichain(kappa_bend=kap, n_workers=1,
                                                   **run_kw)
        reps2, sp2, sa2, wh2 = run_remd_multichain(kappa_bend=kap, n_workers=2,
                                                   **run_kw)
        assert np.array_equal(sp1, sp2) and np.array_equal(sa1, sa2)
        assert np.array_equal(wh1, wh2)
        for ra, rb in zip(reps1, reps2):
            assert np.array_equal(ra.state.coords_unwrapped,
                                  rb.state.coords_unwrapped)
            assert np.array_equal(ra.state.intra_contacts_by_chain,
                                  rb.state.intra_contacts_by_chain)
            assert ra.state.n_bend == rb.state.n_bend
            assert ra.u_traj == rb.u_traj
            mcs.validate_state(ra.state)
        assert all(math.isfinite(x) for r in reps1 for x in r.u_traj)

    # Aggregate ContactCounts helpers lack M*N and must refuse this model.
    for fn, kw in ((reduced_potential_counts, {}),
                   (reduced_potential_bending_counts,
                    dict(kappa_bend=0.3, n_bend=5))):
        try:
            fn(state.counts, T, model, p, Tref, Tscale, 1.0, 1.0, **kw)
        except NotImplementedError as exc:
            assert "nonlinear" in str(exc)
        else:  # pragma: no cover - the guard is the point of the test
            raise AssertionError(f"{fn.__name__} accepted a nonlinear model")

    print("  quick-test saturating-cooperative all-contact Hamiltonian "
          "(formula/label-blind/move-delta/swap/M=1/A0=0/determinism): PASSED")


def _qt_local_coordination() -> None:
    """Per-bead degree cache + coordination observables of the local rule."""
    model = "local_coordination_saturation"
    p = [700.0, 2.3, 1.2, 0.4]
    # (1) Cache == oracle after every accepted move of all six types, in a dense
    # box with wraparound neighbours, at default and non-default degree weights.
    for weights in (DEFAULT_DEGREE_WEIGHTS, (1.0, 0.25)):
        st = mcs.initialize_dispersed_state(4, 6, 4, seed=2, track_degrees=True)
        counters = mvs.new_move_counters()
        for s in range(20):
            mc_sweep(st, counters, 340.0, model, p, 320.0, 80.0, 1.0, 1.0, 24, 4,
                     random.Random(50 + s), n_reptation=4, n_rotation=4,
                     debug_contacts=True, degree_weights=weights)
        assert np.all(counters[:, 3] > 0)
        mcs.validate_state(st)
    # (2) A0 = 0 reproduces hs bit for bit; hs never builds the degree cache.
    kw = dict(n_chains=3, chain_length=8, box_size=8, Ts=np.linspace(305, 350, 4),
              local_sweeps_per_swap=1, translation_sweeps_per_swap=1, n_cycles=8,
              Tref=320.0, Tscale=80.0, seed=31, verbose=False)
    reps0, _, sa0, _ = run_remd_multichain(model_name=model,
                                           params=[700.0, 2.3, 0.0, 0.4], **kw)
    repsh, _, sah, _ = run_remd_multichain(model_name="hs", params=[700.0, 2.3],
                                           **kw)
    assert np.array_equal(sa0, sah)
    for a, b in zip(reps0, repsh):
        assert a.u_traj == b.u_traj and a.m_intra_traj == b.m_intra_traj
        assert b.state.degrees is None
    # (3) Invariants and serial vs 2-worker identity of the new observables.
    r1, *_ = run_remd_multichain(model_name=model, params=p, n_workers=1, **kw)
    r2, *_ = run_remd_multichain(model_name=model, params=p, n_workers=2, **kw)
    for a, b in zip(r1, r2):
        H = np.array(a.degree_hist_traj)
        m_total = np.array(a.m_intra_traj) + np.array(a.m_inter_traj)
        assert np.all(H.sum(axis=1) == 24) and np.array_equal(H @ np.arange(7),
                                                               2 * m_total)
        assert np.array_equal(H, np.array(b.degree_hist_traj))
        assert a.coop_sum_traj == b.coop_sum_traj and a.u_traj == b.u_traj
        assert np.array_equal(a.coord_joint, b.coord_joint)
        assert np.array_equal(a.state.degrees, b.state.degrees)
    print("  quick-test local coordination (degree cache vs oracle, weights, "
          "A0=0 == hs, invariants, serial == 2-worker): PASSED")


def _qt_short_run(n_workers, tmp, tag, lambda_intra=1.0, lambda_inter=1.0,
                  debug=True, kappa_bend=0.0):
    import os as _os
    Ts = np.linspace(305, 350, 4)
    reps, sp, sa, wh = run_remd_multichain(
        n_chains=2, chain_length=8, box_size=10, Ts=Ts,
        local_sweeps_per_swap=1, translation_sweeps_per_swap=1, n_cycles=12,
        model_name="hs", params=[400.0, 1.3], Tref=320.0, Tscale=80.0,
        lambda_intra=lambda_intra, lambda_inter=lambda_inter,
        kappa_bend=kappa_bend,
        seed=13, n_workers=n_workers, verbose=False, debug_contacts=debug)
    # Walker identities always a permutation.
    assert wh.shape == (12, len(Ts))
    for row in wh:
        assert sorted(row.tolist()) == list(range(len(Ts)))
    # States remain valid; cached counts match the oracle.
    for rep in reps:
        mcs.validate_state(rep.state)
    return reps, sp, sa, wh, Ts


def _qt_serial_vs_workers(tmp) -> None:
    # Determinism must hold both with bending off and with a nonzero penalty.
    for kappa in (0.0, 0.6):
        r1 = _qt_short_run(1, tmp, "serial", kappa_bend=kappa)
        r2 = _qt_short_run(2, tmp, "workers", kappa_bend=kappa)
        # Deterministic per-lane seeding => identical results across worker counts.
        for a, b in zip(r1[0], r2[0]):
            assert a.state.counts.as_tuple() == b.state.counts.as_tuple(), (
                "serial and 2-worker runs diverged despite identical seeds")
            assert np.array_equal(a.state.coords_unwrapped, b.state.coords_unwrapped)
            assert a.state.n_bend == b.state.n_bend
            assert a.n_bend_traj == b.n_bend_traj
    print("  quick-test serial vs 2-worker determinism (kappa 0 and 0.6): PASSED")


def _qt_output_roundtrip(tmp) -> None:
    import os as _os
    reps, sp, sa, wh, Ts = _qt_short_run(1, tmp, "io")
    prefix = _os.path.join(tmp, "qt_mc")
    results = summarize_results(reps, Ts, burnin_frac=0.4, rg_scale=1.0)
    for rep, r in zip(reps, results):
        r["local_acceptance_rate"] = rep.local_acceptance_rate()
        r["translation_acceptance_rate"] = rep.translation_acceptance_rate()
    dist = build_run_distributions(reps, Ts, burnin_frac=0.4, rg_bins=20,
                                   rg_scale=1.0)
    attach_metadata(
        dist, M=2, N=8, L=10, Ts=Ts, seed=13, model_name="hs",
        param_names=["h", "s"], model_params=[400.0, 1.3], Tref=320.0,
        Tscale=80.0, lambda_intra=1.0, lambda_inter=1.0,
        local_sweeps_per_swap=1, translation_sweeps_per_swap=1, n_cycles=12,
        burnin_frac=0.4, cluster_contact_threshold=1,
        parameter_source="params_cli", fit_summary_json=None)
    mcio.save_results_csv(results, prefix)
    mcio.save_swap_csv(sp, sa, Ts, prefix)
    mcio.save_move_acceptance_csv([r.move_counters for r in reps], mvs.MOVE_TYPES,
                                  Ts, prefix)
    npz_path = mcio.save_distributions_npz(dist, prefix)
    mcio.save_run_summary({"schema_version": SCHEMA_VERSION, "M": 2}, f"{prefix}_run_summary.json")

    with np.load(npz_path, allow_pickle=True) as data:
        for key in ("Ts", "m_intra_vals", "P_m_intra", "m_inter_vals",
                    "P_m_inter", "rg_edges", "rg_centers", "P_mean_chain_rg",
                    "fmax_edges", "fmax_centers", "P_fmax", "M", "N", "L",
                    "lambda_intra", "lambda_inter", "model_params",
                    "volume_fraction", "seed", "temperatures", "schema_version"):
            assert key in data, f"distributions NPZ missing metadata key {key}"
        assert int(data["M"]) == 2 and int(data["N"]) == 8 and int(data["L"]) == 10
        assert float(data["lambda_intra"]) == 1.0
        for name in ("P_m_intra", "P_m_inter", "P_mean_chain_rg", "P_fmax"):
            for row in data[name]:
                finite = row[np.isfinite(row)]
                if finite.size:
                    assert abs(float(finite.sum()) - 1.0) < 1e-6, f"{name} not normalized"

    # HDF5 snapshot round-trip (explicit chain identity).
    if mcio.h5py_available():
        import h5py
        h5_path = _os.path.join(tmp, "qt_snap.h5")
        writer = mcio.MultiChainSnapshotWriter(
            h5_path, n_chains=2, chain_length=8, n_temperatures=len(Ts),
            metadata={"M": 2, "N": 8, "L": 10, "lambda_intra": 1.0,
                      "lambda_inter": 1.0, "model_params": [400.0, 1.3],
                      "temperatures": [float(t) for t in Ts]})
        for cyc in range(3):
            coords = np.stack([r.state.coords_unwrapped for r in reps])
            writer.append(
                cycle=cyc, coordinates=coords,
                walker_id=np.arange(len(Ts)),
                m_intra=np.array([r.state.counts.intra for r in reps]),
                m_inter=np.array([r.state.counts.inter for r in reps]),
                mean_chain_rg2=np.array(
                    [obs.chain_geometry_summary(r.state)["mean_chain_rg2_lattice"]
                     for r in reps]),
                largest_cluster_size=np.array([1 for _ in reps]))
        writer.mark_complete()
        writer.close()
        with h5py.File(h5_path, "r") as f:
            assert f["snapshots"].attrs["status"] == "complete"
            assert f["snapshots"].attrs["coordinate_dims"] == \
                "snapshot,temperature_lane,chain,monomer,xyz"
            coords = f["snapshots"]["coordinates"]
            assert coords.shape == (3, len(Ts), 2, 8, 3)
            assert int(f["metadata"].attrs["M"]) == 2
        print("  quick-test output + HDF5 snapshot round-trip: PASSED")
    else:
        print("  quick-test output round-trip (HDF5 skipped): PASSED")


def _qt_strong_attraction_smoke() -> None:
    # A strong interchain attraction should increase m_inter and the largest
    # cluster fraction relative to the athermal control (broad statistical check).
    # Contacts are FAVORED when the reduced bias b(T) < 0 (coupling K = -b > 0);
    # hs params (h=0, s=4) give a constant strongly-attractive b(T) = -4.
    Ts = np.linspace(320, 340, 3)
    common = dict(n_chains=4, chain_length=6, box_size=8, Ts=Ts,
                  local_sweeps_per_swap=2, translation_sweeps_per_swap=3,
                  n_cycles=120, model_name="hs", params=[0.0, 4.0], Tref=330.0,
                  Tscale=40.0, seed=7, n_workers=1, verbose=False)
    reps_ath, *_ = run_remd_multichain(lambda_intra=0.0, lambda_inter=0.0, **common)
    reps_att, *_ = run_remd_multichain(lambda_intra=1.0, lambda_inter=1.0, **common)

    def mean_tail(reps, attr):
        vals = []
        for rep in reps:
            arr = np.asarray(getattr(rep, attr), dtype=float)
            vals.append(arr[len(arr) // 2:].mean())
        return float(np.mean(vals))
    m_inter_ath = mean_tail(reps_ath, "m_inter_traj")
    m_inter_att = mean_tail(reps_att, "m_inter_traj")
    fmax_ath = mean_tail(reps_ath, "lcf_traj")
    fmax_att = mean_tail(reps_att, "lcf_traj")
    assert m_inter_att >= m_inter_ath, (
        f"strong attraction did not raise m_inter ({m_inter_att} < {m_inter_ath})")
    assert fmax_att >= fmax_ath, (
        f"strong attraction did not raise largest-cluster fraction "
        f"({fmax_att} < {fmax_ath})")
    print("  quick-test strong-attraction smoke (m_inter/fmax up): PASSED")


def _qt_independent_init() -> None:
    Ts = np.linspace(305, 350, 4)
    reps = _build_independent_replicas(Ts, 3, 6, 12, base_seed=1234,
                                       cluster_contact_threshold=1)
    assert not np.array_equal(reps[0].state.coords_unwrapped,
                              reps[1].state.coords_unwrapped), \
        "independent lanes must not share one starting configuration"
    for lane, rep in enumerate(reps):
        assert rep.init_seed == 1234 + INITIALIZATION_SEED_STRIDE * lane
    print("  quick-test independent per-lane initialization: PASSED")


def _qt_canonicalization() -> None:
    state = mcs.initialize_dispersed_state(2, 6, 10, seed=7)
    counts0 = state.counts.as_tuple()
    rg0 = mcs.per_chain_rg2(state).copy()
    wrapped0 = state.wrapped().copy()
    L = state.box_size
    state.coords_unwrapped[1] += np.array([2 * L, -3 * L, L], dtype=np.int64)
    mcs.canonicalize_chain_coordinates(state, 1)
    b0 = state.coords_unwrapped[1, 0]
    assert np.all((b0 >= 0) & (b0 < L))
    assert state.counts.as_tuple() == counts0
    assert np.array_equal(state.wrapped(), wrapped0)
    np.testing.assert_allclose(mcs.per_chain_rg2(state), rg0)
    mcs.validate_state(state)
    print("  quick-test coordinate canonicalization invariance: PASSED")


class _ScriptRandom:
    """Minimal deterministic RNG stub for exact hand-constructed move tests.

    ``randrange`` and ``random`` pop scripted values from independent queues so a
    proposer's draws are fully controlled (and independent of the CPython PRNG
    implementation).  Only the methods the proposers call are provided.
    """

    def __init__(self, ints, floats=()):
        self._ints = list(ints)
        self._floats = list(floats)

    def randrange(self, n):  # noqa: ARG002 - n is intentionally ignored
        return self._ints.pop(0)

    def random(self):
        return self._floats.pop(0)


def _qt_reptation_regression() -> None:
    # (a) Exact hand-constructed coordinates, head removal, v = (0, 1, 0).
    chain = np.array([(2, 2, 2), (3, 2, 2), (4, 2, 2), (5, 2, 2)], dtype=np.int64)
    v_head = mvs.NN6.index((0, 1, 0))
    state = mcs.make_state(np.stack([chain]), 12)
    prop = mvs.propose_reptation(state, _ScriptRandom([0, v_head], [0.1]))
    assert prop.ok and prop.state_changing
    assert prop.moved == {0: (3, 2, 2), 1: (4, 2, 2), 2: (5, 2, 2), 3: (5, 3, 2)}
    # delta_contacts agrees with a full recount before/after applying the move.
    d = mvs.proposal_delta(state, prop)
    mvs.apply_proposal(state, prop, d)
    mcc.assert_counts_match(state, "reptation head")
    mcs.validate_state(state)

    # (b) Exact tail removal, v = (0, 0, 1), on a fresh chain.
    state2 = mcs.make_state(np.stack([chain]), 12)
    v_tail = mvs.NN6.index((0, 0, 1))
    prop2 = mvs.propose_reptation(state2, _ScriptRandom([0, v_tail], [0.9]))
    assert prop2.ok and prop2.moved == {
        0: (2, 2, 3), 1: (2, 2, 2), 2: (3, 2, 2), 3: (4, 2, 2)}
    d2 = mvs.proposal_delta(state2, prop2)
    mvs.apply_proposal(state2, prop2, d2)
    mcc.assert_counts_match(state2, "reptation tail")
    mcs.validate_state(state2)

    # (c) Many reptation-only athermal moves keep a multi-chain state valid and
    # the cached counts consistent (delta vs full recount, via debug_contacts).
    ms = mcs.initialize_dispersed_state(3, 8, 12, seed=21)
    counters = mvs.new_move_counters()
    mc_sweep(ms, counters, 330.0, "hs", [400.0, 1.3], 320.0, 80.0,
             lambda_intra=0.0, lambda_inter=0.0,
             n_local=0, n_translation=0, rng=random.Random(3),
             n_reptation=600, n_rotation=0, debug_contacts=True)
    mcs.validate_state(ms)
    idx = mvs.MOVE_INDEX["reptation"]
    assert counters[idx, 0] == 600 and counters[idx, 3] > 0
    print("  quick-test reptation regression (exact coords + delta + validity): PASSED")


def _qt_rotation_regression() -> None:
    # (a) Exact hand-constructed coordinates: pivot bead 0, 90-degree rotation
    # about z (a proper cubic rotation guaranteed to be in the 24-element pool).
    Rz90 = ((0, -1, 0), (1, 0, 0), (0, 0, 1))
    idx_rot = remd.ROT_MATS.index(Rz90)
    chain = np.array([(2, 2, 2), (3, 2, 2), (4, 2, 2)], dtype=np.int64)
    state = mcs.make_state(np.stack([chain]), 12)
    prop = mvs.propose_chain_rotation(state, _ScriptRandom([0, 0, idx_rot]))
    assert prop.ok and prop.state_changing
    # Bead 0 (pivot) excluded; beads 1,2 rotate about (2,2,2).
    assert prop.moved == {1: (2, 3, 2), 2: (2, 4, 2)}
    d = mvs.proposal_delta(state, prop)
    mvs.apply_proposal(state, prop, d)
    mcc.assert_counts_match(state, "rotation")
    mcs.validate_state(state)

    # (b) Identity rotation (the 24th pool element) moves nothing.
    state_id = mcs.make_state(np.stack([chain]), 12)
    prop_id = mvs.propose_chain_rotation(
        state_id, _ScriptRandom([0, 1, len(remd.ROT_MATS)]))
    assert prop_id.ok and not prop_id.state_changing

    # (c) Rigid rotation preserves each chain's Rg^2 EXACTLY: many rotation-only
    # athermal sweeps leave per-chain Rg^2 unchanged, and the state stays valid.
    ms = mcs.initialize_dispersed_state(3, 8, 14, seed=31)
    rg2_before = mcs.per_chain_rg2(ms).copy()
    counters = mvs.new_move_counters()
    mc_sweep(ms, counters, 330.0, "hs", [400.0, 1.3], 320.0, 80.0,
             lambda_intra=0.0, lambda_inter=0.0,
             n_local=0, n_translation=0, rng=random.Random(4),
             n_reptation=0, n_rotation=600, debug_contacts=True)
    mcs.validate_state(ms)
    np.testing.assert_allclose(mcs.per_chain_rg2(ms), rg2_before)
    idx = mvs.MOVE_INDEX["rotation"]
    assert counters[idx, 0] == 600
    print("  quick-test rotation regression (exact coords + Rg^2 invariance): PASSED")


def _qt_athermal_move_baseline() -> None:
    # Detailed-balance smoke: reptation-only sampling at an athermal potential
    # must reproduce the self-avoiding-walk Rg^2 baseline within statistical
    # error (reptation is symmetric and preserves the uniform SAW measure).
    N, L = 8, 30
    rng_np = np.random.RandomState(123)
    saw_rg2 = np.array(
        [mcs.chain_radius_of_gyration_squared(
            mcs.make_state(np.stack([mcs.generate_saw(N, rng_np)]), L), 0)
         for _ in range(400)])
    baseline = float(saw_rg2.mean())

    state = mcs.make_state(np.stack([mcs.generate_saw(N, np.random.RandomState(7))]), L)
    counters = mvs.new_move_counters()
    samples = []
    for cyc in range(120):
        mc_sweep(state, counters, 330.0, "hs", [400.0, 1.3], 320.0, 80.0,
                 lambda_intra=0.0, lambda_inter=0.0,
                 n_local=0, n_translation=0, rng=random.Random(1000 + cyc),
                 n_reptation=40, n_rotation=0)
        if cyc >= 40:  # discard burn-in
            samples.append(mcs.chain_radius_of_gyration_squared(state, 0))
    sampled = float(np.mean(samples))
    rel = abs(sampled - baseline) / baseline
    assert rel < 0.30, (
        f"reptation athermal Rg^2 {sampled:.3f} deviates {rel:.2%} from SAW "
        f"baseline {baseline:.3f} (>30%): detailed balance / ergodicity suspect")
    print(f"  quick-test athermal reptation matches SAW Rg^2 baseline "
          f"(rel={rel:.2%}): PASSED")


def _qt_dc_over_L() -> None:
    # (a) Hand-built COMs, no boundary crossing: two 2-bead chains whose COMs are
    # (0, 0.5, 0) and (3, 0.5, 0) in a box of L = 10 -> Dc = 3, Dc/L = 0.3.
    L = 10
    chain_a = np.array([(0, 0, 0), (0, 1, 0)], dtype=np.int64)
    chain_near = np.array([(3, 0, 0), (3, 1, 0)], dtype=np.int64)
    dc = obs.mean_pair_com_distance_over_L(
        mcs.make_state(np.stack([chain_a, chain_near]), L))
    assert abs(dc - 0.3) < 1e-12

    # (b) Minimum-image check: the second chain sits at the FAR boundary, COM
    # (9, 0.5, 0).  The raw separation is 9, but the nearest periodic image is 1.
    # A missing min-image term would report 0.9 here.
    chain_far = np.array([(9, 0, 0), (9, 1, 0)], dtype=np.int64)
    dc_far = obs.mean_pair_com_distance_over_L(
        mcs.make_state(np.stack([chain_a, chain_far]), L))
    assert abs(dc_far - 0.1) < 1e-12, (
        f"Dc/L={dc_far} != 0.1: minimum-image convention not applied to the "
        f"COM separation")

    # (c) The same physical configuration with the far chain shifted one box in
    # -x: its unwrapped COM is now (-1, 0.5, 0), OUTSIDE the primary box.  Dc is
    # unchanged, confirming COMs are never wrapped and only the separation is
    # min-imaged.
    dc_out = obs.mean_pair_com_distance_over_L(
        mcs.make_state(np.stack([chain_a, chain_far - np.array([L, 0, 0])]), L))
    assert abs(dc_out - 0.1) < 1e-12

    # (d) M = 1: no interchain pairs -> NaN.
    solo = mcs.make_state(np.stack([mcs.generate_saw(8, np.random.RandomState(3))]), 20)
    assert math.isnan(obs.mean_pair_com_distance_over_L(solo))

    # (e) cycle_observables agrees with a direct recomputation, and the lattice
    # form is exactly L * (Dc/L).
    state = mcs.initialize_dispersed_state(4, 6, 12, seed=17)
    cyc = obs.cycle_observables(state, 1)
    direct = obs.mean_pair_com_distance_over_L(state)
    assert abs(cyc["dc_over_L"] - direct) < 1e-12, "dc_over_L mismatch"
    assert abs(cyc["dc_lattice"] - direct * 12.0) < 1e-12, "dc_lattice mismatch"

    # (f) Smoke: for dispersed athermal states Dc/L is O(1) and roughly box-size
    # insensitive (Dc itself scales with L, which is why the paper reports Dc/L).
    # The min-image distance is bounded by L*sqrt(3)/2, so Dc/L < 0.867 always.
    def mean_dc_over_L(box):
        return float(np.mean([
            obs.mean_pair_com_distance_over_L(
                mcs.initialize_dispersed_state(6, 6, box, seed=100 + s))
            for s in range(12)]))
    d12, d16 = mean_dc_over_L(12), mean_dc_over_L(16)
    for box, d in ((12, d12), (16, d16)):
        assert 0.25 < d < 0.75, f"dispersed Dc/L={d:.3f} at L={box} is not O(1)"
    assert abs(d12 - d16) < 0.15, (
        f"dispersed Dc/L varies strongly with box size ({d12:.3f} vs {d16:.3f})")
    print(f"  quick-test Dc/L (min-image, M=1 NaN, "
          f"dispersed Dc/L~{0.5 * (d12 + d16):.2f}): PASSED")


def _qt_diagnostics(tmp) -> None:
    import os as _os
    reps, sp, sa, wh, Ts = _qt_short_run(1, tmp, "diag")
    diag = mcd.compute_multichain_diagnostics(
        reps, sp, sa, wh, Ts, burnin_frac=0.5, rg_scale=1.0)
    prefix = _os.path.join(tmp, "qt_diag")
    files = mcd.save_all_diagnostics(
        diag, reps, wh, Ts, out_prefix=prefix, burnin_frac=0.5, rg_scale=1.0,
        save_trajectories=True)
    for key in ("diagnostics_json", "convergence_csv", "round_trips_csv",
                "walker_occupancy_csv", "diagnostic_trajectories_npz"):
        assert _os.path.exists(files[key]), f"diagnostics file {key} missing"
    with np.load(files["diagnostic_trajectories_npz"]) as data:
        for key in ("u_post", "m_intra_post", "m_inter_post",
                    "per_chain_rg_post", "walker_temp_index_post"):
            assert key in data and data[key].dtype != object
    print("  quick-test diagnostics files + trajectories: PASSED")


def run_quick_test() -> None:
    import tempfile
    print("multichain quick-test:")
    _qt_unit_invariants()
    _qt_m1_regression()
    _qt_lambda_modes()
    _qt_generalized_swap()
    _qt_saturating_cooperative()
    _qt_local_coordination()
    _qt_bending()
    _qt_independent_init()
    _qt_canonicalization()
    _qt_reptation_regression()
    _qt_rotation_regression()
    _qt_dc_over_L()
    with tempfile.TemporaryDirectory() as tmp:
        _qt_serial_vs_workers(tmp)
        _qt_output_roundtrip(tmp)
        _qt_diagnostics(tmp)
    _qt_athermal_move_baseline()
    _qt_strong_attraction_smoke()
    print("quick-test complete.")


if __name__ == "__main__":
    sys.exit(main())
