#!/usr/bin/env python3
"""Replica-exchange umbrella sampler for an athermal lattice polymer.

The physical target is the uniform measure over self-avoiding walks.  The only
energy used while sampling is an artificial, dimensionless harmonic bias in the
non-bonded contact count ``m``::

    B_j(m) = 0.5 * k * (m - m0_j)**2

The default ``k=0.30`` and center spacing ``3`` were selected from the existing
N=30, 44, and 60 athermal contact distributions to give roughly 25 percent
adjacent replica-exchange acceptance.  Exchange acceptance alone does not size
a ladder, though: a harmonic window's mode sits ``|s|/k`` *below* its center,
where ``s = d log P0/dm`` is the athermal log-density slope, so a ladder that
stops at the first center past the geometric maximum falls short of that
maximum by several contacts and starves the compact tail it exists to reach.
Centers therefore run to ``m_max + |s(m_max)|/k``, with ``|s(m_max)|`` supplied
as ``--tail_slope``; see :func:`center_extension`.  ``--tail_slope 0``
reproduces the old ladder and is kept only as an explicit escape hatch.

``--checkpoint`` is mandatory.  A run that fails a production diagnostic raises
before any baseline is written, so without a checkpoint every sample collected
is discarded; the checkpoint is what makes that failure recoverable.

Each umbrella samples ``exp[-B_j(m)]`` times the athermal density.  Adjacent
umbrellas exchange configurations, and the production histograms are combined
with discrete WHAM.  WHAM determines the otherwise unknown normalization of
each window before assigning every recorded sample the athermal weight

    w(m) = 1 / sum_j n_j * exp[f_j - B_j(m)].

Consequently, ``c_prob``, ``rg_prob``, and ``crg_prob`` in the output NPZ have
the umbrella bias removed.  The biased trajectories are never exposed under
the legacy ``*_samples`` names.  Optional raw arrays are systematic importance
resamples and are explicitly labelled as such.

The move geometry and Hastings-corrected pull moves are imported from
``single_chain_wang_landau.py`` so both enhanced samplers use exactly the same
Markov kernel.  Multiple windows run concurrently with a persistent process
pool.  ``--n_processes`` may be smaller than the number of windows; windows are
then time-shared without changing the Markov chain or exchange equations.
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
import tempfile
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from single_chain_wang_landau import (
    BEND_DEFINITION,
    MOVE_FUNCS,
    attempt_pull_move,
    build_distributions,
    compact_seed_chain,
    contact_count,
    contact_delta_from_occupancy,
    contact_upper_bound,
    coordination_histogram,
    count_bends,
    effective_sample_size,
    enumerate_rooted_saws,
    geometric_contact_maximum,
    radius_of_gyration,
    systematic_resample,
    validate_chain,
)


Vec = Tuple[int, int, int]
DEFAULT_UMBRELLA_K = 0.30
DEFAULT_WINDOW_SPACING = 3
# Coordination histogram bins count beads, so a bin never exceeds N and int16
# is four times smaller than int64 with no realistic risk of overflow.  The
# bound is enforced explicitly in validate_args rather than assumed.
COORDINATION_DTYPE = np.int16
CHECKPOINT_VERSION = 1
RAW_SAMPLES_WARNING = (
    "These arrays are systematic importance resamples with duplicates; do not "
    "use them for variance or error-bar estimation. Use c_blocked_stderr."
)


def logsumexp(values: np.ndarray, axis: Optional[int] = None) -> np.ndarray:
    """NumPy-only log-sum-exp with well-defined all-minus-infinity slices."""
    array = np.asarray(values, dtype=np.float64)
    maximum = np.max(array, axis=axis, keepdims=True)
    finite = np.isfinite(maximum)
    with np.errstate(invalid="ignore"):
        shifted = np.where(finite, array - maximum, -np.inf)
    total = np.sum(np.exp(shifted), axis=axis, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.where(finite, maximum + np.log(total), -np.inf)
    if axis is None:
        return np.asarray(result.squeeze())
    return np.squeeze(result, axis=axis)


def center_extension(tail_slope: float, umbrella_k: float) -> int:
    """Contacts by which the harmonic centers must run past ``m_max``.

    Window ``j`` samples ``p_j(m) ~ P0(m) exp[-k/2 (m-m0_j)^2]``, so with
    ``s(m) = d log P0/dm`` the biased log-density has derivative

        L'(m) = s(m) - k (m - m0_j).

    In the compact tail ``s < 0``, so an interior mode sits at
    ``m0_j + s/k``, that is ``|s|/k`` *below* the center.  A ladder that stops
    at the first center at or above ``m_max`` therefore never reaches
    ``m_max``: with ``k=0.30`` a slope of only ``-1.5`` displaces the endpoint
    window by five contacts.

    Requiring ``k (m0 - m_max) >= |s(m_max)|`` makes ``L'(m_max) >= 0``.
    Because ``log P0`` is concave in the compact tail, ``L'' = s' - k < 0``, so
    ``L'`` is decreasing and stays positive over the whole range: the endpoint
    window is pinned at ``m_max`` rather than merely peaked near it.  At
    equality ``p(m_max)/p(m_max-1) = exp(k/2) > 1``, so ``m_max`` is at least
    as well populated as the level below it.

    The condition is ``m0 >= m_max + |s(m_max)|/k``; this returns that
    allowance as the smallest integer at or above ``|s|/k``.  Over-extending is
    cheap - the surplus windows pin at ``m_max``, contribute samples there, and
    WHAM absorbs them - whereas under-extending loses the tail entirely, so the
    rounding is strictly upward with no tolerance.

    Do not reintroduce a tolerance here.  Subtracting even ``1e-9`` before the
    ceiling lets a genuine value round *down* and silently breaks the pinning
    guarantee above: ``|s|=3.0000000001`` at ``k=0.30`` would return 10, and
    ``k*10 < |s|``.  A plain ceiling can instead spend one extra contact on a
    binary artifact - ``2.1/0.30`` evaluates to ``7.000000000000001``, and
    about 1.5 percent of one- and two-decimal input pairs behave this way - but
    that costs at most one window, often none once the ladder is quantised by
    ``--window_spacing``, and it errs in the safe direction.
    """
    if not math.isfinite(tail_slope) or tail_slope < 0.0:
        raise ValueError("tail_slope must be finite and nonnegative")
    if not math.isfinite(umbrella_k) or umbrella_k <= 0.0:
        raise ValueError("umbrella_k must be finite and positive")
    return int(math.ceil(tail_slope / umbrella_k))


def make_window_centers(
    m_min: int, m_max: int, spacing: int, extension: int = 0
) -> np.ndarray:
    """Return integer centers from m_min through the first center at or above
    ``m_max + extension``.

    ``extension`` is the compact-tail allowance from :func:`center_extension`.
    With ``extension=0`` this reproduces the original ladder exactly; the
    arithmetic is now integer so that a large ``m_max`` cannot pick up a
    floating-point off-by-one window.
    """
    if m_max < m_min:
        raise ValueError("m_max must be at least m_min")
    if spacing < 1:
        raise ValueError("window spacing must be positive")
    extension = int(extension)
    if extension < 0:
        raise ValueError("center extension must be nonnegative")
    ceiling = m_max + extension
    count = (ceiling - m_min + spacing - 1) // spacing + 1
    return m_min + spacing * np.arange(count, dtype=np.int64)


def harmonic_bias_matrix(
    centers: np.ndarray, contact_values: np.ndarray, umbrella_k: float
) -> np.ndarray:
    """Return B[j,m] = k/2 (m-m0_j)^2 in reduced, dimensionless units."""
    centers = np.asarray(centers, dtype=np.float64)
    contacts = np.asarray(contact_values, dtype=np.float64)
    if centers.ndim != 1 or contacts.ndim != 1:
        raise ValueError("centers and contact_values must be one-dimensional")
    if not math.isfinite(umbrella_k) or umbrella_k <= 0.0:
        raise ValueError("umbrella_k must be finite and positive")
    return 0.5 * umbrella_k * np.square(contacts[None, :] - centers[:, None])


def solve_wham(
    window_histograms: np.ndarray,
    bias_matrix: np.ndarray,
    *,
    tolerance: float = 1e-12,
    max_iterations: int = 100_000,
    initial_free_energies: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Solve the discrete WHAM equations for the unbiased contact probability.

    ``free_energies[j]`` is ``-log Z_j`` when the unbiased contact probability
    is normalized.  Zero-count contact levels retain exactly zero probability;
    callers decide whether such levels are allowed before writing a baseline.
    """
    histogram = np.asarray(window_histograms, dtype=np.float64)
    bias = np.asarray(bias_matrix, dtype=np.float64)
    if histogram.ndim != 2 or histogram.shape != bias.shape:
        raise ValueError("window_histograms and bias_matrix must have equal 2D shapes")
    if np.any(~np.isfinite(histogram)) or np.any(histogram < 0.0):
        raise ValueError("window_histograms must be finite and nonnegative")
    if np.any(~np.isfinite(bias)):
        raise ValueError("bias_matrix must be finite")
    if not math.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("WHAM tolerance must be finite and positive")
    if max_iterations < 1:
        raise ValueError("WHAM max_iterations must be positive")

    samples_per_window = histogram.sum(axis=1)
    if np.any(samples_per_window <= 0.0):
        empty = np.flatnonzero(samples_per_window <= 0.0).tolist()
        raise ValueError(f"WHAM windows contain no samples: {empty}")
    pooled = histogram.sum(axis=0)
    observed = pooled > 0.0
    if not np.any(observed):
        raise ValueError("WHAM received no samples")

    n_windows = histogram.shape[0]
    if initial_free_energies is None:
        free_energies = np.zeros(n_windows, dtype=np.float64)
    else:
        free_energies = np.asarray(initial_free_energies, dtype=np.float64).copy()
        if free_energies.shape != (n_windows,) or np.any(~np.isfinite(free_energies)):
            raise ValueError("initial_free_energies has the wrong shape or non-finite values")

    log_samples = np.log(samples_per_window)
    converged = False
    delta = math.inf
    log_probability = np.full(pooled.size, -np.inf, dtype=np.float64)
    log_denominator = np.zeros(pooled.size, dtype=np.float64)

    for iteration in range(1, max_iterations + 1):
        log_denominator = logsumexp(
            log_samples[:, None] + free_energies[:, None] - bias,
            axis=0,
        )
        log_probability.fill(-np.inf)
        log_probability[observed] = (
            np.log(pooled[observed]) - log_denominator[observed]
        )
        log_probability -= float(logsumexp(log_probability))
        updated = -logsumexp(log_probability[None, :] - bias, axis=1)
        delta = float(np.max(np.abs(updated - free_energies)))
        free_energies = updated
        if delta < tolerance:
            converged = True
            break

    if not converged:
        raise RuntimeError(
            f"WHAM failed to converge in {max_iterations} iterations; "
            f"last max |delta f|={delta:.3e}"
        )

    # Recompute once at the converged offsets so returned weights and P(m) use
    # the same final iterate rather than values from the preceding one.
    log_denominator = logsumexp(
        log_samples[:, None] + free_energies[:, None] - bias,
        axis=0,
    )
    log_probability.fill(-np.inf)
    log_probability[observed] = np.log(pooled[observed]) - log_denominator[observed]
    log_probability -= float(logsumexp(log_probability))
    probability = np.exp(log_probability)
    normalized_window_probability = np.exp(
        log_probability[None, :] - bias + free_energies[:, None]
    )
    normalization_error = float(
        np.max(np.abs(normalized_window_probability.sum(axis=1) - 1.0))
    )
    if normalization_error > max(1e-10, 100.0 * tolerance):
        raise RuntimeError(
            "WHAM window probabilities are not normalized: maximum error "
            f"{normalization_error:.3e}"
        )

    return {
        "probability": probability,
        "log_probability": log_probability,
        "free_energies": free_energies,
        "log_denominator": log_denominator,
        "log_sample_weight_by_contact": -log_denominator,
        "window_probability": normalized_window_probability,
        "samples_per_window": samples_per_window,
        "iterations": iteration,
        "converged": converged,
        "max_delta": delta,
        "normalization_error": normalization_error,
    }


def empirical_adjacent_overlap(window_histograms: np.ndarray) -> np.ndarray:
    histogram = np.asarray(window_histograms, dtype=np.float64)
    if histogram.ndim != 2:
        raise ValueError("window_histograms must be two-dimensional")
    totals = histogram.sum(axis=1)
    if np.any(totals <= 0.0):
        raise ValueError("every histogram row must contain samples")
    probabilities = histogram / totals[:, None]
    return np.minimum(probabilities[:-1], probabilities[1:]).sum(axis=1)


def predicted_adjacent_diagnostics(
    window_probability: np.ndarray, bias_matrix: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Return WHAM-predicted overlap coefficients and exchange acceptance."""
    probability = np.asarray(window_probability, dtype=np.float64)
    bias = np.asarray(bias_matrix, dtype=np.float64)
    if probability.shape != bias.shape:
        raise ValueError("window_probability and bias_matrix shapes differ")
    n_pairs = probability.shape[0] - 1
    overlaps = np.empty(n_pairs, dtype=np.float64)
    exchange = np.empty(n_pairs, dtype=np.float64)
    for left in range(n_pairs):
        right = left + 1
        p_left = probability[left]
        p_right = probability[right]
        overlaps[left] = np.minimum(p_left, p_right).sum()
        # Rows are m sampled in the left window, columns are n sampled in the
        # right.  This is old reduced bias minus swapped reduced bias.
        log_acceptance = (
            bias[left, :, None]
            + bias[right, None, :]
            - bias[left, None, :]
            - bias[right, :, None]
        )
        acceptance = np.exp(np.minimum(0.0, log_acceptance))
        exchange[left] = float(
            np.sum(p_left[:, None] * p_right[None, :] * acceptance)
        )
    return overlaps, exchange


def _attempt_biased_move(
    chain: List[Vec],
    occupied: Set[Vec],
    contact: int,
    center: float,
    umbrella_k: float,
    m_min: int,
    m_max: int,
    rng: random.Random,
    pull_move_weight: float,
) -> Tuple[List[Vec], Set[Vec], int, bool, bool]:
    """Take one Metropolis-Hastings step under one harmonic umbrella."""
    if pull_move_weight > 0.0 and rng.random() < pull_move_weight:
        move = attempt_pull_move
    else:
        move = rng.choice(MOVE_FUNCS)
    valid, proposed_chain, proposed_occupied, log_q_ratio = move(
        chain, occupied, rng
    )
    if not valid:
        return chain, occupied, contact, False, False
    proposed_contact = contact + contact_delta_from_occupancy(
        occupied, proposed_occupied
    )
    if proposed_contact < m_min or proposed_contact > m_max:
        return chain, occupied, contact, True, False
    old_bias = 0.5 * umbrella_k * (contact - center) ** 2
    new_bias = 0.5 * umbrella_k * (proposed_contact - center) ** 2
    log_acceptance = old_bias - new_bias + log_q_ratio
    if log_acceptance >= 0.0 or rng.random() < math.exp(log_acceptance):
        return proposed_chain, proposed_occupied, proposed_contact, True, True
    return chain, occupied, contact, True, False


def advance_walker(
    state: Dict[str, Any],
    window_index: int,
    center: float,
    umbrella_k: float,
    block_steps: int,
    burn_steps: int,
    sample_every: int,
    m_min: int,
    m_max: int,
    pull_move_weight: float,
    record_bond_codes: bool = False,
) -> Dict[str, Any]:
    """Advance one walker between exchange attempts; safe for worker processes.

    ``record_bond_codes`` additionally stores each sampled configuration as
    N-1 uint8 bond codes (see :func:`encode_bond_codes`).  Encoding draws no
    random numbers, so the Markov chain and every other output are unchanged.
    """
    walker_id = int(state["walker_id"])
    chain = [tuple(map(int, site)) for site in state["chain"]]
    occupied = set(chain)
    contact = int(state["contact"])
    if contact_count(chain, occupied) != contact:
        raise RuntimeError(f"walker {walker_id} contact bookkeeping is inconsistent")
    rng = random.Random()
    rng.setstate(state["rng_state"])
    steps_done = int(state["steps_done"])
    accepted = int(state["accepted_moves"])
    geometrically_valid = int(state["geometrically_valid_moves"])

    contacts: List[int] = []
    radii: List[float] = []
    bends: List[int] = []
    coordination: List[np.ndarray] = []
    sample_steps: List[int] = []
    bond_codes: List[np.ndarray] = []

    for local_step in range(1, block_steps + 1):
        step = steps_done + local_step
        chain, occupied, contact, valid, was_accepted = _attempt_biased_move(
            chain,
            occupied,
            contact,
            center,
            umbrella_k,
            m_min,
            m_max,
            rng,
            pull_move_weight,
        )
        if valid:
            geometrically_valid += 1
        if was_accepted:
            accepted += 1
        if step > burn_steps and (step - burn_steps) % sample_every == 0:
            histogram = coordination_histogram(chain, occupied)
            if int(np.dot(np.arange(7, dtype=np.int64), histogram)) != 2 * contact:
                raise RuntimeError(
                    f"walker {walker_id} coordination histogram disagrees with m"
                )
            contacts.append(contact)
            radii.append(radius_of_gyration(chain))
            bends.append(count_bends(chain))
            coordination.append(histogram)
            sample_steps.append(step)
            if record_bond_codes:
                bond_codes.append(encode_bond_codes(chain))

    if contact_count(chain, occupied) != contact:
        raise RuntimeError(f"walker {walker_id} contact drift after block")
    result = {
        "walker_id": walker_id,
        "seed": int(state["seed"]),
        "chain": chain,
        "contact": contact,
        "rng_state": rng.getstate(),
        "steps_done": steps_done + block_steps,
        "accepted_moves": accepted,
        "geometrically_valid_moves": geometrically_valid,
        "contact_samples": np.asarray(contacts, dtype=np.int64),
        "rg_samples": np.asarray(radii, dtype=np.float64),
        "bend_samples": np.asarray(bends, dtype=np.int64),
        "coordination_histogram_samples": np.asarray(
            coordination, dtype=COORDINATION_DTYPE
        ).reshape((-1, 7)),
        "sample_steps": np.asarray(sample_steps, dtype=np.int64),
        "sample_windows": np.full(len(contacts), window_index, dtype=np.int64),
        "sample_walkers": np.full(len(contacts), walker_id, dtype=np.int64),
    }
    if record_bond_codes:
        result[BOND_CODE_KEY] = np.asarray(bond_codes, dtype=np.uint8).reshape(
            (-1, len(chain) - 1)
        )
    return result


# Optional per-sample configuration record (pairstat observable pipeline).
# Code k of a sample is the index of the unit vector chain[k+1] - chain[k] in
# BOND_VECTORS; this is the same encoding as isaw_pair_stats.encode_bonds, and
# coordinates are recovered (bead 0 at the origin) by a cumulative sum.
BOND_CODE_KEY = "bond_code_samples"
BOND_VECTORS = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
_BOND_INDEX = {vector: index for index, vector in enumerate(BOND_VECTORS)}
BOND_CODE_DEFINITION = (
    "uint8 code k = index of chain[k+1]-chain[k] in "
    "((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)); "
    "identical to isaw_pair_stats.encode_bonds"
)
SAMPLE_TABLE_SCHEMA = "umbrella_sample_table_v1"


def encode_bond_codes(chain: Sequence[Vec]) -> np.ndarray:
    """N-1 uint8 bond codes of one lattice chain (raises on a non-unit bond)."""
    codes = np.empty(len(chain) - 1, dtype=np.uint8)
    for k in range(len(chain) - 1):
        a, b = chain[k], chain[k + 1]
        step = (int(b[0]) - int(a[0]), int(b[1]) - int(a[1]), int(b[2]) - int(a[2]))
        index = _BOND_INDEX.get(step)
        if index is None:
            raise RuntimeError(f"bond {k} is not a unit lattice vector: {step}")
        codes[k] = index
    return codes


SAMPLE_KEYS = (
    "contact_samples",
    "rg_samples",
    "bend_samples",
    "coordination_histogram_samples",
    "sample_steps",
    "sample_windows",
    "sample_walkers",
)


def empty_sample_store(with_bond_codes: bool = False) -> Dict[str, List[np.ndarray]]:
    keys = SAMPLE_KEYS + ((BOND_CODE_KEY,) if with_bond_codes else ())
    return {key: [] for key in keys}


def append_samples(
    store: Dict[str, List[np.ndarray]], result: Dict[str, Any]
) -> None:
    """Append one block's samples, all keys together or none of them.

    Row ``i`` of ``contact_samples`` is only meaningful alongside row ``i`` of
    ``sample_windows``, ``sample_walkers`` and ``sample_steps``: the window
    label is what WHAM uses to assign the sample its bias, so a one-row slip
    between these arrays would silently reweight samples under the wrong
    umbrella.  Appending per key under a per-key emptiness test made that
    slip representable; appending the block as a unit does not.
    """
    block: Dict[str, np.ndarray] = {}
    for key in store:
        values = np.asarray(result[key])
        if key == "coordination_histogram_samples":
            values = values.astype(COORDINATION_DTYPE, copy=False).reshape((-1, 7))
        elif key == BOND_CODE_KEY:
            values = values.astype(np.uint8, copy=False)
        block[key] = values
    rows = {key: values.shape[0] for key, values in block.items()}
    if len(set(rows.values())) != 1:
        raise RuntimeError(
            f"sample arrays from one block disagree on length: {rows}. "
            "Storing them would misalign every sample from its window, "
            "walker and step labels."
        )
    if next(iter(rows.values())) == 0:
        return
    for key in store:
        store[key].append(block[key])


def concatenate_samples(store: Dict[str, List[np.ndarray]]) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    integer_keys = {
        "contact_samples", "bend_samples", "sample_steps",
        "sample_windows", "sample_walkers",
    }
    for key in store:
        chunks = store[key]
        if chunks:
            out[key] = np.concatenate(chunks, axis=0)
        elif key == "coordination_histogram_samples":
            out[key] = np.empty((0, 7), dtype=COORDINATION_DTYPE)
        elif key == BOND_CODE_KEY:
            out[key] = np.empty((0, 0), dtype=np.uint8)
        elif key in integer_keys:
            out[key] = np.array([], dtype=np.int64)
        else:
            out[key] = np.array([], dtype=np.float64)
    sizes = {key: values.shape[0] for key, values in out.items()}
    if len(set(sizes.values())) != 1:
        raise RuntimeError(f"sample arrays have inconsistent lengths: {sizes}")
    return out


def compact_sample_store(
    store: Dict[str, List[np.ndarray]]
) -> Dict[str, np.ndarray]:
    """Collapse each key's chunk list into one array in place, and return it.

    At the default settings a block contributes ``exchange_every //
    sample_every`` rows per walker - two - so a 20-million-step run ends
    holding several hundred thousand tiny arrays per key, whose per-object
    overhead measures several times the sample data itself.  Compacting at
    every checkpoint bounds that.

    Row order is preserved and every key is rebuilt from the same
    :func:`concatenate_samples` result, which has already checked that all
    seven arrays have equal length, so compaction cannot move a sample away
    from its own window, walker and step labels.
    """
    packed = concatenate_samples(store)
    for key in list(store):
        store[key] = [packed[key]] if packed[key].shape[0] else []
    return packed


def _rng_states_to_arrays(
    states: Sequence[Tuple[Any, ...]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    versions: List[int] = []
    keys: List[np.ndarray] = []
    gaussian: List[float] = []
    for state in states:
        versions.append(int(state[0]))
        key = np.asarray(state[1], dtype=np.uint32)
        if key.ndim != 1:
            raise ValueError("random state key must be one-dimensional")
        keys.append(key)
        gaussian.append(float("nan") if state[2] is None else float(state[2]))
    if len({key.size for key in keys}) != 1:
        raise ValueError("random states have inconsistent key lengths")
    return (
        np.asarray(versions, dtype=np.int64),
        np.stack(keys, axis=0),
        np.asarray(gaussian, dtype=np.float64),
    )


def _rng_states_from_arrays(
    versions: np.ndarray, keys: np.ndarray, gaussian: np.ndarray
) -> List[Tuple[Any, ...]]:
    versions = np.asarray(versions, dtype=np.int64)
    keys = np.asarray(keys, dtype=np.uint32)
    gaussian = np.asarray(gaussian, dtype=np.float64)
    if keys.ndim != 2 or versions.shape != (keys.shape[0],) or gaussian.shape != versions.shape:
        raise ValueError("checkpoint random-state arrays have inconsistent shapes")
    states: List[Tuple[Any, ...]] = []
    for version, key, gauss in zip(versions, keys, gaussian):
        states.append(
            (
                int(version),
                tuple(int(value) for value in key),
                None if math.isnan(float(gauss)) else float(gauss),
            )
        )
    return states


def _atomic_savez(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=path.stem + "_", suffix=".npz", dir=path.parent, delete=False
        ) as handle:
            temporary_path = Path(handle.name)
        np.savez_compressed(temporary_path, **payload)
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def save_checkpoint(
    path: Path,
    *,
    args: argparse.Namespace,
    centers: np.ndarray,
    burn_steps: int,
    states: Sequence[Dict[str, Any]],
    window_by_walker: np.ndarray,
    sample_store: Dict[str, List[np.ndarray]],
    exchange_rng: random.Random,
    exchange_round: int,
    swap_attempts: np.ndarray,
    swap_accepts: np.ndarray,
    round_trip_phase: np.ndarray,
    round_trips: np.ndarray,
    initialization: np.ndarray,
    elapsed_seconds: float,
) -> None:
    # Compacts ``sample_store`` in place as a side effect; see
    # compact_sample_store for why that happens here rather than per block.
    samples = compact_sample_store(sample_store)
    rng_versions, rng_keys, rng_gaussian = _rng_states_to_arrays(
        [state["rng_state"] for state in states]
    )
    exchange_versions, exchange_keys, exchange_gaussian = _rng_states_to_arrays(
        [exchange_rng.getstate()]
    )
    payload: Dict[str, Any] = {
        "checkpoint_version": np.array(CHECKPOINT_VERSION, dtype=np.int64),
        "N": np.array(args.N, dtype=np.int64),
        "m_min": np.array(args.m_min, dtype=np.int64),
        "m_max": np.array(args.m_max, dtype=np.int64),
        "umbrella_k": np.array(args.umbrella_k, dtype=np.float64),
        "window_spacing": np.array(args.window_spacing, dtype=np.int64),
        # Provenance only. load_checkpoint deliberately does not gate on these:
        # the ladder is fully determined by window_centers, which is already
        # compared exactly, and two tail slopes that round to the same ladder
        # describe the same run. Recording them keeps CHECKPOINT_VERSION at 1
        # so existing checkpoints still load.
        "tail_slope": np.array(args.tail_slope, dtype=np.float64),
        "center_extension": np.array(
            center_extension(args.tail_slope, args.umbrella_k), dtype=np.int64
        ),
        "window_centers": np.asarray(centers, dtype=np.int64),
        "base_seed": np.array(args.base_seed, dtype=np.int64),
        "sample_every": np.array(args.sample_every, dtype=np.int64),
        "exchange_every": np.array(args.exchange_every, dtype=np.int64),
        "pull_move_weight": np.array(args.pull_move_weight, dtype=np.float64),
        "burn_steps": np.array(burn_steps, dtype=np.int64),
        "target_steps_per_window": np.array(
            args.steps_per_window, dtype=np.int64
        ),
        "walker_ids": np.asarray(
            [state["walker_id"] for state in states], dtype=np.int64
        ),
        "worker_seeds": np.asarray(
            [state["seed"] for state in states], dtype=np.int64
        ),
        "chains": np.asarray([state["chain"] for state in states], dtype=np.int64),
        "current_contacts": np.asarray(
            [state["contact"] for state in states], dtype=np.int64
        ),
        "steps_done": np.asarray(
            [state["steps_done"] for state in states], dtype=np.int64
        ),
        "accepted_moves": np.asarray(
            [state["accepted_moves"] for state in states], dtype=np.int64
        ),
        "geometrically_valid_moves": np.asarray(
            [state["geometrically_valid_moves"] for state in states],
            dtype=np.int64,
        ),
        "walker_rng_versions": rng_versions,
        "walker_rng_keys": rng_keys,
        "walker_rng_gaussian": rng_gaussian,
        "exchange_rng_versions": exchange_versions,
        "exchange_rng_keys": exchange_keys,
        "exchange_rng_gaussian": exchange_gaussian,
        "window_by_walker": np.asarray(window_by_walker, dtype=np.int64),
        "exchange_round": np.array(exchange_round, dtype=np.int64),
        "swap_attempts": np.asarray(swap_attempts, dtype=np.int64),
        "swap_accepts": np.asarray(swap_accepts, dtype=np.int64),
        "round_trip_phase": np.asarray(round_trip_phase, dtype=np.int8),
        "round_trips": np.asarray(round_trips, dtype=np.int64),
        "initialization": np.asarray(initialization, dtype="U16"),
        "elapsed_seconds": np.array(elapsed_seconds, dtype=np.float64),
    }
    payload.update(samples)
    _atomic_savez(path, payload)


def load_checkpoint(
    path: Path, args: argparse.Namespace, centers: np.ndarray
) -> Dict[str, Any]:
    with np.load(path, allow_pickle=False) as saved:
        if int(saved["checkpoint_version"]) != CHECKPOINT_VERSION:
            raise ValueError(
                f"unsupported checkpoint version {int(saved['checkpoint_version'])}"
            )
        exact_checks = {
            "N": args.N,
            "m_min": args.m_min,
            "m_max": args.m_max,
            "window_spacing": args.window_spacing,
            "base_seed": args.base_seed,
            "sample_every": args.sample_every,
            "exchange_every": args.exchange_every,
        }
        for key, expected in exact_checks.items():
            actual = int(saved[key])
            if actual != int(expected):
                raise ValueError(
                    f"checkpoint {key}={actual} does not match requested {expected}"
                )
        float_checks = {
            "umbrella_k": args.umbrella_k,
            "pull_move_weight": args.pull_move_weight,
        }
        for key, expected in float_checks.items():
            actual = float(saved[key])
            if not math.isclose(actual, float(expected), rel_tol=0.0, abs_tol=1e-15):
                raise ValueError(
                    f"checkpoint {key}={actual} does not match requested {expected}"
                )
        saved_centers = np.asarray(saved["window_centers"], dtype=np.int64)
        if not np.array_equal(saved_centers, centers):
            raise ValueError("checkpoint umbrella centers do not match this run")

        chains = np.asarray(saved["chains"], dtype=np.int64)
        n_walkers = centers.size
        if chains.shape != (n_walkers, args.N, 3):
            raise ValueError("checkpoint chain array has the wrong shape")
        rng_states = _rng_states_from_arrays(
            saved["walker_rng_versions"],
            saved["walker_rng_keys"],
            saved["walker_rng_gaussian"],
        )
        ids = np.asarray(saved["walker_ids"], dtype=np.int64)
        seeds = np.asarray(saved["worker_seeds"], dtype=np.int64)
        contacts = np.asarray(saved["current_contacts"], dtype=np.int64)
        steps_done = np.asarray(saved["steps_done"], dtype=np.int64)
        accepted = np.asarray(saved["accepted_moves"], dtype=np.int64)
        valid = np.asarray(saved["geometrically_valid_moves"], dtype=np.int64)
        if not all(array.shape == (n_walkers,) for array in (
            ids, seeds, contacts, steps_done, accepted, valid
        )):
            raise ValueError("checkpoint walker metadata has the wrong shape")
        if not np.array_equal(ids, np.arange(n_walkers)):
            raise ValueError("checkpoint walker IDs are not canonical")
        if len(set(steps_done.tolist())) != 1:
            raise ValueError("checkpoint walkers are at different step counts")
        if int(steps_done[0]) > args.steps_per_window:
            raise ValueError(
                "checkpoint is beyond requested --steps_per_window; increase the target"
            )

        states: List[Dict[str, Any]] = []
        for i in range(n_walkers):
            chain = [tuple(map(int, site)) for site in chains[i]]
            validate_chain(chain)
            if contact_count(chain, set(chain)) != int(contacts[i]):
                raise ValueError(f"checkpoint contact mismatch for walker {i}")
            states.append(
                {
                    "walker_id": i,
                    "seed": int(seeds[i]),
                    "chain": chain,
                    "contact": int(contacts[i]),
                    "rng_state": rng_states[i],
                    "steps_done": int(steps_done[i]),
                    "accepted_moves": int(accepted[i]),
                    "geometrically_valid_moves": int(valid[i]),
                }
            )

        record_bond_codes = bool(getattr(args, "save_bond_codes", False))
        has_bond_codes = BOND_CODE_KEY in saved.files
        n_saved = int(np.asarray(saved["contact_samples"]).shape[0])
        if record_bond_codes and not has_bond_codes and n_saved > 0:
            raise ValueError(
                "checkpoint holds samples recorded without bond codes; --save_bond_codes "
                "cannot be switched on mid-run (earlier samples would have no "
                "configuration). Resume without --save_bond_codes or start a new run."
            )
        if has_bond_codes and not record_bond_codes:
            raise ValueError(
                "checkpoint holds bond codes; resume with --save_bond_codes so the "
                "per-sample configuration record stays complete"
            )
        sample_store = empty_sample_store(with_bond_codes=record_bond_codes)
        sample_sizes: List[int] = []
        for key in sample_store:
            if key == BOND_CODE_KEY and not has_bond_codes:
                sample_sizes.append(0)
                continue
            values = np.asarray(saved[key]).copy()
            if key == "coordination_histogram_samples":
                values = values.astype(COORDINATION_DTYPE).reshape((-1, 7))
            elif key == "rg_samples":
                values = values.astype(np.float64)
            elif key == BOND_CODE_KEY:
                values = values.astype(np.uint8)
                if values.shape[0] and values.shape[1:] != (args.N - 1,):
                    raise ValueError("checkpoint bond codes have the wrong shape")
            else:
                values = values.astype(np.int64)
            sample_sizes.append(values.shape[0])
            if values.shape[0]:
                sample_store[key].append(values)
        if len(set(sample_sizes)) != 1:
            raise ValueError("checkpoint sample arrays have inconsistent lengths")

        exchange_state = _rng_states_from_arrays(
            saved["exchange_rng_versions"],
            saved["exchange_rng_keys"],
            saved["exchange_rng_gaussian"],
        )[0]
        return {
            "states": states,
            "window_by_walker": np.asarray(
                saved["window_by_walker"], dtype=np.int64
            ).copy(),
            "sample_store": sample_store,
            "exchange_rng_state": exchange_state,
            "exchange_round": int(saved["exchange_round"]),
            "swap_attempts": np.asarray(saved["swap_attempts"], dtype=np.int64).copy(),
            "swap_accepts": np.asarray(saved["swap_accepts"], dtype=np.int64).copy(),
            "round_trip_phase": np.asarray(
                saved["round_trip_phase"], dtype=np.int8
            ).copy(),
            "round_trips": np.asarray(saved["round_trips"], dtype=np.int64).copy(),
            "initialization": np.asarray(saved["initialization"], dtype="U16").copy(),
            "burn_steps": int(saved["burn_steps"]),
            "saved_target_steps": int(saved["target_steps_per_window"]),
            "elapsed_seconds": float(saved["elapsed_seconds"]),
        }


def _observe_window_round_trips(
    window_by_walker: np.ndarray,
    phases: np.ndarray,
    round_trips: np.ndarray,
) -> None:
    high = window_by_walker.size - 1
    if high <= 0:
        return
    for walker, window in enumerate(window_by_walker):
        if phases[walker] == 0 and window == 0:
            phases[walker] = 1
        elif phases[walker] == 1 and window == high:
            phases[walker] = 2
        elif phases[walker] == 2 and window == 0:
            round_trips[walker] += 1
            phases[walker] = 1


def _initial_walkers(
    args: argparse.Namespace, centers: np.ndarray
) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    rod: List[Vec] = [(i, 0, 0) for i in range(args.N)]
    validate_chain(rod)
    compact: Optional[List[Vec]] = None
    if args.init in ("auto", "compact"):
        try:
            compact = compact_seed_chain(args.N)
        except ValueError:
            if args.init == "compact":
                raise

    states: List[Dict[str, Any]] = []
    initialization: List[str] = []
    midpoint = 0.5 * (args.m_min + args.m_max)
    for walker, center in enumerate(centers):
        use_compact = args.init == "compact" or (
            args.init == "auto" and compact is not None and center > midpoint
        )
        chain = list(compact if use_compact else rod)
        occupied = set(chain)
        seed = args.base_seed + walker
        rng = random.Random(seed)
        states.append(
            {
                "walker_id": walker,
                "seed": seed,
                "chain": chain,
                "contact": contact_count(chain, occupied),
                "rng_state": rng.getstate(),
                "steps_done": 0,
                "accepted_moves": 0,
                "geometrically_valid_moves": 0,
            }
        )
        initialization.append("compact" if use_compact else "rod")
    return states, np.asarray(initialization, dtype="U16")


def _attempt_replica_exchanges(
    states: Sequence[Dict[str, Any]],
    window_by_walker: np.ndarray,
    centers: np.ndarray,
    umbrella_k: float,
    parity: int,
    rng: random.Random,
    attempts: np.ndarray,
    accepts: np.ndarray,
) -> None:
    n_windows = centers.size
    walker_at_window = np.empty(n_windows, dtype=np.int64)
    walker_at_window[window_by_walker] = np.arange(n_windows, dtype=np.int64)
    for left in range(parity, n_windows - 1, 2):
        right = left + 1
        left_walker = int(walker_at_window[left])
        right_walker = int(walker_at_window[right])
        left_contact = int(states[left_walker]["contact"])
        right_contact = int(states[right_walker]["contact"])
        # For equal k and adjacent centers this reduces exactly to
        # k*(m0_right-m0_left)*(m_left-m_right).
        log_acceptance = umbrella_k * (
            float(centers[right]) - float(centers[left])
        ) * (left_contact - right_contact)
        attempts[left] += 1
        if log_acceptance >= 0.0 or rng.random() < math.exp(log_acceptance):
            window_by_walker[left_walker] = right
            window_by_walker[right_walker] = left
            accepts[left] += 1


def resolve_process_count(requested: Optional[int], n_windows: int) -> int:
    if requested is not None:
        return min(requested, n_windows)
    allocation = os.environ.get("SLURM_CPUS_PER_TASK")
    if allocation is not None:
        try:
            available = int(allocation)
        except ValueError:
            warnings.warn(
                f"ignoring invalid SLURM_CPUS_PER_TASK={allocation!r}",
                RuntimeWarning,
                stacklevel=2,
            )
        else:
            if available > 0:
                return min(available, n_windows)
    return min(os.cpu_count() or 1, n_windows)


def run_replica_exchange(
    args: argparse.Namespace,
    centers: np.ndarray,
    *,
    progress: bool = True,
) -> Dict[str, Any]:
    """Run or resume all umbrellas and return the complete biased sample set."""
    n_windows = centers.size
    requested_burn_steps = int(round(args.burnin * args.steps_per_window))
    checkpoint_path = (
        Path(args.checkpoint)
        if args.checkpoint
        else (Path(args.resume_checkpoint) if args.resume_checkpoint else None)
    )

    if args.resume_checkpoint:
        loaded = load_checkpoint(Path(args.resume_checkpoint), args, centers)
        states = loaded["states"]
        window_by_walker = loaded["window_by_walker"]
        sample_store = loaded["sample_store"]
        exchange_rng = random.Random()
        exchange_rng.setstate(loaded["exchange_rng_state"])
        exchange_round = loaded["exchange_round"]
        swap_attempts = loaded["swap_attempts"]
        swap_accepts = loaded["swap_accepts"]
        round_trip_phase = loaded["round_trip_phase"]
        round_trips = loaded["round_trips"]
        initialization = loaded["initialization"]
        burn_steps = loaded["burn_steps"]
        previous_elapsed = loaded["elapsed_seconds"]
        if requested_burn_steps != burn_steps:
            print(
                "Resume note: retaining checkpoint burn-in boundary "
                f"{burn_steps} instead of newly requested {requested_burn_steps} steps.",
                flush=True,
            )
        if args.steps_per_window != loaded["saved_target_steps"]:
            verb = (
                "extending"
                if args.steps_per_window > loaded["saved_target_steps"]
                else "reducing"
            )
            print(
                f"Resume note: {verb} target from "
                f"{loaded['saved_target_steps']} to {args.steps_per_window} "
                "steps per window.",
                flush=True,
            )
    else:
        states, initialization = _initial_walkers(args, centers)
        window_by_walker = np.arange(n_windows, dtype=np.int64)
        sample_store = empty_sample_store(
            with_bond_codes=bool(getattr(args, "save_bond_codes", False))
        )
        exchange_rng = random.Random(args.base_seed + 10_000_019)
        exchange_round = 0
        swap_attempts = np.zeros(n_windows - 1, dtype=np.int64)
        swap_accepts = np.zeros(n_windows - 1, dtype=np.int64)
        round_trip_phase = np.zeros(n_windows, dtype=np.int8)
        round_trips = np.zeros(n_windows, dtype=np.int64)
        burn_steps = requested_burn_steps
        previous_elapsed = 0.0
        _observe_window_round_trips(
            window_by_walker, round_trip_phase, round_trips
        )

    if sorted(window_by_walker.tolist()) != list(range(n_windows)):
        raise RuntimeError("window labels are not a permutation")
    current_steps = {int(state["steps_done"]) for state in states}
    if len(current_steps) != 1:
        raise RuntimeError("walkers are not synchronized at an exchange boundary")
    starting_step = current_steps.pop()
    n_processes = resolve_process_count(args.n_processes, n_windows)
    if progress:
        print(
            f"Umbrellas={n_windows} centers={centers.tolist()} k={args.umbrella_k:g} "
            f"processes={n_processes}",
            flush=True,
        )
        if n_processes < n_windows:
            print(
                f"{n_windows} logical windows will time-share {n_processes} processes.",
                flush=True,
            )
        if starting_step:
            print(
                f"Resuming {n_windows} walkers at step {starting_step}; "
                "samples retained="
                f"{sum(int(c.shape[0]) for c in sample_store['contact_samples'])}.",
                flush=True,
            )

    invocation_start = time.time()
    last_checkpoint_time = invocation_start
    progress_stride = max(1, args.steps_per_window // 20)
    last_progress_bucket = starting_step // progress_stride
    stopped_for_time = False
    clean_state_keys = (
        "walker_id", "seed", "chain", "contact", "rng_state", "steps_done",
        "accepted_moves", "geometrically_valid_moves",
    )

    executor: Optional[ProcessPoolExecutor] = None
    try:
        if n_processes > 1 and starting_step < args.steps_per_window:
            executor = ProcessPoolExecutor(max_workers=n_processes)
        while starting_step < args.steps_per_window:
            block_steps = min(
                args.exchange_every, args.steps_per_window - starting_step
            )
            if executor is None:
                results = [
                    advance_walker(
                        states[walker],
                        int(window_by_walker[walker]),
                        float(centers[window_by_walker[walker]]),
                        args.umbrella_k,
                        block_steps,
                        burn_steps,
                        args.sample_every,
                        args.m_min,
                        args.m_max,
                        args.pull_move_weight,
                        bool(getattr(args, "save_bond_codes", False)),
                    )
                    for walker in range(n_windows)
                ]
            else:
                futures = [
                    executor.submit(
                        advance_walker,
                        states[walker],
                        int(window_by_walker[walker]),
                        float(centers[window_by_walker[walker]]),
                        args.umbrella_k,
                        block_steps,
                        burn_steps,
                        args.sample_every,
                        args.m_min,
                        args.m_max,
                        args.pull_move_weight,
                        bool(getattr(args, "save_bond_codes", False)),
                    )
                    for walker in range(n_windows)
                ]
                results = [future.result() for future in futures]
            results.sort(key=lambda result: int(result["walker_id"]))
            for result in results:
                append_samples(sample_store, result)
                walker = int(result["walker_id"])
                states[walker] = {key: result[key] for key in clean_state_keys}

            _attempt_replica_exchanges(
                states,
                window_by_walker,
                centers,
                args.umbrella_k,
                exchange_round % 2,
                exchange_rng,
                swap_attempts,
                swap_accepts,
            )
            exchange_round += 1
            _observe_window_round_trips(
                window_by_walker, round_trip_phase, round_trips
            )
            starting_step += block_steps
            now = time.time()
            elapsed = previous_elapsed + now - invocation_start

            bucket = starting_step // progress_stride
            if progress and (
                bucket > last_progress_bucket or starting_step == args.steps_per_window
            ):
                accepted = sum(int(state["accepted_moves"]) for state in states)
                attempts = n_windows * starting_step
                attempted_pairs = swap_attempts > 0
                minimum_swap = (
                    float(np.min(swap_accepts[attempted_pairs] / swap_attempts[attempted_pairs]))
                    if np.any(attempted_pairs) else float("nan")
                )
                print(
                    f"{100.0 * starting_step / args.steps_per_window:5.1f}% "
                    f"step={starting_step}/{args.steps_per_window} "
                    f"local_acc={accepted / max(attempts, 1):.3f} "
                    f"min_swap={minimum_swap:.3f} "
                    f"round_trips={int(round_trips.sum())} "
                    f"elapsed={elapsed:.1f}s",
                    flush=True,
                )
                last_progress_bucket = bucket

            if (
                checkpoint_path is not None
                and now - last_checkpoint_time >= args.checkpoint_every_seconds
            ):
                save_checkpoint(
                    checkpoint_path,
                    args=args,
                    centers=centers,
                    burn_steps=burn_steps,
                    states=states,
                    window_by_walker=window_by_walker,
                    sample_store=sample_store,
                    exchange_rng=exchange_rng,
                    exchange_round=exchange_round,
                    swap_attempts=swap_attempts,
                    swap_accepts=swap_accepts,
                    round_trip_phase=round_trip_phase,
                    round_trips=round_trips,
                    initialization=initialization,
                    elapsed_seconds=elapsed,
                )
                last_checkpoint_time = now
                if progress:
                    print(f"Checkpoint written: {checkpoint_path}", flush=True)

            invocation_elapsed = now - invocation_start
            if (
                math.isfinite(args.max_wall_seconds)
                and invocation_elapsed
                >= args.max_wall_seconds - args.shutdown_margin_seconds
            ):
                stopped_for_time = True
                break
    finally:
        # The final checkpoint is written here, not after the try block, so it
        # is also written when the loop exits by raising: a worker consistency
        # error, a KeyboardInterrupt, or a SIGTERM turned into an exception.
        # Those are precisely the failures the mandatory checkpoint exists to
        # make recoverable, and writing only on the success path left every
        # sample since the last periodic checkpoint - up to
        # --checkpoint_every_seconds of sampling, or all of it if the failure
        # came first - with nowhere to land.
        #
        # The state saved here is always consistent: a block's results are
        # committed to `states` only after every walker in it has returned, so
        # a walker that raises aborts the whole block before anything is
        # updated, and the walkers stay synchronized at the previous exchange
        # boundary, which is the only thing load_checkpoint accepts.
        elapsed = previous_elapsed + time.time() - invocation_start
        if checkpoint_path is not None:
            try:
                save_checkpoint(
                    checkpoint_path,
                    args=args,
                    centers=centers,
                    burn_steps=burn_steps,
                    states=states,
                    window_by_walker=window_by_walker,
                    sample_store=sample_store,
                    exchange_rng=exchange_rng,
                    exchange_round=exchange_round,
                    swap_attempts=swap_attempts,
                    swap_accepts=swap_accepts,
                    round_trip_phase=round_trip_phase,
                    round_trips=round_trips,
                    initialization=initialization,
                    elapsed_seconds=elapsed,
                )
            except Exception as checkpoint_error:
                # Never let a checkpoint failure replace the exception that is
                # already propagating; report it and let the original surface.
                print(
                    f"WARNING: final checkpoint to {checkpoint_path} failed: "
                    f"{checkpoint_error!r}",
                    flush=True,
                )
        # Shut the pool down only after the checkpoint is safely on disk.  The
        # walker states live in this process, not in the workers, so nothing
        # the checkpoint needs is still pending, and an error raised in
        # shutdown must not be what costs the run its samples.
        if executor is not None:
            try:
                executor.shutdown(wait=True, cancel_futures=True)
            except TypeError:
                # cancel_futures is Python 3.9+.  On 3.8 - which is what RCC
                # Midway2's python/anaconda-2021.05 module provides - the
                # keyword raises TypeError before the pool is touched, so
                # retrying without it is both safe and equivalent apart from
                # waiting on any already-queued block.
                executor.shutdown(wait=True)

    samples = concatenate_samples(sample_store)
    complete = all(
        int(state["steps_done"]) >= args.steps_per_window for state in states
    )
    if stopped_for_time and progress:
        print(
            f"Stopping before the wall-time limit at step {starting_step}; "
            f"resume with --resume_checkpoint {checkpoint_path}.",
            flush=True,
        )
    return {
        "states": states,
        "samples": samples,
        "window_by_walker": window_by_walker,
        "swap_attempts": swap_attempts,
        "swap_accepts": swap_accepts,
        "round_trip_phase": round_trip_phase,
        "round_trips": round_trips,
        "initialization": initialization,
        "exchange_rounds": exchange_round,
        "burn_steps": burn_steps,
        "elapsed_seconds": elapsed,
        "n_processes": n_processes,
        "complete": complete,
    }


def build_window_histograms(
    contacts: np.ndarray,
    sample_windows: np.ndarray,
    n_windows: int,
    m_min: int,
    m_max: int,
) -> np.ndarray:
    contacts = np.asarray(contacts, dtype=np.int64)
    windows = np.asarray(sample_windows, dtype=np.int64)
    if contacts.shape != windows.shape:
        raise ValueError("contacts and sample_windows shapes differ")
    if np.any((contacts < m_min) | (contacts > m_max)):
        raise ValueError("contact sample lies outside the declared range")
    if np.any((windows < 0) | (windows >= n_windows)):
        raise ValueError("sample contains an invalid umbrella index")
    histogram = np.zeros((n_windows, m_max - m_min + 1), dtype=np.int64)
    np.add.at(histogram, (windows, contacts - m_min), 1)
    return histogram


def blocked_wham_contact_stderr(
    contacts: np.ndarray,
    sample_windows: np.ndarray,
    sample_steps: np.ndarray,
    n_windows: int,
    m_min: int,
    m_max: int,
    bias_matrix: np.ndarray,
    n_blocks: int,
    tolerance: float,
    max_iterations: int,
    initial_free_energies: np.ndarray,
) -> Tuple[np.ndarray, int, np.ndarray]:
    """Re-solve WHAM in contiguous time blocks and return batch-mean errors."""
    contacts = np.asarray(contacts, dtype=np.int64)
    windows = np.asarray(sample_windows, dtype=np.int64)
    steps = np.asarray(sample_steps, dtype=np.int64)
    if not (contacts.shape == windows.shape == steps.shape):
        raise ValueError("blocked WHAM sample arrays have inconsistent shapes")
    unique_steps = np.unique(steps)
    block_count = min(n_blocks, unique_steps.size)
    if block_count < 2:
        raise ValueError("blocked WHAM requires at least two sampled time points")
    estimates: List[np.ndarray] = []
    for step_block in np.array_split(unique_steps, block_count):
        mask = (steps >= step_block[0]) & (steps <= step_block[-1])
        histogram = build_window_histograms(
            contacts[mask], windows[mask], n_windows, m_min, m_max
        )
        solved = solve_wham(
            histogram,
            bias_matrix,
            tolerance=tolerance,
            max_iterations=max_iterations,
            initial_free_energies=initial_free_energies,
        )
        estimates.append(solved["probability"])
    block_estimates = np.asarray(estimates, dtype=np.float64)
    stderr = block_estimates.std(axis=0, ddof=1) / math.sqrt(block_count)
    return stderr, block_count, block_estimates


def analyse_samples(
    args: argparse.Namespace,
    centers: np.ndarray,
    simulation: Dict[str, Any],
    *,
    enforce_checks: bool = True,
) -> Dict[str, Any]:
    samples = simulation["samples"]
    contacts = np.asarray(samples["contact_samples"], dtype=np.int64)
    radii = np.asarray(samples["rg_samples"], dtype=np.float64)
    bends = np.asarray(samples["bend_samples"], dtype=np.int64)
    windows = np.asarray(samples["sample_windows"], dtype=np.int64)
    sample_steps = np.asarray(samples["sample_steps"], dtype=np.int64)
    coordination = np.asarray(
        samples["coordination_histogram_samples"], dtype=np.int64
    ).reshape((-1, 7))
    if contacts.size == 0:
        raise RuntimeError("no post-burn-in umbrella samples were recorded")

    contact_values = np.arange(args.m_min, args.m_max + 1, dtype=np.int64)
    bias = harmonic_bias_matrix(centers, contact_values, args.umbrella_k)
    window_histograms = build_window_histograms(
        contacts,
        windows,
        centers.size,
        args.m_min,
        args.m_max,
    )
    wham = solve_wham(
        window_histograms,
        bias,
        tolerance=args.wham_tolerance,
        max_iterations=args.wham_max_iterations,
    )
    empirical_overlap = empirical_adjacent_overlap(window_histograms)
    predicted_overlap, predicted_swap = predicted_adjacent_diagnostics(
        wham["window_probability"], bias
    )
    swap_attempts = np.asarray(simulation["swap_attempts"], dtype=np.int64)
    swap_accepts = np.asarray(simulation["swap_accepts"], dtype=np.int64)
    swap_rate = np.full(swap_attempts.shape, np.nan, dtype=np.float64)
    attempted_pairs = swap_attempts > 0
    swap_rate[attempted_pairs] = (
        swap_accepts[attempted_pairs] / swap_attempts[attempted_pairs]
    )

    pooled_counts = window_histograms.sum(axis=0)
    required = np.ones(contact_values.size, dtype=bool)
    if args.excluded_contact_levels:
        required[
            np.asarray(args.excluded_contact_levels, dtype=np.int64) - args.m_min
        ] = False

    # Solved before the gate rather than after it, because the per-level
    # relative error below is a production diagnostic and not merely an output
    # column.  Nothing else about this call changed.
    blocked_stderr, blocked_count, block_estimates = blocked_wham_contact_stderr(
        contacts,
        windows,
        sample_steps,
        centers.size,
        args.m_min,
        args.m_max,
        bias,
        args.n_blocks,
        args.wham_tolerance,
        args.wham_max_iterations,
        wham["free_energies"],
    )
    probability = wham["probability"]
    blocked_rel_stderr = np.full(probability.shape, np.nan, dtype=np.float64)
    resolvable = probability > 0.0
    blocked_rel_stderr[resolvable] = (
        blocked_stderr[resolvable] / probability[resolvable]
    )

    # The ladder is adequate only if the endpoint umbrella is genuinely pinned
    # at m_max, that is k*(top_center - m_max) >= |d log P0/dm| at m_max.  That
    # is the inequality center_extension is built from, but it was only ever
    # checked against the *assumed* --tail_slope, which is the one input to a
    # run that nothing verifies.  WHAM has now recovered the real slope, so
    # check the same inequality against that.  Getting --tail_slope too small
    # starves precisely the compact tail these umbrellas exist to reach, and it
    # does so quietly: the surviving samples at m_max still pass a pooled count
    # threshold.
    pinning_headroom = args.umbrella_k * (float(centers[-1]) - float(args.m_max))
    log_probability = np.asarray(wham["log_probability"], dtype=np.float64)
    top_window_mode = int(np.argmax(window_histograms[-1])) + args.m_min
    recovered_tail_slope = float("nan")
    failures: List[str] = []
    if args.m_max > args.m_min:
        if not np.isfinite(log_probability[-1]):
            failures.append(
                f"m={args.m_max} carries no weight at all, so the endpoint "
                "umbrella never reached the compact limit and the tail slope "
                "cannot be recovered to size the ladder. Rerun with a "
                "substantially larger --tail_slope "
                f"(it was {args.tail_slope:g}, giving a top center of "
                f"{int(centers[-1])})"
            )
        elif np.isfinite(log_probability[-2]):
            recovered_tail_slope = float(
                log_probability[-2] - log_probability[-1]
            )
            # The slack is k/2, derived rather than chosen.  If the headroom
            # falls short by d, the endpoint window still has
            # p(m_max)/p(m_max-1) = exp(k/2 - d), so while d < k/2 the compact
            # limit stays at least as populated as the level below it and the
            # tail is not starved.  Past that it is.  Without this the gate
            # would hard-fail a run sitting at the boundary, where the docstring
            # itself argues the endpoint is adequately populated, on nothing
            # more than which side of it the statistical slope estimate landed.
            if recovered_tail_slope > pinning_headroom + 0.5 * args.umbrella_k:
                needed = center_extension(
                    max(recovered_tail_slope, 0.0), args.umbrella_k
                )
                failures.append(
                    "the endpoint umbrella is not pinned at m_max: WHAM "
                    f"recovers |d log P0/dm|={recovered_tail_slope:.3f} at "
                    f"m={args.m_max}, more than k/2 above the "
                    f"k*(top_center - m_max)={pinning_headroom:.3f} this ladder "
                    f"provides, so its mode "
                    f"sits at m={top_window_mode}. The assumed "
                    f"--tail_slope={args.tail_slope:g} was too small; "
                    f"{recovered_tail_slope:.3f} or more is required, putting "
                    f"the top center at {args.m_max + needed} or above against "
                    f"this run's {int(centers[-1])}. The ladder is fixed when "
                    "the run starts, so unlike the other failures here this "
                    "one cannot be repaired by extending the checkpoint"
                )

    if args.min_samples_per_level > 0:
        deficient = contact_values[
            required & (pooled_counts < args.min_samples_per_level)
        ]
        if deficient.size:
            failures.append(
                "contact levels below --min_samples_per_level="
                f"{args.min_samples_per_level}: {deficient.tolist()}"
            )
    deficient_overlap = np.flatnonzero(
        empirical_overlap < args.min_adjacent_overlap
    )
    if deficient_overlap.size:
        pairs = [
            (int(centers[i]), int(centers[i + 1]), float(empirical_overlap[i]))
            for i in deficient_overlap
        ]
        failures.append(
            "adjacent empirical overlap below --min_adjacent_overlap="
            f"{args.min_adjacent_overlap:g}: {pairs}"
        )
    if np.any(~attempted_pairs):
        failures.append(
            f"adjacent pairs with no exchange attempts: "
            f"{np.flatnonzero(~attempted_pairs).tolist()}"
        )
    deficient_swap = np.flatnonzero(
        attempted_pairs & (swap_rate < args.min_swap_acceptance)
    )
    if deficient_swap.size:
        pairs = [
            (int(centers[i]), int(centers[i + 1]), float(swap_rate[i]))
            for i in deficient_swap
        ]
        failures.append(
            "adjacent exchange acceptance below --min_swap_acceptance="
            f"{args.min_swap_acceptance:g}: {pairs}"
        )
    if args.max_level_rel_stderr > 0.0:
        gated = required & resolvable
        noisy = np.flatnonzero(
            gated & (blocked_rel_stderr > args.max_level_rel_stderr)
        )
        if noisy.size:
            worst = [
                (int(contact_values[i]), float(blocked_rel_stderr[i]))
                for i in noisy
            ]
            failures.append(
                "contact levels whose blocked-WHAM standard error, relative to "
                "P(m) itself, exceeds --max_level_rel_stderr="
                f"{args.max_level_rel_stderr:g}: {worst}. "
                "--min_samples_per_level cannot see this: a pooled count of "
                "biased samples says nothing about how far a level's unbiased "
                "estimate moves between time blocks"
            )
    round_trips = np.asarray(simulation["round_trips"], dtype=np.int64)
    total_round_trips = int(round_trips.sum())
    min_walker_round_trips = int(round_trips.min()) if round_trips.size else 0
    # Per walker, not summed.  A sum over the whole ladder is satisfied by one
    # walker traversing once while every other walker sits in its starting
    # window, which is the opposite of the mixing this is meant to certify.
    if min_walker_round_trips < args.min_round_trips:
        starved = np.flatnonzero(round_trips < args.min_round_trips).tolist()
        failures.append(
            f"--min_round_trips={args.min_round_trips} is a floor per walker; "
            f"walkers {starved} are below it (fewest {min_walker_round_trips}, "
            f"{total_round_trips} summed over all {round_trips.size} walkers)"
        )
    if failures and enforce_checks:
        joined = "\n  - ".join(failures)
        checkpoint_hint = args.checkpoint or args.resume_checkpoint
        raise RuntimeError(
            "umbrella production diagnostics failed; the athermal output was not "
            f"written:\n  - {joined}\nThe complete samples remain in "
            f"{checkpoint_hint}; extend or re-analyse the run from there rather "
            "than restarting."
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        built = build_distributions(
            contacts,
            radii,
            bends,
            wham["log_sample_weight_by_contact"],
            args.m_min,
            args.rg_bins,
            args.no_joint,
            n_beads=args.N,
            m_cover=args.m_max,
            grid_search_dir=Path(__file__).resolve().parents[1] / "data",
            coordination_histograms=coordination,
        )
    wham_histogram_error = float(
        np.max(np.abs(built["c_prob"] - wham["probability"]))
    )
    if wham_histogram_error > 1e-11:
        raise RuntimeError(
            "sample-weight histogram does not reproduce the WHAM contact "
            f"probability: max error {wham_histogram_error:.3e}"
        )

    weights = np.asarray(built["weights"], dtype=np.float64)
    ess = effective_sample_size(weights)
    window_samples = window_histograms.sum(axis=1)
    per_window_m_mean = (
        window_histograms @ contact_values.astype(np.float64) / window_samples
    )

    walker_ids = np.asarray(samples["sample_walkers"], dtype=np.int64)
    per_walker_sample_count = np.bincount(
        walker_ids, minlength=centers.size
    ).astype(np.int64)
    per_walker_m_mean = np.full(centers.size, np.nan, dtype=np.float64)
    per_walker_rg_mean = np.full(centers.size, np.nan, dtype=np.float64)
    for walker in range(centers.size):
        mask = walker_ids == walker
        if np.any(mask):
            per_walker_m_mean[walker] = float(contacts[mask].mean())
            per_walker_rg_mean[walker] = float(radii[mask].mean())

    return {
        "built": built,
        "weights": weights,
        "wham": wham,
        "bias_matrix": bias,
        "window_histograms": window_histograms,
        "empirical_overlap": empirical_overlap,
        "predicted_overlap": predicted_overlap,
        "predicted_swap_acceptance": predicted_swap,
        "swap_rate": swap_rate,
        "c_blocked_stderr": blocked_stderr,
        "c_blocked_rel_stderr": blocked_rel_stderr,
        "c_block_estimates": block_estimates,
        "blocked_count": blocked_count,
        "importance_ess": ess,
        "per_window_m_mean": per_window_m_mean,
        "per_walker_sample_count": per_walker_sample_count,
        "per_walker_m_mean": per_walker_m_mean,
        "per_walker_rg_mean": per_walker_rg_mean,
        "wham_histogram_error": wham_histogram_error,
        "diagnostic_failures": failures,
        "total_round_trips": total_round_trips,
        "min_walker_round_trips": min_walker_round_trips,
        "recovered_tail_slope": recovered_tail_slope,
        "pinning_headroom": pinning_headroom,
        "top_window_mode": top_window_mode,
    }


def write_output(
    args: argparse.Namespace,
    centers: np.ndarray,
    simulation: Dict[str, Any],
    analysis: Dict[str, Any],
) -> Path:
    samples = simulation["samples"]
    contacts = np.asarray(samples["contact_samples"], dtype=np.int64)
    radii = np.asarray(samples["rg_samples"], dtype=np.float64)
    bends = np.asarray(samples["bend_samples"], dtype=np.int64)
    built = analysis["built"]
    wham = analysis["wham"]
    states = simulation["states"]
    accepted = np.asarray(
        [state["accepted_moves"] for state in states], dtype=np.int64
    )
    geometrically_valid = np.asarray(
        [state["geometrically_valid_moves"] for state in states], dtype=np.int64
    )
    attempted = np.asarray(
        [state["steps_done"] for state in states], dtype=np.int64
    )
    acceptance = accepted / attempted

    if args.output:
        output_path = Path(args.output)
    else:
        output_dir = Path(args.dist_dir)
        output_path = output_dir / (
            f"{Path(__file__).stem}_N{args.N}_windows{centers.size}"
            f"_steps{args.steps_per_window}_seed{args.base_seed}.npz"
        )

    save: Dict[str, Any] = {
        key: value
        for key, value in built.items()
        if key not in {"weights", "marginal_m_error", "marginal_rg_error"}
    }
    save.update(
        N=np.array(args.N, dtype=np.int64),
        n_beads=np.array(args.N, dtype=np.int64),
        n_steps=np.array(args.N - 1, dtype=np.int64),
        T=np.array(1.0, dtype=np.float64),
        eps=np.array(0.0, dtype=np.float64),
        sampler=np.array("replica_exchange_umbrella_wham"),
        athermal_target=np.array(True),
        bias_removed=np.array(True),
        bias_convention=np.array("B_j(m)=0.5*k*(m-m0_j)^2; sampling weight exp(-B_j)"),
        n_workers=np.array(centers.size, dtype=np.int64),
        n_processes=np.array(simulation["n_processes"], dtype=np.int64),
        steps_per_window=np.array(args.steps_per_window, dtype=np.int64),
        steps_per_worker=np.array(args.steps_per_window, dtype=np.int64),
        total_attempted_steps=np.array(int(attempted.sum()), dtype=np.int64),
        base_seed=np.array(args.base_seed, dtype=np.int64),
        worker_seeds=np.asarray(
            [state["seed"] for state in states], dtype=np.int64
        ),
        burnin=np.array(
            simulation["burn_steps"] / args.steps_per_window, dtype=np.float64
        ),
        burn_steps=np.array(simulation["burn_steps"], dtype=np.int64),
        sample_every=np.array(args.sample_every, dtype=np.int64),
        exchange_every=np.array(args.exchange_every, dtype=np.int64),
        n_samples=np.array(contacts.size, dtype=np.int64),
        accepted_moves_per_worker=accepted,
        geometrically_valid_moves_per_worker=geometrically_valid,
        acceptance_ratios_per_worker=acceptance,
        combined_acceptance_ratio=np.array(
            accepted.sum() / attempted.sum(), dtype=np.float64
        ),
        samples_per_worker=analysis["per_walker_sample_count"],
        per_worker_m_mean=analysis["per_walker_m_mean"],
        per_worker_rg_mean=analysis["per_walker_rg_mean"],
        kappa_bend=np.array(0.0, dtype=np.float64),
        bending_enabled=np.array(False),
        bend_definition=np.array(BEND_DEFINITION),
        umbrella_k=np.array(args.umbrella_k, dtype=np.float64),
        umbrella_window_spacing=np.array(args.window_spacing, dtype=np.int64),
        umbrella_tail_slope=np.array(args.tail_slope, dtype=np.float64),
        umbrella_center_extension=np.array(
            center_extension(args.tail_slope, args.umbrella_k), dtype=np.int64
        ),
        umbrella_window_centers=np.asarray(centers, dtype=np.int64),
        umbrella_bias_matrix=analysis["bias_matrix"],
        umbrella_initialization=np.asarray(simulation["initialization"], dtype="U16"),
        umbrella_window_sample_counts=np.asarray(
            wham["samples_per_window"], dtype=np.int64
        ),
        umbrella_window_contact_histograms=analysis["window_histograms"],
        umbrella_per_window_m_mean=analysis["per_window_m_mean"],
        umbrella_empirical_adjacent_overlap=analysis["empirical_overlap"],
        umbrella_wham_predicted_adjacent_overlap=analysis["predicted_overlap"],
        umbrella_swap_attempts=np.asarray(
            simulation["swap_attempts"], dtype=np.int64
        ),
        umbrella_swap_accepts=np.asarray(
            simulation["swap_accepts"], dtype=np.int64
        ),
        umbrella_swap_acceptance=analysis["swap_rate"],
        umbrella_wham_predicted_swap_acceptance=analysis[
            "predicted_swap_acceptance"
        ],
        umbrella_exchange_rounds=np.array(
            simulation["exchange_rounds"], dtype=np.int64
        ),
        umbrella_walker_round_trips=np.asarray(
            simulation["round_trips"], dtype=np.int64
        ),
        umbrella_total_round_trips=np.array(
            analysis["total_round_trips"], dtype=np.int64
        ),
        umbrella_min_walker_round_trips=np.array(
            analysis["min_walker_round_trips"], dtype=np.int64
        ),
        umbrella_recovered_tail_slope=np.array(
            analysis["recovered_tail_slope"], dtype=np.float64
        ),
        umbrella_pinning_headroom=np.array(
            analysis["pinning_headroom"], dtype=np.float64
        ),
        umbrella_top_window_mode=np.array(
            analysis["top_window_mode"], dtype=np.int64
        ),
        umbrella_pull_move_weight=np.array(
            args.pull_move_weight, dtype=np.float64
        ),
        wham_free_energies=np.asarray(
            wham["free_energies"], dtype=np.float64
        ),
        wham_log_sample_weight_by_contact=np.asarray(
            wham["log_sample_weight_by_contact"], dtype=np.float64
        ),
        wham_iterations=np.array(wham["iterations"], dtype=np.int64),
        wham_converged=np.array(wham["converged"]),
        wham_tolerance=np.array(args.wham_tolerance, dtype=np.float64),
        wham_max_delta=np.array(wham["max_delta"], dtype=np.float64),
        wham_window_normalization_error=np.array(
            wham["normalization_error"], dtype=np.float64
        ),
        wham_contact_histogram_error=np.array(
            analysis["wham_histogram_error"], dtype=np.float64
        ),
        importance_effective_sample_size=np.array(
            analysis["importance_ess"], dtype=np.float64
        ),
        importance_effective_fraction=np.array(
            analysis["importance_ess"] / contacts.size, dtype=np.float64
        ),
        n_samples_effective=np.array(
            analysis["importance_ess"], dtype=np.float64
        ),
        c_blocked_stderr=analysis["c_blocked_stderr"],
        c_blocked_rel_stderr=analysis["c_blocked_rel_stderr"],
        c_block_estimates=analysis["c_block_estimates"],
        c_blocked_batch_count=np.array(
            analysis["blocked_count"], dtype=np.int64
        ),
        n_blocks=np.array(args.n_blocks, dtype=np.int64),
        min_samples_per_level=np.array(
            args.min_samples_per_level, dtype=np.int64
        ),
        min_adjacent_overlap=np.array(
            args.min_adjacent_overlap, dtype=np.float64
        ),
        min_swap_acceptance=np.array(
            args.min_swap_acceptance, dtype=np.float64
        ),
        max_level_rel_stderr=np.array(
            args.max_level_rel_stderr, dtype=np.float64
        ),
        min_round_trips=np.array(args.min_round_trips, dtype=np.int64),
        excluded_contact_levels=np.asarray(
            sorted(args.excluded_contact_levels), dtype=np.int64
        ),
        joint_contact_marginal_error=np.array(
            built["marginal_m_error"], dtype=np.float64
        ),
        joint_rg_marginal_error=np.array(
            built["marginal_rg_error"], dtype=np.float64
        ),
        total_wall_seconds=np.array(
            simulation["elapsed_seconds"], dtype=np.float64
        ),
        raw_samples_resampled=np.array(bool(args.save_raw_samples)),
        raw_samples_available=np.array(bool(args.save_raw_samples)),
        raw_samples_warning=np.array(RAW_SAMPLES_WARNING),
        raw_samples_unique_fraction=np.array(float("nan"), dtype=np.float64),
    )
    if args.save_raw_samples:
        resampled_indices = systematic_resample(
            analysis["weights"],
            np.random.default_rng(args.base_seed + 20_000_033),
        )
        save["raw_samples_unique_fraction"] = np.array(
            np.unique(resampled_indices).size / resampled_indices.size,
            dtype=np.float64,
        )
        save["c_samples_resampled"] = contacts[resampled_indices]
        save["rg_samples_resampled"] = radii[resampled_indices]
        save["bend_samples_resampled"] = bends[resampled_indices]
        if args.legacy_sample_aliases:
            save["c_samples"] = save["c_samples_resampled"]
            save["rg_samples"] = save["rg_samples_resampled"]
            save["bend_samples"] = save["bend_samples_resampled"]
    _atomic_savez(output_path, save)
    if bool(getattr(args, "save_bond_codes", False)):
        write_sample_table(args, output_path, simulation, analysis)
    return output_path


def sample_table_path(output_path: Path) -> Path:
    """Sidecar per-sample table written next to the athermal baseline."""
    output_path = Path(output_path)
    return output_path.with_name(output_path.stem + "_samples.npz")


def write_sample_table(
    args: argparse.Namespace,
    output_path: Path,
    simulation: Dict[str, Any],
    analysis: Dict[str, Any],
) -> Path:
    """Write the per-sample table consumed by build_pairstat_baseline.py.

    Every row is one retained (umbrella-biased) sample.  ``importance_weights``
    are the normalized athermal WHAM weights the main output was built from, so
    ``sum_i w_i [m_i = m]`` reproduces ``c_prob``.  The biased samples are named
    ``table_*`` rather than ``*_samples`` so they can never be mistaken for the
    unbiased arrays (see the module docstring).
    """
    import hashlib

    samples = simulation["samples"]
    if BOND_CODE_KEY not in samples:
        raise RuntimeError("--save_bond_codes was set but no bond codes were recorded")
    contacts = np.asarray(samples["contact_samples"], dtype=np.int64)
    codes = np.asarray(samples[BOND_CODE_KEY], dtype=np.uint8)
    if codes.shape != (contacts.size, args.N - 1):
        raise RuntimeError(
            f"bond codes have shape {codes.shape}, expected {(contacts.size, args.N - 1)}"
        )
    weights = np.asarray(analysis["weights"], dtype=np.float64)
    built = analysis["built"]
    check = np.bincount(contacts - args.m_min, weights=weights,
                        minlength=built["c_prob"].size)[:built["c_prob"].size]
    if np.max(np.abs(check - built["c_prob"])) > 1e-11:
        raise RuntimeError("sample-table weights do not reproduce c_prob")
    digest = hashlib.sha256(Path(output_path).read_bytes()).hexdigest()
    table = {
        "schema": np.array(SAMPLE_TABLE_SCHEMA),
        "N": np.array(args.N, dtype=np.int64),
        "m_min": np.array(args.m_min, dtype=np.int64),
        "table_contacts": contacts.astype(np.int32),
        "table_rg_lattice": np.asarray(samples["rg_samples"], dtype=np.float64),
        "table_bends": np.asarray(samples["bend_samples"], dtype=np.int32),
        "table_coordination_histograms": np.asarray(
            samples["coordination_histogram_samples"], dtype=np.uint8
        ),
        "table_windows": np.asarray(samples["sample_windows"], dtype=np.int32),
        "table_walkers": np.asarray(samples["sample_walkers"], dtype=np.int32),
        "table_steps": np.asarray(samples["sample_steps"], dtype=np.int64),
        "table_bond_codes": codes,
        "importance_weights": weights,
        "wham_log_sample_weight_by_contact": np.asarray(
            analysis["wham"]["log_sample_weight_by_contact"], dtype=np.float64
        ),
        "c_edges": np.asarray(built["c_edges"], dtype=np.float64),
        "rg_edges": np.asarray(built["rg_edges"], dtype=np.float64),
        "bond_code_definition": np.array(BOND_CODE_DEFINITION),
        "baseline_output": np.array(Path(output_path).name),
        "baseline_output_sha256": np.array(digest),
        "kappa_bend": np.array(0.0, dtype=np.float64),
    }
    path = sample_table_path(output_path)
    _atomic_savez(path, table)
    print(f"Per-sample table written: {path} ({contacts.size} samples)", flush=True)
    return path


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Estimate the uniform athermal single-chain baseline with "
            "replica-exchange harmonic umbrellas in contact number and WHAM."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--N", type=int, default=44, help="number of beads")
    parser.add_argument(
        "--m_min", type=int, default=0,
        help="lowest contact level; must be zero for a full athermal baseline",
    )
    parser.add_argument(
        "--m_max", type=int, default=None,
        help="geometric contact maximum; known values for N=30,44,60 are automatic",
    )
    parser.add_argument(
        "--umbrella_k", type=float, default=DEFAULT_UMBRELLA_K,
        help="dimensionless harmonic force constant in B=k/2*(m-m0)^2",
    )
    parser.add_argument(
        "--window_spacing", type=int, default=DEFAULT_WINDOW_SPACING,
        help="integer spacing between harmonic centers",
    )
    parser.add_argument(
        "--tail_slope", type=float, default=None,
        help="magnitude of d log P0/dm at m_max, in units of 1/contact. Centers "
             "run to m_max + tail_slope/umbrella_k so the endpoint window is "
             "pinned at m_max instead of sitting |s|/k below its center. There "
             "is no default because this is a property of the chain, not of the "
             "sampler; over-estimating only adds windows, under-estimating "
             "loses the compact tail. Pass 0 to reproduce the old ladder.",
    )
    parser.add_argument(
        "--steps_per_window", type=int, default=20_000_000,
        help="attempted local moves for every logical umbrella walker",
    )
    parser.add_argument(
        "--burnin", type=float, default=0.30,
        help="fraction of steps discarded before production sampling",
    )
    parser.add_argument(
        "--sample_every", type=int, default=500,
        help="record every this many attempted local moves after burn-in",
    )
    parser.add_argument(
        "--exchange_every", type=int, default=1_000,
        help="attempt alternating adjacent replica exchanges at this interval",
    )
    parser.add_argument(
        "--pull_move_weight", type=float, default=0.25,
        help="probability of the Hastings-corrected pull move; remaining weight "
             "is split among pivot, corner-flip, and end moves",
    )
    parser.add_argument(
        "--init", choices=("auto", "rod", "compact"), default="auto",
        help="initial conformation; auto uses rods below and compact seeds above midrange",
    )
    parser.add_argument(
        "--n_processes", type=int, default=None,
        help="worker processes; defaults to SLURM_CPUS_PER_TASK or local CPU count, "
             "capped at the number of windows",
    )
    parser.add_argument("--base_seed", type=int, default=42)
    parser.add_argument("--rg_bins", type=int, default=60)
    parser.add_argument("--no_joint", action="store_true", help="omit P(m,Rg)")
    parser.add_argument("--dist_dir", type=str, default="dists")
    parser.add_argument(
        "--output", type=str, default=None,
        help="exact output NPZ path; otherwise construct a name in --dist_dir",
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None,
        help="restartable umbrella checkpoint NPZ written atomically. Required "
             "for any run that samples, because a failed diagnostic gate aborts "
             "before the baseline is written and this is what preserves the "
             "samples; --resume_checkpoint satisfies the requirement on its "
             "own, and --show_window_design needs neither",
    )
    parser.add_argument(
        "--resume_checkpoint", type=str, default=None,
        help="resume chains, RNG streams, swaps, and samples from this checkpoint",
    )
    parser.add_argument(
        "--checkpoint_every_seconds", type=float, default=1_800.0,
        help="periodic checkpoint interval",
    )
    parser.add_argument(
        "--max_wall_seconds", type=float, default=math.inf,
        help="gracefully checkpoint and stop this invocation before this wall time",
    )
    parser.add_argument(
        "--shutdown_margin_seconds", type=float, default=120.0,
        help="time reserved to write the final checkpoint before max wall time",
    )
    parser.add_argument("--wham_tolerance", type=float, default=1e-12)
    parser.add_argument("--wham_max_iterations", type=int, default=100_000)
    parser.add_argument(
        "--n_blocks", type=int, default=20,
        help="contiguous time blocks that independently re-solve WHAM for errors",
    )
    parser.add_argument(
        "--min_samples_per_level", type=int, default=1_000,
        help="minimum pooled biased samples at each required contact level; zero disables",
    )
    parser.add_argument(
        "--max_level_rel_stderr", type=float, default=0.25,
        help="maximum blocked-WHAM standard error, relative to P(m) itself, at "
             "every required contact level that carries weight. This is the "
             "coverage test --min_samples_per_level cannot perform: a pooled "
             "count of biased samples says nothing about how far a level's "
             "unbiased estimate moves between time blocks. Nonpositive disables",
    )
    parser.add_argument(
        "--min_adjacent_overlap", type=float, default=0.10,
        help="minimum empirical overlap coefficient for every adjacent window pair",
    )
    parser.add_argument(
        "--min_swap_acceptance", type=float, default=0.10,
        help="minimum observed exchange acceptance for every adjacent pair",
    )
    parser.add_argument(
        "--min_round_trips", type=int, default=1,
        help="minimum low-window to high-window to low-window trips required of "
             "EVERY walker. This is a per-walker floor, not a total: summed "
             "over the ladder it would be satisfied by a single walker "
             "traversing while all the others stayed put",
    )
    parser.add_argument(
        "--excluded_contact_levels", type=int, nargs="*", default=[],
        help="independently verified unreachable levels exempted from coverage checks",
    )
    parser.add_argument(
        "--save_raw_samples", dest="save_raw_samples", action="store_true", default=True,
        help="save an athermal systematic importance-resample",
    )
    parser.add_argument(
        "--no_save_raw_samples", dest="save_raw_samples", action="store_false"
    )
    parser.add_argument(
        "--save_bond_codes", dest="save_bond_codes", action="store_true", default=False,
        help=(
            "also record every retained sample as N-1 uint8 bond codes and write a "
            "per-sample table <output stem>_samples.npz (contacts, Rg, bends, "
            "coordination, window/walker/step labels, WHAM weights, bond codes) for "
            "the pairstat observable pipeline (build_pairstat_baseline.py). Opt-in: "
            "the main output is unchanged either way, and a checkpoint written with "
            "or without bond codes must be resumed with the same setting"
        ),
    )
    parser.add_argument(
        "--legacy_sample_aliases", action="store_true",
        help="also expose resampled arrays under deprecated c_samples/rg_samples names",
    )
    parser.add_argument(
        "--show_window_design", action="store_true",
        help="print resolved contact range, centers, and harmonic width, then exit",
    )
    parser.add_argument(
        "--self-test", action="store_true",
        help="run exact-estimator and short end-to-end validation, then exit",
    )
    return parser.parse_args(argv)


def validate_args(args: argparse.Namespace) -> None:
    if args.N < 3:
        raise ValueError("--N must be at least 3")
    coordination_limit = int(np.iinfo(COORDINATION_DTYPE).max)
    if args.N > coordination_limit:
        # Coordination histogram bins count beads, so a bin can reach N.
        raise ValueError(
            f"--N must not exceed {coordination_limit}: coordination histogram "
            f"samples are stored as {np.dtype(COORDINATION_DTYPE).name}"
        )
    if args.m_min != 0:
        raise ValueError("--m_min must be zero for a full athermal baseline")
    verified = geometric_contact_maximum(args.N)
    if verified is not None:
        if args.m_max is not None and args.m_max != verified:
            raise ValueError(
                f"--m_max={args.m_max} conflicts with verified maximum {verified} "
                f"for N={args.N}"
            )
        args.m_max = verified
    elif args.m_max is None:
        raise ValueError(
            "--m_max is required when no independently verified exact maximum is encoded"
        )
    if args.m_max < args.m_min:
        raise ValueError("--m_max must be at least --m_min")
    upper = contact_upper_bound(args.N)
    if args.m_max > upper:
        raise ValueError(
            f"--m_max={args.m_max} exceeds rigorous cubic-lattice upper bound "
            f"{upper} for N={args.N}"
        )
    if not math.isfinite(args.umbrella_k) or args.umbrella_k <= 0.0:
        raise ValueError("--umbrella_k must be finite and positive")
    if args.window_spacing < 1:
        raise ValueError("--window_spacing must be positive")
    if args.tail_slope is None:
        raise ValueError(
            "--tail_slope is required: it is |d log P0/dm| at m_max and sets "
            "how far the harmonic centers must run past m_max, because a "
            "window's mode sits |s|/k below its center. There is no safe "
            "default. Pass --tail_slope 0 only to reproduce the ladder that "
            "stops at the first center at or above m_max, which starves the "
            "compact tail unless log P0 is flat there."
        )
    if not math.isfinite(args.tail_slope) or args.tail_slope < 0.0:
        raise ValueError("--tail_slope must be finite and nonnegative")
    # No cap is applied to the extension. A center is only the vertex of a
    # harmonic bias and may sit arbitrarily far beyond m_max; such windows pin
    # at m_max, keep full overlap with their neighbour, and are absorbed by
    # WHAM. Neither the physical contact range nor any window count is a
    # mathematical restriction, so nothing is validated here.
    if args.steps_per_window < 1:
        raise ValueError("--steps_per_window must be positive")
    if not 0.0 <= args.burnin < 1.0:
        raise ValueError("--burnin must lie in [0,1)")
    if args.sample_every < 1 or args.exchange_every < 1:
        raise ValueError("sample and exchange intervals must be positive")
    burn_steps = int(round(args.burnin * args.steps_per_window))
    if (args.steps_per_window - burn_steps) // args.sample_every < 1:
        raise ValueError("run settings yield zero post-burn-in samples per window")
    if not 0.0 <= args.pull_move_weight <= 1.0:
        raise ValueError("--pull_move_weight must lie in [0,1]")
    if args.n_processes is not None and args.n_processes < 1:
        raise ValueError("--n_processes must be positive")
    if args.rg_bins < 1:
        raise ValueError("--rg_bins must be positive")
    if not args.show_window_design and not (
        args.checkpoint or args.resume_checkpoint
    ):
        # A --show_window_design dry run prints the ladder and exits without
        # collecting a sample, so it has nothing to lose and needs no path.
        raise ValueError(
            "--checkpoint is required. A run that fails a production "
            "diagnostic raises before the baseline is written, so without a "
            "checkpoint every sample collected is lost. Pass --checkpoint PATH, "
            "or --resume_checkpoint PATH to continue and rewrite an existing one."
        )
    if args.checkpoint_every_seconds <= 0.0:
        raise ValueError("--checkpoint_every_seconds must be positive")
    if args.max_wall_seconds <= 0.0:
        raise ValueError("--max_wall_seconds must be positive")
    if args.shutdown_margin_seconds < 0.0:
        raise ValueError("--shutdown_margin_seconds must be nonnegative")
    if math.isfinite(args.max_wall_seconds):
        if args.max_wall_seconds <= args.shutdown_margin_seconds:
            raise ValueError("max wall time must exceed the shutdown margin")
        if not (args.checkpoint or args.resume_checkpoint):
            raise ValueError("finite --max_wall_seconds requires a checkpoint path")
    if not math.isfinite(args.wham_tolerance) or args.wham_tolerance <= 0.0:
        raise ValueError("--wham_tolerance must be finite and positive")
    if args.wham_max_iterations < 1:
        raise ValueError("--wham_max_iterations must be positive")
    if args.n_blocks < 2:
        raise ValueError("--n_blocks must be at least 2")
    if args.min_samples_per_level < 0:
        raise ValueError("--min_samples_per_level must be nonnegative")
    if not math.isfinite(args.max_level_rel_stderr):
        raise ValueError("--max_level_rel_stderr must be finite")
    if not 0.0 <= args.min_adjacent_overlap <= 1.0:
        raise ValueError("--min_adjacent_overlap must lie in [0,1]")
    if not 0.0 <= args.min_swap_acceptance <= 1.0:
        raise ValueError("--min_swap_acceptance must lie in [0,1]")
    if args.min_round_trips < 0:
        raise ValueError("--min_round_trips must be nonnegative")
    excluded = sorted(args.excluded_contact_levels)
    if len(set(excluded)) != len(excluded):
        raise ValueError("--excluded_contact_levels contains duplicates")
    invalid = [level for level in excluded if not args.m_min <= level <= args.m_max]
    if invalid:
        raise ValueError(f"excluded contact levels outside the range: {invalid}")
    if args.legacy_sample_aliases and not args.save_raw_samples:
        raise ValueError("--legacy_sample_aliases requires --save_raw_samples")
    if args.resume_checkpoint and not Path(args.resume_checkpoint).exists():
        raise FileNotFoundError(args.resume_checkpoint)


def print_window_design(
    args: argparse.Namespace, centers: np.ndarray, extension: int = 0
) -> None:
    sigma = 1.0 / math.sqrt(args.umbrella_k)
    adjacent_penalty = 0.5 * args.umbrella_k * args.window_spacing ** 2
    print("=== umbrella design ===", flush=True)
    print(f"N                              : {args.N}", flush=True)
    print(f"physical contact range         : {args.m_min}..{args.m_max}", flush=True)
    print(f"harmonic centers               : {centers.tolist()}", flush=True)
    print(f"number of windows              : {centers.size}", flush=True)
    print(f"dimensionless k                : {args.umbrella_k:g}", flush=True)
    print(f"Gaussian width 1/sqrt(k)       : {sigma:.4f} contacts", flush=True)
    print(
        f"bias at one center spacing     : {adjacent_penalty:.4f}", flush=True
    )
    print(
        f"assumed |dlogP0/dm| at m_max   : {args.tail_slope:g}", flush=True
    )
    print(
        f"required center extension      : {extension} contacts "
        f"(= ceil(|s|/k)); top center must reach "
        f"{args.m_max + extension}",
        flush=True,
    )
    if extension == 0:
        print(
            "WARNING: --tail_slope 0 reproduces the ladder that stops at the "
            "first center at or above m_max. Unless log P0 is flat at m_max, "
            "the endpoint window will sit below m_max and the compact tail "
            "will be starved.",
            flush=True,
        )
    else:
        print(
            f"top center {int(centers[-1])} clears "
            f"{args.m_max + extension} = m_max + ceil(|s|/k), so the endpoint "
            f"window is pinned at m={args.m_max} rather than peaking "
            f"{args.tail_slope / args.umbrella_k:.1f} contacts below its center.",
            flush=True,
        )
    if centers[-1] > args.m_max:
        print(
            f"upper center {int(centers[-1])} lies beyond m_max intentionally; "
            "it concentrates the endpoint window at the compact limit.",
            flush=True,
        )


def _self_test_case(
    *,
    exact_values: np.ndarray,
    exact_contact_probability: np.ndarray,
    exact_radii: np.ndarray,
    tail_slope: float,
    pull_move_weight: float,
    steps_per_window: int,
    base_seed: int,
) -> Dict[str, Any]:
    """Run one short N=6 umbrella simulation and score it against enumeration.

    Factored out so the end-to-end path can be exercised under more than one
    move mixture.  The pull move is the only move in the kernel whose Hastings
    ratio is not identically zero, and it additionally rejects proposals whose
    inverse is absent from the reverse catalog; both are corrections that bias
    P(m) silently if their sign or scope is wrong, and neither is reachable
    while --pull_move_weight is zero.
    """
    test_args = parse_args([])
    test_args.N = 6
    test_args.m_min = 0
    test_args.m_max = int(exact_values.max())
    test_args.umbrella_k = DEFAULT_UMBRELLA_K
    test_args.window_spacing = DEFAULT_WINDOW_SPACING
    test_args.steps_per_window = steps_per_window
    test_args.burnin = 0.20
    test_args.sample_every = 10
    test_args.exchange_every = 50
    test_args.pull_move_weight = pull_move_weight
    test_args.init = "rod"
    test_args.n_processes = 1
    test_args.base_seed = base_seed
    test_args.rg_bins = 24
    test_args.no_joint = False
    test_args.max_wall_seconds = math.inf
    test_args.n_blocks = 8
    test_args.min_samples_per_level = 0
    test_args.min_adjacent_overlap = 0.0
    test_args.min_swap_acceptance = 0.0
    test_args.min_round_trips = 0
    test_args.max_level_rel_stderr = 0.0
    test_args.tail_slope = tail_slope

    scratch = tempfile.TemporaryDirectory()
    try:
        test_args.checkpoint = str(Path(scratch.name) / "self_test_checkpoint.npz")
        test_args.resume_checkpoint = None
        validate_args(test_args)
        centers = make_window_centers(
            test_args.m_min,
            test_args.m_max,
            test_args.window_spacing,
            center_extension(test_args.tail_slope, test_args.umbrella_k),
        )
        simulation = run_replica_exchange(test_args, centers, progress=False)
        analysis = analyse_samples(
            test_args, centers, simulation, enforce_checks=False
        )
        checkpoint_reloads = bool(
            Path(test_args.checkpoint).exists()
            and load_checkpoint(Path(test_args.checkpoint), test_args, centers)[
                "states"
            ]
        )
    finally:
        scratch.cleanup()

    estimated = analysis["built"]["c_prob"]
    exact_full = np.zeros(test_args.m_max + 1, dtype=np.float64)
    exact_full[exact_values] = exact_contact_probability
    estimated_mean_rg = float(
        np.dot(analysis["weights"], simulation["samples"]["rg_samples"])
    )
    exact_mean_rg = float(exact_radii.mean())
    pinning_failed = any(
        "not pinned at m_max" in failure or "carries no weight at all" in failure
        for failure in analysis["diagnostic_failures"]
    )
    return {
        "args": test_args,
        "centers": centers,
        "simulation": simulation,
        "analysis": analysis,
        "estimated": estimated,
        "exact_full": exact_full,
        "total_variation": 0.5 * float(np.abs(estimated - exact_full).sum()),
        "relative_rg_error": abs(estimated_mean_rg - exact_mean_rg) / exact_mean_rg,
        "checkpoint_reloads": checkpoint_reloads,
        "pinning_failed": pinning_failed,
    }


def run_self_test() -> int:
    print(
        "Self-test: WHAM algebra and two short exact N=6 umbrella simulations, "
        "one of them with pull moves and an extended ladder"
    )
    checks: Dict[str, bool] = {}

    contact_values = np.arange(3, dtype=np.int64)
    centers = make_window_centers(0, 2, DEFAULT_WINDOW_SPACING)
    bias = harmonic_bias_matrix(centers, contact_values, DEFAULT_UMBRELLA_K)
    exact_probability = np.asarray([0.68, 0.24, 0.08], dtype=np.float64)
    partition = np.sum(exact_probability[None, :] * np.exp(-bias), axis=1)
    exact_window_probability = (
        exact_probability[None, :] * np.exp(-bias) / partition[:, None]
    )
    synthetic_histograms = 100_000.0 * exact_window_probability
    synthetic = solve_wham(
        synthetic_histograms, bias, tolerance=1e-14, max_iterations=100_000
    )
    synthetic_error = float(
        np.max(np.abs(synthetic["probability"] - exact_probability))
    )
    checks["WHAM exactly removes known harmonic biases"] = synthetic_error < 1e-11

    x, y = 1, 2
    full_swap = bias[0, x] + bias[1, y] - bias[0, y] - bias[1, x]
    simple_swap = DEFAULT_UMBRELLA_K * (centers[1] - centers[0]) * (x - y)
    checks["replica-exchange exponent has the correct sign"] = bool(
        abs(float(full_swap - simple_swap)) < 1e-14 and simple_swap < 0.0
    )

    # Zero extension must reproduce the ladders this script shipped with, so
    # the tail fix cannot silently perturb the geometry it is not meant to
    # touch.  m_max = 2, 11, 30, 50 and 74 are N = 6, 15, 30, 44 and 60.
    historical_ladders = {
        (0, 2, 3): [0, 3],
        (0, 11, 3): [0, 3, 6, 9, 12],
        (0, 30, 3): list(range(0, 31, 3)),
        (0, 50, 3): list(range(0, 52, 3)),
        (0, 74, 3): list(range(0, 76, 3)),
    }
    checks["zero extension reproduces the original ladders"] = all(
        make_window_centers(low, high, step, 0).tolist() == expected
        for (low, high, step), expected in historical_ladders.items()
    )
    checks["center extension is ceil(|s|/k)"] = bool(
        center_extension(0.0, 0.30) == 0
        and center_extension(1.5, 0.50) == 3
        and center_extension(4.0, 0.50) == 8
        and center_extension(1.25, 0.25) == 5
        and center_extension(4.0, 0.30) == 14
    )

    # Exact statement of the defect and its repair, with no sampling: a
    # synthetic concave log-density whose slope reaches -4 at m_max = 40.
    tail_levels = np.arange(41, dtype=np.float64)
    tail_log_p0 = -0.05 * tail_levels ** 2  # s(m) = -0.1 m, so s(40) = -4
    tail_slope = 4.0

    def top_window_distribution(extension_value: int) -> np.ndarray:
        ladder = make_window_centers(
            0, 40, DEFAULT_WINDOW_SPACING, extension_value
        )
        biased = tail_log_p0 - 0.5 * DEFAULT_UMBRELLA_K * (
            tail_levels - float(ladder[-1])
        ) ** 2
        return np.exp(biased - float(logsumexp(biased)))

    starved = top_window_distribution(0)
    repaired = top_window_distribution(
        center_extension(tail_slope, DEFAULT_UMBRELLA_K)
    )
    checks["the unextended ladder starves the compact endpoint"] = bool(
        int(np.argmax(starved)) < 40 and starved[40] < 1e-4
    )
    checks["the extended ladder pins the top window at m_max"] = bool(
        int(np.argmax(repaired)) == 40
    )

    def refuses(mutate) -> bool:
        probe = parse_args([])
        probe.N = 6
        probe.m_max = 2
        probe.tail_slope = 0.0
        probe.checkpoint = "/tmp/umbrella_probe.npz"
        mutate(probe)
        try:
            validate_args(probe)
        except ValueError:
            return True
        return False

    def _drop_tail_slope(probe: argparse.Namespace) -> None:
        probe.tail_slope = None

    def _drop_checkpoint(probe: argparse.Namespace) -> None:
        probe.checkpoint = None
        probe.resume_checkpoint = None

    def _steep_tail(probe: argparse.Namespace) -> None:
        # |s|/k = 167 contacts past m_max = 2. Legal: a center is only the
        # vertex of a harmonic bias and carries no range restriction, and no
        # window-count cap is imposed either.
        probe.tail_slope = 50.0

    def _design_only(probe: argparse.Namespace) -> None:
        probe.checkpoint = None
        probe.resume_checkpoint = None
        probe.show_window_design = True

    checks["a missing --tail_slope is refused"] = refuses(_drop_tail_slope)
    checks["a missing --checkpoint is refused"] = refuses(_drop_checkpoint)
    checks["a supplied --tail_slope and --checkpoint validate"] = not refuses(
        lambda probe: None
    )
    checks["an extension far past m_max is allowed"] = not refuses(_steep_tail)
    checks["--show_window_design needs no checkpoint"] = not refuses(_design_only)
    # Compared in decimal, and only here in the test - center_extension itself
    # stays plain binary ceil.  The property under test is the exact statement
    # k*ext >= |s|, and evaluating that in binary tests the rounding of the
    # comparison rather than the extension: fl(0.3)*3 lands one ulp below
    # fl(0.9), so the pair (0.9, 0.30), at the default k, reads as a violation
    # while ext=3 is in fact exactly right.  The three pairs that expose this
    # are included on purpose, so the list can be extended without the check
    # failing for reasons that have nothing to do with the extension.
    from decimal import Decimal as _Decimal

    checks["the extension never falls below |s|/k"] = all(
        _Decimal(str(umbrella_k)) * center_extension(slope, umbrella_k)
        >= _Decimal(str(slope))
        for slope, umbrella_k in (
            (3.0, 0.30), (3.0000000001, 0.30), (1.0000000005, 1.0),
            (4.0, 0.30), (2.5, 0.30), (0.7, 0.25), (10.0, 1.0), (0.0, 0.30),
            (9.5, 0.30), (2.0, 0.20), (6.0, 0.60), (0.1, 0.30),
            (0.9, 0.30), (0.9, 0.09), (1.8, 0.09),
        )
    )

    exact_values, exact_contact_probability, exact_radii = enumerate_rooted_saws(6)
    exact_kwargs = {
        "exact_values": exact_values,
        "exact_contact_probability": exact_contact_probability,
        "exact_radii": exact_radii,
    }

    # Case 1 keeps the ladder and move mixture this end-to-end check has always
    # used - two windows, no pull moves - so its thresholds still mean what they
    # meant.  tail_slope 0 is deliberate here.
    legacy = _self_test_case(
        tail_slope=0.0, pull_move_weight=0.0,
        steps_per_window=160_000, base_seed=8128, **exact_kwargs
    )
    analysis = legacy["analysis"]
    test_args = legacy["args"]
    estimated = legacy["estimated"]
    exact_full = legacy["exact_full"]
    total_variation = legacy["total_variation"]
    relative_rg_error = legacy["relative_rg_error"]

    checks["the mandatory checkpoint is written and reloads"] = legacy[
        "checkpoint_reloads"
    ]
    checks["short REUS/WHAM run recovers exact P(m)"] = total_variation < 0.035
    checks["short REUS/WHAM run recovers exact mean Rg"] = relative_rg_error < 0.035
    checks["joint distribution preserves both marginals"] = bool(
        analysis["built"]["marginal_m_error"] < 1e-12
        and analysis["built"]["marginal_rg_error"] < 1e-12
    )
    checks["every umbrella contributes equally scheduled samples"] = bool(
        len(set(analysis["wham"]["samples_per_window"].tolist())) == 1
    )

    # Case 2 is the same chain under the production move mixture and a real
    # extension, so the Hastings-corrected pull move and the extended ladder are
    # both scored against exact enumeration rather than only against each other.
    # |d log P0/dm| at m_max = 2 is about 1.28 for N=6, so tail_slope 1.3 is the
    # smallest honest value; it puts the top center at 9.
    pulled = _self_test_case(
        tail_slope=1.3, pull_move_weight=0.25,
        steps_per_window=160_000, base_seed=2718, **exact_kwargs
    )
    checks["REUS/WHAM with Hastings-corrected pull moves recovers exact P(m)"] = (
        pulled["total_variation"] < 0.035
    )
    checks["REUS/WHAM with pull moves recovers exact mean Rg"] = (
        pulled["relative_rg_error"] < 0.035
    )

    # The posterior pinning diagnostic must fire on the ladder that is starved
    # and stay quiet on the one that is not; a check that only ever passes would
    # not distinguish the two.
    checks["the pinning diagnostic accepts an adequately extended ladder"] = (
        not pulled["pinning_failed"]
    )
    checks["the pinning diagnostic rejects the unextended ladder"] = legacy[
        "pinning_failed"
    ]
    # A floor on the SUM accepts a ladder where one walker did all of the
    # traversing and the rest never left home; a floor per walker must not.
    # Re-score the finished legacy samples against a round-trip vector with
    # exactly that shape - the total is enormous, the weakest walker is zero.
    probe_simulation = dict(legacy["simulation"])
    probe_simulation["round_trips"] = np.array(
        [0] + [10_000] * (len(legacy["centers"]) - 1), dtype=np.int64
    )
    probe_args = legacy["args"]
    probe_args.min_round_trips = 1
    probe_failures = analyse_samples(
        probe_args, legacy["centers"], probe_simulation, enforce_checks=False
    )["diagnostic_failures"]
    probe_args.min_round_trips = 0
    checks["a round-trip floor per walker rejects one walker doing it all"] = any(
        "floor per walker" in failure for failure in probe_failures
    )

    print(f"  synthetic WHAM max error : {synthetic_error:.3e}")
    print(f"  exact P(m)               : {exact_full.tolist()}")
    print(f"  estimated P(m)           : {estimated.tolist()}")
    print(f"  contact TVD              : {total_variation:.6g}")
    print(f"  mean Rg relative error   : {relative_rg_error:.6g}")
    print(f"  empirical overlaps       : {analysis['empirical_overlap'].tolist()}")
    print(f"  exchange acceptance      : {analysis['swap_rate'].tolist()}")
    print(
        "  with pull moves + extension: centers "
        f"{pulled['centers'].tolist()}, TVD {pulled['total_variation']:.6g}, "
        f"mean Rg rel err {pulled['relative_rg_error']:.6g}"
    )
    print(
        "  recovered |dlogP0/dm| at m_max: "
        f"{pulled['analysis']['recovered_tail_slope']:.4f} against "
        f"{pulled['analysis']['pinning_headroom']:.4f} headroom (extended) / "
        f"{analysis['pinning_headroom']:.4f} (unextended)"
    )
    for description, passed in checks.items():
        print(f"  {'PASS' if passed else 'FAIL'}: {description}")
    if all(checks.values()):
        print("SELF-TEST PASSED")
        return 0
    print("SELF-TEST FAILED")
    return 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()
    validate_args(args)
    extension = center_extension(args.tail_slope, args.umbrella_k)
    centers = make_window_centers(
        args.m_min, args.m_max, args.window_spacing, extension
    )
    print_window_design(args, centers, extension)
    if args.show_window_design:
        return 0

    expected_per_window = (
        args.steps_per_window - int(round(args.burnin * args.steps_per_window))
    ) // args.sample_every
    print(
        f"Expected production samples: {expected_per_window} per window, "
        f"{expected_per_window * centers.size} total.",
        flush=True,
    )
    simulation = run_replica_exchange(args, centers)
    if not simulation["complete"]:
        print("Run segment checkpointed successfully; no partial baseline was written.")
        return 0
    analysis = analyse_samples(args, centers, simulation)
    output_path = write_output(args, centers, simulation, analysis)

    built = analysis["built"]
    pooled_counts = analysis["window_histograms"].sum(axis=0)
    print("\n=== unbiased athermal result ===", flush=True)
    print(f"P(m) sum                         : {built['c_prob'].sum():.12g}", flush=True)
    print(f"P(Rg) sum                        : {built['rg_prob'].sum():.12g}", flush=True)
    if not args.no_joint:
        print(f"joint sum                        : {built['crg_prob'].sum():.12g}", flush=True)
        print(
            f"joint -> P(m) max error          : {built['marginal_m_error']:.3e}",
            flush=True,
        )
        print(
            f"joint -> P(Rg) max error         : {built['marginal_rg_error']:.3e}",
            flush=True,
        )
    print(
        f"WHAM iterations / final delta    : {analysis['wham']['iterations']} / "
        f"{analysis['wham']['max_delta']:.3e}",
        flush=True,
    )
    print(
        f"importance ESS                   : {analysis['importance_ess']:.1f}/"
        f"{simulation['samples']['contact_samples'].size}",
        flush=True,
    )
    print(
        f"pooled visits per contact level  : {int(pooled_counts.min())}.."
        f"{int(pooled_counts.max())}",
        flush=True,
    )
    print(
        f"empirical adjacent overlap       : "
        f"{float(analysis['empirical_overlap'].min()):.3f}.."
        f"{float(analysis['empirical_overlap'].max()):.3f}",
        flush=True,
    )
    print(
        f"observed adjacent swap acceptance: "
        f"{float(np.nanmin(analysis['swap_rate'])):.3f}.."
        f"{float(np.nanmax(analysis['swap_rate'])):.3f}",
        flush=True,
    )
    print(
        f"walker low-high-low round trips  : {analysis['total_round_trips']} "
        f"total, fewest {analysis['min_walker_round_trips']} for any walker",
        flush=True,
    )
    print(
        f"worst relative blocked stderr    : "
        f"{float(np.nanmax(analysis['c_blocked_rel_stderr'])):.3f}",
        flush=True,
    )
    print(
        f"recovered |dlogP0/dm| at m_max   : "
        f"{analysis['recovered_tail_slope']:.3f} against "
        f"{analysis['pinning_headroom']:.3f} of pinning headroom "
        f"(--tail_slope was {args.tail_slope:g})",
        flush=True,
    )
    print(f"total wall time                  : {simulation['elapsed_seconds']:.1f}s", flush=True)
    print(f"DIST_FILE = {output_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
