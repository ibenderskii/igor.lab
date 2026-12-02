#!/usr/bin/env python3
"""Checkpoint / resume / warm-start IO for the multichain REMD sampler (equilibration v2).

Why no RNG state is stored
--------------------------
Every random number of a run is drawn from a ``random.Random`` created fresh for
one (base_seed, cycle, lane) -- lane sweeps -- or (base_seed, cycle, 1000 + pair)
-- swaps -- (``remd_multichain._lane_seed``).  No generator outlives its cycle,
so the complete sampler state at a cycle boundary is: the lane states and their
caches, the move counters, the walker maps and swap counters, the recorded
trajectories and post-burn-in accumulators, and the next cycle index.  That is
exactly what a checkpoint holds, and replaying from it is bit-identical.

Files
-----
* ``<prefix>_checkpoint.npz`` -- the full run state (see
  ``remd_multichain._checkpoint_items``); written every ``--checkpoint-every``
  cycles, at a ``--max-wall-hours`` / ``--stop-at-cycle`` stop, and at
  completion.
* ``<prefix>_final_state.npz`` -- the lane states only (coordinates and caches,
  temperatures, walker maps, cycles done); always written LAST on completion,
  so it doubles as the completion marker.  ``--init-from`` accepts either file.

Both are plain ``.npz`` archives (no pickled objects; strings are numpy unicode
arrays) written by :func:`write_npz_atomic`: arrays are streamed one at a time
into a temporary file in the target directory, flushed, fsync'ed and renamed
over the target with ``os.replace`` (atomic on POSIX and Windows), so a kill
mid-write leaves the previous file intact.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import zipfile
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np

CHECKPOINT_FORMAT_VERSION = 1
FINAL_STATE_FORMAT_VERSION = 1
CHECKPOINT_KIND = "multichain_checkpoint"
FINAL_STATE_KIND = "multichain_final_state"
TMP_SUFFIX = ".tmp_write"

# Code whose behaviour enters the sampled trajectory or the recorded per-cycle
# observables (post-processing modules -- diagnostics, output writers -- are
# excluded: they only run at the end and may be fixed between jobs).
SAMPLER_FILES = (
    "remd_multichain.py", "multichain_state.py", "multichain_moves.py",
    "multichain_kernels.py", "multichain_contacts.py", "multichain_observables.py",
    "isaw_kernels.py", "remd_uniform_chain_2_new.py", "lattice_bending.py",
    "isaw_contact_observables.py",
)


class CheckpointError(ValueError):
    """A checkpoint cannot be used for the requested run."""


def code_hash(root: Optional[str] = None) -> str:
    """sha256 of the sampler source files with CR removed (line-ending neutral)."""
    root = root or os.path.dirname(os.path.abspath(__file__))
    h = hashlib.sha256()
    for name in SAMPLER_FILES:
        path = os.path.join(root, name)
        h.update(name.encode())
        if os.path.isfile(path):
            with open(path, "rb") as fh:
                h.update(fh.read().replace(b"\r", b""))
        else:
            h.update(b"<missing>")
    return h.hexdigest()


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(config: dict) -> str:
    return json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(config: dict) -> str:
    """sha256 of the canonical JSON of the sampling-relevant run configuration."""
    return hashlib.sha256(canonical_json(config).encode()).hexdigest()


def config_differences(stored: dict, current: dict) -> List[str]:
    """Human-readable list of keys whose values differ (or exist on one side only)."""
    out = []
    for key in sorted(set(stored) | set(current)):
        a, b = stored.get(key, "<absent>"), current.get(key, "<absent>")
        if a != b:
            out.append(f"{key}: checkpoint {a!r} != current {b!r}")
    return out


def string_array(value: str) -> np.ndarray:
    return np.array(str(value))


def remove_stale_temporaries(target: str) -> List[str]:
    """Delete leftover temporaries of an interrupted write of ``target``."""
    d = os.path.dirname(os.path.abspath(target)) or "."
    base = os.path.basename(target)
    removed = []
    for name in os.listdir(d):
        if name.startswith(base + ".") and name.endswith(TMP_SUFFIX):
            try:
                os.remove(os.path.join(d, name))
                removed.append(name)
            except OSError:
                pass
    return removed


def write_npz_atomic(path: str, items: Iterable[Tuple[str, object]]) -> str:
    """Stream ``(name, array)`` items into ``path`` (an uncompressed .npz) atomically.

    Each item may be an array or a zero-argument callable returning one, so very
    large states are materialized one array at a time.  The archive is readable
    by ``np.load``; nothing is pickled.
    """
    path = os.path.abspath(path)
    d = os.path.dirname(path)
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=os.path.basename(path) + ".", suffix=TMP_SUFFIX, dir=d)
    try:
        with os.fdopen(fd, "wb") as fh:
            with zipfile.ZipFile(fh, mode="w", compression=zipfile.ZIP_STORED,
                                 allowZip64=True) as zf:
                seen = set()
                for name, value in items:
                    if name in seen:
                        raise ValueError(f"duplicate checkpoint item {name!r}")
                    seen.add(name)
                    arr = np.asanyarray(value() if callable(value) else value)
                    if arr.dtype.hasobject:
                        raise TypeError(f"checkpoint item {name!r} has object dtype")
                    with zf.open(name + ".npy", mode="w", force_zip64=True) as member:
                        np.lib.format.write_array(member, arr, allow_pickle=False)
            fh.flush()
            os.fsync(fh.fileno())
        # mkstemp creates the file owner-only (0600); give it the usual umask-based
        # mode so group-shared run directories stay readable, like the other outputs.
        mask = os.umask(0)
        os.umask(mask)
        os.chmod(tmp, 0o666 & ~mask)
        os.replace(tmp, path)
        tmp = None
    finally:
        if tmp is not None and os.path.exists(tmp):
            os.remove(tmp)
    return path


def load_npz(path: str) -> Dict[str, np.ndarray]:
    """Every array of an npz, copied into memory (the file is closed on return)."""
    with np.load(path, allow_pickle=False) as z:
        return {k: np.array(z[k]) for k in z.files}


def read_npz_key(path: str, key: str) -> np.ndarray:
    """One array of an npz (only that member is read; the file is closed on return)."""
    with np.load(path, allow_pickle=False) as z:
        return np.array(z[key])


def _scalar(data: dict, key: str, kind=int):
    if key not in data:
        raise CheckpointError(f"missing key {key!r}")
    return kind(data[key][()])


def lane_key(lane: int, name: str) -> str:
    return f"lane{int(lane):03d}_{name}"


def read_lane_states(path: str, M: int, N: int, L: int):
    """(temperatures, [coords (M, N, 3) per saved lane]) from a checkpoint or final state.

    Raises :class:`CheckpointError` when the file is of another kind or system size.
    """
    data = load_npz(path)
    kind = str(data.get("kind", np.array(""))[()])
    if kind not in (CHECKPOINT_KIND, FINAL_STATE_KIND):
        raise CheckpointError(f"{path}: not a multichain checkpoint or final state "
                              f"(kind {kind!r})")
    size = (_scalar(data, "M"), _scalar(data, "N"), _scalar(data, "L"))
    if size != (int(M), int(N), int(L)):
        raise CheckpointError(f"{path}: system M,N,L = {size} != requested {(M, N, L)}")
    Ts = np.asarray(data["temperatures"], dtype=float)
    coords = [np.asarray(data[lane_key(k, "coords")], dtype=np.int64) for k in range(Ts.size)]
    return Ts, coords


def nearest_lane_map(saved_Ts, new_Ts) -> List[int]:
    """For every new temperature, the saved lane with the nearest temperature
    (ties to the lower index; several new lanes may share one saved lane)."""
    saved = np.asarray(saved_Ts, dtype=float)
    return [int(np.argmin(np.abs(saved - float(T)))) for T in new_Ts]
