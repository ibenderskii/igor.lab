#!/usr/bin/env python3
"""
Multi-chain Monte Carlo moves (Stage 2).

Implements the minimum move set for the aggregation model, generalizing the
single-chain moves in ``remd_uniform_chain_2_new.py`` to M chains sharing one
periodic cubic box with global excluded volume:

    * ``end``              selected-chain end move
    * ``crankshaft``       selected-chain corner/kink flip
    * ``pivot``            selected-chain tail pivot (proper cubic rotation)
    * ``chain_translation``whole-chain nearest-neighbour translation
    * ``reptation``        whole-chain slithering-snake (grow one end)
    * ``rotation``         whole-chain rigid rotation about one of its own beads

Every proposal preserves linear connectivity (unit bonds in UNWRAPPED
coordinates), self-avoidance, and interchain excluded volume (checked against
the global wrapped occupancy).  A proposal returns the set of moved global bead
IDs and their new positions -- enough to update contacts with the O(moved)
delta algorithm in :mod:`multichain_contacts`.

Moves are model-agnostic (they know nothing about temperature or the contact
bias).  Metropolis acceptance using the reduced potential lives in the sampler
(:mod:`remd_multichain`).  A ``random.Random`` instance is passed in so the
caller controls determinism (no hidden global RNG state).
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Tuple

import numpy as np

import remd_uniform_chain_2_new as _remd  # ROT_MATS (proper cubic rotations)
from lattice_bending import delta_bends as _delta_bends
from multichain_state import (
    NN6, MultiChainState, wrap_coordinate, canonicalize_chain_coordinates,
    assert_bends_match)
from multichain_contacts import delta_contacts, apply_moved_beads, assert_counts_match

Site = Tuple[int, int, int]

# Counter layout shared with the sampler / CSV writer.  The three local moves
# occupy indices 0-2 and ``chain_translation`` index 3; the two large-scale moves
# below are appended AFTER them so ``MultiReplica.local_acceptance_rate``'s
# ``[:3]`` slice keeps meaning pivot/crankshaft/end.
MOVE_TYPES = ("pivot", "crankshaft", "end", "chain_translation",
              "reptation", "rotation")
MOVE_INDEX = {name: i for i, name in enumerate(MOVE_TYPES)}
LOCAL_MOVE_TYPES = ("pivot", "crankshaft", "end")
MOVE_COUNTER_COLS = ("proposed", "geometrically_valid", "state_changing",
                     "metropolis_accepted")
_N_MOVES = len(MOVE_TYPES)
_N_COLS = len(MOVE_COUNTER_COLS)

# Opt-in rigid cluster translation (equilibration v2).  Like the single-chain
# reptation move it is kept OUT of MOVE_TYPES: its counter row (index 6) exists
# only when the move is enabled, so default counter blocks stay (6, 4).
CLUSTER_MOVE_NAME = "cluster_translation"
CLUSTER_MOVE_INDEX = _N_MOVES


def new_move_counters(cluster: bool = False) -> np.ndarray:
    """Zeroed counter block: proposed/valid/state_changing/accepted per move type.

    Shape (6, 4); (7, 4) with ``cluster=True`` (row 6 = cluster translation).
    """
    return np.zeros((_N_MOVES + int(bool(cluster)), _N_COLS), dtype=np.int64)


@dataclass
class MoveProposal:
    """A proposed move and the information needed to score/apply it.

    ``moved`` maps each moved global ID to its NEW unwrapped coordinate;
    ``new_sites`` maps the same IDs to their NEW wrapped lattice site.  When
    ``ok`` is False the move is geometrically invalid (connectivity, self-
    avoidance, or interchain excluded volume) and must be discarded.
    """
    move_type: str
    chain: int
    ok: bool
    state_changing: bool
    moved: Dict[int, Tuple[int, int, int]] = field(default_factory=dict)
    new_sites: Dict[int, Site] = field(default_factory=dict)


_INVALID = None


def _check_validity(
    state: MultiChainState, moved: Dict[int, Tuple[int, int, int]],
) -> Optional[Dict[int, Site]]:
    """Return new wrapped sites if ``moved`` is geometrically valid, else None.

    Valid means: the moved beads' new wrapped sites are mutually distinct AND
    each is either empty or currently occupied by one of the moved beads (its
    own vacated site).  A new site occupied by a STATIONARY bead (same chain or
    another chain) fails excluded volume.
    """
    L = int(state.box_size)
    moved_ids = set(moved)
    new_sites: Dict[int, Site] = {}
    seen: set = set()
    for gid, pos in moved.items():
        s = (int(pos[0]) % L, int(pos[1]) % L, int(pos[2]) % L)
        if s in seen:
            return _INVALID  # two moved beads collide on one site
        seen.add(s)
        new_sites[gid] = s
    for gid, s in new_sites.items():
        owner = state.site_owner.get(s)
        if owner is not None and int(owner) not in moved_ids:
            return _INVALID  # collides with a stationary bead
    return new_sites


# ---------------------------------------------------------------------------
# Individual proposals
# ---------------------------------------------------------------------------

def propose_end(state: MultiChainState, rng: random.Random) -> MoveProposal:
    """Move one end bead of a random chain to a neighbour of its anchor."""
    N = state.chain_length
    c = rng.randrange(state.n_chains)
    end = 0 if rng.random() < 0.5 else N - 1
    anchor = 1 if end == 0 else N - 2
    gid = c * N + end
    anchor_pos = state.coords_unwrapped[c, anchor]
    v = NN6[rng.randrange(6)]
    new_pos = (int(anchor_pos[0] + v[0]), int(anchor_pos[1] + v[1]),
               int(anchor_pos[2] + v[2]))
    old_pos = tuple(int(x) for x in state.coords_unwrapped[c, end])
    moved = {gid: new_pos}
    new_sites = _check_validity(state, moved)
    if new_sites is _INVALID:
        return MoveProposal("end", c, ok=False, state_changing=False)
    return MoveProposal(
        "end", c, ok=True, state_changing=(new_pos != old_pos),
        moved=moved, new_sites=new_sites)


def propose_crankshaft(state: MultiChainState, rng: random.Random) -> MoveProposal:
    """Corner/kink flip of one interior bead of a random chain."""
    N = state.chain_length
    c = rng.randrange(state.n_chains)
    if N < 3:
        return MoveProposal("crankshaft", c, ok=False, state_changing=False)
    i = rng.randrange(1, N - 1)
    a = state.coords_unwrapped[c, i - 1].astype(np.int64)
    b = state.coords_unwrapped[c, i].astype(np.int64)
    d = state.coords_unwrapped[c, i + 1].astype(np.int64)
    u1 = tuple(int(x) for x in (b - a))
    u2 = tuple(int(x) for x in (d - b))
    # Require a right-angle corner (perpendicular unit bonds).
    if u1 == u2 or u1 == (-u2[0], -u2[1], -u2[2]):
        return MoveProposal("crankshaft", c, ok=False, state_changing=False)
    if u1[0] * u2[0] + u1[1] * u2[1] + u1[2] * u2[2] != 0:
        return MoveProposal("crankshaft", c, ok=False, state_changing=False)
    b_new = (int(a[0] + u2[0]), int(a[1] + u2[1]), int(a[2] + u2[2]))
    gid = c * N + i
    old_pos = tuple(int(x) for x in b)
    moved = {gid: b_new}
    new_sites = _check_validity(state, moved)
    if new_sites is _INVALID:
        return MoveProposal("crankshaft", c, ok=False, state_changing=False)
    return MoveProposal(
        "crankshaft", c, ok=True, state_changing=(b_new != old_pos),
        moved=moved, new_sites=new_sites)


def propose_pivot(state: MultiChainState, rng: random.Random) -> MoveProposal:
    """Rotate the tail of a random chain about a random pivot bead."""
    N = state.chain_length
    c = rng.randrange(state.n_chains)
    if N < 3:
        return MoveProposal("pivot", c, ok=False, state_changing=False)
    i = rng.randrange(1, N - 1)
    pivot = state.coords_unwrapped[c, i].astype(np.int64)
    R = np.asarray(rng.choice(_remd.ROT_MATS), dtype=np.int64)
    tail = state.coords_unwrapped[c, i + 1:].astype(np.int64)
    rel = tail - pivot
    rotated = (rel @ R.T) + pivot  # integer rotation about the pivot
    moved: Dict[int, Tuple[int, int, int]] = {}
    changed = False
    for k in range(rotated.shape[0]):
        mono = i + 1 + k
        gid = c * N + mono
        new_pos = (int(rotated[k, 0]), int(rotated[k, 1]), int(rotated[k, 2]))
        old_pos = tuple(int(x) for x in state.coords_unwrapped[c, mono])
        moved[gid] = new_pos
        if new_pos != old_pos:
            changed = True
    new_sites = _check_validity(state, moved)
    if new_sites is _INVALID:
        return MoveProposal("pivot", c, ok=False, state_changing=False)
    return MoveProposal(
        "pivot", c, ok=True, state_changing=changed,
        moved=moved, new_sites=new_sites)


def propose_translation(state: MultiChainState, rng: random.Random) -> MoveProposal:
    """Translate a whole random chain by one of the six lattice unit vectors.

    Symmetric proposal (direction and its opposite are equiprobable).  The
    translating chain's own current sites are ignored in the collision test, so
    a bead may move onto a site vacated by another bead of the same chain.
    Intrachain contacts are preserved exactly; only interchain contacts change.
    """
    N = state.chain_length
    c = rng.randrange(state.n_chains)
    d = NN6[rng.randrange(6)]
    moved: Dict[int, Tuple[int, int, int]] = {}
    for mono in range(N):
        gid = c * N + mono
        p = state.coords_unwrapped[c, mono]
        moved[gid] = (int(p[0] + d[0]), int(p[1] + d[1]), int(p[2] + d[2]))
    new_sites = _check_validity(state, moved)
    if new_sites is _INVALID:
        return MoveProposal("chain_translation", c, ok=False, state_changing=False)
    # A whole-chain translation by a unit vector always changes positions.
    return MoveProposal(
        "chain_translation", c, ok=True, state_changing=True,
        moved=moved, new_sites=new_sites)


def propose_reptation(state: MultiChainState, rng: random.Random) -> MoveProposal:
    """Slithering-snake (reptation) move on a whole random chain.

    One end of chain ``c`` is REMOVED and a new bead is grown at the opposite
    end in a uniformly drawn nearest-neighbour direction; every interior bead
    inherits its neighbour's old position, so all N beads move.  Removing the
    head (index 0): ``new_r[i] = old_r[i+1]`` for ``i = 0..N-2`` and
    ``new_r[N-1] = old_r[N-1] + v``; removing the tail (index N-1):
    ``new_r[i] = old_r[i-1]`` for ``i = 1..N-1`` and ``new_r[0] = old_r[0] + v``,
    with ``v`` uniform over :data:`NN6`.

    Detailed balance: this proposal is SYMMETRIC (no Metropolis-Hastings
    correction).  The reverse of "remove head, grow tail in direction ``v``" is
    "remove tail, grow head in direction ``w = -(r_1 - r_0)``", and ``w`` is
    itself one of the six uniformly drawn NN6 directions available to the reverse
    proposal.  Because the end choice (2 options) and the direction choice (6
    options, including both ``v`` and ``-v``) are each drawn with uniform,
    geometry-independent probability regardless of whether the move turns out
    valid, the forward and reverse proposal probabilities are equal.  The sampler
    therefore accepts with plain ``delta_u <= 0 or rand < exp(-delta_u)`` -- no
    extra acceptance factor.

    All N beads go through the SAME :func:`_check_validity` used by the other
    proposers, which rejects duplicate new sites among the moved set and any new
    site occupied by a bead NOT in the moved set (i.e. another chain).  This is an
    O(N) move (same cost class as :func:`propose_translation`).
    """
    N = state.chain_length
    c = rng.randrange(state.n_chains)
    if N < 2:
        return MoveProposal("reptation", c, ok=False, state_changing=False)
    coords = state.coords_unwrapped[c].astype(np.int64)
    v = NN6[rng.randrange(6)]
    remove_head = rng.random() < 0.5
    new_coords = np.empty((N, 3), dtype=np.int64)
    if remove_head:
        new_coords[:N - 1] = coords[1:]
        new_coords[N - 1] = coords[N - 1] + np.asarray(v, dtype=np.int64)
    else:
        new_coords[1:] = coords[:N - 1]
        new_coords[0] = coords[0] + np.asarray(v, dtype=np.int64)
    moved: Dict[int, Tuple[int, int, int]] = {}
    changed = False
    for mono in range(N):
        gid = c * N + mono
        new_pos = (int(new_coords[mono, 0]), int(new_coords[mono, 1]),
                   int(new_coords[mono, 2]))
        old_pos = (int(coords[mono, 0]), int(coords[mono, 1]), int(coords[mono, 2]))
        moved[gid] = new_pos
        if new_pos != old_pos:
            changed = True
    new_sites = _check_validity(state, moved)
    if new_sites is _INVALID:
        return MoveProposal("reptation", c, ok=False, state_changing=False)
    return MoveProposal(
        "reptation", c, ok=True, state_changing=changed,
        moved=moved, new_sites=new_sites)


def propose_chain_rotation(state: MultiChainState, rng: random.Random) -> MoveProposal:
    """Rotate a WHOLE random chain rigidly about one of its own bead positions.

    Unlike :func:`propose_pivot` (which re-folds only the tail past a pivot), this
    reorients the entire chain: a pivot bead index ``j`` is chosen uniformly in
    ``[0, N-1]`` and stays fixed, while every other bead ``i`` maps to
    ``pivot + R @ (r_i - pivot)`` for a proper cubic rotation ``R``.  ``R`` is
    drawn from the SAME 24-element pool as :func:`multichain_state._random_cubic_rotation`
    (the 23 proper rotations in ``remd_uniform_chain_2_new.ROT_MATS`` plus the
    identity); that helper is bound to a NumPy RNG, so the identical 24-way draw
    is inlined here for the ``random.Random`` the proposers receive.

    Detailed balance: SYMMETRIC (no Metropolis-Hastings correction).  The reverse
    move uses the same chain ``c``, the same pivot bead index ``j`` (its position
    and identity are unchanged since it never moves), and rotation ``R^{-1}``,
    which is itself a proper cubic rotation and therefore in the same 24-element
    pool with the same 1/24 draw probability; forward and reverse proposal
    probabilities are equal.

    A rigid rotation preserves all pairwise distances, so the rotated chain is
    automatically self-avoiding and connectivity-preserving (bond vectors map
    NN6 -> NN6); only collisions with OTHER chains' stationary beads can
    invalidate it, and :func:`_check_validity` already checks exactly that.  The
    pivot bead is excluded from ``moved`` (it does not move), mirroring
    :func:`propose_pivot`.  This is an O(N) move.
    """
    N = state.chain_length
    c = rng.randrange(state.n_chains)
    if N < 2:
        return MoveProposal("rotation", c, ok=False, state_changing=False)
    j = rng.randrange(N)
    # Same 24-way draw as multichain_state._random_cubic_rotation (23 proper
    # rotations + identity), inlined for the random.Random RNG.
    idx = rng.randrange(len(_remd.ROT_MATS) + 1)
    if idx == len(_remd.ROT_MATS):
        R = np.eye(3, dtype=np.int64)
    else:
        R = np.asarray(_remd.ROT_MATS[idx], dtype=np.int64)
    coords = state.coords_unwrapped[c].astype(np.int64)
    pivot = coords[j]
    rotated = (coords - pivot) @ R.T + pivot  # integer rotation about the pivot
    moved: Dict[int, Tuple[int, int, int]] = {}
    changed = False
    for mono in range(N):
        if mono == j:
            continue
        gid = c * N + mono
        new_pos = (int(rotated[mono, 0]), int(rotated[mono, 1]),
                   int(rotated[mono, 2]))
        old_pos = (int(coords[mono, 0]), int(coords[mono, 1]), int(coords[mono, 2]))
        moved[gid] = new_pos
        if new_pos != old_pos:
            changed = True
    new_sites = _check_validity(state, moved)
    if new_sites is _INVALID:
        return MoveProposal("rotation", c, ok=False, state_changing=False)
    return MoveProposal(
        "rotation", c, ok=True, state_changing=changed,
        moved=moved, new_sites=new_sites)


LOCAL_PROPOSERS: Tuple[Callable[[MultiChainState, random.Random], MoveProposal], ...] = (
    propose_pivot, propose_crankshaft, propose_end,
)


def propose_local(state: MultiChainState, rng: random.Random) -> MoveProposal:
    """Pick one of the three local moves uniformly and propose it."""
    return LOCAL_PROPOSERS[rng.randrange(len(LOCAL_PROPOSERS))](state, rng)


# ---------------------------------------------------------------------------
# Delta / apply helpers (used by the sampler and by tests)
# ---------------------------------------------------------------------------

def proposal_delta(state: MultiChainState, proposal: MoveProposal
                   ) -> Tuple[int, int]:
    """(delta_intra, delta_inter) for a geometrically valid proposal."""
    moved_ids = list(proposal.moved.keys())
    return delta_contacts(state, moved_ids, proposal.new_sites)


def proposal_delta_bends(state: MultiChainState, proposal: MoveProposal) -> int:
    """Change in the total 90-degree-turn count for a geometrically valid proposal.

    Whole-chain translation and rigid whole-chain rotation are isometries of the
    moved chain (a translation preserves every bond vector; a rigid cubic rotation
    maps NN6 bonds to NN6 bonds and preserves every interior angle), so they never
    change any bend and return exactly 0 without inspecting geometry.  Local bead
    moves and reptation can change bends only WITHIN the single moved chain, so the
    delta is evaluated from that one chain's old vs new UNWRAPPED coordinates over
    the moved-bead angle centers (via :func:`lattice_bending.delta_bends`) -- never
    a full recount over all chains.
    """
    if not proposal.ok:
        return 0
    if proposal.move_type in ("chain_translation", "rotation"):
        return 0
    N = state.chain_length
    if N < 3 or not proposal.moved:
        return 0
    c = int(proposal.chain)
    old = state.coords_unwrapped[c]
    new = np.array(old, dtype=np.int64, copy=True)
    changed = []
    for gid, pos in proposal.moved.items():
        i = int(gid) % N
        new[i, 0], new[i, 1], new[i, 2] = int(pos[0]), int(pos[1]), int(pos[2])
        changed.append(i)
    return int(_delta_bends(old, new, changed))


def apply_proposal(state: MultiChainState, proposal: MoveProposal,
                   delta: Tuple[int, int], delta_bends: int = None,
                   degree_changes: Dict[int, Tuple[int, int]] = None) -> None:
    """Apply an ACCEPTED proposal's new positions and update caches in place.

    After committing the moved beads, the proposal's chain is re-based into the
    primary periodic box (see :func:`canonicalize_chain_coordinates`) so that a
    long sequence of accepted whole-chain translations cannot drive unwrapped
    coordinates off to infinity.  Canonicalization runs only here, on the
    accepted state -- never on trial coordinates before the contact-delta
    evaluation -- and preserves wrapped sites, occupancy, contacts, Rg, and (being
    a whole-chain box-multiple shift) the bend count too.

    ``delta_bends`` is the change in the cached total 90-degree-turn count.  The
    sampler passes the value it already computed for the Metropolis decision; when
    omitted (direct callers / tests) it is recomputed from the pre-move state, so
    ``state.n_bend`` stays in sync however the proposal is applied.
    ``degree_changes`` plays the same role for the optional per-bead degree
    cache (see :func:`multichain_contacts.apply_moved_beads`).
    """
    if delta_bends is None:
        delta_bends = proposal_delta_bends(state, proposal)
    apply_moved_beads(state, proposal.moved, delta, degree_changes)
    canonicalize_chain_coordinates(state, proposal.chain)
    state.n_bend = int(state.n_bend) + int(delta_bends)


# ---------------------------------------------------------------------------
# Rigid cluster translation (equilibration v2, opt-in)
# ---------------------------------------------------------------------------
#
# A cluster is a connected component of chains linked by >= 1 interchain
# nearest-neighbour contact on the wrapped lattice -- exactly the adjacency of
# m_inter, so always threshold 1, whatever --cluster-contact-threshold says
# (that flag only defines the cluster OBSERVABLES).  One block:
#
#   1. label the clusters once (canonical: numbered by smallest member chain);
#      skip the block, drawing nothing, when there is only one cluster;
#   2. K * n_c attempts, each: r = randrange(n_c), displacement index =
#      randrange(n_d), then two full passes over the cluster's beads --
#      pass 1 (geometric validity): no new site is owned by a non-member;
#      pass 2 (acceptance): no NN6 neighbour of a new site is a non-member;
#   3. an accepted move removes every old member site, then writes every new
#      one, and re-bases each member chain into the primary box.
#
# Detailed balance: a threshold-1 cluster has no contact with a non-member, a
# rigid translation preserves every wrapped relative displacement (so every
# intra contact, member-member contact, bend, per-chain count and per-bead
# degree), and pass 2 forbids new member/non-member contacts.  Hence an
# accepted move leaves the reduced potential unchanged (acceptance 1, no
# Metropolis draw) and the partition -- so n_c -- invariant.  P(x -> y) =
# 1/(n_c n_d) for (r, d) equals P(y -> x) for (r, -d): the displacement set is
# closed under negation and 1 <= D <= (L-1)//2 rules out two displacements
# reaching the same y.  K * n_c attempts with n_c conserved is a class-wise
# power of a reversible kernel, so it preserves the Boltzmann distribution.
# Counters (row 6): proposed / valid (pass 1) / state_changing (= valid, every
# wrapped site moves) / accepted (pass 2).

def validate_cluster_max_step(max_step, box_size: int) -> int:
    """Return D as int; require 1 <= D <= (L-1)//2 (no displacement aliasing)."""
    L = int(box_size)
    D = int(max_step)
    if D != max_step or D < 1 or D > (L - 1) // 2:
        raise ValueError(
            f"cluster max step must be an integer in [1, (L-1)//2 = {(L - 1) // 2}] "
            f"for L={L}, got {max_step!r}")
    return D


def n_cluster_displacements(max_step: int) -> int:
    """Number of displacement choices: the 6 unit vectors for D=1, else (2D+1)^3-1."""
    D = int(max_step)
    return 6 if D == 1 else (2 * D + 1) ** 3 - 1


def cluster_displacement(index: int, max_step: int) -> Tuple[int, int, int]:
    """Displacement for draw ``index`` in [0, n_cluster_displacements(D)).

    D = 1: ``NN6[index]``.  D >= 2: the lexicographic enumeration of
    [-D, D]^3 with the zero vector skipped; index i and n_d - 1 - i are
    opposite vectors.
    """
    D = int(max_step)
    if D == 1:
        return NN6[int(index)]
    W = 2 * D + 1
    k = int(index)
    if k >= (W ** 3 - 1) // 2:
        k += 1  # skip (0, 0, 0)
    return (k // (W * W) - D, (k // W) % W - D, k % W - D)


def chain_cluster_labels(state: MultiChainState):
    """Threshold-1 chain clusters: (labels (M,) int64, members list of chain lists).

    Labels are canonical -- clusters numbered in order of their smallest chain
    index, members ascending -- so they do not depend on the iteration order of
    ``site_owner`` and equal the numba kernel's labels exactly.
    """
    M = state.n_chains
    N = state.chain_length
    L = int(state.box_size)
    so = state.site_owner
    parent = list(range(M))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for (x, y, z), gid in so.items():
        c = int(gid) // N
        for dx, dy, dz in NN6:
            o = so.get(((x + dx) % L, (y + dy) % L, (z + dz) % L))
            if o is not None and int(o) // N != c:
                ra, rb = find(c), find(int(o) // N)
                if ra != rb:
                    parent[ra] = rb
    labels = np.empty(M, dtype=np.int64)
    members: list = []
    root_label: dict = {}
    for c in range(M):
        r = find(c)
        if r not in root_label:
            root_label[r] = len(members)
            members.append([])
        labels[c] = root_label[r]
        members[root_label[r]].append(c)
    return labels, members


def cluster_trial(state: MultiChainState, labels, chains, r: int, d) -> Tuple[bool, bool]:
    """(valid, accepted) for translating cluster ``r`` (member ``chains``) by ``d``.

    Side-effect free.  Pass 1 over every member bead: a new wrapped site owned by
    a non-member makes the move invalid.  Pass 2 (only if valid) over every
    member bead: an occupied NN6 neighbour of a new site that belongs to a
    non-member rejects it.  Member-owned sites never block: all members move.
    """
    N = state.chain_length
    L = int(state.box_size)
    so = state.site_owner
    coords = state.coords_unwrapped
    dx, dy, dz = int(d[0]), int(d[1]), int(d[2])
    new_sites = []
    for c in chains:
        for i in range(N):
            p = coords[c, i]
            s = ((int(p[0]) + dx) % L, (int(p[1]) + dy) % L, (int(p[2]) + dz) % L)
            o = so.get(s)
            if o is not None and labels[int(o) // N] != r:
                return False, False
            new_sites.append(s)
    for (x, y, z) in new_sites:
        for ex, ey, ez in NN6:
            o = so.get(((x + ex) % L, (y + ey) % L, (z + ez) % L))
            if o is not None and labels[int(o) // N] != r:
                return True, False
    return True, True


def apply_cluster_translation(state: MultiChainState, chains, d) -> None:
    """Translate every member chain by ``d`` in three phases (pop all, write all,
    re-base each chain).  Counts, per-chain counts, degrees and bends are
    unchanged by construction (see the module comment above)."""
    N = state.chain_length
    L = int(state.box_size)
    so = state.site_owner
    coords = state.coords_unwrapped
    for c in chains:
        for i in range(N):
            p = coords[c, i]
            del so[(int(p[0]) % L, int(p[1]) % L, int(p[2]) % L)]
    dv = np.asarray(d, dtype=coords.dtype)
    for c in chains:
        coords[c] += dv
        for i in range(N):
            p = coords[c, i]
            so[(int(p[0]) % L, int(p[1]) % L, int(p[2]) % L)] = c * N + i
    for c in chains:
        canonicalize_chain_coordinates(state, c)


def check_cluster_counters(counters) -> None:
    """Cluster moves need the 7-row counter block (C-contiguous int64)."""
    c = np.asarray(counters)
    if c.dtype != np.int64 or c.shape != (_N_MOVES + 1, _N_COLS):
        raise ValueError(
            f"cluster moves need a ({_N_MOVES + 1}, {_N_COLS}) int64 move-counter block "
            f"(new_move_counters(cluster=True)); got {c.dtype} {c.shape}")


def cluster_translation_block(state: MultiChainState, counters: np.ndarray,
                              rng: random.Random, n_cluster_sweeps: int,
                              max_step: int = 1, debug: bool = False) -> None:
    """Run ``n_cluster_sweeps * n_clusters`` cluster-translation attempts in place.

    The Python reference for ``multichain_kernels._cluster_block`` (same draws,
    same passes, same counters).  With ``debug`` every accepted move is checked
    against the full contact / bend oracles and the partition is re-derived.
    """
    K = int(n_cluster_sweeps)
    if K <= 0:
        return
    D = validate_cluster_max_step(max_step, state.box_size)
    check_cluster_counters(counters)
    labels, members = chain_cluster_labels(state)
    n_c = len(members)
    if n_c <= 1:
        return  # a whole-box translation changes nothing physical
    n_d = n_cluster_displacements(D)
    row = CLUSTER_MOVE_INDEX
    for _ in range(K * n_c):
        counters[row, 0] += 1
        r = rng.randrange(n_c)
        d = cluster_displacement(rng.randrange(n_d), D)
        valid, accepted = cluster_trial(state, labels, members[r], r, d)
        if not valid:
            continue
        counters[row, 1] += 1
        counters[row, 2] += 1
        if not accepted:
            continue
        apply_cluster_translation(state, members[r], d)
        counters[row, 3] += 1
        if debug:
            assert_counts_match(state, "after cluster_translation")
            assert_bends_match(state, "after cluster_translation")
            if not np.array_equal(chain_cluster_labels(state)[0], labels):
                raise AssertionError("cluster translation changed the chain partition")
