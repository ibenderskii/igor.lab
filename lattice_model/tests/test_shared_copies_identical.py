#!/usr/bin/env python
"""Shared modules stay identical between single_chain/scripts and multichain/scripts.

The two projects keep their own copies of the shared modules (each script imports from its own
folder; there is no shared package), so this test is what stops the copies from drifting.
Bytes are compared after removing CR, the same normalisation multichain_checkpoint.code_hash()
uses, because a Windows checkout may hold CRLF working copies.

    python -m pytest lattice_model/tests
    python lattice_model/tests/test_shared_copies_identical.py      (no pytest needed)
"""
from pathlib import Path

LATTICE = Path(__file__).resolve().parents[1]
SINGLE_CHAIN = LATTICE / "single_chain" / "scripts"
MULTICHAIN = LATTICE / "multichain" / "scripts"
SHARED = (
    "isaw_kernels.py",
    "remd_uniform_chain_2_new.py",
    "isaw_config_io.py",
    "isaw_contact_observables.py",
    "isaw_schema.py",
    "lattice_bending.py",
    "project_definitions.json",
    "extract_contact_motif_features.py",
)


def _normalised(path):
    return path.read_bytes().replace(b"\r", b"")


def test_shared_copies_identical():
    missing = [str(p) for name in SHARED for p in (SINGLE_CHAIN / name, MULTICHAIN / name) if not p.is_file()]
    assert not missing, "shared copies missing: %s" % missing
    differ = [name for name in SHARED
              if _normalised(SINGLE_CHAIN / name) != _normalised(MULTICHAIN / name)]
    assert not differ, ("copies differ between single_chain/scripts and multichain/scripts: %s "
                        "(edit both, or copy one over the other)" % differ)


if __name__ == "__main__":
    test_shared_copies_identical()
    print("shared copies identical: %d files" % len(SHARED))
