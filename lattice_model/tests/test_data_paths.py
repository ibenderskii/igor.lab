#!/usr/bin/env python
"""Default data paths resolve in this checkout.

Guards against moves that silently change behaviour:
- the default REMD target of the Wang-Landau sampler / target_support exists for N = 30, 44, 60
  (if it is missing, single_chain_wang_landau.py warns and flattens the full contact window, which
  changes its contact tiers);
- the legacy RnBaseline grid directory used by the WL and umbrella samplers holds all baselines;
- every path in every lattice_model/single_chain/scripts/config*.json exists, except output roots
  and the WL baseline of config_local_coordination_30.json, which was never committed.

    python -m pytest lattice_model/tests
    python lattice_model/tests/test_data_paths.py      (no pytest needed)
"""
import json
import re
import sys
from pathlib import Path

LATTICE = Path(__file__).resolve().parents[1]
ATHERMAL = LATTICE / "athermal_baseline" / "scripts"
SINGLE_CHAIN = LATTICE / "single_chain" / "scripts"
if str(ATHERMAL) not in sys.path:
    sys.path.insert(0, str(ATHERMAL))

import baseline_grids  # noqa: E402
import target_support  # noqa: E402

# (config file, basename) pairs that are known to be absent from the repository.
KNOWN_MISSING = {
    ("config_local_coordination_30.json", "single_chain_wang_landau_N30_workers12_steps400000000_seed42.npz"),
}
PATHLIKE = re.compile(r"\.(npz|py|json|csv|h5|dat)$")


def test_default_remd_targets_exist():
    for n in (30, 44, 60):
        path = target_support._default_target_path(n)
        assert path.is_file(), "default REMD target missing for N=%d: %s" % (n, path)
        assert path.parent == LATTICE.parent / "guest_data" / "Bongalonta_REMD", path


def test_legacy_baseline_grid_dir():
    import single_chain_wang_landau as wl
    assert wl.BASELINE_DATA_DIR == LATTICE / "athermal_baseline" / "data", wl.BASELINE_DATA_DIR
    for n, name in sorted(baseline_grids.LEGACY_BASELINE_FILES.items()):
        assert (wl.BASELINE_DATA_DIR / name).is_file(), "legacy baseline missing for N=%d: %s" % (n, name)
    umbrella = (ATHERMAL / "single_chain_umbrella_sampling.py").read_text(encoding="utf-8")
    assert 'grid_search_dir=Path(__file__).resolve().parents[1] / "data"' in umbrella


def _path_values(obj, key=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            for item in _path_values(v, "%s.%s" % (key, k) if key else k):
                yield item
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            for item in _path_values(v, "%s[%d]" % (key, i)):
                yield item
    elif isinstance(obj, str) and (PATHLIKE.search(obj) or "/" in obj):
        yield key, obj


def test_config_paths_exist():
    configs = sorted(SINGLE_CHAIN.glob("config*.json"))
    assert configs, "no configs found in %s" % SINGLE_CHAIN
    missing = []
    for cfg in configs:
        data = json.loads(cfg.read_text(encoding="utf-8"))
        for key, value in _path_values(data):
            if key == "output_root":
                continue
            path = (cfg.parent / value).resolve()   # run_model_suite_2 resolves relative to the config
            if not path.exists() and (cfg.name, path.name) not in KNOWN_MISSING:
                missing.append("%s: %s = %s" % (cfg.name, key, value))
    assert not missing, "config paths that do not exist:\n  " + "\n  ".join(missing)


if __name__ == "__main__":
    test_default_remd_targets_exist()
    test_legacy_baseline_grid_dir()
    test_config_paths_exist()
    print("data paths: ALL PASSED")
