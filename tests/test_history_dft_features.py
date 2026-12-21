"""Synthetic checks of fixed MACE feature identity, cache safety, and local alignment."""

import numpy as np
import pytest
from ase import Atoms

from phase_agent.science.history_dft.features import FixedFeatures, fixed_sampling_spec
from phase_agent.science.training.prepare_pt_replay import descriptors, geometry, sha256


class FakeCalculator:
    def __init__(self):
        self.calls = 0

    def get_descriptors(self, atoms, *, invariants_only, num_layers):
        assert invariants_only
        assert num_layers == 1
        assert atoms.calc is None
        assert "energy" not in atoms.info
        self.calls += 1
        return np.column_stack((atoms.numbers, atoms.positions[:, 0]))


def make_features(weights, **options):
    settings = {
        "family": "MACE-MH-1",
        "head": "omat",
        "elements": ("Na", "Co", "O"),
        "num_layers": 1,
    }
    return FixedFeatures(weights, **(settings | options))


def frame():
    atoms = Atoms("ONaO", positions=[[1, 0, 0], [2, 0, 0], [3, 0, 0]], cell=[5] * 3, pbc=True)
    atoms.info["energy"] = -0.9
    return atoms


def test_cache_preserves_atomic_alignment_across_instances(tmp_path):
    weights = tmp_path / "mace.model"
    weights.write_bytes(b"synthetic model")
    cache = tmp_path / "cache"
    calc = FakeCalculator()
    first = make_features(weights, cache_dir=cache, calculator=calc)
    atoms = frame()
    result = first.describe(atoms)
    np.testing.assert_array_equal(result["local"], [[8, 1], [11, 2], [8, 3]])
    np.testing.assert_allclose(result["global"], [11, 2, 0, 0, 8, 2, 1, 0, 1, 1 / 3, 0, 2 / 3])

    other = make_features(weights, cache_dir=cache)
    assert other.version == first.version
    np.testing.assert_array_equal(other.describe(atoms)["local"], result["local"])
    reordered = first.describe(atoms[[2, 1, 0]])
    np.testing.assert_array_equal(reordered["local"], result["local"][[2, 1, 0]])
    np.testing.assert_array_equal(reordered["numbers"], [8, 11, 8])
    np.testing.assert_array_equal(reordered["global"], result["global"])
    assert calc.calls == 2


def test_incompatible_or_invalid_cache_is_recomputed(tmp_path):
    weights = tmp_path / "mace.model"
    weights.write_bytes(b"model")
    cache = tmp_path / "cache"
    calc = FakeCalculator()
    ref = make_features(weights, cache_dir=cache, calculator=calc)
    ref.describe(frame())
    cache_file = next(cache.rglob("*.npz"))
    cache_file.write_bytes(b"corrupt")
    ref.describe(frame())
    assert calc.calls == 2

    with np.load(cache_file, allow_pickle=False) as data:
        payload = dict(data)
    payload["version"] = "different version"
    np.savez(cache_file, **payload)
    ref.describe(frame())
    assert calc.calls == 3

    for options in (
        {"head": "other"},
        {"family": "MACE-OMAT"},
        {"num_layers": 2},
        {"elements": ("O", "Co", "Na")},
    ):
        assert ref.version != make_features(weights, **options).version
    weights.write_bytes(b"replaced model")
    assert ref.version != make_features(weights).version


def test_changed_weights_cannot_fill_cache_after_construction(tmp_path):
    weights = tmp_path / "mace.model"
    weights.write_bytes(b"model")
    calc = FakeCalculator()
    features = make_features(weights, calculator=calc)
    weights.write_bytes(b"changed")
    with pytest.raises(ValueError, match="weights changed"):
        features.describe(frame())
    assert calc.calls == 0


def test_uncovered_or_nonfinite_atomic_descriptors_are_rejected(tmp_path):
    weights = tmp_path / "mace.model"
    weights.write_bytes(b"model")
    calc = FakeCalculator()
    features = make_features(weights, calculator=calc)
    with pytest.raises(ValueError, match="outside the feature order"):
        features.describe(Atoms("Cl"))
    assert calc.calls == 0

    calc.get_descriptors = lambda *_args, **_kwargs: np.full((3, 2), np.nan)
    with pytest.raises(ValueError, match="finite nonempty MACE descriptor"):
        features.describe(frame())


def test_history_and_pt_share_fixed_features_including_absent_elements(tmp_path):
    weights = tmp_path / "mace.model"
    weights.write_bytes(b"model")
    settings = {
        "model_path": str(weights), "family": "MACE-MH-1", "head": "omat",
        "elements": ["Na", "Co", "O"], "num_layers": 1,
    }
    config = {
        "history_dft": {"features": settings},
        "direct": {
            "fixed_history_features": True, "feature_model_path": "/remote/mace.model",
            "feature_model_sha256": sha256(weights),
        },
    }
    atoms = frame()
    spec = fixed_sampling_spec(config)
    result = FixedFeatures(**settings, calculator=FakeCalculator()).describe(atoms)
    pt = descriptors({"candidate": geometry(atoms)}, FakeCalculator(), fixed=spec)
    np.testing.assert_array_equal(pt["candidate"], result["global"])
    assert "model_path" not in spec
    weights.write_bytes(b"changed")
    with pytest.raises(ValueError, match="weights differ"):
        fixed_sampling_spec(config)
