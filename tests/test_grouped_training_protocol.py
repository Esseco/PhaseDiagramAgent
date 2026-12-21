"""One grouped holdout split. Fold settings from older projects cannot add jobs."""

import pytest
from ase import Atoms

from phase_agent.science.training.prepare_main_model import split_for_training


def record(index, species="Na", group=None):
    atoms = Atoms(species, cell=[5 + index / 10, 5, 6], pbc=True)
    return {
        "data_id": str(index),
        "branch_id": str(index if group is None else group),
        "structure": atoms,
        "status": "completed",
        "converged": True,
        "checks_passed": True,
        "energy": 0.0,
        "forces": [[0, 0, 0]] * len(atoms),
    }


def test_frozen_split_is_disjoint_and_ignores_old_fold_settings():
    records = [record(i) for i in range(20)]
    splits, rejected = split_for_training(records, {"cross_validation": {"folds": 5}})
    assert not rejected
    assert {k: len(v) for k, v in splits.items()} == {"train": 16, "valid": 2, "test": 2}
    ids = [row["data_id"] for rows in splits.values() for _, _, row in rows]
    assert len(set(ids)) == len(ids) == len(records)
    with pytest.raises(ValueError, match="独立来源"):
        split_for_training(records[:2], {})
    with pytest.raises(ValueError, match="重合"):
        split_for_training(records, {}, test_records=[record(21, group=3)])


@pytest.mark.parametrize("preselected", [False, True])
def test_both_holdout_targets_use_the_same_original_frame_count(preselected):
    # Re-counting a sampled test set would drop FT below the 100-frame PT threshold.
    rows = [record(i) for i in range(124)]
    training, test = (rows[12:], rows[:12]) if preselected else (rows, [])
    parts, rejected = split_for_training(training, {}, test_records=test)
    assert not rejected
    assert {k: len(v) for k, v in parts.items()} == {"train": 100, "valid": 12, "test": 12}
    if preselected:
        assert [row["data_id"] for _, _, row in parts["test"]] == [r["data_id"] for r in test]


def test_holdout_keeps_large_branch_and_only_element_cover_in_training():
    records = [record(0, "NaCo"), record(1, "Na"), record(2, "Co")]
    for seed in range(8):
        splits, _ = split_for_training(records, {"seed": seed})
        assert [r["data_id"] for _, _, r in splits["train"]] == ["0"]
    records = [record(i, group=0) for i in range(16)] + [record(i) for i in range(16, 20)]
    for seed in range(8):
        splits, _ = split_for_training(records, {"seed": seed})
        assert {k: len(v) for k, v in splits.items()} == {"train": 16, "valid": 2, "test": 2}


def test_impossible_element_coverage_is_reported():
    with pytest.raises(ValueError, match="元素覆盖"):
        split_for_training([record(0, "Na"), record(1, "K"), record(2, "Co")], {})
