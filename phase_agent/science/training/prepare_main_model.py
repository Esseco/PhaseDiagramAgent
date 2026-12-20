"""Sample one grouped train/validation/test split per approved dataset."""

import math
import random
from collections import defaultdict


class InsufficientTrainingGroups(ValueError):
    """Independent groups cannot fill all requested partitions."""


def split_for_training(records, settings, *, test_records=(), protected_tasks=()):
    """Sample whole source groups and bind duplicate geometries to the same split."""
    from phase_agent.science.training.prepare_mace_finetune import accepted_rows
    from phase_agent.science.training.prepare_pt_replay import split_geometry_id

    rows, rejected = accepted_rows(records, settings)
    fixed_test, bad_test = accepted_rows(test_records, settings)
    if bad_test:
        raise ValueError("已指定的独立测试结构缺少可用标签")
    ratios = settings.get("split") or {"train": 0.8, "valid": 0.1, "test": 0.1}
    values = [ratios.get(key) for key in ("train", "valid", "test")]
    if any(type(v) not in (int, float) or not 0 < v < 1 for v in values) or not math.isclose(
        sum(values), 1.0, abs_tol=1e-8
    ):
        raise ValueError("训练、验证、测试比例均须大于零且总和为 1")
    parent = {group: group for group, _, _ in rows}

    def root(key):
        while key != parent[key]:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    seen = {}
    for key, atoms, _ in rows:
        other = seen.setdefault(split_geometry_id(atoms), key)
        first, second = sorted((root(key), root(other)))
        parent[second] = first
    if any(key in parent or split_geometry_id(atoms) in seen for key, atoms, _ in fixed_test):
        raise ValueError("独立测试来源组或几何与训练或验证集重合")

    groups = defaultdict(list)
    pinned = set()
    for group, atoms, row in rows:
        key = root(group)
        groups[key].append((group, atoms, row))
        if row.get("task_id") in protected_tasks or row.get("dft_data_role") == "external_ft_train":
            pinned.add(key)
    keys = sorted(groups)
    random.Random(int(settings.get("seed", 2026))).shuffle(keys)
    needed = 2 if fixed_test else 3
    if len(keys) < needed:
        raise InsufficientTrainingGroups(f"训练、验证和测试至少需要 {needed} 个可分配的独立来源组")
    elements = {
        key: {z for _, atoms, _ in group for z in atoms.numbers} for key, group in groups.items()
    }
    uncovered = set().union(*elements.values())
    if any(z not in uncovered for _, atoms, _ in fixed_test for z in atoms.numbers):
        raise ValueError("训练集缺少独立测试元素")
    # Reserve element coverage before drawing either holdout. This keeps a
    # rare element or one very large source group from exhausting a split.
    for key in pinned:
        uncovered.difference_update(elements[key])
    while uncovered:
        anchor = max(keys, key=lambda k: (len(elements[k] & uncovered), len(groups[k])))
        pinned.add(anchor)
        uncovered.difference_update(elements[anchor])

    total_frames = len(rows) + len(fixed_test)
    splits = {"train": [], "valid": [], "test": fixed_test}
    pools = ["valid"] if fixed_test else ["test", "valid"]
    available = [key for key in keys if key not in pinned]
    if len(available) < len(pools):
        raise InsufficientTrainingGroups("无法独立划分验证和测试集并保持训练元素覆盖")
    for index, split in enumerate(pools):
        target = max(1, round(total_frames * ratios[split]))
        reserve = len(pools) - index - 1
        selected = set()
        # Stable sort keeps the seeded order among groups that fit the target.
        for key in sorted(available, key=lambda k: max(0, len(groups[k]) - target)):
            remaining = target - len(splits[split])
            if remaining <= 0 or len(available) - len(selected) <= reserve:
                break
            if selected and len(groups[key]) >= 2 * remaining:
                continue
            selected.add(key)
            splits[split].extend(groups[key])
        available = [key for key in available if key not in selected]
    training = pinned.union(available)
    splits["train"] = [row for key in keys if key in training for row in groups[key]]
    return splits, rejected
