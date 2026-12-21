from copy import deepcopy

import numpy as np
from ase import Atoms
from pymatgen.core import Structure

from phase_agent.science.history_dft.pool import build_pool


def record(identifier, offset, **fields):
    return {
        "id": identifier,
        "source_path": f"archive/{identifier}",
        "source_group": identifier,
        "task_id": f"task-{identifier}",
        "frame": 0,
        "system_id": "Li-O",
        "protocol_id": "protocol",
        "phase": "phase",
        "structure": Atoms(
            "LiO",
            cell=[4, 4, 4],
            pbc=True,
            scaled_positions=[[0.125, 0.25, 0.375], [offset, 0.75, 0.5]],
        ),
        "energy": -2.0,
        "energy_unit": "eV",
        "forces": [[0, -1, 1], [0, 1, -1]],
        "forces_unit": "eV/angstrom",
        "status": "completed",
        "converged": True,
        "checks_passed": True,
        **fields,
    }


def pool(records):
    return build_pool(records, system_id="Li-O", protocol_id="protocol")


def partitions(data):
    return {row["id"]: (split, row) for split in ("train", "valid", "test") for row in data[split]}


def test_alias_and_near_duplicate_linkage_is_transitive():
    original = record("a", 0.5, trajectory_id="traj", magnetic_moments=[1.0, -1.0])
    translated = original["structure"][[1, 0]]
    translated.translate([0.5, 0.5, 0.5])
    alias = record(
        "b",
        0.5,
        source_group="mirror",
        structure=translated,
        forces=original["forces"][::-1],
        magnetic_moments={"moments": [-1, 1]},
    )
    data = [
        original,
        alias,
        record("traj-other", 0.51, trajectory_id="traj"),
        record("source-other", 0.52, source_group="mirror", near_group="near"),
        record("near-other", 0.53, near_group="near"),
        record("other-one", 0.54),
        record("other-two", 0.55),
    ]
    result = pool(data)
    entries = partitions(result)
    assert len(entries) == 6 and "b" not in entries
    assert entries["a"][1]["aliases"] == [
        {
            "id": "b",
            "source_path": "archive/b",
            "source_group": "mirror",
            "task_id": "task-b",
            "frame": 0,
        }
    ]
    linked = [entries[key] for key in ("a", "traj-other", "source-other", "near-other")]
    assert len({split for split, _ in linked}) == 1
    assert len({row["source_group"] for _, row in linked}) == 1
    assert {split for split, _ in entries.values()} == {"train", "valid", "test"}
    assert result["fingerprint"] == pool(reversed(data))["fingerprint"]
    np.testing.assert_array_equal(original["structure"].numbers, [3, 8])


def test_label_and_magnetic_conflicts_remove_every_alias():
    records = [
        record("a", 0.5, magnetic_moments=[1, -1]),
        record("b", 0.5, magnetic_moments=[-1, 1]),
        record("c", 0.6),
        record("d", 0.6, energy=-1.9),
        record("one", 0.7),
        record("two", 0.8),
        record("three", 0.9),
    ]
    result = pool(records)
    assert set(partitions(result)) == {"one", "two", "three"}
    assert {row["id"] for row in result["rejected"]} == {"a", "b", "c", "d"}
    assert all("conflicting labels" in row["reason"] for row in result["rejected"])


def test_quality_units_structure_dictionary_and_pool_fallback():
    valid = record(
        "valid",
        0.4,
        structure=Structure(
            [4 * np.eye(3)[axis] for axis in range(3)],
            ["Li", "O"],
            [[0.125, 0.25, 0.375], [0.4, 0.75, 0.5]],
        ).as_dict(),
        stress=[1, 2, 3, 0, 0, 0],
        stress_unit="eV/angstrom^3",
    )
    records = [
        valid,
        record("wrong-protocol", 0.51, protocol_id="other"),
        record("bad-unit", 0.52, energy_unit="eV/atom"),
        record("failed-check", 0.53, checks_passed=False),
        record("no-forces", 0.54, forces=None),
        record("bad-stress", 0.55, stress=np.zeros(6)),
        record("duplicate", 0.56),
        record("duplicate", 0.57),
        record("second", 0.58),
    ]
    result = pool(records)
    assert result.get("blocked_reason")
    assert not partitions(result)
    assert len(result["rejected"]) == len(records)
    assert any("protocol mismatch" in row["reason"] for row in result["rejected"])
    assert sum("duplicate manifest id" in row["reason"] for row in result["rejected"]) == 2
    partitioned = pool([*records, record("third", 0.59)])
    assert partitions(partitioned)["valid"][1]["stress"] == np.diag([1, 2, 3]).tolist()
    altered = deepcopy(records)
    altered[0]["energy"] = -3.0
    assert pool([*altered, record("third", 0.59)])["fingerprint"] != partitioned["fingerprint"]


def test_path_groups_frames_and_quarantines_source_frame_conflicts():
    records = [
        record("first", 0.45, source_path="trajectory"),
        record("second", 0.48, source_path="trajectory", frame=1),
        record("db-a", 0.49, source_path="archive.json", source_record="set-a"),
        record("db-b", 0.50, source_path="archive.json", source_record="set-b"),
        record("bad-a", 0.53, source_path="conflict"),
        record("bad-b", 0.54, source_path="conflict"),
        record("bad-alias", 0.53),
        record("extra", 0.56),
    ]
    result = pool(records)
    entries = partitions(result)
    assert entries["first"][0] == entries["second"][0]
    assert entries["db-a"][1]["source_group"] != entries["db-b"][1]["source_group"]
    assert {row["id"] for row in result["rejected"]} == {"bad-a", "bad-b", "bad-alias"}
    assert all("same source frame" in row["reason"] for row in result["rejected"])
    changed = [
        {**row, "source_group": "renamed"} if row["id"] == "first" else row for row in records
    ]
    assert pool(changed)["fingerprint"] != result["fingerprint"]
