import hashlib
import pytest
from ase import Atoms
from ase.io import write
from phase_agent.analysis.phase.latest_mlip_lineage import latest_mlip_records


def make(tmp_path, name, positions):
    p = tmp_path / name
    write(p, Atoms("NaO", positions=positions, cell=[5, 5, 5], pbc=True), format="vasp")
    return str(p), hashlib.sha256(p.read_bytes()).hexdigest()


def row(path, sha, version, rid):
    return {
        "record_id": rid,
        "structure_id": "S",
        "structure_sha256": sha,
        "structure_path": path,
        "energy_method": "mlip",
        "model_version": version,
        "energy": -2,
        "status": "completed",
    }


def test_identical_geometry_latest_epoch_but_different_geometry_preserved(tmp_path):
    a, ha = make(tmp_path, "a.vasp", [[0, 0, 0], [1, 1, 1]])
    b, hb = make(tmp_path, "b.vasp", [[5, 0, 0], [1, 1, 1]])
    c, hc = make(tmp_path, "c.vasp", [[0, 0, 0], [2, 1, 1]])
    selected, issues = latest_mlip_records(
        [row(a, ha, "m0", "a"), row(b, hb, "m1", "b"), row(c, hc, "m0", "c")],
        [],
        {"m0": 1, "m1": 2},
    )
    assert {r["record_id"] for r in selected} == {"b", "c"} and not issues


def test_relaxation_lineage_and_same_epoch_ambiguity(tmp_path):
    a, ha = make(tmp_path, "a.vasp", [[0, 0, 0], [1, 1, 1]])
    b, hb = make(tmp_path, "b.vasp", [[0, 0, 0], [1.2, 1, 1]])
    old = row(a, ha, "m0", "a")
    new = {**row(b, hb, "m1", "b"), "source_task_id": "t"}
    task = {
        "task_id": "t",
        "structure_id": "S",
        "model_version": "m1",
        "status": "completed",
        "input_structure_sha256": ha,
        "parameters": {"model_refresh_operation": "relax"},
    }
    selected, issues = latest_mlip_records([old, new], [task], {"m0": 1, "m1": 2})
    assert [r["record_id"] for r in selected] == ["b"] and not issues
    another = {**new, "record_id": "other", "energy": -3}
    selected, issues = latest_mlip_records([old, new, another], [task], {"m0": 1, "m1": 2})
    assert not selected and issues[0]["reason"] == "ambiguous_same_epoch_latest"


def test_failed_latest_does_not_replace_valid_old(tmp_path):
    a, ha = make(tmp_path, "a.vasp", [[0, 0, 0], [1, 1, 1]])
    old = row(a, ha, "m0", "a")
    failed = {**row(a, ha, "m1", "b"), "checks_passed": False}
    selected, issues = latest_mlip_records([old, failed], [], {"m0": 1, "m1": 2})
    assert [r["record_id"] for r in selected] == ["a"] and not issues


def test_unknown_epoch_is_reported_without_assuming_order(tmp_path):
    a, ha = make(tmp_path, "a.vasp", [[0, 0, 0], [1, 1, 1]])
    selected, issues = latest_mlip_records([row(a, ha, "unknown", "a")], [], {"m0": 1})
    assert not selected and issues == [
        {"record_id": "a", "reason": "missing_identity_or_model_epoch"}
    ]


def test_two_relaxation_descendants_remain_separate(tmp_path):
    a, ha = make(tmp_path, "a.vasp", [[0, 0, 0], [1, 1, 1]])
    b, hb = make(tmp_path, "b.vasp", [[0, 0, 0], [1.2, 1, 1]])
    c, hc = make(tmp_path, "c.vasp", [[0, 0, 0], [1.5, 1, 1]])
    old = row(a, ha, "m0", "a")
    r1 = {**row(b, hb, "m1", "b"), "source_task_id": "t1"}
    r2 = {**row(c, hc, "m1", "c"), "source_task_id": "t2"}
    tasks = [
        {
            "task_id": tid,
            "structure_id": "S",
            "model_version": "m1",
            "status": "completed",
            "input_structure_sha256": ha,
            "parameters": {"model_refresh_operation": "relax"},
        }
        for tid in ["t1", "t2"]
    ]
    selected, issues = latest_mlip_records([old, r1, r2], tasks, {"m0": 1, "m1": 2})
    assert {r["record_id"] for r in selected} == {"b", "c"} and not issues


def test_old_relaxation_cannot_replace_later_evaluation_of_parent(tmp_path):
    a, ha = make(tmp_path, "a.vasp", [[0, 0, 0], [1, 1, 1]])
    b, hb = make(tmp_path, "b.vasp", [[0, 0, 0], [1.2, 1, 1]])
    older_relax = {**row(b, hb, "m0", "old_relax"), "source_task_id": "t0"}
    new_parent = {**row(a, ha, "m1", "new_parent"), "source_task_id": "t1"}
    new_child = {**row(b, hb, "m1", "new_child"), "source_task_id": "t2"}
    tasks = [{"task_id": "t0", "structure_id": "S", "model_version": "m0",
              "status": "completed", "input_structure_sha256": ha,
              "parameters": {"model_refresh_operation": "relax"}}]
    selected, issues = latest_mlip_records(
        [older_relax, new_parent, new_child], tasks, {"m0": 1, "m1": 2}
    )
    assert {r["record_id"] for r in selected} == {"new_parent", "new_child"}
    assert not issues


def test_reordered_same_species_are_same_geometry(tmp_path):
    a = tmp_path / "a.vasp"
    b = tmp_path / "b.vasp"
    x = Atoms("NaNaO", positions=[[0, 0, 0], [1, 1, 1], [2, 2, 2]], cell=[5, 5, 5], pbc=True)
    write(a, x, format="vasp")
    write(b, x[[1, 0, 2]], format="vasp")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    selected, issues = latest_mlip_records(
        [row(str(a), sha(a), "m0", "a"), row(str(b), sha(b), "m1", "b")], [], {"m0": 1, "m1": 2}
    )
    assert [r["record_id"] for r in selected] == ["b"] and not issues


def test_same_epoch_uses_bound_task_completion_time(tmp_path):
    a, ha = make(tmp_path, "a.vasp", [[0, 0, 0], [1, 1, 1]])
    x = {**row(a, ha, "m1", "x"), "source_task_id": "t1", "energy": -2}
    y = {**row(a, ha, "m1", "y"), "source_task_id": "t2", "energy": -3}
    tasks = [
        {
            "task_id": "t1",
            "structure_id": "S",
            "model_version": "m1",
            "status": "completed",
            "runtime_observation": {"ended_at_epoch": 10},
        },
        {
            "task_id": "t2",
            "structure_id": "S",
            "model_version": "m1",
            "status": "completed",
            "runtime_observation": {"ended_at_epoch": 20},
        },
    ]
    selected, issues = latest_mlip_records([x, y], tasks, {"m1": 2})
    assert [r["record_id"] for r in selected] == ["y"] and not issues
    selected, issues, aliases = latest_mlip_records([x, y], tasks, {"m1": 2}, return_aliases=True)
    assert aliases == {"x": "y"}


def test_duplicate_task_identity_is_rejected(tmp_path):
    import pytest

    a, ha = make(tmp_path, "a.vasp", [[0, 0, 0], [1, 1, 1]])
    with pytest.raises(ValueError, match="duplicate_task_id"):
        latest_mlip_records(
            [row(a, ha, "m0", "a")], [{"task_id": "t"}, {"task_id": "t"}], {"m0": 1}
        )


@pytest.mark.parametrize("case", ["equivalent", "energy", "batch", "geometry", "phase"])
def test_equivalent_external_fp32_refresh_keeps_original_task_aliases(tmp_path, case):
    a, ha = make(tmp_path, "a.vasp", [[0, 0, 0], [1, 1, 1]])
    offset = 0.01 if case == "geometry" else 0.000004
    b, hb = make(tmp_path, "b.vasp", [[0, 0, 0], [1 + offset, 1, 1]])
    records = [
        {
            **row(path, digest, "m1", rid),
            "source_task_id": rid,
            "composition": {"Na": 1, "O": 1},
            "phase": "O3",
            "energy_unit": "eV",
            "energy": energy,
        }
        for path, digest, rid, energy in [
            (a, ha, "a", -2.0),
            (b, hb, "b", -1.9 if case == "energy" else -1.999997),
        ]
    ]
    if case == "phase":
        records[1]["phase"] = "P3"
    tasks = [
        {
            "task_id": record["record_id"],
            "structure_id": "S",
            "model_version": "m1",
            "status": "completed",
            "checks_passed": True,
            "converged": True,
            "stage": "relax_and_feature",
            "model_refresh_id": "formal-refresh",
            "config_version": "config-1",
            "source_archive_member": record["record_id"] + ".vasp",
            "external_task_id": record["record_id"],
            "parameters": {"mace_default_dtype": "float32", "mace_head": "target_head"},
            "outputs": {"structure_checksum": record["structure_sha256"]},
        }
        for record in records
    ]
    if case == "batch":
        tasks[1]["model_refresh_id"] = "other-refresh"
    selected, issues, aliases = latest_mlip_records(
        records, tasks, {"m1": 1}, return_aliases=True
    )
    if case == "equivalent":
        assert selected == [records[1]] and not issues and aliases == {"a": "b"}
        assert [r["energy"] for r in records] == [-2.0, -1.999997]
    elif case == "geometry":
        assert selected == records and not issues and not aliases
    else:
        assert not selected and not aliases
        assert issues[0]["reason"] == "ambiguous_same_epoch_latest"


def test_model_epoch_collision_is_rejected(tmp_path):
    import pytest

    a, ha = make(tmp_path, "a.vasp", [[0, 0, 0], [1, 1, 1]])
    with pytest.raises(ValueError, match="duplicate_model_epoch"):
        latest_mlip_records([row(a, ha, "m0", "a")], [], {"m0": 1, "m1": 1})


def test_missing_record_identity_is_reported(tmp_path):
    a, ha = make(tmp_path, "a.vasp", [[0, 0, 0], [1, 1, 1]])
    selected, issues = latest_mlip_records([row(a, ha, "m0", None)], [], {"m0": 1})
    assert not selected and issues[0]["reason"] == "missing_identity_or_model_epoch"


def test_alias_resolution_rejects_cross_structure_and_model():
    import pytest
    from phase_agent.analysis.phase.latest_mlip_lineage import resolve_latest_task_aliases

    source = {
        "record_id": "old",
        "source_task_id": "t",
        "structure_id": "s",
        "source_version": "m1",
        "structure_sha256": "same",
    }
    target = {
        "record_id": "latest",
        "structure_id": "s",
        "source_version": "m1",
        "structure_sha256": "same",
    }
    phases, superseded = resolve_latest_task_aliases([target], [source], {"old": "latest"}, "m1")
    assert phases["t"] == target and superseded == {"t"}
    with pytest.raises(ValueError, match="invalid_latest_record_alias"):
        resolve_latest_task_aliases(
            [{**target, "structure_id": "different"}], [source], {"old": "latest"}, "m1"
        )
    with pytest.raises(ValueError, match="invalid_latest_record_alias"):
        resolve_latest_task_aliases(
            [{**target, "source_version": "other"}], [source], {"old": "latest"}, "m1"
        )


def test_cross_model_same_frame_prediction_keeps_other_old_geometries(tmp_path):
    a, ha = make(tmp_path, "repair.vasp", [[0, 0, 0], [1, 1, 1]])
    b, hb = make(tmp_path, "other.vasp", [[0, 0, 0], [2, 1, 1]])
    old = row(a, ha, "m0", "old")
    other = row(b, hb, "m0", "other")
    corrected = {**row(a, ha, "m1", "new"), "source_task_id": "repair", "energy": -2.2}
    task = {"task_id": "repair", "structure_id": "S", "model_version": "m1",
            "status": "completed", "input_structure_sha256": ha,
            "parameters": {"model_refresh_operation": "predict"}}
    selected, issues = latest_mlip_records([old, corrected, other], [task], {"m0": 1, "m1": 2})
    assert {r["record_id"] for r in selected} == {"new", "other"}
    assert not issues
    assert old["energy"] == -2 and old["model_version"] == "m0"
