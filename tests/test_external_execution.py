import json
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from phase_agent.runtime.codex import external_execution as ex
from phase_agent.tools.remote.transfer_bundle import create_bundle


def test_monitor_increase_preserves_jumps():
    from phase_agent.tools.relax_mc_batch.threshold_transition import reassess_monitor_events

    monitor = dict(final_feature_difference=90, extrapolation_failure=True,
                   failures=[dict(trigger="final", score=90), dict(trigger="force_jump", score=501)])
    report = reassess_monitor_events(monitor, 50, 500)
    assert report["effective_failure_events"] == [monitor["failures"][1]]
    assert len(monitor["failures"]) == 2
    with pytest.raises(ValueError):
        reassess_monitor_events(monitor, 50, 40)


@pytest.mark.parametrize("test_cell", [
    6, 7, 8, 9, 10, 11, 12, 13, 14,
], ids=[
    "train-overlap", "valid-overlap", "disjoint", "changed-poscar", "low-mn",
    "holdout-mixed-precision", "legacy-upgrade", "legacy-rejected", "precision-overlap",
])
def test_training_import_binds_checked_split_and_never_counts_as_new(tmp_path, monkeypatch, test_cell):
    from ase import Atoms
    from ase.io import write
    import numpy as np
    from pymatgen.io.ase import AseAtomsAdaptor
    from pymatgen.io.vasp import Poscar
    from phase_agent.science.training.cumulative_training_records import cumulative_training_records
    from phase_agent.science.training.prepare_main_model import split_for_training
    from tests.test_dft_comparison_csv import add_result

    labels, ready, roles = {}, {}, {}
    training = tmp_path / "training"
    training.mkdir()
    (tmp_path / "dft").mkdir()
    for i, role in enumerate(("ft_train", "ft_valid", "ft_test")):
        key = f"sample-{i}"
        roles[key] = role
        cell = min(test_cell, 8) if role == "ft_test" else 6 + i
        if role == "ft_test" and test_cell == 14:
            cell = 6
        atoms = Atoms("NaMnO", positions=[[0, 0, 0], [1, 1, 1], [2, 2, 2]], cell=[cell] * 3, pbc=True)
        atoms.info.update(candidate_id=key, REF_energy=-8.0)
        atoms.arrays["REF_forces"] = np.zeros((3, 3))
        labels[key] = dict(electronic_converged=True, moments=[0, 3.5, 0], energy=-8.0,
                           forces=atoms.arrays["REF_forces"].tolist(),
                           poscar=str(Poscar(AseAtomsAdaptor.get_structure(atoms))))
        if role == "ft_test" and test_cell in {11, 12, 14}:
            # Pass the geometry comparison, but differ in the split ID bin.
            atoms.positions[0, 0] += cell * 6e-8
        file = training / f"{role}.xyz"
        write(file, atoms, format="extxyz")
        ready[role] = ex.checksum(file)
    (training / "roles.json").write_text(json.dumps(roles))
    (training / "ready.json").write_text(json.dumps(ready))
    manifest = tmp_path / "dft/manifest.csv"
    manifest.write_text("candidate_id,phase,POSCAR\n" + "\n".join(
        f"{key},O3,{ex.digest(labels[key]['poscar'].encode())}" for key in roles
    ))
    if test_cell in {10, 13}:
        labels["sample-0"]["moments"][1] = 0.0
    if test_cell == 9:
        labels["sample-0"]["poscar"] = labels["sample-1"]["poscar"]
    checked = tmp_path / "dft_checks.json"
    checked.write_text(json.dumps(labels))
    archive, checks = tmp_path / "archive.zip", tmp_path / "checks.zip"
    create_bundle(tmp_path, [manifest, *training.iterdir()], archive, kind="results")
    create_bundle(tmp_path, [checked], checks, kind="results",
                  binding={"manifest_sha256": ex.checksum(manifest)})
    roles_sha = ex.checksum(training / "roles.json")
    batches = [{"bundle_id": "b"}, {}, {"sha256": ex.checksum(manifest), "count": 3},
               {"sha256": roles_sha}, {}]
    monkeypatch.setattr(ex, "recovery_status", lambda _: {"batches": batches})
    receipt = dict(archive_sha256=ex.checksum(archive), checks_sha256=ex.checksum(checks),
                   split_sha256=ready, dft=dict(accepted=sorted(roles), rejected=[],
                   scope="training_only", roles_sha256=roles_sha))
    batch = dict(external_execution=receipt, model_version="m1", config_version="c")
    path = tmp_path / "state.json"
    path.write_text(json.dumps(dict(analysis_output_directory=str(tmp_path),
                                  confirmed_config_version="c", pending_tasks=[],
                                  relax_mc_batches={"b": batch})))
    args = SimpleNamespace(state_path=path), "b", archive, checks, ex.checksum(archive), ex.checksum(checks)
    original = path.read_bytes()
    assert ex.review(*args, accept_external=True) == receipt
    if test_cell == 9:
        with pytest.raises(ValueError, match="poscar_binding"):
            ex.review(*args, inherit_ft_train=True, accept_external=True)
        assert path.read_bytes() == original
        return
    if test_cell in {12, 13}:
        from phase_agent.science.dft.spin_acceptance import spin_standard_passed
        from phase_agent.science.training.cumulative_training_records import reserved_holdouts

        manager = SimpleNamespace(data={"system_config": {"is_layered_oxide": False}})
        args[0].chat_handler = SimpleNamespace(workflow_kwargs={"manager": manager})
        # Create the exact receipt and rows the old importer would have written.
        with ZipFile(archive) as z, ZipFile(checks) as c:
            _, _, _, _, rows, held = ex._verified_ft(z, c, batches, manager, inherit=True, legacy=True)
        legacy = dict(operation="inherit_external_ft_train", bundle_id="b",
                      archive_sha256=receipt["archive_sha256"], checks_sha256=receipt["checks_sha256"],
                      data_ids=[rows[0]["data_id"]], holdout_geometry_ids=sorted(held), submitted=False)
        rows[0].update(model_version="m1", external_bundle_id="b", source_sha256=receipt["checks_sha256"])
        assert rows[0]["spin_state_check"]["status"] == "not_applicable"
        assert not spin_standard_passed(rows[0])
        state = json.loads(original)
        state["confirmed_config_version"] = "later-budget"
        state["dft_training_records"] = rows
        state["relax_mc_batches"]["b"]["external_execution"]["training_import"] = legacy
        path.write_text(json.dumps(state))
        before = path.read_bytes()
        with pytest.raises(ValueError, match="holdouts require revalidation"):
            reserved_holdouts(state)
        if test_cell == 13:
            with pytest.raises(ValueError, match="ft_unaccepted_label"):
                ex.review(*args, inherit_ft_train=True, accept_external=True)
            assert path.read_bytes() == before
            return
        preview = ex.review(*args, inherit_ft_train=True)
        assert preview["preview_only"] and preview["holdout_geometry_version"] == 2
        path.write_text(json.dumps(dict(state, pending_tasks=[{"task_id": "pending"}])))
        with pytest.raises(ValueError, match="training_scope"):
            ex.review(*args, inherit_ft_train=True, accept_external=True)
        path.write_bytes(before)
        assert set(preview["holdout_geometry_ids"]) > set(held)
        assert path.read_bytes() == before
        state["dft_training_records"][0]["energy"] += 1
        path.write_text(json.dumps(state))
        with pytest.raises(ValueError, match="training_import_changed"):
            ex.review(*args, inherit_ft_train=True, accept_external=True)
        path.write_bytes(before)
        upgraded = ex.review(*args, inherit_ft_train=True, accept_external=True)
        saved = json.loads(path.read_bytes())
        current = saved["relax_mc_batches"]["b"]["external_execution"]
        assert current["legacy_training_import"] == legacy
        assert current["legacy_ft_spin_evidence"][rows[0]["data_id"]]["spin_state_check"]["status"] == "not_applicable"
        assert cumulative_training_records(saved)[0]["spin_state_check"]["status"] == "passed"
        assert ex.review(*args, inherit_ft_train=True, accept_external=True) == upgraded
        return
    if test_cell == 10:
        manager = SimpleNamespace(data={"system_config": {"is_layered_oxide": False}})
        args[0].chat_handler = SimpleNamespace(workflow_kwargs={"manager": manager})
        with pytest.raises(ValueError, match="ft_unaccepted_label"):
            ex.review(*args, inherit_ft_train=True, accept_external=True)
        assert path.read_bytes() == original
        return
    if test_cell in {6, 7, 14}:
        with ZipFile(archive) as z, ZipFile(checks) as c, pytest.raises(ValueError, match="ft_holdout_overlap"):
            ex.heldout(z, c, batches, "foundation")
        with pytest.raises(ValueError, match="ft_holdout_overlap"):
            ex.review(*args, inherit_ft_train=True, accept_external=True)
        assert path.read_bytes() == original
        return
    assert ex.review(*args, inherit_ft_train=True)["preview_only"]
    system = {"is_layered_oxide": False, "dft_magnetic_abs_ranges": {"Na": [1, 2]}}
    manager = SimpleNamespace(data={"system_config": system})
    args[0].chat_handler = SimpleNamespace(workflow_kwargs={"manager": manager})
    with pytest.raises(ValueError, match="ft_unaccepted_label"):
        ex.review(*args, inherit_ft_train=True, accept_external=True)
    assert path.read_bytes() == original
    system["dft_magnetic_abs_ranges"]["Na"] = [0, 0.1]
    path.write_text(json.dumps(dict(json.loads(original), confirmed_config_version="other")))
    with pytest.raises(ValueError, match="training_scope"):
        ex.review(*args, inherit_ft_train=True, accept_external=True)
    path.write_bytes(original)
    preview = ex.review(*args, inherit_ft_train=True)
    assert preview["preview_only"] and len(preview["data_ids"]) == 1
    assert len(preview["holdout_geometry_ids"]) == (3 if test_cell == 11 else 2)
    assert path.read_bytes() == original
    imported = ex.review(*args, inherit_ft_train=True, accept_external=True)
    after = path.read_bytes()
    assert ex.review(*args, inherit_ft_train=True, accept_external=True) == imported
    assert path.read_bytes() == after
    state = json.loads(after)
    assert not state.get("new_dft_records") and not state.get("dft_dataset_records")
    changed = json.loads(after)
    changed["dft_training_records"][0]["energy"] += 1
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="training_import_changed"):
        ex.review(*args, inherit_ft_train=True, accept_external=True)
    rows = cumulative_training_records(state)
    assert [(r["candidate_id"], r["is_current_round"]) for r in rows] == [("sample-0", False)]
    assert rows[0]["magnetic_check"]["expected_abs_ranges"]["Na"] == [0, 0.1]
    assert rows[0]["spin_state_check"]["status"] == "passed"
    for i in range(5):
        add_result(state, task_id=f"local-{i}", cell=5 + i / 20)
    splits, rejected = split_for_training(cumulative_training_records(state), {})
    assert not rejected
    assert imported["data_ids"][0] in {r["data_id"] for _, _, r in splits["train"]}
    with pytest.raises(ValueError, match="training_parent"):
        ex.review(*args, inherit_ft_train=True, project_initial_search=True, accept_external=True)


def test_verified_mixed_batch_settles_only_registered_work_and_rejects_collisions():
    from phase_agent.tools.state.reconcile_task_results import (
        reconcile_task_results,
        reconcile_verified_batch,
    )

    booked = {"task_id": "r", "task_key": "relax", "status": "pending"}
    initial = {
        "tasks": [booked],
        "budget_reservations": {"relax": {"status": "reserved", "reserved_cost": 4}},
    }
    returned = dict(booked, status="completed", actual_cost=2)
    outside = {"task_id": "m", "task_key": "mc", "status": "completed", "actual_cost": 7}
    results = [returned, outside]
    state = reconcile_verified_batch(initial, results, external_ids={"m"})
    assert state["budget_usage"]["actual_total_relative_cost"] == 2
    assert state["tasks"][1]["budget_accounting_status"] == "external_no_project_reservation"
    assert state["processed_task_ids"] == ["r", "m"]
    assert state.get("feedback_processed_task_ids", []) == []
    again = reconcile_task_results(state, results)
    assert all(row["status"] == "already_processed" for row in again["reconciled"])
    assert again["state"]["budget_usage"] == state["budget_usage"]
    assert len(again["state"]["tasks"]) == 2

    with pytest.raises(ValueError, match="reservation"):
        reconcile_verified_batch(dict(initial, budget_reservations={}), results, external_ids={"m"})
    with pytest.raises(ValueError, match="origin"):
        reconcile_verified_batch(initial, [returned], external_ids={"r"})
    with pytest.raises(ValueError, match="origin"):
        reconcile_verified_batch(initial, [dict(outside, task_key="relax")], external_ids={"m"})
    with pytest.raises(ValueError, match="identity"):
        reconcile_verified_batch(initial, [returned, returned])
    with pytest.raises(ValueError, match="reconciliation"):
        reconcile_verified_batch(initial, [returned, dict(outside, status="pending")], external_ids={"m"})
    assert initial["tasks"] == [booked] and booked["status"] == "pending"
    assert initial["budget_reservations"]["relax"]["status"] == "reserved"


def test_split_execution_requires_exact_hash_and_explicit_acceptance(tmp_path, monkeypatch):
    path = tmp_path / "state.json"
    state = dict(active_model_version="base", active_model=dict(version="base", model_sha256="h",
                 relax_parameters={}, mc_parameters={}, collapse_monitor={}),
                 analysis_output_directory=str(tmp_path), tasks=[], pending_tasks=[],
                 relax_mc_batches={"b": {"status": "prepared"}})
    path.write_text(json.dumps(state))
    source = tmp_path / "x.json"
    source.write_text("{}")
    archive = tmp_path / "data.zip"
    create_bundle(tmp_path, [source], archive, kind="results")
    ctl = SimpleNamespace(state_path=path)
    sha = ex.checksum(archive)
    monkeypatch.setattr(ex, "recovery_status", lambda _: dict(batches=[
        dict(bundle_id="b"), {}, {}, {}, dict(warning_threshold=100)]))
    with pytest.raises(ValueError, match="hash"):
        ex.review(ctl, "b", archive, archive, "bad", sha)
    with pytest.raises(ValueError, match="mode"):
        ex.review(ctl, "b", archive, archive, sha, sha, accept_external="false")
    monkeypatch.setattr(ex, "ZipFile", lambda _: SimpleZip())
    monkeypatch.setattr(ex, "recovery_status", lambda _: dict(batches=[
        dict(bundle_id="b"), *[dict(sha256=ex.digest(b"data"), warning_threshold=100)] * 4]))
    monkeypatch.setattr(ex, "collect", lambda state,*_: state)
    monkeypatch.setattr(ex, "heldout", lambda *_: ([dict(path="/models/A.model", sha256="h2")],
                        {}, 1, 3, {"ft_test": "t"}, {}))
    monkeypatch.setattr(ex, "refresh", lambda *_: {"formal_refresh": False})
    assert ex.review(ctl, "b", archive, archive, sha, sha)["preview_only"]
    assert json.loads(path.read_text()) == state
    result = ex.review(ctl, "b", archive, archive, sha, sha, accept_external=True)
    after = json.loads(path.read_text(encoding="utf8"))
    assert after["relax_mc_batches"]["b"]["status"] == "failed"
    assert after["active_model_version"] == "base"
    candidate = after["candidate_models"][result["candidate"]]
    assert candidate["model"]["version"] == result["candidate"]
    assert candidate["external_source"] == {"bundle_id": "b", "archive_sha256": sha, "checks_sha256": sha}
    assert candidate["model"]["training_provenance_complete"] is False
    assert not after.get("remote_finetune_jobs")
    assert candidate["validation"]["independent_test_completed"] is False
    from phase_agent.tools.state.training_pending_validation import candidate_review_error

    switch = {"action": "ACTIVATE_CANDIDATE_MODEL", "candidate_model_version": result["candidate"]}
    assert candidate_review_error(after, switch, verify_artifacts=True) is None
    candidate["external_source"]["checks_sha256"] = "wrong"
    assert candidate_review_error(after, switch) == "candidate_training_source_mismatch"
    assert "commit" not in ex.review(ctl, "b", archive, archive, sha, sha, accept_external=True)
    monkeypatch.setattr(ex, "project_search", lambda *_: {"entries": 2})
    before = path.read_bytes()
    assert ex.review(ctl, "b", archive, archive, sha, sha, project_initial_search=True)["preview_only"]
    assert path.read_bytes() == before
    assert ex.review(ctl, "b", archive, archive, sha, sha, project_initial_search=True,
                     accept_external=True) == {"entries": 2}
    assert json.loads(path.read_bytes())["active_model_version"] == "base"


class SimpleZip:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def read(self, name):
        return b"data"


def test_failed_controller_projects_only_bound_frames_with_verified_quality(tmp_path, monkeypatch):
    import csv
    import io
    from pymatgen.core import Lattice, Structure
    from pymatgen.io.vasp import Poscar
    from phase_agent.science.structures import identify_layered_phase_fast as classifier

    monkeypatch.setattr(classifier, "identify_layered_phase_fast", lambda _: {"phase": "O3"})
    root = tmp_path / "analysis"
    root.mkdir()
    table = root / "points.csv"
    table.write_text("record_id,energy_per_O2,phase,is_stable\nA,-5,O1,True\n"
                     "B,-6,O3,True\nC,-4,O3,False\n")
    request = {"steps": [{"files": {"phase_diagram.csv": table.name}}],
               "checksums": {table.name: ex.checksum(table)}}
    meta = tmp_path / ".phase/analysis/external_recovery.json"
    meta.parent.mkdir(parents=True)
    meta.write_text(json.dumps({"request": request}))
    state = {
        "analysis_output_directory": str(root), "phase_diagrams": {}, "phase_records": [],
        "active_model_version": "m", "confirmed_config_version": "c",
        "confirmed_config": {"system": {"species": {"mobile": ["Na"]},
            "boundary": {"P": {"at_x": {"0": ["O1"], "1": ["O3"]}, "intermediate": ["O3"]}}}},
        "relax_mc_batches": {"b": {"status": "failed", "model_version": "m", "config_version": "c"}},
        "processed_task_ids": ["r", "mc", "bad", "other"],
        "tasks": [{"task_id": "other", "stage": "deep_search", "status": "completed"}],
    }
    rows = io.StringIO()
    writer = csv.writer(rows)
    writer.writerow(["id", "task", "source", "phase", "sha", "energy", "composition", "check"])
    archive = tmp_path / "evidence.zip"
    with ZipFile(archive, "w") as z:
        z.writestr("mc/tasks.csv", "task\nmc\n")
        z.writestr("refresh/manifest.csv", "id\nA\nB\nC\n")
        for key, tid, energy in [("A", "r", -5), ("B", "mc", -6), ("C", "bad", -4)]:
            mc = tid == "mc"
            species = ["Co", "O", "O"] + ([] if key == "A" else ["Na"])
            structure = Structure(Lattice.cubic(4 if key != "C" else 5), species,
                                  [[i / 4] * 3 for i in range(len(species))])
            data = str(Poscar(structure)).encode()
            sha = ex.digest(data)
            path = "parent/B.vasp" if mc else f"recovered_relax/t-{tid}/initial_relaxed.vasp"
            z.writestr(path, data)
            writer.writerow([key, tid if mc else "t-" + tid, "MC" if mc else "Relax",
                             "O1" if key == "A" else "O3", sha, energy,
                             json.dumps(structure.composition.as_dict()), "reviewed"])
            state["tasks"].append(dict(
                task_id=tid, structure_id="original-" + tid, branch_id="br", status="completed",
                stage="deep_search" if mc else "relax_and_feature", relax_mc_bundle_id="b",
                model_version="m", config_version="c", converged=tid != "bad",
                outputs=dict(energy=energy, structure_checksum=sha, optimizer_converged=tid != "bad",
                             relaxation_observations=[dict(structure_checksum=sha, energy=energy)]),
            ))
        z.writestr("parent/merged.csv", rows.getvalue())
    from copy import deepcopy

    with ZipFile(archive) as z:
        tampered = deepcopy(state)
        tampered["tasks"][2]["outputs"]["relaxation_observations"][0]["energy"] += 1
        with pytest.raises(ValueError, match="parent_mc"):
            ex.project_search(tampered, "b", z)
        result = ex.project_search(state, "b", z)
    assert result["entries"] == 2
    assert set(result["reviewed_task_ids"]) == {"r", "mc", "bad"}
    assert state["relax_mc_batches"]["b"]["status"] == "failed"
    assert set(state["feedback_processed_task_ids"]) == {"r", "mc", "bad"}
    a, b, rejected = state["phase_records"]
    assert (a["structure_id"], a["source_structure_id"]) == ("A", "original-r")
    assert b["source_task_id"] == "mc" and b["exploration_only"]
    assert rejected["checks_passed"] is False


@pytest.mark.parametrize("bound", [False, True])
def test_only_review_legacy_disposition(monkeypatch, bound):
    from phase_agent.runtime.codex import formal_trial_replay
    monkeypatch.setattr(formal_trial_replay, "_diagram",
                        lambda *_: dict(version="new", entries=[1]))
    prior = dict(initial_search=dict(model="m", version="old"))
    task = dict(stage="relax_and_feature", model_version="m", converged=True,
                checks_passed=False, result_disposition="excluded_extrapolation_failure",
                relaxation_quality=dict(reason="extrapolation_failure", status="rejected"),
                outputs=dict(optimizer_converged=True, relaxation_observation=dict(
                    monitor_complete=True, extrapolation_failure=True),
                    extrapolation_monitor=dict(feature_difference_threshold=50,
                        final_feature_difference=91, extrapolation_failure=True,
                        failures=[dict(trigger="final", score=91)])))
    state = dict(active_model_version="m", phase_diagrams=dict(mlip=dict(version="old")),
                 pending_tasks=[], analysis_output_directory="test", tasks=[task,
                 dict(stage="deep_search", outputs=dict(feature_difference_threshold=500))])
    if bound:
        prior["initial_search"]["reviewed_task_ids"] = ["r", "mc"]
        state["feedback_processed_task_ids"] = ["r", "mc", "unrelated"]
        for tid, row in zip(["r", "mc"], state["tasks"]):
            row.update(task_id=tid, model_version="m", status="completed")
        state["tasks"].append({"task_id": "unrelated", "stage": "deep_search"})
    with pytest.raises(ValueError, match="mc_threshold"):
        ex.reassess_search(state, prior, None, None, 600, False)
    assert ex.reassess_search(state, prior, None, None, 500, False)["changed"] == 1
    assert task["checks_passed"] and "result_disposition" not in task
    assert task["external_threshold_review"]["original_monitor"]["extrapolation_failure"]


def test_refresh_requires_exact_exclusions(tmp_path):
    p = tmp_path / "batch.zip"
    with ZipFile(p, "w") as z:
        z.writestr("refresh/manifest.csv", "id\na\n")
        z.writestr("parent/merged.csv", "id,source,sha\na,MC," + ex.digest(b"a"))
        z.writestr("parent/a.vasp", b"a")
        z.writestr("refresh/results.json", json.dumps([dict(id="a", status="unconverged",
                   model_sha256="h", head="target_head", structure_sha256=ex.digest(b"a"))]))
    with ZipFile(p) as z:
        with pytest.raises(ValueError, match="exclusions"):
            ex.refresh(z, dict(count=1, accepted=1, excluded=[]), dict(sha256="h"))

