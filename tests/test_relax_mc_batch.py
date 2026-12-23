"""Portable composition tests: fake scientific executors/Slurm only, no real jobs."""

from copy import deepcopy
from pathlib import Path
import json
import shutil
import zipfile
import pytest
from pymatgen.core import Structure, Lattice

from phase_agent.persistence.ledger.phase_data_manager import PhaseDataManager
from phase_agent.configuration.defaults.default_layered_search_config import (
    default_layered_search_config,
)
from phase_agent.tools.relax_mc_batch.plan import attach_preview, diagnose
from phase_agent.tools.relax_mc_batch.prepare import prepare_batch
from phase_agent.tools.relax_mc_batch.run import run_batch
from phase_agent.tools.relax_mc_batch.results import import_results, inspect_archive
from phase_agent.tools.relax_mc_batch.files import read, write, rebase
from phase_agent.tools.remote.integrity import file_checksum


@pytest.fixture
def tmp_path(tmp_path_factory):
    # Real deployment uses a short HPC root. Avoid pytest's long function names
    # pushing existing nested worker artifacts above Windows' 260-char limit.
    return tmp_path_factory.mktemp("r")


def fixture(root, count=13, single_x=False):
    root.mkdir(parents=True, exist_ok=True)
    manager = PhaseDataManager({"P": ["O3"], "H": {"max_det": 100}, "TM_ratio": {"Fe": 1}})
    add_synthetic_branches(root, manager, count, single_x=single_x)
    model = root / "fake.model"
    model.write_text("fake weights; no MACE load")
    config = default_layered_search_config()
    config["mlip"].update(name="m1", version="m1", model_path=str(model))
    config["upload_batches_directory"] = str(root / "uploads")
    config["bohb"]["relax_structures_per_branch"] = 1
    config.pop("ledger_path", None)
    config["supercomputer"]["batch_sizes"].update(relax_and_feature=5, deep_search=5)
    state = {
        "active_model_version": "m1",
        "confirmed_config_version": "v1",
        "dedup_gate": {"status": "ready"},
        "tasks": [],
    }
    context = {
        "effective_config": config,
        "manager": manager,
        "event_state": state,
        "config_version": "v1",
        "phase_references": {
            "O3": str(root / ("full2.vasp" if count > 2 else f"full{count - 1}.vasp"))
        },
    }
    action = {
        "tool": "prepare_local_batch_files",
        "operation": "prepare_relax_mc_batch",
        "task_key": "pack",
        "target_ids": list(manager.data["branches"]),
        "parameters": {"mode": "relax_mc_inputs"},
        "reason": "user requested optional batch",
        "budget": 0,
    }
    return manager, state, config, context, action


def add_synthetic_branches(root, manager, count, *, single_x=False):
    root.mkdir(parents=True, exist_ok=True)
    start = len(manager.data["branches"])
    for i in range(count):
        # Small physical files, deliberately fake model calculations below.
        # Keep both endpoints but give the remaining branches a Na/vacancy pair.
        n_na = 1 if single_x or i != 2 else 2
        if not single_x and i == 0:
            n_na = 0
        species = ["Fe", "Fe", "O", "O", "O", "O"] + ["Na"] * n_na
        structure = Structure(
            Lattice.cubic(10 + start * 0.1), species, [[0.1 + i * 0.08, 0.2, 0.3] for i in range(len(species))]
        )
        path = root / f"s{i}.vasp"
        structure.to(filename=path, fmt="poscar")
        full = root / f"full{i}.vasp"
        structure.to(filename=full, fmt="poscar")
        bid = manager.add_branch(
            P="O3",
            H=[[start + i + 1, 0, 0], [0, 1, 0], [0, 0, 1]],
            x=n_na / 2,
            T=["Fe"] * 2,
            composition=structure.composition.as_dict(),
        )
        sid = manager.add_structure(
            branch_id=bid,
            arrangement={"i": i},
            composition=structure.composition.as_dict(),
            source_path=path,
            metadata={"initialization_method": "electrostatic_top10_random3_layer_occupied"},
        )
        manager.data["structures"][sid]["full_na_structure_path"] = str(full)


def package(root, **kwargs):
    manager, state, config, context, action = fixture(root, **kwargs)
    action = attach_preview(action, state, context, config)
    result = prepare_batch(action=action, context=context)
    assert result["status"] == "prepared" and result["submitted"] is False
    return manager, state, config, context, action, result


def fake_executor(monkeypatch, *, fail_relax=False, fail_mc=False):
    from phase_agent.analysis.phase import ensure_phase_identification as phase_module

    def identify(task, manager, **kwargs):
        task = deepcopy(task)
        task.update(actual_phase="O3", phase_identification_status="identified")
        digest = file_checksum(task["outputs"]["structure_path"])
        task["outputs"].update(
            actual_phase="O3",
            phase_identification={
                "status": "identified",
                "phase": "O3",
                "structure_sha256": digest,
            },
        )
        return task

    monkeypatch.setattr(phase_module, "identify_result_phase", identify)
    from phase_agent.analysis.phase import build_composition_hull_entries as hull_module

    monkeypatch.setattr(
        hull_module,
        "check_na_layer_uniformity",
        lambda *a, **kw: {"uniform": True, "status": "uniform", "rule": "fake-test"},
    )
    from phase_agent.science.qbc import remote_dft_sampling

    def fake_features(atoms, **kwargs):
        import numpy as np

        return np.array([[len(frame), *frame.positions[0]] for frame in atoms])

    monkeypatch.setattr(remote_dft_sampling, "extract_mace_omat_l1_l2_features", fake_features)
    calls = []

    def execute(batch, state, manager):
        results = []
        for tid in batch["task_ids"]:
            task = next(t for t in state["tasks"] if t["task_id"] == tid)
            worker = read(task["input_path"])
            task = {
                **task,
                **{key: worker[key] for key in ("protocol_version", "input_file_version")},
            }
            calls.append((task["stage"], task.get("segment_index"), task.get("max_mc_steps")))
            output_dir = Path(task["result_path"]).parent
            output_dir.mkdir(parents=True, exist_ok=True)
            source = Path(task["structure_path"])
            geometry = output_dir / "final.vasp"
            shutil.copy2(source, geometry)
            synthetic = Structure.from_file(geometry)
            if task["stage"] == "deep_search":
                oxygen_index = next(
                    i for i, site in enumerate(synthetic) if site.specie.symbol == "O"
                )
                synthetic.translate_sites([oxygen_index], [0, 0, 0.001], frac_coords=True)
                synthetic.to(filename=geometry, fmt="poscar")
            trajectory_frame = synthetic.copy()
            trajectory_frame.translate_sites([0], [0.002, 0, 0], frac_coords=True)
            write(output_dir / "initial_relax_traj.json", [{"structure": trajectory_frame.as_dict()}])
            composition = synthetic.composition.as_dict()
            atoms = sum(composition.values())
            steps = task.get("max_mc_steps")
            segment = task.get("segment_index", -1)
            energy_per_atom = -5 - (segment + 1) * 0.006
            payload = {
                **deepcopy(task),
                "status": "failed"
                if (fail_relax and task["stage"] == "relax_and_feature")
                or (fail_mc and task["stage"] == "deep_search")
                else "completed",
                "result_path": str(geometry),
                "converged": True,
                "actual_mc_steps": steps,
                "stop_reason": "max_steps",
                "outputs": {
                    "structure_path": str(geometry),
                    "energy": energy_per_atom * atoms,
                    "energy_per_atom": energy_per_atom,
                    "energy_unit": "eV",
                    "composition": composition,
                    "relax_stopped_normally": True,
                    "mlip_version": task["model_version"],
                    "qbc": {"status": "completed", "energy_per_atom_std": 0.01},
                },
            }
            write(output_dir / "result.json", payload)
            marker = {
                k: payload.get(k)
                for k in (
                    "task_id",
                    "task_key",
                    "batch_id",
                    "config_version",
                    "model_version",
                    "task_checksum",
                    "protocol_version",
                    "input_file_version",
                    "status",
                )
            }
            marker["result_checksum"] = file_checksum(output_dir / "result.json")
            write(output_dir / "task.finished.json", marker)
            results.append(payload)
        return results

    return execute, calls


def test_preview_diagnosis_workload_and_complete_portable_inventory(tmp_path):
    manager, state, config, context, action, result = package(tmp_path)
    plan = action["parameters"]["relax_mc_preview"]
    assert plan["bootstrap_first_mc"] is True
    assert len(plan["diagnosis"]["Na_contents"]) == 3
    assert plan["workload"]["relax_structure_tasks"] == 13
    assert plan["workload"]["gpu_jobs_upper_by_wave"] == [4, 3, 3, 3]
    assert plan["workload"]["mc_step_upper"] == 5500
    assert plan["workload"]["max_concurrent_jobs"] == 4
    assert plan["workload"]["submission_policy"] == "phase_dependencies"
    assert plan["workload"]["coordinator_jobs"] == 0
    with zipfile.ZipFile(result["upload_archive"]) as archive:
        names = archive.namelist()
        assert "batch.json" in names and "submit_all.sh" in names
        manifest = json.loads(archive.read("batch.json"))
        assert manifest["dft_sampling_policy"] == "gs_dft_trajectory_direct_v1"
        assert manifest["prepare_dft_on_remote"] is False
        assert manifest["config"]["mlip"]["mc_parameters"]["save_relax_traj"] is True
        assert manifest["config"]["mlip"]["relax_parameters"]["save_relax_traj"] is True
        assert any(p.startswith("runtime/phase_agent/science/mc/") for p in names)
        assert "runtime/phase_agent/tools/relax_mc_batch/dependencies.py" in names
        assert any(p.startswith("runtime/mc_backend/mlip_kit/layered_mc/") for p in names)
        assert sum(p.startswith("inputs/") for p in names) == len(
            {entry["sha256"] for entry in plan["inputs"]}
        )
        assert not any(p.endswith(".model") for p in names)
        runtime = [p for p in names if p.startswith("runtime/phase_agent/")]
        assert not any(p.endswith(("/README.md", ".pyw", ".code-workspace")) for p in runtime)
    script = Path(result["script_path"]).read_text()
    assert script.index("#SBATCH") < script.index("set -e")
    assert "--gres" not in script and "--partition=p1" in script
    assert state["tasks"] == [] and len(result["state"]["tasks"]) == 13


def test_missing_files_duplicate_tasks_and_stale_approval_are_blocked(tmp_path):
    manager, state, config, context, action = fixture(tmp_path)
    action = attach_preview(action, state, context, config)
    source = Path(next(iter(manager.data["structures"].values()))["source_path"])
    source.write_text(source.read_text() + "\n")
    assert prepare_batch(action=action, context=context)["status"] == "awaiting_approval"
    assert not (tmp_path / "uploads").exists()
    source.unlink()
    with pytest.raises(ValueError, match="missing_structure"):
        diagnose(action["target_ids"], state, manager, config, "v1")


def test_history_relax_mc_does_not_open_archive_or_bundle_dft(tmp_path):
    _, state, config, context, action = fixture(tmp_path)
    config["history_dft"].update(
        enabled=True, manifest=str(tmp_path / "missing.json"),
        system_id="Na-Fe-O", protocol_id="test",
    )
    for stage in ("dft_single_point", "dft_relax"):
        config["budgets"]["stage_limits"][stage]["max_tasks"] = 0
    action["parameters"]["bundle_post_mc_dft"] = True
    with pytest.raises(ValueError, match="history_only_dft_disallows_bundled_dft"):
        attach_preview(action, state, context, config)
    del action["parameters"]["bundle_post_mc_dft"]
    result = prepare_batch(action=attach_preview(action, state, context, config), context=context)
    assert result["status"] == "prepared" and result["submitted"] is False
    assert "history_dft_diagnostic" not in result["state"]
    assert "history_dft_initial_batch" not in result["state"]
    assert result["state"]["tasks"]
    assert not any(
        task["stage"] in {"dft_relax", "dft_single_point"} for task in result["state"]["tasks"]
    )


def test_relax_builds_hull_before_three_mc_waves_and_safe_resume(tmp_path, monkeypatch):
    manager, state, config, context, action, result = package(tmp_path)
    execute, calls = fake_executor(monkeypatch)
    outcome = run_batch(result["directory"], submit=True, batch_executor=execute)
    assert outcome["status"] == "completed", outcome
    assert len(calls) == 46
    with zipfile.ZipFile(outcome["archive"]) as archive:
        selected = json.loads(archive.read("dft_sampling_result.json"))
        assert selected["sampling_method"] == "direct"
        assert set(selected["trajectory_sources"]) == {"relax_trajectory", "mc_trajectory"}
        assert not any("initial_relax_traj" in name for name in archive.namelist())
    assert {step for stage, index, step in calls if stage == "deep_search" and index == 0} == {100}
    assert {step for stage, index, step in calls if stage == "deep_search" and index in (1, 2)} == {
        200
    }
    report = inspect_archive(outcome["archive"])
    assert report["summary"]["completed_mc_waves"] == [0, 1, 2]
    assert report["summary"]["gpu_job_count"] == sum(
        action["parameters"]["relax_mc_preview"]["workload"]["gpu_jobs_upper_by_wave"]
    )
    assert report["candidate_pool"]["branch_candidates"]
    remote = read(Path(result["directory"]) / "workflow_state.json")
    assert remote["phase_diagrams"]["mlip"]["status"] == "completed"
    assert all(
        r["relaxed_ehull"] is not None
        for r in remote["tasks"]
        if r.get("stage") == "deep_search" and r["segment_index"] == 0
    )
    rerun = run_batch(result["directory"], submit=True, batch_executor=execute)
    assert rerun["status"] == "completed" and len(calls) == 46


def test_missing_hull_endpoints_pause_before_first_mc(tmp_path, monkeypatch):
    *_, result = package(tmp_path, single_x=True)
    execute, calls = fake_executor(monkeypatch)
    outcome = run_batch(result["directory"], submit=True, batch_executor=execute)
    assert outcome["status"] == "paused", outcome
    assert len(calls) == 13
    report = inspect_archive(outcome["archive"])
    assert report["summary"]["completed_mc_waves"] == []
    assert report["summary"]["reason"] == "insufficient_Na_endpoints"


def test_remote_dry_run_never_executes_or_submits(tmp_path, monkeypatch):
    *_, result = package(tmp_path)

    def forbidden(*args, **kwargs):
        raise AssertionError("dry-run executed a task")

    import subprocess

    monkeypatch.setattr(subprocess, "run", forbidden)
    dry = run_batch(result["directory"], submit=True, dry_run=True, batch_executor=forbidden)
    assert dry["status"] == "planned_only" and dry["submitted"] is False
    assert not (Path(result["directory"]) / "workflow_state.json").exists()


def test_model_missing_and_input_corruption_submit_no_children(tmp_path, monkeypatch):
    *_, result = package(tmp_path)
    Path(tmp_path / "fake.model").unlink()
    execute, calls = fake_executor(monkeypatch)
    outcome = run_batch(result["directory"], submit=True, batch_executor=execute)
    assert outcome["status"] == "failed" and calls == []
    assert "remote_model_not_found" in outcome["reason"]
    initial = next((Path(result["directory"]) / "inputs").glob("*.vasp"))
    initial.write_text(initial.read_text() + "\n")
    with pytest.raises(ValueError, match="input_package_integrity_failed"):
        run_batch(result["directory"], submit=True, batch_executor=execute)
    assert calls == []


def test_later_round_legacy_direct_imports_only_calculations(tmp_path, monkeypatch):
    _, _, _, context, _, result = package(tmp_path, count=3)
    execute, _ = fake_executor(monkeypatch)
    outcome = run_batch(result["directory"], submit=True, batch_executor=execute)
    returned = Path(result["expected_results_archive"])
    returned.parent.mkdir(exist_ok=True)
    shutil.copy2(outcome["archive"], returned)
    state = result["state"]
    state["upload_layout"]["scientific_epochs"] = {"m1": 1}
    monkeypatch.setattr(
        "phase_agent.science.qbc.remote_dft_sampling.verify_remote_dft_sampling",
        lambda *args, **kwargs: pytest.fail("obsolete DIRECT picks must not be consumed"),
    )
    batch_id = result["bundle_id"]
    imported = import_results(
        action={"parameters": {"bundle_id": batch_id}},
        context={**context, "event_state": state},
    )["state"]
    record = imported["relax_mc_batches"][batch_id]
    assert record["formal_recovery_status"] == "accepted"
    assert record["remote_dft_sampling"]["status"] == "requires_resampling"
    assert not imported.get("active_dft_sampling")
    assert not imported.get("qbc_candidates")


def test_return_import_rebases_results_preserves_ledger_and_is_idempotent(tmp_path, monkeypatch):
    manager, state, config, context, action, result = package(tmp_path)
    config["phase_diagram_directory"] = str(tmp_path / "analysis")
    original_execute, calls = fake_executor(monkeypatch)

    def execute(batch, state, manager):
        rows = original_execute(batch, state, manager)
        for row in rows:
            task = next(t for t in state["tasks"] if t["task_id"] == row["task_id"])
            worker = Path(task["input_path"]).parent
            (worker / "pool").mkdir(exist_ok=True)
            name = "unused_pool_candidate.vasp"
            shutil.copyfile(row["outputs"]["structure_path"], worker / "pool" / name)
            row["outputs"]["pool_summary"] = [
                {"structure_file": name, "energy_mean_per_atom": -4.0}
            ]
            out = Path(task["result_path"]).parent
            write(out / "result.json", row)
            marker = read(out / "task.finished.json")
            marker["result_checksum"] = file_checksum(out / "result.json")
            write(out / "task.finished.json", marker)
        return rows

    outcome = run_batch(result["directory"], submit=True, batch_executor=execute)
    with zipfile.ZipFile(outcome["archive"]) as archive:
        assert not any("unused_pool_candidate" in name for name in archive.namelist())
        assert json.loads(archive.read("candidate_pool.json"))["mc_pool"] == []
        assert all(
            t["outputs"]["pool_summary"]
            for t in json.loads(archive.read("workflow_state.json"))["tasks"]
        )
    returned = Path(result["expected_results_archive"])
    returned.parent.mkdir(exist_ok=True)
    shutil.copy2(outcome["archive"], returned)
    imported = import_results(
        action={"parameters": {"bundle_id": result["bundle_id"]}},
        context={**context, "event_state": result["state"]},
    )
    assert imported["status"] == "completed"
    assert len(imported["state"]["tasks"]) == 46
    assert imported["state"]["phase_diagrams"]["mlip"]["status"] == "completed"
    binding = imported["state"]["active_dft_sampling"]
    assert binding["bundle_id"] == result["bundle_id"]
    assert binding["hull_version"] == imported["state"]["phase_diagrams"]["mlip"]["version"]
    assert imported["state"]["qbc_candidates"]
    assert all(Path(r["structure_path"]).is_file() for r in imported["state"]["qbc_candidates"])
    assert len(manager.data["branches"]) == 13 and len(manager.data["structures"]) == 13
    analysis = imported["state"]["relax_mc_batches"][result["bundle_id"]]["phase_analysis"]
    assert analysis["status"] == "completed", analysis
    artifacts = [*analysis["plot_paths"], analysis["markdown_path"], analysis["review_report_path"]]
    assert all(Path(path).is_file() for path in artifacts)
    timestamps = {path: Path(path).stat().st_mtime_ns for path in artifacts}
    repeated = import_results(
        action={"parameters": {"bundle_id": result["bundle_id"]}},
        context={**context, "event_state": imported["state"]},
    )
    assert repeated["status"] == "already_imported"
    assert repeated["state"]["active_dft_sampling"] == binding
    assert repeated["state"]["relax_mc_batches"][result["bundle_id"]]["phase_analysis"] == analysis
    assert timestamps == {path: Path(path).stat().st_mtime_ns for path in artifacts}


def test_prior_model_hull_is_carried_and_model_mismatch_is_rejected(tmp_path):
    manager, state, config, context, action = fixture(tmp_path)
    sid = next(iter(manager.data["structures"]))
    record = {
        "structure_id": sid,
        "structure_path": manager.data["structures"][sid]["source_path"],
        "energy_method": "mlip",
        "model_version": "m1",
        "status": "completed",
        "phase_identification_status": "identified",
        "energy": -40,
        "energy_unit": "eV",
        "composition": manager.data["structures"][sid]["composition"],
        "phase": "O3",
    }
    state["phase_records"] = [record]
    plan = diagnose(
        action["target_ids"],
        state,
        manager,
        config,
        "v1",
        phase_references=context["phase_references"],
    )
    assert not plan["bootstrap_first_mc"] and plan["history_records"] == [record]
    assert any(row["kind"] == "history_geometry" for row in plan["inputs"])
    state["phase_diagrams"] = {"mlip": {"entries": [record], "model_version": "old"}}
    with pytest.raises(ValueError, match="existing_phase_diagram_model_mismatch"):
        diagnose(action["target_ids"], state, manager, config, "v1")


def test_failure_does_not_overwrite_submission_receipt_checkpoint(tmp_path, monkeypatch):
    *_, result = package(tmp_path)
    from phase_agent.tools.relax_mc_batch import run as module

    def uncertain(root, state, manager, *args, **kwargs):
        current = deepcopy(state)
        current["slurm_batches"] = [
            {"batch_id": "b", "submission_state": "submitting", "task_ids": []}
        ]
        module.checkpoint(root, current, manager)
        raise RuntimeError("submission_receipt_uncertain")

    from phase_agent.tools.relax_mc_batch import dependencies

    monkeypatch.setattr(dependencies, "prepare_wave", uncertain)
    outcome = run_batch(result["directory"], submit=True)
    assert outcome["status"] == "failed"
    saved = read(Path(result["directory"]) / "workflow_state.json")
    assert saved["slurm_batches"][0]["submission_state"] == "submitting"


@pytest.mark.parametrize("mode", ["Sequential", "Adaptive"])
def test_combined_operation_both_modes_dry_run_creates_no_tasks(mode, tmp_path, monkeypatch):
    from phase_agent.tools.dispatch.create_tool_registry import create_tool_registry
    from phase_agent.tools.workflows.run_action_turn import run_action_turn
    import subprocess

    manager, state, config, context, action = fixture(tmp_path)
    state["search_mode"] = mode
    before = deepcopy(state)
    calls = []

    def forbidden(*a, **kw):
        calls.append("execution")
        raise AssertionError("dry-run executed")

    monkeypatch.setattr(subprocess, "run", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    plan = {
        "config_version": "v1",
        "model_version": "m1",
        "reason": "batch dry-run",
        "actions": [{"id": "batch", "kind": "Relax", "depends_on": [], "action": action}],
    }
    registry = create_tool_registry({name: forbidden for name in create_tool_registry()})
    from tests.test_decision_team import FakeTeam

    class FakeBatchTeam(FakeTeam):
        supports_simulation = True

        def __call__(self, request):
            if request.get("mode") in {"team_consultation", "expert_assessment"}:
                return super().__call__(request)
            if request.get("mode") == "simulation_plan":
                from tests.test_simulation_agent import SimulationModel

                return SimulationModel()(request)
            return deepcopy(plan if request.get("mode") == "adaptive_plan" else action)

    result = run_action_turn(
        state,
        {"status": "confirmed", "confirmed_snapshot": {"config_version": "v1", "config": config}},
        registry=registry,
        context={"manager": manager, "phase_references": context["phase_references"]},
        execution_mode="dry_run",
        max_steps=1,
        agent_client=FakeBatchTeam(),
        state_path=tmp_path / "dry-state.json",
    )
    assert result["status"] == "planned_only", result
    assert not calls and state == before and not result["state"].get("tasks")
    assert not result["state"].get("budget_reservations") and not result["state"].get(
        "slurm_batches"
    )
    assert not (tmp_path / "uploads").exists()
    write(
        tmp_path / f"{mode}-batch-dry-run.json",
        {"mode": mode, "status": result["status"], "execution_calls": 0, "new_tasks": 0},
    )


def test_submission_collection_loop_with_fake_slurm_only(tmp_path, monkeypatch):
    # Avoid joblib probing physical CPUs via a subprocess under the submission guard.
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    manager, state, config, context, action, result = package(tmp_path)
    root = Path(result["directory"])
    execute, calls = fake_executor(monkeypatch)
    import subprocess

    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("real submission"))

    class FakeSlurm:
        submissions = []

        def active(self, ids):
            return set()

        def submit(self, path, *, dependency=None):
            if dependency is None:
                remote = rebase(read(root / "workflow_state.json"), root)
                members = [b for b in remote["slurm_batches"]
                           if b.get("array_name") == Path(path).stem or b["script_path"] == str(path)]
                assert members
                for batch in members:
                    execute(batch, remote, manager)
            self.submissions.append(str(path))
            return str(100 + len(self.submissions))

    io = FakeSlurm()
    outcome = run_batch(root, submit=True, io=io, poll_seconds=0)
    assert outcome["status"] == "queued"
    for phase in range(4):
        outcome = run_batch(root, submit=True, io=io, phase=phase)
    assert outcome["status"] == "completed", outcome
    expected_jobs = sum(
        action["parameters"]["relax_mc_preview"]["workload"]["gpu_jobs_upper_by_wave"]
    ) + 4  # one CPU analysis job for each Relax/MC phase
    assert len(calls) == 46 and len(io.submissions) < expected_jobs
    assert any("--array=" in Path(p).read_text() for p in io.submissions)
    expected_jobs = len(io.submissions)
    assert len(set(io.submissions)) == expected_jobs
    assert run_batch(root, submit=True, io=io, poll_seconds=0)["submitted"] is False
    assert len(io.submissions) == expected_jobs


def test_corrupt_return_is_reported_without_advancing_pending_tasks(tmp_path):
    from phase_agent.tools.relax_mc_batch.results import recover_available

    archive = tmp_path / "results.zip"
    archive.write_bytes(b"incomplete zip")
    state = {
        "active_model_version": "m1",
        "tasks": [{"task_id": "t", "status": "pending"}],
        "relax_mc_batches": {
            "b": {
                "expected_results_archive": str(archive),
                "model_version": "m1",
                "config_version": "v1",
            }
        },
    }
    result = recover_available(
        state,
        {
            "effective_config": {
                "mlip": {"version": "m1"},
                "upload_batches_directory": str(tmp_path),
            },
            "config_version": "v1",
        },
    )
    assert result["tasks"] == state["tasks"] and "return_error" in result["relax_mc_batches"]["b"]


def test_current_model_hull_precedes_every_mc_dispatch(tmp_path, monkeypatch):
    manager, state, config, context, action, result = package(tmp_path)
    execute, calls = fake_executor(monkeypatch)
    from phase_agent.tools.relax_mc_batch import run as module

    original = module.next_mc
    seen = []

    def checked(state, manager, manifest, root, index):
        diagram = state["phase_diagrams"]["mlip"]
        assert diagram["status"] == "completed"
        assert diagram["model_version"] == manifest["model_version"]
        seen.append(
            (index, diagram["version"], sum(t["status"] == "completed" for t in state["tasks"]))
        )
        return original(state, manager, manifest, root, index)

    monkeypatch.setattr(module, "next_mc", checked)
    outcome = run_batch(result["directory"], submit=True, batch_executor=execute)
    assert outcome["status"] == "completed", outcome
    assert [r[0] for r in seen] == [0, 1, 2]
    assert seen[0][2] == 13
    assert len({r[1] for r in seen}) == 3


def test_full_pipeline_uses_100_relax_and_20_mc_per_gpu(tmp_path, monkeypatch):
    manager, state, config, context, action = fixture(tmp_path, count=41)
    config["supercomputer"]["batch_sizes"].update(relax_and_feature=100, deep_search=20)
    action = attach_preview(action, state, context, config)
    plan = action["parameters"]["relax_mc_preview"]
    assert plan["batch_sizes"] == {"relax_and_feature": 100, "deep_search": 20}
    assert plan["workload"]["gpu_jobs_upper_by_wave"] == [2, 2, 2, 2]
    prepared = prepare_batch(action=action, context=context)
    execute, calls = fake_executor(monkeypatch)
    outcome = run_batch(prepared["directory"], submit=True, batch_executor=execute)
    assert outcome["status"] == "completed", outcome
    remote = rebase(
        read(Path(prepared["directory"]) / "workflow_state.json"), prepared["directory"]
    )
    batches = remote["slurm_batches"]
    assert len(batches) == 8
    assert {b["gpu_partition"] for b in batches} == {"v100m3", "v100g32"}
    for batch in batches:
        tasks = [t for t in remote["tasks"] if t["task_id"] in batch["task_ids"]]
        stage = tasks[0]["stage"]
        assert len(tasks) <= ({"relax_and_feature": 100, "deep_search": 20}[stage])
        assert "#SBATCH --array" not in Path(batch["script_path"]).read_text()
    assert len(calls) == 158
    assert remote["relax_mc_remote"]["completed_mc_waves"] == [0, 1, 2]


def test_latest_mixed_hull_survives_remote_relax_and_mc(tmp_path, monkeypatch):
    manager, state, config, context, action = fixture(tmp_path, count=3)
    phase_records = []
    entries = []
    for index, (model, i) in enumerate((("m0", 0), ("m1", 2))):
        path = tmp_path / f"s{i}.vasp"
        structure = Structure.from_file(path)
        record = {
            "record_id": f"history-{index}",
            "structure_id": f"historical-{index}",
            "source_task_id": f"history-task-{index}",
            "structure_path": str(path),
            "structure_sha256": file_checksum(path),
            "model_version": model,
            "source_version": model,
            "energy": -5.0 * len(structure),
            "energy_unit": "eV",
            "energy_method": "mlip",
            "status": "completed",
            "checks_passed": True,
            "phase": "O3",
            "phase_identification_status": "identified",
            "composition": structure.composition.as_dict(),
        }
        phase_records.append(record)
        entries.append({**record, "normalized_total_energy": record["energy"]})
    state.update(
        phase_records=phase_records,
        mlip_energy_policy="latest_valid_per_structure_v1",
        upload_layout={"model_rounds": {"m0": 1, "m1": 2}},
        phase_diagrams={
            "mlip": {
                "version": "latest",
                "status": "completed",
                "model_version": "m1",
                "energy_policy": "latest_valid_per_structure_v1",
                "source_model_versions": ["m0", "m1"],
                "mixed_model_versions": True,
                "entries": entries,
            }
        },
    )
    action = attach_preview(action, state, context, config)
    plan = action["parameters"]["relax_mc_preview"]
    assert {r["model_version"] for r in plan["history_records"]} == {"m0", "m1"}
    assert plan["workload"]["relax_structure_tasks"] == 3
    assert plan["workload"]["mc_task_upper"][0] == 1
    result = prepare_batch(action=action, context=context)
    assert result["status"] == "prepared"
    root = Path(result["directory"])
    initial = rebase(read(root / "batch.json"), root)["initial_state"]
    assert initial["mlip_energy_policy"] == "latest_valid_per_structure_v1"
    assert initial["upload_layout"]["model_rounds"] == {"m0": 1, "m1": 2}
    assert {r["model_version"] for r in initial["phase_records"]} == {"m0", "m1"}
    execute, calls = fake_executor(monkeypatch)
    outcome = run_batch(root, submit=True, batch_executor=execute)
    remote = read(root / "workflow_state.json")
    assert remote["phase_diagrams"]["mlip"]["status"] == "completed", outcome
    assert remote["phase_diagrams"]["mlip"]["energy_policy"] == "latest_valid_per_structure_v1"
    assert {"m0", "m1"} == set(remote["phase_diagrams"]["mlip"]["source_model_versions"])
    assert len([x for x in calls if x[0] == "relax_and_feature"]) == 3
    assert len([x for x in calls if x[0] == "deep_search"]) == 1, outcome
    assert all(
        str(manager.data["branches"][t["branch_id"]]["x"]) != "1"
        for t in remote["tasks"]
        if t["stage"] == "deep_search"
    )


def test_x_one_with_real_vacancy_is_not_globally_excluded(tmp_path, monkeypatch):
    from phase_agent.tools.relax_mc_batch import plan as plan_module

    manager, state, config, context, action = fixture(tmp_path, count=3)
    path = tmp_path / "full2.vasp"
    full = Structure.from_file(path)
    full.append("Na", [0.8, 0.8, 0.8])
    full.to(filename=path, fmt="poscar")
    # This isolates site capacity; layer geometry has its own dedicated tests.
    monkeypatch.setattr(plan_module, "_validate_initial_na_layers", lambda *args: None)
    preview = diagnose(
        action["target_ids"],
        state,
        manager,
        config,
        "v1",
        phase_references=context["phase_references"],
    )
    full_branch = next(b for b in preview["branches"] if str(b["x"]) == "1")
    assert not full_branch.get("mc_no_vacancies")
    assert preview["workload"]["mc_task_upper"][0] == 2


def test_verified_unknown_history_is_packaged_and_rebuilt(tmp_path, monkeypatch):
    from tests.test_unidentified_mlip_hull import fixture as unknown_fixture
    from phase_agent.analysis.phase.update_phase_diagram import update_phase_diagram

    manager, state, config, context, action = fixture(tmp_path, count=3)
    (tmp_path / "unknown").mkdir()
    records, source_state = unknown_fixture(tmp_path / "unknown")
    task = source_state["tasks"][0]
    task["model_version"] = "m1"
    # The Relax/MC fixture uses Fe; keep all synthetic hull records in that
    # same chemical system, otherwise the convex hull cannot be constructed.
    for record in records:
        path = Path(record["structure_path"])
        structure = Structure.from_file(path)
        structure.replace_species({"Ni": "Fe"})
        structure.to(filename=path, fmt="poscar")
        record["structure_sha256"] = file_checksum(path)
        record["composition"]["Fe"] = record["composition"].pop("Ni")
        record["source_version"] = record["model_version"] = "m1"
    unknown = records[-1]
    unknown["phase_identification"]["structure_sha256"] = unknown["structure_sha256"]
    task["outputs"]["structure_checksum"] = unknown["structure_sha256"]
    task["outputs"]["composition"] = deepcopy(unknown["composition"])
    state.update(phase_records=records, tasks=[task],
                 upload_layout={"model_rounds": {"m1": 1}},
                 mlip_energy_policy="latest_valid_per_structure_v1")
    state["phase_diagrams"] = {"mlip": update_phase_diagram(
        records, active_model_version="m1", output_state=state)["diagrams"]["mlip"]}
    action = attach_preview(action, state, context, config)
    plan = action["parameters"]["relax_mc_preview"]
    assert "x" not in plan.get("historical_unidentified_required_ids", [])
    result = prepare_batch(action=action, context=context)
    assert result["status"] == "prepared"
    root = Path(result["directory"])
    initial = rebase(read(root / "batch.json"), root)["initial_state"]
    assert all(t["task_id"] != "x" for t in initial["tasks"])
    assert all(r.get("record_id") != "x" for r in initial["phase_records"])
    execute, _ = fake_executor(monkeypatch)
    outcome = run_batch(root, submit=True, batch_executor=execute)
    remote = read(root / "workflow_state.json")
    assert "phase_diagrams" in remote, (outcome, read(root / "failure.json"))
    assert remote["phase_diagrams"]["mlip"]["status"] == "completed", outcome
    assert all(e["record_id"] != "x" for e in remote["phase_diagrams"]["mlip"]["entries"])


def test_adopt_standalone_relax_retains_task_keys_and_replaces_only_bound_delivery():
    from phase_agent.tools.relax_mc_batch.plan import relax_tasks
    from phase_agent.tools.relax_mc_batch.prepare import _replace_local_delivery

    adoption = {
        "decision_id": "source",
        "batch_ids": ["old"],
        "task_ids_by_structure": {"S-test": "RELAX-existing"},
    }
    config = {"mlip": {"relax_parameters": {"mace_default_dtype": "float32"}}}
    plan = {
        "bundle_id": "joint",
        "model_version": "ft",
        "config_version": "bound",
        "structures": [{"structure_id": "S-test", "branch_id": "B-test",
                        "atom_count": 4, "source_path": "source.vasp", "cost": 1.0}],
    }
    standard = relax_tasks(plan, config)[0]
    replacement = relax_tasks({**plan, "adopted_relax": adoption}, config)[0]
    assert replacement["task_key"] == standard["task_key"]
    assert replacement["task_id"] == "RELAX-existing"
    assert replacement["parent_decision_id"] == "source"
    old = {"task_id": "RELAX-existing", "input_path": "standalone"}
    other = {"task_id": "other"}
    state = {"tasks": [old, other], "pending_tasks": [old], "slurm_batches": [
        {"batch_id": "old", "status": "prepared"}, {"batch_id": "other", "status": "prepared"}]}
    record = {"bundle_id": "joint"}
    _replace_local_delivery(state, [replacement], adoption, record)
    assert state["tasks"] == [replacement, other]
    assert state["pending_tasks"] == [replacement]
    assert state["slurm_batches"][0]["superseded_by_relax_mc"] == "joint"
    assert state["slurm_batches"][1]["status"] == "prepared"
    assert record["adopted_relax"] == adoption


def test_relax_mc_package_freezes_exact_preselected_dft(tmp_path):
    _, state, config, context, action = fixture(tmp_path)
    source = tmp_path / "s1.vasp"
    digest = file_checksum(source)
    state["tasks"].append({
        "task_id": "DFT-picked", "stage": "dft_single_point", "status": "pending",
        "model_version": "m1", "generation_cycle": 0,
        "structure_path": str(source), "input_structure_sha256": digest,
    })
    action = attach_preview(action, state, context, config)
    assert action["parameters"]["relax_mc_preview"]["preselected_dft"][0]["sha256"] == digest
    result = prepare_batch(action=action, context=context)
    with zipfile.ZipFile(result["upload_archive"]) as archive:
        manifest = json.loads(archive.read("batch.json"))
        ref, = manifest["dft_references"]
        assert ref["preselected"] is True and ref["task_id"] == "DFT-picked"
        assert archive.read(ref["path"]) == source.read_bytes()
