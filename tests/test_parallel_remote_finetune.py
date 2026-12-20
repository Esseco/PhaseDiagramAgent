"""Portable parallel training, scheduler dependencies and failed-task recovery."""

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import zipfile

import pytest


@pytest.fixture(params=[False, True], ids=["single", "multihead"])
def training_package(tmp_path, request):
    from phase_agent.configuration.defaults.default_mace_committee_config import (
        default_mace_committee_config,
    )
    from phase_agent.tools.workflows.prepare_remote_finetune import prepare_remote_finetune
    from tests.test_dft_comparison_csv import add_result

    state = {}
    for index in range(10):
        add_result(state, task_id=f"T{index}", cell=5 + index / 50)
    settings = default_mace_committee_config()
    settings["training"]["multiheads_finetuning"] = request.param
    if request.param:
        settings["labels"]["include_stress"] = False
    else:
        settings.pop("labels")  # Older single-head packages used default REF_* keys.
    result = prepare_remote_finetune(
        state,
        {
            "mlip_finetune": settings,
            "upload_batches_directory": str(tmp_path),
            "mlip": {"version": "m1", "model_path": "/remote/base.model"},
            "python_environments": {"remote_mlip": "mace"},
        },
    )
    assert result["status"] == "awaiting_remote_training" and not result["submitted"]
    return next(iter(result["state"]["remote_finetune_jobs"].values()))


def test_new_package_has_independent_array_tasks_and_dependent_collection(training_package):
    job = training_package
    inputs = Path(job["directory"]) / "inputs"
    plan = json.loads((inputs / "training_plan.json").read_text(encoding="utf-8"))
    assert plan["execution"]["training_models"] == [
        "com_1",
        "com_2",
        "com_3",
        "com_4",
    ]
    assert plan["main_model"]["final_model"] == "com_1"
    replay = bool(plan.get("replay"))
    assert job["handoff"]["job_count"] == 5 + replay
    assert job["handoff"]["max_parallel_training_jobs"] == 4
    with zipfile.ZipFile(job["handoff"]["upload_archive"]) as archive:
        submission = json.loads(archive.read("submission_plan.json"))
        expected = {"inputs/collect_results.sh": ["inputs/GPU.sh"]}
        if replay:
            expected["inputs/GPU.sh"] = ["inputs/prepare_pt.sh"]
        assert submission["scripts"] == sorted({*expected, *sum(expected.values(), [])})
        assert submission["afterany"] == expected
        worker = archive.read("inputs/GPU.sh").decode()
        assert "#SBATCH --array=0-3%4" in worker and "#SBATCH --gres=gpu:1" in worker
        assert "train-%A_%a.out" in worker and "train-%A_%a.err" in worker
        assert "conda activate mace" in worker
        assert "PHASE_HANDOFF_ROOT" not in worker
        assert "collect_training_results.py" not in archive.read("inputs/run_training.sh").decode()
        assert "collect_training_results.py" in archive.read("inputs/collect_results.sh").decode()
        assert "PHASE_HANDOFF_ROOT" in archive.read("inputs/collect_results.sh").decode()
        assert "inputs/run_training_task.py" in archive.namelist()


def test_explicit_training_transition_is_persisted_on_immutable_job(tmp_path):
    from phase_agent.configuration.defaults.default_mace_committee_config import (
        default_mace_committee_config,
    )
    from phase_agent.tools.workflows.prepare_remote_finetune import prepare_remote_finetune
    from tests.test_dft_comparison_csv import add_result

    state = {}
    for index in range(10):
        add_result(state, task_id=f"T{index}", cell=5 + index / 50)
    settings = default_mace_committee_config()
    settings["labels"]["include_stress"] = False
    result = prepare_remote_finetune(
        state,
        {
            "mlip_finetune": settings,
            "upload_batches_directory": str(tmp_path),
            "mlip": {"version": "m1", "model_path": "/remote/base.model"},
            "python_environments": {"remote_mlip": "mace"},
        },
        transition_policy="activate_then_refresh_approval",
        transition_approval_reason="训练方案已批准，验证通过后自动切换并单独审批刷新",
    )
    job = next(iter(result["state"]["remote_finetune_jobs"].values()))
    assert job["post_training_transition"] == {
        "mode": "activate_then_refresh_approval",
        "approval_reason": "训练方案已批准，验证通过后自动切换并单独审批刷新",
    }


def test_parallel_package_rebuild_preserves_dependencies_and_configuration(training_package):
    from phase_agent.tools.remote.write_training_submission import prepare_training_handoff

    job = training_package
    directory = Path(job["directory"])
    inputs = directory / "inputs"
    original = (inputs / "com_1/mace_train.yaml").read_bytes()
    Path(job["handoff"]["upload_archive"]).unlink()
    rebuilt = prepare_training_handoff(directory, inputs)
    assert rebuilt["job_count"] == job["handoff"]["job_count"]
    with zipfile.ZipFile(rebuilt["upload_archive"]) as archive:
        expected = {"inputs/collect_results.sh": ["inputs/GPU.sh"]}
        if job["report"].get("replay"):
            expected["inputs/GPU.sh"] = ["inputs/prepare_pt.sh"]
        assert json.loads(archive.read("submission_plan.json"))["afterany"] == expected
    assert (inputs / "com_1/mace_train.yaml").read_bytes() == original


def test_legacy_serial_inputs_are_not_rewritten(tmp_path):
    from phase_agent.tools.remote.write_training_submission import prepare_training_handoff

    inputs = tmp_path / "inputs"
    inputs.mkdir()
    script = inputs / "GPU.sh"
    original = b"#!/bin/bash\n#SBATCH --gres=gpu:1\ntrue\n"
    script.write_bytes(original)
    (inputs / "training_plan.json").write_text("{}")
    handoff = prepare_training_handoff(tmp_path, inputs)
    assert handoff["job_count"] == 1 and script.read_bytes() == original
    with zipfile.ZipFile(handoff["upload_archive"]) as archive:
        assert json.loads(archive.read("submission_plan.json")) == {
            "schema": 1,
            "scripts": ["inputs/GPU.sh"],
        }


@pytest.mark.parametrize(
    "dependencies",
    [
        {"a.sh": ["missing.sh"]},
        {"a.sh": ["b.sh"], "b.sh": ["a.sh"]},
        {"missing.sh": ["a.sh"]},
        {"b.sh": "a.sh"},
    ],
)
def test_invalid_dependencies_are_rejected_before_dispatch(dependencies):
    from phase_agent.tools.remote.submission_dispatcher import submission_order

    with pytest.raises(ValueError):
        submission_order(["a.sh", "b.sh"], dependencies)


@pytest.mark.parametrize("resume", [False, True])
def test_emitted_dispatcher_waits_for_entire_array_and_does_not_resubmit(
    training_package, monkeypatch, resume
):
    import hashlib

    root = Path(training_package["handoff"]["folder"])
    spec = importlib.util.spec_from_file_location(
        "parallel_dispatch_test", root / "dispatch_tasks.py"
    )
    dispatch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dispatch)
    monkeypatch.setenv("SLURM_JOB_ID", "fake-controller")
    monkeypatch.setitem(
        sys.modules, "fcntl", SimpleNamespace(flock=lambda *_: None, LOCK_EX=1, LOCK_NB=2)
    )
    monkeypatch.setattr(dispatch.shutil, "which", lambda _: "fake-sbatch")
    monkeypatch.setattr(dispatch, "preflight_environment", lambda *_a, **_k: None)
    calls = []

    def submit(command, **kwargs):
        calls.append((command, kwargs["cwd"]))
        return SimpleNamespace(
            returncode=0, stdout=f"{100 + len(calls) + int(resume)}\n", stderr=""
        )

    monkeypatch.setattr(dispatch.subprocess, "run", submit)
    replay = bool(training_package["report"].get("replay"))
    gpu_id = str(101 + replay)
    if resume:
        jobs = {"inputs/GPU.sh": {"status": "submitted", "job_id": gpu_id}}
        if replay:
            jobs["inputs/prepare_pt.sh"] = {"status": "submitted", "job_id": "101"}
        (root / ".submitted_jobs.json").write_text(
            json.dumps(
                {
                    "archive_sha256": hashlib.sha256(
                        (root / "inputs.zip").read_bytes()
                    ).hexdigest(),
                    "jobs": jobs,
                }
            ),
            encoding="utf-8",
        )
    dispatch.run(root)
    assert len(calls) == (1 if resume else 2 + replay)
    if replay and not resume:
        assert calls[0][0][-1] == "prepare_pt.sh"
        assert calls[1][0][-2:] == ["--dependency=afterany:101", "GPU.sh"]
    assert calls[-1][0] == [
        "sbatch",
        "--parsable",
        f"--dependency=afterany:{gpu_id}",
        "collect_results.sh",
    ]
    assert all(cwd == root / "inputs" for _, cwd in calls)
    receipt = json.loads((root / ".submitted_jobs.json").read_text())
    assert receipt["jobs"]["inputs/GPU.sh"]["job_id"] == gpu_id
    dispatch.run(root)
    assert len(calls) == (1 if resume else 2 + replay)


@pytest.mark.parametrize("exit_code", [0, 2])
def test_one_array_worker_trains_only_its_model_and_records_exit(tmp_path, monkeypatch, exit_code):
    from phase_agent.tools.remote import run_training_task as worker

    names = ["com_1", "main_cv_1"]
    (tmp_path / "training_plan.json").write_text(
        json.dumps({"execution": {"training_models": names}})
    )
    for name in names:
        (tmp_path / name).mkdir()
        (tmp_path / name / "mace_train.yaml").write_text("seed: 123\n")
    calls = []

    def train(command, **kwargs):
        calls.append((command, kwargs["cwd"]))
        return SimpleNamespace(returncode=exit_code)

    monkeypatch.setattr(worker.subprocess, "run", train)
    assert worker.train(tmp_path, 1) == exit_code
    assert calls == [
        (
            [sys.executable, "-m", "mace.cli.run_train", "--config", "mace_train.yaml"],
            tmp_path / "main_cv_1",
        )
    ]
    marker = json.loads((tmp_path / "main_cv_1/training_task_status.json").read_text())
    assert marker["status"] == ("completed" if exit_code == 0 else "failed")
    assert marker["exit_code"] == exit_code
    assert not (tmp_path / "com_1/training_task_status.json").exists()
    with pytest.raises(ValueError):
        worker.train(tmp_path, -1)
    assert len(calls) == 1


def test_collection_rejects_failed_training_even_if_a_partial_model_exists(tmp_path, monkeypatch):
    from phase_agent.tools.remote import collect_training_results as collector
    from phase_agent.tools.local.recover_remote_training import inspect_training_results

    inputs = tmp_path / "inputs"
    inputs.mkdir()
    names = ["com_1", "com_2", "main_cv_1"]
    plan = {
        "original_model_version": "m1",
        "execution": {"mode": "slurm_array", "training_models": names},
    }
    (inputs / "training_plan.json").write_text(json.dumps(plan))
    for name in names:
        member = inputs / name
        member.mkdir()
        (member / f"{name}.model").write_bytes(b"partial or complete model")
        (member / "training_task_status.json").write_text(
            json.dumps(
                {
                    "model_id": name,
                    "status": "failed" if name == "com_2" else "completed",
                    "exit_code": 1 if name == "com_2" else 0,
                }
            )
        )
    monkeypatch.setattr(collector, "__file__", str(inputs / "collect_training_results.py"))
    with pytest.raises(RuntimeError, match="com_2"):
        collector.main()
    marker = json.loads((tmp_path / "results/training.finished.json").read_text())
    assert marker["status"] == "failed" and marker["activated"] is False
    assert [row["model_id"] for row in marker["failed_training_tasks"]] == ["com_2"]
    report = inspect_training_results({"directory": str(tmp_path), "original_model_version": "m1"})
    assert report["status"] == "invalid_results" and "com_2" in " ".join(report["issues"])


def simulate_training_return(job, monkeypatch):
    """Exercise the packaged collector with fake model files and an ASE calculator."""
    from ase.calculators.calculator import Calculator, all_changes
    from phase_agent.tools.remote import collect_training_results as collector

    receipt = None
    inputs = Path(job["directory"]) / "inputs"
    plan = job["report"]
    labels = plan["config"].get("labels", {})
    replay = plan.get("replay")
    if replay:
        from phase_agent.science.training import prepare_pt_replay

        receipt = dict(
            path="/remote/_shared_data/pt_replay.extxyz", sha256="3" * 64,
            foundation_sha256=replay.get("foundation_sha256", "2" * 64),
            foundation_head=plan["config"]["training"]["foundation_head"],
            ft_sha256=replay["ft_sha256"], method=replay["method"],
            pt_frames=replay["pt_target"], reused_labels=0, valid_frames=5, valid_sha256="4" * 64,
            input_sha256=prepare_pt_replay.replay_input_sha256(plan),
        )
        monkeypatch.setattr(prepare_pt_replay, "verify_replay", lambda root, plan: receipt)
        make_manifest = collector.write_model_manifest

        def remote_manifest(root, plan, output):
            rows = make_manifest(root, plan, output)
            for row in rows:
                # The fake cluster shares the temporary volume with the local fixture.
                path = Path(row["model_path"]).resolve()
                remote = path.as_posix().removeprefix(path.drive)
                row["remote_model_path"] = row["model_path"] = remote
            return rows

        monkeypatch.setattr(collector, "write_model_manifest", remote_manifest)
    for name in plan["execution"]["training_models"]:
        member = inputs / name
        (member / f"{name}.model").write_bytes(f"{job['original_model_version']}-{name}".encode())
        (member / "training_task_status.json").write_text(
            json.dumps(
                {
                    "model_id": name,
                    "status": "completed",
                    "exit_code": 0,
                }
            )
        )

    class FakeCalculator(Calculator):
        implemented_properties = ["energy", "forces"]

        def __init__(self, **_kwargs):
            super().__init__()
            if replay:
                assert _kwargs["device"] == plan["config"]["training"]["device"]
                assert _kwargs["head"] == "target_head" and _kwargs["default_dtype"] == "float32"

        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            self.results = {
                "energy": atoms.info[labels.get("energy_key", "REF_energy")],
                "forces": atoms.arrays[labels.get("forces_key", "REF_forces")].copy(),
            }

    monkeypatch.setitem(sys.modules, "mace", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules, "mace.calculators", SimpleNamespace(MACECalculator=FakeCalculator)
    )
    monkeypatch.setattr(collector, "__file__", str(inputs / "collect_training_results.py"))
    collector.main()
    return receipt


def test_successful_parallel_training_collects_the_existing_recovery_format(
    training_package, monkeypatch
):
    from phase_agent.tools.local.recover_remote_training import inspect_training_results

    job = training_package
    inputs = Path(job["directory"]) / "inputs"
    plan = job["report"]
    replay = plan.get("replay")
    receipt = simulate_training_return(job, monkeypatch)
    marker = json.loads((inputs.parent / "results/training.finished.json").read_text())
    assert marker["status"] == "completed" and marker["test_structures"] == 1
    assert marker["tested_model"] == "com_1" and "folds" not in marker
    assert not (inputs.parent / "results/kfold_metrics.csv").exists()
    assert marker["committee_count"] == 4 and marker["activated"] is False
    report = inspect_training_results(job)
    # Windows local fixture paths correctly require remote metadata, but the
    # complete metrics, model membership and result format must validate.
    assert report["status"] == ("validation_required" if replay else "metadata_required")
    assert len(report["models"]) == 4
    import csv
    from phase_agent.tools.local.recover_remote_training import _test_metrics

    def rows(name):
        with (inputs.parent / "results" / name).open(encoding="utf-8") as stream:
            return list(csv.DictReader(stream))

    metrics = rows("test_metrics.csv")
    energies, forces = rows("energy_comparison.csv"), rows("force_comparison.csv")
    metrics[0]["force_MAE_meV_per_A"] = "40"
    with pytest.raises(ValueError, match="误差汇总"):
        _test_metrics(plan, marker, report["models"], metrics, energies, forces)
    forces[-1]["component"] = forces[-2]["component"]
    with pytest.raises(ValueError, match="受力分量"):
        _test_metrics(plan, marker, report["models"], metrics, energies, forces)
    if replay:
        from phase_agent.analysis.feedback.training_parity import publish_training_parity
        from phase_agent.evidence.training_result_evidence import training_result_evidence
        from phase_agent.graphs.recovery.training_handoff_graph import run_training_handoffs
        from phase_agent.tools.local.recover_remote_training import recover_remote_training

        assert report["replay"] == receipt
        assert receipt["input_sha256"] == plan["replay_input_sha256"]
        from phase_agent.tools.local.recover_remote_training import _verify_replay_results

        legacy = {key: value for key, value in plan.items() if key != "replay_input_sha256"}
        old_receipt = {key: value for key, value in receipt.items() if key != "input_sha256"}
        assert _verify_replay_results(legacy, {"replay": old_receipt}, report["models"]) == old_receipt
        for invalid in (old_receipt, {**receipt, "input_sha256": "0" * 64}):
            with pytest.raises(ValueError, match="PT 采样回执"):
                _verify_replay_results(plan, {"replay": invalid}, report["models"])
        assert all(row["mace_head"] == "target_head" for row in report["models"])
        results = inputs.parent / "results"
        state, returned = recover_remote_training({
            "remote_finetune_jobs": {"job": job},
            "active_model_version": "m1",
            "upload_layout": {"model_rounds": {"m1": 1}},
        })
        assert returned[0]["status"] == "validation_required", returned[0].get("issues")
        assert training_result_evidence(state)[0]["evaluation_type"] == "grouped_holdout"
        state, waits = run_training_handoffs(state, {})
        assert waits[0]["stage"] == "awaiting_activation_approval"
        assert waits[0]["evidence_type"] == "heldout_test_review"
        assert not waits[0]["test_review"]["structures"]  # no baseline matches
        assert waits[0]["test_review"]["all_test"]["structures"] == 1
        version = waits[0]["candidate_model_version"]
        candidate = state["candidate_models"][version]
        assert not candidate["validation"]["energy_and_force_improved"]
        assert candidate["model"]["mace_head"] == "target_head"
        assert state["active_model_version"] == "m1"
        assert "K 折" not in (results / "finetuning_results.md").read_text(encoding="utf-8")
        state["active_model_version"] = version
        state["upload_layout"]["model_rounds"][version] = 2
        state["remote_finetune_jobs"]["job"]["activated"] = True
        folder = inputs.parent / "analysis_outputs"
        folder.mkdir()
        plots = publish_training_parity(state, folder)
        assert plots["latest"]["evaluation_type"] == "grouped_holdout"
        assert (folder / "latest/Test_Error/energy_parity.png").is_file()
        assert (folder / "summary/Test_Error_MAE_by_epoch.csv").is_file()
        report_text = (folder / "summary/training_parity.md").read_text(encoding="utf8")
        assert "../latest/Test_Error/energy_parity.png" in report_text
        assert "(Test_Error_E_MAE_by_epoch.png)" in report_text
        assert not (folder / "summary/KFold_Error_MAE_by_epoch.csv").exists()
        marker["replay"]["ft_sha256"] = "0" * 64
        (inputs.parent / "results/training.finished.json").write_text(json.dumps(marker))
        assert inspect_training_results(job)["status"] == "invalid_results"
    assert float(report["test_metrics"]["energy_RMSE_meV_per_atom"]) == 0


def test_training_uses_original_foundation_with_active_finetuned_model(tmp_path):
    from phase_agent.configuration.defaults.default_mace_committee_config import default_mace_committee_config
    from phase_agent.tools.workflows.prepare_remote_finetune import prepare_remote_finetune
    from tests.test_dft_comparison_csv import add_result

    state = {
        "active_model_version": "finetuned-v2",
        "active_model": {"version": "finetuned-v2", "model_path": "/remote/previous.model"},
        "confirmed_config": {"mlip": {"model_path": "/remote/original.model"}},
    }
    for index in range(10):
        add_result(state, task_id=f"T{index}", cell=5 + index / 50)
    settings = default_mace_committee_config()
    settings["labels"]["include_stress"] = False
    settings["training"]["foundation_model"] = "/remote/previous.model"
    result = prepare_remote_finetune(state, {
        "mlip_finetune": settings,
        "upload_batches_directory": str(tmp_path),
        "mlip": state["active_model"],
        "python_environments": {"remote_mlip": "mace"},
    })
    assert result["status"] == "awaiting_remote_training"
    job = next(iter(result["state"]["remote_finetune_jobs"].values()))
    plan = json.loads((Path(job["directory"]) / "inputs" / "training_plan.json").read_text(encoding="utf-8"))
    assert plan["original_model_version"] == "finetuned-v2"
    assert plan["config"]["training"]["foundation_model"] == "/remote/original.model"
