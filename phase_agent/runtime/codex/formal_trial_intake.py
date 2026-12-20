"""Preflight and register an externally trained, fully evidenced Relax-MC trial model."""

from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from zipfile import ZipFile

from filelock import FileLock

from phase_agent.persistence.result_recovery_commit import commit_result_recovery
from phase_agent.policies.workflow_policy import active_tasks
from phase_agent.runtime.codex.relax_mc_trials import read_trials
from phase_agent.tools.remote.transfer_bundle import checksum
from phase_agent.tools.step_runner.file_protocol import read_json


def _sha_bytes(data):
    return sha256(data).hexdigest()


def _input_records(frozen):
    tasks = {}
    for name in frozen.namelist():
        if not name.endswith("/task.json"):
            continue
        task = json.loads(frozen.read(name))
        task_id = task["task_id"]
        if task_id in tasks:
            raise ValueError("duplicate input task ID")
        structure = frozen.read(name.rsplit("/", 1)[0] + "/initial.vasp")
        if _sha_bytes(structure) != task["input_structure_sha256"]:
            raise ValueError("input structure checksum mismatch: " + task_id)
        tasks[task_id] = task
    return tasks


def verify_refresh(inputs, archive, *, expected_parent, model_sha, threshold):
    input_sha = checksum(inputs)
    archive_sha = checksum(archive)
    with ZipFile(inputs) as frozen, ZipFile(archive) as returned:
        tasks = _input_records(frozen)
        manifest = json.loads(returned.read("manifest.json"))
        names = returned.namelist()
        checksums = manifest["files_sha256"]
        if (
            not tasks
            or {task["model_version"] for task in tasks.values()} != {expected_parent}
            or len(tasks) != manifest["task_count"]
            or manifest["model_sha256"] != model_sha
            or manifest["refresh_inputs_sha256"] != input_sha
            or len(set(names)) != len(names)
            or set(names) != {*checksums, "manifest.json"}
            or not all(
                _sha_bytes(returned.read(name)) == expected for name, expected in checksums.items()
            )
        ):
            raise ValueError("returned refresh archive identity mismatch")
        summary_names = [
            name
            for name in checksums
            if name.startswith("results/refresh/") and name.endswith("/summary.json")
        ]
        checked = set()
        relaxed = 0
        unique_relaxed = {}
        failures = 0
        root = manifest["root"].rstrip("/") + "/"
        for name in summary_names:
            summary = json.loads(returned.read(name))
            task_id = summary["task_id"]
            task = tasks[task_id]
            folder = name.rsplit("/", 1)[0] + "/"
            worker = json.loads(returned.read(folder + "worker_result.json"))
            full_structure = summary["structure_path"]
            if not full_structure.startswith(root):
                raise ValueError("returned structure outside frozen task: " + task_id)
            structure = full_structure[len(root) :]
            if (
                task_id in checked
                or folder.rsplit("/", 2)[-2] != task_id
                or task["structure_id"] != summary["structure_id"]
                or task["worker_job"]["operation"] != summary["operation"]
                or summary["status"] != "completed"
                or worker["status"] != "completed"
                or summary["monitor_complete"] is not True
                or type(summary["extrapolation_failure"]) is not bool
                or not isfinite(summary["energy"])
                or summary["energy"] != worker["energy"]
                or worker["structure_path"] != full_structure
                or not structure.startswith(folder)
                or structure not in checksums
                or worker.get("structure_checksum") != checksums.get(structure)
                or worker.get("mlip_version") != "NaCoO2_test"
            ):
                raise ValueError("returned refresh result binding mismatch: " + task_id)
            monitor = worker.get("extrapolation_monitor") or {}
            if summary["relaxed"]:
                if (
                    monitor.get("extrapolation_failure") != summary["extrapolation_failure"]
                    or monitor.get("feature_difference_threshold") != threshold
                ):
                    raise ValueError("returned relaxation monitor mismatch: " + task_id)
                observation = worker.get("relaxation_observation") or {}
                identity = observation.get("structure_id")
                if (
                    not identity
                    or observation.get("identity_scheme") != "periodic_input_v1"
                    or observation.get("monitor_complete") is not True
                    or observation.get("extrapolation_failure") != summary["extrapolation_failure"]
                ):
                    raise ValueError("missing periodic relaxation evidence: " + task_id)
                unique_relaxed[identity] = (
                    unique_relaxed.get(identity, False) or summary["extrapolation_failure"]
                )
                relaxed += 1
            elif (worker.get("refresh_force_followup") or {}).get("relaxed") is not False:
                raise ValueError("returned single-point followup not verified: " + task_id)
            failures += int(summary["extrapolation_failure"])
            checked.add(task_id)
        report = json.loads(returned.read("results/test_report.json"))
        if (
            checked != set(tasks)
            or report["threshold"] != threshold
            or report["checked"] != len(checked)
            or report["checked_relaxed"] != relaxed
            or report["extrapolation_failures"] != failures
            or report["hull_status"] != "complete"
        ):
            raise ValueError("returned set disagrees with refresh report")
        return {
            "archive_path": str(archive),
            "archive_sha256": archive_sha,
            "inputs_sha256": input_sha,
            "source_task_ids_sha256": _sha_bytes("\n".join(sorted(checked)).encode()),
            "checked": len(checked),
            "checked_relaxed": relaxed,
            "unique_relaxed_inputs": len(unique_relaxed),
            "unique_extrapolation_failures": sum(unique_relaxed.values()),
            "extrapolation_failures": failures,
            "threshold": threshold,
            "hull_sha256": checksums["results/hull.csv"],
            "hull_eligible": report["hull_eligible"],
            "stable_points": len(report["stable"]),
        }


def prepare_candidate(
    control,
    runtime_config,
    *,
    trial_id,
    expected_parent,
    refresh_inputs,
    refresh_archive,
    refresh_archive_sha256,
    ft_training_path,
    ft_training_sha256,
    training_receipt,
    register=False,
):
    trial = read_trials(runtime_config, trial_id=trial_id)
    model = trial["model"]
    archive = Path(refresh_archive).resolve()
    inputs = Path(refresh_inputs).resolve()
    ft = Path(ft_training_path).resolve()
    if checksum(model["local_path"]) != model["sha256"] or checksum(ft) != ft_training_sha256:
        raise ValueError("trial training artifact hash mismatch")
    training_job_id, job_name, outcome, exit_code = training_receipt.split("|")
    if (
        not training_job_id.isdecimal()
        or not job_name
        or outcome != "COMPLETED"
        or exit_code != "0:0"
    ):
        raise ValueError("successful external training scheduler receipt required")
    if type(register) is not bool:
        raise ValueError("register must be boolean")
    receipt = verify_refresh(
        inputs,
        archive,
        expected_parent=expected_parent,
        model_sha=model["sha256"],
        threshold=trial["refresh"]["threshold"],
    )
    if (
        receipt["archive_sha256"] != refresh_archive_sha256
        or receipt["extrapolation_failures"]
        or receipt["checked"] != trial["refresh"]["checked"]
        or receipt["checked_relaxed"] != trial["refresh"]["checked_relaxed"]
    ):
        raise ValueError("formal refresh failed trial evidence checks")
    state_path = Path(control.state_path).resolve()
    with (
        control.chat_handler.lock,
        FileLock(
            str(state_path.parent / "langgraph_lifecycle.sqlite") + ".lock",
            timeout=10,
        ),
    ):
        expected_hash = checksum(state_path)
        state = read_json(state_path, {}) or {}
        if state.get("active_model_version") != expected_parent or active_tasks(state):
            raise ValueError("active project model or task state changed")
        frozen_refresh = state.get("model_refresh") or {}
        frozen_ids = frozen_refresh.get("task_ids") or []
        if (
            frozen_refresh.get("new_model_version") != expected_parent
            or len(frozen_ids) != receipt["checked"]
            or receipt["source_task_ids_sha256"]
            != _sha_bytes("\n".join(sorted(frozen_ids)).encode())
        ):
            raise ValueError("formal parent refresh binding changed")
        version = "mace-ft-" + model["sha256"][:16] + "-" + model["head"]
        candidate_model = {
            "version": version,
            "name": "NaCoO2_test",
            "framework": "mace",
            "model_path": model["remote_path"],
            "model_paths": [model["remote_path"]],
            "local_model_path": model["local_path"],
            "sha256": model["sha256"],
            "mace_head": model["head"],
            "mace_default_dtype": model["dtype"],
            "main_model_index": 0,
            "dataset_version": "external-ft-" + ft_training_sha256[:16],
            "energy_basis_id": trial["energy_basis_id"],
        }
        validation = {
            "status": "completed",
            "passed": True,
            "evaluation_type": "training_artifact_integrity",
            "evidence_status": "research_candidate",
            "independent_test_completed": False,
            "validation_data_version": "formal-trial-" + receipt["archive_sha256"][:16],
            "limitations": [
                "本轮测试脚本的验证文件与训练文件相同；外推检查与训练产物核验均不构成独立评估。"
            ],
        }
        evidence = {
            "operation": "register_formal_relax_mc_trial_candidate",
            "trial_id": trial_id,
            "candidate_version": version,
            "training_job_id": training_job_id,
            "training_receipt": training_receipt,
            "ft_training_path": str(ft),
            "ft_training_sha256": ft_training_sha256,
            "refresh_evidence": receipt,
        }
        candidate = {
            "status": "validated_candidate",
            "evidence_status": "research_candidate",
            "model": candidate_model,
            "validation": validation,
            "old_model_version": expected_parent,
            "dft_data_version": candidate_model["dataset_version"],
            "validation_data_version": validation["validation_data_version"],
            "external_trial_intake": evidence,
        }
        registered = (state.get("candidate_models") or {}).get(version)
        if registered and registered != candidate:
            raise ValueError("candidate version already exists with different provenance")
        if register and not registered:
            state.setdefault("candidate_models", {})[version] = candidate
            commit_result_recovery(
                state_path,
                state,
                {},
                expected_hashes={str(state_path): expected_hash},
                evidence=evidence,
            )
        status = "candidate_registered" if register or registered else "ready_to_register"
        return {
            "status": status,
            "model": candidate_model,
            "parent_model": expected_parent,
            "refresh_evidence": receipt,
            "activated": False,
            "submitted": False,
        }
