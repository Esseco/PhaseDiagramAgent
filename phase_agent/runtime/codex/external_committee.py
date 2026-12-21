"""Register completed external MACE members for one predeclared holdout test."""

import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil

from filelock import FileLock

from phase_agent.configuration.session.resolve_workspace_paths import workspace_root_from_state
from phase_agent.evidence.model_epoch import model_epoch
from phase_agent.persistence.result_recovery_commit import commit_result_recovery
from phase_agent.science.training.cumulative_training_records import cumulative_training_records
from phase_agent.science.training.prepare_main_model import split_for_training
from phase_agent.tools.remote.transfer_bundle import checksum
from phase_agent.tools.remote.write_training_submission import (
    prepare_training_handoff,
    training_environment,
    write_training_submission,
)


def _verified_remote_file(value):
    path = value["path"]
    if not PurePosixPath(path).is_absolute() or ".." in PurePosixPath(path).parts:
        raise ValueError("External evidence requires an absolute HPC path")
    if not re.fullmatch(r"[a-f0-9]{64}", value["sha256"]):
        raise ValueError("External evidence requires a SHA-256 checksum")
    return {"path": path, "sha256": value["sha256"]}


def _verified_members(evidence):
    rows = evidence["members"]
    if len(rows) != 4:
        raise ValueError("External QBC requires four completed members")
    members = []
    for row in rows:
        checkpoint = _verified_remote_file(row)
        if (
            row["status"] != "completed"
            or row["head"] != "target_head"
            or row["dtype"] != "float32"
            or type(row["seed"]) is not int
            or row["training_data_version"] != evidence["data_version"]
        ):
            raise ValueError("External member does not match completed FP32 target_head evidence")
        members.append(
            {
                "model_id": f"mace-seed{row['seed']}",
                "seed": row["seed"],
                "model_path": checkpoint["path"],
                "sha256": checkpoint["sha256"],
                "mace_head": "target_head",
                "mace_default_dtype": "float32",
            }
        )
    for key in ("model_path", "model_id", "sha256"):
        if len({row[key] for row in members}) != 4:
            raise ValueError(f"External members must have distinct {key}")
    if evidence["main_seed"] not in {r["seed"] for r in members}:
        raise ValueError("Main model must be one of the registered committee members")
    return sorted(members, key=lambda row: row["seed"])


def _verify_split(records, settings, frozen, original):
    from phase_agent.science.training.prepare_pt_replay import geometry_id

    splits, _ = split_for_training(records, settings)
    declared = frozen.get("dataset_scope") or {}
    for name, label in (("train", "data_ids"), ("valid", "validation_ids"), ("test", "test_ids")):
        expected = [row["data_id"] for _, _, row in splits[name]]
        if declared.get(label) != expected or len(set(expected)) != len(expected):
            raise ValueError(f"Frozen external split differs from project {name} IDs")
    actual = [(a.info["data_id"], geometry_id(a)) for a in original]
    if actual != [(r["data_id"], geometry_id(a)) for _, a, r in splits["train"]]:
        raise ValueError("External FT file differs from the declared training split")
    return splits


def _stage_inputs(directory, report, test_atoms, environment):
    from ase.io import write

    inputs = directory / "inputs"
    if directory.exists():
        raise ValueError("External committee staging directory already exists without a receipt")
    test = inputs / "_shared_data/test.xyz"
    test.parent.mkdir(parents=True)
    write(test, test_atoms, format="extxyz")
    report["main_model"]["split_sha256"] = {"test": checksum(test)}
    remote_support = Path(__file__).parents[2] / "tools" / "remote"
    for name in ("collect_training_results.py", "transfer_bundle.py"):
        shutil.copyfile(remote_support / name, inputs / name)
    (inputs / "training_plan.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_training_submission(inputs, environment)
    (directory / "results").mkdir()
    return prepare_training_handoff(directory, inputs)


def register(control, ft_path, split_plan_path=None, evidence=None, *, fold_plan_path=None):
    """Register through the same state/lock and return path as regular training."""
    from ase.io import read
    from phase_agent.policies.workflow_policy import active_tasks

    path = Path(control.state_path).resolve()
    root = workspace_root_from_state(path)
    ft = Path(ft_path).resolve()
    if bool(split_plan_path) == bool(fold_plan_path):
        raise ValueError("Expected one external split plan")
    frozen_path = Path(split_plan_path or fold_plan_path).resolve()
    if not all(p.is_relative_to(root) for p in (ft, frozen_path)):
        raise ValueError("Training evidence must belong to the selected project")
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    members = _verified_members(evidence)
    foundation = _verified_remote_file(evidence["foundation"])
    pt = _verified_remote_file(evidence["pt"])
    if not re.fullmatch(r"[0-9]+", evidence["slurm_job_id"]):
        raise ValueError("External evidence requires a Slurm job ID")
    with (
        control.chat_handler.lock,
        FileLock(str(path.parent / "langgraph_lifecycle.sqlite") + ".lock", timeout=30),
    ):
        raw = path.read_bytes()
        state = json.loads(raw)
        version = state["active_model_version"]
        epoch = model_epoch(state, version)
        settings = state["confirmed_config"]["mlip_finetune"]
        if (
            not epoch
            or frozen["source_model_version"] != version
            or frozen["epoch"] != int(epoch[5:])
        ):
            raise ValueError("External committee and split must bind the active model epoch")
        if checksum(ft) != frozen["ft_sha256"] or evidence["ft_sha256"] != frozen["ft_sha256"]:
            raise ValueError("External committee FT fingerprint differs from the frozen set")
        if foundation["path"] != state["confirmed_config"]["mlip"]["model_path"]:
            raise ValueError("External foundation differs from the confirmed project config")
        if evidence["slurm_job_id"] != frozen["full_fit_job"] or {
            r["seed"] for r in members
        } != set(frozen["full_fit_members"]):
            raise ValueError("External job or seeds differ from the frozen plan")
        if not evidence["data_version"].endswith(":" + pt["sha256"][:16]):
            raise ValueError("External committee data version does not bind the PT labels")
        external = {
            "members": members,
            "foundation": foundation,
            "pt": pt,
            "seed": evidence["main_seed"],
            "slurm_job_id": evidence["slurm_job_id"],
            "data_version": evidence["data_version"],
            "ft_sha256": evidence["ft_sha256"],
            ("fold_sha256" if "folds" in frozen else "split_sha256"): checksum(frozen_path),
        }
        key = hashlib.sha256(
            json.dumps([version, epoch, external], sort_keys=True).encode()
        ).hexdigest()[:16]
        jobs = state.setdefault("remote_finetune_jobs", {})
        prior = jobs.get(key)
        if prior:
            return {"status": "already_registered", "job_key": key, "handoff": prior["handoff"]}
        if "folds" in frozen or not frozen.get("dataset_scope"):
            raise ValueError(
                "A predeclared train/validation/test split is required for new registrations"
            )
        if frozen.get("main_seed") != evidence["main_seed"]:
            raise ValueError("External main seed differs from the frozen split plan")
        splits = _verify_split(cumulative_training_records(state), settings, frozen, read(ft, ":"))
        if active_tasks(state) or any(
            job.get("original_model_version") == version
            and job.get("status")
            in {"inputs_prepared", "awaiting_remote_training", "results_received"}
            and not job.get("activated")
            for job in jobs.values()
        ):
            raise ValueError("A project calculation or training batch is already open")
        directory = root / "runs" / epoch / f"MLIP-finetune-external-{key}"
        test_atoms = [atoms for _, atoms, _ in splits["test"]]
        environment, _ = training_environment(state["confirmed_config"])
        report = {
            "epoch": epoch,
            "training_round": directory.name,
            "original_model_version": version,
            "external_committee": external,
            "committees": members,
            "main_model": {
                "final_model": f"mace-seed{evidence['main_seed']}",
                "evaluation_type": "grouped_holdout",
                "test_atoms": [len(atoms) for atoms in test_atoms],
            },
            "config": {"labels": settings["labels"]},
            "dataset_scope": {
                **{
                    key: frozen["dataset_scope"][key]
                    for key in ("data_ids", "validation_ids", "test_ids")
                },
                "cumulative_records": sum(map(len, splits.values())),
            },
            "split_counts": {key: len(rows) for key, rows in splits.items()},
            "execution": {
                "mode": "test_only",
                "training_models": [],
                "max_parallel_training_jobs": 0,
            },
        }
        handoff = _stage_inputs(directory, report, test_atoms, environment)
        jobs[key] = {
            "directory": str(directory),
            "report": report,
            "handoff": handoff,
            "upload_archive": handoff["upload_archive"],
            "original_model_version": version,
            "status": "inputs_prepared",
            "submitted": False,
            "activated": False,
        }
        commit_result_recovery(
            path,
            state,
            {},
            expected_hashes={str(path): hashlib.sha256(raw).hexdigest()},
            evidence={"operation": "register_external_committee", "job_key": key, **external},
        )
        control._codex_context_cache = None
        return {
            "status": "registered_validation_prepared",
            "job_key": key,
            "handoff": handoff,
            "committee_members": len(members),
            "test_structures": len(test_atoms),
            "submitted": False,
            "activated": False,
        }
