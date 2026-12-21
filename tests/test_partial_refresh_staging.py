import json

import pytest

from phase_agent.tools.remote.integrity import file_checksum, payload_checksum
from phase_agent.tools.state.partial_refresh_staging import INCOMPLETE_ERROR, inspect
from phase_agent.tools.workflows.model_refresh_state import fingerprint


def test_partial_refresh_requires_unchanged_unregistered_inputs(tmp_path):
    state_path = tmp_path / ".phase" / "state.json"
    epoch = tmp_path / "runs" / "epoch6"
    directory = epoch / "batch"
    task_path = directory / "frame" / "task.json"
    task_path.parent.mkdir(parents=True)
    structure = task_path.with_name("initial.vasp")
    structure.write_bytes(b"frozen geometry")
    digest = file_checksum(structure)
    plan = {
        "new_model_version": "model",
        "candidates": [
            {"structure_id": "s", "operation": "predict", "structure_sha256": digest},
            {"structure_id": "t", "operation": "predict", "structure_sha256": "absent"},
        ],
    }
    checksum = plan["checksum"] = fingerprint(plan)
    identity = {"invocation_id": "run", "config_version": "config"}
    action = {
        "task_key": "run",
        "parameters": {"mode": "model_refresh_inputs", "preview_checksum": checksum},
    }
    pending = {**action, "parameters": {**action["parameters"], "refresh_preview": plan}}
    state = {
        "active_model_version": "model",
        "confirmed_config_version": "config",
        "pending_execution_policies": {"run": {"agent_proposal": {"raw_action": pending}}},
        "model_refresh": {
            "status": "approval_required",
            "input_authorization": {
                "plan": plan,
                "config_version": "config",
                "approved_by": "run",
                "status": "approved",
            },
        },
    }
    task = {
        "task_id": "task",
        "task_key": f"model-refresh:{checksum}:0:{digest}:predict",
        "structure_id": "s",
        "input_structure_sha256": digest,
        "parameters": {"model_refresh_operation": "predict"},
        "model_refresh_id": checksum,
        "parent_decision_id": "run",
        "config_version": "config",
        "model_version": "model",
        "status": "pending",
    }
    task["task_checksum"] = payload_checksum(task)
    manifest = [
        {
            **{k: task[k] for k in ("task_id", "task_key", "task_checksum")},
            "input_path": "frame/task.json",
            "result_path": "result.json",
        }
    ]
    for path, value in (
        (task_path, task),
        (directory / "manifest.json", manifest),
        (
            directory / "batch.snapshot.json",
            {
                "manifest_checksum": payload_checksum(manifest),
                "task_ids": ["task"],
                "batch_id": "batch",
            },
        ),
    ):
        path.write_text(json.dumps(value), encoding="utf8")
    evidence = {"error": INCOMPLETE_ERROR}
    assert inspect(state_path, state, identity, action, evidence, epoch)["task_count"] == 1
    structure.write_bytes(b"changed geometry")
    with pytest.raises(ValueError, match="task_binding_invalid"):
        inspect(state_path, state, identity, action, evidence, epoch)
