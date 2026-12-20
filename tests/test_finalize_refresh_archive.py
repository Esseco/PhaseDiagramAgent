from threading import RLock
from types import SimpleNamespace

import pytest

from phase_agent.runtime.codex import finalize_refresh_archive as module


def test_finalize_archives_only_bound_unsubmitted_batch(tmp_path, monkeypatch):
    state_path = tmp_path / ".phase" / "state.json"
    state_path.parent.mkdir()
    directory = tmp_path / "runs" / "epoch6" / "calc" / "inputs" / "batch"
    batch = {
        "batch_id": "batch",
        "status": "prepared",
        "task_ids": ["task"],
        "upload_directory": str(directory),
    }
    task = {
        "task_id": "task",
        "status": "pending",
        "model_refresh_id": "plan",
        "parent_decision_id": "approval",
        "config_version": "config",
    }
    state = {
        "confirmed_config_version": "config",
        "active_model_version": "model",
        "model_refresh": {
            "status": "waiting_results",
            "task_ids": ["task"],
            "plan": {"checksum": "plan", "new_model_version": "model"},
            "approved_by": "approval",
        },
        "tasks": [task],
        "slurm_batches": [batch],
    }
    control = SimpleNamespace(state_path=state_path, chat_handler=SimpleNamespace(lock=RLock()))
    monkeypatch.setattr(module, "read_identity", lambda *args, **kwargs: "version")
    monkeypatch.setattr(module, "read_json", lambda *args: state)
    monkeypatch.setattr(module, "recovery_report", lambda *args: {"unsettled": []})
    prepared, saved = [], []

    def archive(current_state, selected):
        prepared.append(selected)
        return {"batch_ids": [selected["batch_id"]]}

    monkeypatch.setattr(module, "prepare_batch_handoff", archive)
    monkeypatch.setattr(module, "write_json_if_version", lambda *args: saved.append(args))
    assert module.finalize(control, expected_plan="plan", task_count=1)["submitted"] is False
    assert prepared == [batch] and saved == [(state_path, state, "version")]
    task["remote_job_id"] = "remote"
    with pytest.raises(ValueError, match="not_bound_and_unsubmitted"):
        module.finalize(control, expected_plan="plan", task_count=1)
    assert prepared == [batch]
