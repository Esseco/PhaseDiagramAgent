import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from phase_agent.runtime.chat_execution import run_workflow_turn


@pytest.mark.parametrize("unsettled,returned", [(False, False), (True, False), (False, True)])
def test_stale_checkpoint_preserves_registered_training_wait_only_when_receipts_clear(
    tmp_path, monkeypatch, unsettled, returned
):
    from tests.test_training_delivery_receipt import prepared_state
    import phase_agent.tools.state.execution_receipts as receipts

    state = prepared_state(tmp_path, "submitted")
    if returned:
        output = tmp_path / "Finetune_Batch01_output"
        output.mkdir()
        (output / "training.results.zip").write_bytes(b"new output requires recovery")
    path = tmp_path / "state.json"
    path.write_text(json.dumps(state), encoding="utf-8")
    before = path.read_bytes()
    report = {"status": "clear", "unsettled": []}
    if unsettled:
        report = {"status": "reconciliation_required", "unsettled": [{"reason": "real_execution"}]}
    monkeypatch.setattr(receipts, "recovery_report", lambda *_: report)
    calls = []

    def workflow(**kwargs):
        calls.append(kwargs)
        raise ValueError("Cannot replay a new invocation after an execution or approval stage")

    handler = SimpleNamespace(
        state_path=path, workflow_kwargs={}, workflow=workflow, unified_dialogue=False
    )
    result = run_workflow_turn(handler, "another-message", None, "继续")
    assert result["status"] == (
        "execution_reconciliation_required" if unsettled or returned else "awaiting_remote_training"
    )
    assert result["steps_executed"] == 0 and result["submitted"] is False
    assert len(calls) == 1 and path.read_bytes() == before
    if not unsettled and not returned:
        from phase_agent.runtime.workflow_reply_presentation import format_workflow_reply

        reply = format_workflow_reply(result, path)
        assert "等待训练结果" in reply and "旧动作" not in reply
        assert "Finetune_Batch01_output" in reply


@pytest.mark.parametrize(
    "message",
    [
        "Cannot replay a new invocation after an execution or approval stage",
        "Lifecycle configuration changed; cannot replay old invocation",
    ],
)
def test_stale_lifecycle_error_becomes_read_only_reconciliation(tmp_path, message):
    state_path = tmp_path / "state.json"
    state_path.write_text(json.dumps({"tasks": [{"task_id": "t1"}]}), encoding="utf-8")
    before = state_path.read_bytes()
    calls = []

    def workflow(**kwargs):
        calls.append(kwargs)
        raise ValueError(message)

    handler = SimpleNamespace(
        workflow_kwargs={"state_path": str(state_path)},
        state_path=Path(state_path),
        workflow=workflow,
        unified_dialogue=False,
    )
    result = run_workflow_turn(handler, "new-request", None, "继续")

    assert result["status"] == "execution_reconciliation_required"
    assert result["submitted"] is False
    assert result["recovery_report"]["unsettled"][0]["identity"]["invocation_id"] == "new-request"
    assert result["recovery_report"]["unsettled"][0]["reason"] == "stale_lifecycle_checkpoint"
    assert len(calls) == 1
    assert state_path.read_bytes() == before


def test_workflow_turn_uses_current_saved_config_session(tmp_path):
    state_path = tmp_path / "state.json"
    state_path.write_text("{}", encoding="utf-8")
    session_path = tmp_path / "session.json"
    current = {"status": "confirmed", "confirmed_snapshot": {"config_version": "new"}}
    session_path.write_text(json.dumps(current), encoding="utf-8")
    calls = []

    def workflow(**kwargs):
        calls.append(kwargs)
        return {"status": "observed"}

    handler = SimpleNamespace(
        state_path=state_path,
        config_session_path=session_path,
        workflow=workflow,
        workflow_kwargs={"config_session": {"confirmed_snapshot": {"config_version": "old"}}},
        unified_dialogue=False,
    )
    run_workflow_turn(handler, "request", None, "继续")
    assert calls[0]["config_session"] == current
    assert (
        handler.workflow_kwargs["config_session"]["confirmed_snapshot"]["config_version"] == "old"
    )


def test_workflow_turn_preserves_frozen_refresh_marker(tmp_path):
    state_path = tmp_path / "state.json"
    state_path.write_text("{}", encoding="utf-8")
    calls = []

    class Client:
        _codex_structured = True
        _frozen_refresh_draft = True
        _frozen_generation_draft = True
        _frozen_mc_action = {"tool": "allocate_mc_bohb"}
        _frozen_exact_relax_action = {"tool": "prepare_local_batch_files"}

        def __call__(self, payload):
            return payload

    def workflow(**kwargs):
        calls.append(kwargs)
        return {"status": "observed"}

    handler = SimpleNamespace(
        state_path=state_path,
        workflow=workflow,
        workflow_kwargs={"agent_client": Client()},
        unified_dialogue=True,
        decision_backend=None,
    )
    run_workflow_turn(handler, "request", None, "continue")
    assert calls[0]["agent_client"]._frozen_refresh_draft is True
    assert calls[0]["agent_client"]._frozen_generation_draft is True
    assert calls[0]["agent_client"]._frozen_mc_action == {"tool": "allocate_mc_bohb"}
    assert calls[0]["agent_client"]._frozen_exact_relax_action == {
        "tool": "prepare_local_batch_files"
    }
    assert calls[0]["agent_client"]._codex_structured is True


@pytest.mark.parametrize("approval", [False, True])
@pytest.mark.parametrize("scope", ["target_ids", "all_registered"])
def test_bound_branch_relax_uses_runtime_config(tmp_path, approval, scope):
    from phase_agent.agents.simulation.program_checks import is_bound_branch_relax

    action = {
        "tool": "prepare_local_batch_files",
        "operation": "prepare_mlip_relax",
        "target_ids": ["B-one"],
        "parameters": {"mode": "relax_inputs", "selection_scope": scope},
        "_simulation_program": {
            "protocol": "relax_inputs/v1",
            "status": "passed",
            "config_version": "bound",
            "model_version": "ft",
        },
        "_decision_team": {"backend": "codex_native"},
    }
    bound = {"config_version": "bound", "config": {"mlip": {"name": "initial"}}}
    session = {"status": "confirmed", "confirmed_snapshot": {"config_version": "later"}}
    state_path = tmp_path / "state.json"
    state_path.write_text(
        json.dumps({
            "confirmed_config_version": bound["config_version"],
            "confirmed_config": bound["config"],
            "active_model_version": "ft",
            "active_model": {"version": "ft"},
            "pending_execution_policies": {"request": {"agent_proposal": {"raw_action": action}}},
        }),
        encoding="utf-8",
    )
    inputs = []
    handler = SimpleNamespace(
        state_path=state_path,
        workflow_kwargs={
            "config_session": session,
            "agent_client": SimpleNamespace(_bound_branch_relax_draft=is_bound_branch_relax(action)),
        },
        workflow=lambda **kwargs: inputs.append(kwargs) or {"status": "observed"},
        unified_dialogue=False,
    )
    feedback = {"decision": "approve"} if approval else None
    run_workflow_turn(handler, "request", feedback, "Relax")
    expected = bound if scope == "target_ids" else session["confirmed_snapshot"]
    assert inputs[0]["config_session"]["confirmed_snapshot"] == expected
    assert handler.workflow_kwargs["config_session"] == session


@pytest.mark.parametrize("job_id", [None, "123"])
def test_relax_dtype_revision_checks_unsubmitted_receipt(tmp_path, job_id):
    from phase_agent.runtime.codex.relax_dtype_revision import _validated_source
    from phase_agent.tools.remote.integrity import file_checksum

    archive = tmp_path / "inputs.zip"
    archive.write_bytes(b"frozen local inputs")
    task = {
        "parent_decision_id": "review",
        "task_id": "relax",
        "task_key": "key",
        "branch_id": "B-one",
        "model_version": "ft",
        "stage": "relax_and_feature",
        "status": "pending",
        "job_id": job_id,
        "input_path": str(tmp_path / "task.json"),
        "result_path": str(tmp_path / "result.json"),
        "parameters": {"mace_default_dtype": "float64"},
    }
    state = {
        "active_model": {"framework": "mace", "version": "ft", "mace_default_dtype": "float32"},
        "active_model_version": "ft",
        "confirmed_config_version": "bound",
        "tasks": [task],
        "budget_reservations": {"key": {"status": "reserved"}},
        "slurm_batches": [{
            "status": "prepared",
            "task_ids": ["relax"],
            "handoff": {
                "upload_archive": str(archive),
                "return_directory": str(tmp_path / "return"),
            },
        }],
    }
    identity = {"invocation_id": "review"}
    action = {
        "tool": "prepare_local_batch_files",
        "operation": "prepare_mlip_relax",
        "target_ids": ["B-one"],
        "parameters": {"mode": "relax_inputs", "selection_scope": "target_ids"},
        "_simulation_program": {
            "protocol": "relax_inputs/v1",
            "status": "passed",
            "config_version": "bound",
            "model_version": "ft",
        },
        "_decision_team": {"backend": "codex_native"},
    }
    events = [
        {"event": "claimed", "payload": {"identity": identity, "action": action}},
        {"event": "tool_returned", "payload": {
            "identity": identity, "outcome": "completed",
            "evidence": {"result_status": "prepared", "returned_task_refs": [{"task_id": "relax"}]},
        }},
        {"event": "business_saved", "payload": {"identity": identity}},
    ]
    if job_id is not None:
        with pytest.raises(ValueError, match="task_scope_changed"):
            _validated_source(state, events, "review", file_checksum(archive))
    else:
        assert _validated_source(state, events, "review", file_checksum(archive))[1] == [task]
        with pytest.raises(ValueError, match="archive_mismatch"):
            _validated_source(state, events, "review", "wrong")
