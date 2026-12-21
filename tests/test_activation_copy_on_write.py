from phase_agent.persistence.models.mark_model_dependent_results_stale import (
    mark_model_dependent_results_stale,
)
from phase_agent.tools.workflows.create_model_update_handler import create_model_update_handler


def _validation():
    return {
        "status": "completed",
        "passed": True,
        "evidence_status": "research_candidate",
        "independent_test_completed": False,
        "evaluation_type": "grouped_cross_validation_review",
        "validation_data_version": "validation-v1",
    }


def test_stale_marking_copies_only_modified_collections():
    tasks = [{"task_id": "t", "payload": ["large"] * 1000}]
    diagrams = [{"id": "h", "model_version": "old", "validity": "valid"}]
    state = {
        "active_model_version": "old",
        "tasks": tasks,
        "phase_diagrams": diagrams,
        "model_transitions": [],
    }
    result = mark_model_dependent_results_stale(
        state, old_model_version="old", new_model_version="new", copy_state=False
    )
    updated = result["state"]
    assert updated is not state
    assert updated["tasks"] is tasks
    assert updated["phase_diagrams"] is not diagrams
    assert diagrams[0]["validity"] == "valid"
    assert updated["phase_diagrams"][0]["validity"] == "stale"
    assert state["active_model_version"] == "old"
    assert len(state["model_transitions"]) == 0


def test_approved_activation_avoids_recursive_copy_of_task_history():
    tasks = [{"task_id": str(i), "payload": ["large"] * 100} for i in range(20)]
    state = {
        "active_model_version": "old",
        "active_model": {"version": "old"},
        "tasks": tasks,
        "phase_diagrams": [],
        "phase_diagrams_by_model": {},
        "model_registry": {},
        "model_transitions": [],
        "model_activation_history": [],
        "candidate_models": {
            "new": {
                "status": "validated_candidate",
                "old_model_version": "old",
                "model": {"version": "new", "dataset_version": "d1"},
                "validation": _validation(),
            }
        },
    }
    result = create_model_update_handler()(
        trigger={
            "action": "ACTIVATE_CANDIDATE_MODEL",
            "candidate_model_version": "new",
            "user_approval_reason": "approved test",
        },
        state=state,
        manager=None,
        config={},
    )
    assert result["status"] == "activated"
    assert "state" not in result["activation"]
    assert result["state"]["tasks"] is tasks
    assert result["state"]["active_model_version"] == "new"
    assert state["candidate_models"]["new"]["status"] == "validated_candidate"
    assert state["model_registry"] == {}
    assert state["model_activation_history"] == []


def test_history_pool_does_not_redirect_candidate_review_to_training(monkeypatch):
    from phase_agent.tools.workflows.create_workflow_handlers import _update_mlip

    def unexpected_training(*args, **kwargs):
        raise AssertionError("candidate review must not prepare training")

    monkeypatch.setattr(
        "phase_agent.tools.workflows.prepare_remote_finetune.prepare_remote_finetune",
        unexpected_training,
    )
    state = dict(active_model_version="old", active_model={"version": "old"},
                 candidate_models={"new": dict(model={"version": "new", "dataset_version": "d1"},
                     old_model_version="old", status="validated_candidate", validation=_validation())})
    context = dict(event_state=state, effective_config={"history_dft": {"enabled": True}})
    params = dict(action="ACTIVATE_CANDIDATE_MODEL", candidate_model_version="new")
    action = {"parameters": params}
    assert _update_mlip(action=action, context=context)["status"] == "awaiting_user_approval"
    params["user_approval_reason"] = "approved test"
    result = _update_mlip(action=action, context=context)
    assert result["status"] == "activated"
    assert result["state"]["active_model_version"] == "new"
    assert result["state"]["model_refresh"]["status"] == "approval_required"
