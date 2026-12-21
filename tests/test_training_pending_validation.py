from phase_agent.tools.state.training_pending_validation import training_pending_validation


def test_only_current_unactivated_return_blocks_training():
    state = {
        "active_model_version": "base",
        "remote_finetune_jobs": {
            "j": {
                "status": "results_received",
                "original_model_version": "base",
                "activated": False,
            }
        },
    }
    assert training_pending_validation(state)
    state["remote_finetune_jobs"]["j"]["activated"] = True
    assert not training_pending_validation(state)


def test_returned_job_blocks_training_but_allows_its_own_review():
    from phase_agent.policies.branch_conditions import branch_entry_errors
    from phase_agent.tools.workflows.react_proposal import stale_proposal_error

    handoff = {"stage": "awaiting_activation_approval", "candidate_model_version": "m2"}
    job = {
        "status": "results_received",
        "original_model_version": "m1",
        "training_handoff": handoff,
    }
    candidate = {
        "status": "validated_candidate",
        "model": {"version": "m2"},
        "old_model_version": "m1",
        "validation": {"status": "completed", "passed": True},
    }
    state = {
        "active_model_version": "m1",
        "remote_finetune_jobs": {"j": job},
        "candidate_models": {"m2": candidate},
    }
    action = {"tool": "update_mlip", "parameters": {"candidate_model_version": "m2"}}
    assert branch_entry_errors(action, state) == ["training_already_received_review_required"]
    assert stale_proposal_error({"raw_action": action}, state, {}, {})
    for decision in ("ACTIVATE_CANDIDATE_MODEL", "REJECT_CANDIDATE_MODEL"):
        action["parameters"]["action"] = decision
        assert not branch_entry_errors(action, state)
        assert stale_proposal_error({"raw_action": action}, state, {}, {}) is None
    from phase_agent.agents.common.proposal_validation import prerequisite_errors
    from phase_agent.policies.branch_conditions import branch_facts
    from phase_agent.tools.dispatch.scientific_operations import with_operation_contracts

    context = {"branch_conditions": branch_facts(state)}
    payload = with_operation_contracts(
        {"allowed_tools": ["update_mlip"], "decision_context": context}
    )
    assert [row["operation"] for row in payload["scientific_operations"]] == [
        "activate_mlip_candidate"
    ]
    assert prerequisite_errors({"tool": "update_mlip"}, context)
    action["parameters"]["action"] = "ACTIVATE_CANDIDATE_MODEL"
    assert not prerequisite_errors(action, context)
    from phase_agent.tools.state.training_pending_validation import model_update_error

    assert (
        model_update_error(action, state, verify_artifacts=True)
        == "training_review_artifacts_changed"
    )
    state["tasks"] = [{"task_id": "existing", "status": "submitted"}]
    assert "model_switch_waits_for_inflight_tasks" in branch_entry_errors(action, state)
    assert not branch_facts(state)["activatable_candidate_versions"]
    state["tasks"].clear()
    handoff["candidate_model_version"] = "other"
    assert branch_entry_errors(action, state)
    handoff["candidate_model_version"] = "m2"
    state["remote_finetune_jobs"]["duplicate"] = job.copy()
    assert branch_entry_errors(action, state)
    del state["remote_finetune_jobs"]["duplicate"]
    candidate["status"] = "user_rejected"
    assert not training_pending_validation(state)
    assert branch_entry_errors(action, state)
    handoff["stage"] = "validation_rejected"
    candidate["status"] = "validated_candidate"
    candidate["validation"]["passed"] = False
    assert not training_pending_validation(state)
    assert branch_entry_errors(action, state)


def test_rejection_is_terminal_only_for_the_matching_candidate():
    from phase_agent.tools.workflows.create_model_update_handler import create_model_update_handler

    handler = create_model_update_handler()
    state = {
        "active_model_version": "old",
        "remote_finetune_jobs": {
            "j": {
                "status": "results_received",
                "original_model_version": "old",
                "training_handoff": {
                    "stage": "awaiting_activation_approval",
                    "candidate_model_version": "new",
                },
            },
        },
        "candidate_models": {
            "new": {
                "status": "validated_candidate",
                "model": {"version": "new"},
                "old_model_version": "old",
                "validation": {"status": "completed", "passed": True},
            }
        },
    }
    trigger = {
        "action": "REJECT_CANDIDATE_MODEL",
        "candidate_model_version": "new",
        "user_rejection_reason": "reviewed",
    }
    rejected = handler(trigger=trigger, state=state, config={}, manager=None)["state"]
    assert not training_pending_validation(rejected)
    assert (
        rejected["remote_finetune_jobs"]["j"]["training_handoff"]["stage"] == "candidate_rejected"
    )
    assert training_pending_validation(state)
    trigger = {
        "action": "ACTIVATE_CANDIDATE_MODEL",
        "candidate_model_version": "new",
        "user_approval_reason": "stale",
    }
    result = handler(trigger=trigger, state=rejected, config={}, manager=None)
    assert result["status"] == "activation_rejected"
    assert result["state"]["active_model_version"] == "old"
    rejected["remote_finetune_jobs"]["other"] = {
        "status": "results_received",
        "original_model_version": "old",
    }
    assert training_pending_validation(rejected)


def test_unrecognized_model_update_never_runs_training():
    from phase_agent.tools.workflows.create_model_update_handler import create_model_update_handler

    def forbidden(**kwargs):
        raise AssertionError("invalid decision reached trainer")

    for action in ("unknown", ["RETRAIN_MLIP"]):
        result = create_model_update_handler(trainer=forbidden)(
            trigger={"action": action}, state={}, config={}, manager=None
        )
        assert result["status"] == "rejected" and result["reason"] == "unknown_model_update_action"


def test_model_only_prompt_keeps_review_facts_and_omits_other_protocols(monkeypatch):
    from phase_agent.agents.strategic import propose_tool_action
    from phase_agent.models.deepagents_proposal import proposal_material

    requests = []

    def propose(client, payload):
        requests.append(payload)
        return {
            "tool": "update_mlip",
            "parameters": {
                "action": "ACTIVATE_CANDIDATE_MODEL",
                "candidate_model_version": "v2",
            },
        }

    monkeypatch.setattr(propose_tool_action, "request_validated_action", propose)
    conditions = {"training_review_pending": True, "activatable_candidate_versions": ["v2"]}
    state = {
        "decision_context": {"training_already_completed": True, "branch_conditions": conditions}
    }
    propose_tool_action.propose_agent_tool_action(
        state, agent_client=object(), allowed_tools=["update_mlip"]
    )
    context = requests[0]["decision_context"]
    assert (
        "RETRAIN_MLIP" in context["decision_authority"]
        and "ACTIVATE_CANDIDATE_MODEL" in context["decision_authority"]
    )
    assert (
        not {"generation_region_contract", "ordering_search_instruction", "dft_selection_policy"}
        & context.keys()
    )
    assert proposal_material(requests[0])["decision_context"]["branch_conditions"] == conditions
