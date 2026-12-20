from phase_agent.policies.branch_conditions import branch_entry_errors, branch_facts


def test_returned_training_blocks_stale_training_action():
    state = {
        "active_model_version": "old",
        "remote_finetune_jobs": {
            "j": {"status": "results_received", "original_model_version": "old", "activated": False}
        },
    }
    assert "training_already_received_review_required" in branch_entry_errors(
        {"tool": "update_mlip"}, state
    )
    assert branch_entry_errors({"tool": "select_dft_candidates"}, state) == []
    assert branch_facts(state)["training_review_pending"] is True
    state["remote_finetune_jobs"]["j"]["activated"] = True
    assert branch_entry_errors({"tool": "update_mlip"}, state) == []


def test_refresh_blocks_new_search_but_allows_exact_refresh_action():
    state = {"model_refresh": {"status": "waiting_results"}}
    assert branch_entry_errors({"tool": "generate_branches"}, state)
    assert (
        branch_entry_errors(
            {"tool": "prepare_local_batch_files", "parameters": {"mode": "model_refresh_inputs"}},
            state,
        )
        == []
    )
    state["model_refresh"]["status"] = "completed"
    assert branch_entry_errors({"tool": "generate_branches"}, state) == []


def test_initial_search_cannot_be_skipped_with_a_raw_stage_or_stale_model():
    state = {
        "confirmed_config_version": "c",
        "active_model_version": "m",
        "phase_diagrams": {"mlip": {"model_version": "m", "status": "completed", "entries": [{}]}},
        "tasks": [{"stage": "deep_search", "model_version": "old", "status": "completed"}],
    }
    assert not branch_entry_errors(
        {"tool": "run_calculation_stage", "stage": "simple_check"}, state
    )
    for action in (
        {"tool": "select_dft_candidates"},
        {"tool": "run_calculation_stage", "stage": "dft_single_point"},
    ):
        assert "initial_relax_mc_required" in branch_entry_errors(action, state)
    state["tasks"][0]["model_version"] = "m"
    assert not branch_entry_errors({"tool": "select_dft_candidates"}, state)


def test_dft_discovery_drafting_and_dispatch_share_stage_gates():
    from phase_agent.agents.common.proposal_validation import prerequisite_errors
    from phase_agent.tools.dispatch.scientific_operations import (
        operation_catalog,
        operation_readiness,
        with_operation_contracts,
    )

    tools = ["select_dft_candidates"]
    (action,) = operation_catalog(tools)
    completed = {"old_model_version": "v1", "new_model_version": "v2", "status": "completed"}
    for state, reason in (
        ({"confirmed_config_version": "c"}, "initial_relax_mc_required"),
        ({"model_refresh": {"status": "waiting_results"}}, "new_model_structure_refresh_required"),
        (
            {"active_model_version": "v2", "model_refresh": completed},
            "new_model_branch_generation_required",
        ),
        (
            {"branch_region_review": {"status": "awaiting_approval"}},
            "region_branch_review_required_before_downstream_inputs",
        ),
    ):
        conditions = branch_facts(state)
        context = {
            "branch_conditions": conditions,
            "new_model_generation": conditions.pop("new_model_generation"),
        }
        payload = {"allowed_tools": tools, "decision_context": context}
        assert not with_operation_contracts(payload)["scientific_operations"]
        readiness = operation_readiness({**payload, "scientific_operations": [action]})
        assert readiness[action["operation"]]["reasons"] == [reason]
        assert prerequisite_errors(action, context) == [reason]
        assert branch_entry_errors(action, state) == [reason]
    assert with_operation_contracts({"allowed_tools": tools})["scientific_operations"] == [action]


def test_generation_status_is_visible_to_legacy_clients_without_repeating_ids():
    from phase_agent.policies.branch_conditions import decision_branch_facts

    facts, generation = decision_branch_facts({"active_model_version": "v2"})
    nested = facts["new_model_generation"]
    assert nested["ready"] == generation["ready"]
    assert nested["model_version"] == generation["model_version"]
    assert "generated_branch_ids" in generation and "generated_branch_ids" not in nested
    assert "instruction" not in nested


def test_initial_search_accepts_only_unambiguous_same_scope_retries():
    from phase_agent.evidence.task_failure_facts import task_failure_facts
    from phase_agent.policies.branch_conditions import first_mlip_search_completed

    scope = {
        "stage": "deep_search",
        "structure_id": "s",
        "model_version": "m",
        "branch_id": "b",
        "config_version": "c",
    }
    failed = {**scope, "task_id": "original", "status": "failed"}
    retry = {**scope, "task_id": "retry", "status": "running", "retry_of": "original"}
    state = {
        "confirmed_config_version": "c",
        "active_model_version": "m",
        "phase_diagrams": {"mlip": {"model_version": "m", "status": "completed", "entries": [{}]}},
        "tasks": [failed, retry],
    }
    assert not first_mlip_search_completed(state)
    assert not task_failure_facts(state)["actionable_failures"]
    retry["status"] = "completed"
    assert first_mlip_search_completed(state)
    assert not branch_entry_errors({"tool": "select_dft_candidates"}, state)
    for field in ("branch_id", "structure_id", "config_version", "model_version", "stage"):
        retry[field] = "foreign"
        assert not first_mlip_search_completed(state)
        retry[field] = scope[field]
    retry["status"] = "timeout"
    last = {**retry, "task_id": "last", "retry_of": "retry", "status": "completed"}
    state["tasks"].append(last)
    assert first_mlip_search_completed(state)
    failed["retry_task_id"] = "conflicting"
    assert not first_mlip_search_completed(state)
    assert failed["status"] == "failed" and retry["status"] == "timeout"


def test_one_receipt_cannot_resolve_ambiguous_or_cyclic_legacy_attempts():
    from phase_agent.policies.branch_conditions import first_mlip_search_completed

    scope = {"stage": "deep_search", "structure_id": "s", "model_version": "m", "branch_id": "b"}
    failed = {**scope, "task_id": "old", "status": "failed", "retry_task_id": "retry"}
    done = {**scope, "task_id": "retry", "status": "completed"}
    state = {
        "active_model_version": "m",
        "phase_diagrams": {"mlip": {"model_version": "m", "status": "completed", "entries": [{}]}},
        "tasks": [failed, done],
    }
    assert first_mlip_search_completed(state)
    unrelated = {**failed, "model_version": "m0", "task_id": "past", "retry_task_id": None}
    assert first_mlip_search_completed({**state, "tasks": [failed, unrelated, done]})
    for tasks in (
        [failed, {**failed, "task_id": "other"}, done],
        [failed, {**done, "retry_task_id": "old"}],
        [failed, {**done, "structure_id": "other"}, done],
        [failed, {**done, "stage": "dft_single_point"}, done],
        [failed, {**failed, "task_id": "past", "model_version": "m0"}, done],
        [{**failed, "branch_id": None}, done],
    ):
        assert not first_mlip_search_completed({**state, "tasks": tasks})
