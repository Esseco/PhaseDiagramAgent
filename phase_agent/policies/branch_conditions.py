"""Shared scientific lifecycle prerequisites, independent of LLM preferences."""

from phase_agent.policies.model_generation import new_model_generation_facts
from phase_agent.tools.state.training_pending_validation import (
    candidate_review_error,
    model_update_error,
    training_pending_validation,
)
from phase_agent.tools.workflows.model_refresh_state import refresh_active


def first_mlip_search_completed(state):
    diagram = (state.get("phase_diagrams") or {}).get("mlip") or {}
    version = state.get("active_model_version")
    tasks = [
        task
        for task in state.get("tasks") or []
        if task.get("stage") == "deep_search" and task.get("model_version") == version
    ]
    if not (
        version
        and diagram.get("model_version") == version
        and diagram.get("status") == "completed"
        and diagram.get("entries")
        and tasks
    ):
        return False
    incomplete = sum(task.get("status") != "completed" for task in tasks)
    if not incomplete:
        return True
    from phase_agent.evidence.task_failure_facts import task_failure_facts

    return task_failure_facts(state, attempts=tasks)["resolved_failure_attempts"] == incomplete


def later_model_round(state):
    from phase_agent.evidence.model_epoch import model_epoch

    return model_epoch(state, state.get("active_model_version")) not in (None, "epoch0")


def first_mlip_search_pending(state):
    return bool(
        state.get("confirmed_config_version")
        and not later_model_round(state)
        and not state.get("dft_training_records")
        and not state.get("new_dft_records")
        and not state.get("initial_direct_sampling")
        and not state.get("parent_first_recovery_batches")
        and not state.get("remote_finetune_jobs")
        and not state.get("dft_dataset_records")
        and not any(
            task.get("stage") in {"dft_single_point", "dft_relax"}
            and not task.get("mp_reference_id")
            for task in state.get("tasks") or []
        )
        and not first_mlip_search_completed(state)
    )


def _stage_facts(state):
    generation = new_model_generation_facts(state)
    return {
        "initial_relax_mc_required": first_mlip_search_pending(state),
        "model_refresh_pending": refresh_active(state),
        "new_model_generation": generation,
        "new_model_branch_required": generation["required"] and not generation["ready"],
        "region_review_pending": (state.get("branch_region_review") or {}).get("status")
        in {
            "awaiting_agent_proposal",
            "awaiting_approval",
            "awaiting_sampling_continuation_review",
        },
    }


def branch_facts(state):
    refresh = state.get("model_refresh") or {}
    return {
        "config_version": state.get("confirmed_config_version"),
        "active_model_version": state.get("active_model_version"),
        "training_review_pending": training_pending_validation(state),
        "activatable_candidate_versions": [
            version
            for version, candidate in (state.get("candidate_models") or {}).items()
            if candidate.get("status") == "validated_candidate"
            and not candidate_review_error(
                state, {"action": "ACTIVATE_CANDIDATE_MODEL", "candidate_model_version": version}
            )
        ],
        **_stage_facts(state),
        "model_refresh_status": refresh.get("status"),
        "instruction": "这是进入条件事实，不是路线推荐；微调结果回收后先评估候选，模型切换后先完成结构与相图刷新。",
    }


def decision_branch_facts(state):
    """Keep nested generation flags for existing clients without copying the branch list."""
    facts = branch_facts(state)
    generation = facts["new_model_generation"]
    facts["new_model_generation"] = {
        key: value
        for key, value in generation.items()
        if key not in {"generated_branch_ids", "instruction"}
    }
    return facts, generation


def _stage_errors(action, facts):
    tool = action.get("tool") or action.get("action_type")
    params = action.get("parameters") or {}
    mode = params.get("mode")
    preparing = tool == "prepare_local_batch_files"
    if facts.get("initial_relax_mc_required") and (
        tool in {"update_mlip", "select_dft_candidates"}
        or (
            tool == "run_calculation_stage"
            and (action.get("stage") or params.get("stage")) != "simple_check"
        )
    ):
        yield "initial_relax_mc_required"
    if facts.get("model_refresh_pending") and tool not in {"pause_search", "restart_failed_task"}:
        allowed = preparing and (
            mode == "model_refresh_inputs"
            or (action.get("operation"), mode)
            in (
                ("sample_direct_extrapolation", "direct_extrapolation"),
                ("prepare_perturbation_recovery", "perturbation_recovery_inputs"),
                ("prepare_parent_first_recovery", "parent_first_recovery_inputs"),
            )
        )
        if not allowed:
            yield "new_model_structure_refresh_required"
    search = tool == "allocate_mc_bohb" or (
        preparing and mode in ("relax_inputs", "mc_inputs", "relax_mc_inputs")
    )
    downstream = search or tool == "select_dft_candidates"
    if downstream and facts.get("region_review_pending"):
        yield "region_branch_review_required_before_downstream_inputs"
    if facts.get("new_model_branch_required"):
        if downstream:
            yield "new_model_branch_generation_required"
        if tool == "generate_branches" and (
            params.get("module_execution_scope")
            or (params.get("sampling_mode") == "region_adaptive" and not params.get("regions"))
        ):
            yield "post_refresh_branch_generation_separate_review_required"


def operation_blocker(action, facts):
    """Use the same stage gates for discovery, drafting and live validation."""
    if error := next(_stage_errors(action, facts), None):
        return error
    if (action.get("tool") or action.get("action_type")) != "update_mlip":
        return None
    params = action.get("parameters") or {}
    decision = params.get("action", "RETRAIN_MLIP")
    if decision == "RETRAIN_MLIP" and facts.get("training_review_pending"):
        return "training_already_received_review_required"
    versions = facts.get("activatable_candidate_versions")
    if decision == "ACTIVATE_CANDIDATE_MODEL" and versions is not None:
        version = params.get("candidate_model_version")
        if not versions or (version is not None and version not in versions):
            return "candidate_not_awaiting_review"
    return None


def branch_entry_errors(action, state):
    tool = action.get("tool") or action.get("action_type")
    parameters = action.get("parameters") or {}
    mode = parameters.get("mode")
    errors = list(_stage_errors(action, _stage_facts(state)))
    if error := model_update_error(action, state):
        errors.append(error)
    if tool == "allocate_mc_bohb" or (
        tool == "prepare_local_batch_files"
        and mode in {"relax_mc_inputs", "relax_inputs", "mc_inputs"}
    ):
        from phase_agent.tools.state.retired_generations import retired_branch_ids

        if retired_branch_ids(state).intersection(action.get("target_ids") or []):
            errors.append("retired_generation_branch_not_available")
    mc = mc_entry_facts(state)
    if (
        mc["required"]
        and not mc["ready"]
        and (
            tool == "allocate_mc_bohb"
            or (tool == "prepare_local_batch_files" and parameters.get("mode") == "mc_inputs")
        )
    ):
        errors.append("mc_requires_recovered_relax_and_current_hull")
    return errors


def mc_entry_facts(state):
    """Read only prerequisites; the model still chooses among feasible actions."""
    required = bool(state.get("generation_history"))
    version = state.get("active_model_version") or (
        (state.get("confirmed_config") or {}).get("calculation") or {}
    ).get("mlip_version")
    hull_version = state.get("current_branch_hull_version")
    pool = (state.get("branch_hull_batches") or {}).get(hull_version) or {}
    diagrams = state.get("phase_diagrams") or state.get("phase_diagram_state") or {}
    diagram = diagrams.get("diagrams", diagrams).get("mlip") or {}
    ready = bool(
        version
        and hull_version
        and pool.get("records")
        and pool.get("model_version") == version
        and diagram.get("status") == "completed"
        and diagram.get("version")
        and diagram.get("model_version") == version
    )
    return {
        "required": required,
        "ready": ready,
        "model_version": version,
        "hull_reference_version": hull_version,
        "phase_diagram_version": diagram.get("version"),
        "instruction": "Generated branches are initial structures, not Relax results. The default is a prepare_relax_mc_batch package. Only for explicitly requested standalone MC allocation or mc_inputs, first prepare a separate prepare_local_batch_files action with mode=relax_inputs; the human uploads/submits, results are recovered and analyzed into a current-model Relax pool and completed MLIP hull. Only then choose MC steps and prepare its files. Never approve future MC allocation through the Relax preparation proposal. If inputs are already prepared or jobs pending, report upload/recovery status instead of repeating preparation.",
    }
