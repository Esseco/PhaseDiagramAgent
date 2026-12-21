"""Configurable limits for the single evidence-driven scientific workflow."""

from copy import deepcopy
import math


def settings(config):
    workflow = config.get("workflow") or {}
    legacy = (config.get("agent") or {}).get("adaptive") or {}
    training = (config.get("mlip_finetune") or {}).get("training") or {}
    minimum = workflow.get(
        "finetune_min_new_dft",
        legacy.get(
            "N_min",
            training.get(
                "minimum_new_dft_records",
                ((config.get("qbc") or {}).get("retrain") or {}).get("minimum_new_dft_records", 10),
            ),
        ),
    )
    maximum = workflow.get("finetune_max_new_dft", legacy.get("N_max"))
    baseline = (config.get("run") or {}).get("total_quota", config.get("total_quota", 900))
    batch = workflow.get("branch_batch_size")
    if batch is None:
        batch = legacy.get("branch_batch_size")
        if batch is None and any(
            key in legacy for key in ("branch_batch_fraction", "branch_batch_max")
        ):
            ratio = legacy.get("branch_batch_fraction", 0.4)
            cap = legacy.get("branch_batch_max", 300)
            if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not 0 < ratio <= 1:
                raise ValueError("workflow_legacy_branch_fraction_invalid")
            if type(cap) is not int or cap <= 0:
                raise ValueError("workflow_legacy_branch_max_invalid")
            batch = min(cap, max(1, math.ceil(baseline * ratio)))
        if batch is None:
            batch = baseline
    if type(batch) is not int or batch <= 0:
        raise ValueError("workflow.branch_batch_size_must_be_positive_integer")
    if type(minimum) is not int or minimum <= 0:
        raise ValueError("workflow.finetune_min_new_dft_must_be_positive_integer")
    if maximum is not None and (type(maximum) is not int or maximum < minimum):
        raise ValueError("workflow.finetune_max_new_dft_requires_integer_ge_minimum")
    return {
        "branch_batch_size": batch,
        "finetune_min_new_dft": minimum,
        "finetune_max_new_dft": maximum,
    }


def normalize_workflow_state(state, *, _owned=False):
    """Archive scheduling metadata, preserving real jobs and frozen scientific approvals."""
    current = state if _owned else deepcopy(state)
    legacy = {}
    for key in (
        "search_mode",
        "search_mode_review",
        "search_mode_reviewed_stages",
        "adaptive",
    ):
        if key in current:
            legacy[key] = current.pop(key)
    pending = current.get("pending_execution_policies") or {}
    if "__search_mode__" in pending:
        legacy["switch_proposal"] = pending.pop("__search_mode__")
    if legacy:
        current.setdefault("workflow_migration_history", []).append(legacy)
    current["workflow_version"] = "unified-v1"
    return current


def active_tasks(state):
    # Waiving a wait does not cancel a submitted calculation or authorize a model switch.
    from phase_agent.tools.state.task_waiting import UNSETTLED_STATUSES

    rows = {}
    for source in ("pending_tasks", "tasks"):
        for index, row in enumerate(state.get(source) or []):
            rows[row.get("task_id") or (source, index)] = row
    return [row for row in rows.values() if row.get("status") in UNSETTLED_STATUSES]


def new_dft_ids(state, config):
    from phase_agent.science.dft.spin_acceptance import spin_standard_passed

    model = state.get("active_model") or config.get("mlip") or {}
    version = (
        state.get("active_model_version")
        or model.get("version")
        or (config.get("calculation") or {}).get("mlip_version")
        or model.get("name")
    )
    ids = set()
    for row in state.get("new_dft_records") or []:
        energy = row.get("energy")
        identity = row.get("data_id") or row.get("task_id")
        if (
            identity
            and row.get("status") == "completed"
            and row.get("converged") is True
            and row.get("checks_passed") is True
            and isinstance(energy, (int, float))
            and not isinstance(energy, bool)
            and math.isfinite(energy)
            and spin_standard_passed(row)
            and row.get("model_version") in {None, version}
        ):
            ids.add(identity)
    return ids


def branch_batch_errors(action, config):
    from phase_agent.policies.region_sampling import is_region, errors

    if is_region(action):
        return errors(action.get("parameters") or {})
    params = action.get("parameters") or {}
    if params.get("generation_plan"):
        rows = params["generation_plan"]
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            return ["branch_generation_plan_invalid"]
        counts = [row.get("quota") for row in rows]
    elif params.get("quotas") is not None:
        if not isinstance(params["quotas"], dict):
            return ["branch_quotas_invalid"]
        counts = list(params["quotas"].values())
    else:
        counts = [params.get("total_quota")]
    if counts == [None]:
        return ["branch_requires_explicit_quota"]
    if (
        not counts
        or any(type(count) is not int or count < 0 for count in counts)
        or sum(counts) <= 0
    ):
        return ["branch_quota_requires_nonnegative_integer_and_positive_total"]
    total = sum(counts)
    if "total_quota" in params and (
        type(params["total_quota"]) is not int or params["total_quota"] != total
    ):
        return ["branch_total_quota_mismatch"]
    from phase_agent.policies.adaptive_branch_count import is_adaptive_generation

    if is_adaptive_generation(action):
        if total < 100:
            return ["branch_batch_below_minimum_100"]
        return ["branch_batch_exceeds_limit"] if total > 1000 else []
    return ["branch_batch_exceeds_limit"] if total > settings(config)["branch_batch_size"] else []


def action_errors(action, state, config):
    policy = settings(config)
    tool = action.get("tool") or action.get("action_type")
    params = action.get("parameters") or {}
    errors = branch_batch_errors(action, config) if tool == "generate_branches" else []
    from phase_agent.evidence.dft_failure_policy import failure_guard_facts
    needs_analysis = failure_guard_facts(state).get("status") == "awaiting_analysis"
    if needs_analysis and (
        tool in {"generate_branches", "allocate_mc_bohb", "select_dft_candidates", "select_candidates",
                 "update_mlip", "run_calculation_stage", "restart_failed_task", "reevaluate_candidates"}
        or (tool == "prepare_local_batch_files" and params.get("mode") not in {"relax_mc_results", "ordering_search_results"})
    ):
        errors.append("dft_failure_analysis_required")
    cycle = state.get("extrapolation_recovery_cycle") or {}
    if cycle.get("status") == "awaiting_reviewed_dft_labels":
        if tool in {"generate_branches", "allocate_mc_bohb", "select_candidates", "prepare_dedup_batch", "reevaluate_candidates"} or (
            tool == "prepare_local_batch_files" and params.get("mode") in {"relax_inputs", "mc_inputs", "relax_mc_inputs"}
        ) or (tool == "run_calculation_stage" and (action.get("stage") or params.get("stage")) not in {"dft_single_point", "dft_relax"}):
            errors.append("extrapolation_recovery_dft_labels_required")
        if tool == "update_mlip":
            from phase_agent.evidence.extrapolation_recovery import recovery_label_facts, recovery_model_matches_labels

            if recovery_label_facts(state)["status"] != "complete":
                errors.append("extrapolation_recovery_dft_labels_required")
            elif params.get("action") == "ACTIVATE_CANDIDATE_MODEL" and not recovery_model_matches_labels(state, params.get("candidate_model_version")):
                errors.append("extrapolation_recovery_candidate_training_scope_unverified")
    from phase_agent.agents.reliability.extrapolation_round import (
        required_direct_round, unquarantined_direct_round,
    )

    pending_quarantine = unquarantined_direct_round(state)
    if pending_quarantine and (tool in {"generate_branches", "select_dft_candidates", "update_mlip", "run_calculation_stage", "allocate_mc_bohb"}
                               or (tool == "prepare_local_batch_files" and params.get("mode") in {"dft_inputs", "relax_inputs", "mc_inputs", "relax_mc_inputs"})):
        errors.append("direct_recovery_quarantine_required:" + pending_quarantine)
    required = required_direct_round(state)
    if required and (tool in {"generate_branches", "select_dft_candidates", "update_mlip", "run_calculation_stage", "allocate_mc_bohb"}
                     or (tool == "prepare_local_batch_files" and params.get("mode") in {"dft_inputs", "relax_inputs", "mc_inputs", "relax_mc_inputs"})):
        errors.append("reliability_direct_sampling_required:" + required["scope_id"])
    if tool == "update_mlip" and params.get("action", "RETRAIN_MLIP") == "RETRAIN_MLIP":
        if (len(new_dft_ids(state, config)) < policy["finetune_min_new_dft"]
            and (config.get("history_dft") or {}).get("enabled") is not True):
            errors.append("finetune_min_new_dft_not_reached")
        from phase_agent.tools.state.prepared_unsubmitted import verified_ids

        verified_unsubmitted = (
            verified_ids(state)
            if params.get("prepare_inputs_only") is True
            and (action.get("_decision_team") or {}).get("backend") == "codex_native"
            and action.get("_simulation_plan")
            else set()
        )
        if any(row.get("task_id") not in verified_unsubmitted and not row.get("mp_reference_id")
               for row in active_tasks(state)):
            errors.append("fine_tune_waits_for_inflight_tasks")
    stage = action.get("stage") or params.get("stage")
    direct_dft = tool == "run_calculation_stage" and stage in {
        "dft_single_point",
        "dft_relax",
    }
    from phase_agent.tools.budget.check_budget import budget_is_hard, history_only_dft

    if (
        budget_is_hard(config.get("budgets"))
        and (direct_dft or (tool == "select_dft_candidates" and not history_only_dft(config)))
        and policy["finetune_max_new_dft"] is not None
    ):
        if direct_dft:
            selected = set(action.get("target_ids") or [])
        else:
            decisions = params.get("decisions") or []
            if not isinstance(decisions, list) or any(
                not isinstance(row, dict) for row in decisions
            ):
                return errors + ["dft_decisions_require_object_array"]
            selected = {
                row.get("candidate_id")
                for row in decisions
                if row.get("action") in {"DFT_SINGLE_POINT", "DFT_RELAX"}
            }
            history = params.get("history_replacements")
            if (config.get("history_dft") or {}).get("enabled") is True and isinstance(history, dict):
                matches = history.get("matches") or []
                if isinstance(matches, list) and all(isinstance(row, dict) for row in matches):
                    selected -= {row.get("candidate_id") for row in matches}
        if not selected:
            return errors
        inflight = {
            row.get("structure_id") or row.get("object_id") or row.get("task_id")
            for row in active_tasks(state)
            if row.get("stage") in {"dft_single_point", "dft_relax"} and not row.get("mp_reference_id")
        }
        if (
            len(new_dft_ids(state, config)) + len(inflight | selected)
            > policy["finetune_max_new_dft"]
        ):
            errors.append("dft_accumulation_exceeds_finetune_max")
    return errors


def needs_human(action, config):
    tool = action.get("tool") or action.get("action_type")
    params = action.get("parameters") or {}
    if tool == "restart_failed_task" and params.get("repair_profile") == "dft_recalculation":
        return True
    if tool == "generate_branches":
        system = config.get("system_config") or config.get("system") or {}
        cap = (
            (system.get("H_generation") or {}).get("first_round_max_det_H")
            or (config.get("generation_options") or {}).get("max_det_H")
            or (config.get("generation_actions") or {}).get("first_round_max_det_H")
        )
        caps = [params["max_det_H"]] if "max_det_H" in params else []
        caps.extend(row["max_det_H"] for row in params.get("regions") or [])
        caps.extend(
            row["max_det_H"] for row in params.get("generation_plan") or [] if "max_det_H" in row
        )
        return bool(
            caps and (cap is None or any(type(value) is not int or value > cap for value in caps))
        )
    if tool == "select_dft_candidates":
        return any(
            isinstance(row, dict) and row.get("action") == "DFT_RELAX"
            for row in params.get("decisions") or []
        )
    if (
        tool == "run_calculation_stage"
        and (action.get("stage") or params.get("stage")) == "dft_relax"
    ):
        return True
    return tool == "update_mlip" and params.get("action") == "ACTIVATE_CANDIDATE_MODEL"
