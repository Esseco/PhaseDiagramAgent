"""Narrow fixed protocol, not another executor or authorization policy."""

from copy import deepcopy
from phase_agent.configuration.schema.action_state_schema import normalize_action
from phase_agent.policies.file_approval import proposal_hash


def _plain_dft_batch(params):
    return bool(params) and all(
        key in {"mode", "bundle_type"} and value == "dft_inputs"
        for key, value in params.items()
    )


def dft_input_record(action, state):
    """None means unclassified; blocked means a known, deterministic prerequisite."""
    action = normalize_action(action)
    if (
        action["tool"] != "prepare_local_batch_files"
        or not _plain_dft_batch(action.get("parameters"))
        or not action.get("target_ids")
    ):
        return None
    ids = action["target_ids"]
    requested = set(ids)
    rows = state.get("tasks") or []
    tasks = {row.get("task_id"): row for row in rows}
    errors = []
    if sum(row.get("task_id") in requested for row in rows) != len(set(ids) & set(tasks)):
        errors.append("duplicate_registered_task_ids")
    if len(set(ids)) != len(ids):
        errors.append("duplicate_task_ids")
    if not state.get("confirmed_config_version") or not state.get("active_model_version"):
        errors.append("unknown_config_or_model_version")
    for key in ids:
        task = tasks.get(key)
        if task is None:
            errors.append("unregistered_task:" + key)
        elif not task.get("model_version"):
            errors.append("unknown_task_model:" + key)
        elif (
            task.get("stage") not in {"dft_relax", "dft_single_point"}
            or task.get("status") != "pending"
            or task.get("slurm_batch_id")
        ):
            errors.append("task_not_pending_dft:" + key)
    return {
        "protocol": "registered_dft_inputs/v1",
        "handler": "program",
        "status": "blocked" if errors else "passed",
        "target_ids": deepcopy(ids),
        "config_version": state.get("confirmed_config_version"),
        "model_version": state.get("active_model_version"),
        "task_digest": proposal_hash([tasks.get(key) for key in ids]),
        "checks": [
            "explicit_registered_task_scope",
            "pending_dft_without_submission",
            "known_config_and_model_versions",
        ],
        "unmet_conditions": errors,
        "execution_checks": "not_executed",
        "scientific_completion": "unknown",
        "authorization": "deferred_to_existing_approval_and_tool_validation",
    }


def _parent_model_errors(params, state, config, method):
    from pathlib import Path, PurePosixPath
    import re

    errors = []
    mlip_cfg = config.get("mlip") or {}
    direct_cfg = config.get("direct") or {}
    if method not in ("direct", "kmeans_pp"):
        errors.append("parent_first_sampling_method_invalid")
    if method == "direct" or "feature_model_path" in params or "feature_model_sha256" in params:
        f_path = params.get("feature_model_path")
        f_sha = params.get("feature_model_sha256")
        if method == "direct":
            f_path = (
                f_path
                or direct_cfg.get("feature_model_path")
                or mlip_cfg.get("feature_model_path")
            )
            f_sha = (
                f_sha
                or direct_cfg.get("feature_model_sha256")
                or mlip_cfg.get("feature_model_sha256")
            )
        if not (
            Path(str(f_path or "")).is_absolute()
            or PurePosixPath(str(f_path or "")).is_absolute()
        ):
            errors.append("missing_or_invalid_feature_model_path")
        if not re.fullmatch(r"[a-fA-F0-9]{64}", str(f_sha or "")):
            errors.append("missing_or_invalid_feature_model_sha256")
    model_sha = params.get("model_sha256") or mlip_cfg.get("model_sha256")
    if not model_sha:
        try:
            from phase_agent.tools.workflows.comparison_model_registry import (
                original_round_model,
            )

            model_entry, model_sha, _ = original_round_model(state, config or {}, "mace-mh-1")
            if not model_sha and isinstance(model_entry, dict):
                model_sha = model_entry.get("model_sha256")
        except (ValueError, KeyError, TypeError):
            model_sha = None
    if not re.fullmatch(r"[a-fA-F0-9]{64}", str(model_sha or "")):
        errors.append("missing_or_invalid_model_sha256")
    return errors


def initial_direct_record(action, state, *, config=None, manager=None):
    """Deterministic preflight for initial parent-first perturbation DIRECT."""
    import hashlib
    from pathlib import Path

    action = normalize_action(action)
    params = action.get("parameters") or {}
    mode = params.get("mode") or params.get("bundle_type")
    is_initial_direct = params.get("scope_id") == "initial_direct" or (
        params.get("sampling_method") == "direct" and "initial_parents" in params
    )
    if (
        action["tool"] != "prepare_local_batch_files"
        or mode != "parent_first_recovery_inputs"
        or not is_initial_direct
    ):
        return None
    errors = []
    if not state.get("confirmed_config_version") or not state.get("active_model_version"):
        errors.append("unknown_config_or_model_version")
    if state.get("dft_dataset_records") or state.get("initial_direct_sampling"):
        errors.append("initial_direct_already_completed")
    if not isinstance(params.get("initial_parents"), list) or not params.get("initial_parents"):
        errors.append("initial_parents_required")
    if config is not None:
        if params.get("confirmed") is not True:
            errors.append("confirmed_true_required")
        if params.get("round_evidence_digest") != "initial_direct_v1":
            errors.append("invalid_round_evidence_digest")
        if params.get("dft_parameters") != ((config.get("dft") or {}).get("parameters") or {}):
            errors.append("dft_parameters_mismatch")
        errors.extend(_parent_model_errors(params, state, config, "direct"))
        if (
            manager is not None
            and isinstance(params.get("initial_parents"), list)
            and params.get("initial_parents")
        ):
            try:
                from phase_agent.tools.workflows.parent_first_handoff import (
                    _resolve_initial_parents,
                )

                resolved = _resolve_initial_parents(
                    state, getattr(manager, "data", {}) or {}, params["initial_parents"]
                )
                structures = (getattr(manager, "data", {}) or {}).get("structures") or {}
                for item in resolved:
                    sid = (
                        item.get("structure_id") or item.get("record_id")
                        if isinstance(item, dict)
                        else item
                    )
                    row = structures.get(sid) or (item if isinstance(item, dict) else {})
                    src = Path(row.get("structure_path") or row.get("source_path") or "")
                    if not src.is_file():
                        errors.append(f"missing_parent_file:{sid}")
                    elif (
                        row.get("structure_sha256")
                        and hashlib.sha256(src.read_bytes()).hexdigest() != row["structure_sha256"]
                    ):
                        errors.append(f"parent_sha256_mismatch:{sid}")
            except (ValueError, KeyError, TypeError) as exc:
                errors.append(f"invalid_initial_parents:{exc}")
        elif isinstance(params.get("initial_parents"), list):
            for idx, item in enumerate(params["initial_parents"]):
                if isinstance(item, dict) and not item.get("structure_path"):
                    errors.append(f"invalid_initial_parents:missing_structure_path_at_{idx}")
                elif isinstance(item, dict) and item.get("structure_path"):
                    src = Path(str(item["structure_path"]))
                    if not src.is_file():
                        errors.append(f"missing_parent_file:{item.get('record_id', idx)}")
    return {
        "protocol": "initial_perturbation_direct/v1",
        "handler": "program",
        "status": "blocked" if errors else "passed",
        "config_version": state.get("confirmed_config_version"),
        "model_version": state.get("active_model_version"),
        "parent_count": len(params.get("initial_parents") or []),
        "checks": [
            "initial_scope_without_prior_dft",
            "explicit_initial_parents",
            "known_config_and_model_versions",
        ],
        "unmet_conditions": errors,
        "execution_checks": "not_executed",
        "scientific_completion": "unknown",
        "authorization": "deferred_to_existing_approval_and_tool_validation",
    }


def parent_first_input_record(action, state, *, config=None, manager=None):
    """Preflight for both initial_direct and extrapolation parent_first_recovery."""
    rec = initial_direct_record(action, state, config=config, manager=manager)
    if rec is not None:
        return rec

    action = normalize_action(action)
    params = action.get("parameters") or {}
    mode = params.get("mode") or params.get("bundle_type")
    if action["tool"] != "prepare_local_batch_files" or mode != "parent_first_recovery_inputs":
        return None
    if action.get("operation") not in {None, "", "prepare_parent_first_recovery"}:
        return None

    errors = []
    if not state.get("confirmed_config_version") or not state.get("active_model_version"):
        errors.append("unknown_config_or_model_version")
    if not isinstance(params.get("parent_record_ids"), list) or not params.get("parent_record_ids"):
        errors.append("parent_record_ids_required")
    if config is not None:
        if params.get("confirmed") is not True:
            errors.append("confirmed_true_required")
        if params.get("dft_parameters") != ((config.get("dft") or {}).get("parameters") or {}):
            errors.append("dft_parameters_mismatch")
        method = params.get("sampling_method", "kmeans_pp")
        errors.extend(_parent_model_errors(params, state, config, method))
    return {
        "protocol": "parent_first_recovery_inputs/v1",
        "handler": "program",
        "status": "blocked" if errors else "passed",
        "config_version": state.get("confirmed_config_version"),
        "model_version": state.get("active_model_version"),
        "parent_count": len(params.get("parent_record_ids") or []),
        "checks": [
            "confirmed_parent_first_parameters",
            "known_config_and_model_versions",
        ],
        "unmet_conditions": errors,
        "execution_checks": "not_executed",
        "scientific_completion": "unknown",
        "authorization": "deferred_to_existing_approval_and_tool_validation",
    }


_DETERMINISTIC_LOCAL_BATCH_MODES = frozenset(
    {
        "dft_inputs",
        "relax_mc_inputs",
        "relax_inputs",
        "mc_inputs",
        "ordering_search_inputs",
        "training_handoff_inputs",
        "mc_energy_repair_inputs",
        "model_refresh_inputs",
    }
)


def dft_recalculation_input_record(action, state):
    """Deterministic preflight for restart_failed_task (dft_recalculation)."""
    action = normalize_action(action)
    params = action.get("parameters") or {}
    if (
        action["tool"] != "restart_failed_task"
        or params.get("repair_profile") != "dft_recalculation"
    ):
        return None
    from phase_agent.agents.simulation.dft_recalculation import validate_action

    errors = []
    if not state.get("confirmed_config_version") or not state.get("active_model_version"):
        errors.append("unknown_config_or_model_version")
    try:
        validate_action(action, state)
    except ValueError as exc:
        errors.append(str(exc))
    return {
        "protocol": "dft_recalculation/v1",
        "handler": "program",
        "status": "blocked" if errors else "passed",
        "target_ids": deepcopy(action.get("target_ids") or []),
        "config_version": state.get("confirmed_config_version"),
        "model_version": state.get("active_model_version"),
        "checks": ["validated_failed_dft_targets", "known_config_and_model_versions"],
        "unmet_conditions": errors,
        "execution_checks": "not_executed",
        "scientific_completion": "unknown",
        "authorization": "deferred_to_existing_approval_and_tool_validation",
    }


_HUMAN_DIRECTED_ROUND_TOOLS = frozenset(
    {
        "generate_branches",
        "select_dft_candidates",
        "allocate_mc_bohb",
        "update_mlip",
    }
)


def allocate_mc_bohb_preflight_errors(action, config=None):
    """Synchronously validate allocate_mc_bohb parameters during draft."""
    action = normalize_action(action)
    if action.get("tool") != "allocate_mc_bohb":
        return []
    params = action.get("parameters") or {}
    errors = []
    mc_budget = params.get("mc_budget")
    if isinstance(mc_budget, bool) or not isinstance(mc_budget, int) or mc_budget <= 0:
        errors.append("invalid_mc_budget")
    exploration = params.get("exploration_fraction")
    minimum = ((config or {}).get("round_strategy") or {}).get("minimum_exploration_fraction", 0.1)
    if (
        not isinstance(exploration, (int, float))
        or isinstance(exploration, bool)
        or not minimum <= exploration <= 1
    ):
        errors.append("invalid_exploration_fraction")
    return errors


def human_directed_round_record(action, state, *, startup_identity=None):
    """Deterministic program preflight for human_directed scientific rounds."""
    rec = dft_recalculation_input_record(action, state)
    if rec is not None:
        return rec
    action = normalize_action(action)
    tool = action.get("tool")
    if tool not in _HUMAN_DIRECTED_ROUND_TOOLS:
        return None
    config_version = state.get("confirmed_config_version")
    model_version = state.get("active_model_version")
    if tool == "generate_branches" and not model_version and startup_identity:
        config_version = config_version or startup_identity.get("config_version")
        if config_version == startup_identity.get("config_version"):
            model_version = startup_identity.get("initial_model_version")
    errors = []
    if not config_version or not model_version:
        errors.append("unknown_config_or_model_version")
    if tool == "allocate_mc_bohb":
        errors.extend(allocate_mc_bohb_preflight_errors(action))
    return {
        "protocol": f"human_directed_{tool}/v1",
        "handler": "program",
        "status": "blocked" if errors else "passed",
        "config_version": config_version,
        "model_version": model_version,
        "checks": ["human_directed_scope", "known_config_and_model_versions"],
        "unmet_conditions": errors,
        "execution_checks": "not_executed",
        "scientific_completion": "unknown",
        "authorization": "deferred_to_existing_approval_and_tool_validation",
    }


def local_batch_input_record(action, state, *, config=None, manager=None):
    """Deterministic preflight for all prepare_local_batch_files modes across rounds."""
    rec = dft_input_record(action, state)
    if rec is not None:
        return rec
    rec = parent_first_input_record(action, state, config=config, manager=manager)
    if rec is not None:
        return rec
    action = normalize_action(action)
    params = action.get("parameters") or {}
    mode = params.get("mode") or params.get("bundle_type")
    if (
        action["tool"] != "prepare_local_batch_files"
        or mode not in _DETERMINISTIC_LOCAL_BATCH_MODES
        # Only plain all-pending packing can use the generic DFT preflight.
        or (mode == "dft_inputs" and (action.get("target_ids") or not _plain_dft_batch(params)))
    ):
        return None
    errors = []
    if not state.get("confirmed_config_version") or not state.get("active_model_version"):
        errors.append("unknown_config_or_model_version")
    if mode == "training_handoff_inputs" and params.get("confirmed") is not True:
        errors.append("confirmed_true_required")
    return {
        "protocol": f"{mode}/v1",
        "handler": "program",
        "status": "blocked" if errors else "passed",
        "config_version": state.get("confirmed_config_version"),
        "model_version": state.get("active_model_version"),
        "checks": ["known_config_and_model_versions", "deterministic_local_batch_scope"],
        "unmet_conditions": errors,
        "execution_checks": "not_executed",
        "scientific_completion": "unknown",
        "authorization": "deferred_to_existing_approval_and_tool_validation",
    }


def is_bound_branch_relax(action):
    """Match the validated program for local Relax of explicit branches."""
    params = action.get("parameters") or {}
    program = action.get("_simulation_program") or {}
    return (
        action.get("tool") == "prepare_local_batch_files"
        and action.get("operation") == "prepare_mlip_relax"
        and params.get("mode") == "relax_inputs"
        and params.get("selection_scope") == "target_ids"
        and bool(action.get("target_ids"))
        and program.get("protocol") == "relax_inputs/v1"
        and program.get("status") == "passed"
        and bool(program.get("config_version") and program.get("model_version"))
    )


def pending_input_action(rows):
    """Build a single input batch from existing tasks without allocating more work."""
    import hashlib
    import json
    from pathlib import Path

    stages = {t.get("stage") for t in rows}
    if not rows:
        return None
    if stages <= {"dft_relax", "dft_single_point"}:
        kind = "dft"
        reason = "为已批准的 DFT 任务准备 mat-core 提供的 atomate2 单点或优化输入。"
        purpose = "仅准备上传文件，不计算、不提交。"
    elif stages == {"deep_search"}:
        if any(not t.get("structure_path") or not Path(t["structure_path"]).is_file() for t in rows):
            return None
        kind = "mc"
        reason = "已分配 MC 预算且输入结构已回传；准备器核对 branch 引用并生成对应分配的上传文件。"
        purpose = f"为 {len(rows)} 个 MC task 准备最多10个任务一组的上传批次。"
    else:
        return None
    ids = [row["task_id"] for row in rows]
    digest = hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest()[:16]
    return {
        "tool": "prepare_local_batch_files",
        "task_key": f"prepare-{kind}-inputs:{digest}",
        "target_ids": ids,
        "parameters": {"mode": f"{kind}_inputs"},
        "budget": 0.0,
        "reason": reason,
        "expected_purpose": purpose,
        "decision_source": "debug_state_gate",
    }


def reserved_input_action(state):
    """One pending batch, already costed for the active configuration and model."""
    import math
    from datetime import datetime, timezone

    version, model = state.get("confirmed_config_version"), state.get("active_model_version")
    if not version or not model:
        return None
    rows = [t for t in state.get("tasks") or [] if t.get("status") == "pending"
            and not t.get("slurm_batch_id")]
    reservations = state.get("budget_reservations") or {}
    now = datetime.now(timezone.utc).isoformat()
    keys = set()
    for task in rows:
        key = task.get("task_key")
        budget = reservations.get(key) or {}
        cost = task.get("planned_relative_cost")
        if not key or key in keys or not isinstance(task.get("task_id"), str) or not task["task_id"]:
            return None
        if (task.get("mp_reference_id") or task.get("recovery_wait_waived")
                or task.get("relax_mc_bundle_id") or task.get("model_version") != model
                or task.get("generation_cycle") != len(state.get("generation_history") or [])):
            return None
        # DFT binds the model on the task and uses the reservation map key.
        # Tiered MC records its config version on the reservation.
        mc = task.get("stage") == "deep_search"
        if (budget.get("status") != "reserved" or budget.get("stage") != task.get("stage")
                or budget.get("config_version") != version
                or task.get("config_version", version if mc else None) != version
                or budget.get("model_version", None if mc else model) != model
                or budget.get("task_key", None if mc else key) != key
                or (budget.get("timeout_at") and budget["timeout_at"] <= now)):
            return None
        if (type(cost) not in (int, float) or not math.isfinite(cost) or cost <= 0
                or type(budget.get("reserved_cost")) not in (int, float)
                or budget["reserved_cost"] != cost):
            return None
        keys.add(key)
    action = pending_input_action(rows)
    if not action:
        return None
    ids = set(action["target_ids"])
    if len(ids) != len(rows) or sum(t.get("task_id") in ids for t in state["tasks"]) != len(ids):
        return None
    mode = action["parameters"]["mode"]
    from phase_agent.policies.branch_conditions import branch_entry_errors

    if mode == "mc_inputs":
        if (state.get("dedup_gate") or {}).get("status") != "ready":
            return None
        action["operation"] = "prepare_mlip_mc"
        action["stage"] = "deep_search"
        action["parameters"]["expected_task_ids"] = action["target_ids"]
        action["target_ids"] = []
    else:
        action["operation"] = "prepare_dft_inputs"
    if branch_entry_errors(action, state):
        return None
    action["decision_source"] = "reserved_task_inputs"
    record = local_batch_input_record(action, state)
    if not record or record["status"] != "passed":
        return None
    record["reservation_digest"] = proposal_hash([(t, reservations[t["task_key"]]) for t in rows])
    action["_simulation_program"] = record
    return action


def validate_program(record, action, state):
    if isinstance(record, dict) and record.get("protocol") == "verified_round/v1":
        from phase_agent.agents.strategic.fixed_round import round_record

        if round_record(action, state) != record:
            raise ValueError("verified_round_evidence_changed")
        return record
    if isinstance(record, dict) and "reservation_digest" in record:
        expected = reserved_input_action(state)
        if (not expected or record != expected["_simulation_program"]
                or any(action.get(k) != expected[k] for k in ("tool", "operation", "parameters", "target_ids"))):
            raise ValueError("simulation_program_stale_or_blocked; return to Strategic")
        return record
    current = local_batch_input_record(action, state) or human_directed_round_record(action, state)
    if current is None or current["status"] != "passed":
        raise ValueError("simulation_program_stale_or_blocked; return to Strategic")
    if isinstance(record, dict):
        for key in ("protocol", "config_version", "model_version"):
            if record.get(key) is not None and record.get(key) != current.get(key):
                raise ValueError("simulation_program_stale_or_blocked; return to Strategic")
        if record.get("task_digest") and record.get("task_digest") != current.get("task_digest"):
            raise ValueError("simulation_program_stale_or_blocked; return to Strategic")
    return current
