"""Keep the next proposal within the recovered stage's approval boundary."""


RETURN_NOTICES = frozenset({"已回收", "回收完毕", "回收完成", "已回传", "结果已回传", "回传完成"})


def _post_recovery_base_tools(state):
    if not (state.get("post_recovery_next_step_pending") or state.get("_recovery_just_approved")):
        return None
    from phase_agent.tools.workflows.model_refresh_state import current_model_refresh

    cycle = state.get("extrapolation_recovery_cycle") or {}
    refresh = current_model_refresh(state)
    if (
        cycle.get("status") == "awaiting_reviewed_dft_labels"
        and refresh.get("status") == "abandoned_extrapolation"
        and cycle.get("invalid_model_version") == state.get("active_model_version")
        and refresh.get("new_model_version") == state.get("active_model_version")
    ):
        if cycle.get("policy_version") == "epoch_refresh_v1":
            from phase_agent.evidence.extrapolation_recovery import recovery_label_facts

            if recovery_label_facts(state).get("status") == "complete":
                return {"prepare_local_batch_files", "update_mlip"}
        return {"prepare_local_batch_files", "select_dft_candidates"}
    if refresh and refresh.get("status") != "completed":
        # A completed model switch establishes a newer stage than old DFT/MC
        # recovery markers. Its own gate still controls exact targets/approval.
        return {"prepare_local_batch_files"}
    from phase_agent.policies.model_generation import new_model_generation_facts

    generation = new_model_generation_facts(state)
    if (
        generation["post_refresh"]
        and generation["ready"]
        and not generation["first_search_completed"]
    ):
        # Current-model branch registration supersedes older recovery markers.
        return {"prepare_local_batch_files", "generate_branches", "select_dft_candidates"}
    from phase_agent.evidence.task_failure_facts import retryable_tasks

    # Legacy acknowledgements may lack stage names. Use the registered failures.
    if retryable_tasks(state):
        from phase_agent.agents.common.post_dft_review import REVIEW_TOOLS

        return set(REVIEW_TOOLS) | {"restart_failed_task"}
    stages = set((state.get("recovery_acknowledgement") or {}).get("source_stages") or [])
    dft_recovered = bool(stages & {"dft_single_point", "dft_relax"})
    if not stages:
        # Older confirmations did not record stages; use current model evidence.
        from phase_agent.evidence.post_dft_assessment import post_dft_assessment

        dft_recovered = bool(post_dft_assessment(state, state.get("confirmed_config") or {}))
    if dft_recovered:
        from phase_agent.agents.common.post_dft_review import REVIEW_TOOLS

        return set(REVIEW_TOOLS) - {"restart_failed_task"}
    tools = {"select_dft_candidates", "generate_branches"}
    from phase_agent.policies.branch_conditions import first_mlip_search_completed

    history = (state.get("confirmed_config") or {}).get("history_dft") or {}
    if (
        history.get("enabled") is True
        and state.get("history_dft_replacements")
        and first_mlip_search_completed(state)
    ):
        tools.add("update_mlip")
    return tools


def post_recovery_tools(state):
    """Expose exact candidate-frame relaxation in a recovered selection stage."""
    base = _post_recovery_base_tools(state)
    if base is None:
        return None
    options = ((state.get("confirmed_config") or {}).get("mp_competing_phases") or {})
    if "select_dft_candidates" in base and _mp_reference_available(options):
        return base | {"prepare_local_batch_files"}
    from phase_agent.evidence.unknown_gs_dft import is_authorized_unknown_gs_tasks

    unknown = state.get("unknown_gs_dft_authorization") or {}
    unknown_ids = set((unknown.get("candidate_frame_sha256") or {}))
    if "select_dft_candidates" in base and unknown_ids:
        tasks = [
            t
            for t in state.get("tasks") or []
            if (t.get("object_id") or t.get("structure_id")) in unknown_ids
            and t.get("stage") == "dft_single_point"
            and t.get("status") == "pending"
        ]
        if is_authorized_unknown_gs_tasks(state, tasks):
            return base | {"prepare_local_batch_files"}
    auth = state.get("exact_candidate_relax_authorization") or {}
    if (
        base is None
        or "select_dft_candidates" not in base
        or auth.get("status") != "approved_for_preparation"
        or auth.get("model_version") != state.get("active_model_version")
        or auth.get("config_version") != state.get("confirmed_config_version")
        or not auth.get("candidate_frame_sha256")
    ):
        return base
    return base | {"prepare_local_batch_files"}


def exact_recovery_scope_errors(action, state):
    """Do not widen the pre-existing recovery gate to other preparation modes."""
    base = _post_recovery_base_tools(state)
    if (
        base is None
        or "prepare_local_batch_files" in base
        or action.get("tool") != "prepare_local_batch_files"
    ):
        return []
    params = action.get("parameters") or {}
    options = ((state.get("confirmed_config") or {}).get("mp_competing_phases") or {})
    if (
        "select_dft_candidates" in base
        and action.get("operation") == "prepare_mp_competing_dft"
        and params.get("mode") == "mp_competing_dft_inputs"
        and _mp_reference_available(options)
    ):
        return []
    if (
        "select_dft_candidates" in base
        and action.get("operation") == "prepare_dft_inputs"
        and params == {"mode": "dft_inputs"}
    ):
        from phase_agent.evidence.unknown_gs_dft import is_authorized_unknown_gs_tasks

        targets = action.get("target_ids") or []
        tasks = [t for t in state.get("tasks") or [] if t.get("task_id") in set(targets)]
        if len(tasks) == len(targets) and is_authorized_unknown_gs_tasks(state, tasks):
            return []
    if (
        "select_dft_candidates" in base
        and params.get("mode") == "relax_inputs"
        and params.get("selection_scope") == "candidate_ids"
        and action.get("operation") == "prepare_mlip_relax"
        and (state.get("exact_candidate_relax_authorization") or {}).get("status")
        == "approved_for_preparation"
        and (state.get("exact_candidate_relax_authorization") or {}).get("model_version")
        == state.get("active_model_version")
        and (state.get("exact_candidate_relax_authorization") or {}).get("config_version")
        == state.get("confirmed_config_version")
        and params.get("candidate_frame_sha256")
        == (state.get("exact_candidate_relax_authorization") or {}).get("candidate_frame_sha256")
        and set(action.get("target_ids") or []) == set(params.get("candidate_frame_sha256") or {})
    ):
        return []
    return ["post_recovery_only_exact_candidate_relax_allowed"]


def _mp_reference_available(options):
    return options.get("enabled") is True and options.get("shared_repo_path") and options.get("protocol_id")


def legacy_post_recovery_plan_ids(state):
    """One read-only compatibility check shared by display, review and cleanup."""
    pending = state.get("pending_execution_policies") or {}
    if not state.get("recovery_acknowledgement"):
        return []
    old_dft = any(
        ((row.get("agent_proposal") or {}).get("raw_action") or {}).get("tool")
        == "select_dft_candidates"
        and not (
            ((row.get("agent_proposal") or {}).get("raw_action") or {}).get("parameters") or {}
        ).get("prepare_inputs_after_approval")
        for row in pending.values()
    )
    if state.get("post_recovery_next_step_pending") and not old_dft:
        return []
    from phase_agent.tools.workflows.model_refresh_state import current_model_refresh

    stale = []
    for key, row in pending.items():
        action = (row.get("agent_proposal") or {}).get("raw_action") or {}
        params = action.get("parameters") or {}
        preview = params.get("refresh_preview") or params.get("relax_mc_preview") or {}
        if current_model_refresh(state) and (
            preview.get("new_model_version") or preview.get("model_version")
        ) == state.get("active_model_version"):
            continue
        if (
            (
                action.get("tool")
                in {"prepare_local_batch_files", "prepare_relax_mc_inputs", "select_dft_candidates"}
                and not params.get("prepare_inputs_after_approval")
            )
            or action.get("mode") == "relax_mc_inputs"
            or params.get("mode") == "relax_mc_inputs"
        ):
            stale.append(key)
    return stale
