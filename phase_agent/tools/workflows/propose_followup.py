"""Prepare one next approval after a local milestone; never carry permission."""

from copy import deepcopy


def propose_after_generation(frame, result, *, event_loop):
    if result.get("module_preparation"):
        return result
    client = frame.get("agent_client")
    if getattr(client, "_codex_structured", False) or getattr(client, "_decision_source", None) == "codex":
        # Codex owns the next decision; do not invoke the configured project model.
        return result
    if frame.get("execution_mode") != "interactive" or not callable(frame.get("agent_client")):
        return result
    if result.get("status") != "completed":
        return result
    state = result.get("state") or {}
    if state.get("pending_execution_policies") or state.get("pending_tasks"):
        return result
    refresh = result.get("completed_refresh") or next(
        (
            event["completed_refresh"]
            for event in reversed(result.get("events") or [])
            if event.get("completed_refresh")
        ),
        None,
    )
    if refresh:
        from phase_agent.tools.state.task_waiting import active_pending_tasks

        if (
            refresh.get("model_version") != state.get("active_model_version")
            or (state.get("model_refresh") or {}).get("status") != "completed"
            or active_pending_tasks(state.get("tasks") or [])
        ):
            return result
        result = {**result, "completed_refresh": deepcopy(refresh)}
    completed = next(
        (
            event
            for event in reversed(result.get("events") or [])
            if (event.get("execution") or {}).get("status") == "completed"
            and (event.get("action") or event.get("final_action") or {}).get("tool")
            in {
                "generate_branches",
                "select_candidates",
                "adjust_strategy",
                "reevaluate_candidates",
            }
        ),
        None,
    )
    if completed is None and not refresh:
        return result
    completed = completed or {}
    tool = (
        "model_refresh"
        if refresh
        else (completed.get("action") or completed.get("final_action") or {})["tool"]
    )
    payload = (completed.get("execution") or {}).get("result") or {}
    summary = payload.get("summary") or {}
    if tool == "generate_branches" and (
        payload.get("status") == "paused_for_review"
        or (summary.get("sampling_report") or {}).get("status") == "paused_for_review"
        or summary.get("initialization_failed_branches")
    ):
        return result
    if tool == "generate_branches" and not summary.get("registered_structures"):
        return result
    invocation = (
        str(frame.get("invocation_id") or completed.get("record_id") or "completed")
        + ":next-proposal"
    )
    if refresh:
        goal = "刷新已完成，结合覆盖缺口提出生成当前模型新branch的方案。部分刷新不代表全面覆盖。"
    elif tool == "generate_branches":
        goal = "核对新登记的 branch，使用 operation=prepare_relax_mc_batch、parameters.mode=relax_mc_inputs。"
    else:
        goal = f"{tool} 已完成，依据最新产出提出下一项方案。"
    context = {
        **(frame.get("context") or {}),
        "unified_dialogue": True,
        "proposal_only": True,
        "user_message": goal + "展示范围和预算，禁止执行或提交下一项任务。",
    }
    try:
        following = event_loop(
            state,
            frame["config_session"],
            registry=frame["effective_registry"],
            agent_client=frame["agent_client"],
            context=context,
            execution_mode="interactive",
            human_feedback=None,
            replay_record=None,
            max_steps=1,
            invocation_id=invocation,
            state_path=frame.get("state_path") or frame["effective_config"].get("state_path"),
            approval_directory=frame.get("approval_directory")
            or frame["effective_config"].get("approval_directory"),
        )
    except Exception as error:
        # Generation remains completed; failure to prepare the next approval
        # must not turn a successful scientific action into a retry request.
        return {**result, "followup_error": f"{type(error).__name__}: {error}"}
    if following.get("status") != "awaiting_approval":
        return {
            **result,
            "followup_note": following.get("reason")
            or following.get("answer")
            or "下一步方案尚未通过校验。",
            "state": following.get("state") or state,
        }
    combined = {**result, **following}
    combined["events"] = [*(result.get("events") or []), *(following.get("events") or [])]
    combined["steps_executed"] = result.get("steps_executed", 1)
    combined["completed_action"] = {"tool": tool, "summary": deepcopy(summary)}
    if tool == "generate_branches":
        combined["completed_generation"] = deepcopy(summary)
    combined["submitted"] = result.get("submitted", False)
    return combined
