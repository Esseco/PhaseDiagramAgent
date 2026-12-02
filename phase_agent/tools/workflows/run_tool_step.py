"""Confirmed-config tool step with an explicit execution policy gate."""

from __future__ import annotations

from phase_agent.interface_compatibility import call_with_optimizations

from copy import deepcopy
from typing import Any

from phase_agent.agents.strategic.propose_tool_action import (
    _apply_generation_defaults,
    propose_agent_tool_action,
)
from phase_agent.agents.strategic.revise_tool_proposal import revise_tool_proposal
from phase_agent.persistence.memory.decision_memory import (
    update_long_term_advice,
    update_long_term_memory,
)
from phase_agent.tools.dispatch.execute_tool_action import execute_tool_action
from phase_agent.policies.execution_policy import apply_execution_policy, build_agent_proposal
from phase_agent.tools.budget.reserve_action_budget import reserve_action_budget
from phase_agent.tools.budget.record_budget_usage import record_budget_usage
from phase_agent.tools.workflows.tool_outcomes import (
    _audit_record,
    _upsert_record,
    _store_completed,
    _policy_rejection,
    _apply_execution_result,
    resumable_approval_wait,
)
from phase_agent.policies.validate_tool_action import validate_tool_action
from phase_agent.tools.state.state_manager import agent_state_summary, update_state_snapshot
from phase_agent.tools.workflows.compact_action_history import compact_action_history


def _model_failure_action(action):
    return action.get("decision_source") == "rule" and str(
        action.get("fallback_reason") or ""
    ).startswith("llm_failed:")


def run_tool_step(
    state: dict | None,
    session: dict,
    *,
    registry: dict,
    agent_client=None,
    context=None,
    execute=False,
    invocation_id=None,
    execution_mode: str | None = None,
    human_feedback: str | dict[str, Any] | None = None,
    replay_record: dict[str, Any] | None = None,
    tool_graph=None,
) -> dict:
    """Run explicit proposal → approval → validation → tool → audit graph nodes."""
    from phase_agent.graphs.actions.graph import run_tool_action_graph

    stages = tool_step_stages(
        state,
        session,
        registry=registry,
        agent_client=agent_client,
        context=context,
        execute=execute,
        invocation_id=invocation_id,
        execution_mode=execution_mode,
        human_feedback=human_feedback,
        replay_record=replay_record,
    )
    return run_tool_action_graph(tool_graph=tool_graph, registry=registry, **stages)


def tool_step_stages(
    state,
    session,
    *,
    registry,
    agent_client=None,
    context=None,
    execute=False,
    invocation_id=None,
    execution_mode=None,
    human_feedback=None,
    replay_record=None,
):
    """Expose existing callbacks without invoking them or changing their order."""
    return dict(
        initialize=lambda: _initialize_tool_step(
            state,
            session,
            registry=registry,
            agent_client=agent_client,
            context=context,
            execute=execute,
            invocation_id=invocation_id,
            execution_mode=execution_mode,
            human_feedback=human_feedback,
            replay_record=replay_record,
        ),
        refresh=_refresh_graph_gate,
        prepare=_prepare_tool_proposal,
        simulation_plan=_simulation_plan_node,
        approve=_approval_graph_node,
        validate=_validation_graph_node,
        dispatch=_dispatch_graph_node,
        simulation_check=_simulation_check_node,
        finish=_finish_graph_node,
    )


def _initialize_tool_step(
    state: dict | None,
    session: dict,
    *,
    registry: dict,
    agent_client=None,
    context=None,
    execute=False,
    invocation_id=None,
    execution_mode: str | None = None,
    human_feedback: str | dict[str, Any] | None = None,
    replay_record: dict[str, Any] | None = None,
) -> dict:
    """Propose, gate, validate, and optionally execute one tool action.

    Interactive mode returns ``awaiting_approval`` on the first call. Call it
    again with the same ``invocation_id`` and ``human_feedback`` to continue.
    """
    current = (
        state
        if (context or {}).get("_event_state_owned") and state is not None
        else deepcopy(
            state
            or {
                "status": "ready",
                "tasks": [],
                "decisions": [],
                "action_records": [],
                "effective_decisions": {},
                "invocations": {},
                "pending_execution_policies": {},
            }
        )
    )
    current.setdefault("action_records", [])
    current.setdefault("pending_execution_policies", {})
    invocations = current.get("invocations")
    if isinstance(invocations, dict):
        cached = invocations.get(invocation_id)
    elif isinstance(invocations, list):
        cached = next(
            (
                row
                for row in invocations
                if isinstance(row, dict) and row.get("invocation_id") == invocation_id
            ),
            None,
        )
    else:
        cached = None
    waiting = (
        cached is not None
        and invocation_id in current["pending_execution_policies"]
        and resumable_approval_wait(cached)
        and not any(
            task.get("parent_decision_id") == invocation_id for task in current.get("tasks") or []
        )
    )
    if cached is not None and not waiting:
        pending = current["pending_execution_policies"].get(invocation_id) or {}
        proposed = pending.get("agent_proposal")
        completed = cached.get("agent_proposal")
        conflicting = bool(proposed) and (
            (
                completed is not None
                and compact_action_history({"agent_proposal": proposed})
                != compact_action_history({"agent_proposal": completed})
            )
            or (completed is None and int(pending.get("revision", 0)) > 0)
        )
        if conflicting and cached.get("status") in {
            "completed",
            "failed",
            "rejected",
            "rejected_by_user",
            "not_configured",
            "paused",
            "cancelled",
            "budget_exhausted",
        }:
            rejecting = (
                isinstance(human_feedback, dict) and human_feedback.get("decision") == "reject"
            )
            if rejecting:
                current["pending_execution_policies"].pop(invocation_id, None)
            return {
                "status": "rejected_by_user" if rejecting else "proposal_context_changed",
                "state": current,
                "submitted": False,
                "idempotent_replay": False,
                "reason": (
                    "已取消尚未执行的新版冲突方案，旧动作回执保留。下一步：重新提出使用新编号的具体方案，再审批。"
                    if rejecting
                    else "此编号已有已处理回执，不能当作新版方案执行或重放旧动作。下一步：拒绝该冲突方案后，重新提出使用新编号的方案；未执行。"
                ),
            }
        return {
            **deepcopy(current["invocations"][invocation_id]),
            "state": current,
            "idempotent_replay": True,
        }

    explicit_mode = execution_mode is not None
    mode = execution_mode or ("autonomous" if execute else "dry_run")
    config = (
        (session.get("confirmed_snapshot") or {}).get("config")
        if session.get("status") == "confirmed"
        else session.get("config", {})
    )
    if session.get("status") == "confirmed":
        snapshot = session["confirmed_snapshot"]
        snapshot_version = snapshot["config_version"]
        bound_version = current.get("confirmed_config_version")
        if bound_version is None or (
            bound_version != snapshot_version and _can_rebind_empty_run(current)
        ):
            # A config can be confirmed after an empty/debug run has already
            # created state.json.  Rebind only before any scientific work or
            # reservation exists; populated runs must never mix versions.
            current["confirmed_config_version"] = snapshot_version
            current["confirmed_config"] = deepcopy(snapshot["config"])
        elif bound_version != snapshot_version:
            return {
                "status": "configuration_version_mismatch",
                "execution_mode": mode,
                "reason": f"当前运行绑定 {bound_version}，新配置为 {snapshot_version}；已有任务或预算记录，不能直接混用。",
                "agent_proposal": None,
                "final_action": None,
                "action": None,
                "validation": None,
                "execution": None,
                "execution_result": None,
                "state": current,
                "idempotent_replay": False,
            }
    # Frozen actions revalidate current facts and rebuild the snapshot after execution.
    if not (context or {}).get("saved_input_only"):
        current = call_with_optimizations(
            update_state_snapshot,
            current,
            config_version=current.get("confirmed_config_version"),
            _optimizations={"_owned": True},
        )
    return {
        "_graph_prepared": True,
        "current": current,
        "mode": mode,
        "config": config,
        "explicit_mode": explicit_mode,
        "session": session,
        "registry": registry,
        "agent_client": agent_client,
        "context": context,
        "execute": execute,
        "invocation_id": invocation_id,
        "human_feedback": human_feedback,
        "replay_record": replay_record,
    }


def _refresh_graph_gate(frame):
    current = frame["current"]
    mode = frame["mode"]
    config = frame["config"]
    explicit_mode = frame["explicit_mode"]
    session = frame["session"]
    registry = frame["registry"]
    agent_client = frame["agent_client"]
    context = frame["context"]
    execute = frame["execute"]
    invocation_id = frame["invocation_id"]
    human_feedback = frame["human_feedback"]
    replay_record = frame["replay_record"]
    from phase_agent.tools.workflows.model_refresh_gate import run_model_refresh_gate

    direct_scope = getattr(agent_client, "_explicit_direct_scope", None)
    gate_context = {**(context or {}), "explicit_direct_scope": direct_scope}
    refresh_result = run_model_refresh_gate(
        current,
        session,
        registry=registry,
        context=gate_context,
        human_feedback=human_feedback,
        mode=mode,
        pending_key=invocation_id or "__single_interactive_action__",
    )
    if refresh_result is not None:
        return refresh_result
    return frame


def _prepare_tool_proposal(frame):
    from phase_agent.tools.workflows.mc_coverage_choice import resolve

    resolved = resolve(frame)
    if resolved is not None:
        return resolved
    if (frame.get("context") or {}).get("unified_dialogue"):
        from phase_agent.tools.workflows.react_proposal import prepare_react_proposal

        return prepare_react_proposal(frame)
    current = frame["current"]
    mode = frame["mode"]
    config = frame["config"]
    explicit_mode = frame["explicit_mode"]
    session = frame["session"]
    registry = frame["registry"]
    agent_client = frame["agent_client"]
    context = frame["context"]
    execute = frame["execute"]
    invocation_id = frame["invocation_id"]
    human_feedback = frame["human_feedback"]
    replay_record = frame["replay_record"]
    decision_state = agent_state_summary(current, manager=(context or {}).get("manager"))
    decision_state["user_message"] = str((context or {}).get("user_message") or "")

    pending_key = invocation_id or "__single_interactive_action__"
    stored = current["pending_execution_policies"].get(pending_key)
    from phase_agent.evidence.project_authority import project_identity

    if (
        (stored or {}).get("project_identity")
        and (
            not isinstance(human_feedback, dict)
            or human_feedback.get("decision") not in {"reject", "comment"}
        )
        and (stored["project_identity"] != project_identity(current))
    ):
        return {
            "status": "proposal_context_changed",
            "state": current,
            "reason": "模型文件或生效设置已变化，原方案不可执行；请更新具体方案。",
            "submitted": False,
            "steps_executed": 0,
        }
    rejecting = isinstance(human_feedback, dict) and human_feedback.get("decision") == "reject"
    previous = ((stored or {}).get("agent_proposal") or {}).get("raw_action") or {}
    from phase_agent.tools.state.approved_direction import direction_action_errors

    if stored and not rejecting and direction_action_errors(previous, current):
        current.setdefault("superseded_direction_actions", []).append(
            {
                "record_id": pending_key,
                "record": deepcopy(stored),
                "reason": "Approved scientific direction changed or action was not bound.",
            }
        )
        current["pending_execution_policies"].pop(pending_key, None)
        stored = None
        human_feedback = None
    from phase_agent.tools.state.training_pending_validation import training_pending_validation

    if (
        stored
        and training_pending_validation(current)
        and (previous.get("tool") or previous.get("action_type")) == "update_mlip"
    ):
        current.setdefault("superseded_training_proposals", []).append(
            {
                "record_id": pending_key,
                "record": deepcopy(stored),
                "reason": "Training already recovered; duplicate proposal blocked.",
            }
        )
        current["pending_execution_policies"].pop(pending_key, None)
        stored = None
        human_feedback = None
    from phase_agent.evidence.round_budget_evidence import round_budget_evidence
    from phase_agent.agents.strategic.round_budget_review import round_budget_review_errors

    budget_context = {"round_budget_evidence": round_budget_evidence(current)}
    if (
        mode == "interactive"
        and stored
        and not rejecting
        and round_budget_review_errors(previous, budget_context)
    ):
        current["pending_execution_policies"].pop(pending_key, None)
        stored = None
        human_feedback = None
    from phase_agent.evidence.post_dft_assessment import post_dft_assessment
    from phase_agent.agents.common.post_dft_review import valid_post_dft_review

    closed_dft = post_dft_assessment(current, (context or {}).get("effective_config") or config)
    if (
        mode == "interactive"
        and stored
        and not rejecting
        and closed_dft
        and previous.get("tool")
        in {
            "generate_branches",
            "update_mlip",
            "adjust_strategy",
            "select_dft_candidates",
            "check_convergence",
            "pause_search",
        }
        and (
            previous.get("_post_dft_review_version") != 5
            or not valid_post_dft_review(previous)
            or previous.get("_post_dft_scope_key") != closed_dft["scope_key"]
        )
    ):
        current["pending_execution_policies"].pop(pending_key, None)
        stored = None
        human_feedback = None  # Old approval does not approve a freshly assessed choice.
    pairing_block = None
    if (
        mode == "interactive"
        and closed_dft
        and closed_dft["status"] != "evaluated"
        and not rejecting
    ):
        eligible_ids = {
            row.get("task_id")
            for row in current.get("dft_dataset_records") or []
            if row.get("checks_passed") is True
            and row.get("status") == "completed"
            and row.get("converged") is True
            and row.get("training_ready") is True
        }
        reasons = list(
            dict.fromkeys(
                str(row.get("reason"))
                for row in closed_dft["metrics"]["not_evaluated"]
                if row.get("reason") and row.get("task_id") in eligible_ids
            )
        )[:2]
        pairing_block = {
            "status": "not_configured",
            "state": current,
            "reason": "DFT 回收已结束；本轮原模型误差评估未完成 "
            f"（已配对 {closed_dft['paired_structures']}/{closed_dft['eligible_structures']}）。"
            "请补齐超算同帧 MLIP 预测并回传 mlip_result.json 后继续；未重复派发 DFT、未训练。"
            + ("原因：" + "；".join(reasons) if reasons else ""),
        }
        can_review_retry = any(
            task.get("stage") in {"dft_single_point", "dft_relax"}
            and task.get("status") in {"failed", "timeout"}
            for task in current.get("tasks") or []
        )
        stored_retry = (
            previous.get("tool") or previous.get("action_type")
        ) == "restart_failed_task" and (previous.get("parameters") or {}).get(
            "repair_profile"
        ) == "dft_recalculation"
        if not can_review_retry or (stored and not stored_retry):
            return pairing_block
    if (
        mode == "interactive"
        and stored
        and not rejecting
        and closed_dft
        and not previous.get("_approved_direction_hash")
        and previous.get("tool")
        in {"select_dft_candidates", "allocate_mc_bohb", "prepare_local_batch_files"}
    ):
        current["pending_execution_policies"].pop(pending_key, None)
        stored = None
        human_feedback = None  # Never reuse approval of a superseded calculation plan.
    if mode == "interactive" and stored and _model_failure_action(previous) and not rejecting:
        if isinstance(human_feedback, dict) and human_feedback.get("decision") == "approve":
            return {
                "status": "rejected",
                "state": current,
                "reason": "该建议由模型通信失败产生，不是科学决策。请说“继续”重新获取方案；未执行任务。",
            }
        if str((context or {}).get("user_message") or "").strip().lower() in {
            "继续",
            "下一步",
            "continue",
            "next",
        }:
            current["pending_execution_policies"].pop(pending_key, None)
            stored = None
            human_feedback = None
    if mode == "interactive" and stored and not rejecting:
        from phase_agent.tools.workflows.preview_dft_inputs import stale_dft_preview

        if stale_dft_preview(stored.get("agent_proposal") or {}):
            decision = (human_feedback or {}).get("decision")
            if decision == "approve":
                return {
                    "status": "rejected",
                    "state": current,
                    "reason": "该 DFT 方案缺少新版候选清单与采点依据，请说“继续”刷新后再确认；未执行任务。",
                }
            message = str((context or {}).get("user_message") or "").strip().lower()
            if message in {"继续", "下一步", "continue", "next"}:
                current["pending_execution_policies"].pop(pending_key, None)
                stored = None  # Re-propose only; never carry an approval into a new plan.
                human_feedback = None
    if mode == "interactive" and stored and not rejecting and _is_pending_relax_preparation(stored):
        allowed = [
            name
            for name in (config.get("agent") or {}).get("allowed_tools") or []
            if callable((registry.get(name) or {}).get("handler"))
        ]
        from phase_agent.agents.strategic.choose_debug_next_action import choose_debug_next_action

        next_action = choose_debug_next_action(
            current,
            (context or {}).get("manager"),
            (context or {}).get("effective_config") or config,
            allowed_tools=allowed,
            user_message="继续",
        )
        from phase_agent.science.mc.second_round_state import has_relevant_mc_tasks

        has_mc_results = has_relevant_mc_tasks(current)
        next_mode = ((next_action or {}).get("parameters") or {}).get("mode")
        is_mc_next_step = (next_action or {}).get("tool") == "allocate_mc_bohb" or (
            (next_action or {}).get("tool") == "prepare_local_batch_files"
            and next_mode == "mc_inputs"
        )
        if next_action and (is_mc_next_step or not has_mc_results):
            stored = deepcopy(stored)
            previous = (stored.get("agent_proposal") or {}).get("raw_action") or {}
            stored["revision"] = int(stored.get("revision", 0)) + 1
            stored.setdefault("feedback_history", []).append(
                {
                    "revision_status": (
                        "mc_round_transition_refreshed"
                        if has_mc_results
                        else "relax_results_recovered"
                    ),
                    "prior_action": previous.get("tool"),
                    "analysis": (
                        "已有 MC 结果与当前相图可用于下一段分配；以 MC 方案替换补充 Relax 方案。"
                        if has_mc_results
                        else "已回收的 Relax 结果覆盖该批结构；改为 MC 预算与输入文件准备。"
                    ),
                }
            )
            stored["agent_proposal"] = build_agent_proposal(
                next_action, decision_state, runtime_state=current
            )
            current["pending_execution_policies"][pending_key] = stored
            human_feedback = None  # Approval for the old Relax proposal cannot approve MC.
        elif has_mc_results:
            current["pending_execution_policies"].pop(pending_key, None)
            return _mc_continuation_block(
                current, mode, (context or {}).get("effective_config") or config
            )
    if mode == "interactive" and stored and not rejecting:
        previous = (stored.get("agent_proposal") or {}).get("raw_action") or {}
        stage = previous.get("stage") or (previous.get("parameters") or {}).get("stage")
        if previous.get("tool") == "run_calculation_stage" and stage == "deep_search":
            allowed = [
                name
                for name in (config.get("agent") or {}).get("allowed_tools") or []
                if callable((registry.get(name) or {}).get("handler"))
            ]
            corrected = _prepare_debug_relax_screen_action(
                previous, current, context, config, allowed, invocation_id=invocation_id
            )
            stored = deepcopy(stored)
            stored["revision"] = int(stored.get("revision", 0)) + 1
            stored.setdefault("feedback_history", []).append(
                {
                    "revision_status": "mc_batch_action_corrected",
                    "analysis": corrected["reason"],
                }
            )
            stored["agent_proposal"] = build_agent_proposal(
                corrected, decision_state, runtime_state=current
            )
            current["pending_execution_policies"][pending_key] = stored
            human_feedback = None  # The old single-task approval does not approve the new action.
    advice_changed = False
    if (
        mode == "interactive"
        and stored
        and isinstance(human_feedback, dict)
        and human_feedback.get("long_term_advice") is not None
    ):
        updated = update_long_term_advice(
            current,
            human_feedback["long_term_advice"],
            source=f"{pending_key}:revision-{stored.get('revision', 0)}",
        )
        advice_changed = updated.get("decision_memory") != current.get("decision_memory")
        current = updated
        if advice_changed:
            current = call_with_optimizations(
                update_state_snapshot,
                current,
                config_version=current.get("confirmed_config_version"),
                _optimizations={"_owned": True},
            )
            decision_state = agent_state_summary(current, manager=(context or {}).get("manager"))
    if (
        mode == "interactive"
        and stored
        and isinstance(human_feedback, dict)
        and human_feedback.get("long_term_memory") is not None
    ):
        updated = update_long_term_memory(
            current,
            human_feedback["long_term_memory"],
            source=f"{pending_key}:revision-{stored.get('revision', 0)}",
        )
        memory_changed = updated.get("decision_memory") != current.get("decision_memory")
        advice_changed = advice_changed or memory_changed
        current = updated
        if memory_changed:
            current = call_with_optimizations(
                update_state_snapshot,
                current,
                config_version=current.get("confirmed_config_version"),
                _optimizations={"_owned": True},
            )
            decision_state = agent_state_summary(current, manager=(context or {}).get("manager"))
    if mode == "interactive" and stored and not rejecting:
        prior_action = (stored.get("agent_proposal") or {}).get("raw_action") or {}
        from phase_agent.science.mc.second_round_state import has_relevant_mc_tasks

        has_mc_tasks = has_relevant_mc_tasks(current)
        if (
            has_mc_tasks
            and prior_action.get("tool") == "allocate_mc_bohb"
            and not _is_verified_second_mc_action(
                prior_action, current, (context or {}).get("effective_config") or config
            )
        ):
            from phase_agent.agents.strategic.choose_debug_next_action import (
                choose_debug_next_action,
            )

            allowed = [
                name
                for name in (config.get("agent") or {}).get("allowed_tools") or []
                if callable((registry.get(name) or {}).get("handler"))
            ]
            replacement = choose_debug_next_action(
                current,
                (context or {}).get("manager"),
                (context or {}).get("effective_config") or config,
                allowed_tools=allowed,
                user_message="继续",
            )
            if replacement and replacement.get("parameters", {}).get("round_kind") == "second":
                stored = deepcopy(stored)
                stored["revision"] = int(stored.get("revision", 0)) + 1
                stored.setdefault("feedback_history", []).append(
                    {
                        "revision_status": "unverified_mc_allocation_replaced",
                        "analysis": "原 MC 建议缺少首轮来源与第二轮预算预览；已替换为重新校验的方案。",
                    }
                )
                stored["agent_proposal"] = build_agent_proposal(
                    replacement, decision_state, runtime_state=current
                )
                current["pending_execution_policies"][pending_key] = stored
                human_feedback = (
                    None  # Approval for an unverified MC proposal cannot approve its replacement.
                )
            else:
                current["pending_execution_policies"].pop(pending_key, None)
                return _mc_continuation_block(
                    current, mode, (context or {}).get("effective_config") or config
                )
    if mode == "interactive" and stored:
        proposal = deepcopy(stored["agent_proposal"])
        record_id = stored["record_id"]
    elif mode == "replay":
        replay_action = deepcopy((replay_record or {}).get("final_action") or {})
        proposal = build_agent_proposal(replay_action, decision_state, runtime_state=current)
        record_id = _record_id(current, invocation_id)
    else:
        from phase_agent.tools.workflows.initial_tool_proposal import select_initial_proposal

        selected = select_initial_proposal(
            current=current,
            mode=mode,
            config=config,
            context=context,
            decision_state=decision_state,
            registry=registry,
            agent_client=agent_client,
            invocation_id=invocation_id,
            propose=propose_agent_tool_action,
            revise=revise_tool_proposal,
            prepare_debug=_prepare_debug_relax_screen_action,
            is_verified_second=_is_verified_second_mc_action,
            mc_block=_mc_continuation_block,
            model_failed=_model_failure_action,
            record_id_factory=_record_id,
        )
        if not selected.get("_proposal_selected"):
            return selected
        current, decision_state = selected["current"], selected["decision_state"]
        proposal, record_id = selected["proposal"], selected["record_id"]

    if pairing_block is not None:
        candidate_action = proposal.get("raw_action") or {}
        if not (
            (candidate_action.get("tool") or candidate_action.get("action_type"))
            == "restart_failed_task"
            and (candidate_action.get("parameters") or {}).get("repair_profile")
            == "dft_recalculation"
        ):
            return pairing_block

    if mode == "interactive" and proposal.get("recommended_action") == "select_dft_candidates":
        from phase_agent.tools.workflows.dft_template_review import gate_template

        proposal, template_wait = gate_template(
            proposal,
            current,
            stored,
            human_feedback,
            (context or {}).get("effective_config") or config,
            (context or {}).get("manager"),
            agent_client,
        )
        if template_wait:
            human_feedback = None
            if stored:
                stored = deepcopy(stored)
                stored["agent_proposal"] = deepcopy(proposal)
                current["pending_execution_policies"][pending_key] = stored
    opinion = _extract_opinion(human_feedback) if mode == "interactive" and stored else None
    if advice_changed:
        opinion = (
            str(human_feedback.get("comment") or "")
            + "\n请根据更新后的人工长期建议重新分析，生成供人工审批的新 proposal。"
        )
    if opinion is not None:
        from phase_agent.tools.workflows.tool_proposal_revision import revise_pending_proposal

        return revise_pending_proposal(
            current=current,
            mode=mode,
            config=config,
            context=context,
            proposal=proposal,
            stored=stored,
            opinion=opinion,
            decision_state=decision_state,
            record_id=record_id,
            pending_key=pending_key,
            invocation_id=invocation_id,
            agent_client=agent_client,
            registry=registry,
            revise=revise_tool_proposal,
            prepare_debug_relax=_prepare_debug_relax_screen_action,
            apply_generation_defaults=_apply_generation_defaults,
        )

    return {
        "_graph_prepared": True,
        "current": current,
        "mode": mode,
        "config": config,
        "explicit_mode": explicit_mode,
        "pending_key": pending_key,
        "stored": stored,
        "proposal": proposal,
        "record_id": record_id,
        "decision_state": decision_state,
        "human_feedback": human_feedback,
        "invocation_id": invocation_id,
        "context": context,
        "execute": execute,
        "session": session,
        "registry": registry,
        "agent_client": agent_client,
        "replay_record": replay_record,
    }


def _approval_graph_node(frame):
    from phase_agent.tools.workflows.mc_coverage_choice import needs_choice, preserve

    feedback = frame.get("human_feedback") or {}
    rejecting = isinstance(feedback, dict) and feedback.get("decision") == "reject"
    if frame.get("mode") == "interactive" and not rejecting and needs_choice(frame.get("proposal")):
        return preserve(frame)
    current = frame["current"]
    proposal = frame["proposal"]
    mode = frame["mode"]
    human_feedback = frame["human_feedback"]
    replay_record = frame["replay_record"]
    stored = frame["stored"]
    record_id = frame["record_id"]
    pending_key = frame["pending_key"]
    invocation_id = frame["invocation_id"]
    review = proposal.get("strategic_review") or {}
    if review.get("status") == "awaiting_human_input":
        from phase_agent.policies.execution_policy import _normalize_human_feedback
        from phase_agent.agents.strategic.human_review import direction_review

        feedback = _normalize_human_feedback(human_feedback)
        if feedback and feedback["decision"] in {"approve", "modify"}:
            if feedback["decision"] == "modify":
                return {
                    "status": "rejected",
                    "state": current,
                    "reason": "请先通过文字意见修订研究方向；方向接受不能直接修改并执行动作。",
                }
            proposal = deepcopy(proposal)
            proposal["strategic_review"] = direction_review(
                proposal["raw_action"], feedback=feedback
            )
            stored = {
                **deepcopy(stored or {}),
                "revision": int((stored or {}).get("revision", 0)) + 1,
            }
            stored.setdefault("feedback_history", []).append(
                {"kind": "strategic_direction_accepted", "feedback": deepcopy(feedback)}
            )
            frame = {**frame, "proposal": proposal, "stored": stored}
            human_feedback = None  # Direction acceptance never approves execution.
    from phase_agent.agents.strategic.human_review import policy_auto_approved, review_reasons

    effective_config = (frame.get("context") or {}).get("effective_config") or frame["config"]
    automatic = (
        mode == "interactive"
        and not stored
        and human_feedback is None
        and policy_auto_approved(
            proposal["raw_action"],
            frame["config"],
            estimated_cost=(proposal.get("estimated_cost") or {}).get("estimated_total_cost"),
        )
        and not review_reasons(
            proposal["raw_action"],
            effective_config,
            estimated_cost=(proposal.get("estimated_cost") or {}).get("estimated_total_cost"),
        )
    )
    from phase_agent.tools.workflows.perturbation_direct import (
        previously_approved_direct,
        previously_approved_recovery_action,
    )

    inherited_recovery = (
        mode == "interactive"
        and not stored
        and human_feedback is None
        and (
            previously_approved_direct(current, proposal["raw_action"])
            or previously_approved_recovery_action(current, proposal["raw_action"])
        )
    )
    policy = apply_execution_policy(
        proposal,
        execution_mode="autonomous" if automatic or inherited_recovery else mode,
        human_feedback=human_feedback,
        replay_record=replay_record,
    )
    if inherited_recovery:
        policy["authorization_source"] = "approved_extrapolation_recovery"
    elif automatic:
        policy["authorization_source"] = "confirmed_policy"
    # Reject malformed modifications before consuming the durable approval.
    if policy.get("final_action") is not None:
        from phase_agent.configuration.schema.action_state_schema import normalize_action

        try:
            policy["final_action"] = normalize_action(policy["final_action"])
            from phase_agent.agents.simulation.agent import validate_frozen_plan

            if (policy["final_action"].get("parameters") or {}).get(
                "repair_profile"
            ) == "dft_recalculation":
                from phase_agent.agents.simulation.dft_recalculation import validate_action

                validate_action(policy["final_action"], current)
            if policy["final_action"].get("_simulation_plan") or policy["final_action"].get(
                "_simulation_program"
            ):
                validate_frozen_plan(policy["final_action"], state=current)
        except (ValueError, TypeError) as error:
            return {
                "status": "rejected",
                "state": current,
                "agent_proposal": proposal,
                "record_id": record_id,
                "validation": {"valid": False, "errors": [str(error)]},
                "execution": None,
                "reason": str(error),
            }
    from phase_agent.policies.native_approval import native_approval_gate

    recovery_block = native_approval_gate(frame, policy)
    if recovery_block is not None:
        return recovery_block
    if policy["status"] == "awaiting_approval":
        record = _audit_record(
            record_id,
            mode,
            proposal,
            None,
            None,
            None,
            "awaiting_approval",
            deepcopy((stored or {}).get("feedback_history") or []),
        )
        _upsert_record(current, record)
        from phase_agent.evidence.project_authority import project_identity

        current["pending_execution_policies"][pending_key] = {
            "project_identity": project_identity(current),
            "record_id": record_id,
            "agent_proposal": deepcopy(proposal),
            "revision": int((stored or {}).get("revision", 0)),
            "feedback_history": deepcopy((stored or {}).get("feedback_history") or []),
        }
        response = {
            "status": "awaiting_approval",
            "execution_mode": mode,
            "agent_proposal": proposal,
            "human_feedback": None,
            "final_action": None,
            "action": proposal["raw_action"],
            "validation": None,
            "execution": None,
            "execution_result": None,
            "record_id": record_id,
            "revision": int((stored or {}).get("revision", 0)),
            "feedback_history": deepcopy((stored or {}).get("feedback_history") or []),
        }
        if not (frame.get("context") or {}).get("_event_state_owned"):
            current = call_with_optimizations(
                update_state_snapshot,
                current,
                config_version=current.get("confirmed_config_version"),
                _optimizations={"_owned": True},
            )
        return {**response, "state": current, "idempotent_replay": False}

    current["pending_execution_policies"].pop(pending_key, None)
    if policy["status"] == "rejected_by_user":
        response = _policy_rejection(record_id, mode, proposal, policy)
        _upsert_record(
            current,
            _audit_record(
                record_id,
                mode,
                proposal,
                policy["human_feedback"],
                None,
                None,
                response["status"],
                deepcopy((stored or {}).get("feedback_history") or []),
            ),
        )
        current.setdefault("decisions", []).append(compact_action_history(response))
        _store_completed(current, invocation_id, response)
        if not (frame.get("context") or {}).get("_event_state_owned"):
            current = call_with_optimizations(
                update_state_snapshot,
                current,
                config_version=current.get("confirmed_config_version"),
                _optimizations={"_owned": True},
            )
        return {**response, "state": current, "idempotent_replay": False}

    return {**frame, "current": current, "policy": policy, "_graph_prepared": True}


def _simulation_plan_node(frame):
    from phase_agent.agents.simulation.agent import prepare_proposal

    # A saved/approved proposal never calls a model again to plan execution.
    if frame.get("stored") or frame.get("mode") == "replay":
        return frame
    try:
        proposal = prepare_proposal(
            frame["proposal"],
            frame.get("agent_client"),
            state=frame["current"],
            config=(frame.get("context") or {}).get("effective_config") or frame["config"],
            registry=frame["registry"],
        )
        if (
            frame.get("mode") == "interactive"
            and getattr(frame.get("agent_client"), "supports_strategic_review", False) is True
        ):
            from phase_agent.agents.strategic.human_review import direction_review, review_reasons

            reasons = review_reasons(
                proposal["raw_action"],
                frame["config"],
                estimated_cost=(proposal.get("estimated_cost") or {}).get("estimated_total_cost"),
            )
            if reasons:
                proposal["strategic_review"] = {
                    **direction_review(proposal["raw_action"]),
                    "reasons": reasons,
                }
    except (ValueError, TypeError, OSError, RuntimeError) as error:
        return {
            "status": "rejected",
            "state": frame["current"],
            "reason": "Simulation planning: " + str(error),
            "execution": None,
        }
    return {**frame, "proposal": proposal}


def _simulation_check_node(frame):
    from phase_agent.agents.simulation.agent import inspect_execution

    if frame.get("execution") is not None and (
        frame["action"].get("_simulation_plan") or frame["action"].get("_simulation_program")
    ):
        report = inspect_execution(frame["action"], frame["execution"], frame.get("agent_client"))
        frame = {**frame, "simulation_report": report}
        if report.get("llm_usage"):
            frame["current"] = record_budget_usage(
                frame["current"], {"llm_usage": report["llm_usage"]}
            )
    return frame


def _validation_graph_node(frame):
    current = frame["current"]
    policy = frame["policy"]
    session = frame["session"]
    registry = frame["registry"]
    mode = frame["mode"]
    config = frame["config"]
    decision_state = frame["decision_state"]
    explicit_mode = frame["explicit_mode"]
    execute = frame["execute"]
    action = policy["final_action"]
    validation = validate_tool_action(action, current, session, registry)
    action = validation.pop("canonical_action", action)
    if (
        not validation["valid"]
        and mode != "interactive"
        and (config.get("agent") or {}).get("rule_fallback", True)
    ):
        allowed = list((config.get("agent") or {}).get("allowed_tools") or [])
        action = propose_agent_tool_action(decision_state, agent_client=None, allowed_tools=allowed)
        action["fallback_reason"] = ",".join(validation["errors"])
        validation = validate_tool_action(action, current, session, registry)
        action = validation.pop("canonical_action", action)

    from phase_agent.tools.state.approved_direction import direction_action_errors

    from phase_agent.policies.workflow_policy import needs_human

    effective = (frame.get("context") or {}).get("effective_config") or config
    from phase_agent.agents.strategic.human_review import review_reasons

    if mode not in {"interactive", "dry_run"} and review_reasons(
        action,
        config,
        estimated_cost=(frame["proposal"].get("estimated_cost") or {}).get("estimated_total_cost"),
    ):
        validation["valid"] = False
        validation.setdefault("errors", []).append("strategic_human_review_required")
    if action.get("_training_handoff_authorization"):
        from phase_agent.policies.training_handoff_scope import proposed_scope

        if action["_training_handoff_authorization"] != proposed_scope(action, effective):
            validation["valid"] = False
            validation["errors"].append("training_handoff_scope_changed")
    from phase_agent.configuration.schema.python_environments import dft_environment_error

    environment_error = dft_environment_error(action, effective)
    if environment_error:
        validation["valid"] = False
        validation.setdefault("errors", []).append(environment_error)
    if needs_human(action, effective) and mode not in {"interactive", "dry_run"}:
        validation["errors"].append("sensitive_action_requires_human_approval")
        validation["valid"] = False
    direction_errors = direction_action_errors(action, current)
    if direction_errors:
        validation["valid"] = False
        validation.setdefault("errors", []).extend(direction_errors)
    should_execute = policy["execute"] if explicit_mode else bool(execute)
    ready, status = False, "planned_only"
    if not validation["valid"]:
        status = "rejected"
    elif mode == "interactive" and action.get("tool") == "run_calculation_stage":
        validation["valid"] = False
        validation.setdefault("errors", []).append("debug_mode_requires_remote_preparation")
        status = "rejected"
    elif should_execute:
        ready = True
    return {
        **frame,
        "action": action,
        "validation": validation,
        "dispatch_ready": ready,
        "status": status,
        "execution": None,
    }


def _dispatch_graph_node(frame):
    current = frame["current"]
    action = frame["action"]
    registry = frame["registry"]
    validation = frame["validation"]
    context = frame["context"]
    config = frame["config"]
    mode = frame["mode"]
    policy = frame["policy"]
    record_id = frame["record_id"]
    from phase_agent.persistence.shared_dft import accept_snapshot

    accept_snapshot(
        current,
        (context or {}).get("effective_config") or config,
        action.get("_shared_dft_snapshot"),
    )
    formal = action.get("tool") not in {"check_convergence", "pause_search"}
    owns_action_reservation = (
        formal and registry.get(action.get("tool"), {}).get("reservation_mode") != "children"
    )
    if owns_action_reservation:
        current = reserve_action_budget(
            current, action, config_version=validation["config_version"]
        )
    execution = execute_tool_action(
        action,
        registry=registry,
        context={
            **(context or {}),
            "confirmed_config": config,
            "event_state": current,
            "executor_role": "simulation",
            "invocation_id": record_id,
            "approval_record_id": record_id,
            "config_version": validation["config_version"],
            "execution_mode": mode,
            "human_approved_mc_full_plan": (
                mode == "interactive"
                and (policy.get("human_feedback") or {}).get("decision") == "approve"
                and action.get("tool") == "allocate_mc_bohb"
                and bool((action.get("parameters") or {}).get("budget_preview"))
            ),
        },
    )
    if execution["status"] == "execution_reconciliation_required":
        return {
            **frame,
            "current": frame["current"],
            "status": execution["status"],
            "execution": execution,
        }
    current, payload_status = call_with_optimizations(
        _apply_execution_result,
        current,
        action,
        execution,
        record_id=record_id,
        formal=owns_action_reservation,
        _optimizations={
            "_owned": bool(
                (frame.get("context") or {}).get("_event_state_owned")
                and (
                    getattr(
                        (registry.get(action.get("tool")) or {}).get("handler"),
                        "_returns_owned_state",
                        False,
                    )
                    is True
                    or (
                        action.get("tool") == "prepare_local_batch_files"
                        and action.get("operation") == "prepare_mlip_relax"
                        and (action.get("parameters") or {}).get("selection_scope")
                        == "candidate_ids"
                    )
                )
            )
        },
    )
    status = payload_status or execution["status"]

    return {**frame, "current": current, "status": status, "execution": execution}


def _finish_graph_node(frame):
    current = frame["current"]
    status = frame["status"]
    mode = frame["mode"]
    proposal = frame["proposal"]
    policy = frame["policy"]
    action = frame["action"]
    validation = frame["validation"]
    execution = frame["execution"]
    record_id = frame["record_id"]
    stored = frame["stored"]
    invocation_id = frame["invocation_id"]
    response = {
        "status": status,
        "execution_mode": mode,
        "agent_proposal": proposal,
        "human_feedback": deepcopy(policy["human_feedback"]),
        "final_action": deepcopy(action),
        "action": deepcopy(action),
        "validation": validation,
        "execution": execution,
        "execution_result": (
            compact_action_history(execution)
            if (frame.get("context") or {}).get("_event_state_owned")
            else deepcopy(execution)
        ),
        "record_id": record_id,
    }
    if frame.get("simulation_report"):
        response["simulation_report"] = deepcopy(frame["simulation_report"])
        execution["simulation_report"] = deepcopy(frame["simulation_report"])
    if policy.get("authorization_source"):
        response["execution_authorization"] = {
            "source": policy["authorization_source"],
            "config_version": validation.get("config_version"),
            "operation": action.get("operation"),
        }
        if execution is not None:
            execution["execution_authorization"] = deepcopy(response["execution_authorization"])
    _upsert_record(
        current,
        _audit_record(
            record_id,
            mode,
            proposal,
            policy["human_feedback"],
            action,
            execution,
            status,
            deepcopy((stored or {}).get("feedback_history") or []),
        ),
    )
    current.setdefault("decisions", []).append(
        {"config_version": validation.get("config_version"), **compact_action_history(response)}
    )
    from phase_agent.tools.state.approved_direction import complete_action_direction

    complete_action_direction(current, action, record_id, status)
    _store_completed(current, invocation_id, response)
    if not (frame.get("context") or {}).get("_event_state_owned"):
        current = call_with_optimizations(
            update_state_snapshot,
            current,
            config_version=current.get("confirmed_config_version"),
            _optimizations={"_owned": True},
        )
    return {**response, "state": current, "idempotent_replay": False}


def _record_id(state, invocation_id):
    return invocation_id or f"action-{len(state.get('action_records', [])) + 1:06d}"


def _is_pending_relax_preparation(stored):
    action = (stored.get("agent_proposal") or {}).get("raw_action") or {}
    return (
        action.get("tool") == "prepare_local_batch_files"
        and (action.get("parameters") or {}).get("mode") == "relax_inputs"
    )


def _prepare_debug_relax_screen_action(
    action, state, context, config, allowed_tools, *, invocation_id=None
):
    """Route interactive calculation proposals to the corresponding safe workflow."""
    parameters = action.get("parameters") or {}
    if action.get("tool") == "prepare_local_batch_files" and parameters.get("rebuild_inputs"):
        return action
    is_relax_input = (
        action.get("tool") == "prepare_local_batch_files"
        and parameters.get("mode") == "relax_inputs"
    )
    if action.get("tool") != "run_calculation_stage" and not is_relax_input:
        return action
    stage = action.get("stage") or parameters.get("stage")
    if action.get("tool") == "run_calculation_stage" and stage == "deep_search":
        from phase_agent.agents.strategic.choose_debug_next_action import choose_debug_next_action

        preparation = choose_debug_next_action(
            state,
            (context or {}).get("manager"),
            (context or {}).get("effective_config") or config,
            allowed_tools=allowed_tools,
        )
        if preparation and preparation.get("tool") in {
            "allocate_mc_bohb",
            "prepare_local_batch_files",
        }:
            return preparation
        completed_mc = any(
            row.get("stage") == "deep_search" and row.get("status") == "completed"
            for row in state.get("tasks") or []
        )
        reason = (
            "本轮 MC 结果已回收，且当前策略未开放第二段 MC；先评估收敛与后续阶段。"
            if completed_mc
            and not (config.get("mc_policy") or {}).get("second_segment_enabled", True)
            else "当前没有可直接执行的单结构 MC 动作；先评估已完成结果，再确定下一批任务。"
        )
        return {
            "tool": "check_convergence",
            "target_ids": [],
            "parameters": {},
            "budget": 0.0,
            "reason": reason,
            "expected_purpose": "评估本轮已回收结果和下一阶段条件。",
            "decision_source": "debug_mc_batch_guard",
        }
    if not is_relax_input and stage not in {"relax_screen", "relax_and_feature"}:
        return action
    if "prepare_local_batch_files" not in allowed_tools:
        return action
    from phase_agent.agents.strategic.choose_debug_next_action import choose_debug_next_action

    preparation = choose_debug_next_action(
        state,
        (context or {}).get("manager"),
        (context or {}).get("effective_config") or config,
        allowed_tools=allowed_tools,
    )
    if preparation is None:
        return (
            action
            if is_relax_input
            else {
                **action,
                "tool": "prepare_local_batch_files",
                "parameters": {"mode": "relax_inputs", "selection_scope": "all_registered"},
                "reason": "先准备或复用所有已入库结构的 Relax 输入文件。",
                "decision_source": "debug_relax_preparation_guard",
            }
        )
    suffix = invocation_id or preparation.get("task_key") or "missing-invocation"
    preparation["task_key"] = f"prepare-relax-inputs:{suffix}"
    preparation["parameters"] = {"mode": "relax_inputs", "selection_scope": "all_registered"}
    return preparation


def _is_verified_second_mc_action(action, state, config):
    """Require a frozen second-round preview before MC can follow MC results."""
    from phase_agent.science.mc.second_round_state import (
        first_round_source,
        second_round_already_allocated,
    )

    params = action.get("parameters") or {}
    preview = params.get("budget_preview") or {}
    model = config.get("mlip") or {}
    version = model.get("version") or model.get("name")
    source = first_round_source(state, version)
    if (
        not (config.get("mc_policy") or {}).get("second_segment_enabled", True)
        or source is None
        or params.get("round_kind") != "second"
        or preview.get("round_kind") != "second"
        or params.get("first_round_source_checksum") != source["checksum"]
        or preview.get("first_round_source_checksum") != source["checksum"]
        or not preview.get("allocations")
        or second_round_already_allocated(state, version, source["checksum"])
    ):
        return False
    targets = set(action.get("target_ids") or [])
    allowed_targets = set(source["branch_ids"])
    allocations = preview["allocations"]
    try:
        segment_one_only = all(int(row.get("segment_index", -1)) in {1, 2} for row in allocations)
    except (TypeError, ValueError):
        segment_one_only = False
    allocated_branches = {row.get("branch_id") for row in allocations}
    return bool(
        targets
        and targets.issubset(allowed_targets)
        and segment_one_only
        and allocated_branches.issubset(targets)
    )


def _mc_continuation_block(state, mode, config):
    """Stop unsafe LLM fallback and explain which prerequisite is missing."""
    if not (config.get("mc_policy") or {}).get("second_segment_enabled", True):
        status = "configuration_revision_required"
        reason = "首轮 MC 已完成，但当前已确认配置关闭了第二段 MC；请修订并确认 MC 策略后再生成第二轮方案。"
    else:
        status = "not_configured"
        reason = (
            "已有 MC 结果，但当前轮次或相图证据不足以生成经校验的下一段 MC 分配；"
            "系统不会回退到 Relax，也未生成新的计算任务。"
        )
    return {
        "status": status,
        "execution_mode": mode,
        "reason": reason,
        "agent_proposal": None,
        "final_action": None,
        "action": None,
        "validation": None,
        "execution": None,
        "execution_result": None,
        "record_id": None,
        "state": state,
        "idempotent_replay": False,
    }


def _can_rebind_empty_run(state):
    """Allow a newly confirmed config to replace only a scientifically empty run."""
    if state.get("tasks") or state.get("branch_candidates"):
        return False
    if any(
        item.get("status") in {"reserved", "submitted", "running", "completed"}
        for item in (state.get("budget_reservations") or {}).values()
    ):
        return False
    usage = state.get("budget_usage") or {}
    if float(usage.get("total_relative_cost") or 0.0) > 0:
        return False
    return not (usage.get("stages") or {})


def _extract_opinion(feedback):
    if isinstance(feedback, str):
        return (
            None if feedback.strip().lower() in {"approve", "同意", "reject"} else feedback.strip()
        )
    if not isinstance(feedback, dict):
        return None
    decision = feedback.get("decision")
    comment = str(feedback.get("comment") or "").strip()
    if comment.lower() in {"approve", "同意"}:
        return None
    if decision in {None, "comment", "revise"} and comment:
        return comment
    return None
