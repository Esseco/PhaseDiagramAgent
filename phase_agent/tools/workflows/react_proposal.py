"""One online decision, then immutable proposal validation and human approval."""

from phase_agent.interface_compatibility import call_with_optimizations

from copy import deepcopy
from phase_agent.policies.validate_tool_action import validate_tool_action
from phase_agent.tools.state.state_manager import agent_state_summary


def review_blocker(frame, current, proposal, *, before_simulation):
    """Reject an invalid plan before consulting Simulation or creating a pending approval."""
    from phase_agent.runtime.turn_process import process_event

    action = proposal["raw_action"]
    validation = validate_tool_action(
        action, current, frame["session"], frame["registry"], before_simulation=before_simulation
    )
    effective = (frame.get("context") or {}).get("effective_config") or frame["config"]
    check_execution_conditions(validation, action, current, effective)
    if validation["valid"] and action.get("tool") == "update_mlip":
        from phase_agent.tools.state.training_pending_validation import model_update_error

        if error := model_update_error(action, current, verify_artifacts=True):
            validation["valid"] = False
            validation["errors"].append(error)
    if validation["valid"]:
        return None
    process_event("执行前约束校验", validation)
    return {
        "status": "rejected",
        "state": current,
        "validation": validation,
        "reason": "方案未通过执行约束：" + "; ".join(validation["errors"]),
        "submitted": False,
    }


def check_execution_conditions(validation, action, state, effective):
    from phase_agent.configuration.schema.python_environments import dft_environment_error
    from phase_agent.tools.state.approved_direction import direction_action_errors
    from phase_agent.policies.training_handoff_scope import proposed_scope

    errors = validation.setdefault("errors", [])
    if action.get("_training_handoff_authorization") and (
        action["_training_handoff_authorization"] != proposed_scope(action, effective)
    ):
        errors.append("training_handoff_scope_changed")
    if error := dft_environment_error(action, effective):
        errors.append(error)
    errors.extend(direction_action_errors(action, state))
    if errors:
        validation["valid"] = False


def prepare_react_proposal(frame):
    import importlib

    tools = importlib.import_module("phase_agent.tools.workflows.run_tool_step")
    current = frame["current"]
    context = frame.get("context") or {}
    key = frame["invocation_id"] or "__single_interactive_action__"
    from phase_agent.tools.workflows.mc_coverage_choice import resolve

    resolved = resolve(frame)
    if resolved is not None:
        return resolved
    stored = current["pending_execution_policies"].get(key)
    feedback = frame.get("human_feedback")
    decision = feedback.get("decision") if isinstance(feedback, dict) else feedback
    if stored and decision == "comment":
        from phase_agent.tools.workflows.training_plan_revision import revise_training_plan

        current, response = revise_training_plan(
            current,
            stored,
            str(feedback.get("comment") or context.get("user_message") or ""),
            frame["agent_client"],
            context.get("state_path"),
        )
        if response:
            return response
    frozen_branch_proposal = (
        context.get("saved_input_only")
        and not stored
        and getattr(frame.get("agent_client"), "_codex_structured", False) is True
        and getattr(frame.get("agent_client"), "_frozen_generation_draft", False) is True
    )
    if frozen_branch_proposal and context.get("manager") is None:
        raise ValueError("frozen_branch_requires_live_ledger")
    summary = (
        call_with_optimizations(
            agent_state_summary, current, _optimizations={"_approval_only": True}
        )
        if context.get("saved_input_only") and not frozen_branch_proposal
        else (
            agent_state_summary(current, manager=context["manager"])
            if context.get("manager") is not None
            else agent_state_summary(current)
        )
    )
    summary["user_message"] = str(context.get("user_message") or "")
    if stored and not (context.get("saved_input_only") and decision in {"approve", "reject"}):
        summary.setdefault("decision_context", {})["pending_proposal"] = deepcopy(
            stored["agent_proposal"]
        )
    if stored and decision in {"approve", "reject"}:
        proposal = deepcopy(stored["agent_proposal"])
        if decision == "approve":
            error = stale_proposal_error(proposal, current, context, frame["config"])
            if error:
                return {"status": "rejected", "state": current, "reason": error, "submitted": False}
        record_id = stored["record_id"]
    else:
        from phase_agent.tools.workflows.initial_tool_proposal import select_initial_proposal

        selected = select_initial_proposal(
            current=current,
            mode="interactive",
            config=frame["config"],
            context=context,
            decision_state=summary,
            registry=frame["registry"],
            agent_client=frame["agent_client"],
            invocation_id=key,
            propose=tools.propose_agent_tool_action,
            revise=tools.revise_tool_proposal,
            prepare_debug=tools._prepare_debug_relax_screen_action,
            is_verified_second=tools._is_verified_second_mc_action,
            mc_block=tools._mc_continuation_block,
            model_failed=tools._model_failure_action,
            record_id_factory=tools._record_id,
        )
        if not selected.get("_proposal_selected"):
            return selected  # Answer/config request/failed proposal preserves previous approval.
        current, summary = selected["current"], selected["decision_state"]
        proposal, record_id = selected["proposal"], selected["record_id"]
        if stored:
            stored = deepcopy(stored)
            stored["revision"] = int(stored.get("revision", 0)) + 1
            stored.setdefault("feedback_history", []).append(
                {
                    "comment": summary["user_message"],
                    "revision_status": "model_reproposed",
                    "prior_proposal": deepcopy(stored["agent_proposal"]),
                }
            )
        feedback = None  # A new or modified proposal is never already approved.
    if decision != "reject":
        blocked = review_blocker(frame, current, proposal, before_simulation=not stored)
        if blocked:
            return blocked
    if decision != "reject" and proposal.get("recommended_action") == "select_dft_candidates":
        from phase_agent.tools.workflows.dft_template_review import gate_template
        from phase_agent.runtime.turn_process import timed_call

        try:
            proposal, template_wait = timed_call(
                "核对或生成DFT模板预览",
                gate_template,
                proposal,
                current,
                stored,
                feedback,
                context.get("effective_config") or frame["config"],
                context.get("manager"),
                frame["agent_client"],
                category="dft_inputs",
            )
        except (ValueError, OSError, ImportError) as error:
            return {
                "status": "not_configured",
                "state": current,
                "reason": "DFT 模板准备失败：" + str(error),
                "submitted": False,
            }
        if template_wait:
            feedback = None
            if stored:
                stored = deepcopy(stored)
                stored["agent_proposal"] = deepcopy(proposal)
                current["pending_execution_policies"][key] = stored
    return {
        **frame,
        "_graph_prepared": True,
        "current": current,
        "mode": "interactive",
        "pending_key": key,
        "stored": stored,
        "proposal": proposal,
        "record_id": record_id,
        "decision_state": summary,
        "human_feedback": feedback,
    }


def stale_proposal_error(proposal, current, context, config):
    action = proposal.get("raw_action") or {}
    from phase_agent.tools.local.prepare_ordering_search import stale_ordering_error

    ordering_error = stale_ordering_error(
        action, current, context, context.get("effective_config") or config
    )
    if ordering_error:
        return ordering_error
    from phase_agent.tools.state.approved_direction import direction_action_errors

    if direction_action_errors(action, current):
        return "科研方向已变化；请生成并审核新方案，旧批准不能用于新动作。"
    from phase_agent.tools.state.training_pending_validation import model_update_error

    if error := model_update_error(action, current):
        return f"训练或候选审阅状态已变化，旧方案不可执行（{error}）。"
    if action.get("_post_dft_scope_key"):
        from phase_agent.evidence.post_dft_assessment import post_dft_assessment

        assessment = post_dft_assessment(current, context.get("effective_config") or config)
        if not assessment or action["_post_dft_scope_key"] != assessment.get("scope_key"):
            return "DFT分析依据已变化；请重新生成并审核方案。"
    return None
