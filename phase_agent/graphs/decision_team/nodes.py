"""Read-only role adapters; only the final proposal leaves this graph."""

from langgraph.runtime import Runtime
from phase_agent.graphs.decision_team.runtime import DecisionTeamRuntime


def prepare_evidence(state, runtime: Runtime[DecisionTeamRuntime]):
    from phase_agent.evidence.snapshot import evidence_snapshot

    if not runtime.context.team_enabled():
        return {}
    return {"snapshot": evidence_snapshot(runtime.context.payload), "advice": []}


def consultation_plan(state, runtime: Runtime[DecisionTeamRuntime]):
    from phase_agent.agents.strategic.agent import plan_consultation

    plan = plan_consultation(runtime.context.expert_call, state["snapshot"], state.get("proposal"))
    facts = state["snapshot"].get("facts") or {}
    rounds = (
        (facts.get("decision_context") or {}).get("reliability_extrapolation_rounds")
        or (facts.get("state") or {}).get("reliability_extrapolation_rounds")
        or {}
    ).get("rounds") or []
    if (
        any(row.get("direct_sampling_required") is True for row in rounds)
        and "reliability" not in plan["consult"]
    ):
        plan = {**plan, "consult": [*plan["consult"], "reliability"]}
    from phase_agent.runtime.turn_process import process_event

    process_event(
        "专家咨询范围",
        {"角色": plan["consult"], "问题": plan["question"], "snapshot_id": plan["snapshot_id"]},
    )
    return {"consultation": plan}


def _record_advice(state, advice):
    from phase_agent.agents.contracts import include_handoffs
    from phase_agent.runtime.turn_process import process_event

    process_event("探索专家建议" if advice["role"] == "exploration" else "可靠性专家建议", advice)
    plan = state["consultation"]
    return {
        "consultation": {**plan, "consult": include_handoffs(plan["consult"], advice)},
        "advice": [*state["advice"], advice],
    }


def exploration(state, runtime: Runtime[DecisionTeamRuntime]):
    from concurrent.futures import ThreadPoolExecutor
    import contextvars
    from phase_agent.agents.exploration.agent import assess
    from phase_agent.agents.reliability.agent import assess as assess_reliability

    client = getattr(runtime.context.agent_client, "expert_client", runtime.context.agent_client)
    concurrent = (
        getattr(client, "supports_concurrent_experts", False) is True
        and not state.get("advice")
        and "reliability" in state["consultation"]["consult"]
    )
    executor = None
    if concurrent:
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="expert-reliability")
        ctx = contextvars.copy_context()
        future = executor.submit(
            ctx.run,
            assess_reliability,
            runtime.context.expert_call,
            state["snapshot"],
            state["consultation"],
        )
        runtime.context._pending_reliability = (executor, future)
    try:
        advice = assess(runtime.context.expert_call, state["snapshot"], state["consultation"])
    except BaseException:
        if executor is not None:
            pending = runtime.context._pending_reliability
            runtime.context._pending_reliability = None
            if pending is not None:
                pending[1].cancel()
                pending[0].shutdown(wait=True)
        raise
    return _record_advice(state, advice)


def reliability(state, runtime: Runtime[DecisionTeamRuntime]):
    from phase_agent.agents.reliability.agent import assess

    pending = runtime.context._pending_reliability
    runtime.context._pending_reliability = None
    if pending is not None:
        executor, future = pending
        try:
            advice = future.result()
        finally:
            executor.shutdown(wait=True)
    else:
        advice = assess(runtime.context.expert_call, state["snapshot"], state["consultation"])
    return _record_advice(state, advice)


def scientific_proposal(state, runtime: Runtime[DecisionTeamRuntime]):
    from phase_agent.agents.strategic.agent import propose

    action = propose(runtime.context.proposal_call, runtime.context.payload)
    return {"proposal": action}


def coordinated_proposal(state, runtime: Runtime[DecisionTeamRuntime]):
    from phase_agent.agents.strategic.agent import propose
    from phase_agent.evidence.snapshot import evidence_snapshot

    if (
        evidence_snapshot(runtime.context.payload)["snapshot_id"]
        != state["snapshot"]["snapshot_id"]
    ):
        raise ValueError("Scientific evidence changed during expert consultation")
    advice = list(state.get("advice", []))
    action = state.get("proposal") if not advice else None
    if action is None:
        action = propose(
            runtime.context.proposal_call,
            runtime.context.payload,
            snapshot=state["snapshot"],
            advice=advice,
        )
    action["_decision_team"] = {
        "snapshot_id": state["snapshot"]["snapshot_id"],
        "consultation": state["consultation"],
        "advice": advice,
    }
    return {"proposal": action}


def validate_proposal(state, runtime: Runtime[DecisionTeamRuntime]):
    from phase_agent.agents.common.proposal_validation import (
        proposal_errors,
        preserve_proposal_evidence,
    )

    errors = proposal_errors(state["proposal"], runtime.context.payload)
    from phase_agent.agents.common.dialogue_contract import is_dialogue
    from phase_agent.agents.permissions import missing_role_reasons

    client, payload = runtime.context.agent_client, runtime.context.payload
    # Native/frozen adapters validate original bindings at their own entry. Never
    # call the project model to recreate their already reviewed expert opinions.
    if (
        not errors
        and not is_dialogue(state["proposal"])
        and payload.get("mode") == "autonomous_search"
        and not getattr(client, "_validates_original_facts", False)
        and not getattr(client, "_codex_structured", False)
        and getattr(client, "_decision_source", None) != "codex"
    ):
        missing = missing_role_reasons(
            state["proposal"],
            state.get("advice", []),
            snapshot_id=(state.get("snapshot") or {}).get("snapshot_id"),
            state=payload.get("state") or {},
            context=payload.get("decision_context") or {},
        )
        errors.extend(
            "missing_required_role:" + role + ": " + reason for role, reason in missing.items()
        )
    from phase_agent.runtime.turn_process import process_event

    process_event("方案校验", {"通过": not errors, "具体错误": errors})
    if errors:
        error = ValueError(
            "Invalid LLM action: LangGraph proposal validation failed: " + "; ".join(errors)
        )
        error.validation_errors = list(errors)
        proposal = state["proposal"]
        if isinstance(proposal, dict) and isinstance(proposal.get("parameters", {}), dict):
            from phase_agent.policies.branch_conditions import operation_blocker

            tool = proposal.get("tool") or proposal.get("action_type")
            if tool in payload["allowed_tools"]:
                error.operation_blocker = operation_blocker(
                    proposal, (payload.get("decision_context") or {}).get("branch_conditions") or {}
                )
        preserve_proposal_evidence(error, proposal)
        raise error
    return {}
