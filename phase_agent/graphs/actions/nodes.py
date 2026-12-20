"""Tool node adapters; scientific work remains in injected business callbacks."""

from langgraph.runtime import Runtime
from phase_agent.graphs.runtime_context import WorkflowRuntime, require_runtime


def create_tool_nodes(
    *,
    initialize=None,
    refresh=None,
    prepare=None,
    approve=None,
    validate=None,
    dispatch=None,
    finish=None,
):
    def accept(result, runtime, phase):
        if result.get("_graph_prepared"):
            require_runtime(runtime).frame = result
            return {"phase": phase}
        context = require_runtime(runtime)
        binding = getattr(context.frame.get("agent_client"), "_proposal_binding", None)
        if (
            binding
            and phase in {"proposed", "simulation_planned", "approval_checked"}
            and result.get("status") in {"not_configured", "rejected"}
            and not any(result.get(k) for k in (
                "agent_proposal", "record_id", "execution", "execution_result", "submitted"
            ))
        ):
            # Only a terminal return before routing to a handler can issue this evidence.
            result = {**result, "proposal_rejection": {
                **binding, "error_code": "proposal_validation_rejected",
                "execution_started": False, "submitted": False,
            }}
        return {"phase": phase, "response": context.finish(result)}

    def initial(state, runtime: Runtime[WorkflowRuntime]):
        context = require_runtime(runtime)
        return accept(context.callback("initialize", initialize)(), runtime, "initialized")

    def gated(name, callback, phase):
        def node(state, runtime: Runtime[WorkflowRuntime]):
            context = require_runtime(runtime)
            result = context.callback(name, callback)(context.frame)
            if name == "prepare":
                from phase_agent.runtime.decision_visibility import decision_summary
                from phase_agent.runtime.turn_process import process_event

                frame = result if result.get("_graph_prepared") else context.frame
                proposal = frame.get("proposal") or result.get("agent_proposal") or {}
                summary = decision_summary(proposal.get("raw_action") or {})
                if summary:
                    process_event("本轮科学判断（建议，非执行）", summary)
            return accept(result, runtime, phase)

        return node

    def validation_node(state, runtime: Runtime[WorkflowRuntime]):
        context = require_runtime(runtime)
        context.frame = context.callback("validate", validate)(context.frame)
        selected = context.frame["action"]["tool"] if context.frame["dispatch_ready"] else ""
        from phase_agent.runtime.turn_process import process_event

        process_event(
            "实际动作路由",
            {
                "selected_tool": selected or None,
                "dispatch_ready": bool(context.frame["dispatch_ready"]),
                "含义": "通过校验后的路线选择，不代表工具执行成功",
            },
        )
        return {
            "phase": "validated",
            "selected_tool": selected,
            "selected_operation": context.frame["action"].get("operation", "") if selected else "",
        }

    def dispatch_node(state, runtime: Runtime[WorkflowRuntime]):
        context = require_runtime(runtime)
        context.frame = context.callback("dispatch", dispatch)(context.frame)
        return {"phase": "executed"}

    def finish_node(state, runtime: Runtime[WorkflowRuntime]):
        context = require_runtime(runtime)
        return {
            "phase": "audited",
            "response": context.finish(context.callback("finish", finish)(context.frame)),
        }

    def simulation_plan(state, runtime: Runtime[WorkflowRuntime]):
        context = require_runtime(runtime)
        callback = context.stages.get("simulation_plan")
        return accept(
            callback(context.frame) if callback else context.frame, runtime, "simulation_planned"
        )

    def simulation_check(state, runtime: Runtime[WorkflowRuntime]):
        context = require_runtime(runtime)
        callback = context.stages.get("simulation_check")
        if callback:
            context.frame = callback(context.frame)
        return {"phase": "simulation_checked"}

    return {
        "initialize_action": initial,
        "model_refresh_barrier": gated("refresh", refresh, "refresh_checked"),
        "prepare_proposal": gated("prepare", prepare, "proposed"),
        "simulation_plan": simulation_plan,
        "simulation_check": simulation_check,
        "approval_gate": gated("approve", approve, "approval_checked"),
        "validate_action": validation_node,
        "audit_outcome": finish_node,
        "dispatch": dispatch_node,
    }
