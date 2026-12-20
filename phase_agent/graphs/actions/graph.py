"""Explicit gated tool routing with invocation-local Runtime dependencies."""

from phase_agent.graphs.state import ToolActionState
from phase_agent.graphs.runtime_context import WorkflowRuntime
from phase_agent.graphs.actions.nodes import create_tool_nodes


def build_tool_action_graph(
    *,
    registry,
    initialize=None,
    refresh=None,
    prepare=None,
    approve=None,
    validate=None,
    dispatch=None,
    finish=None,
    group_actions=False,
):
    from langgraph.graph import StateGraph, START, END
    from phase_agent.tools.dispatch.scientific_operations import operation_catalog

    operations = operation_catalog(list(registry))
    operation_names = {row["operation"] for row in operations}

    nodes = create_tool_nodes(
        initialize=initialize,
        refresh=refresh,
        prepare=prepare,
        approve=approve,
        validate=validate,
        dispatch=dispatch,
        finish=finish,
    )

    def route_tool(state):
        if group_actions and state["selected_tool"]:
            from phase_agent.graphs.actions.groups import group_for

            return group_for(state["selected_tool"])
        if state.get("selected_operation") in operation_names:
            return "operation__" + state["selected_operation"]
        return "tool__" + state["selected_tool"] if state["selected_tool"] else "audit_outcome"

    graph = StateGraph(ToolActionState, context_schema=WorkflowRuntime)
    for name, node in nodes.items():
        if name == "dispatch":
            continue
        graph.add_node(name, node)
    graph.add_edge(START, "initialize_action")
    stages = (
        "initialize_action", "model_refresh_barrier", "prepare_proposal",
        "simulation_plan", "approval_gate", "validate_action",
    )
    for source, target in zip(stages, stages[1:]):
        graph.add_conditional_edges(
            source, lambda state, next_node=target: END if "response" in state else next_node,
            [END, target],
        )
    if group_actions:
        from phase_agent.graphs.actions.groups import group_for, build_action_group

        groups = {}
        for name in registry:
            groups.setdefault(group_for(name), []).append(name)
        graph.add_conditional_edges("validate_action", route_tool, ["audit_outcome", *groups])
        for group, names in groups.items():
            graph.add_node(
                group, build_action_group(names, nodes["dispatch"], group, operations=operations)
            )
            graph.add_edge(group, "simulation_check")
    else:
        graph.add_conditional_edges(
            "validate_action",
            route_tool,
            [
                "audit_outcome",
                *("tool__" + name for name in registry),
                *("operation__" + name for name in operation_names),
            ],
        )
        for name in registry:
            graph.add_node("tool__" + name, nodes["dispatch"])
            graph.add_edge("tool__" + name, "simulation_check")
        for name in operation_names:
            graph.add_node("operation__" + name, nodes["dispatch"])
            graph.add_edge("operation__" + name, "simulation_check")
    graph.add_edge("simulation_check", "audit_outcome")
    graph.add_edge("audit_outcome", END)
    compiled = graph.compile(checkpointer=False, name="approved_scientific_action")
    from phase_agent.graphs.subgraph_visibility import expose_child

    from phase_agent.graphs.decision_team.graph import build_proposal_graph

    expose_child(compiled, "prepare_proposal", build_proposal_graph())
    if group_actions:
        for group in groups:
            expose_child(compiled, group, graph.nodes[group].runnable)
    compiled.registered_scientific_tools = frozenset(registry)
    compiled.scientific_operations = operation_catalog(registry=registry)
    compiled.registered_operation_contracts = operations
    return compiled


def run_tool_action_graph(*, tool_graph=None, registry, **stages):
    # Independent bound: nested graphs otherwise inherit outer recursion limits.
    if tool_graph is None:
        tool_graph = build_tool_action_graph(registry=registry)
    registered = getattr(tool_graph, "registered_scientific_tools", frozenset())
    missing = [name for name in registry if name not in registered]
    if missing:
        # Legacy and injected graphs may only describe tools through their child nodes.
        supported = set(tool_graph.nodes)
        for _, child in tool_graph.get_subgraphs(recurse=True):
            supported.update(child.nodes)
        unsupported = [name for name in missing if "tool__" + name not in supported]
        if unsupported:
            raise ValueError(f"Tools absent from compiled action graph: {unsupported}")
    context = WorkflowRuntime(stages=stages, expose_response=False)
    tool_graph.invoke({}, {"recursion_limit": 32}, context=context)
    if context.response is None:
        raise RuntimeError("Tool graph did not return a business response")
    return context.response
