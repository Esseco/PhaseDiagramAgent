"""Read-only recovery subgraph: receipt, artifacts, ledger and concrete next steps."""

from typing import TypedDict
from phase_agent.tools.state.execution_recovery_evidence import audit_execution


class RecoveryState(TypedDict, total=False):
    state_path: str
    business: dict
    report: dict
    inspect_artifacts: bool


def build_execution_recovery_graph():
    from langgraph.graph import StateGraph, START, END

    def audit(state):
        return {
            "report": audit_execution(
                state["state_path"],
                state["business"],
                inspect_artifacts=state.get("inspect_artifacts", True),
            )
        }

    graph = StateGraph(RecoveryState)
    graph.add_node("read_execution_receipts", audit)
    graph.add_edge(START, "read_execution_receipts")
    graph.add_edge("read_execution_receipts", END)
    return graph.compile(checkpointer=False, name="execution_recovery")


def execution_recovery_report(state_path, state, *, graph=None, inspect_artifacts=True):
    if graph is None:
        return audit_execution(str(state_path), state, inspect_artifacts=inspect_artifacts)
    return graph.invoke(
        {"state_path": str(state_path), "business": state, "inspect_artifacts": inspect_artifacts}
    )["report"]
