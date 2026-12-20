"""Checkpointed training lifecycle with native external-result interrupts."""

from copy import deepcopy
from pathlib import Path
from typing import TypedDict
import hashlib
import json


class TrainingState(TypedDict, total=False):
    business: dict
    config: dict
    job_key: str
    inspection: dict | None
    request: dict
    handoff: dict
    route: str
    node_trace: list[str]


def build_training_handoff_graph(checkpointer=None):
    from langgraph.graph import StateGraph, START, END
    from langgraph.types import interrupt
    from phase_agent.tools.local.training_handoff import prepare_training_handoff, record_handoff

    def traced(state, name, **updates):
        return {"node_trace": [*(state.get("node_trace") or [])[-63:], name], **updates}

    def collect(state):
        current, handoff = prepare_training_handoff(
            deepcopy(state["business"]), state["job_key"], state["config"]
        )
        return traced(
            state,
            "collect_training_results",
            business=current,
            handoff=handoff or {},
            inspection=None,
            request={},
            route="record" if handoff else "done",
        )

    def record(state):
        current = record_handoff(deepcopy(state["business"]), state["job_key"], state["handoff"])
        stage = state["handoff"]["stage"]
        route = {
            "awaiting_manifest": "manifest_wait",
            "awaiting_validation": "validation_wait",
            "awaiting_activation_approval": "approval_wait",
            "activated": "done",
        }.get(stage, "input_wait")
        if stage in {"candidate_rejected", "validation_rejected"}:
            route = "done"
        return traced(state, "persist_training_transition", business=current, route=route)

    def waiting(name):
        def node(state):
            answer = interrupt(
                {"kind": name, "job_key": state["job_key"], "handoff": state["handoff"]}
            )
            # Only reconciliation with fresh canonical state can resume. No generic approval value.
            if (
                not isinstance(answer, dict)
                or answer.get("job_key") != state["job_key"]
                or not isinstance(answer.get("business"), dict)
                or not isinstance(answer.get("config"), dict)
            ):
                raise ValueError("training_resume_identity_mismatch")
            return traced(
                state, name, business=answer["business"], config=answer["config"], route="inspect"
            )

        return node

    graph = StateGraph(TrainingState)
    nodes = {
        "collect_training_results": collect,
        "persist_training_transition": record,
        "wait_for_manifest_return": waiting("manifest_return"),
        "wait_for_validation_return": waiting("validation_return"),
        "wait_for_activation_decision": waiting("activation_decision"),
        "wait_for_configuration_or_repair": waiting("configuration_or_repair"),
    }
    for name, node in nodes.items():
        graph.add_node(name, node)
    graph.add_edge(START, "collect_training_results")
    graph.add_conditional_edges(
        "collect_training_results",
        lambda s: s["route"],
        {"done": END, "record": "persist_training_transition"},
    )
    graph.add_conditional_edges(
        "persist_training_transition",
        lambda s: s["route"],
        {
            "done": END,
            "manifest_wait": "wait_for_manifest_return",
            "validation_wait": "wait_for_validation_return",
            "approval_wait": "wait_for_activation_decision",
            "input_wait": "wait_for_configuration_or_repair",
        },
    )
    for name in (
        "wait_for_manifest_return",
        "wait_for_validation_return",
        "wait_for_activation_decision",
        "wait_for_configuration_or_repair",
    ):
        graph.add_edge(name, "collect_training_results")
    return graph.compile(checkpointer=checkpointer, name="training_lifecycle")


def _run_job(graph, current, config, key, thread):
    from langgraph.types import Command

    invocation = {"configurable": {"thread_id": thread}, "recursion_limit": 32}
    snapshot = graph.get_state(invocation)
    # A finished, already activated handoff has no transition to resume.
    if (
        current["remote_finetune_jobs"][key].get("activated")
        and snapshot.values
        and not snapshot.next
    ):
        return {"business": current, "inspection": None}
    fresh = {
        "business": current,
        "config": config,
        "job_key": key,
        "node_trace": [],
    }
    if snapshot.next and any(task.interrupts for task in snapshot.tasks):
        graph.invoke(Command(resume=fresh), invocation)
    elif snapshot.next:
        # Recover a crash between nodes by rechecking canonical inputs, rather than
        # replaying an unfinished side effect against the checkpoint snapshot.
        graph.update_state(invocation, fresh, as_node="wait_for_configuration_or_repair")
        graph.invoke(None, invocation)
    else:
        graph.invoke(fresh, invocation)
    saved = graph.get_state(invocation)
    return saved.values


_TRAINING_DETACHED_KEYS = frozenset(
    {
        "tasks",
        "tiered_mc_state",
        "phase_records",
        "event_history",
        "action_records",
        "decisions",
        "invocations",
        "budget_reservations",
        "cost_history",
        "branch_hull_batches",
        "branch_energy_pools",
        "mlip_feedback_baselines",
        "recovery_review_history",
        "execution_reconciliations",
        "agent_state_summary",
        "current_state_snapshot",
    }
)


def run_training_handoffs(state, config, *, state_path=None, graph=None, _owned=False):
    from phase_agent.tools.local.recover_remote_training import INACTIVE
    from phase_agent.tools.local.training_handoff import prepare_training_handoff, record_handoff

    current = state if _owned else deepcopy(state)
    waits = []
    keys = [
        key
        for key, job in current.get("remote_finetune_jobs", {}).items()
        if job.get("status") not in INACTIVE
    ]

    if not keys:
        return current, waits

    detached = {key: current[key] for key in _TRAINING_DETACHED_KEYS if key in current}
    slim_current = {
        key: value for key, value in current.items() if key not in _TRAINING_DETACHED_KEYS
    }
    # Activation checks must still see in-flight work when large task histories are detached.
    from phase_agent.policies.workflow_policy import active_tasks

    if "tasks" in detached:
        slim_current["tasks"] = active_tasks(current)

    def run(execution_graph=None):
        business = slim_current
        for key in keys:
            if execution_graph is None:
                business, handoff = prepare_training_handoff(business, key, config)
                if handoff:
                    record_handoff(business, key, handoff)
            else:
                identity = json.dumps(
                    {
                        "state_path": str(Path(state_path).resolve()),
                        "job_key": key,
                        "directory": business["remote_finetune_jobs"][key]["directory"],
                    },
                    sort_keys=True,
                )
                saved = _run_job(
                    execution_graph,
                    business,
                    config,
                    key,
                    hashlib.sha256(identity.encode()).hexdigest(),
                )
                business, handoff = saved["business"], saved.get("handoff")
            if handoff and handoff["stage"] not in {
                "candidate_rejected",
                "validation_rejected",
                "activated",
            }:
                waits.append(business["remote_finetune_jobs"][key]["training_handoff"])
        return {**business, **detached}, waits

    if not state_path:
        return run()
    from copy import copy
    from filelock import FileLock
    from phase_agent.persistence.compact_checkpoints import CompactSqliteSaver as SqliteSaver

    path = Path(state_path).resolve().parent / "langgraph_training.sqlite"
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + ".lock", timeout=10):
        # Training handoff recovery needs the latest checkpoint and its parent;
        # retaining the generic eight-entry window multiplied large business
        # frames across every historical training thread.
        with SqliteSaver.from_conn_string(str(path), history_keep=3, namespace_keep=4) as saver:
            execution_graph = (
                copy(graph) if graph is not None else build_training_handoff_graph(saver)
            )
            execution_graph.checkpointer = saver
            return run(execution_graph)
