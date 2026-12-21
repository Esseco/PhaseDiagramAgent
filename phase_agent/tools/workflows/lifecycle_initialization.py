"""Confirmed configuration and runtime dependency initialization."""

from phase_agent.interface_compatibility import call_with_optimizations

from copy import deepcopy
from phase_agent.configuration.runtime.build_effective_run_config import (
    build_effective_run_config,
)
from phase_agent.configuration.runtime.authorize_budget_extension import (
    authorize_budget_extension,
)
from phase_agent.tools.dispatch.create_tool_registry import create_tool_registry
from phase_agent.tools.workflows.create_workflow_handlers import (
    create_workflow_handlers,
)
from phase_agent.tools.workflows.lifecycle_support import (
    _read_state_for_runner,
    _save_runner_state,
    _config_migration_block_message,
)


def _initialize_workflow(
    manager,
    phase_references,
    run_config,
    config_session,
    *,
    state=None,
    handlers=None,
    registry=None,
    agent_client=None,
    execution_mode="interactive",
    human_feedback=None,
    replay_record=None,
    recovered_results=None,
    max_steps=1,
    invocation_id=None,
    state_path=None,
    approval_directory=None,
    initial_long_term_advice=None,
    dispatcher=None,
    task_runner=None,
    result_collector=None,
    approve_budget_extension=False,
    **runtime_adapters,
):
    """Build the effective config and run bounded validated Agent actions."""
    snapshot = config_session.get("confirmed_snapshot") or {}
    if config_session.get("status") != "confirmed" or not snapshot:
        return {
            "status": "rejected",
            "reason": "configuration_not_confirmed",
            "submitted": False,
        }
    effective_config = build_effective_run_config(config_session, run_config)
    effective_handlers = create_workflow_handlers(
        handlers,
        stage_registry=runtime_adapters.get("stage_registry"),
        candidates_provider=runtime_adapters.get("dft_candidates_provider"),
        qbc_evaluator=runtime_adapters.get("qbc_evaluator"),
    )
    effective_registry = registry or create_tool_registry(effective_handlers)
    context = {
        "manager": manager,
        "relax_mc_runtime": {
            "stage_profiles": deepcopy(getattr(task_runner, "stage_profiles", {})),
            "batch_sizes": deepcopy(getattr(task_runner, "batch_sizes", {})),
            "worker_command": list(getattr(task_runner, "worker_command", [])),
        },
        "phase_references": phase_references,
        "effective_config": deepcopy(effective_config),
        "dispatcher": dispatcher,
        "agent_client": agent_client,
        **runtime_adapters,
    }
    automatic_results = []
    collection_report = None
    loaded_state = _read_state_for_runner(state, state_path or effective_config.get("state_path"))
    from phase_agent.persistence.result_recovery_commit import refresh_manager_after_recovery

    refresh_manager_after_recovery(manager, loaded_state, effective_config.get("ledger_path"))
    from phase_agent.policies.workflow_policy import normalize_workflow_state

    loaded_state = call_with_optimizations(
        normalize_workflow_state, loaded_state, _optimizations={"_owned": True}
    )
    if (
        loaded_state.get("confirmed_config_version") == snapshot["config_version"]
        and loaded_state.get("confirmed_config") is not None
        and loaded_state["confirmed_config"] != snapshot["config"]
    ):
        return {
            "status": "configuration_version_mismatch",
            "state": loaded_state,
            "reason": "配置版本名相同但快照内容不同，不能混用；请核对已确认配置。",
            "submitted": False,
            "steps_executed": 0,
        }
    migration = call_with_optimizations(
        authorize_budget_extension,
        loaded_state,
        snapshot,
        user_approved=approve_budget_extension,
        _optimizations={"_owned": True},
    )
    if migration["status"].startswith("rejected") or migration["status"] == "approval_required":
        from phase_agent.tools.workflows.recover_saved_results import (
            recover_saved_results,
        )

        loaded_state = recover_saved_results(
            loaded_state,
            manager=manager,
            phase_references=phase_references,
            run_config=run_config,
            state_path=state_path,
            task_runner=task_runner,
            result_collector=result_collector,
            **runtime_adapters,
        )
        return {
            "status": "rejected",
            "reason": migration["status"],
            "submitted": False,
            "config_version": snapshot["config_version"],
            "state": loaded_state,
            "migration": migration,
            "message": _config_migration_block_message(migration),
        }
    loaded_state = migration["state"]
    layout = (run_config or {}).get("workspace_layout")
    if layout:
        from pathlib import Path

        selected_state = state_path or effective_config["state_path"]
        if Path(layout["state_path"]).resolve() != Path(selected_state).resolve():
            raise ValueError("isolated_run_state_path_mismatch")
        loaded_state["workspace_layout"] = deepcopy(layout)
    if migration["status"] == "deferred_supercell_revision":
        snapshot = {
            "config": deepcopy(loaded_state["confirmed_config"]),
            "config_version": loaded_state["confirmed_config_version"],
        }
        config_session = {**config_session, "confirmed_snapshot": snapshot}
        effective_config = build_effective_run_config(config_session, run_config)
        context["effective_config"] = deepcopy(effective_config)
    if migration["status"] in {"deferred_supercell_revision", "supercell_revision_applied"}:
        boundary = deepcopy(effective_config["system"]["boundary"])
        manager.boundary = boundary
        manager.data["boundary"] = deepcopy(boundary)
    supplied_policy = runtime_adapters.get("scientific_decision_policy")
    if supplied_policy:
        if not isinstance(supplied_policy, dict) or supplied_policy.get("schema_version") != 1:
            raise ValueError("unsupported_scientific_decision_policy")
        loaded_state.setdefault("scientific_decision_policy", deepcopy(supplied_policy))
    if loaded_state.get("active_model"):
        effective_config["mlip"] = {
            **(effective_config.get("mlip") or {}),
            **deepcopy(loaded_state["active_model"]),
        }
        context["effective_config"] = deepcopy(effective_config)
    if approve_budget_extension:
        if migration["status"] in {"extended", "empty_run_rebound"}:
            limits = deepcopy(effective_config.get("budgets") or {})
            loaded_state["budget_limits"] = limits
            total_limit = limits.get("total_relative_cost")
            if total_limit is not None:
                used = float(
                    (loaded_state.get("budget_usage") or {}).get("total_relative_cost", 0) or 0
                )
                reserved = float(loaded_state.get("reserved_relative_cost", 0) or 0)
                loaded_state["budget_remaining"] = max(0.0, float(total_limit) - used - reserved)
            else:
                loaded_state["budget_remaining"] = None
            _save_runner_state(loaded_state, state_path or effective_config.get("state_path"))
            return {
                "status": "config_migrated",
                "state": loaded_state,
                "migration": {key: value for key, value in migration.items() if key != "state"},
                "from_config_version": migration.get("from"),
                "config_version": snapshot["config_version"],
                "submitted": False,
            }
        if migration["status"] == "unchanged":
            return {
                "status": "config_migration_not_needed",
                "state": loaded_state,
                "config_version": snapshot["config_version"],
                "submitted": False,
            }
    prepared = {
        "_workflow_prepared": True,
        "manager": manager,
        "phase_references": phase_references,
        "run_config": run_config,
        "config_session": config_session,
        "state": state,
        "handlers": handlers,
        "registry": registry,
        "agent_client": agent_client,
        "execution_mode": execution_mode,
        "human_feedback": human_feedback,
        "replay_record": replay_record,
        "recovered_results": recovered_results,
        "max_steps": max_steps,
        "invocation_id": invocation_id,
        "state_path": state_path,
        "approval_directory": approval_directory,
        "initial_long_term_advice": initial_long_term_advice,
        "dispatcher": dispatcher,
        "task_runner": task_runner,
        "result_collector": result_collector,
        "approve_budget_extension": approve_budget_extension,
        "runtime_adapters": runtime_adapters,
        "snapshot": snapshot,
        "effective_config": effective_config,
        "effective_handlers": effective_handlers,
        "effective_registry": effective_registry,
        "context": context,
        "automatic_results": automatic_results,
        "collection_report": collection_report,
        "loaded_state": loaded_state,
    }

    from phase_agent.tools.workflows.saved_dft_input_frame import prepare_saved_dft_input_frame
    from phase_agent.tools.workflows.saved_refresh_frame import prepare_saved_refresh_frame

    from phase_agent.tools.workflows.saved_exact_relax_frame import prepare_saved_exact_relax_frame

    return prepare_saved_exact_relax_frame(
        prepare_saved_dft_input_frame(prepare_saved_refresh_frame(prepared))
    )
