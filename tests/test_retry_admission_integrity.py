from phase_agent.evidence.build_decision_context import build_decision_context
from phase_agent.tools.state.restart_failed_task import restart_failed_task
from phase_agent.configuration.defaults.default_budget_rules import default_budget_rules


def test_history_limit_does_not_remove_live_retry_permissions():
    tasks = [{'task_id': f'T{i}', 'stage': 'dft_single_point', 'status': 'failed'} for i in range(8)]
    context = build_decision_context({'tasks': tasks}, recent_limit=1)
    assert {t['task_id'] for t in context['retryable_tasks']} == {t['task_id'] for t in tasks}


def test_retry_drops_old_checksum_but_preserves_scientific_parameters():
    original = {'task_id':'T','task_key':'K','stage':'dft_single_point','status':'failed',
                'task_checksum':'stale','planned_relative_cost':2,'parameters':{'incar_settings':{}}}
    result = restart_failed_task({'tasks':[original]}, 'T', budget_limits=default_budget_rules(), config_version='C')
    assert result['status']=='prepared'
    assert 'task_checksum' not in result['task']
    assert result['task']['parameters']==original['parameters']
    assert result['task']['stage']=='dft_single_point'


def test_retry_visibility_validation_and_reservation_agree_on_legacy_receipts():
    from phase_agent.evidence.workflow_blockers import execution_facts
    from phase_agent.policies.validate_tool_action import validate_tool_action

    session = {
        "status": "confirmed",
        "confirmed_snapshot": {
            "config_version": "c",
            "config": {
                "agent": {"allowed_tools": ["restart_failed_task"]},
                "budgets": default_budget_rules(),
                "frozen_parameters": [],
            },
        },
    }
    registry = {"restart_failed_task": {"handler": lambda **_: None}}
    action = {
        "tool": "restart_failed_task",
        "task_key": "retry-batch",
        "target_ids": ["f"],
        "parameters": {},
        "budget": 0,
    }
    failed = {
        "task_id": "f",
        "task_key": "original",
        "stage": "deep_search",
        "status": "failed",
        "model_version": "m",
        "config_version": "c",
        "planned_relative_cost": 1,
    }
    done = {**failed, "task_id": "r", "task_key": "legacy", "status": "completed"}
    for eligible, tasks in (
        (True, [failed]),
        (False, [failed, {**done, "retry_of": "f"}]),
        (False, [{**failed, "retry_task_id": "r"}, done]),
        (False, [{**failed, "retry_task_id": "unknown"}]),
        (False, [failed, {**done, "status": "pending", "retry_of": "f"}]),
        (False, [failed, {**done, "task_key": "original:retry:1"}]),
        (False, [failed, {"retry_of": "f", "status": "pending"}]),
        (False, [{**failed, "recovery_cancelled": True}]),
        (False, [failed, {**failed, "task_key": "duplicate"}]),
        (False, [{**failed, "dft_discarded": True}]),
    ):
        state = {"tasks": tasks, "active_model_version": "m", "confirmed_config_version": "c"}
        assert bool(execution_facts(state)["retryable_tasks"]) is eligible
        assert validate_tool_action(action, state, session, registry)["valid"] is eligible
        result = restart_failed_task(
            state, "f", budget_limits=default_budget_rules(), config_version="c"
        )
        assert (result["status"] == "prepared") is eligible
        assert len(result["state"].get("budget_reservations") or {}) == int(eligible)
        assert "budget_reservations" not in state
