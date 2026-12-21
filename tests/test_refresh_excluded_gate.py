import copy

import pytest

from phase_agent.agents.reliability import extrapolation_round
from phase_agent.tools.workflows.model_refresh_gate import advance_refresh


def sample_state():
    accepted = {
        "task_id": "ok",
        "stage": "relax_and_feature",
        "status": "completed",
        "model_version": "m",
        "converged": True,
        "checks_passed": True,
        "model_refresh_id": "plan",
        "input_structure_sha256": "good",
        "outputs": {"optimizer_converged": True},
    }
    failed = {
        "task_id": "failed",
        "stage": "relax_and_feature",
        "status": "completed",
        "model_version": "m",
        "converged": True,
        "checks_passed": False,
        "model_refresh_id": "plan",
        "input_structure_sha256": "bad",
        "result_disposition": "excluded_extrapolation_failure",
        "outputs": {
            "optimizer_converged": True,
            "extrapolation_monitor": {"extrapolation_failure": True},
        },
    }
    return {
        "active_model_version": "m",
        "model_refresh": {
            "status": "waiting_results",
            "new_model_version": "m",
            "wave": 0,
            "task_ids": ["ok", "failed"],
            "plan": {"checksum": "plan", "total_unique": 2, "policy": {}},
        },
        "tasks": [accepted, failed],
        "phase_records": [{"record_id": "r", "source_task_id": "ok", "source_version": "m"}],
        "phase_diagrams": {
            "mlip": {"status": "completed", "model_version": "m", "entries": [{"record_id": "r"}]}
        },
    }


@pytest.mark.parametrize(
    "fraction,expected", [(0.075, "completed"), (0.1, "waiting_results"), (None, "waiting_results")]
)
def test_excluded_results_need_complete_below_threshold_evidence(monkeypatch, fraction, expected):
    status = "complete" if fraction is not None else "unknown"
    monkeypatch.setattr(
        extrapolation_round,
        "assess_current_rounds",
        lambda _: {
            "rounds": [
                {
                    "scope_id": "epoch_refresh",
                    "status": status,
                    "failure_fraction": fraction,
                    "direct_sampling_required": fraction is not None and fraction >= 0.1,
                }
            ]
        },
    )
    state, reason = advance_refresh(sample_state())
    assert state["model_refresh"]["status"] == expected
    assert bool(reason) == (expected != "completed")
    if expected == "completed":
        assert state["model_refresh"]["extrapolation_excluded_task_ids"] == ["failed"]
        assert state["model_refresh"]["partial"] is True


def test_wrong_model_exclusion_stays_unresolved(monkeypatch):
    monkeypatch.setattr(
        extrapolation_round,
        "assess_current_rounds",
        lambda _: {
            "rounds": [
                {"scope_id": "epoch_refresh", "status": "complete", "failure_fraction": 0.01}
            ]
        },
    )
    original = sample_state()
    original["tasks"][1]["model_version"] = "other"
    state, reason = advance_refresh(copy.deepcopy(original))
    assert state["model_refresh"]["status"] == "waiting_results"
    assert reason


def test_refresh_override_keeps_raw_monitor_and_does_not_forget_feedback(monkeypatch):
    state = sample_state()
    state["epoch_refresh_feature_threshold"] = 3.0
    state["feedback_processed_task_ids"] = ["ok", "failed"]
    state["processed_task_ids"] = ["ok", "failed"]
    state["budget_usage"] = {"actual_total_relative_cost": 4}
    failed = state["tasks"][1]
    monitor = failed["outputs"]["extrapolation_monitor"]
    monitor.update(feature_difference_threshold=1.0, final_feature_difference=2.0,
                   failures=[{"trigger": "final", "score": 2.0}])
    failed["outputs"]["relaxation_observation"] = {"extrapolation_failure": True}
    monkeypatch.setattr(extrapolation_round, "assess_current_rounds", lambda _: {
        "rounds": [{"scope_id": "epoch_refresh", "status": "complete", "failure_fraction": 0,
                    "direct_sampling_required": False}]
    })
    reviewed, reason = advance_refresh(state)
    assert reason and reviewed["model_refresh"]["status"] == "waiting_results"
    task = reviewed["tasks"][1]
    assert task["checks_passed"] and task["relaxation_quality"]["original_monitor"] == monitor
    assert not task["outputs"]["relaxation_observation"]["extrapolation_failure"]
    assert reviewed["feedback_processed_task_ids"] == state["feedback_processed_task_ids"]
    assert reviewed["budget_usage"] == state["budget_usage"]
    assert failed["checks_passed"] is False

    monitor["failures"].append({"trigger": "force_jump", "score": 4})
    reviewed, _ = advance_refresh(state)
    assert reviewed["tasks"][1]["checks_passed"] is False
    assert reviewed["model_refresh"]["extrapolation_excluded_task_ids"] == ["failed"]
