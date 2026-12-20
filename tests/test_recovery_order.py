"""Recovery must preserve per-task commitments when reports arrive out of order."""

from copy import deepcopy

import pytest

from phase_agent.analysis.cost.calibrate_relative_cost import calibrate_relative_cost
from phase_agent.tools.state.reconcile_task_results import reconcile_task_results
from phase_agent.tools.workflows.apply_scientific_feedback import apply_scientific_feedback
from tests.test_mc_repair_feedback import build_case


def task(identifier, stage="relax_and_feature"):
    return {
        "task_id": str(identifier),
        "task_key": f"key-{identifier}",
        "stage": stage,
        "structure_id": f"s-{identifier}",
        "model_version": "m1",
        "status": "running",
        "planned_relative_cost": identifier,
    }


@pytest.mark.parametrize("stage", ["relax_and_feature", "dft_single_point"])
@pytest.mark.parametrize("late", ["running", "pending"])
def test_late_report_does_not_reopen_settled_task_or_budget(stage, late):
    row = task(1, stage)
    state = {
        "tasks": [row],
        "budget_reservations": {"key-1": {"stage": stage, "status": "running", "reserved_cost": 1}},
    }
    final = {**row, "status": "completed", "actual_cost": 1}
    first = reconcile_task_results(state, [final])["state"]
    assert first["budget_reservations"]["key-1"]["status"] == "settled"
    for reports in ([{**row, "status": late}], [{**row, "status": late}, final]):
        replay = reconcile_task_results(first, reports)
        assert replay["state"] == first
        assert all(r["status"] == "already_processed" for r in replay["reconciled"])
    assert first["pending_tasks"] == []
    assert first["budget_usage"]["total_relative_cost"] == 1
    wrong = reconcile_task_results(first, [{**row, "task_key": "other"}])
    assert wrong["reconciled"][0]["reason"] == "result_binding_mismatch:task_key"


def test_new_and_duplicate_ids_keep_first_match_and_settle_once_in_one_batch():
    old = task(1)
    duplicate = {**old, "task_key": "another-attempt", "status": "cancelled"}
    new = task(2)
    reports = [
        {**old, "status": "completed", "actual_cost": 1},
        new,
        {**new, "status": "failed", "actual_cost": 2},
        new,
    ]
    before = deepcopy(reports)
    result = reconcile_task_results({"tasks": [old, duplicate]}, reports)
    state = result["state"]
    assert [t["status"] for t in state["tasks"]] == ["completed", "cancelled", "failed"]
    assert state["tasks"][1] == duplicate
    assert state["processed_task_ids"] == ["1", "2"]
    assert state["pending_tasks"] == []
    assert reports == before


@pytest.mark.parametrize("order", [(1, 10), (10, 1)])
@pytest.mark.parametrize("reconcile_first", [False, True])
def test_feedback_costs_use_each_original_plan_and_survive_late_running(
    tmp_path, monkeypatch, order, reconcile_first
):
    manager, example, _ = build_case(tmp_path)
    monkeypatch.setattr("phase_agent.persistence.shared_dft.publish", lambda *a, **k: None)
    monkeypatch.setattr("phase_agent.persistence.shared_dft.import_records", lambda *a, **k: None)
    tasks = [
        {**task(i), "structure_id": example["structure_id"], "branch_id": example["branch_id"]}
        for i in order
    ]
    state = {"tasks": tasks}
    reports = [
        {
            **row,
            "status": "completed",
            "converged": True,
            "checks_passed": True,
            "actual_cost": row["planned_relative_cost"],
            "outputs": {
                "energy": -20,
                "energy_unit": "eV",
                "actual_phase": "O3",
                "composition": {"Na": 1, "Co": 1, "O": 2},
            },
        }
        for row in tasks
    ]
    if reconcile_first:
        reports[0]["planned_relative_cost"] = 99
        reports.append(tasks[0])
        state = reconcile_task_results(state, reports)["state"]
    result = apply_scientific_feedback(state, reports, manager=manager, active_model_version="m1")
    assert not result["rejected"]
    recovered = result["state"]
    assert {row["task_id"]: row["planned_cost"] for row in recovered["cost_history"]} == {
        "1": 1,
        "10": 10,
    }
    assert calibrate_relative_cost(recovered, "relax_and_feature") == (1.0, 2)
    assert all(row["status"] == "completed" for row in recovered["tasks"])
    assert all(row["planned_relative_cost"] == int(row["task_id"]) for row in recovered["tasks"])


@pytest.mark.parametrize("reconcile_first", [False, True])
@pytest.mark.parametrize("later", ["failed", "completed", "submitted"])
def test_feedback_does_not_overwrite_the_first_terminal_receipt(reconcile_first, later):
    from tests.test_stability_boundaries import manager_and_result

    manager, row = manager_and_result()
    first = {**row, "actual_cost": 2}
    late = {
        **row,
        "actual_cost": 9,
        "status": later,
        "outputs": {**row["outputs"], "energy": -30.0},
    }
    state = {
        "tasks": [{**row, "status": "running", "outputs": {}}],
        "budget_reservations": {row["task_key"]: {"status": "running", "reserved_cost": 2}},
    }
    if reconcile_first:
        state = reconcile_task_results(state, [first, late])["state"]
        assert state["budget_usage"]["total_relative_cost"] == 2
    answer = apply_scientific_feedback(state, [first, late], manager=manager)
    saved = answer["state"]
    assert len(answer["recorded"]) == 1
    assert saved["tasks"][0]["status"] == "completed"
    assert saved["tasks"][0]["outputs"]["energy"] == -10.0
    assert saved["tasks"][0]["actual_cost"] == 2
    assert [item["actual_cost"] for item in saved["cost_history"]] == [2]
    assert [item["energy"] for item in saved["phase_records"]] == [-10.0]


def test_feedback_uses_same_first_task_as_reconciliation_for_duplicate_legacy_ids():
    from tests.test_stability_boundaries import manager_and_result

    manager, row = manager_and_result()
    receipt = {**row, "actual_cost": 2}
    duplicate = {**row, "task_key": "another-attempt", "status": "cancelled", "actual_cost": 7}
    state = {"tasks": [{**row, "status": "running", "outputs": {}}, duplicate]}
    state = reconcile_task_results(state, [receipt])["state"]
    answer = apply_scientific_feedback(state, [receipt], manager=manager)
    assert [item["actual_cost"] for item in answer["state"]["cost_history"]] == [2]
    assert answer["state"]["tasks"][1] == duplicate
    assert len(answer["state"]["phase_records"]) == 1
