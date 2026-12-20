import hashlib

import pytest

from phase_agent.configuration.defaults.default_budget_rules import default_budget_rules
from phase_agent.configuration.defaults.default_dft_decision_config import default_dft_decision_config
from phase_agent.tools.budget.estimate_stage_cost import estimate_stage_cost
from phase_agent.tools.workflows.validate_dft_agent_decisions import validate_dft_agent_decisions


def test_size_and_mc_work_change_estimate():
    assert estimate_stage_cost("dft_single_point", atom_count=40)["value"] == 30
    assert estimate_stage_cost("dft_single_point", atom_count=80)["value"] == 240
    assert estimate_stage_cost("dft_relax", atom_count=40)["value"] == 900
    assert estimate_stage_cost("dft_relax", atom_count=80)["value"] == 7200
    assert estimate_stage_cost("deep_search", atom_count=40, mc_steps=10)["value"] == 1
    assert estimate_stage_cost("deep_search", atom_count=80, mc_steps=10)["value"] == pytest.approx(2**1.2)
    assert estimate_stage_cost("dft_single_point")["basis"] == "reference_size_assumed"
    with pytest.raises(ValueError):
        estimate_stage_cost("dft_single_point", atom_count=float("nan"))


def test_confirmed_costs_propagate_and_dft_relax_obeys_selection_limit(tmp_path):
    budgets = default_budget_rules()
    budgets["enforcement"] = "hard"
    budgets["stage_limits"]["dft_single_point"]["task_cost"] = 30
    config = default_dft_decision_config(budgets=budgets)
    config["selection_policy"] = {"max_relax_fraction": 1.0, "max_tasks_per_round": 2}
    assert config["action_costs"]["DFT_SINGLE_POINT"] == 30
    state = {"budget_reservations": {"running": {"status": "running", "stage": "dft_relax", "reserved_cost": 900}}}
    frame = tmp_path / "frame.vasp"
    frame.write_bytes(b"synthetic-geometry")
    digest = hashlib.sha256(frame.read_bytes()).hexdigest()
    state["active_model_version"] = "m"
    state["tasks"] = [{
        "status": "completed", "model_version": "m",
        "outputs": {"structure_checksum": digest, "extrapolation_monitor": {
            "extrapolation_failure": False, "failures": [],
            "final_feature_difference": 0.2, "feature_difference_threshold": 1.0,
        }},
    }]
    proposal = {"decisions": [{"candidate_id": str(i), "action": "DFT_RELAX"} for i in range(2)]}
    metrics = [{"candidate_id": str(i), "structure_path": str(frame),
                "structure_sha256": digest, "model_version": "m", "atom_count": 40, "predicted_Ehull": 0.01,
                "geometry_optimization_evidence": {
                    "source_task_id": f"prior-dft-{i}",
                    "residual_force_ev_per_angstrom": 0.2,
                    "force_tolerance_ev_per_angstrom": 0.05,
                }} for i in range(2)]
    result = validate_dft_agent_decisions(proposal, metrics, state, config=config, config_version="v", remaining_budget=3000)
    # The DFT per-selection cap supersedes historical cumulative stage counts.
    assert result["valid"] and len(result["accepted"]) == 2
    assert result["reserved_cost"] == 1800
    config["selection_policy"]["max_tasks_per_round"] = 1
    blocked = validate_dft_agent_decisions(
        proposal, metrics, state, config=config, config_version="v", remaining_budget=3000
    )
    assert not blocked["accepted"] and blocked["errors"] == ["dft_selection_task_limit"]
    one = validate_dft_agent_decisions(
        {"decisions": proposal["decisions"][:1]}, metrics, state,
        config=config, config_version="v", remaining_budget=3000,
    )
    assert len(one["accepted"]) == 1 and one["reserved_cost"] == 900


def test_running_reservation_still_consumes_non_dft_stage_capacity():
    from phase_agent.tools.budget.check_budget import check_budget

    limits = default_budget_rules()
    limits["stage_limits"]["relax_and_feature"]["max_tasks"] = 2
    state = {"budget_reservations": {"r": {"status": "running", "stage": "relax_and_feature"}}}
    request = {"stage": "relax_and_feature", "tasks": 1, "relative_cost": 1}
    assert check_budget(state, request, limits)["allowed"]
    blocked = check_budget(state, {**request, "tasks": 2}, limits)
    assert not blocked["allowed"] and "stage_task_limit" in blocked["reasons"]
