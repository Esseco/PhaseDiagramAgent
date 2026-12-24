"""Evaluate only user-confirmed numerical convergence rules."""

from __future__ import annotations

from typing import Any
from math import isclose, isfinite
from phase_agent.analysis.convergence.single_point_validation import single_point_validation
from phase_agent.tools.state.task_waiting import awaiting_task_result


REQUIRED_RULES = (
    "hull_change_tolerance",
    "stable_model_update_epochs",
    "final_energy_mae_tolerance",
    "minimum_recent_dft_checks",
)


def feedback_rules(rules):
    """Use the same confirmed error limits for training decisions and final checks."""
    config = _normalize_rules({k: v for k, v in rules.items() if v is not None})
    return {
        "stable_feedback_cycles": 1,
        "minimum_ground_state_dft_fraction": 0.6,
        "final_energy_mae_tolerance": 0.005,
        "final_force_rmse_tolerance": 0.05,
        **config,
    }


def check_global_convergence(
    state: dict[str, Any], *, rules: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Keep pending work, missing evidence, budget exhaustion and acceptance distinct."""
    config = _normalize_rules(rules or {})
    missing_rules = [name for name in REQUIRED_RULES if config.get(name) is None]
    if missing_rules:
        return {
            "status": "needs_confirmed_convergence_rules",
            "converged": False,
            "criteria_satisfied": False,
            "reason": "confirmed_thresholds_missing",
            "missing_rules": missing_rules,
            "config_version": state.get("confirmed_config_version"),
        }
    feedback = "stable_feedback_cycles" in config
    strict_gs = feedback and config.get("ground_state_energy_mae_tolerance") is not None
    required = int(config.get("stable_feedback_cycles", config["stable_model_update_epochs"]))
    minimum_checks = int(config["minimum_recent_dft_checks"])
    invalid_limits = any(
        config.get(name) is not None and (not _number(config[name]) or config[name] < 0)
        for name in (
            "hull_change_tolerance",
            "final_energy_mae_tolerance",
            "ground_state_energy_mae_tolerance",
            "ground_state_force_rmse_tolerance",
            "final_energy_rmse_tolerance",
            "final_force_mae_tolerance",
            "final_force_rmse_tolerance",
            "phase_competition_gap_ev_per_atom",
        )
    )
    if feedback and (strict_gs != (config.get("ground_state_force_rmse_tolerance") is not None)):
        invalid_limits = True
    if required <= 0 or minimum_checks < 0 or invalid_limits:
        return {
            "status": "needs_confirmed_convergence_rules",
            "converged": False,
            "criteria_satisfied": False,
            "reason": "confirmed_thresholds_invalid",
        }
    active = [
        item
        for item in state.get("tasks", [])
        if awaiting_task_result(item)
        or (
            feedback
            and item.get("status")
            in {"pending", "running", "submitted", "unknown", "submission_unknown"}
        )
    ]
    if active:
        return {
            "status": "tasks_awaiting_results",
            "converged": False,
            "criteria_satisfied": False,
            "reason": "tasks_in_progress_or_unknown",
            "active_task_ids": [row.get("task_id") for row in active],
        }
    epochs = _unique_model_epochs(state.get("model_update_epochs") or [])
    if feedback:
        epochs = list(
            {
                r["cycle_id"]: r
                for r in state.get("feedback_cycles", [])
                if r.get("model_version") == state.get("active_model_version")
                and r.get("method") == "mlip"
                and r.get("complete") is True
            }.values()
        )
    tail = epochs[-required:]
    enough_epochs = len(tail) == required
    if strict_gs and enough_epochs:
        hull = ((state.get("phase_diagrams") or {}).get("mlip") or {}).get("version")
        enough_epochs = bool(hull and tail[-1].get("hull_version") == hull)
    change_key = "phase_hull_change" if strict_gs else "hull_change"
    stable_key = "phases_unchanged" if strict_gs else "ground_state_unchanged"
    hull_values_known = enough_epochs and all(_number(row.get(change_key)) for row in tail)
    ground_states_known = enough_epochs and all(row.get(stable_key) is not None for row in tail)
    errors = (
        list(state.get("final_frame_dft_errors") or [])[-minimum_checks:] if minimum_checks else []
    )
    errors_known = len(errors) == minimum_checks and all(
        _number(row.get("error_ev_per_atom")) for row in errors
    )
    recent_mae = (
        sum(abs(float(row["error_ev_per_atom"])) for row in errors) / len(errors)
        if errors_known and errors
        else 0.0
        if errors_known
        else None
    )
    version = state.get("active_model_version") or (tail[-1].get("model_version") if tail else None)
    validation = single_point_validation(
        state,
        model_version=version,
        minimum_checks=minimum_checks,
        phase_gap=config.get("phase_competition_gap_ev_per_atom"),
        require_independent=feedback,
    )
    metrics = validation["metrics"]
    if (
        state.get("dft_dataset_records")
        or config.get("phase_competition_gap_ev_per_atom") is not None
    ):
        errors_known = metrics["enough_checks"]
        recent_mae = metrics["energy_per_atom"]["mae"]

    def within(value, key):
        limit = float(config[key])
        return value < limit if feedback else value <= limit

    def stable_hull(row):
        delta = abs(float(row[change_key]))
        limit = float(config["hull_change_tolerance"])
        if strict_gs:
            return delta < limit and not isclose(delta, limit, rel_tol=0, abs_tol=1e-12)
        return delta <= limit

    checks = {
        "model_update_epoch_count": enough_epochs,
        "hull_stable": hull_values_known and all(stable_hull(row) for row in tail),
        "ground_states_stable": ground_states_known
        and all(row.get(stable_key) is True for row in tail),
        "final_frame_dft_calibrated": errors_known
        and recent_mae is not None
        and within(recent_mae, "final_energy_mae_tolerance"),
    }
    if not strict_gs and config.get("phase_competition_gap_ev_per_atom") is not None:
        checks["competing_phases_agree"] = validation["phase_competition"]["passed"]
    for rule, metric, statistic in (
        ("final_energy_rmse_tolerance", "energy_per_atom", "rmse"),
        ("final_force_mae_tolerance", "forces", "mae"),
        ("final_force_rmse_tolerance", "forces", "rmse"),
    ):
        if config.get(rule) is not None:
            value = metrics[metric][statistic]
            checks[rule] = errors_known and value is not None and within(value, rule)
    if feedback:
        from phase_agent.analysis.convergence.independent_evidence import ground_state_validation

        checked = ground_state_validation(state, version)
        validation["ground_state"] = checked
        if strict_gs:
            checks["ground_state_dft_validated"] = checked["fraction"] == 1.0
            checks["ground_state_accuracy"] = all(
                _number(checked.get(metric)) and within(checked[metric], rule)
                for metric, rule in (
                    ("energy_mae", "ground_state_energy_mae_tolerance"),
                    ("force_rmse", "ground_state_force_rmse_tolerance"),
                )
            )
        else:
            checks["ground_state_dft_validated"] = checked["fraction"] is not None and checked[
                "fraction"
            ] > float(config.get("minimum_ground_state_dft_fraction", 0.6))
    missing = []
    if strict_gs and not checks["ground_state_dft_validated"]:
        missing.append("ground_state_same_frame_single_points")
    if not enough_epochs:
        missing.append(
            "complete_search_dft_feedback_cycles"
            if feedback
            else "consecutive_unique_model_update_epochs"
        )
    if enough_epochs and not hull_values_known:
        missing.append("feedback_cycle_hull_change" if feedback else "model_epoch_hull_change")
    if enough_epochs and not ground_states_known:
        missing.append(
            "feedback_cycle_ground_state_stability"
            if feedback
            else "model_epoch_ground_state_stability"
        )
    if not errors_known:
        missing.append("final_frame_dft_error")
    if not strict_gs and validation["phase_competition"]["status"] == "missing_evidence":
        missing.append("competing_phase_same_frame_dft")
    coverage = state.get("coverage") or state.get("coverage_summary")
    coverage_risk = _coverage_risk(coverage)
    coverage_risk["unreturned_dft_wait_waived_task_ids"] = [
        t.get("task_id")
        for t in state.get("tasks", [])
        if t.get("recovery_wait_waived") is True
        and t.get("status") in {"pending", "running", "submitted", "unknown"}
    ]
    if all(checks.values()):
        # An external preview is accepted only for its bound evidence, never for a later run.
        accepted = state.get("user_accepted_convergence") is True and not state.get(
            "external_convergence_acceptance"
        )
        return {
            "status": "finished" if accepted else "numerical_criteria_satisfied",
            "converged": accepted,
            "criteria_satisfied": True,
            "requires_user_acceptance": not accepted,
            "reason": "user_accepted_numerical_convergence"
            if accepted
            else "numerical_criteria_met_coverage_review_required",
            "checks": checks,
            "coverage_evidence": coverage,
            "coverage_risk": coverage_risk,
            "coverage_is_hard_condition": False,
            "recent_final_frame_mae_ev_per_atom": recent_mae,
            "single_point_validation": validation,
            "model_update_epochs_counted": [row.get("model_version") for row in tail],
            "feedback_cycles_counted": [row.get("cycle_id") for row in tail] if feedback else [],
            "config_version": state.get("confirmed_config_version"),
        }
    if missing:
        status, reason = "insufficient_evidence", "required_results_missing"
    else:
        status, reason = "continue", "numerical_checks_not_met"
    return {
        "status": status,
        "converged": False,
        "criteria_satisfied": False,
        "reason": reason,
        "checks": checks,
        "missing_evidence": missing,
        "coverage_evidence": coverage,
        "coverage_risk": coverage_risk,
        "coverage_is_hard_condition": False,
        "recent_final_frame_mae_ev_per_atom": recent_mae,
        "single_point_validation": validation,
        "model_update_epochs_counted": [row.get("model_version") for row in tail],
        "feedback_cycles_counted": [row.get("cycle_id") for row in tail] if feedback else [],
    }


def _normalize_rules(rules):
    config = dict(rules)
    for old, new in (
        ("stable_rounds", "stable_iterations"),
        ("coverage_threshold", "minimum_coverage_fraction"),
        ("dft_correction_tolerance", "final_frame_error_tolerance"),
        ("stable_iterations", "stable_model_update_epochs"),
        ("final_frame_error_tolerance", "final_energy_mae_tolerance"),
        ("hull_tolerance", "hull_change_tolerance"),
    ):
        if new not in config and old in config:
            config[new] = config[old]
    return config


def _unique_model_epochs(rows):
    ordered, positions = [], {}
    for row in rows:
        version = row.get("model_version") if isinstance(row, dict) else None
        if not version:
            continue
        if version in positions:
            ordered[positions[version]] = row
        else:
            positions[version] = len(ordered)
            ordered.append(row)
    return ordered


def _coverage_risk(coverage):
    if not coverage:
        return {"status": "unknown", "message": "coverage evidence missing; user review required"}
    fraction = coverage.get("fraction") if isinstance(coverage, dict) else None
    if _number(fraction) and float(fraction) < 1.0:
        return {
            "status": "incomplete",
            "fraction": float(fraction),
            "message": "phase × SOC coverage is incomplete but is not an automatic convergence gate",
        }
    return {"status": "reported", "message": "coverage is evidence for final user review"}


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)
