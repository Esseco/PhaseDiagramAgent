"""Effective first-search Relax assessment, preserving signed worker evidence."""

from copy import deepcopy
from math import isfinite


def initial_relax_view(task, result):
    """Only relax the feature gate for a verified initial MACE Relax task."""
    output = result.get("outputs") or {}
    monitor = output.get("extrapolation_monitor") or {}
    observation = output.get("relaxation_observation") or {}
    failures = monitor.get("failures") or []
    score = monitor.get("final_feature_difference")
    if (
        task.get("initial_feature_warning") is not True
        or not task.get("relax_mc_bundle_id")
        or task.get("stage") != "relax_and_feature"
        or (task.get("parameters") or {}).get("model_refresh_operation")
        or result.get("stage") != "relax_and_feature"
        or result.get("status") != "completed"
        or result.get("converged") is not True
        or output.get("optimizer_converged") is not True
        or output.get("mlip_name") != "MACE"
        or observation.get("monitor_complete") is not True
        or monitor.get("extrapolation_failure") is not True
        or not isinstance(score, (float, int))
        or not isfinite(score)
        or not failures
        or any(event.get("metric") != "mace_element_mean_l1_l2" for event in failures)
        or result.get("extrapolation_review")
    ):
        return result
    rejected = result.get("result_disposition") == "excluded_extrapolation_failure"
    if rejected:
        if result.get("checks_passed") is not False or result.get("relaxation_quality") != {
            "status": "rejected",
            "reason": "extrapolation_failure",
        }:
            return result
    elif (
        result.get("checks_passed") is False
        or result.get("result_disposition")
        or result.get("relaxation_quality")
    ):
        return result
    view = deepcopy(result)
    if rejected:
        for key in ("checks_passed", "result_disposition", "relaxation_quality"):
            view.pop(key)
    evidence = view["outputs"]["extrapolation_monitor"]
    evidence.update(
        feature_warning=True, extrapolation_failure=False, policy="initial_relax_warning"
    )
    view["outputs"]["relaxation_observation"].update(
        feature_warning=True, extrapolation_failure=False
    )
    return view
