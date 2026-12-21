"""Activate only a passed model and trigger version-scoped refresh markers."""

from copy import deepcopy

from phase_agent.persistence.models.mark_model_dependent_results_stale import (
    mark_model_dependent_results_stale,
)


def model_activation_error(state, new_model, validation):
    """Use the same non-mutating checks before approval and at activation."""
    from phase_agent.policies.workflow_policy import active_tasks

    if validation.get("status") != "completed" or validation.get("passed") is not True:
        return "new_model_not_validated"
    if active_tasks(state):
        return "model_switch_waits_for_inflight_tasks"
    evidence_status = validation.get("evidence_status")
    if (
        evidence_status == "independently_validated"
        and validation.get("independent_test_completed") is not True
    ):
        return "independent_evidence_inconsistent"
    if evidence_status == "research_candidate" and (
        validation.get("independent_test_completed") is not False
        or validation.get("evaluation_type")
        not in {
            "grouped_cross_validation_review",
            "training_artifact_integrity",
            "heldout_test_review",
        }
        or (
            validation.get("evaluation_type") == "heldout_test_review"
            and validation.get("heldout_test_completed") is not True
        )
    ):
        return "research_evidence_inconsistent"
    if evidence_status not in {None, "research_candidate", "independently_validated"}:
        return "candidate_evidence_not_eligible"
    if not new_model.get("version"):
        return "new_model_version_missing"
    return None


def activate_validated_model(
    state: dict, new_model: dict, validation: dict, *, approval_reason=None, copy_state: bool = True
) -> dict:
    if error := model_activation_error(state, new_model, validation):
        return {"status": "rejected", "state": state, "reason": error}
    old = state.get("active_model_version")
    new = new_model["version"]
    if not isinstance(approval_reason, str) or not approval_reason.strip():
        return {
            "status": "awaiting_user_approval",
            "state": state,
            "reason": "explicit_activation_approval_reason_required",
        }
    refreshed = mark_model_dependent_results_stale(
        state, old_model_version=old, new_model_version=new, copy_state=copy_state
    )
    updated = refreshed["state"]
    if not copy_state:
        # Own just the branches written below. Task and structure history can be large.
        for key in ("upload_layout", "extrapolation_recovery_cycle"):
            if key in updated:
                updated[key] = deepcopy(updated[key])
        for key in ("model_registry", "candidate_models", "mlip_feedback_baselines"):
            if key in updated:
                updated[key] = dict(updated[key])
        for key in ("model_activation_history", "model_update_epochs"):
            if key in updated:
                updated[key] = list(updated[key])
    from phase_agent.persistence.models.require_structure_refresh import (
        require_structure_refresh,
    )

    require_structure_refresh(updated, old, new)
    registry = updated.setdefault("model_registry", {})
    if old and old not in registry:
        registry[old] = {
            "model": deepcopy(state.get("active_model") or {"version": old}),
            "status": "historical_active",
        }
    registry[new] = {
        "model": deepcopy(new_model),
        "status": "active",
        "validation": deepcopy(validation),
        "approval_reason": approval_reason.strip(),
    }
    if old and old != new and old in registry:
        registry[old] = dict(registry[old], status="historical_active")
    candidate = (updated.get("candidate_models") or {}).get(new)
    if candidate is not None:
        updated["candidate_models"][new] = dict(candidate, status="activated")
    updated["active_model"] = deepcopy(new_model)
    updated.setdefault("model_activation_history", []).append(
        {
            "old_model_version": old,
            "new_model_version": new,
            "dft_data_version": new_model.get("dataset_version"),
            "validation_data_version": validation.get("validation_data_version"),
            "validation_summary": deepcopy(validation),
            "approval_reason": approval_reason.strip(),
        }
    )
    return {
        "status": "activated",
        "state": updated,
        "marked": refreshed["marked"],
        "validation_data_version": validation.get("validation_data_version"),
    }
