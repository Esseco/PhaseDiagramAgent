"""Shared facts for training, reviewing a returned candidate and resuming a draft."""


def _pending(state, job):
    handoff = job.get("training_handoff") or {}
    version = handoff.get("candidate_model_version")
    candidate = (state.get("candidate_models") or {}).get(version) or {}
    return (
        job.get("status") == "results_received"
        and not job.get("activated")
        and job.get("original_model_version") == state.get("active_model_version")
        and handoff.get("stage") not in {"candidate_rejected", "validation_rejected"}
        and candidate.get("status") != "user_rejected"
    )


def training_pending_validation(state):
    return any(_pending(state, job) for job in (state.get("remote_finetune_jobs") or {}).values())


def candidate_jobs(state, version):
    return [
        job
        for job in (state.get("remote_finetune_jobs") or {}).values()
        if version and (job.get("training_handoff") or {}).get("candidate_model_version") == version
    ]


def candidate_review_error(state, parameters, *, verify_artifacts=False):
    """Only a review bound to the returned candidate may pass the training barrier."""
    version = parameters.get("candidate_model_version")
    if not isinstance(version, str) or not version:
        return "candidate_model_unknown"
    candidate = (state.get("candidate_models") or {}).get(version)
    if not candidate:
        return "candidate_model_unknown"
    if candidate.get("status") != "validated_candidate":
        return "candidate_not_awaiting_review"
    if (
        (candidate.get("model") or {}).get("version") != version
        or candidate.get("old_model_version") != state.get("active_model_version")
        or version == state.get("active_model_version")
    ):
        return "candidate_model_version_changed"
    jobs = candidate_jobs(state, version)
    if jobs or training_pending_validation(state):
        if len(jobs) != 1 or not _pending(state, jobs[0]):
            return "candidate_training_source_mismatch"
        if jobs[0]["training_handoff"].get("stage") != "awaiting_activation_approval":
            return "candidate_not_awaiting_review"
    if parameters.get("action") == "ACTIVATE_CANDIDATE_MODEL":
        from phase_agent.persistence.models.activate_validated_model import model_activation_error

        if error := model_activation_error(
            state, candidate["model"], candidate.get("validation") or {}
        ):
            return error
        if source := candidate.get("external_source"):
            batch = (state.get("relax_mc_batches") or {}).get(source.get("bundle_id")) or {}
            receipt = batch.get("external_execution") or {}
            if receipt.get("candidate") != version or any(
                not source.get(k) or source[k] != receipt.get(k)
                for k in ("bundle_id", "archive_sha256", "checks_sha256")
            ):
                return "candidate_training_source_mismatch"
        if verify_artifacts and jobs:
            from phase_agent.tools.local.training_handoff import review_artifacts_match

            if not review_artifacts_match(jobs[0]):
                return "training_review_artifacts_changed"
    return None


def model_update_error(action, state, *, verify_artifacts=False):
    if (action.get("tool") or action.get("action_type")) != "update_mlip":
        return None
    parameters = action.get("parameters") or {}
    if parameters.get("action") in ("ACTIVATE_CANDIDATE_MODEL", "REJECT_CANDIDATE_MODEL"):
        return candidate_review_error(state, parameters, verify_artifacts=verify_artifacts)
    if parameters.get("action", "RETRAIN_MLIP") != "RETRAIN_MLIP":
        return "unknown_model_update_action"
    if training_pending_validation(state):
        return "training_already_received_review_required"
    return None
