"""Compose the existing train, validate, activate, and reevaluate interfaces."""

from copy import deepcopy

from phase_agent.persistence.models.activate_validated_model import activate_validated_model
from phase_agent.science.training.update_mlip import update_mlip
from phase_agent.science.training.validate_mlip import validate_mlip
from phase_agent.tools.state.training_pending_validation import candidate_jobs, model_update_error


def complete_candidate_activation(current, stored, *, approval_reason):
    """Apply the canonical activation side effects to an owned state.

    Both explicit user activation and an explicitly approved training
    transition use this helper, so model refresh markers and epoch provenance
    cannot diverge between the two paths.
    """

    if (
        stored.get("status") != "validated_candidate"
        or stored.get("old_model_version") != current.get("active_model_version")
        or stored["model"]["version"] == current.get("active_model_version")
    ):
        return {
            "status": "activation_rejected",
            "state": current,
            "reason": "candidate_not_awaiting_review",
        }
    activation = activate_validated_model(
        current,
        stored["model"],
        stored["validation"],
        approval_reason=approval_reason,
        copy_state=False,
    )
    if activation["status"] != "activated":
        return activation
    activated_state = activation["state"]
    version = stored["model"]["version"]
    if activated_state.get("remote_finetune_jobs"):
        jobs = dict(activated_state["remote_finetune_jobs"])
        for key, job in jobs.items():
            handoff = job.get("training_handoff") or {}
            if handoff.get("candidate_model_version") == version:
                jobs[key] = dict(
                    job, activated=True, training_handoff=dict(handoff, stage="activated")
                )
        activated_state["remote_finetune_jobs"] = jobs
    activated_state["last_trained_dataset_version"] = stored.get("dft_data_version")
    activated_state["new_dft_records"] = []
    _append_model_epoch(
        activated_state,
        stored["model"],
        stored["validation"],
        stored.get("old_model_version"),
    )
    activation["reevaluation"] = {"status": "awaiting_refresh_approval"}
    return activation


def create_model_update_handler(
    *,
    trainer=None,
    validation_evaluator=None,
    reevaluation_predictor=None,
    historical_data_provider=None,
    validation_data_provider=None,
    candidate_provider=None,
):
    """Create the model-update adapter used by approved graph tools.

    External ML frameworks remain adapters. A candidate model is activated only
    after independent validation passes.
    """

    def handler(*, trigger, state, manager, config):
        # The approved activation path owns the freshly loaded state and only
        # changes model-dependent collections.  Training and rejection keep the
        # defensive deep copy used by older callers.
        current = state if trigger.get("action") == "ACTIVATE_CANDIDATE_MODEL" else deepcopy(state)
        decision = trigger.get("action")
        if error := model_update_error(
            {"tool": "update_mlip", "parameters": trigger}, current, verify_artifacts=True
        ):
            return {
                "status": {
                    "ACTIVATE_CANDIDATE_MODEL": "activation_rejected",
                    "REJECT_CANDIDATE_MODEL": "rejection_rejected",
                }.get(decision, "rejected")
                if isinstance(decision, str)
                else "rejected",
                "reason": error,
                "state": current,
            }
        if decision in ("ACTIVATE_CANDIDATE_MODEL", "REJECT_CANDIDATE_MODEL"):
            version = trigger.get("candidate_model_version")
            stored = current["candidate_models"][version]
        if decision == "REJECT_CANDIDATE_MODEL":
            reason = str(trigger.get("user_rejection_reason") or "").strip()
            if not reason:
                return {"status": "awaiting_rejection_reason", "state": current}
            stored["status"] = "user_rejected"
            stored["user_rejection_reason"] = reason
            for job in candidate_jobs(current, version):
                job["training_handoff"].update(stage="candidate_rejected", reason=reason)
            current.setdefault("model_candidate_review_history", []).append(
                {
                    "candidate_model_version": version,
                    "decision": "rejected",
                    "reason": reason,
                    "old_model_version": stored.get("old_model_version"),
                    "dft_data_version": stored.get("dft_data_version"),
                    "validation_data_version": stored.get("validation_data_version"),
                }
            )
            return {
                "status": "candidate_rejected_by_user",
                "state": current,
                "validation": deepcopy(stored.get("validation")),
            }
        if decision == "ACTIVATE_CANDIDATE_MODEL":
            activation = complete_candidate_activation(
                current,
                stored,
                approval_reason=trigger.get("user_approval_reason"),
            )
            return {
                "status": activation["status"],
                "activation": {k: v for k, v in activation.items() if k != "state"},
                "state": activation["state"],
                "validation": stored["validation"],
            }
        from phase_agent.policies.workflow_policy import active_tasks

        if active_tasks(current):
            return {
                "status": "tasks_awaiting_results",
                "state": current,
                "reason": "model_training_waits_for_inflight_tasks",
            }
        contract = "stable_feedback_cycles" in (config.get("convergence") or {})
        iteration = int(current.get("iteration", 0))
        dataset_version = f"dft-data-{iteration:06d}"
        candidate_version = f"mlip-candidate-{iteration:06d}"
        from phase_agent.analysis.convergence.training_provenance import (
            model_with_training_provenance,
        )

        old_model = model_with_training_provenance(
            current, current.get("active_model") or config.get("mlip") or {}
        )
        from phase_agent.science.training.cumulative_training_records import (
            cumulative_training_records,
            reserved_holdouts,
            reserved_record,
        )

        holdouts = reserved_holdouts(current)
        if callable(historical_data_provider):
            provided = _provide(
                historical_data_provider, state=current, manager=manager, config=config
            )
            historical = [r for r in provided or [] if not reserved_record(r, holdouts)]
        else:
            historical = cumulative_training_records(current)
        finetune_config = deepcopy(config.get("mlip_finetune") or {})
        training_parameters = finetune_config.setdefault("training", {})
        if not training_parameters.get("foundation_model"):
            training_parameters["foundation_model"] = old_model.get("model_path")
        finetune_config["main_model_index"] = 0
        from phase_agent.evidence.dft_extrapolation import failed_dft_task_ids

        excluded_tasks = failed_dft_task_ids(current)
        historical = [
            record for record in historical if record.get("task_id") not in excluded_tasks
        ]
        eligible_new = [
            record
            for record in (current.get("new_dft_records") or [])
            if record.get("task_id") not in excluded_tasks and not reserved_record(record, holdouts)
        ]
        training = update_mlip(
            eligible_new,
            historical_data=historical,
            trainer=trainer,
            base_model=old_model,
            training_config=finetune_config,
            dataset_version=dataset_version,
            candidate_model_version=candidate_version,
        )
        result = {
            "status": training["status"],
            "trigger": deepcopy(trigger),
            "training": training,
            "validation": None,
            "activation": None,
            "reevaluation": None,
            "state": current,
        }
        if training["status"] != "trained_candidate":
            return result
        candidate_model = deepcopy(training["candidate_model"] or {})
        candidate_model.setdefault("version", candidate_version)
        candidate_model["dataset_version"] = dataset_version
        from phase_agent.analysis.convergence.independent_evidence import training_snapshot

        candidate_model.update(training_snapshot(training["dataset"], old_model))
        candidate_model["main_model_index"] = 0
        if not candidate_model.get("model_paths"):
            members = candidate_model.get("members") or candidate_model.get("committee") or []
            paths = [
                item.get("model_path")
                for item in members
                if isinstance(item, dict) and item.get("model_path")
            ]
            if paths:
                candidate_model["model_paths"] = paths
        validation_data = (
            _provide(validation_data_provider, state=current, manager=manager, config=config) or []
        )
        validation = validate_mlip(
            old_model,
            candidate_model,
            validation_data,
            evaluator=validation_evaluator,
            criteria=deepcopy((config.get("mlip_finetune") or {}).get("validation") or {}),
            validation_data_version=f"validation-{dataset_version}",
        )
        if contract:
            from pathlib import Path

            paths = candidate_model.get("model_paths") or [candidate_model.get("model_path")]
            artifacts_valid = bool(paths) and all(
                isinstance(path, str) and Path(path).is_file() and Path(path).stat().st_size > 0
                for path in paths
            )
            validation = {
                "status": "completed" if artifacts_valid else "invalid_training_artifacts",
                "passed": artifacts_valid,
                "evaluation_type": "training_artifact_integrity",
                "evidence_status": "research_candidate",
                "independent_test_completed": False,
                "validation_data_version": "artifacts-" + dataset_version,
                "diagnostic_validation": validation,
                "limitations": ["Training completion is not independent delivery validation."],
            }
        result["validation"] = validation
        current.setdefault("candidate_models", {})[candidate_model["version"]] = {
            "model": deepcopy(candidate_model),
            "old_model": deepcopy(old_model),
            "old_model_version": old_model.get("version"),
            "validation": deepcopy(validation),
            "training_summary": deepcopy(training.get("metadata")),
            "dft_data_version": dataset_version,
            "validation_data_version": validation.get("validation_data_version"),
            "anomalies": deepcopy(
                validation.get("anomalies") or validation.get("missing_metrics") or []
            ),
            "status": "validated_candidate"
            if validation.get("passed")
            else "validation_blocked_candidate",
        }
        result["state"] = current
        if not validation.get("passed"):
            result["status"] = (
                "validation_rejected"
                if validation.get("status") == "completed"
                else validation.get("status", "failed")
            )
            return result
        if not contract and validation.get("benefit_status") == "no_distinguishable_benefit":
            result["status"] = "candidate_retained_no_clear_benefit"
            return result
        activation_settings = (config.get("mlip_finetune") or {}).get("activation") or {}
        if contract or activation_settings.get("requires_separate_approval"):
            result["status"] = "awaiting_activation_approval"
            return result
        activation = complete_candidate_activation(
            current,
            current["candidate_models"][candidate_model["version"]],
            approval_reason=trigger.get("user_approval_reason"),
        )
        result["activation"] = {k: v for k, v in activation.items() if k != "state"}
        if activation.get("status") != "activated":
            result["status"] = "activation_rejected"
            return result
        result.update(
            status="activated", reevaluation=activation["reevaluation"], state=activation["state"]
        )
        return result

    return handler


def _provide(provider, **context):
    return provider(**context) if callable(provider) else None


def _append_model_epoch(state, model, validation, previous_version):
    version = model.get("version")
    rows = state.setdefault("model_update_epochs", [])
    if any(row.get("model_version") == version for row in rows):
        return
    rows.append(
        {
            "epoch": len(rows) + 1,
            "model_version": version,
            "previous_model_version": previous_version,
            "training_data_version": model.get("dataset_version"),
            "validation_data_version": validation.get("validation_data_version"),
            "energy_mae": (validation.get("new_metrics") or {}).get("energy_mae"),
            "hull_change": None,
            "ground_state_unchanged": None,
        }
    )
