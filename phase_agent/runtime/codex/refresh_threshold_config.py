"""Bind an explicitly approved threshold to an unplanned model refresh."""

import hashlib
import json
from pathlib import Path

from filelock import FileLock

from phase_agent.configuration.session.apply_config_revision import apply_config_revision
from phase_agent.configuration.session.begin_config_revision import begin_config_revision
from phase_agent.configuration.session.confirm_config_snapshot import confirm_config_snapshot
from phase_agent.persistence.result_recovery_commit import commit_result_recovery
from phase_agent.policies.workflow_policy import active_tasks


OPERATION = "user_approved_model_refresh_threshold"
CONFIG_PATH = "mlip.collapse_monitor.hull_refresh_threshold"


def migrate(control, *, expected_config, expected_model, value, explicit, dtype=None):
    if explicit is not True or type(value) not in (int, float) or value not in (1, 20, 30, 500, 1000):
        raise ValueError("invalid_or_unapproved_model_refresh_threshold")
    if dtype not in {None, "float32", "float64"}:
        raise ValueError("invalid_model_refresh_dtype")
    state_path = Path(control.state_path).resolve()
    kwargs = control.chat_handler.workflow_kwargs
    session_path = Path(kwargs["config_session_path"]).resolve()
    if session_path.parent != state_path.parent or session_path == state_path:
        raise ValueError("model_refresh_config_session_outside_state_directory")

    lifecycle_lock = state_path.parent / "langgraph_lifecycle.sqlite.lock"
    with control.chat_handler.lock, FileLock(str(lifecycle_lock), timeout=30):
        raw_state, raw_session = state_path.read_bytes(), session_path.read_bytes()
        state, session = json.loads(raw_state), json.loads(raw_session)
        refresh = state.get("model_refresh") or {}
        snapshot = session.get("confirmed_snapshot") or {}
        config = snapshot.get("config")
        if (
            not expected_model
            or state.get("active_model_version") != expected_model
            or (state.get("active_model") or {}).get("version") != expected_model
            or refresh.get("new_model_version") != expected_model
            or refresh.get("status") != "approval_required"
        ):
            raise ValueError("model_refresh_threshold_scope_changed")
        if (
            session.get("status") != "confirmed"
            or not expected_config
            or state.get("confirmed_config_version") != expected_config
            or snapshot.get("config_version") != expected_config
            or not isinstance(config, dict)
            or config != state.get("confirmed_config")
            or config != session.get("config")
        ):
            raise ValueError("model_refresh_threshold_config_binding_changed")
        if (
            refresh.get("plan")
            or refresh.get("task_ids")
            or refresh.get("input_authorization")
            or state.get("pending_execution_policies")
            or active_tasks(state)
        ):
            raise ValueError("model_refresh_threshold_has_frozen_or_active_work")
        if (config.get("mlip") or {}).get("framework", "").lower() != "mace":
            raise ValueError("model_refresh_threshold_requires_mace")

        receipt = {
            "from": expected_config,
            "model_version": expected_model,
            "feature_difference_threshold": float(value),
            "submitted": False,
        }
        draft = begin_config_revision(session, reason=OPERATION)
        patch = {CONFIG_PATH: float(value)}
        if dtype is not None:
            patch["mlip.relax_parameters.mace_default_dtype"] = dtype
            receipt["mace_default_dtype"] = dtype
        updated = apply_config_revision(draft, patch, author="user_via_codex")
        if updated["config"] == config:
            return {**receipt, "to": expected_config, "status": "already_bound"}
        confirmed = confirm_config_snapshot(updated, user_confirmed=True)
        if confirmed.get("status") != "confirmed":
            raise ValueError("model_refresh_threshold_configuration_not_valid")
        new = confirmed["confirmed_snapshot"]
        transition = {"from": expected_config, "to": new["config_version"]}
        evidence = {**receipt, **transition, "operation": OPERATION}
        desired = {
            **state,
            "confirmed_config": new["config"],
            "confirmed_config_version": new["config_version"],
            "config_migrations": [*(state.get("config_migrations") or []), evidence],
        }
        commit = commit_result_recovery(
            state_path,
            desired,
            {session_path: confirmed},
            expected_hashes={
                str(state_path): hashlib.sha256(raw_state).hexdigest(),
                str(session_path): hashlib.sha256(raw_session).hexdigest(),
            },
            evidence=evidence,
            config_transition=transition,
        )
        kwargs["config_session"] = confirmed
        control._codex_context_cache = None
        return {**evidence, "status": "bound", "backup": commit["backup"]}
