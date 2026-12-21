"""Serialize an explicit local quality review against current state and ledger."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from uuid import uuid4

from phase_agent.configuration.session.resolve_workspace_paths import workspace_root_from_state


def commit_quality_change(state_path, state, manager, transform, *, ledger_path, evidence):
    """No job execution; stale checkpoints fail closed after a data-changing review."""
    from filelock import FileLock
    from phase_agent.persistence.ledger.phase_data_manager import PhaseDataManager
    from phase_agent.tools.state.workflow_control import control_path
    from phase_agent.tools.step_runner.file_protocol import _write_json

    path, ledger = Path(state_path), Path(ledger_path)
    control = control_path(path)
    with (
        FileLock(str(control) + ".lock", timeout=10),
        FileLock(str(ledger.resolve()) + ".lock", timeout=30),
    ):
        raw, ledger_raw = path.read_bytes(), ledger.read_bytes()
        saved = json.loads(raw)
        if saved.get("workflow_control_revision") != state.get(
            "workflow_control_revision"
        ) or saved.get("active_model_version") != state.get("active_model_version"):
            raise ValueError("项目状态已更新，请重新审查")
        fresh = PhaseDataManager.load(ledger)
        control_before = json.loads(control.read_bytes()) if control.exists() else None
        result = transform(saved, fresh)
        updated = result["state"]
        if (
            sha256(path.read_bytes()).digest() != sha256(raw).digest()
            or sha256(ledger.read_bytes()).digest() != sha256(ledger_raw).digest()
        ):
            raise ValueError("审查期间项目已变化，本次不覆盖")
        revision = uuid4().hex
        record = {
            **{
                key: control_before[key]
                for key in ("path_relocation_revision", "path_relocations")
                if control_before and key in control_before
            },
            "schema_version": 1,
            "state_path": str(path.resolve()),
            "revision": revision,
            "previous_revision": saved.get("workflow_control_revision"),
            "binding": {
                k: saved.get(k) for k in ("confirmed_config_version", "active_model_version")
            },
            "patch": (control_before or {}).get("patch", {}),
            "restore_allowed": False,
            "evidence": deepcopy(evidence),
        }
        updated["workflow_control_revision"] = revision
        try:
            _write_json(control, record)
            fresh.save(ledger, _lock_held=True)
            _write_json(path, updated)
        except Exception:
            _write_json(path, saved)
            _write_json(ledger, json.loads(ledger_raw))
            if control_before is None:
                control.unlink(missing_ok=True)
            else:
                _write_json(control, control_before)
            raise
        manager.data = fresh.data
        manager._ledger_path = fresh._ledger_path
        manager._ledger_identity = fresh._ledger_identity
        manager._ledger_data_digest = fresh._ledger_data_digest
    return result


def commit_human_quality_review(
    state_path, state, manager, *, review_ids, decision, user_message, ledger_path, directory=None,
    expected_hull=None, expected_targets=None,
):
    from phase_agent.analysis.phase.phase_quality_actions import apply_quality_review
    from phase_agent.analysis.phase.phase_quality_reports import get_phase_quality_report

    if not str(user_message).strip() or decision not in {"retain", "remove", "restore"}:
        raise ValueError("需要明确人工审查决定")
    root = workspace_root_from_state(state_path) / "history_backups" / "phase_quality"

    def transform(saved, fresh):
        if decision == "restore":
            return apply_quality_review(
                saved,
                fresh,
                None,
                review_ids=review_ids,
                decision=decision,
                reason=user_message,
                backup_root=root,
                directory=directory,
                human_requested=True,
            )
        # Compare the numbered evidence presented this turn with the current saved view.
        presented, current = get_phase_quality_report(state), get_phase_quality_report(saved)
        if presented["input_fingerprint"] != current["input_fingerprint"]:
            raise ValueError("相图或结构已变化，请使用最新编号")
        if expected_targets is not None:
            actual_targets = {
                row["review_id"]: {
                    "geometry_key": row["geometry_key"],
                    "record_ids": sorted(row["record_ids"]),
                }
                for row in current["structures"]
                if row["review_id"] in review_ids
            }
            if current["hull_version"] != expected_hull or actual_targets != expected_targets:
                raise ValueError("排除范围与当前相图的几何或记录不一致")
        return apply_quality_review(
            saved,
            fresh,
            current,
            review_ids=review_ids,
            decision=decision,
            reason=user_message,
            backup_root=root,
            directory=directory,
            human_requested=True,
        )

    return commit_quality_change(
        state_path,
        state,
        manager,
        transform,
        ledger_path=ledger_path,
        evidence={
            "operation": "phase_quality_human_review",
            "decision": decision,
            "review_ids": review_ids,
            "user_message": user_message,
        },
    )
