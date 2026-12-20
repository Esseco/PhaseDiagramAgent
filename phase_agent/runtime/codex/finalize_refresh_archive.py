"""Publish an archive after committed input preparation outlives a packaging error."""

from pathlib import Path

from filelock import FileLock

from phase_agent.configuration.session.resolve_workspace_paths import workspace_root_from_state
from phase_agent.persistence.state.read_versions import read_identity
from phase_agent.tools.remote.submission_handoff import handoff_root, prepare_batch_handoff
from phase_agent.tools.state.execution_receipts import recovery_report
from phase_agent.tools.step_runner.file_protocol import read_json, write_json_if_version


def finalize(control, *, expected_plan, task_count):
    if type(task_count) is not int or task_count < 1 or not expected_plan:
        raise ValueError("invalid_refresh_archive_scope")
    state_path = Path(control.state_path).resolve()
    root = workspace_root_from_state(state_path)
    with (
        control.chat_handler.lock,
        FileLock(str(state_path.parent / "langgraph_lifecycle.sqlite") + ".lock", timeout=30),
    ):
        version = read_identity(state_path, strong=True)
        state = read_json(state_path, {})
        refresh = state.get("model_refresh") or {}
        plan = refresh.get("plan") or {}
        ids = set(refresh.get("task_ids") or [])
        if (
            refresh.get("status") != "waiting_results"
            or plan.get("checksum") != expected_plan
            or plan.get("new_model_version") != state.get("active_model_version")
            or len(ids) != task_count
            or not refresh.get("approved_by")
            or state.get("pending_execution_policies")
            or recovery_report(state_path, state)["unsettled"]
        ):
            raise ValueError("refresh_archive_binding_invalid")
        tasks = [t for t in state.get("tasks") or [] if t.get("task_id") in ids]
        batches = [
            b for b in state.get("slurm_batches") or [] if ids.intersection(b.get("task_ids") or [])
        ]
        batch_tasks = [tid for b in batches for tid in b["task_ids"]]
        if (
            len(tasks) != task_count
            or len(batch_tasks) != task_count
            or set(batch_tasks) != ids
            or any(
                t.get("status") != "pending"
                or t.get("job_id")
                or t.get("remote_job_id")
                or t.get("model_refresh_id") != expected_plan
                or t.get("parent_decision_id") != refresh["approved_by"]
                or t.get("config_version") != state.get("confirmed_config_version")
                for t in tasks
            )
            or any(b.get("status") != "prepared" or b.get("job_id") for b in batches)
        ):
            raise ValueError("refresh_archive_tasks_not_bound_and_unsubmitted")
        directory = handoff_root(Path(batches[0]["upload_directory"]).parent.parent).resolve()
        if not directory.is_relative_to(root) or any(
            handoff_root(Path(b["upload_directory"]).parent.parent).resolve() != directory
            for b in batches
        ):
            raise ValueError("refresh_archive_directory_mismatch")
        for b in state["slurm_batches"]:
            upload = b.get("upload_directory")
            if (
                upload
                and b.get("status") == "prepared"
                and not b.get("job_id")
                and handoff_root(Path(upload).parent.parent).resolve() == directory
                and b not in batches
            ):
                raise ValueError("refresh_archive_has_unrelated_prepared_batch")
        handoff = prepare_batch_handoff(state, batches[0])
        if not handoff or set(handoff["batch_ids"]) != {b["batch_id"] for b in batches}:
            raise ValueError("refresh_archive_receipt_scope_mismatch")
        write_json_if_version(state_path, state, version)
        control._codex_context_cache = None
        return {
            "status": "prepared",
            "task_count": task_count,
            "submitted": False,
            "handoff": handoff,
        }
