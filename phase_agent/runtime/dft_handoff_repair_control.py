"""Project control boundary for an explicitly authorized, unsubmitted DFT handoff repair."""

from pathlib import Path
import re
from filelock import FileLock

from phase_agent.configuration.session.resolve_workspace_paths import workspace_root_from_state
from phase_agent.tools.step_runner.file_protocol import read_json, write_json_if_version
from phase_agent.persistence.state.read_versions import read_identity


def finalize_registered(control, plan_id, task_count):
    """Publish the missing package for one already-approved, wholly local DFT plan."""
    from phase_agent.tools.remote.submission_handoff import finalize_prepared_handoffs, handoff_root
    from phase_agent.tools.state.execution_receipts import recovery_report
    from phase_agent.tools.state.task_waiting import awaiting_task_result

    if not isinstance(plan_id, str) or not plan_id.strip():
        raise ValueError("dft_finalize_plan_id_required")
    if type(task_count) is not int or not 1 <= task_count <= 1000:
        raise ValueError("dft_finalize_invalid_task_count")
    path = Path(control.state_path).resolve()
    with (
        control.chat_handler.lock,
        FileLock(str(path.parent / "langgraph_lifecycle.sqlite") + ".lock", timeout=10),
    ):
        version = read_identity(path, strong=True)
        state = read_json(path, {}) or {}
        if state.get("pending_execution_policies") or recovery_report(path, state)["unsettled"]:
            raise ValueError("dft_finalize_pending_or_unsettled_action")
        record = next(
            (row for row in state.get("action_records", []) if row.get("record_id") == plan_id),
            {},
        )
        action = record.get("final_action") or {}
        approved_ids = action.get("target_ids") or []
        if (
            (record.get("human_feedback") or {}).get("decision") != "approve"
            or action.get("tool") != "select_dft_candidates"
            or not (action.get("parameters") or {}).get("prepare_inputs_after_approval")
            or len(set(approved_ids)) != task_count
        ):
            raise ValueError("dft_finalize_requires_approved_selection")
        tasks = [
            row for row in state.get("tasks", []) if row.get("parent_decision_id") == plan_id
        ]
        root = workspace_root_from_state(path)
        if (
            len(tasks) != task_count
            or {row.get("object_id") for row in tasks} != set(approved_ids)
            or len({row.get("task_id") for row in tasks}) != task_count
            or any(
                row.get("stage") not in {"dft_single_point", "dft_relax"}
                or row.get("status") != "pending"
                or not awaiting_task_result(row)
                or row.get("job_id")
                or not row.get("slurm_batch_id")
                or not row.get("input_path")
                or not Path(row["input_path"]).resolve().is_relative_to(root)
                for row in tasks
            )
        ):
            raise ValueError("dft_finalize_registered_task_scope_changed")
        task_ids = {row["task_id"] for row in tasks}
        batch_ids = {row["slurm_batch_id"] for row in tasks}
        batches = [
            row for row in state.get("slurm_batches", []) if row.get("batch_id") in batch_ids
        ]
        members = [task_id for row in batches for task_id in row.get("task_ids", [])]
        if (
            len(batches) != len(batch_ids)
            or len(members) != task_count
            or set(members) != task_ids
            or any(
                row.get("status") != "prepared"
                or row.get("job_id")
                or not row.get("upload_directory")
                or not Path(row["upload_directory"]).resolve().is_relative_to(root)
                or not row.get("script_path")
                or not Path(row["script_path"]).resolve().is_relative_to(root)
                for row in batches
            )
            or len(
                {
                    handoff_root(Path(row["upload_directory"]).parent.parent)
                    for row in batches
                }
            ) != 1
        ):
            raise ValueError("dft_finalize_registered_batch_scope_changed")
        scoped = {"tasks": tasks, "slurm_batches": [dict(row) for row in batches]}
        result = finalize_prepared_handoffs(scoped)
        if result.get("status") == "not_configured":
            return {k: v for k, v in result.items() if k != "state"}
        deliveries = result.get("handoffs") or []
        if len(deliveries) != 1 or set(deliveries[0].get("batch_ids", [])) != batch_ids:
            raise ValueError("dft_finalize_handoff_scope_changed")
        handoff = deliveries[0]
        if any(row.get("handoff") != handoff for row in batches):
            for row in batches:
                row["handoff"] = handoff
                row["upload_archive"] = handoff["upload_archive"]
            write_json_if_version(path, state, version)
            control._codex_context_cache = None
        return {"status": "prepared", "handoff": handoff, "task_count": task_count, "submitted": False}


def repair(control, record_id, source_sha256, task_count, partition_counts=None):
    if not isinstance(record_id, str) or not record_id.strip():
        raise ValueError("dft_repair_record_id_required")
    if not isinstance(source_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", source_sha256):
        raise ValueError("dft_repair_sha256_required")
    if type(task_count) is not int or not 1 <= task_count <= 1000:
        raise ValueError("dft_repair_invalid_task_count")
    from phase_agent.tools.state.execution_receipts import recovery_report
    from phase_agent.tools.remote.dft_handoff_repair import repair_dft_handoff

    path = Path(control.state_path).resolve()
    with (
        control.chat_handler.lock,
        FileLock(str(path.parent / "langgraph_lifecycle.sqlite") + ".lock", timeout=10),
    ):
        version = read_identity(path, strong=True)
        state = read_json(path, {}) or {}
        if state.get("pending_execution_policies") or recovery_report(path, state)["unsettled"]:
            raise ValueError("dft_repair_pending_or_unsettled_action")
        result = repair_dft_handoff(
            state,
            workspace_root_from_state(path),
            record_id,
            source_sha256,
            task_count,
            **({"partition_counts": partition_counts} if partition_counts is not None else {}),
        )
        if result["status"] == "prepared":
            state.setdefault("dft_handoff_repairs", []).append(
                {
                    "record_id": record_id,
                    "source_archive_sha256": source_sha256,
                    "task_count": task_count,
                    "partition_counts": partition_counts,
                    "handoff": result["handoff"],
                    "repair_profile": "one_mpi_rank_per_gpu",
                    "submitted": False,
                }
            )
            write_json_if_version(path, state, version)
            control._codex_context_cache = None
        elif read_identity(path, strong=True) != version:
            raise ValueError("stale_state_file_version; reload state before reporting")
        return result
