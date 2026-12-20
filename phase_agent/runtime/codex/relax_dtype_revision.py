"""Correct MACE precision for one already approved, unsubmitted Relax handoff."""

from collections import Counter
from pathlib import Path

from filelock import FileLock

from phase_agent.agents.simulation.program_checks import is_bound_branch_relax
from phase_agent.configuration.runtime.build_effective_run_config import build_effective_run_config
from phase_agent.persistence.state.read_versions import read_identity
from phase_agent.tools.local.prepare_relax_upload_batches import prepare_relax_upload_batches
from phase_agent.tools.remote.integrity import file_checksum
from phase_agent.tools.remote.submission_layout import write_submission_index
from phase_agent.tools.state.execution_receipts import execution_events
from phase_agent.tools.step_runner.file_protocol import read_json
from phase_agent.tools.workflows.lifecycle_support import _save_runner_state


def revise_prepared_branch_relax_dtype(control, *, decision_id, archive_sha256):
    path = control.state_path
    handler = control.chat_handler
    with handler.lock, FileLock(str(path.parent / "langgraph_lifecycle.sqlite") + ".lock", timeout=10):
        identity = read_identity(path, strong=True)
        state = read_json(path, {}) or {}
        events = execution_events(path, decision_id)
        action, tasks, batches = _validated_source(state, events, decision_id, archive_sha256)
        dependencies = handler.workflow_kwargs
        version = state["confirmed_config_version"]
        config = build_effective_run_config(
            {"status": "confirmed", "confirmed_snapshot": {
                "config_version": version, "config": state["confirmed_config"],
            }},
            dependencies.get("run_config"),
        )
        task_ids = {task["task_id"] for task in tasks}
        for task in tasks:
            task.update(status="cancelled", input_supersession="active_mace_dtype")
            reservation = state["budget_reservations"][task["task_key"]]
            reservation.update(
                status="released",
                released_cost=reservation["reserved_cost"],
                release_reason="unsubmitted_relax_input_precision_corrected",
            )
        state["pending_tasks"] = [
            task for task in state.get("pending_tasks", []) if task.get("task_id") not in task_ids
        ]
        for batch in batches:
            batch["status"] = "superseded_inputs"
        result = prepare_relax_upload_batches(action=action, context={
            **dependencies,
            "effective_config": config,
            "event_state": state,
            "config_version": version,
            "approval_record_id": decision_id,
        })
        updated = result.get("state") or {}
        new_ids = {tid for batch in result.get("batches", []) for tid in batch["task_ids"]}
        replacement = [t for t in updated.get("tasks", []) if t.get("task_id") in new_ids]
        dtype = state["active_model"]["mace_default_dtype"]
        if (
            result.get("status") != "prepared"
            or len(replacement) != len(tasks)
            or {t["structure_id"] for t in replacement} != {t["structure_id"] for t in tasks}
            or any(t["parameters"].get("mace_default_dtype") != dtype for t in replacement)
        ):
            raise ValueError("relax_dtype_revision_preparation_failed:" + str(result.get("reason")))
        updated.setdefault("handoff_repack_history", []).append({
            "decision_id": decision_id,
            "reason": "unsubmitted_relax_input_precision_corrected",
            "old_archive_sha256": archive_sha256,
            "old_task_ids": sorted(task_ids),
            "new_task_ids": sorted(new_ids),
            "mace_default_dtype": dtype,
        })
        _save_runner_state(updated, path, expected_identity=identity)
        control._codex_context_cache = None
        write_submission_index(config["upload_batches_directory"], updated)
        return {key: value for key, value in result.items() if key != "state"}


def _validated_source(state, events, decision_id, archive_sha256):
    claimed = [row["payload"] for row in events if row["event"] == "claimed"]
    returned = [row["payload"] for row in events if row["event"] == "tool_returned"]
    if len(claimed) != 1 or len(returned) != 1 or not any(
        row["event"] == "business_saved" for row in events
    ):
        raise ValueError("relax_dtype_revision_missing_receipt")
    action = claimed[0]["action"]
    refs = returned[0]["evidence"].get("returned_task_refs") or []
    ids = {row["task_id"] for row in refs}
    model = state.get("active_model") or {}
    program = action.get("_simulation_program") or {}
    if (
        not is_bound_branch_relax(action)
        or (action.get("_decision_team") or {}).get("backend") != "codex_native"
        or claimed[0]["identity"] != returned[0]["identity"]
        or claimed[0]["identity"].get("invocation_id") != decision_id
        or returned[0]["outcome"] != "completed"
        or returned[0]["evidence"].get("result_status") != "prepared"
        or not ids or len(ids) != len(refs)
        or model.get("framework") != "mace"
        or not model.get("mace_default_dtype")
        or model.get("version") != state.get("active_model_version")
        or program.get("model_version") != model.get("version")
        or program.get("config_version") != state.get("confirmed_config_version")
        or state.get("pending_execution_policies")
    ):
        raise ValueError("relax_dtype_revision_binding_invalid")
    tasks = [t for t in state.get("tasks", []) if t.get("parent_decision_id") == decision_id]
    if (
        {t["task_id"] for t in tasks} != ids
        or {t["branch_id"] for t in tasks} != set(action["target_ids"])
        or any(
            t.get("status") != "pending"
            or t.get("stage") != "relax_and_feature"
            or t.get("model_version") != model["version"]
            or t.get("job_id") or t.get("remote_job_id")
            or not t.get("input_path") or not t.get("result_path")
            or Path(t["result_path"]).is_file()
            or Path(t["result_path"]).with_name("task.finished.json").is_file()
            or (t.get("parameters") or {}).get("mace_default_dtype") == model["mace_default_dtype"]
            or (state.get("budget_reservations", {}).get(t["task_key"]) or {}).get("status") != "reserved"
            for t in tasks
        )
    ):
        raise ValueError("relax_dtype_revision_task_scope_changed")
    batches = [b for b in state.get("slurm_batches", []) if ids.intersection(b["task_ids"])]
    counts = Counter(tid for b in batches for tid in b["task_ids"])
    handoffs = [b.get("handoff") or {} for b in batches]
    archives = {h.get("upload_archive") for h in handoffs}
    if (
        counts != Counter(ids)
        or any(b.get("status") != "prepared" or b.get("job_id") or b.get("remote_job_id") for b in batches)
        or len(archives) != 1 or None in archives
        or any(not h.get("return_directory") or any(Path(h["return_directory"]).iterdir())
               for h in handoffs if Path(h.get("return_directory") or ".").exists())
    ):
        raise ValueError("relax_dtype_revision_handoff_scope_changed")
    archive = Path(next(iter(archives)))
    if file_checksum(archive).removeprefix("sha256:") != archive_sha256:
        raise ValueError("relax_dtype_revision_archive_mismatch")
    return action, tasks, batches
