"""Transfer one approved, never-submitted standalone Relax delivery to Relax-MC."""

from collections import Counter
from pathlib import Path

from filelock import FileLock

from phase_agent.agents.simulation.program_checks import is_bound_branch_relax
from phase_agent.configuration.runtime.build_effective_run_config import build_effective_run_config
from phase_agent.persistence.state.read_versions import read_identity
from phase_agent.tools.relax_mc_batch.plan import attach_preview, relax_tasks
from phase_agent.tools.relax_mc_batch.prepare import prepare_batch
from phase_agent.tools.remote.integrity import file_checksum
from phase_agent.tools.remote.submission_layout import write_submission_index
from phase_agent.tools.state.execution_receipts import execution_events
from phase_agent.tools.step_runner.file_protocol import read_json
from phase_agent.tools.workflows.lifecycle_support import _save_runner_state


def restore_unsubmitted_relax_mc(
    control, *, decision_id, archive_sha256, preview_only=True, expected_plan_checksum=None
):
    path = control.state_path
    handler = control.chat_handler
    with handler.lock, FileLock(str(path.parent / "langgraph_lifecycle.sqlite") + ".lock", timeout=10):
        identity = read_identity(path, strong=True)
        state = read_json(path, {}) or {}
        original, tasks, adoption = _source(state, execution_events(path, decision_id),
                                            decision_id, archive_sha256)
        config_version = state["confirmed_config_version"]
        dependencies = handler.workflow_kwargs
        config = build_effective_run_config(
            {"status": "confirmed", "confirmed_snapshot": {
                "config_version": config_version, "config": state["confirmed_config"],
            }},
            dependencies.get("run_config"),
        )
        config["mlip"] = {
            **config.get("mlip", {}), **state["active_model"],
            "relax_parameters": tasks[0]["parameters"],
        }
        context = {**dependencies, "config_version": config_version, "effective_config": config,
                   "event_state": state, "adopted_relax": adoption}
        action = attach_preview(
            {"tool": "prepare_local_batch_files", "operation": "prepare_relax_mc_batch",
             "target_ids": original["target_ids"],
             "parameters": {"mode": "relax_mc_inputs", "bundle_post_mc_dft": False}},
            state, context, config,
        )
        plan = action["parameters"]["relax_mc_preview"]
        if {t["task_key"]: t["task_id"] for t in relax_tasks(plan, config)} != {
            t["task_key"]: t["task_id"] for t in tasks
        }:
            raise ValueError("relax_mc_adoption_task_key_changed")
        if preview_only:
            return {"status": "preview", "submitted": False, "bundle_id": plan["bundle_id"],
                    "plan_checksum": plan["checksum"], "workload": plan["workload"],
                    "branches": len(plan["branch_ids"]), "mc_policy": plan["mc_policy"],
                    "source_batch_ids": adoption["batch_ids"]}
        if plan["checksum"] != expected_plan_checksum:
            raise ValueError("relax_mc_adoption_plan_changed")
        result = prepare_batch(action=action, context=context)
        if result.get("status") != "prepared":
            raise ValueError("relax_mc_adoption_failed:" + str(result.get("reason")))
        updated = result["state"]
        _save_runner_state(updated, path, expected_identity=identity)
        control._codex_context_cache = None
        write_submission_index(config["upload_batches_directory"], updated)
        return {key: value for key, value in result.items() if key != "state"}


def _source(state, events, decision_id, archive_sha256):
    claims = [e["payload"] for e in events if e["event"] == "claimed"]
    if (len(claims) != 1 or claims[0]["identity"].get("invocation_id") != decision_id
            or not any(e["event"] == "business_saved" for e in events)):
        raise ValueError("relax_mc_adoption_requires_approved_source")
    original = claims[0]["action"]
    model = state.get("active_model") or {}
    program = original.get("_simulation_program") or {}
    if (not is_bound_branch_relax(original)
            or (original.get("_decision_team") or {}).get("backend") != "codex_native"
            or state.get("active_model_version") != program.get("model_version")
            or state.get("confirmed_config_version") != program.get("config_version")
            or model.get("version") != program.get("model_version")
            or model.get("framework") != "mace"
            or not model.get("mace_head") or not model.get("mace_default_dtype")
            or state.get("pending_execution_policies")):
        raise ValueError("relax_mc_adoption_source_binding_changed")
    revisions = [r for r in state.get("handoff_repack_history") or []
                 if r.get("decision_id") == decision_id
                 and r.get("reason") == "unsubmitted_relax_input_precision_corrected"]
    if len(revisions) != 1:
        raise ValueError("relax_mc_adoption_requires_current_relax_delivery")
    ids = set(revisions[0]["new_task_ids"])
    tasks = [t for t in state.get("tasks") or [] if t.get("task_id") in ids]
    pending_ids = [t["task_id"] for t in state.get("pending_tasks") or [] if t["task_id"] in ids]
    batches = [b for b in state.get("slurm_batches") or [] if ids.intersection(b["task_ids"])]
    if (not ids or len(tasks) != len(ids) or Counter(pending_ids) != Counter(ids)
            or len({t["structure_id"] for t in tasks}) != len(ids)
            or {t["branch_id"] for t in tasks} != set(original["target_ids"])
            or any(t.get("stage") != "relax_and_feature" or t.get("status") != "pending"
                   or t.get("parent_decision_id") != decision_id or t.get("relax_mc_bundle_id")
                   or t.get("job_id") or t.get("remote_job_id")
                   or t.get("model_version") != model["version"]
                   or t.get("config_version") != program["config_version"]
                   or t["parameters"] != tasks[0]["parameters"]
                   or not t.get("result_path") or Path(t["result_path"]).exists()
                   or Path(t["result_path"]).with_name("task.finished.json").exists()
                   for t in tasks)):
        raise ValueError("relax_mc_adoption_tasks_not_ready")
    params = tasks[0]["parameters"]
    if (params.get("mace_head") != model["mace_head"]
            or params.get("mace_default_dtype") != model["mace_default_dtype"]
            or any((state["budget_reservations"].get(t["task_key"]) or {}).get("status")
                   != "reserved" for t in tasks)):
        raise ValueError("relax_mc_adoption_precision_or_reservation_changed")
    handoffs = [b.get("handoff") or {} for b in batches]
    archives = {row.get("upload_archive") for row in handoffs}
    if (Counter(tid for b in batches for tid in b["task_ids"]) != Counter(ids)
            or any(b.get("status") != "prepared" or b.get("job_id") or b.get("remote_job_id")
                   for b in batches)
            or len(archives) != 1 or None in archives
            or any(not row.get("return_directory") or
                   (Path(row["return_directory"]).exists() and any(Path(row["return_directory"]).iterdir()))
                   for row in handoffs)):
        raise ValueError("relax_mc_adoption_delivery_not_unsubmitted")
    archive = Path(next(iter(archives)))
    if file_checksum(archive) != archive_sha256:
        raise ValueError("relax_mc_adoption_archive_changed")
    return original, tasks, {"decision_id": decision_id, "source_archive_sha256": archive_sha256,
                             "batch_ids": sorted(b["batch_id"] for b in batches),
                             "task_ids_by_structure": {t["structure_id"]: t["task_id"] for t in tasks}}
