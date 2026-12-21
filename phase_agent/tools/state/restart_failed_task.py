"""Create one budgeted retry task while preserving the failed attempt."""

from copy import deepcopy
import hashlib
from phase_agent.evidence.task_failure_facts import next_retry, retryable_tasks
from phase_agent.tools.budget.reserve_budget import reserve_owned_budget


def restart_failed_task(
    state, task_id, *, budget_limits, config_version, max_retries=1, _batch=None
):
    # The handler owns a single private copy and its eligibility index for the entire batch.
    current = state if _batch is not None else deepcopy(state)
    eligible = _batch if _batch is not None else retryable_tasks(current)
    original = eligible.get(task_id)
    if original is None:
        previous = next(
            (row for row in current.get("tasks") or [] if row.get("task_id") == task_id), None
        )
        if previous is None:
            return {"status": "rejected", "reason": "task_not_found", "state": current}
        if previous.get("dft_discarded"):
            return {"status": "rejected", "reason": "retry_limit", "state": current}
        _, key = next_retry(previous)
        if key and any(row.get("task_key") == key for row in current["tasks"]):
            return {"status": "already_prepared", "state": current}
        return {"status": "rejected", "reason": "task_not_retryable", "state": current}
    retry, key = next_retry(original)
    if not key:
        return {"status": "rejected", "reason": "task_not_retryable", "state": current}
    if retry > int(max_retries):
        return {"status": "rejected", "reason": "retry_limit", "state": current}
    cost = float(original.get("planned_relative_cost", original.get("budget", 0)) or 0)
    reservation = reserve_owned_budget(
        current,
        task_key=key,
        stage=original["stage"],
        amount=cost,
        limits=budget_limits,
        config_version=config_version,
        model_version=original.get("model_version"),
    )
    if reservation["status"] != "reserved":
        return {
            "status": "budget_exhausted",
            "reason": reservation.get("reasons"),
            "state": current,
        }
    current = reservation["state"]
    task = {
        key_name: deepcopy(value)
        for key_name, value in original.items()
        if key_name
        not in {
            "job_id",
            "batch_id",
            "slurm_batch_id",
            "slurm_array_index",
            "input_path",
            "task_checksum",
            "result_path",
            "outputs",
            "result",
            "error",
            "failure_reason",
            "calculation_result_path",
            "calculation_directory",
            "runtime_observation",
            "actual_gpu_core_hours",
            "actual_cost",
            "gpu_cost_source",
            "traceback",
            "checks_passed",
            "converged",
            "refresh_wait_waived",
        }
    }
    task.update(
        task_key=key,
        task_id="RETRY-" + hashlib.sha256(key.encode()).hexdigest()[:12],
        status="pending",
        retry_index=retry,
        retry_of=original["task_id"],
        config_version=config_version,
    )
    current.setdefault("tasks", []).append(task)
    current.setdefault("pending_tasks", []).append(task)
    refresh = current.get("model_refresh") or {}
    if original.get("model_refresh_id") and task_id in (refresh.get("task_ids") or []):
        refresh["task_ids"] = [
            task["task_id"] if value == task_id else value for value in refresh["task_ids"]
        ]
    return {"status": "prepared", "state": current, "task": task}
