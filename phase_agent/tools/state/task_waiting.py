"""Separate scientific task status from an explicitly waived DFT wait."""

UNSETTLED_STATUSES = {"pending", "running", "submitted", "unknown", "submission_unknown"}
DFT_STAGES = {"dft_single_point", "dft_relax"}


def awaiting_task_result(task):
    if task.get("status") == "submission_unknown":
        return True
    return (
        task.get("status") in UNSETTLED_STATUSES
        and not (task.get("model_refresh_id") and task.get("refresh_wait_waived") is True)
        and not (task.get("stage") in DFT_STAGES and task.get("recovery_wait_waived") is True)
    )


def active_pending_tasks(tasks):
    """Project the same unresolved tasks used by the workflow wait boundary."""
    return [task for task in tasks if awaiting_task_result(task)]

def batch_stage_reports(tasks, stages):
    """Summarize a snapshot in ledger order without interpreting a waiver as success."""
    reports = {
        stage: {"completed_ids": [], "failed_ids": [], "waiting_ids": [], "waived_ids": []}
        for stage in stages
    }
    for row in tasks:
        report = reports.get(row.get("stage"))
        if report is None:
            continue
        status = row.get("status")
        if status == "completed":
            key = "completed_ids"
        elif status in {"failed", "timeout"}:
            key = "failed_ids"
        elif status in UNSETTLED_STATUSES:
            key = "waiting_ids" if awaiting_task_result(row) else "waived_ids"
        else:
            continue
        report[key].append(row["task_id"])
    for report in reports.values():
        if report["waiting_ids"]:
            report["status"] = "partial" if report["completed_ids"] else "awaiting_results"
        else:
            report["status"] = "failures_require_review" if report["failed_ids"] else "settled"
    return reports
