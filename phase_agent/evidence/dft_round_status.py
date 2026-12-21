"""Factual per-operation DFT recovery counts; missing returns are not failures."""

import json

DFT_STAGES = {"dft_single_point", "dft_relax"}
SCOPE_FIELDS = ("model_version", "search_group_index", "parent_relax_round", "upload_operation_id")


def is_dft_batch(batch, members):
    """Resolve both direct Slurm batches and grouped transfer records."""
    return (batch.get("requires_dft_confirmation") is True
            or (batch.get("handoff") or {}).get("requires_dft_confirmation") is True
            or batch.get("backend") == "atomate_vasp"
            or batch.get("stage") in DFT_STAGES
            or any(t.get("stage") in DFT_STAGES for t in members))


def dft_round_scope(row):
    scope = {key: row.get(key) for key in SCOPE_FIELDS}
    # Retrying a returned failure starts a separate recovery attempt.
    # Inherited upload provenance must not reopen the original round.
    if row.get("retry_of"):
        scope["retry_index"] = row.get("retry_index") or 1
    if not scope["upload_operation_id"]:
        scope["batch_id"] = row.get("batch_id") or row.get("task_id")
    return scope


def dft_recovery_rounds(state, *, by_upload=False):
    groups = {}
    received = set(state.get("processed_task_ids") or []) | set(
        state.get("feedback_processed_task_ids") or []
    )
    received.update(row.get("task_id") for row in state.get("dft_dataset_records") or [])
    for task in state.get("tasks") or []:
        if task.get("stage") in DFT_STAGES and task.get("task_id") and not task.get("mp_reference_id"):
            scope = dft_round_scope(task)
            key = json.dumps(scope, sort_keys=True)
            identity = key
            if by_upload:
                identity = json.dumps({**scope, "search_group_index": None}, sort_keys=True)
            group = groups.setdefault(identity, {"scope": scope, "tasks": {}, "keys": set()})
            group["keys"].add(key)
            group["tasks"][task["task_id"]] = task
    output = []
    for key, group in sorted(groups.items()):
        if len(group["keys"]) == 1:
            key = next(iter(group["keys"]))
        else:
            group["scope"] = json.loads(key)
        tasks = list(group["tasks"].values())
        # Legacy terminal task records are explicit evidence too, but a locally
        # cancelled task is not a returned DFT calculation.
        returned = [
            t
            for t in tasks
            if t.get("status") != "cancelled" and (
                t["task_id"] in received or t.get("status") in {"completed", "failed", "timeout"}
            )
        ]
        cancelled = [t for t in tasks if t.get("status") == "cancelled"]
        pending = [
            t
            for t in tasks
            if t.get("status") in {"pending", "running", "submitted", "unknown"}
            and t.get("recovery_wait_waived") is not True
        ]
        waived = [
            t
            for t in tasks
            if t.get("recovery_wait_waived") is True and t not in returned and t not in cancelled
        ]
        output.append(
            {
                "scope_key": key,
                **({"group_keys": sorted(group["keys"])} if len(group["keys"]) > 1 else {}),
                "scope": group["scope"],
                "expected_tasks": len(tasks),
                "recovered_tasks": len(returned),
                "cancelled_tasks": len(cancelled),
                "cancelled_task_ids": sorted(t["task_id"] for t in cancelled),
                "resolved_tasks": len({t["task_id"] for t in returned + cancelled}),
                "recovery_ratio": len(returned) / len(tasks),
                "successful_tasks": sum(t.get("status") == "completed" for t in returned),
                "failed_tasks": sum(t.get("status") in {"failed", "timeout"} for t in returned),
                "pending_task_ids": sorted(t["task_id"] for t in pending),
                "waived_task_ids": sorted(t["task_id"] for t in waived),
                "recovered_task_ids": sorted(t["task_id"] for t in returned),
                "successful_task_ids": sorted(
                    t["task_id"] for t in returned if t.get("status") == "completed"
                ),
                "failed_task_ids": sorted(
                    t["task_id"] for t in returned if t.get("status") in {"failed", "timeout"}
                ),
            }
        )
    return output
