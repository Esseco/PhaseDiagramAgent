"""Reconcile asynchronous task results and settle reservations exactly once."""

from copy import deepcopy

from phase_agent.tools.budget.settle_budget import (
    _settle_budget_in_place as settle_budget,
)
from phase_agent.tools.cost.extract_gpu_accounting import extract_gpu_accounting
from phase_agent.tools.state.task_waiting import active_pending_tasks


TERMINAL_STATUSES = {"completed", "failed", "timeout", "cancelled"}
ACTIVE_STATUSES = {"pending", "running"}


def task_positions_by_id(tasks):
    """Preserve the first match used by historical ledgers with duplicate IDs."""
    positions = {}
    for index, row in enumerate(tasks):
        identifier = row.get("task_id")
        if isinstance(identifier, str):
            positions.setdefault(identifier, index)
    return positions


def merge_task_result(prior, result):
    """The registered plan stays authoritative when a worker echoes its task."""
    merged = {**prior, **result}
    if "planned_relative_cost" in prior:
        merged["planned_relative_cost"] = prior["planned_relative_cost"]
    return merged


def reconcile_task_results(state: dict | None, recovered_results=None, *, _owned=False) -> dict:
    current = state if _owned and state is not None else deepcopy(state or {})
    if "tasks" not in current:
        current["tasks"] = deepcopy(current.get("pending_tasks") or [])
    tasks = current["tasks"]
    processed = current.setdefault("processed_task_ids", [])
    positions = task_positions_by_id(tasks) if recovered_results else {}
    processed_ids = (
        {tid for tid in processed if isinstance(tid, str)} if recovered_results else set()
    )
    reconciled = []
    from phase_agent.persistence.ledger.result_validation import (
        validate_scientific_result,
        validate_result_binding,
        InvalidScientificResult,
    )

    for index, incoming in enumerate(recovered_results or []):
        task_id = incoming.get("task_id") if isinstance(incoming, dict) else None
        existing_index = positions.get(task_id) if isinstance(task_id, str) else None
        prior = tasks[existing_index] if existing_index is not None else {}
        try:
            validate_scientific_result(incoming, bound_task=prior)
        except InvalidScientificResult as error:
            task_id = (
                incoming.get("task_id")
                if isinstance(incoming, dict) and isinstance(incoming.get("task_id"), str)
                else None
            )
            current.setdefault("result_validation_errors", {})[
                task_id or f"invalid-item-{index}"
            ] = {"code": error.code, "task_id": task_id, "scope": "task", "automatic_retry": False}
            reconciled.append({"status": "rejected", "task_id": task_id, "reason": error.code})
            continue
        result = deepcopy(incoming)
        task_id = result.get("task_id")
        task_key = result.get("task_key")
        status = result.get("status")
        if not task_id or not task_key or status not in ACTIVE_STATUSES | TERMINAL_STATUSES:
            reconciled.append(
                {
                    "status": "rejected",
                    "reason": "invalid_task_result",
                    "result": result,
                }
            )
            continue
        try:
            validate_result_binding(result, prior)
        except InvalidScientificResult as error:
            current.setdefault("result_validation_errors", {})[task_id] = {
                "code": error.code,
                "task_id": task_id,
                "scope": "task",
                "result_path": result.get("result_path"),
                "automatic_retry": False,
                "recovery": "核对原始结果和绑定，重新校验回传；不重投计算",
            }
            reconciled.append({"status": "rejected", "task_id": task_id, "reason": error.code})
            continue
        if prior.get("recovery_cancelled") is True:
            reconciled.append(
                {
                    "status": "rejected",
                    "task_id": task_id,
                    "reason": "dft_recovery_cancelled_by_user"
                    if tasks[existing_index].get("stage") in {"dft_single_point", "dft_relax"}
                    else "task_wait_cancelled_by_user",
                }
            )
            continue
        if status in ACTIVE_STATUSES and (
            task_id in processed_ids or prior.get("status") in TERMINAL_STATUSES
        ):
            reconciled.append({"status": "already_processed", "task_id": task_id})
            continue
        current.setdefault("result_validation_errors", {}).pop(task_id, None)
        if task_id in processed_ids:
            if existing_index is not None:
                from phase_agent.tools.state.dft_result_refresh import (
                    validated_magnetic_refresh,
                )

                refresh = validated_magnetic_refresh(tasks[existing_index], result)
                if refresh["status"] == "refresh":
                    tasks[existing_index] = refresh["result"]
                    reconciled.append({"status": "metadata_refreshed", "task_id": task_id})
                    continue
                if refresh["status"] == "rejected":
                    reconciled.append(
                        {
                            "status": "rejected",
                            "task_id": task_id,
                            "reason": refresh["reason"],
                        }
                    )
                    continue
            reconciled.append({"status": "already_processed", "task_id": task_id})
            continue
        if existing_index is None:
            existing_index = positions[task_id] = len(tasks)
            tasks.append(result)
        else:
            if status == "completed" and prior.get("stage") == "deep_search":
                initial = prior.get("input_energy_per_atom")
                final = (result.get("outputs") or {}).get("energy_per_atom")
                if isinstance(initial, (int, float)) and isinstance(final, (int, float)):
                    result["energy_improvement"] = float(initial) - float(final)
                    result["energy_improvement_unit"] = "eV/atom"
            tasks[existing_index] = merge_task_result(prior, result)
        effective = current.setdefault("effective_decisions", {}).setdefault(task_key, {})
        effective["status"] = status
        if status in TERMINAL_STATUSES:
            reported_cost = result.get("actual_cost")
            if isinstance(reported_cost, bool) or not isinstance(reported_cost, (int, float)):
                if reported_cost is not None:
                    result["unparsed_actual_cost"] = reported_cost
                reported_cost = None
            reservation = current.get("budget_reservations", {}).get(task_key) or {}
            gpu = extract_gpu_accounting(result)
            result["actual_gpu_core_hours"] = gpu["actual_gpu_core_hours"]
            result["gpu_cost_source"] = gpu["source"]
            estimated_cost = result.get("estimated_cost")
            if isinstance(estimated_cost, bool) or not isinstance(estimated_cost, (int, float)):
                estimated_cost = None
            estimate_basis = result.get("estimated_cost_basis")
            if reported_cost is None and result.get("actual_mc_steps") is not None:
                requested = result.get("requested_max_mc_steps") or result.get("max_mc_steps")
                if isinstance(requested, (int, float)) and float(requested) > 0:
                    reserved_cost = float(
                        reservation.get("reserved_cost", reservation.get("relative_cost", 0)) or 0
                    )
                    estimated_cost = reserved_cost * min(
                        1.0,
                        max(0.0, float(result["actual_mc_steps"]) / float(requested)),
                    )
                    estimate_basis = "estimated_from_actual_steps_not_measured_cost"
            tasks[existing_index].update(
                actual_cost=reported_cost,
                estimated_cost=estimated_cost,
                estimated_cost_basis=estimate_basis,
                actual_gpu_core_hours=gpu["actual_gpu_core_hours"],
                gpu_cost_source=gpu["source"],
            )
            settlement = settle_budget(
                current,
                task_key=task_key,
                settlement_id=result.get("settlement_id") or task_id,
                task_status=status,
                actual_cost=reported_cost,
                estimated_cost=estimated_cost,
                cost_source=(
                    result.get("actual_cost_basis") if reported_cost is not None else estimate_basis
                ),
                failure_reason=result.get("failure_reason", result.get("error")),
            )
            current = settlement["state"]
            tasks = current.setdefault("tasks", tasks)
            processed = current.setdefault("processed_task_ids", processed)
            processed_ids.add(task_id)
            processed.append(task_id)
            effective = current.setdefault("effective_decisions", {}).setdefault(task_key, {})
            effective.update({"status": status, "result_recorded": True})
            settled_record = current.setdefault("budget_reservations", {}).get(task_key) or {}
            settled_record.update(
                {
                    "actual_gpu_core_hours": gpu["actual_gpu_core_hours"],
                    "gpu_cost_source": gpu["source"],
                    "requested_max_mc_steps": result.get("requested_max_mc_steps"),
                    "patience_steps": result.get("patience_steps"),
                    "min_improvement": result.get("min_improvement"),
                    "actual_mc_steps": result.get("actual_mc_steps"),
                    "stop_reason": result.get("stop_reason"),
                }
            )
            reconciled.append(
                {
                    "status": "settled"
                    if settlement["status"] in {"settled", "already_settled"}
                    else settlement["status"],
                    "task_id": task_id,
                    "task_key": task_key,
                }
            )
        else:
            reservation = current.setdefault("budget_reservations", {}).get(task_key)
            if reservation is not None:
                reservation["status"] = "submitted" if status == "pending" else "running"
            reconciled.append({"status": status, "task_id": task_id, "task_key": task_key})
    current["pending_tasks"] = active_pending_tasks(tasks)
    mark_recovered_batches(current)
    if current.get("tiered_mc_state"):
        from phase_agent.science.mc.second_round_state import reconciled_mc_state

        current["tiered_mc_state"] = reconciled_mc_state(current)
    return {"state": current, "reconciled": reconciled}


def reconcile_verified_batch(state, results, *, external_ids=(), _owned=False):
    """Settle verified terminal receipts, including failures. Scientific feedback is separate."""
    external = set(external_ids)
    ids = {row["task_id"] for row in results}
    keys = {row["task_key"] for row in results}
    if not results or len(ids) != len(results) or len(keys) != len(results) or not external <= ids:
        raise ValueError("batch_identity_mismatch")
    registered = state.get("tasks") or state.get("pending_tasks") or []
    existing = {row.get("task_id") for row in registered}
    external_keys = {row["task_key"] for row in results if row["task_id"] in external}
    if (
        external & existing
        or not (ids - external) <= existing
        or any(row.get("task_key") in external_keys for row in registered)
    ):
        raise ValueError("batch_task_origin_mismatch")
    reservations = state.get("budget_reservations") or {}
    if (
        external_keys.intersection(reservations)
        or not (keys - external_keys) <= reservations.keys()
    ):
        raise ValueError("batch_reservation_mismatch")

    replay = reconcile_task_results(state, results, _owned=_owned)
    for task, row in zip(results, replay["reconciled"], strict=True):
        expected = "unknown_reservation" if task["task_id"] in external else "settled"
        if row["status"] != expected:
            raise ValueError(f"batch_reconciliation_failed:{row}")
    current = replay["state"]
    if external:
        for task in current["tasks"]:
            if task["task_id"] in external:
                task["budget_accounting_status"] = "external_no_project_reservation"
    return current


def mark_recovered_batches(state):
    """Close only batches whose own task results were all verified and reconciled."""
    processed = set(state.get("processed_task_ids") or [])
    by_id = {}
    for task in state.get("tasks") or []:
        by_id.setdefault(task.get("task_id"), []).append(task)
    changed = 0
    for batch in state.get("slurm_batches") or []:
        if batch.get("status") not in {"prepared", "synced", "submitted", "running", "completed"}:
            continue
        ids = batch.get("task_ids") or []
        if not ids or len(ids) != len(set(ids)) or not set(ids) <= processed:
            continue
        if not all(
            len(by_id.get(task_id, [])) == 1
            and by_id[task_id][0].get("batch_id") == batch.get("batch_id")
            and by_id[task_id][0].get("status") in {"completed", "failed"}
            and not by_id[task_id][0].get("recovery_cancelled")
            for task_id in ids
        ):
            continue
        batch["status"] = "results_synced"
        changed += 1
    return changed
