"""Read-only failure lineage; recorded attempts remain unchanged in the ledger."""


def _retry_links(tasks):
    by_id, ambiguous = {}, set()
    # Current retries point to the failed attempt. Legacy ledgers point forward.
    successors = {}
    for task in tasks:
        key = task.get("task_id")
        parent = task.get("retry_of")
        if not key:
            if isinstance(parent, str) and parent:
                ambiguous.add(parent)
            continue
        if key in by_id:
            ambiguous.add(key)
        by_id[key] = task
        if isinstance(parent, str) and parent:
            successors.setdefault(parent, set()).add(key)
        if isinstance(child := task.get("retry_task_id"), str) and child:
            successors.setdefault(key, set()).add(child)
    # A receipt can settle successive attempts in a chain, never two independent parents.
    claimed = set()
    for children in successors.values():
        if len(children) > 1:
            ambiguous.update(children)
        ambiguous.update(claimed.intersection(children))
        claimed.update(children)
    return by_id, successors, ambiguous


def next_retry(task):
    try:
        number = int(task.get("retry_index", 0)) + 1
    except (TypeError, ValueError, OverflowError):
        return None, None
    key = task.get("task_key")
    return number, f"{key}:retry:{number}" if key else None


def retryable_tasks(state, *, max_retries=None):
    """Only unambiguous failed leaves can receive another budget reservation."""
    tasks = state.get("tasks") or []
    by_id, successors, ambiguous = _retry_links(tasks)
    registered = {row.get("task_key") for row in tasks}
    registered.update(state.get("budget_reservations") or {})
    eligible = {}
    for key, row in by_id.items():
        if (
            row.get("status") not in {"failed", "timeout"}
            or row.get("dft_discarded")
            or row.get("recovery_cancelled")
            or key in successors
            or key in ambiguous
        ):
            continue
        number, proposed_key = next_retry(row)
        if not number or number < 1 or (max_retries is not None and number > max_retries):
            continue
        if proposed_key and proposed_key in registered:
            continue
        eligible[key] = row
    return eligible


def task_failure_facts(state, *, attempts=None):
    """Count the requested attempts, checking receipt ownership across the entire ledger."""
    tasks = state.get("tasks") or []
    by_id, successors, ambiguous = _retry_links(tasks)
    actionable = []
    resolved = ongoing = superseded = 0
    if attempts is None:
        attempts = tasks
    for row in attempts:
        if row.get("dft_discarded") or row.get("status") not in {"failed", "timeout"}:
            continue
        current = row
        seen = {row.get("task_id")}
        disposition = None
        cycle = False
        while len(candidates := successors.get(current.get("task_id"), ())) == 1:
            (key,) = candidates
            if key in seen:
                cycle = True
                break
            if key not in by_id or key in ambiguous or current["task_id"] in ambiguous:
                break
            seen.add(key)
            retry = by_id[key]
            if retry.get("retry_of", current["task_id"]) != current["task_id"] or any(
                retry.get(field) != row.get(field)
                for field in (
                    "model_version",
                    "config_version",
                    "structure_id",
                    "branch_id",
                    "stage",
                )
            ):
                break
            if key in successors and retry.get("status") not in {"failed", "timeout"}:
                break
            if retry.get("status") == "completed":
                disposition = "resolved"
                break
            if retry.get("status") in {
                "pending",
                "running",
                "submitted",
                "queued",
                "prepared",
                "inputs_prepared",
            }:
                disposition = "ongoing"
                break
            current = retry
        if disposition == "resolved":
            resolved += 1
        elif disposition == "ongoing":
            ongoing += 1
        elif current is not row and not cycle:
            superseded += 1
        else:
            actionable.append(row)
    return {
        "actionable_failures": actionable,
        "resolved_failure_attempts": resolved,
        "failure_attempts_with_active_retry": ongoing,
        "superseded_failure_attempts": superseded,
        "instruction": "Task counts include historical attempts. A failed attempt with a same-scope successful or active retry is not a new retry candidate. Never rewrite the original failure or automatically restart any task.",
    }
