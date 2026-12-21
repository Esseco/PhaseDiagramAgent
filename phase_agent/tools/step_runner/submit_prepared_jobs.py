"""Submit prepared jobs once from a network-capable login node."""

from copy import deepcopy
from pathlib import Path

from phase_agent.evidence.dft_round_status import is_dft_batch
from phase_agent.tools.step_runner.check_node_role import check_node_role
from phase_agent.tools.step_runner.file_protocol import read_json, write_json


def dft_batch_members(state, batch):
    ids = set(batch.get("task_ids") or [])
    return [t for t in state.get("tasks") or [] if t.get("task_id") in ids
            or t.get("slurm_batch_id") == batch["batch_id"]]


def dft_submission_check(state, batch, confirmation, *, package_digest=None):
    """Require a fresh, content-bound acknowledgement at the scheduler boundary."""
    import hashlib
    import json
    import secrets

    ids = set(batch.get("task_ids") or [])
    members = dft_batch_members(state, batch)
    if not is_dft_batch(batch, members):
        return None
    scope = {k: batch.get(k) for k in ("batch_id", "checksum", "remote_path", "script_path",
                                       "task_ids", "planned_cost", "manifest_path")}
    if package_digest is not None:
        scope["package_digest"] = package_digest
    scope["tasks"] = [
        {k: t.get(k) for k in ("task_id", "task_checksum", "stage", "model_version",
                              "structure_id", "input_structure_sha256", "parameters", "resource_profile")}
        for t in members
    ]
    digest = hashlib.sha256(json.dumps(scope, sort_keys=True).encode())
    for key in ("manifest_path", "script_path"):
        if batch.get(key) and Path(batch[key]).is_file():
            digest.update(Path(batch[key]).read_bytes())
    fingerprint = digest.hexdigest()
    pending = batch.get("dft_confirmation") or {}
    if pending.get("fingerprint") != fingerprint:
        pending = {"fingerprint": fingerprint, "code": secrets.token_hex(12)}
        batch["dft_confirmation"] = pending
    if confirmation and confirmation == pending.get("code"):
        batch.pop("dft_confirmation")
        return None
    return {"status": "dft_confirmation_required", "batch_id": batch["batch_id"],
            "task_ids": sorted(ids | {t["task_id"] for t in members}),
            "planned_cost": batch.get("planned_cost"), "confirmation_code": pending["code"],
            "instruction": "本批 DFT 尚未提交。请先向用户核对批次和预算，明确同意后才可使用本次确认码。"}


def submit_prepared_jobs(state_path, *, scheduler, node_role=None, limit=None, confirm_dft=None):
    check_node_role("login", role=node_role)
    state = read_json(state_path, {}) or {}
    submitted = []
    batches = state.setdefault("slurm_batches", [])
    for batch in batches:
        if batch.get("status") in {"submitting", "submission_uncertain"}:
            found = _query_uncertain(scheduler, batch)
            if found.get("job_id"):
                batch.update(status=found.get("status", "submitted"), job_id=found["job_id"])
                write_json(state_path, state)
            else:
                batch["status"] = "submission_uncertain"
                write_json(state_path, state)
                continue
        if batch.get("status") != "prepared" or batch.get("job_id"):
            continue
        if limit is not None and len(submitted) >= int(limit):
            break
        package_digest = None
        if is_dft_batch(batch, dft_batch_members(state, batch)):
            # The remote package imports this runner via its public API.
            from phase_agent.tools.remote.dft_package import tree_digest

            # SlurmBatchRunner writes a dedicated directory without a transfer snapshot.
            script = Path(batch.get("script_path") or "")
            try:
                manifest = Path(batch.get("manifest_path") or "")
                if script.name != "submit.sbatch" or manifest != script.with_name("manifest.json"):
                    raise ValueError("Unexpected prepared batch layout")
                package_digest = tree_digest(script.parent, require_snapshot=False)
            except (OSError, ValueError):
                batch.pop("dft_confirmation", None)
                write_json(state_path, state)
                return {"status": "dft_package_verification_required", "batch_id": batch["batch_id"],
                        "state": state, "submitted": submitted}
        check = dft_submission_check(state, batch, confirm_dft, package_digest=package_digest)
        if check:
            write_json(state_path, state)
            return {**check, "state": state, "submitted": submitted}
        # Persist intent before contacting the scheduler.  A disconnect after
        # scheduler acceptance therefore becomes an explicit uncertain state,
        # never an automatic duplicate submission.
        batch["status"] = "submitting"
        batch["submission_attempt_id"] = f"submit-{batch['batch_id']}"
        write_json(state_path, state)
        result = scheduler.submit(batch["script_path"])
        if result.get("status") != "submitted" or not result.get("job_id"):
            if result.get("status") == "not_configured":
                batch["status"] = "prepared"
                write_json(state_path, state)
                return {"status": "not_configured", "state": state, "submitted": submitted}
            batch["status"] = "submission_uncertain"
            write_json(state_path, state)
            raise RuntimeError(f"scheduler did not confirm submission: {result}")
        batch.update({"status": "submitted", "job_id": result["job_id"]})
        for task in state.get("tasks") or []:
            if task.get("slurm_batch_id") == batch.get("batch_id"):
                task.update({"job_id": result["job_id"], "status": "pending"})
        submitted.append({"batch_id": batch["batch_id"], "job_id": result["job_id"]})
        write_json(state_path, state)
    write_json(state_path, state)
    return {
        "status": "submitted" if submitted else "nothing_to_submit",
        "state": deepcopy(state),
        "submitted": submitted,
    }


def _query_uncertain(scheduler, batch):
    """Never retry an ambiguous submit without first resolving its identity."""
    token = batch.get("submission_attempt_id") or f"submit-{batch['batch_id']}"
    try:
        return scheduler.query(job_id=batch.get("job_id"), submission_token=token)
    except TypeError:
        if batch.get("job_id") is None:
            return {"status": "not_configured", "reason": "submission_token_lookup_not_supported"}
        return scheduler.query(batch["job_id"])
