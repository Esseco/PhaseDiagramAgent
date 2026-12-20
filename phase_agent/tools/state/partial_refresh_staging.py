"""Verify the local-only outputs of an incomplete refresh preparation."""

from pathlib import Path
import json

from phase_agent.configuration.session.resolve_workspace_paths import workspace_root_from_state
from phase_agent.tools.remote.integrity import file_checksum, payload_checksum
from phase_agent.tools.workflows.model_refresh_state import fingerprint


INCOMPLETE_ERROR = "ValueError: 刷新任务未全部生成输入；请检查去重有效ID与结构登记"
KIND = "abandoned_incomplete_refresh_staging"


def inspect(state_path, state, identity, action, evidence, staging):
    if (
        evidence.get("error") != INCOMPLETE_ERROR
        or evidence.get("artifacts")
        or evidence.get("returned_task_refs")
        or (action.get("parameters") or {}).get("mode") != "model_refresh_inputs"
        or action.get("task_key") != identity.get("invocation_id")
    ):
        raise ValueError("incomplete_refresh_receipt_invalid")
    refresh = state.get("model_refresh") or {}
    auth = refresh.get("input_authorization") or {}
    plan = auth.get("plan") or {}
    checksum = plan.get("checksum")
    pending = [
        (r.get("agent_proposal") or {}).get("raw_action") or {}
        for r in (state.get("pending_execution_policies") or {}).values()
    ]
    if (
        not checksum
        or fingerprint({k: v for k, v in plan.items() if k != "checksum"}) != checksum
        or (action.get("parameters") or {}).get("preview_checksum") != checksum
        or refresh.get("status") != "approval_required"
        or refresh.get("task_ids")
        or auth.get("approved_by") != identity["invocation_id"]
        or auth.get("status") != "approved"
        or auth.get("config_version") != state.get("confirmed_config_version")
        or plan.get("new_model_version") != state.get("active_model_version")
        or len(pending) != 1
        or pending[0].get("task_key") != identity["invocation_id"]
        or (pending[0].get("parameters") or {}).get("refresh_preview") != plan
    ):
        raise ValueError("incomplete_refresh_approval_invalid")
    root = workspace_root_from_state(state_path) / "runs"
    directory = Path(staging or "").resolve()
    if directory.parent != root.resolve() or not directory.name.startswith("epoch"):
        raise ValueError("incomplete_refresh_staging_directory_invalid")
    if not directory.is_dir() or any(
        p.is_file() and p.suffix.lower() in {".zip", ".gz", ".tgz", ".tar"}
        for p in directory.rglob("*")
    ):
        raise ValueError("incomplete_refresh_transfer_evidence")

    def load(path):
        return json.loads(path.read_bytes())

    frames = {(r["structure_sha256"], r["operation"]): r for r in plan["candidates"]}
    seen, batch_ids, inventory = set(), set(), []
    for manifest in sorted(directory.rglob("manifest.json")):
        if not manifest.resolve().is_relative_to(directory):
            raise ValueError("incomplete_refresh_staging_path_escape")
        rows = load(manifest)
        snapshot = manifest.with_name("batch.snapshot.json")
        batch = load(snapshot)
        batch_ids.add(batch["batch_id"])
        if (
            not rows
            or batch["manifest_checksum"] != payload_checksum(rows)
            or batch["task_ids"] != [row["task_id"] for row in rows]
            or batch.get("status") not in {None, "prepared"}
            or batch.get("job_id")
        ):
            raise ValueError("incomplete_refresh_manifest_invalid")
        inventory.extend(
            [(str(manifest), file_checksum(manifest)), (str(snapshot), file_checksum(snapshot))]
        )
        for row in rows:
            path = (manifest.parent / row["input_path"]).resolve()
            if not path.is_relative_to(manifest.parent.resolve()) or path.name != "task.json":
                raise ValueError("incomplete_refresh_task_path_invalid")
            task = load(path)
            digest = task["input_structure_sha256"]
            operation = task["parameters"]["model_refresh_operation"]
            frame = frames.get((digest, operation))
            key = f"model-refresh:{checksum}:0:{digest}:{operation}"
            structure = path.with_name("initial.vasp")
            if (
                frame is None
                or frame["structure_id"] != task["structure_id"]
                or row["task_id"] != task["task_id"]
                or task["task_id"] in seen
                or task["task_key"] != row["task_key"]
                or row["task_key"] != key
                or task["model_refresh_id"] != checksum
                or task["parent_decision_id"] != identity["invocation_id"]
                or task["config_version"] != identity["config_version"]
                or task["model_version"] != plan["new_model_version"]
                or task["status"] != "pending"
                or task["task_checksum"] != row["task_checksum"]
                or payload_checksum({k: v for k, v in task.items() if k != "task_checksum"})
                != row["task_checksum"]
                or file_checksum(structure) != digest
                or (manifest.parent / row["result_path"]).exists()
            ):
                raise ValueError("incomplete_refresh_task_binding_invalid")
            seen.add(task["task_id"])
            inventory.extend([(str(path), file_checksum(path)), (str(structure), digest)])
    if (
        not 0 < len(seen) < len(frames)
        or any(
            t.get("task_id") in seen or t.get("model_refresh_id") == checksum
            for t in state.get("tasks", [])
        )
        or any(
            b.get("batch_id") in batch_ids or seen.intersection(b.get("task_ids") or [])
            for b in state.get("slurm_batches", [])
        )
        or any(
            k.startswith(f"model-refresh:{checksum}:") for k in state.get("budget_reservations", {})
        )
    ):
        raise ValueError("incomplete_refresh_not_unregistered_partial_staging")
    return {
        "kind": KIND,
        "submitted": False,
        "plan_checksum": checksum,
        "task_ids": sorted(seen),
        "task_count": len(seen),
        "staging_directory": str(directory),
        "inventory_sha256": fingerprint(inventory),
    }
