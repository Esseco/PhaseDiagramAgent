"""Preview-bound recovery of a partially submitted initial Relax-MC wave."""

import argparse
from datetime import date
from hashlib import sha256
from pathlib import Path
import subprocess

from phase_agent.configuration.defaults.default_slurm_cluster_config import mlip_gpu_memory
from phase_agent.persistence.ledger.phase_data_manager import PhaseDataManager
from phase_agent.tools.relax_mc_batch.dependencies import submit_analysis
from phase_agent.tools.relax_mc_batch.files import gpu_profile, read, rebase
from phase_agent.tools.relax_mc_batch.run import SlurmIO, checkpoint, submit_batches, validate_frozen_inputs
from phase_agent.tools.remote.integrity import file_checksum, payload_checksum, verify_result
from phase_agent.tools.remote.transfer_bundle import _archive_lock


def scheduler_rows(since):
    # Query all of this user's allocations, including completed jobs; names are exact matched.
    user = subprocess.check_output(["id", "-un"], text=True, timeout=15).strip()
    active = subprocess.check_output(
        ["squeue", "-h", "-u", user, "-o", "%A|%j"], text=True, timeout=30
    )
    history = subprocess.check_output(
        [
            "sacct",
            "-X",
            "-n",
            "-P",
            "-u",
            user,
            "-S",
            since,
            "-o",
            "JobID%64,JobName%120,State,ExitCode",
        ],
        text=True,
        timeout=45,
    )
    return [line.split("|") for line in active.splitlines()], [
        line.split("|") for line in history.splitlines()
    ]


def _retry_directives(lines, partition, batch_id):
    changes = {}
    options = {}
    for line in lines:
        name, sep, value = line.partition("=")
        if sep and name in {"#SBATCH --partition", "#SBATCH --gres", "#SBATCH --mem"}:
            if name in options:
                raise ValueError("recovery_script_ambiguous_directives:" + batch_id)
            options[name] = value
    if "#SBATCH --partition" not in options:
        raise ValueError("recovery_script_partition_missing:" + batch_id)
    changes["#SBATCH --partition=" + options["#SBATCH --partition"]] = "#SBATCH --partition=" + partition
    memory = options.get("#SBATCH --mem")
    adjusted = mlip_gpu_memory([partition], options.get("#SBATCH --gres"), memory)
    if adjusted != memory:
        changes["#SBATCH --mem=" + memory] = "#SBATCH --mem=" + adjusted
    return changes


def _plan(root, manifest, state, since, partition, scheduler):
    meta = state["relax_mc_remote"]
    control = meta.get("phase_controllers", {}).get("0", {})
    if (
        meta.get("phase") != 0
        or meta.get("status") != "failed"
        or meta.get("initial_submission_recovery")
        or control.get("submission_state")
        or control.get("job_id")
        or control.get("phase_groups")
    ):
        raise ValueError("recovery_requires_failed_initial_submission_without_analysis")
    bundle_id = manifest["bundle_id"]
    profile = gpu_profile(manifest["stage_profiles"])
    permitted = profile.get("partition_pool") or [profile["slurm_options"].get("partition")]
    if partition not in permitted:
        raise ValueError("recovery_partition_outside_original_profile")
    batches = state["slurm_batches"]
    if [row["batch_id"] for row in batches] != control.get("batch_ids"):
        raise ValueError("recovery_batch_scope_changed")
    tasks = {
        t["task_id"]: t
        for t in state["tasks"]
        if t.get("stage") == "relax_and_feature" and t.get("relax_mc_bundle_id") == bundle_id
    }
    assigned = [tid for batch in batches for tid in batch["task_ids"]]
    if len(assigned) != len(tasks) or set(assigned) != tasks.keys():
        raise ValueError("recovery_task_scope_changed")
    active, accounting = scheduler(since)
    if any(len(row) != 2 for row in active) or any(len(row) != 4 for row in accounting):
        raise ValueError("recovery_scheduler_output_invalid")
    if any(name == bundle_id or name.startswith(bundle_id + "-") for _, name in active):
        raise ValueError("recovery_bundle_jobs_still_active")
    controllers = {tuple(row) for row in accounting if row[1] == bundle_id}
    if len(controllers) != 1 or next(iter(controllers))[2] != "FAILED":
        raise ValueError("recovery_original_controller_failure_unverified")
    known, retry = [], []
    for batch in batches:
        batch_id = batch["batch_id"]
        name = f"{bundle_id}-{batch_id}"
        path = Path(batch["script_path"]).resolve()
        path.relative_to(root)
        raw = path.read_bytes()
        lines = raw.decode("utf-8").splitlines()
        if [line for line in lines if line.startswith("#SBATCH --job-name=")] != [
            "#SBATCH --job-name=" + name
        ]:
            raise ValueError("recovery_script_identity_mismatch:" + batch_id)
        receipt = batch.get("job_id")
        if batch.get("array_name"):
            name = batch["array_name"]
        rows = {tuple(row) for row in accounting if row[1] == name
                and (not batch.get("array_job_id") or row[0] == receipt)}
        if receipt and rows != {(str(receipt), name, "COMPLETED", "0:0")}:
            raise ValueError("recovery_known_job_unverified:" + batch_id)
        if not receipt and (rows or batch.get("submission_state") == "submitted"):
            raise ValueError("recovery_unrecorded_job_found:" + batch_id)
        result_hashes = {}
        for tid in batch["task_ids"]:
            task = tasks[tid]
            input_path = Path(task["input_path"]).resolve()
            result = Path(task["result_path"]).resolve().with_name("result.json")
            input_path.relative_to(root)
            result.relative_to(root)
            marker = result.with_name("task.finished.json")
            worker = input_path.parent
            payload = read(input_path)
            if any(
                not task.get(key) or payload.get(key) != task[key]
                for key in ("task_id", "batch_id", "task_key", "task_checksum")
            ):
                raise ValueError("recovery_task_input_binding_mismatch:" + tid)
            if receipt:
                checked = verify_result(result, marker, task)
                if not checked["valid"] or checked["result"]["status"] != "completed":
                    raise ValueError("recovery_existing_result_unverified:" + tid)
                result_hashes[tid] = file_checksum(result)
            elif any(
                p.exists()
                for p in (result, marker, worker / "result.json", worker / "task.finished.json")
            ):
                raise ValueError("recovery_unexpected_result_found:" + tid)
        if receipt:
            known.append({"batch_id": batch_id, "job_id": receipt, "results": result_hashes})
        else:
            changes = _retry_directives(lines, partition, batch_id)
            from phase_agent.tools.slurm.hpc_policy import inspect_job

            inspect_job("".join(changes.get(line, line) + "\n" for line in lines))
            retry.append(
                {
                    "batch_id": batch_id,
                    "task_ids": batch["task_ids"],
                    "script": str(path.relative_to(root)),
                    "script_sha256": sha256(raw).hexdigest(),
                    "reduce_memory": any(key.startswith("#SBATCH --mem=") for key in changes),
                }
            )
    if not known or not retry:
        raise ValueError("recovery_requires_completed_and_unsubmitted_batches")
    known_jobs = {
        (str(b["job_id"]), b.get("array_name") or f"{bundle_id}-{b['batch_id']}")
        for b in batches if b.get("job_id")
    }
    if any(
        name.startswith(bundle_id + "-") and (job, name) not in known_jobs
        for job, name, _, _ in accounting
    ):
        raise ValueError("recovery_unexpected_scheduler_job")
    return {
        "bundle_id": bundle_id,
        "phase": 0,
        "partition": partition,
        "since": since,
        "checkpoint_sha256": file_checksum(root / "workflow_state.json"),
        "retry_task_count": sum(len(batch["task_ids"]) for batch in retry),
        "preserved_task_count": sum(len(batch["results"]) for batch in known),
        "retry_batches": retry,
        "known_batches": known,
    }


def recover_initial_submission(
    root, *, since, partition, expected_plan=None, io=None, scheduler=scheduler_rows, hold_after_relax=False
):
    """A preview is read-only. An approved attempt records intent before each sbatch."""
    if date.fromisoformat(since).isoformat() != since:
        raise ValueError("recovery_since_requires_iso_date")
    root = Path(root).resolve()
    io = io or SlurmIO()

    def load_plan():
        validate_frozen_inputs(root)
        manifest = rebase(read(root / "batch.json"), root)
        state = rebase(read(root / "workflow_state.json"), root)
        plan = _plan(root, manifest, state, since, partition, scheduler)
        if hold_after_relax:
            plan["hold_after_relax"] = True
        return manifest, state, {**plan, "plan_id": payload_checksum(plan)}

    if expected_plan is None:
        _, _, plan = load_plan()
        return {"status": "preview", "submitted": False, **plan}

    with _archive_lock(root):
        manifest, state, plan = load_plan()
        if expected_plan != plan["plan_id"]:
            raise ValueError("recovery_plan_changed")
        data = rebase(read(root / "manager_checkpoint.json"), root)
        manager = PhaseDataManager(data["boundary"], data.get("system_config"))
        manager.data = data
        meta = state["relax_mc_remote"]
        meta["initial_submission_recovery"] = {
            "plan_id": expected_plan,
            "partition": partition,
            "status": "submitting",
        }
        attempt = meta["initial_submission_recovery"]
        checkpoint(root, state, manager)
        by_id = {row["batch_id"]: row for row in state["slurm_batches"]}
        try:
            scripts = {}
            for row in plan["retry_batches"]:
                batch = by_id[row["batch_id"]]
                original = root / row["script"]
                script = original.with_name("recover_initial_" + original.name)
                raw = original.read_bytes()
                if sha256(raw).hexdigest() != row["script_sha256"]:
                    raise ValueError("recovery_script_changed")
                lines = raw.decode("utf-8").splitlines()
                changes = _retry_directives(lines, partition, row["batch_id"])
                with script.open("x", encoding="utf-8", newline="\n") as output:
                    output.writelines(changes.get(line, line) + "\n" for line in lines)
                batch.setdefault("attempt_history", []).append(
                    {
                        key: batch[key]
                        for key in ("submission_state", "gpu_partition")
                        if key in batch
                    }
                )
                # The approved plan verified absence in squeue, sacct and the result directory.
                batch.pop("submission_state", None)
                batch["gpu_partition"] = partition
                for key in ("array_name", "array_index", "array_job_id"):
                    batch.pop(key, None)
                scripts[row["batch_id"]] = script
            submit_batches(root, state, manager, io, [by_id[k] for k in scripts], manifest, scripts=scripts)
            if hold_after_relax:
                # Preserve all job and result bindings until the scientific review.
                attempt.update(status="awaiting_relax_review")
                meta["status"] = "paused"
                checkpoint(root, state, manager)
                return {"status": "awaiting_relax_review", "submitted": True,
                        "retry_job_ids": [by_id[r["batch_id"]]["job_id"] for r in plan["retry_batches"]]}
            meta["status"] = "running"
            result = submit_analysis(root, state, manager, manifest, io, state["slurm_batches"])
            attempt.update(status="queued", analysis_job_id=result["analysis_job_id"])
            checkpoint(root, state, manager)
            return result
        except Exception:
            attempt["status"] = "submission_uncertain"
            meta["status"] = "failed"
            checkpoint(root, state, manager)
            raise


if __name__ == "__main__":
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--since", required=True)
    parser.add_argument("--partition", required=True)
    parser.add_argument("--expected-plan")
    parser.add_argument("--hold-after-relax", action="store_true")
    print(json.dumps(recover_initial_submission(**vars(parser.parse_args())), indent=2))
