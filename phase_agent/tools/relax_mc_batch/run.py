"""Fixed-rule remote composition with existing task materialization and scientific modules."""

from copy import deepcopy
from pathlib import Path
import shlex
import subprocess
import time
import traceback

from phase_agent.tools.relax_mc_batch.files import (
    read,
    write,
    rebase,
    script,
    gpu_profile,
    balanced_batch_size,
    python_environment,
)
from phase_agent.tools.relax_mc_batch.analysis import feedback, next_mc, candidate_pool
from phase_agent.persistence.ledger.phase_data_manager import PhaseDataManager
from phase_agent.tools.remote.manual_upload_runner import ManualUploadBatchRunner
from phase_agent.science.mlip.slurm_executor import create_mlip_task_preparer
from phase_agent.tools.remote.submission_dispatcher import preflight_models
from phase_agent.tools.remote.transfer_bundle import create_bundle, _archive_lock
from phase_agent.tools.remote.integrity import file_checksum
from phase_agent.tools.slurm.hpc_policy import check_profiles, inspect_job


class SchedulerQueryError(RuntimeError):
    """A query failure is not evidence that a GPU job failed or finished."""

    def __init__(self, diagnostics):
        self.diagnostics = diagnostics
        super().__init__("scheduler_state_unknown; squeue/sacct could not confirm every job")


class SlurmIO:
    """Thin I/O adapter; existing runner owns tasks/batches, no second scheduler."""

    def submit(self, path, *, dependency=None, exclude_nodes=()):
        inspect_job(Path(path).read_bytes())
        command = ["sbatch", "--parsable"]
        if dependency:
            command.append("--dependency=" + dependency)
        if exclude_nodes:
            command.append("--exclude=" + ",".join(exclude_nodes))
        command.append(str(path))
        try:
            result = subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True,
                cwd=Path(path).parent,
            )
        except subprocess.CalledProcessError as error:
            stderr = (error.stderr or "").strip()[:4096]
            stdout = (error.stdout or "").strip()[:1024]
            raise RuntimeError(
                f"sbatch_failed for {path} (exit {error.returncode}); "
                f"stderr={stderr!r}; stdout={stdout!r}"
            ) from error
        job = result.stdout.strip().split(";")[0]
        if not job.isdigit():
            raise ValueError("invalid_sbatch_receipt; inspect scheduler before retry")
        return job

    def active(self, ids):
        if not ids:
            return set()
        diagnostics = []

        def query(command):
            try:
                result = subprocess.run(
                    command, check=False, capture_output=True, text=True, timeout=20
                )
                diagnostics.append(
                    {
                        "command": command,
                        "returncode": result.returncode,
                        "stdout": result.stdout[:4096],
                        "stderr": result.stderr[:4096],
                    }
                )
                return result
            except (OSError, subprocess.TimeoutExpired) as error:
                diagnostics.append(
                    {
                        "command": command,
                        "returncode": None,
                        "error": str(error),
                        "stdout": str(getattr(error, "stdout", "") or "")[:4096],
                        "stderr": str(getattr(error, "stderr", "") or "")[:4096],
                    }
                )
                return None

        queued = query(["squeue", "--array", "--noheader", "--jobs", ",".join(ids), "--format=%i"])
        if queued is not None and queued.returncode == 0:
            return set(queued.stdout.split())
        accounting = query(
            [
                "sacct",
                "--noheader",
                "--allocations",
                "--parsable2",
                "--jobs",
                ",".join(ids),
                "--format=JobID%64,State%32",
            ]
        )
        states = {}
        if accounting is not None and accounting.returncode == 0:
            for line in accounting.stdout.splitlines():
                fields = line.split("|")
                if len(fields) >= 2 and fields[0].strip() in ids and fields[1].strip():
                    states.setdefault(fields[0].strip(), set()).add(
                        fields[1].split()[0].rstrip("+")
                    )
        if set(states) != set(ids):
            raise SchedulerQueryError(diagnostics)
        terminal = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY"}
        return {job for job, values in states.items() if not values.issubset(terminal)}

    def evidence(self, ids):
        """Read registered job outcomes for diagnostics, never infer task completion."""
        command = [
            "sacct",
            "--noheader",
            "--allocations",
            "--parsable2",
            "--jobs",
            ",".join(ids),
            "--format=JobID%64,State,ExitCode,Reason,ElapsedRaw,NodeList",
        ]
        rows = {job: {"state": "UNKNOWN", "exit_code": None} for job in ids}
        try:
            result = subprocess.run(
                command, check=False, capture_output=True, text=True, timeout=20
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            return {job: {**row, "query_error": str(error)[:1024]} for job, row in rows.items()}
        if result.returncode:
            return {job: {**row, "query_error": result.stderr[:1024]} for job, row in rows.items()}
        for line in result.stdout.splitlines():
            cells = line.split("|")
            if len(cells) >= 4 and cells[0] in rows:
                rows[cells[0]] = {
                    "state": cells[1].split()[0].rstrip("+") if cells[1].strip() else "UNKNOWN",
                    "exit_code": cells[2] or None,
                    "reason": cells[3],
                    "elapsed_seconds": int(cells[4])
                    if len(cells) > 4 and cells[4].strip().isdigit()
                    else None,
                    "nodes": cells[5].strip() if len(cells) > 5 else None,
                }
        return rows


def checkpoint(root, state, manager):
    write(Path(root) / "workflow_state.json", rebase(state, root, portable=True))
    write(
        Path(root) / "manager_checkpoint.json",
        rebase(manager.data, root, portable=True),
    )


def check_submission_receipt(record, label="submission"):
    if not record.get("job_id") and record.get("submission_state") in {
        "submitting",
        "submitted",
        "submission_uncertain",
    }:
        raise RuntimeError(f"{label}_receipt_uncertain; inspect Slurm before retry")


def submit_once(root, state, manager, io, record, script, *, dependency=None, exclude_nodes=()):
    """Record intent before calling Slurm. Only a verified recovery may clear a lost receipt."""
    check_submission_receipt(record)
    if record.get("job_id"):
        return record["job_id"]
    inspect_job(Path(script).read_bytes())
    record["submission_state"] = "submitting"
    checkpoint(root, state, manager)
    kwargs = {"dependency": dependency} if dependency else {}
    if exclude_nodes:
        kwargs["exclude_nodes"] = exclude_nodes
    job_id = io.submit(script, **kwargs)
    if not str(job_id).isdigit():
        raise ValueError("invalid_sbatch_receipt; inspect scheduler before retry")
    record.update(job_id=str(job_id), submission_state="submitted")
    checkpoint(root, state, manager)
    return record["job_id"]


def submit_batches(root, state, manager, io, batches, manifest, *, scripts=None, exclude_nodes=()):
    from phase_agent.tools.slurm.job_arrays import array_groups, array_script

    for batch in batches:
        check_submission_receipt(batch)
    pending = [b for b in batches if not b.get("job_id")]
    paths = [scripts[b["batch_id"]] if scripts else b["script_path"] for b in pending]
    groups = array_groups((i, path, pending[i].get("stage")) for i, path in enumerate(paths))
    phase = state["relax_mc_remote"]["phase"]
    label = f"{manifest['bundle_id']}-wave{phase}"
    for indices in groups:
        if len(indices) == 1:
            i = indices[0]
            submit_once(root, state, manager, io, pending[i], paths[i], exclude_nodes=exclude_nodes)
            continue
        entry = array_script(root, [paths[i] for i in indices], label)
        for index, i in enumerate(indices, 1):
            pending[i].update(array_index=index, array_name=entry.stem, submission_state="submitting")
        checkpoint(root, state, manager)
        parent = str(io.submit(entry, exclude_nodes=exclude_nodes) if exclude_nodes else io.submit(entry))
        if not parent.isdigit():
            raise ValueError("invalid_sbatch_receipt; inspect scheduler before retry")
        for i in indices:
            batch = pending[i]
            batch.update(array_job_id=parent, job_id=f"{parent}_{batch['array_index']}",
                         submission_state="submitted")
        checkpoint(root, state, manager)


def _balanced_batch_sizes(state, profiles, sizes):
    """Balance Relax only. MC keeps its configured size, including with a partition pool."""
    from phase_agent.tools.remote.batch_runner import _upload_eligible

    result = dict(sizes)
    stage = "relax_and_feature"
    count = sum(
        t.get("stage") == stage and _upload_eligible(state, t) for t in state.get("tasks") or []
    )
    if count >= 2 and gpu_profile(profiles, stage).get("partition_pool"):
        result[stage] = balanced_batch_size(count, int(result.get(stage, 100)))
    return result


def _wave_gpu_profile(profiles, stage, existing_batches):
    profile = deepcopy(gpu_profile(profiles, stage))
    pool = profile.pop("partition_pool", None)
    if pool is None:
        return profile
    if (
        not isinstance(pool, list)
        or not 1 <= len(pool) <= 2
        or any(not isinstance(p, str) or not p.strip() for p in pool)
        or len(set(pool)) != len(pool)
    ):
        raise ValueError("gpu_partition_pool_requires_one_or_two_distinct_partitions")
    counts = {p: 0 for p in pool}
    for batch in existing_batches:
        if batch.get("stage") == stage and not batch.get("relax_mc_wave_done"):
            partition = batch.get("gpu_partition")
            if partition in counts:
                counts[partition] += len(batch.get("task_ids") or [])
    profile["slurm_options"]["partition"] = min(pool, key=counts.get)
    return profile


def _share_wave_time(workers):
    """Give freshly rendered shards the longest estimate in their stage and partition."""
    from phase_agent.tools.remote.slurm_walltime import apply_slurm_time

    for shards in workers.values():
        longest = max(
            (time for _, time in shards), key=lambda t: tuple(map(int, t.split(":")))
        )
        for path, estimate in shards:
            if estimate != longest:
                text = apply_slurm_time(path.read_text(encoding="utf8"), longest, overwrite=True)
                path.write_text(text, encoding="utf8", newline="\n")


def prepare_wave(root, state, manager, manifest):
    workers = {}
    check_profiles(manifest["stage_profiles"])
    config = manifest["config"]
    runner = ManualUploadBatchRunner(
        Path(root) / "jobs",
        worker_command=config["supercomputer"]["worker"]["command"],
        stage_batch_sizes=_balanced_batch_sizes(
            state, manifest["stage_profiles"], config["supercomputer"]["batch_sizes"]
        ),
        stage_profiles=manifest["stage_profiles"],
        task_preparer=create_mlip_task_preparer(manager, manifest["phase_references"], config),
    )
    while True:
        prepared = runner.prepare(state, _defer_archive=True)
        state = prepared["state"]
        if prepared["status"] == "no_tasks":
            break
        batch = state["slurm_batches"][-1]
        batch_dir = Path(batch["upload_directory"])
        stage = next(t["stage"] for t in state["tasks"] if t["task_id"] == batch["task_ids"][0])
        profile = _wave_gpu_profile(manifest["stage_profiles"], stage, state["slurm_batches"][:-1])
        command = (
            python_environment(root)
            + f"cd -- {shlex.quote(str(batch_dir))}\npython3 run_mlip_batch.py"
        )
        Path(batch["script_path"]).write_text(
            script(
                profile,
                command,
                name=manifest["bundle_id"] + "-" + batch["batch_id"],
                walltime=batch.get("estimated_walltime"),
            ),
            encoding="utf-8",
            newline="\n",
        )
        if gpu_profile(manifest["stage_profiles"], stage).get("partition_pool") is not None:
            batch["gpu_partition"] = profile["slurm_options"]["partition"]
            batch["stage"] = stage
        options = profile["slurm_options"]
        if batch.get("estimated_walltime") and not options.get("time"):
            workers.setdefault((stage, options.get("partition")), []).append(
                (Path(batch["script_path"]), batch["estimated_walltime"])
            )
        checkpoint(root, state, manager)
    _share_wave_time(workers)
    # Validate every unsubmitted child before the first intent, including resumed runs.
    for row in state.get("slurm_batches") or []:
        if not row.get("relax_mc_wave_done") and not row.get("job_id"):
            inspect_job(Path(row["script_path"]).read_bytes())
    preflight_models(
        Path(root),
        [
            Path(row["script_path"]).relative_to(root).as_posix()
            for row in state.get("slurm_batches") or []
        ],
    )
    return state, runner


def execute_allocated_mc(batch, state, manager):
    """Execute one prepared MC shard inside the existing GPU allocation."""
    import os
    from phase_agent.tools.remote.run_mlip_batch import _run_mlip_batch
    from phase_agent.tools.remote.run_single_task import run_single_task
    from phase_agent.science.mlip.slurm_executor import execute_mlip_task

    path = Path(batch["upload_directory"]) / "manifest.json"
    expected = {row["task_id"] for row in state["tasks"] if row["stage"] == "deep_search"}
    ids = [row["task_id"] for row in read(path)]
    if not ids or ids != batch["task_ids"] or not set(ids) <= expected:
        raise ValueError("allocated_mc_scope_mismatch")
    batch["job_id"] = os.environ["SLURM_JOB_ID"]
    print("MC", batch["batch_id"], len(ids), flush=True)
    failures = _run_mlip_batch(
        path, inprocess=(run_single_task, execute_mlip_task), archive_results=False
    )
    if failures:
        print("MC worker failures", failures, flush=True)


def wave(
    root,
    state,
    manager,
    manifest,
    io,
    *,
    batch_executor=None,
    poll_seconds=30,
    max_wait_seconds=604800,
):
    state, runner = prepare_wave(root, state, manager, manifest)
    if batch_executor is not None:
        results = []
        for batch in state.get("slurm_batches") or []:
            if batch.get("relax_mc_wave_done"):
                continue
            results.extend(batch_executor(batch, state, manager) or [])
            batch["relax_mc_wave_done"] = True
        if batch_executor is execute_allocated_mc:
            results = runner.collect_results(state)
        return state, results
    deadline = time.monotonic() + max_wait_seconds
    pending = [row for row in state.get("slurm_batches") or [] if not row.get("relax_mc_wave_done")]
    concurrency = manifest["workload"]["max_concurrent_jobs"]
    if manifest["workload"].get("submission_policy") == "whole_wave":
        # Missing marker preserves legacy packages' original submission limit.
        concurrency = len(pending)
    collected = {}
    while pending:
        results = runner.collect_results(state)
        collected.update({r["task_id"]: r for r in results})
        for batch in pending:
            if set(batch["task_ids"]) <= set(collected):
                batch["relax_mc_wave_done"] = True
        pending = [row for row in pending if not row.get("relax_mc_wave_done")]
        for batch in pending:
            check_submission_receipt(batch)
        active_ids = io.active([row["job_id"] for row in pending if row.get("job_id")])
        available = max(0, concurrency - len(active_ids))
        ready = [b for b in pending if not b.get("job_id")][:available]
        for batch in pending:
            if batch.get("job_id") and batch["job_id"] not in active_ids:
                collected.update({r["task_id"]: r for r in runner.collect_results(state)})
                absent = set(batch["task_ids"]) - set(collected)
                if absent:
                    batch["missing_receipt_polls"] = batch.get("missing_receipt_polls", 0) + 1
                    if batch["missing_receipt_polls"] < 3:
                        continue
                if absent:
                    from phase_agent.tools.relax_mc_batch.failure_diagnostics import (
                        record_remote_diagnostics,
                    )

                    record_remote_diagnostics(
                        root,
                        state,
                        list(collected.values()),
                        absent,
                        getattr(runner, "last_collection_report", {}),
                        io,
                    )
                    checkpoint(root, state, manager)
                    raise RuntimeError(
                        "remote_results_unverified; see return_diagnostics.json; no resubmission"
                    )
                batch["relax_mc_wave_done"] = True
        if ready:
            submit_batches(root, state, manager, io, ready, manifest)
        pending = [row for row in pending if not row.get("relax_mc_wave_done")]
        if pending:
            if time.monotonic() > deadline:
                raise TimeoutError(
                    "remote_wait_timeout; existing jobs retained, resume after inspection"
                )
            time.sleep(poll_seconds)
    if any(r.get("status") in {"failed", "timeout", "cancelled"} for r in collected.values()):
        from phase_agent.tools.relax_mc_batch.failure_diagnostics import record_remote_diagnostics

        record_remote_diagnostics(
            root,
            state,
            list(collected.values()),
            [],
            getattr(runner, "last_collection_report", {}),
            io,
        )
    return state, list(collected.values())


def completion_outcome(state, status, reason=None):
    if status == "completed":
        from phase_agent.tools.relax_mc_batch.failure_diagnostics import unverified_task_ids

        if unverified_task_ids(state):
            return (
                "paused",
                "remote_results_unverified; inspect return_diagnostics.json; no resubmission",
            )
        if any(
            t.get("status") in {"failed", "timeout", "cancelled"} for t in state.get("tasks") or []
        ):
            return "partial", reason or "verified_task_failures_require_review; no resubmission"
    return status, reason


def publish(root, state, manifest, status, reason=None):
    root = Path(root)
    from phase_agent.tools.relax_mc_batch.failure_diagnostics import (
        record_remote_diagnostics,
        compact_diagnostics,
    )

    diagnostic = (state.get("relax_mc_remote") or {}).get("failure_diagnostics")
    if diagnostic is None:
        from phase_agent.tools.relax_mc_batch.failure_diagnostics import unverified_task_ids

        diagnostic = record_remote_diagnostics(
            root, state, state.get("tasks") or [], unverified_task_ids(state), {}, None
        )
    diagnostic = {
        **deepcopy(diagnostic),
        **{
            key: manifest[key]
            for key in ("bundle_id", "plan_checksum", "model_version", "config_version")
        },
    }
    if reason and (root / "failure.json").is_file():
        failure = read(root / "failure.json")
        diagnostic["controller"] = {
            "origin": "remote_controller",
            "error": reason[:2048],
            "traceback": str(failure.get("traceback") or "")[-4096:],
        }
    write(root / "return_diagnostics.json", diagnostic)
    write(
        root / "result_summary.json",
        {
            "bundle_id": manifest["bundle_id"],
            "plan_checksum": manifest["plan_checksum"],
            "model_version": manifest["model_version"],
            "config_version": manifest["config_version"],
            "status": status,
            "reason": reason,
            "diagnostics": compact_diagnostics(diagnostic, "return_diagnostics.json"),
            "task_count": len(state.get("tasks") or []),
            "gpu_job_count": len(
                {row.get("job_id") or row["batch_id"] for row in state.get("slurm_batches") or []}
            ),
            "recovered_relax": (state.get("relax_mc_remote") or {}).get("recovered_relax"),
            "completed_mc_waves": (state.get("relax_mc_remote") or {}).get(
                "completed_mc_waves", []
            ),
            "failed_task_ids": [
                r["task_id"] for r in state.get("tasks") or [] if r.get("status") == "failed"
            ],
        },
    )
    # Keep full remote checkpoints in place for resumption; publish only the
    # importer contract and scientifically referenced artifacts.
    from phase_agent.tools.relax_mc_batch.return_payload import compact_state, result_files
    from phase_agent.science.qbc.remote_dft_sampling import (
        DEFAULT_SAMPLE_TARGET,
        run_remote_dft_sampling,
    )
    import json

    mlip_diagram = (state.get("phase_diagrams") or {}).get("mlip") or {}
    if status in {"completed", "partial"} and mlip_diagram.get("status") == "completed":
        sampling_out = run_remote_dft_sampling(
            root,
            state,
            manifest,
            target=int(manifest.get("dft_sample_target", DEFAULT_SAMPLE_TARGET)),
            seed=int(manifest.get("seed", 0)),
        )
        dft_params = (manifest.get("config") or {}).get("dft") or {}
        if manifest.get("prepare_dft_on_remote") and sampling_out.get("selected"):
            from phase_agent.tools.remote.remote_dft_materializer import (
                materialize_remote_dft_batch,
                prepare_remote_dft_manifest_bundle,
            )

            dft_tasks = [
                {
                    "task_id": f"DFT-{idx:04d}",
                    "structure_id": row.get("structure_id") or row.get("candidate_id"),
                    "batch_id": manifest.get("bundle_id"),
                    "config_version": manifest.get("config_version"),
                    "task_key": f"{manifest.get('bundle_id')}:{row['structure_sha256']}:DFT_SINGLE_POINT",
                    "stage": "dft_single_point",
                    "structure_path": str(root / row["structure_path"]),
                    "input_structure_sha256": row["structure_sha256"],
                    "parameters": dft_params.get("parameters") or {},
                    "model_version": manifest.get("model_version"),
                }
                for idx, row in enumerate(sampling_out["selected"])
            ]
            prep = prepare_remote_dft_manifest_bundle(
                dft_tasks,
                root / "dft_prep",
                system_config=(manifest.get("config") or {}).get("system_config"),
            )
            mat = materialize_remote_dft_batch(prep["manifest_path"], root / "dft_jobs")
            write(root / "remote_dft_materialization.json", mat)
        try:
            from phase_agent.analysis.phase.phase_quality_reports import get_phase_quality_report

            if state.get("phase_records"):
                quality_report = get_phase_quality_report(state, write=False)
                write(root / "remote_phase_quality_report.json", quality_report)
        except (ImportError, ValueError, KeyError, TypeError, OSError):
            pass

    candidates = candidate_pool(state)
    files = [
        root / name
        for name in (
            "workflow_state.json",
            "result_summary.json",
            "candidate_pool.json",
            "return_diagnostics.json",
        )
    ]
    if (root / "failure.json").is_file():
        files.append(root / "failure.json")
    if (root / "scheduler_diagnostics.json").is_file():
        files.append(root / "scheduler_diagnostics.json")
    files.extend(result_files(root, state, candidates))
    write(root / "candidate_pool.json", rebase(candidates, root, portable=True))
    payload = json.dumps(
        rebase(compact_state(state), root, portable=True),
        ensure_ascii=False,
        allow_nan=False,
        default=str,
    ).encode("utf-8")
    return create_bundle(
        root, files, root / "results.zip", kind="results", payloads={"workflow_state.json": payload}
    )


def validate_frozen_inputs(root):
    from concurrent.futures import ThreadPoolExecutor

    root = Path(root).resolve()
    rows = read(root / "transfer_manifest.json")["files"]
    # Deep GPFS resolve() calls dominate startup; resolve each shared directory
    # once while retaining every file's containment and SHA256 checks.
    parents = {str((root / row["path"]).parent) for row in rows}
    with ThreadPoolExecutor(max_workers=8) as pool:
        resolved = dict(zip(parents, pool.map(lambda p: Path(p).resolve(), parents)))

        def validate(row):
            source = root / row["path"]
            path = resolved[str(source.parent)] / source.name
            if path.is_symlink():
                path = path.resolve()
            if (
                not path.is_relative_to(root)
                or not path.is_file()
                or file_checksum(path) != row["sha256"]
            ):
                raise ValueError("input_package_integrity_failed; no jobs submitted")

        list(pool.map(validate, rows))


def run_batch(
    root,
    *,
    submit=False,
    dry_run=False,
    io=None,
    batch_executor=None,
    poll_seconds=30,
    phase=None,
    recollect_final=False,
):
    root = Path(root).resolve()
    manifest = rebase(read(root / "batch.json"), root)
    if dry_run or not submit:
        return {
            "status": "planned_only",
            "submitted": False,
            "workload": manifest["workload"],
        }
    validate_frozen_inputs(root)
    if phase in (None, 0) and batch_executor is None and not recollect_final:
        mlip = (manifest.get("config") or {}).get("mlip") or {}
        if str(mlip.get("framework") or "mace").lower() == "mace":
            from phase_agent.science.mlip.mace_worker import preflight_mace_relax

            try:
                preflight_mace_relax()
            except (ImportError, TypeError, ValueError) as error:
                raise RuntimeError(f"mace_relax_backend_preflight_failed: {error}") from error
    if (
        manifest["workload"].get("submission_policy") == "phase_dependencies"
        and batch_executor is None
    ):
        from phase_agent.tools.relax_mc_batch.dependencies import advance

        return advance(
            root, manifest, io or SlurmIO(), phase=phase, recollect_final=recollect_final
        )
    if recollect_final:
        raise ValueError("recollect_final_requires_phase_dependencies")
    return run_waves(root, manifest, io, batch_executor, poll_seconds)


def run_waves(root, manifest, io, batch_executor, poll_seconds):
    with _archive_lock(root):
        state_file = root / "workflow_state.json"
        state = (
            rebase(read(state_file), root)
            if state_file.is_file()
            else deepcopy(manifest["initial_state"])
        )
        data = (
            rebase(read(root / "manager_checkpoint.json"), root)
            if (root / "manager_checkpoint.json").exists()
            else manifest["manager"]
        )
        manager = PhaseDataManager(data["boundary"], data.get("system_config"))
        manager.data = data
        meta = state.setdefault("relax_mc_remote", {"phase": 0, "completed_mc_waves": []})
        if meta.get("status") in {"completed", "paused", "partial"}:
            return {
                "status": meta["status"],
                "archive": str(root / "results.zip"),
                "submitted": False,
            }
        meta["status"] = "running"
        status, reason = "completed", None
        try:
            for phase in range(int(meta["phase"]), 4):
                if phase:
                    if not any(t.get("status") == "pending" for t in state["tasks"]):
                        plan = next_mc(state, manager, manifest, root, phase - 1)
                        state = plan["state"]
                        if not plan["actions"]:
                            status = (
                                "paused"
                                if plan["status"]
                                in {
                                    "phase_diagram_unavailable",
                                    "tasks_in_progress",
                                }
                                else "completed"
                            )
                            reason = plan.get("reason", plan["status"])
                            break
                expected = {
                    t["task_id"]
                    for t in state["tasks"]
                    if t.get("status") in {"pending", "running"}
                }
                state, results = wave(
                    root,
                    state,
                    manager,
                    manifest,
                    io or SlurmIO(),
                    batch_executor=batch_executor,
                    poll_seconds=poll_seconds,
                )
                state = feedback(
                    state,
                    results,
                    manager,
                    manifest["phase_references"],
                    root,
                    manifest["model_version"],
                )
                from phase_agent.tools.relax_mc_batch.failure_diagnostics import (
                    unverified_task_ids,
                    record_remote_diagnostics,
                )

                unverified = unverified_task_ids(state, expected)
                if unverified:
                    for batch in state.get("slurm_batches") or []:
                        if unverified.intersection(batch.get("task_ids") or []):
                            batch.pop("relax_mc_wave_done", None)
                    record_remote_diagnostics(root, state, results, unverified, {}, io)
                    status, reason = (
                        "paused",
                        "remote_results_unverified; inspect return_diagnostics.json; no resubmission",
                    )
                    checkpoint(root, state, manager)
                    break
                if any(row.get("status") != "completed" for row in results):
                    status, reason = (
                        "paused",
                        "Phase failures require inspection; no automatic resubmission",
                    )
                    checkpoint(root, state, manager)
                    break
                meta = state["relax_mc_remote"]
                if phase:
                    meta["completed_mc_waves"].append(phase - 1)
                meta["phase"] = phase + 1
                checkpoint(root, state, manager)
        except Exception as error:
            status, reason = "failed", f"{type(error).__name__}: {error}"
            write(
                root / "failure.json",
                {"reason": reason, "traceback": traceback.format_exc()},
            )
            # wave checkpoints submission intents/receipts before returning. Never
            # overwrite them with the caller's older copy after an exception.
            if state_file.is_file():
                state = rebase(read(state_file), root)
        status, reason = completion_outcome(state, status, reason)
        state["relax_mc_remote"]["status"] = status
        checkpoint(root, state, manager)
        try:
            archive = publish(root, state, manifest, status, reason)
        except (RuntimeError, ValueError) as error:
            if not str(error).startswith("remote_dft_sampling_"):
                raise
            status, reason = "failed", str(error)
            state["relax_mc_remote"]["status"] = status
            write(root / "failure.json", {"reason": reason, "traceback": traceback.format_exc()})
            checkpoint(root, state, manager)
            archive = publish(root, state, manifest, status, reason)
        return {
            "status": status,
            "reason": reason,
            "archive": archive,
            "submitted": True,
        }
