"""Import externally completed Relax-MC as a project-scoped trial."""

from gzip import GzipFile
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path, PurePosixPath
import re
from shutil import copyfile
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from filelock import FileLock

from phase_agent.tools.remote.transfer_bundle import checksum, local_path
from phase_agent.tools.step_runner.file_protocol import write_json


def _catalog(runtime_config):
    return Path(runtime_config).resolve().parent / "analysis_outputs" / "relax_mc_trials"


def _load(path):
    return json.loads(local_path(path).read_text(encoding="utf-8-sig"))


def _summary(record):
    return {key: value for key, value in record.items() if key not in {"tasks", "candidates"}}


def read_trials(runtime_config, *, trial_id=None, include_candidates=False):
    root = _catalog(runtime_config)
    if trial_id is None:
        if include_candidates:
            raise ValueError("trial_id required to read candidates")
        return [
            _summary(_load(path))
            for path in sorted(local_path(root).glob("relax-mc-trial-*/trial.json"))
        ]
    if not re.fullmatch(r"relax-mc-trial-[0-9a-f]{16}", trial_id):
        raise ValueError("invalid Relax-MC trial ID")
    record = _load(root / trial_id / "trial.json")
    return record if include_candidates else _summary(record)


def _members(archive):
    files = archive.infolist()
    if (
        len(files) > 5000
        or any(info.file_size > 16 * 1024**2 for info in files)
        or sum(info.file_size for info in files) > 128 * 1024**2
        or len(set(archive.namelist())) != len(files)
    ):
        raise ValueError("invalid Relax-MC archive size or inventory")
    return set(archive.namelist())


def _scheduler(rows, count):
    assignments = {}
    parents = set()
    for line in rows:
        raw, job, partition, state, code = line.split("|")
        match = re.fullmatch(r"(\d+)_(\d+)", job)
        if not match or not raw.isdecimal() or state != "COMPLETED" or code != "0:0":
            raise ValueError(f"invalid Slurm terminal receipt: {line}")
        parent, index = match[1], int(match[2])
        if index in assignments:
            raise ValueError(f"duplicate Slurm receipt for index {index}")
        assignments[index] = {"job": job, "partition": partition, "state": state, "exit_code": code}
        parents.add(parent)
    if set(assignments) != set(range(count)):
        raise ValueError("Slurm receipts do not cover every trial index")
    return assignments, sorted(parents)


def _collect_result(archive, dest, target, task, config, remote):
    index, branch = task["index"], task["branch_id"]
    run = f"runs/{index:02d}_{branch}"
    result_name = f"{run}/result.json"
    pool_name = f"{run}/pool/pool_summary.json.gz"
    result = json.loads(archive.read(result_name))
    with archive.open(pool_name) as stream:
        with GzipFile(fileobj=stream) as pool:
            raw_pool = pool.read(16 * 1024**2 + 1)
    if len(raw_pool) > 16 * 1024**2:
        raise ValueError(f"oversize pool summary for task {index}")
    rows = json.loads(raw_pool)
    steps = result["actual_mc_steps"]
    if (
        result.get("status") != "completed"
        or result.get("segment_complete") is not True
        or result.get("feature_difference_threshold") != config["feature_difference_threshold"]
        or type(steps) is not int
        or not 0 <= steps <= config["max_steps"]
        or not 1 <= len(rows) <= config["pool_size"]
        or rows != result["pool_summary"]
    ):
        raise ValueError(f"incomplete trial result for task {index}")
    used = {result_name, pool_name}
    candidates = []
    folder = Path("structures") / f"{index:02d}_{branch}"
    (dest / folder).mkdir(parents=True)
    for rank, candidate in enumerate(rows):
        filename = candidate["structure_file"]
        member = f"{run}/pool/{filename}"
        step = candidate["step"]
        energy = candidate["energy_main_model_per_atom"]
        if (
            rank != candidate["rank"]
            or not re.fullmatch(r"rank_\d+_step_\d+\.vasp", filename)
            or member in used
            or type(step) is not int
            or not 0 <= step <= steps
            or not isfinite(energy)
        ):
            raise ValueError(f"invalid trial candidate for task {index}")
        structure = archive.read(member)
        if not structure:
            raise ValueError(f"empty trial candidate for task {index}")
        used.add(member)
        relative = folder / filename
        (dest / relative).write_bytes(structure)
        candidates.append(
            {
                "candidate_id": f"{target.name}:{index:02d}:{rank:03d}",
                "branch_id": branch,
                "seed_task_id": task["task_id"],
                "seed_phase": task["phase"],
                "x_Na": task["x_na"],
                "rank": rank,
                "mc_step": step,
                "energy_eV_atom": energy,
                "structure_check": candidate["structure_check"]["status"],
                "sha256": sha256(structure).hexdigest(),
                "structure_path": str(target / relative),
                "source_archive_member": member,
            }
        )
    best = candidates[0]
    if (
        result["structure_path"] != str(remote / best["source_archive_member"])
        or best["sha256"] != result["structure_checksum"]
    ):
        raise ValueError(f"best structure checksum or source mismatch for task {index}")
    return used, candidates, steps


def import_trial(
    runtime_config,
    *,
    archive_path,
    model_path,
    refresh_report_path,
    remote_workdir,
    archive_sha256,
    tasks_sha256,
    model_sha256,
    scheduler_rows,
):
    runtime = Path(runtime_config).resolve()
    config = _load(runtime)
    ledger_path = (runtime.parent / config["ledger_path"]).resolve()
    if not ledger_path.is_relative_to(runtime.parent):
        raise ValueError("trial requires a project-local ledger")
    branches = _load(ledger_path)["branches"]
    source, model, refresh = (
        Path(p).resolve() for p in (archive_path, model_path, refresh_report_path)
    )
    remote = PurePosixPath(remote_workdir)
    if not remote.is_absolute() or ".." in remote.parts:
        raise ValueError("absolute remote workdir required")
    if source.stat().st_size > 32 * 1024**2 or checksum(source) != archive_sha256:
        raise ValueError("Relax-MC archive size or SHA-256 mismatch")
    if checksum(model) != model_sha256:
        raise ValueError("Relax-MC model SHA-256 mismatch")
    report = _load(refresh)
    refresh_sha = checksum(refresh)
    trial_id = "relax-mc-trial-" + archive_sha256[:16]
    root = _catalog(runtime)
    target = root / trial_id
    local_path(root).mkdir(parents=True, exist_ok=True)
    with (
        FileLock(str(local_path(root / ".import.lock")), timeout=15),
        TemporaryDirectory(dir=local_path(root)) as temp,
    ):
        dest = Path(temp) / "trial"
        dest.mkdir()
        frozen = dest / "results.zip"
        copyfile(source, frozen)
        if checksum(frozen) != archive_sha256:
            raise ValueError("Relax-MC archive changed during import")
        with ZipFile(frozen) as archive:
            inventory = _members(archive)
            raw_config = archive.read("tasks.json")
            run_config = json.loads(raw_config)
            if (
                sha256(raw_config).hexdigest() != tasks_sha256
                or run_config["sha256"] != model_sha256
                or not str(run_config["model"]).startswith("/")
                or not run_config["head"]
                or run_config["dtype"] not in {"float32", "float64"}
            ):
                raise ValueError("Relax-MC task or model identity mismatch")
            tasks = run_config["tasks"]
            if not tasks or [t["index"] for t in tasks] != list(range(len(tasks))):
                raise ValueError("invalid Relax-MC task order")
            assignments, jobs = _scheduler(scheduler_rows, len(tasks))
            candidates, completed = [], []
            used = {"tasks.json"}
            for task in tasks:
                branch, index = task["branch_id"], task["index"]
                if branch not in branches or not re.fullmatch(r"B-[0-9a-f]+", branch):
                    raise ValueError(f"unknown project branch {branch}")
                members, rows, steps = _collect_result(
                    archive, dest, target, task, run_config, remote
                )
                used.update(members)
                candidates.extend(rows)
                completed.append(
                    {
                        **task,
                        "slurm": assignments[index],
                        "steps": steps,
                        "candidate_count": len(rows),
                    }
                )
            if inventory != used:
                raise ValueError("unexpected Relax-MC archive members")
        copyfile(refresh, dest / "refresh_report.json")
        if checksum(dest / "refresh_report.json") != refresh_sha:
            raise ValueError("refresh report changed during import")
        record = {
            "trial_id": trial_id,
            "status": "registered",
            "scope": "experimental",
            "project": runtime.parent.name,
            "model": {
                "sha256": model_sha256,
                "local_path": str(model),
                "remote_path": run_config["model"],
                "head": run_config["head"],
                "dtype": run_config["dtype"],
            },
            "energy_basis_id": f"mace:{model_sha256}:{run_config['head']}:{run_config['dtype']}",
            "scheduler": {
                "cluster": "BJ-HPC",
                "array_job_ids": jobs,
                "remote_workdir": str(remote),
            },
            "archive_sha256": archive_sha256,
            "tasks_sha256": tasks_sha256,
            "refresh": {
                "source": str(target / "refresh_report.json"),
                "sha256": refresh_sha,
                **{
                    key: report[key]
                    for key in (
                        "threshold",
                        "checked",
                        "extrapolation_failures",
                        "checked_relaxed",
                        "hull_status",
                    )
                },
            },
            "archive_path": str(target / "results.zip"),
            "record_path": str(target / "trial.json"),
            "trial_task_count": len(completed),
            "candidate_count": len(candidates),
            "mc_steps": sum(t["steps"] for t in completed),
            "mc_feature_difference_threshold": run_config["feature_difference_threshold"],
            "tasks": completed,
            "candidates": candidates,
        }
        if local_path(target).exists():
            if (
                _load(target / "trial.json") != record
                or checksum(local_path(target / "results.zip")) != archive_sha256
            ):
                raise ValueError("registered trial conflicts with supplied evidence")
            return {**_summary(record), "status": "already_registered"}
        write_json(dest / "trial.json", record)
        dest.rename(local_path(target))
        return _summary(record)
