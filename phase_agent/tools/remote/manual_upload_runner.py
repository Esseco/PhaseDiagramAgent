"""Portable task export for explicit, manual supercomputer upload."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

from phase_agent.tools.remote.batch_runner import RemoteBatchRunner, _compatibility
from phase_agent.tools.remote.write_unix_shell_script import write_unix_shell_script


class ManualUploadBatchRunner(RemoteBatchRunner):
    """Group compatible MLIP tasks per job; keep DFT at one task per job."""

    def _select(self, state, tasks):
        tasks = self._scope_tasks(tasks)
        selected = super()._select(state, tasks)
        if not selected:
            return selected
        first = selected[0]
        if first.get("stage") == "relax_and_feature":
            return selected  # Branch is not a job boundary for compatible MLIP tasks.
        if first.get("stage") in {"dft_single_point", "dft_relax"} or not first.get("branch_id"):
            return (
                selected[:1]
                if first.get("stage") in {"dft_single_point", "dft_relax"}
                else selected
            )
        # Avoid splitting a branch's initial states across two jobs when the
        # configured capacity cuts through its final group.
        last_branch = selected[-1].get("branch_id")
        if last_branch and any(task.get("branch_id") != last_branch for task in selected):
            selected_ids = {task["task_id"] for task in selected}
            reservations = state.get("budget_reservations") or {}
            remaining_same_branch = any(
                task.get("branch_id") == last_branch
                and task.get("task_id") not in selected_ids
                and task.get("status") == "pending"
                and not task.get("slurm_batch_id")
                and _compatibility(task) == _compatibility(first)
                and (reservations.get(task.get("task_key")) or {}).get("status")
                in {"reserved", "submitted"}
                for task in tasks
            )
            if remaining_same_branch:
                selected = [task for task in selected if task.get("branch_id") != last_branch]
        return selected

    def _script(self, batch_id, count, stage):
        return "# Generated transiently; manual tasks use their own GPU.sh.\n"

    def prepare(self, state, *, _owned=False, _defer_index=False, _defer_archive=False):
        selected = self._select(state, state.get("tasks") or [])
        if selected and selected[0].get("stage") not in {
            "dft_single_point",
            "dft_relax",
        }:
            if self.task_preparer is None:
                raise ValueError("MLIP task_preparer 未配置，不能生成可运行任务")
            _executor_reference(self.worker_command)
        from phase_agent.tools.remote.prepare_options import supported_prepare_options

        prepare = super().prepare
        options = supported_prepare_options(prepare, _owned=_owned, _defer_index=_defer_index)
        result = prepare(state, **options)
        batch = result.get("batch")
        if result.get("status") != "prepared" or not batch:
            return result
        directory = Path(batch["manifest_path"]).parent
        manifest = json.loads(Path(batch["manifest_path"]).read_text(encoding="utf-8"))
        task_directories = []
        mlip_batch = manifest[0]["stage"] not in {"dft_single_point", "dft_relax"}
        for entry in manifest:
            task_directory = directory / Path(entry["input_path"]).parent
            task_directories.append(str(task_directory))
            stage = entry["stage"]
            template = Path(__file__).with_name(
                "vasp_gpu_template.sh"
                if stage in {"dft_single_point", "dft_relax"}
                else "mlip_gpu_template.sh"
            )
            if stage in {"dft_single_point", "dft_relax"}:
                _portable_transfer_worker(task_directory, "finalize_vasp", "_handoff_finalize_vasp")
                workflow = task_directory / "workflow.py"
                if workflow.is_file():
                    workflow.write_text(
                        workflow.read_text(encoding="utf-8").replace(
                            "from phase_agent.tools.remote.finalize_vasp import finalize_vasp",
                            "from _handoff_finalize_vasp import finalize_vasp",
                        ),
                        encoding="utf-8",
                    )
                if json.loads((task_directory / "task.json").read_text(encoding="utf-8")).get(
                    "atomate", {}
                ).get("backend") in {
                    "pycode_atomate2_relax",
                    "pycode_atomate2_static",
                }:
                    write_unix_shell_script(
                        task_directory / "GPU.sh",
                        (task_directory / "submit_gpu.sh").read_text(encoding="utf-8"),
                    )
                    continue
                missing = [
                    name
                    for name in ("POSCAR", "INCAR", "KPOINTS", "POTCAR")
                    if not (task_directory / name).is_file()
                ]
                if missing:
                    raise RuntimeError(f"atomate 未在 DFT 任务目录生成输入文件：{missing}")
            if not mlip_batch:
                job_name = _slurm_job_name(stage, entry["task_id"])
                script = _render_job_name(template.read_text(encoding="utf-8"), job_name)
                vasp_command = 'mpirun -np "${SLURM_NTASKS:?}" vasp_std'
                if script.count(vasp_command) != 1:
                    raise ValueError("DFT GPU 模板必须恰有一处 VASP 入口")
                script = script.replace(
                    vasp_command,
                    'cd "${SLURM_SUBMIT_DIR:-.}"\n'
                    "export PHASE_TASK_STARTED_EPOCH=$(date +%s)\n"
                    "set +e\n" + vasp_command + "\nvasp_exit_code=$?\nset -e\n"
                    "/data/home/lichaoyue/.conda/envs/mace/bin/python _handoff_finalize_vasp.py "
                    '--directory . --exit-code "$vasp_exit_code"',
                )
                write_unix_shell_script(task_directory / "GPU.sh", script)
        if mlip_batch:
            if any(entry["stage"] == "deep_search" for entry in manifest):
                _bundle_mc_backend(directory)
            _portable_transfer_worker(directory, "run_mlip_batch", "_handoff_mlip_batch")
            executor = _executor_reference(self.worker_command)
            task_parameters = [
                json.loads((directory / entry["input_path"]).read_text(encoding="utf8")).get(
                    "parameters"
                )
                or {}
                for entry in manifest
            ]
            inline_refresh = any(
                p.get("refresh_force_threshold") is not None for p in task_parameters
            )
            custom_refresh = any(
                p.get("model_refresh_operation") and (
                    p.get("feature_difference_threshold") in (30.0, 500.0, 1000.0)
                    or p.get("refresh_feature_mode") == "record_only"
                )
                for p in task_parameters
            )
            energy_repair = _needs_energy_repair_worker(directory, manifest)
            pure_refresh = False
            if (
                inline_refresh
                or custom_refresh
                or energy_repair
                or _needs_scoped_mc_worker(directory, manifest)
            ):
                executor = "_handoff_refresh_executor:execute_mlip_task"
                from phase_agent.science.mlip import slurm_executor, mace_worker, refresh_inline

                executor_source = (
                    Path(slurm_executor.__file__)
                    .read_text(encoding="utf8")
                    .replace(
                        "from phase_agent.science.mlip.mace_worker import ",
                        "from _handoff_refresh_worker import ",
                    )
                )
                worker_source = (
                    Path(mace_worker.__file__)
                    .read_text(encoding="utf8")
                    .replace(
                        "from phase_agent.science.mlip.refresh_inline import run_inline_refresh",
                        "from _handoff_refresh_inline import run_inline_refresh",
                    )
                )
                record_only = any(p.get("refresh_feature_mode") == "record_only" for p in task_parameters)
                if record_only:
                    from phase_agent.science.mlip import mace_collapse_monitor

                    worker_source = worker_source.replace(
                        "from phase_agent.science.mlip.mace_collapse_monitor import ",
                        "from _handoff_refresh_monitor import ",
                    )
                if energy_repair:
                    from phase_agent.science.mlip import predict_structure

                    worker_source = worker_source.replace(
                        "from phase_agent.science.mlip.predict_structure import predict_structure",
                        "from _handoff_energy_predict import predict_structure",
                    )
                # The in-process pure-prediction runner loads the executor once
                # from the first task. Other paths still need per-task helpers.
                refresh_tasks = (
                    [
                        json.loads((directory / entry["input_path"]).read_text(encoding="utf8"))
                        for entry in manifest
                    ]
                    if inline_refresh
                    else []
                )
                pure_refresh = (
                    bool(refresh_tasks)
                    and not energy_repair
                    and all(
                        (task.get("worker_job") or {}).get("operation") == "predict"
                        and (task.get("parameters") or {}).get("model_refresh_operation")
                        == "predict"
                        for task in refresh_tasks
                    )
                )
                helper_entries = manifest[:1] if pure_refresh else manifest
                for entry in helper_entries:
                    task_directory = directory / Path(entry["input_path"]).parent
                    if energy_repair:
                        (task_directory / "_handoff_energy_predict.py").write_bytes(
                            Path(predict_structure.__file__).read_bytes()
                        )
                    if record_only:
                        (task_directory / "_handoff_refresh_monitor.py").write_bytes(
                            Path(mace_collapse_monitor.__file__).read_bytes()
                        )
                    (task_directory / "_handoff_refresh_executor.py").write_text(
                        executor_source, encoding="utf8"
                    )
                    (task_directory / "_handoff_refresh_worker.py").write_text(
                        worker_source, encoding="utf8"
                    )
                    (task_directory / "_handoff_refresh_inline.py").write_bytes(
                        Path(refresh_inline.__file__).read_bytes()
                    )
            (directory / "run_mlip_batch.py").write_text(
                "from pathlib import Path\n"
                "from _handoff_mlip_batch import main\n"
                "if __name__ == '__main__':\n"
                "    manifest = str(Path(__file__).resolve().with_name('manifest.json'))\n"
                f"    raise SystemExit(main(['--manifest', manifest, '--executor', {executor!r}]))\n",
                encoding="utf-8",
            )
            template = Path(__file__).with_name("mlip_gpu_template.sh").read_text(encoding="utf-8")
            command = "python3 run_mlip_task.py"
            if template.count(command) != 1:
                raise ValueError("MLIP GPU 模板必须恰有一处单任务入口")
            job_name = _slurm_job_name(manifest[0]["stage"], batch["batch_id"])
            from phase_agent.tools.remote.slurm_walltime import (
                apply_slurm_time,
                estimate_slurm_walltime,
            )

            stage_kind = "mlip_predict" if (pure_refresh or energy_repair) else manifest[0]["stage"]
            sample_params = (
                json.loads((directory / manifest[0]["input_path"]).read_text(encoding="utf8")).get(
                    "parameters"
                )
                or {}
            )
            walltime_info = estimate_slurm_walltime(
                stage_kind,
                count=len(manifest),
                relax_steps=sample_params.get("relax_steps"),
                mc_steps=sample_params.get("max_steps") or sample_params.get("segment_budget"),
            )
            rendered_gpu = apply_slurm_time(
                _render_job_name(template.replace(command, "python3 run_mlip_batch.py"), job_name),
                walltime_info["slurm_time"],
            )
            write_unix_shell_script(directory / "GPU.sh", rendered_gpu)
            batch["estimated_walltime"] = walltime_info["slurm_time"]
        # The parent runner creates an array script; manual mode never exposes it.
        (directory / "submit.sbatch").unlink()
        checksums = []
        for path in sorted(item for item in directory.rglob("*") if item.is_file()):
            if path.name == "SHA256SUMS":
                continue
            from phase_agent.tools.remote.integrity import file_checksum

            digest = file_checksum(path)
            checksums.append(f"{digest}  {path.relative_to(directory).as_posix()}")
        checksum_path = directory / "SHA256SUMS"
        checksum_path.write_text("\n".join(checksums) + "\n", encoding="utf-8")
        guide_path = directory / "UPLOAD_AND_SUBMIT.md"
        guide_path.write_text(_guide(batch["batch_id"]), encoding="utf-8")
        script_path = directory / "GPU.sh" if mlip_batch else Path(task_directories[0]) / "GPU.sh"
        results_directory = (
            directory.parent.parent if directory.parent.name == "inputs" else directory.parent
        ) / "results"
        from phase_agent.tools.remote.transfer_bundle import input_bundle

        if not _defer_archive:
            upload_archive = input_bundle(directory)
            batch["upload_archive"] = upload_archive
            result["state"]["slurm_batches"][-1]["upload_archive"] = upload_archive
        batch.update(
            {
                "upload_directory": str(directory),
                "script_path": str(script_path),
                "results_directory": str(results_directory),
                "task_directory": task_directories[0],
                "task_directories": task_directories,
                "checksums_path": str(checksum_path),
                "upload_guide": str(guide_path),
            }
        )
        result["batch"] = batch
        result["state"]["slurm_batches"][-1].update(
            {
                "upload_directory": str(directory),
                "script_path": str(script_path),
                "results_directory": str(results_directory),
                "task_directory": task_directories[0],
                "task_directories": task_directories,
                "checksums_path": str(checksum_path),
                "upload_guide": str(guide_path),
            }
        )
        return result


def _executor_reference(command):
    try:
        return command[command.index("--executor") + 1]
    except (ValueError, IndexError):
        raise ValueError("MLIP worker_command 缺少 --executor 模块:函数") from None


def _slurm_job_name(stage, identifier):
    """Build a readable, task-specific Slurm name without unsafe characters."""
    prefix = {
        "relax_and_feature": "relax",
        "deep_search": "mc",
        "dft_single_point": "dft-sp",
        "dft_relax": "dft-relax",
    }.get(stage, "task")
    value = re.sub(r"[^A-Za-z0-9_.-]+", "-", f"{prefix}-{identifier}").strip("-.")
    if len(value) > 64:
        suffix = hashlib.sha256(value.encode("utf-8")).hexdigest()[:8]
        value = f"{value[:55]}-{suffix}"
    return value or "phase-task"


def _render_job_name(script, job_name):
    pattern = r"(?m)^(\s*#SBATCH\s+--job-name=).*$"
    matches = list(re.finditer(pattern, script))
    if len(matches) != 1:
        raise ValueError("GPU.sh 模板必须恰有一条 #SBATCH --job-name 指令")
    return re.sub(pattern, lambda match: f"{match.group(1)}{job_name}", script)


def _guide(batch_id):
    return f"""# Manual upload batch `{batch_id}`

This directory was generated locally. Nothing has been submitted.

1. Keep every submission directory for this stage as a sibling under the same
   allocation folder under the MLIP-round stage. Inspect `manifest.json`, `task.json`, and `GPU.sh`.
2. Confirm the model/input files and all site-specific Slurm settings.
3. Upload the adjacent `<batch>.upload.zip` and extract it under the remote `inputs/`
   directory, keeping batch directories as siblings. The archive contains runtime inputs
   and a checksummed transfer manifest; local guides, logs and caches are excluded. Relax jobs
   contain up to 100 structures; MC jobs contain up to 10 compatible simulations,
   possibly from multiple branches.
4. Keep the extracted directory structure; model paths already registered on HPC remain there.
5. For MLIP Relax/MC, submit the batch root's `GPU.sh` once; it runs each task
   subdirectory and collects results in this allocation folder's shared `results/`.
   For DFT, change into the only task subdirectory and submit its `GPU.sh` once.
   Never submit both levels.
6. Download only `results/transfer/all.results.zip` into the matching local `results/` directory
   and say “继续”. Code verifies and imports the archives, then checks original task identity.
   Required final structures and MC resume checkpoints are included; large logs stay remote.
   Older remote scripts may return the existing minimal results folders instead.

The generated script is not evidence that executables, environments, paths,
pseudopotentials, permissions, or resource requests are correct for your site.
For DFT, the remote Python environment must import this project and pymatgen
to parse VASP output and publish `results/` after the calculation.
"""


def _needs_energy_repair_worker(directory, manifest):
    for entry in manifest:
        task = json.loads((Path(directory) / entry["input_path"]).read_text(encoding="utf8"))
        if task.get("energy_basis_repair_id"):
            return True
    return False


def _needs_scoped_mc_worker(directory, manifest):
    """Ship the audited worker for every MC job, including threshold 1 runs."""
    return any(entry.get("stage") == "deep_search" for entry in manifest)


def _bundle_mc_backend(directory):
    """Carry the exact backend used by new MC jobs instead of a stale cluster copy."""
    import shutil
    from mlip_kit import layered_mc

    source = Path(layered_mc.__file__).parents[1]
    target = Path(directory) / "mc_backend/mlip_kit"
    # Freeze the package as one unit so the installed version cannot shadow MC.
    for file in source.rglob("*"):
        if file.suffix not in {".py", ".json"} or not file.is_file():
            continue
        destination = target / file.relative_to(source)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, destination)


def _portable_transfer_worker(directory, source_name, module_name):
    """Ship only updated handoff adapters; reuse the configured scientific runtime."""
    root = Path(__file__).parent
    source = (root / f"{source_name}.py").read_text(encoding="utf-8")
    source = source.replace(
        "from phase_agent.tools.remote.transfer_bundle import",
        "from transfer_bundle import",
    )
    if "from phase_agent.tools.remote.export_batch_result import" in source:
        source = source.replace(
            "from phase_agent.tools.remote.export_batch_result import",
            "from _handoff_export_batch_result import",
        )
        export_source = (
            (root / "export_batch_result.py")
            .read_text(encoding="utf-8")
            .replace(
                "from phase_agent.tools.remote.transfer_bundle import",
                "from transfer_bundle import",
            )
        )
        (directory / "_handoff_export_batch_result.py").write_text(export_source, encoding="utf-8")
    (directory / f"{module_name}.py").write_text(source, encoding="utf-8")
    (directory / "transfer_bundle.py").write_text(
        (root / "transfer_bundle.py").read_text(encoding="utf-8-sig"), encoding="utf-8"
    )


def package_existing_manual_inputs(directory):
    """Add a portable handoff archive without rewriting frozen task inputs."""
    import shutil
    import tempfile
    from phase_agent.tools.remote.transfer_bundle import input_bundle, input_files

    directory = Path(directory).resolve()
    destination = directory.parent / f"{directory.name}.upload.zip"
    with tempfile.TemporaryDirectory(prefix=".phase-handoff-", dir=directory.parent) as temporary:
        staged = Path(temporary) / directory.name
        staged.mkdir()
        for source in input_files(directory):
            target = staged / source.relative_to(directory)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        manifest = json.loads((staged / "manifest.json").read_text(encoding="utf-8"))
        if (staged / "run_mlip_batch.py").is_file():
            _portable_transfer_worker(staged, "run_mlip_batch", "_handoff_mlip_batch")
            wrapper = staged / "run_mlip_batch.py"
            wrapper.write_text(
                wrapper.read_text(encoding="utf-8").replace(
                    "from phase_agent.tools.remote.run_mlip_batch import main",
                    "from _handoff_mlip_batch import main",
                ),
                encoding="utf-8",
            )
        for entry in manifest:
            if entry.get("stage") not in {"dft_single_point", "dft_relax"}:
                continue
            task = (staged / str(entry["input_path"]).replace("\\", "/")).parent.resolve()
            task.relative_to(staged.resolve())
            _portable_transfer_worker(task, "finalize_vasp", "_handoff_finalize_vasp")
            for name in ("workflow.py", "GPU.sh"):
                path = task / name
                if path.is_file():
                    text = (
                        path.read_text(encoding="utf-8")
                        .replace(
                            "from phase_agent.tools.remote.finalize_vasp import finalize_vasp",
                            "from _handoff_finalize_vasp import finalize_vasp",
                        )
                        .replace(
                            "python3 -m phase_agent.tools.remote.finalize_vasp ",
                            "python3 _handoff_finalize_vasp.py ",
                        )
                    )
                    path.write_text(text, encoding="utf-8", newline="\n")
        archive = Path(input_bundle(staged))
        pending = destination.with_name(destination.name + ".part")
        shutil.copy2(archive, pending)
        pending.replace(destination)
    return str(destination)
