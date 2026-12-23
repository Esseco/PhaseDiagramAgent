"""Compressed inputs, a compute-node Python dispatcher and one Slurm entry script."""

import hashlib
import json
import re
import shlex
from pathlib import Path
from phase_agent.tools.remote.integrity import file_checksum
from phase_agent.tools.remote.transfer_bundle import create_bundle, input_files
from phase_agent.tools.remote.write_unix_shell_script import write_unix_shell_script

DRIVER = (
    Path(__file__).parents[1].joinpath("slurm/hpc_policy.py").read_text(encoding="utf-8")
    + "\n"
    + Path(__file__).parents[1].joinpath("slurm/job_arrays.py").read_text(encoding="utf-8")
    + "\n"
    + Path(__file__).with_name("environment_preflight.py").read_text(encoding="utf-8")
    + "\n"
    + Path(__file__).with_name("submission_dispatcher.py").read_text(encoding="utf-8")
)


def dispatcher_gpu_directive(first_script):
    """Match the child job's GPU kind but reserve only one GPU for dispatch."""
    for line in first_script.splitlines():
        if not line.startswith("#SBATCH"):
            continue
        match = re.search(r"--gres(?:=|\s+)([^\s]+)", line)
        if match:
            for resource in match.group(1).split(","):
                parts = resource.split(":")
                if parts[0] == "gpu" and (
                    len(parts) == 1 or not parts[-1].isdigit() or int(parts[-1]) > 0
                ):
                    kind = ":".join(parts[1:-1]) if parts[-1].isdigit() else ":".join(parts[1:])
                    return "#SBATCH --gres=gpu:" + (kind + ":" if kind else "") + "1"
        match = re.search(r"(?:--gpus(?:-per-node|-per-task)?|-G)(?:=|\s+)([^\s]+)", line)
        if match:
            parts = match.group(1).split(":")
            if parts[-1].isdigit() and int(parts[-1]) > 0:
                kind = ":".join(parts[:-1])
                return "#SBATCH --gres=gpu:" + (kind + ":" if kind else "") + "1"
    # This project's configured queue has an explicit minimum-one-GPU policy.
    if re.search(r"(?:--partition(?:=|\s+)|-p\s*)v100(?:m3|g32)(?:,|\s|$)", first_script):
        return "#SBATCH --gres=gpu:1"
    return ""


def dft_dispatch_command(archive):
    return "sbatch submit_all.sh confirm-dft-" + file_checksum(archive)[:24]


def write_dispatch_entry(folder, first_script):
    """Write only the outer compute-job entry; input ZIP and receipts stay intact."""
    folder = Path(folder)
    script = folder / "submit_all.sh"
    dispatcher = folder / "dispatch_tasks.py"
    dispatcher.write_text(DRIVER, encoding="utf-8", newline="\n")
    queue = re.search(
        r"(?m)^#SBATCH[ \t]+(?:--partition(?:=|[ \t]+)|-p[ \t]*)([A-Za-z0-9_,.-]+)",
        first_script,
    )
    partition = "#SBATCH --partition=" + queue[1] if queue else ""
    gpu = dispatcher_gpu_directive(first_script)
    activation = "\n".join(
        line
        for line in first_script.splitlines()
        if (line.startswith("source ") and ("activate" in line or "conda.sh" in line))
        or line.startswith("conda activate ")
    )
    # BJ's bare python3 is 3.6.8. The portable dispatcher requires Python >= 3.10.
    if not activation and queue and set(queue[1].split(",")) <= {"v100m3", "v100g32", "p1"}:
        activation = (
            "source /data/app/anaconda3/2024.10-1/etc/profile.d/conda.sh\n"
            "conda activate /data/home/lichaoyue/.conda/envs/mace"
        )
    write_unix_shell_script(
        script,
        "#!/usr/bin/env bash\n#SBATCH --job-name=phase-dispatch\n#SBATCH -N 1\n#SBATCH -n 1\n#SBATCH --mem=2G\n#SBATCH --time=02:00:00\n#SBATCH --output=dispatch-%j.out\n#SBATCH --error=dispatch-%j.err\n"
        + (partition + "\n" if partition else "")
        + (gpu + "\n" if gpu else "")
        + 'set -euo pipefail\n: "${SLURM_JOB_ID:?Use sbatch submit_all.sh}"\ncd -- "${SLURM_SUBMIT_DIR:?Missing Slurm submit directory}"\n'
        + 'confirmation="${1:-}"\nset --\n'
        + ("set +u\n" + activation + "\n" if activation else "")
        + 'python3 dispatch_tasks.py "$PWD" "$confirmation"\n',
    )
    return script, dispatcher


def handoff_root(directory):
    directory = Path(directory)
    return next(
        (p for p in [directory, *directory.parents] if re.fullmatch(r"epoch\d+(?:_.+)?", p.name)),
        directory,
    )


def _handoff_input_files(payload):
    """Omit refresh-only helpers for individually verified MC inputs."""
    payload = Path(payload).resolve()
    files = set(input_files(payload))
    manifest = payload / "manifest.json"
    if not manifest.is_file():
        return files
    try:
        entries = json.loads(manifest.read_text(encoding="utf-8"))
        if not isinstance(entries, list):
            return files
        for entry in entries:
            if not isinstance(entry, dict) or entry.get("stage") != "deep_search":
                continue
            task_path = (payload / entry["input_path"]).resolve()
            task_path.relative_to(payload)
            task = json.loads(task_path.read_text(encoding="utf-8"))
            job = task.get("worker_job") or {}
            if (
                task.get("stage") == "deep_search"
                and job.get("operation") == "mc"
                and (job.get("parameters") or {}).get("refresh_force_threshold") is None
            ):
                files.discard(task_path.parent / "_handoff_refresh_inline.py")
    except (OSError, ValueError, TypeError, KeyError):
        # Ambiguous or legacy manifests retain the original complete payload.
        return set(input_files(payload))
    return files


def prepare_handoff(
    directory,
    scripts,
    *,
    payload_files=None,
    operation_label=None,
    afterany=None,
    extra_result_roots=None,
    publish_on_success=None,
    requires_dft_confirmation=False,
):
    """Build a portable dispatch package without changing scientific inputs."""
    import tempfile
    import shutil

    directory = Path(directory).resolve()
    scripts = sorted({Path(p).resolve().relative_to(directory).as_posix() for p in scripts})
    if not scripts:
        return None
    from phase_agent.tools.remote.submission_dispatcher import submission_order

    afterany = {} if afterany is None else afterany
    submission_order(scripts, afterany)
    prerequisites = {script for parents in afterany.values() for script in parents}
    extra_result_roots = extra_result_roots or {}
    publish_on_success = set(publish_on_success or [])
    files = set()
    result_roots = {}
    for script in scripts:
        target = directory / script
        if not target.is_file():
            raise ValueError("提交脚本不存在：" + script)
        inputs = next((p for p in target.parents if p.name == "inputs"), None)
        operation = inputs.parent if inputs else target.parent.parent
        payload = target.parent
        if inputs:
            parts = target.relative_to(inputs).parts
            payload = inputs / parts[0] if len(parts) > 1 else inputs
        files.update(_handoff_input_files(payload))
        result_roots[script] = (operation / "results").relative_to(directory).as_posix()
    if payload_files is not None:
        files = {Path(p).resolve() for p in payload_files}
        if not {directory / p for p in scripts}.issubset(files):
            raise ValueError("Selected handoff payload must contain its scripts")
        for name in scripts:
            script = directory / name
            if "# GPU_USAGE_CLOCK" in script.read_text(encoding="utf-8"):
                files.update(
                    script.parent / helper
                    for helper in ("_gpu_accounting.py", "_gpu_transfer_bundle.py")
                )
        for source in files:
            source.relative_to(directory)
            if not source.is_file():
                raise FileNotFoundError(source)
    # Also cover direct packaging calls that have no project state.
    if not requires_dft_confirmation:
        from phase_agent.evidence.dft_round_status import DFT_STAGES
        requires_dft_confirmation = any(
            source.name == "task.json"
            and json.loads(source.read_text(encoding="utf-8")).get("stage") in DFT_STAGES
            for source in files
        )
    with tempfile.TemporaryDirectory(prefix="phase-handoff-") as temp:
        portable = Path(temp)
        for source in files:
            destination = portable / source.relative_to(directory)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        shutil.copy2(
            Path(__file__).with_name("transfer_bundle.py"),
            portable / "_round_transfer.py",
        )
        plan = {"schema": 1, "scripts": scripts}
        if requires_dft_confirmation:
            plan["requires_dft_confirmation"] = True
        if afterany:
            plan["afterany"] = afterany
        (portable / "submission_plan.json").write_text(json.dumps(plan), encoding="utf-8")
        for script in scripts:
            if script in prerequisites:
                # Intermediate tasks retain accounting; only the finalizer
                # publishes a return package after the complete dependency.
                continue
            target = portable / script
            content = target.read_text(encoding="utf-8")
            lines = content.splitlines(keepends=True)
            index = next(
                (
                    i
                    for i, line in enumerate(lines)
                    if line.strip() and not line.lstrip().startswith("#")
                ),
                len(lines),
            )
            upward = "/".join([".."] * len(Path(script).parent.parts)) or "."
            accounting = ""
            if "# GPU_USAGE_CLOCK" in content:
                index = next(
                    i + 1
                    for i, line in enumerate(lines)
                    if line.strip() == "trap _gpu_usage_finish EXIT"
                )
                accounting = 'python3 "$_gpu_usage_directory/_gpu_accounting.py" "$_gpu_usage_started" "$phase_status" || echo "GPU usage record unavailable" >&2; '
            roots = list(dict.fromkeys([result_roots[script], *extra_result_roots.get(script, [])]))
            from phase_agent.tools.remote.submission_dispatcher import safe_path

            for result_root in roots:
                safe_path(directory, result_root)
            publish = " ".join(
                'python3 "$PHASE_HANDOFF_ROOT/_round_transfer.py" "$PHASE_HANDOFF_ROOT" '
                + shlex.quote(result_root)
                + " || phase_status=1;"
                for result_root in roots
            )
            if script in publish_on_success:
                publish = 'if [ "$phase_status" -eq 0 ]; then ' + publish + " fi;"
            trap_body = (
                "phase_status=$?; trap - EXIT; " + accounting + publish + ' exit "$phase_status"'
            )
            hook = (
                'PHASE_HANDOFF_ROOT="$(cd -- "'
                + upward
                + '" && pwd)"\n'
                + "trap "
                + shlex.quote(trap_body)
                + " EXIT\n"
            )
            lines.insert(index, hook)
            target.write_text("".join(lines), encoding="utf-8", newline="\n")
        portable_files = input_files(portable)
        identity = hashlib.sha256()
        for source in sorted(portable_files):
            identity.update(source.relative_to(portable).as_posix().encode())
            identity.update(bytes.fromhex(file_checksum(source)))
        key = identity.hexdigest()[:16]
        base = next((p for p in directory.parents if p.name == "submissions"), directory.parent)
        from phase_agent.tools.remote.handoff_naming import (
            handoff_label,
            package_folder,
        )

        label = handoff_label(directory, scripts)
        if operation_label is not None:
            if not re.fullmatch(r"[A-Za-z0-9]+", operation_label):
                raise ValueError("Invalid handoff operation label")
            label = label.split("_", 1)[0] + "_" + operation_label
        epoch = label.split("_", 1)[0]
        from phase_agent.tools.remote.submission_architecture import epoch_delivery_directory

        transfer_root = epoch_delivery_directory(base / epoch, "transfers")
        folder = package_folder(transfer_root, label.split("_", 1)[-1], key)
        archive = folder / "inputs.zip"
        if not archive.exists():
            create_bundle(portable, portable_files, archive, kind="inputs")
    script, dispatcher = write_dispatch_entry(
        folder, (directory / scripts[0]).read_text(encoding="utf-8")
    )
    from phase_agent.tools.remote.input_validation import validate_handoff, verification_summary

    verification = verification_summary(validate_handoff(folder))
    command = dft_dispatch_command(archive) if requires_dft_confirmation else "sbatch submit_all.sh"
    paired = folder.name.endswith("_input")
    destination = (
        folder.with_name(folder.name[:-6] + "_output") if paired else directory / "return-results"
    )
    destination.mkdir(parents=True, exist_ok=True)
    return {
        "folder": str(folder),
        "upload_archive": str(archive),
        "submit_script": str(script),
        "command": command,
        "requires_dft_confirmation": requires_dft_confirmation,
        "dispatcher": str(dispatcher),
        "results_directory": str(directory / "results"),
        "return_directory": str(destination.resolve()),
        "import_directory": str(directory),
        "job_count": len(scripts),
        "layout_version": 4 if paired else 3,
        "package_fingerprint": key,
        "verification": verification,
    }


def prepare_batch_handoff(state, batch):
    directory = handoff_root(Path(batch["upload_directory"]).parent.parent)
    tasks = {r["task_id"]: r for r in state.get("tasks", [])}
    selected = []
    for row in state.get("slurm_batches", []):
        if not row.get("script_path") or row.get("job_id") or row.get("status") != "prepared":
            continue
        if handoff_root(Path(row["upload_directory"]).parent.parent) != directory:
            continue
        members = [tasks.get(t, {}) for t in row.get("task_ids", [])]
        from phase_agent.tools.state.task_waiting import awaiting_task_result

        if not members or any(
            t.get("status") != "pending" or not awaiting_task_result(t) for t in members
        ):
            continue
        selected.append(row)
    if not selected:
        return None
    unpublished = [
        r
        for r in selected
        if not r.get("handoff") or not Path(r["handoff"]["upload_archive"]).is_file()
    ]
    if not unpublished:
        return selected[0]["handoff"]
    # Later incremental preparation must not republish already handed-off jobs
    # in a new directory: remote receipts belong to their original package.
    selected = unpublished
    ids = sorted(r["batch_id"] for r in selected)
    from phase_agent.tools.remote.submission_storage import restore_storage_directory

    for row in selected:
        restore_storage_directory(Path(row["upload_directory"]).parent, "inputs")
    scripts = [r["script_path"] for r in selected]
    afterany, extra_roots, only_success = {}, {}, []
    selected_by_id = {row["batch_id"]: row for row in selected}
    analyses = {
        row["phase_analysis"]["script_path"]: row["phase_analysis"]
        for row in selected
        if row.get("phase_analysis")
    }
    for cpu_path, analysis in analyses.items():
        if not set(analysis["batch_ids"]).issubset(selected_by_id):
            raise ValueError("phase_analysis_incomplete_handoff_scope")
        cpu = Path(cpu_path).resolve().relative_to(directory).as_posix()
        parents = [
            Path(selected_by_id[bid]["script_path"]).resolve().relative_to(directory).as_posix()
            for bid in analysis["batch_ids"]
        ]
        afterany[cpu] = parents
        roots = [
            Path(selected_by_id[bid]["results_directory"])
            .resolve()
            .relative_to(directory)
            .as_posix()
            for bid in analysis["batch_ids"]
        ]
        scripts.append(cpu_path)
        if analysis.get("finalizer_path"):
            finalizer_path = analysis["finalizer_path"]
            finalizer = Path(finalizer_path).resolve().relative_to(directory).as_posix()
            afterany[finalizer] = [cpu]
            extra_roots[finalizer] = roots
            only_success.append(finalizer)
            scripts.append(finalizer_path)
        else:
            extra_roots[cpu] = roots
            if analysis.get("publish_on_success"):
                only_success.append(cpu)
    options = {"afterany": afterany, "extra_result_roots": extra_roots}
    if only_success:
        options["publish_on_success"] = only_success
    from phase_agent.evidence.dft_round_status import is_dft_batch

    if any(is_dft_batch(row, (tasks.get(tid, {}) for tid in row.get("task_ids", [])))
           for row in selected):
        options["requires_dft_confirmation"] = True
    handoff = prepare_handoff(directory, scripts, **options)
    if handoff:
        handoff["batch_ids"] = ids
        for row in selected:
            row["handoff"] = handoff
    return handoff


def ensure_waiting_handoffs(state):
    # Called once at the workflow handoff, after all batches have been prepared.
    seen = set()
    for row in state.get("slurm_batches", []):
        if not row.get("upload_directory") or not row.get("script_path"):
            continue
        directory = handoff_root(Path(row["upload_directory"]).parent.parent)
        if directory in seen:
            continue
        seen.add(directory)
        prior = row.get("handoff")
        current = prepare_batch_handoff(state, row)
        if current and current != prior:
            base = next((p for p in directory.parents if p.name == "submissions"), None)
            if base:
                from phase_agent.tools.remote.submission_layout import (
                    write_submission_index,
                )

                write_submission_index(base, state)


def finalize_prepared_handoffs(state):
    """Make delivery part of preparation, with explicit recoverable failure facts."""
    from phase_agent.tools.remote.input_validation import (
        InputValidationError,
        validate_handoff,
        verification_summary,
    )

    try:
        ensure_waiting_handoffs(state)
    except InputValidationError as error:
        return {
            "status": "not_configured",
            "state": state,
            "reason": str(error),
            "verification": error.report,
            "submitted": False,
        }
    except Exception as error:
        return {
            "status": "not_configured",
            "state": state,
            "reason": f"submission_handoff_preparation_failed:{error}",
            "submitted": False,
        }
    from phase_agent.tools.state.task_waiting import awaiting_task_result

    waiting_ids = {t.get("task_id") for t in state.get("tasks", []) if awaiting_task_result(t)}
    batches = [
        b
        for b in state.get("slurm_batches", [])
        if waiting_ids.intersection(b.get("task_ids", []))
        and b.get("status") == "prepared"
        and not b.get("job_id")
    ]
    missing = []
    handoffs = {}
    for batch in batches:
        handoff = batch.get("handoff") or {}
        folder = Path(handoff["folder"]) if handoff.get("folder") else None
        if folder is None or not all(
            (folder / name).is_file()
            for name in ("inputs.zip", "submit_all.sh", "dispatch_tasks.py")
        ):
            missing.append(batch.get("batch_id"))
        else:
            if str(folder) in handoffs:
                handoff["verification"] = handoffs[str(folder)]["verification"]
                continue
            try:
                handoff["verification"] = verification_summary(validate_handoff(folder))
            except InputValidationError as error:
                handoff["verification"] = error.report
                return {
                    "status": "not_configured",
                    "state": state,
                    "reason": str(error),
                    "verification": error.report,
                    "submitted": False,
                }
            handoffs[str(folder)] = handoff
    if missing:
        return {
            "status": "not_configured",
            "state": state,
            "reason": "submission_handoff_incomplete",
            "batch_ids": missing,
            "submitted": False,
        }
    return {"handoffs": list(handoffs.values())}
