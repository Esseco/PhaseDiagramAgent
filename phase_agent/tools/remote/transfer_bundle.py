"""Portable, checksummed handoff archives; scientific collectors remain authoritative."""

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import tempfile
import threading
import zipfile
from contextlib import contextmanager, nullcontext
import time

MANIFEST = "transfer_manifest.json"
MAX_ARCHIVE_FILES = 100000
MAX_MANIFEST_BYTES = 64 * 1024**2
MAX_ARCHIVE_BYTES = 8 * 1024**3

# POSIX record locks are process-scoped; keep thread entry and descriptor close serialized.
_ARCHIVE_THREAD_LOCK = threading.Lock()

RESULT_NAMES = {
    "mc_occupations.bin",
    "result.json",
    "task.finished.json",
    "phase_identification.json",
    "final.vasp",
    "CONTCAR",
    "checkpoint.json",
    "checkpoint.json.gz",
    "training.json",
    "mlip_result.json",
    "remote_artifacts.json",
    "initial_relaxed.vasp",
    "log_index.json",
    "status_summary.json",
    "training.finished.json",
    "models.json",
    "kfold_metrics.csv",
    "test_metrics.csv",
    "energy_comparison.csv",
    "force_comparison.csv",
    "cv_baseline_review.json",
    "remote_context.json",
}


def validate_capacity(file_count, manifest_bytes, total_bytes, *, max_bytes=MAX_ARCHIVE_BYTES):
    if file_count > MAX_ARCHIVE_FILES:
        raise ValueError(
            f"Transfer file count exceeds limit ({file_count}/{MAX_ARCHIVE_FILES}); split the package before transfer"
        )
    if manifest_bytes > MAX_MANIFEST_BYTES:
        raise ValueError(
            f"Transfer manifest exceeds size limit ({manifest_bytes}/{MAX_MANIFEST_BYTES}); split the package before transfer"
        )
    if total_bytes > max_bytes:
        raise ValueError(
            f"Result archive exceeds size limit ({total_bytes}/{max_bytes}); split the package before transfer"
        )


def bootstrap_limits():
    # The compute node must verify inputs before it can import the bundled package.
    return (
        f"MAX_ARCHIVE_FILES = {MAX_ARCHIVE_FILES}\n"
        f"MAX_MANIFEST_BYTES = {MAX_MANIFEST_BYTES}\n"
        f"MAX_ARCHIVE_BYTES = {MAX_ARCHIVE_BYTES}\n"
    )


def local_path(path):
    """Use Windows extended paths for deep HPC artifacts without changing ZIP names."""
    if os.name != "nt":
        return Path(path)
    text = os.path.abspath(path)
    if text.startswith("\\\\?\\"):
        return Path(text)
    if text.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + text[2:])
    return Path("\\\\?\\" + text)


def checksum(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def create_bundle(root, files, destination, *, kind, prefix="", payloads=None, binding=None):
    """Hash the exact bytes written to ZIP, reading every payload only once."""
    root = Path(root).resolve()
    payloads = payloads or {}
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    resolved_destination = destination.resolve()
    sources, names = [], []
    expected_size = 0
    for source in sorted({Path(p).resolve() for p in files}):
        relative = source.relative_to(root).as_posix()
        name = f"{prefix}/{relative}" if prefix else relative
        _safe_name(name)
        if source == resolved_destination:
            raise ValueError("Archive cannot include itself")
        sources.append(source)
        names.append(name)
        expected_size += len(payloads[name]) if name in payloads else source.stat().st_size
    if len({name.casefold() for name in names}) != len(names) or any(
        name.casefold() == MANIFEST.casefold() for name in names
    ):
        raise ValueError("Duplicate or reserved transfer paths")
    if set(payloads) - set(names):
        raise ValueError("Replacement payload must name an included archive file")
    validate_capacity(len(names) + 1, 0, expected_size)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".part", dir=destination.parent
    )
    temporary = Path(temporary_name)
    rows, written = [], 0
    try:
        os.close(descriptor)
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
            for source, name in zip(sources, names):
                info = zipfile.ZipInfo.from_file(source, name)
                info.compress_type = zipfile.ZIP_DEFLATED
                digest, size = hashlib.sha256(), 0
                from io import BytesIO

                incoming_stream = BytesIO(payloads[name]) if name in payloads else source.open("rb")
                with incoming_stream as incoming, archive.open(info, "w") as outgoing:
                    for chunk in iter(lambda: incoming.read(1024 * 1024), b""):
                        size += len(chunk)
                        written += len(chunk)
                        validate_capacity(len(names) + 1, 0, written)
                        outgoing.write(chunk)
                        digest.update(chunk)
                rows.append({"path": name, "size": size, "sha256": digest.hexdigest()})
            manifest_bytes = json.dumps(
                {
                    "schema": 1,
                    "kind": kind,
                    "files": rows,
                    **({"batch_binding": binding} if binding is not None else {}),
                },
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
            validate_capacity(len(rows) + 1, len(manifest_bytes), written + len(manifest_bytes))
            # Readers locate the unchanged v1 manifest by name, not ZIP order.
            archive.writestr(MANIFEST, manifest_bytes)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return str(destination)


def input_files(directory):
    root = Path(directory)
    excluded = {"__pycache__", "results", "logs", ".git"}
    files = [
        p
        for p in root.rglob("*")
        if p.is_file()
        and not excluded.intersection(p.relative_to(root).parts)
        and p.name not in {"UPLOAD_AND_SUBMIT.md", "SHA256SUMS"}
        and not p.name.endswith((".bak", ".part", ".log", ".pyc", ".zip"))
    ]
    return files


def input_bundle(directory):
    root = Path(directory)
    return create_bundle(
        root,
        input_files(root),
        root.parent / f"{root.name}.upload.zip",
        kind="inputs",
        prefix=root.name,
    )


def result_bundle(results_directory, task_directories, name):
    root = Path(results_directory)
    files = []
    for directory in task_directories:
        files.extend(_result_files(Path(directory)))
    runtime = root / f"{name}.runtime.json"
    if runtime.is_file():
        files.append(runtime)
    if not files:
        return None
    archive = create_bundle(root, files, root / f"{name}.results.zip", kind="results")
    consolidate_results(root)
    return archive


def _result_files(directory):
    result = directory / "result.json"
    extra_names = set()
    if result.is_file():
        payload = json.loads(result.read_text(encoding="utf-8"))
        if payload.get("checkpoint"):
            extra_names.add(Path(payload["checkpoint"]).name)
    return [
        p
        for p in directory.iterdir()
        if p.is_file()
        and (
            p.name in RESULT_NAMES
            or (p.name.startswith("validation-") and p.suffix == ".json")
            or (p.name.startswith("models-") and p.suffix == ".json")
            or p.name in extra_names
            or p.suffix.lower() in {".vasp", ".poscar"}
        )
    ]


@contextmanager
def _archive_lock(root):
    """Serialize parallel finishers without leaving locks after process death."""
    with _ARCHIVE_THREAD_LOCK, (root / ".transfer_archive.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0, 2)
            if lock.tell() == 0:
                lock.write(b"0")
                lock.flush()
            deadline = time.monotonic() + 60
            while True:
                try:
                    lock.seek(0)
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Result archive consolidation is busy")
                    time.sleep(0.1)
            try:
                yield
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            # GPFS may scope BSD flock to one node; use POSIX byte-range locking.
            fcntl.lockf(lock.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.lockf(lock.fileno(), fcntl.LOCK_UN)


def consolidate_results(results_directory):
    """Publish one atomically replaced round archive in a clean download folder."""
    root = Path(results_directory)
    with _archive_lock(root):
        files = _result_files(root)
        for directory in root.iterdir():
            if (
                directory.is_dir()
                and (directory / "task.finished.json").is_file()
                and (directory / "result.json").is_file()
            ):
                files.extend(_result_files(directory))
        files.extend(root.glob("*.runtime.json"))
        if not files:
            return None
        return create_bundle(root, files, root / "transfer/all.results.zip", kind="results")


def _safe_name(name):
    path = PurePosixPath(name)
    if (
        not name
        or "\\" in name
        or ":" in name
        or path.is_absolute()
        or name != path.as_posix()
        or any(p in {".", "..", ""} for p in name.split("/"))
        or any(p.endswith((".", " ")) for p in path.parts)
    ):
        raise ValueError(f"Unsafe archive path: {name}")
    return path


def _read_manifest(archive):
    if archive.getinfo(MANIFEST).file_size > MAX_MANIFEST_BYTES:
        raise ValueError("Transfer manifest exceeds size limit")
    manifest = json.loads(archive.read(MANIFEST))
    if not isinstance(manifest, dict):
        raise ValueError("Transfer manifest must be a JSON object")
    if "kind" in manifest and not isinstance(manifest["kind"], str):
        raise ValueError("Transfer manifest kind must be a string")
    return manifest


def _validated_inventory(archive, max_bytes, storage_kind):
    infos = archive.infolist()
    if len({i.filename.casefold() for i in infos}) != len(infos):
        raise ValueError("Duplicate paths or too many files")
    validate_capacity(
        len(infos),
        archive.getinfo(MANIFEST).file_size,
        sum(i.file_size for i in infos),
        max_bytes=max_bytes,
    )
    for info in infos:
        _safe_name(info.filename)
        if info.is_dir() or (info.external_attr >> 16) & 0o170000 == 0o120000:
            raise ValueError("Archive directories/symlinks are not supported")
    if archive.getinfo(MANIFEST).file_size > MAX_MANIFEST_BYTES:
        raise ValueError("Transfer manifest exceeds size limit")
    manifest = _read_manifest(archive)
    allowed = {"results"} if storage_kind is None else {storage_kind}
    if storage_kind not in {None, "storage_inputs", "storage_results"}:
        raise ValueError("Unsupported local storage kind")
    if manifest.get("schema") != 1 or manifest.get("kind") not in allowed:
        raise ValueError("Not a supported result archive")
    rows = manifest.get("files")
    if not isinstance(rows, list) or any(
        not isinstance(row, dict) or not isinstance(row.get("path"), str) for row in rows
    ):
        raise ValueError("Invalid transfer manifest file list")
    names = [r["path"] for r in rows]
    if len(names) != len(set(names)) or set(names) | {MANIFEST} != {i.filename for i in infos}:
        raise ValueError("Transfer manifest file list mismatch")
    return rows


def _path_length(path):
    text = str(path)
    if text.startswith("\\\\?\\UNC\\"):
        text = "\\\\" + text[8:]
    elif text.startswith("\\\\?\\"):
        text = text[4:]
    return len(text.encode("utf-16-le")) // 2


def check_return_paths(archive_path, directory, *, max_bytes=MAX_ARCHIVE_BYTES, storage_kind=None):
    """Check every eventual/staging path before creating any return files."""
    root = local_path(directory).resolve()
    with zipfile.ZipFile(archive_path) as archive:
        rows = _validated_inventory(archive, max_bytes, storage_kind)
    longest, longest_member, legacy = 0, None, 0
    for row in rows:
        relative = _safe_name(row["path"])
        staged = root / ".transfer-xxxxxxxx" / Path(*relative.parts)
        length = _path_length(staged)
        if length > longest:
            longest, longest_member = length, row["path"]
        legacy += length >= 260
        if os.name == "nt":
            for part in relative.parts:
                stem = part.split(".")[0].upper()
                if (
                    any(c in part for c in '<>"|?*')
                    or any(ord(c) < 32 for c in part)
                    or stem in {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
                    or stem
                    in {
                        f"{prefix}{n}"
                        for prefix in ("COM", "LPT")
                        for n in (*range(1, 10), "¹", "²", "³")
                    }
                    or _path_length(part) > 255
                    or length >= 32760
                ):
                    raise ValueError(
                        f"回收路径预检失败；阶段=解包前；包内文件存在=是；成员={row['path']}；"
                        f"临时路径长度={length}；原因=Windows 不支持的名称或路径长度；"
                        "请检查回传包命名，不要重投计算"
                    )
    return {
        "status": "passed",
        "file_count": len(rows),
        "longest_staged_path_length": longest,
        "longest_member": longest_member,
        "legacy_limit_paths": legacy,
        "windows_extended_paths": os.name == "nt",
    }


@contextmanager
def _return_path_error(phase, member, path):
    try:
        yield
    except OSError as error:
        raise ValueError(
            f"回收文件操作失败；阶段={phase}；包内文件存在=是；成员={member}；"
            f"本地路径={path}；路径长度={_path_length(path)}；"
            f"系统错误码={getattr(error, 'winerror', None) or error.errno}；原因={error.strerror or error}；"
            "请检查路径、磁盘空间和访问权限，保留回传包，不要重投计算"
        ) from error


def import_bundle(
    archive_path,
    directory,
    *,
    max_bytes=MAX_ARCHIVE_BYTES,
    storage_kind=None,
    extra_result_suffixes=(),
):
    """Validate the whole archive before publishing; refuse differing existing files."""
    check_return_paths(archive_path, directory, max_bytes=max_bytes, storage_kind=storage_kind)
    root = local_path(directory).resolve()
    with _return_path_error("创建回收目录", "归档已通过清单校验", root):
        root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        rows = _validated_inventory(archive, max_bytes, storage_kind)
        with (
            _return_path_error(
                "创建或清理解包暂存目录", "归档已通过清单校验", root / ".transfer-xxxxxxxx"
            ),
            tempfile.TemporaryDirectory(prefix=".transfer-", dir=root) as temp,
        ):
            staged = Path(temp)
            targets = []
            for row in rows:
                relative = _safe_name(row["path"])
                if (
                    storage_kind is None
                    and relative.name not in RESULT_NAMES
                    and relative.suffix.lower()
                    not in {
                        ".vasp",
                        ".poscar",
                        ".json",
                        ".gz",
                        *extra_result_suffixes,
                    }
                ):
                    raise ValueError(f"Unexpected result file: {relative}")
                target = root.joinpath(*relative.parts)
                target.resolve().relative_to(root)
                candidate = staged.joinpath(*relative.parts)
                with _return_path_error("解包与校验", row["path"], candidate):
                    present = target.exists()
                    if present and (
                        not target.is_file()
                        or target.stat().st_size != row["size"]
                        or checksum(target) != row["sha256"]
                    ):
                        raise ValueError(f"Existing result differs: {target}")
                    if not present:
                        candidate.parent.mkdir(parents=True, exist_ok=True)
                    digest, size = hashlib.sha256(), 0
                    with (
                        archive.open(row["path"]) as source,
                        (nullcontext() if present else candidate.open("wb")) as output,
                    ):
                        for chunk in iter(lambda: source.read(1024 * 1024), b""):
                            size += len(chunk)
                            if size > row["size"]:
                                break
                            digest.update(chunk)
                            if output is not None:
                                output.write(chunk)
                    if size != row["size"] or digest.hexdigest() != row["sha256"]:
                        raise ValueError(f"Result checksum mismatch: {relative}")
                if not present:
                    targets.append((candidate, target))
            for candidate, target in sorted(
                targets, key=lambda pair: pair[1].name.endswith("finished.json")
            ):
                with _return_path_error("发布已校验文件", str(target.relative_to(root)), target):
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if not target.exists():
                        os.replace(candidate, target)
    return len(rows)


def import_registered_bundles(directories, *, locations=None):
    errors = []
    sources = {Path(p): Path(p) for p in directories if p}
    sources.update({Path(source): target for source, target in (locations or {}).items()})
    for root, target in sorted(sources.items()):
        if not root.is_dir():
            continue
        if isinstance(target, dict):
            failure = dispatch_failure(root)
            if failure:
                errors.append({"archive": str(root / "diagnostics.zip"), "reason": failure})
        for archive in _registered_archives(root):
            receipt = _archive_receipt(root, archive)
            digest = checksum(archive)
            if receipt.is_file() and receipt.read_text(encoding="utf-8") == digest:
                continue
            try:
                destination = target
                if isinstance(target, dict):
                    destination = target["directory"]
                    with zipfile.ZipFile(archive) as zipped:
                        binding = _read_manifest(zipped).get("batch_binding")
                    expected = {
                        "batch": target["batch"],
                        "input_sha256": checksum(target["input_archive"]),
                    }
                    if binding != expected:
                        raise ValueError("returned_package_binding_mismatch")
                    if target.get("allowed_prefixes"):
                        with zipfile.ZipFile(archive) as zipped:
                            rows = _validated_inventory(zipped, MAX_ARCHIVE_BYTES, None)
                        for row in rows:
                            path = _safe_name(row["path"])
                            scoped = any(
                                path.as_posix().startswith(prefix)
                                for prefix in target["allowed_prefixes"]
                            )
                            runtime = (
                                path.parent.as_posix() in target.get("runtime_roots", [])
                                and path.name.startswith("gpu-job-")
                                and path.name.endswith(".runtime.json")
                            )
                            if not scoped and not runtime:
                                raise ValueError("recovery_result_outside_original_scope")
                import_bundle(archive, destination)
                receipt.parent.mkdir(exist_ok=True)
                receipt.write_text(digest, encoding="utf-8")
            except (
                OSError,
                ValueError,
                KeyError,
                TypeError,
                zipfile.BadZipFile,
            ) as error:
                errors.append({"archive": str(archive), "reason": str(error)})
    return errors


def registered_return_locations(state):
    """Only persisted local handoffs may select an archive's import root."""
    from phase_agent.tools.remote.legacy_recovery import _original_source_folder

    locations = {}
    original_folders = {}

    def original_folder(handoff):
        key = str(handoff["folder"])
        if key not in original_folders:
            original_folders[key] = _original_source_folder(state, handoff)
        return original_folders[key]

    rows = list(state.get("slurm_batches") or [])
    for job in (state.get("remote_finetune_jobs") or {}).values():
        if job.get("activated") or job.get("status") in {"abandoned", "cancelled", "superseded"}:
            continue
        rows.append(job)
        rows.extend({"handoff": h} for h in (job.get("transfer_handoffs") or {}).values())
        if (job.get("training_handoff") or {}).get("handoff"):
            rows.append(job["training_handoff"])
    for row in rows:
        handoff = row.get("handoff") or {}
        if handoff.get("layout_version") != 4:
            continue
        folder = Path(handoff["folder"])
        output = Path(handoff["return_directory"])
        if not folder.name.endswith("_input") or output != folder.with_name(
            folder.name[:-6] + "_output"
        ):
            raise ValueError("batch_output_directory_mismatch")
        target = {
            "directory": handoff["import_directory"],
            "batch": original_folder(handoff)[:-6],
            "input_archive": handoff["upload_archive"],
        }
        if str(output) in locations and locations[str(output)] != target:
            raise ValueError("batch_output_import_root_conflict")
        locations[str(output)] = target
    from phase_agent.tools.remote.legacy_recovery import recovery_handoffs

    for handoff in recovery_handoffs(state):
        folder = Path(handoff["folder"])
        locations[handoff["return_directory"]] = {
            "directory": handoff["import_directory"],
            "batch": original_folder(handoff)[:-6],
            "input_archive": handoff["upload_archive"],
            "allowed_prefixes": handoff["allowed_prefixes"],
            "runtime_roots": handoff["runtime_roots"],
        }
    return locations


def dispatch_failure(root):
    archive = Path(root) / "diagnostics.zip"
    if not archive.is_file():
        return None
    try:
        with zipfile.ZipFile(archive) as zipped:
            if zipped.getinfo("dispatch-error.json").file_size > 65536:
                raise ValueError("oversized_dispatch_diagnostic")
            report = json.loads(zipped.read("dispatch-error.json"))
            if report.get("error"):
                return "remote_dispatch_failed:" + str(report["error"])
    except (OSError, ValueError, KeyError, TypeError, AttributeError, zipfile.BadZipFile) as error:
        return str(error)
    return None


def registered_result_directories(state):
    directories = set()
    for row in state.get("slurm_batches", []):
        handoff = row.get("handoff") or {}
        if handoff.get("import_directory"):
            directories.add(handoff["import_directory"])
        if row.get("results_directory"):
            directories.add(str(row["results_directory"]))
        elif row.get("upload_directory"):
            upload = Path(row["upload_directory"])
            directories.add(
                str(
                    (upload.parent.parent if upload.parent.name == "inputs" else upload.parent)
                    / "results"
                )
            )
    return directories


def _registered_archives(root):
    root = Path(root)
    archives = sorted(
        [
            *root.glob("*.results.zip"),
            *(root / "transfer").glob("*.results.zip"),
            *(root / "return-results").glob("*.results.zip"),
        ]
    )
    from phase_agent.tools.remote.submission_storage import is_storage_archive

    return [archive for archive in archives if not is_storage_archive(archive)]


def _archive_receipt(root, archive):
    root = Path(root)
    name = archive.relative_to(root).as_posix().replace("/", "__")
    return root / ".transfer_receipts" / (name + ".sha256")


def has_registered_return(state, *, ignore_known_diagnostics=False):
    state = _pending_return_state(state)
    for batch in (state.get("relax_mc_batches") or {}).values():
        archive = Path(batch.get("expected_results_archive") or "")
        if archive.is_file() and batch.get("import_checksum") != checksum(archive):
            return True
    directories = registered_result_directories(state)
    locations = registered_return_locations(state)
    directories.update(locations)
    directories.update(
        str(Path(job["directory"]))
        for job in (state.get("remote_finetune_jobs") or {}).values()
        if job.get("directory")
        and not job.get("activated")
        and job.get("status") not in {"abandoned", "cancelled", "superseded"}
    )
    directories.update(
        str(Path(job["directory"]) / "results")
        for job in (state.get("remote_finetune_jobs") or {}).values()
        if job.get("directory")
        and not job.get("activated")
        and job.get("status") not in {"abandoned", "cancelled", "superseded"}
    )
    known_failures = {}
    if ignore_known_diagnostics:
        for row in (state.get("result_collection") or {}).get("historical_transfer_errors") or []:
            if isinstance(row, dict) and row.get("archive") and row.get("reason"):
                known_failures[str(Path(row["archive"]))] = row["reason"]
    for source in locations:
        reason = dispatch_failure(source)
        if reason and known_failures.get(str(Path(source) / "diagnostics.zip")) != reason:
            return True
    return any(
        not _archive_receipt(root, archive).is_file()
        or _archive_receipt(root, archive).read_text(encoding="utf-8") != checksum(archive)
        for root in directories
        for archive in _registered_archives(root)
    )


def _pending_return_state(state):
    """Project return scanning onto batches owning unresolved tasks.

    Historical archives remain available to explicit recovery/backlog paths,
    but they should not be checksum-scanned on every read while a newer batch
    is still waiting.  With no unresolved tasks, retain the legacy full scan.
    """
    from phase_agent.tools.state.task_waiting import awaiting_task_result

    active_tasks = [row for row in state.get("tasks") or [] if awaiting_task_result(row)]
    if not active_tasks:
        return state
    task_ids = {row.get("task_id") for row in active_tasks}
    bundle_ids = {
        row.get("relax_mc_bundle_id") for row in active_tasks if row.get("relax_mc_bundle_id")
    }
    batches = [
        row
        for row in state.get("slurm_batches") or []
        if task_ids.intersection(row.get("task_ids") or [])
        or row.get("batch_id") in bundle_ids
        or row.get("relax_mc_bundle_id") in bundle_ids
    ]
    projected = dict(state)
    projected["slurm_batches"] = batches
    if bundle_ids:
        projected["relax_mc_batches"] = {
            key: row
            for key, row in (state.get("relax_mc_batches") or {}).items()
            if key in bundle_ids
        }
    return projected


def publish_return(handoff_directory, results_relative):
    """Called by each job's exit hook; publish one ZIP per result operation."""
    handoff = Path(handoff_directory).resolve()
    relative = _safe_name(results_relative)
    results = handoff.joinpath(*relative.parts)
    results.resolve().relative_to(handoff)
    if not results.is_dir():
        return None
    # The operation lock covers collection and publishing, including concurrent jobs.
    with _archive_lock(results):
        if handoff.name.endswith("_input") and (handoff / "inputs/run_training.sh").is_file():
            context = {"input_directory": str((handoff / "inputs").resolve())}
            (results / "remote_context.json").write_text(json.dumps(context), encoding="utf-8")
        files = _result_files(results)
        for directory in results.iterdir():
            if (
                directory.is_dir()
                and (directory / "task.finished.json").is_file()
                and (directory / "result.json").is_file()
            ):
                files.extend(_result_files(directory))
        files.extend(results.glob("*.runtime.json"))
        if not files:
            return None
        name = "__".join(relative.parts) + ".results.zip"
        destination = (
            handoff.with_name(handoff.name[:-6] + "_output")
            if handoff.name.endswith("_input")
            else handoff / "return-results"
        )
        binding = (
            {"batch": handoff.name[:-6], "input_sha256": checksum(handoff / "inputs.zip")}
            if handoff.name.endswith("_input")
            else None
        )
        return create_bundle(handoff, files, destination / name, kind="results", binding=binding)


if __name__ == "__main__":
    import sys

    publish_return(sys.argv[1], sys.argv[2])


def validate_bundle(archive_path, *, max_bytes=MAX_ARCHIVE_BYTES, extra_result_suffixes=()):
    """Check every payload without extracting or writing any file."""
    with zipfile.ZipFile(archive_path) as archive:
        rows = _validated_inventory(archive, max_bytes, None)
        for row in rows:
            relative = _safe_name(row["path"])
            if relative.name not in RESULT_NAMES and relative.suffix.lower() not in {
                ".vasp",
                ".poscar",
                ".json",
                ".gz",
                *extra_result_suffixes,
            }:
                raise ValueError(f"Unexpected result file: {relative}")
            digest = hashlib.sha256()
            size = 0
            with archive.open(row["path"]) as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    size += len(chunk)
                    digest.update(chunk)
            if size != row["size"] or digest.hexdigest() != row["sha256"]:
                raise ValueError(f"Result checksum mismatch: {relative}")
        return len(rows)
