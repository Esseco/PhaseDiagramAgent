"""Recover a reviewed, immutable set of external outputs without accepting a scientific round."""

import csv
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from filelock import FileLock

from phase_agent.analysis.feedback.analysis_steps import _hash, publish_step
from phase_agent.analysis.feedback.output_paths import (
    analysis_metadata_directory,
    clean_output_root,
)
from phase_agent.analysis.feedback.physical_layout import managed_alias, organize_physical_layout


def scope_digest(tasks):
    keys = ("task_id", "task_key", "structure_id", "model_version", "config_version")
    rows = sorted([[task[k] for k in keys] for task in tasks])
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def recovery_status(directory):
    path = analysis_metadata_directory(directory) / "external_recovery.json"
    if not path.is_file():
        return None
    record = json.loads(path.read_text(encoding="utf8"))
    return {
        "status": "external_review_only",
        "report": str(path),
        "batches": record["batches"],
        "bound_relaxations": record["bound_relaxations"],
        "warning": "外部计算已记录，不能按旧待办重投。正式科学验收与模型激活请查工作流台账。",
    }


def externally_finished(state):
    """Match only the original task scope, never a later batch with recycled IDs."""
    directory = state.get("analysis_output_directory")
    if not directory:
        return {}
    record = recovery_status(directory)
    if not record:
        return {}
    result = {}
    for row in record["batches"]:
        bundle = row.get("bundle_id")
        if not bundle:
            continue
        tasks = [
            t
            for t in state.get("tasks", [])
            if t.get("relax_mc_bundle_id") == bundle and t.get("stage") == "relax_and_feature"
        ]
        if tasks and len(tasks) == row["count"] and scope_digest(tasks) == row["scope_sha256"]:
            result[bundle] = [t["task_id"] for t in tasks if t.get("status") == "pending"]
    return {k: v for k, v in result.items() if v}


def _source(root, relative):
    rel = Path(relative)
    if (
        rel.is_absolute()
        or rel.drive
        or ".." in rel.parts
        or not rel.parts
        or not re.fullmatch(r"epoch[0-9]+", rel.parts[0])
    ):
        raise ValueError("invalid_review_path")
    path = root / rel
    if not path.resolve().is_relative_to(root):
        raise ValueError("review_outside_project")
    for item in [path, *path.parents]:
        if item == root:
            break
        if (item.is_symlink() or item.is_junction()) and not managed_alias(root, item):
            raise ValueError("unexpected_review_link")
    return path


def _quality(table, model, stage):
    """Screen energy data only. No invented atom geometries, model activation or publication."""
    from phase_agent.analysis.phase.phase_quality import diagnose_phase_diagram
    from phase_agent.analysis.phase.phase_quality_comparison import publish_quality_comparison

    with table.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or len({row["record_id"] for row in rows}) != len(rows):
        raise ValueError("invalid_review_records")
    entries = [
        dict(
            record_id=r["record_id"],
            phase=r["phase"],
            source_version=model,
            composition={"Na": float(r["x_Na_per_O2"]), "O": 2},
            eform_per_O2=float(r["eform_per_O2"]),
        )
        for r in rows
    ]
    snapshot = dict(version=_hash(table), entries=entries, model_version=model, status="completed")
    view = dict(active_model_version=model, phase_diagrams={"mlip": snapshot})
    report = diagnose_phase_diagram(view, snapshot=snapshot)
    comparison = publish_quality_comparison(view, report, directory=stage)
    if comparison["status"] != "completed":
        raise ValueError("review_hd_unavailable")
    return comparison["plot_paths"][0], len(entries)


def _preflight(root, state, request):
    if (
        not request.get("batches")
        or not request.get("steps")
        or not request.get("checksums")
        or request["root"] != str(root)
    ):
        raise ValueError("missing_review_binding")
    bound = {}
    for batch in request["batches"]:
        if (
            not batch.get("label")
            or not batch.get("detail")
            or not re.fullmatch(r"epoch[0-9]+", batch["epoch"])
            or not batch["source"]
            or not re.fullmatch("[a-f0-9]{64}", batch["sha256"])
            or type(batch["count"]) is not int
            or batch["count"] < 1
        ):
            raise ValueError("invalid_external_batch")
        if batch.get("bundle_id"):
            bundle = batch["bundle_id"]
            tasks = [
                t
                for t in state["tasks"]
                if t.get("relax_mc_bundle_id") == bundle and t.get("stage") == "relax_and_feature"
            ]
            if (
                bundle not in state.get("relax_mc_batches", {})
                or len(tasks) != batch["count"]
                or scope_digest(tasks) != batch["scope_sha256"]
            ):
                raise ValueError("external_task_identity_mismatch")
            bound[bundle] = len(tasks)
    sources = {}
    for name, expected in request["checksums"].items():
        path = _source(root, name)
        if not path.is_file() or _hash(path) != expected:
            raise ValueError("review_checksum_mismatch:" + name)
        sources[name] = path
    figures = {}
    for figure in request.get("figures", []):
        source = sources[figure["path"]]
        model = figure["model"]
        if (
            source.suffix != ".png"
            or not re.fullmatch(r"[A-Za-z0-9_-]+", model)
            or figure["kind"] not in {"loss", "parity"}
        ):
            raise ValueError("invalid_training_figure")
        epoch = source.relative_to(root).parts[0]
        target = _source(root, f"{epoch}/Test_Error/{model}/{figure['kind']}.png")
        if target in figures or (target.exists() and _hash(target) != _hash(source)):
            raise ValueError("review_figure_conflict")
        figures[target] = source
    archive = set()
    for name in request.get("archive", []):
        path = _source(root, name)
        parts = path.relative_to(root).parts
        if not (
            parts[1:] == ("training",)
            or (
                len(parts) == 3
                and parts[1] == "phase_diagram"
                and re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", parts[2])
                and parts[2] not in {"latest", "versions"}
            )
        ):
            raise ValueError("invalid_review_archive")
        if not path.is_dir() or not any(f.is_relative_to(path) for f in sources.values()):
            raise ValueError("unbound_review_archive")
        if not managed_alias(root, path) and (root / "history" / name).exists():
            raise ValueError("review_archive_conflict")
        if any(f.is_file() and f not in sources.values() for f in path.rglob("*")):
            raise ValueError("unlisted_review_file")
        archive.add(path)
    return bound, sources, archive, figures


def _restore(root, state, request, metadata):
    from phase_agent.analysis.feedback.export_dft_products import _publish_bytes

    receipt = metadata / "external_recovery.json"
    if receipt.is_file():
        prior = json.loads(receipt.read_text(encoding="utf8"))
        old = prior["request"]
        # Permit append-only extensions. Never rewrite prior evidence.
        for key in ("batches", "steps", "archive", "figures"):
            previous = old.get(key, [])
            if request.get(key, [])[: len(previous)] != previous:
                raise ValueError("external_recovery_conflict")
        if not old["checksums"].items() <= request["checksums"].items():
            raise ValueError("external_recovery_conflict")
    bound, sources, archive, figures = _preflight(root, state, request)
    prior_steps = len(prior["request"]["steps"]) if receipt.is_file() else 0
    planned = []
    seen = set()
    order = {}
    for step in request["steps"]:
        epoch = step["epoch"]
        if (
            not re.fullmatch(r"epoch[0-9]+", epoch)
            or step["id"] in seen
            or step["ordinal"] != order.get(epoch, 0)
        ):
            raise ValueError("review_step_order")
        seen.add(step["id"])
        order[epoch] = step["ordinal"] + 1
    with TemporaryDirectory(dir=metadata) as tmp:
        for n, step in enumerate(request["steps"]):
            epoch, kind, model = step["epoch"], step["kind"], step["model"]
            files = {k: sources[v] for k, v in step["files"].items()}
            if (
                not files
                or not model
                or any(p.relative_to(root).parts[0] != epoch for p in files.values())
                or any(
                    not re.fullmatch(r"[A-Za-z0-9_-]+[.](png|csv|svg|pdf|json)", k)
                    or Path(k).suffix != p.suffix
                    for k, p in files.items()
                )
            ):
                raise ValueError("review_file_scope_mismatch")
            if n < prior_steps:
                from phase_agent.analysis.feedback.analysis_events import _existing

                row = _existing(root, epoch, "review:" + step["id"])
                if not row or row["ordinal"] != step["ordinal"]:
                    raise ValueError("external_review_step_missing")
                continue
            info = {
                "model_version": model,
                "evidence": "external_review_only",
                "scope": step["scope"],
            }
            if kind in {"update_phasediagram", "relaxmc"}:
                hd, count = _quality(files["phase_diagram.csv"], model, Path(tmp) / str(n))
                files["hd_cross.png"] = hd
                info.update(records=count, diagnostic="energy only, source branches")
            elif step.get("method"):
                info["sampling_method"] = step["method"]
            planned.append(
                dict(
                    epoch=epoch,
                    kind=kind,
                    files=files,
                    information=info,
                    event_id="review:" + step["id"],
                    expected_ordinal=step["ordinal"],
                )
            )
        for event in planned:
            publish_step(root, **event)
    for target, source in figures.items():
        if not target.exists():
            _publish_bytes(target, source.read_bytes())
        if _hash(target) != request["checksums"][source.relative_to(root).as_posix()]:
            raise ValueError("review_figure_changed")
    if archive and any(not managed_alias(root, p) for p in archive):
        organize_physical_layout(root, review_sources=archive)
    if not receipt.exists() or prior["request"] != request:
        record = dict(request=request, batches=request["batches"], bound_relaxations=bound)
        _publish_bytes(receipt, (json.dumps(record, ensure_ascii=False, indent=2) + "\n").encode())


def organize_clean_outputs(state, directory, request=None):
    from phase_agent.analysis.feedback.folder_navigation import publish_folder_navigation

    root = Path(directory).resolve()
    if (
        not clean_output_root(root)
        or not root.is_dir()
        or Path(state.get("analysis_output_directory") or root).resolve() != root
    ):
        raise ValueError("unregistered_output_root")
    metadata = analysis_metadata_directory(root)
    if metadata.resolve() != root.parent / ".phase" / "analysis":
        raise ValueError("unsafe_review_metadata")
    metadata.mkdir(exist_ok=True)
    with FileLock(str(metadata / "publication.lock"), timeout=30):
        if request is not None:
            _restore(root, state, request, metadata)
        publish_folder_navigation(root)
        return {
            "status": "completed",
            "external_computation": recovery_status(root),
            "epochs": sorted(
                p.name for p in root.iterdir() if re.fullmatch(r"epoch[0-9]+", p.name)
            ),
        }
