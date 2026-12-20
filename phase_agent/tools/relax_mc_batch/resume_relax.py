"""Restart a paused initial Relax wave from verified results in a fresh work tree."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil

from phase_agent.analysis.convergence.mlip_relaxation import relaxation_failure
from phase_agent.persistence.ledger.phase_data_manager import PhaseDataManager
from phase_agent.science.mlip.initial_feature_warning import initial_relax_view
from phase_agent.tools.relax_mc_batch.analysis import feedback, next_mc
from phase_agent.tools.relax_mc_batch.dependencies import advance
from phase_agent.tools.relax_mc_batch.files import read, rebase, write
from phase_agent.tools.relax_mc_batch.run import SlurmIO, checkpoint, validate_frozen_inputs
from phase_agent.tools.relax_mc_batch.upload_driver import prepare_work
from phase_agent.tools.remote.integrity import file_checksum, verify_result
from phase_agent.tools.remote.resolve_local_relax_structure import resolve_local_relax_structure
from phase_agent.tools.state.normalize_task_result import normalize_task_result


def _inside(root, path):
    path = (root / path).resolve()
    path.relative_to(root)
    return path


def _worker_receipt(source, retry, prior, meta):
    worker = _inside(source, prior["input_path"]).parent
    if (
        prior["status"] == "pending"
        and (meta.get("initial_submission_recovery") or {}).get("status") == "awaiting_relax_review"
    ):
        # A held controller never collected either shard. Use the exact worker
        # slots, not an unbound scan or the newest copy in the export tree.
        alternate = _inside(retry, Path("inputs") / worker.parent.name / worker.name)
        matches = [p for p in (worker, alternate) if (p / "result.json").is_file()]
        if len(matches) != 1:
            raise ValueError("missing_or_ambiguous_relax:" + prior["task_id"])
        worker = matches[0]
        return worker, worker / "result.json"
    path = _inside(source, prior["calculation_result_path"])
    if prior["status"] in {"failed", "timeout"}:
        worker = _inside(retry, Path("inputs") / worker.parent.name / worker.name)
        path = _inside(retry, Path("results") / path.parent.name / "result.json")
    elif prior["status"] != "completed":
        raise ValueError("unsettled_relax:" + prior["task_id"])
    return worker, path


def _review(task, raw, thresholds, checksum):
    from phase_agent.tools.relax_mc_batch.threshold_transition import review_relax_task
    from phase_agent.tools.relax_mc_batch.transition_effective import effective_relax_result

    old, new = thresholds
    monitor = raw["outputs"]["extrapolation_monitor"]
    if monitor.get("feature_difference_threshold") != old or any(
        e.get("threshold") != old for e in monitor["failures"]
    ):
        raise ValueError("relax_monitor_threshold_mismatch")
    review = review_relax_task(task, raw, old, new)
    review["result_sha256"] = checksum
    return effective_relax_result(raw, review, thresholds=thresholds)


def collect_relax(source, retry, manifest, *, destination=None, warn=False, thresholds=None):
    """Bind signed result bytes and final structures to the original task inventory."""
    old = read(source / "workflow_state.json")
    meta = old["relax_mc_remote"]
    if meta.get("phase") != 0 or meta.get("status") != "paused" or meta.get("completed_mc_waves"):
        raise ValueError("requires_paused_initial_relax")
    state = deepcopy(manifest["initial_state"])
    tasks = {row["task_id"]: row for row in old["tasks"]}
    ids = [row["task_id"] for row in state["tasks"]]
    if (
        not ids
        or len(tasks) != len(old["tasks"])
        or len(set(ids)) != len(ids)
        or set(ids) != tasks.keys()
    ):
        raise ValueError("relax_inventory_mismatch")
    if warn and not (
        manifest["bootstrap_first_mc"]
        and manifest["dft_sampling_policy"] == "gs_dft_trajectory_direct_v1"
    ):
        raise ValueError("initial_warning_requires_first_search")
    digest = hashlib.sha256()
    results = []
    for task in state["tasks"]:
        tid = task["task_id"]
        prior = tasks[tid]
        if (
            task["stage"] != "relax_and_feature"
            or task["relax_mc_bundle_id"] != manifest["bundle_id"]
            or any(
                task[key] != prior[key]
                for key in (
                    "task_key",
                    "structure_id",
                    "branch_id",
                    "model_version",
                    "config_version",
                    "relax_mc_bundle_id",
                    "stage",
                )
            )
        ):
            raise ValueError("relax_identity_mismatch:" + tid)
        worker, path = _worker_receipt(source, retry, prior, meta)
        marker = path.with_name("task.finished.json")
        verified = verify_result(path, marker, prior)
        if not verified["valid"]:
            raise ValueError("invalid_relax_receipt:" + tid)
        raw = verified["result"]
        digest.update(verified["marker"]["result_checksum"].encode())
        geometry = path.with_name("initial_relaxed.vasp")
        if (
            raw.get("structure_id") != task["structure_id"]
            or file_checksum(geometry) != raw["outputs"]["structure_checksum"]
        ):
            raise ValueError("relax_structure_mismatch:" + tid)
        view = (
            _review(task, raw, thresholds, verified["marker"]["result_checksum"])
            if thresholds
            else initial_relax_view(
                dict(task, initial_feature_warning=warn or task.get("initial_feature_warning")), raw
            )
        )
        if (
            view["status"] != "completed"
            or view.get("converged") is not True
            or view.get("checks_passed") is False
            or relaxation_failure(view, require_optimizer=True)
        ):
            raise ValueError("relax_quality_failed:" + tid)
        trajectory = next(
            (
                folder / name
                for folder in (worker, path.parent)
                for name in ("initial_relax_traj.json.gz", "initial_relax_traj.json")
                if (folder / name).is_file()
            ),
            None,
        )
        if trajectory is None or not trajectory.stat().st_size:
            raise ValueError("missing_relax_trajectory:" + tid)
        folder = path.parent
        if destination is not None:
            folder = destination / "recovered_relax" / path.parent.name
            folder.mkdir(parents=True, exist_ok=False)
            for item in (path, marker, geometry, trajectory):
                shutil.copyfile(item, folder / item.name)
            if file_checksum(folder / path.name) != verified["marker"]["result_checksum"]:
                raise ValueError("relax_copy_changed:" + tid)
        resolved = resolve_local_relax_structure(view, folder)
        if resolved is None:
            raise ValueError("relax_structure_unavailable:" + tid)
        # Old workers may echo operational paths from the original job.
        # Resolve only local artifacts in the recovered view, never in signed JSON.
        for key in (
            "input_path",
            "calculation_directory",
            "structure_path",
            "calculation_result_path",
        ):
            resolved.pop(key, None)
        task.update(
            batch_id=prior["batch_id"],
            task_checksum=prior["task_checksum"],
            calculation_result_path=str(folder / "result.json"),
            result_path=str(folder / "result.json"),
        )
        results.append(normalize_task_result(dict(task, object_id=task["structure_id"]), resolved))
    return state, results, digest.hexdigest()


def resume_relax(
    source,
    retry,
    *,
    bundle_id,
    archive_sha256,
    warn=False,
    destination=None,
    expected_digest=None,
    threshold=None,
    allocated=False,
    exclude_mc_starts=(),
    io=None,
):
    source, retry = Path(source).resolve(), Path(retry).resolve()
    if threshold is not None and destination and not allocated:
        raise ValueError("reviewed_threshold_requires_allocated_continuation")
    if allocated:
        import os

        if not destination or not os.environ.get("SLURM_JOB_ID") or io is not None:
            raise ValueError("existing_slurm_allocation_required")
    archive = source.parent / "inputs.zip"
    if (
        file_checksum(archive) != archive_sha256
        or (source / ".input_fingerprint").read_text().strip() != archive_sha256
    ):
        raise ValueError("original_archive_changed")
    validate_frozen_inputs(source)
    if read(source / "batch.json")["bundle_id"] != bundle_id:
        raise ValueError("source_bundle_changed")
    work = source
    if destination is not None:
        if not expected_digest:
            raise ValueError("review_digest_required")
        destination = Path(destination).resolve()
        if (
            not destination.name.endswith("_input")
            or destination.with_name(destination.name[:-6] + "_output").exists()
        ):
            raise ValueError("fresh_recovery_input_required")
        # Exclusive creation also prevents duplicate controller submissions.
        destination.mkdir()
        shutil.copyfile(archive, destination / "inputs.zip")
        work = prepare_work(destination)
        if file_checksum(work / "batch.json") != file_checksum(source / "batch.json"):
            raise ValueError("frozen_manifest_changed")
    manifest = rebase(read(work / "batch.json"), work)
    thresholds = None
    if threshold is not None:
        if warn:
            raise ValueError("conflicting_relax_review_policies")
        monitor = manifest["config"]["mlip"]["collapse_monitor"]
        thresholds = (monitor["initial_relax_threshold"], threshold)
    state, results, digest = collect_relax(
        source,
        retry,
        manifest,
        destination=work if destination else None,
        warn=warn,
        thresholds=thresholds,
    )
    summary = dict(
        bundle_id=bundle_id, relax_count=len(results), result_digest=digest, warning_policy=warn
    )
    if exclude_mc_starts:
        if not set(exclude_mc_starts) <= {task["task_id"] for task in state["tasks"]}:
            raise ValueError("unknown_excluded_start")
        summary["excluded_mc_starts"] = sorted(set(exclude_mc_starts))
    if thresholds:
        summary["thresholds"] = thresholds
    if destination is None:
        return dict(summary, status="preview", submitted=False)
    if digest != expected_digest:
        raise ValueError("relax_results_changed")
    data = manifest["manager"]
    manager = PhaseDataManager(data["boundary"], data.get("system_config"))
    manager.data = data
    state = feedback(
        state, results, manager, manifest["phase_references"], work, manifest["model_version"]
    )
    if state.get("scientific_feedback_errors") or any(
        t.get("status") != "completed" for t in state["tasks"]
    ):
        raise ValueError("relax_feedback_incomplete")
    state["relax_mc_remote"] = dict(
        phase=1, completed_mc_waves=[], status="paused", recovered_relax=summary
    )
    checkpoint(work, state, manager)
    plan = next_mc(state, manager, manifest, work, 0)
    if not plan["actions"]:
        raise ValueError("mc_plan_unavailable:" + str(plan.get("reason") or plan["status"]))
    state = plan["state"]
    state["relax_mc_remote"]["status"] = "running"
    checkpoint(work, state, manager)
    if allocated:
        return _continue_allocated(work, manifest, threshold)
    return advance(work, manifest, io or SlurmIO())


def _continue_allocated(work, manifest, threshold):
    import os
    from phase_agent.tools.relax_mc_batch.files import gpu_profile
    from phase_agent.tools.relax_mc_batch.run import execute_allocated_mc, run_waves
    from phase_agent.tools.relax_mc_batch.upload_driver import publish_output
    from phase_agent.tools.remote.run_mlip_batch import _reuse_calculators

    validate_frozen_inputs(work)
    if threshold is not None:
        manifest["config"]["mlip"]["collapse_monitor"]["initial_relax_threshold"] = threshold
    profile = gpu_profile(manifest["stage_profiles"], "deep_search")
    profile.pop("partition_pool", None)
    profile["slurm_options"].update(
        partition=os.environ["SLURM_JOB_PARTITION"],
        mem=str(int(os.environ["SLURM_MEM_PER_NODE"])) + "M",
    )
    previous = os.environ.get("PHASE_DEFER_RESULT_ARCHIVE")
    os.environ["PHASE_DEFER_RESULT_ARCHIVE"] = "1"
    try:
        with _reuse_calculators():
            outcome = run_waves(work, manifest, None, execute_allocated_mc, 0)
    finally:
        if previous is None:
            os.environ.pop("PHASE_DEFER_RESULT_ARCHIVE", None)
        else:
            os.environ["PHASE_DEFER_RESULT_ARCHIVE"] = previous
    publish_output(work, outcome)
    return outcome


def add_arguments(parser):
    for key in ("source", "retry", "bundle-id", "archive-sha256"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument(
        "--warn", action="store_true", help="Apply approved first-search feature warning policy"
    )
    parser.add_argument(
        "--destination", help="Fresh *_input directory for an approved continuation"
    )
    parser.add_argument("--expected-digest")
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--exclude-mc-start", action="append", default=[])
    parser.add_argument("--allocated", action="store_true", help="Run MC in the current GPU job")
    parser.add_argument("--submit", action="store_true")


def run_recovery(args):
    if args.submit != bool(args.destination) or args.submit != bool(args.expected_digest):
        raise ValueError("submission_requires_destination_and_expected_digest")
    return resume_relax(
        args.source,
        args.retry,
        bundle_id=args.bundle_id,
        archive_sha256=args.archive_sha256,
        warn=args.warn,
        threshold=args.threshold,
        allocated=args.allocated,
        exclude_mc_starts=args.exclude_mc_start,
        destination=args.destination,
        expected_digest=args.expected_digest,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    outcome = run_recovery(parser.parse_args())
    print(json.dumps(outcome, indent=2))
    raise SystemExit(0 if outcome["status"] in {"preview", "queued", "completed"} else 1)
