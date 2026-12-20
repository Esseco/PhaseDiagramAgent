"""Recover completed history batches from verified training jobs."""

import hashlib
import json
from pathlib import Path


def _result_fingerprint(job):
    from phase_agent.tools.local.recover_remote_training import training_result_files

    root = Path(job["directory"]) / "results"
    files = {name: root / name for name in training_result_files(job)}
    selected = job.get("model_manifest_file") or (job.get("training_handoff") or {}).get(
        "manifest_result"
    )
    if selected:
        path = Path(selected).resolve()
        if (
            path.parent != root.resolve()
            or not path.name.startswith("models-")
            or path.suffix != ".json"
        ):
            raise ValueError("history_completed_result_manifest_invalid")
        files["models.json"] = path
    digest = hashlib.sha256()
    try:
        for name, path in files.items():
            digest.update(name.encode())
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
    except OSError as error:
        raise ValueError("history_completed_result_unavailable") from error
    return digest.hexdigest()


def completed_batch(state, *, pool_version, feature_version):
    """Return the last verified batch; unfinished or unbound jobs never advance it."""
    completed = {}
    for job in (state.get("remote_finetune_jobs") or {}).values():
        report = job.get("report") or {}
        batch = report.get("history_dft_batch")
        if not batch:
            continue
        result = job.get("returned_results") or {}
        if job.get("status") != "results_received" or result.get("status") != "validation_required":
            continue
        fingerprint = result.get("fingerprint") or ""
        if (
            result.get("issues")
            or len(fingerprint) != 64
            or any(c not in "0123456789abcdef" for c in fingerprint)
        ):
            continue
        if _result_fingerprint(job) != fingerprint:
            raise ValueError("history_completed_result_changed")
        if (
            batch.get("pool_version") != pool_version
            or batch.get("feature_version") != feature_version
        ):
            raise ValueError("history_completed_batch_version_changed")
        number = batch.get("offline_round")
        ids = batch.get("cumulative_ids")
        if type(number) is not int or number < 1 or not isinstance(ids, list) or not ids:
            raise ValueError("history_completed_batch_invalid")
        if len(set(ids)) != len(ids) or any(not isinstance(x, str) for x in ids):
            raise ValueError("history_completed_batch_invalid")
        expected = {"history:" + pool_version + ":" + identity for identity in ids}
        if not expected.issubset(set((report.get("dataset_scope") or {}).get("data_ids") or [])):
            raise ValueError("history_completed_batch_not_in_training")
        root = Path(job["directory"]) / "inputs"
        try:
            plan = json.loads((root / "training_plan.json").read_text(encoding="utf-8-sig"))
            digest = hashlib.sha256((root / "_shared_data/train.xyz").read_bytes()).hexdigest()
        except (OSError, ValueError) as error:
            raise ValueError("history_completed_training_input_unavailable") from error
        if (
            plan.get("history_dft_batch") != batch
            or plan.get("dataset_scope") != report.get("dataset_scope")
            or plan.get("main_model") != report.get("main_model")
            or digest != ((report.get("main_model") or {}).get("split_sha256") or {}).get("train")
        ):
            raise ValueError("history_completed_training_input_changed")
        if number in completed and completed[number] != batch:
            raise ValueError("history_completed_round_conflict")
        completed[number] = batch
    if not completed:
        return None
    numbers = sorted(completed)
    if numbers != list(range(1, numbers[-1] + 1)):
        raise ValueError("history_completed_round_missing")
    for previous, current in zip(numbers, numbers[1:]):
        before = completed[previous]["cumulative_ids"]
        after = completed[current]["cumulative_ids"]
        if after[: len(before)] != before:
            raise ValueError("history_completed_batch_lineage_changed")
    return completed[numbers[-1]]
