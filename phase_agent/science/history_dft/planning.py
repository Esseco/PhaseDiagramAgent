"""Resolve a repeatable history batch for the existing approved training action."""

from copy import deepcopy
from phase_agent.science.history_dft.completion import completed_batch
from phase_agent.science.history_dft.features import FixedFeatures
from phase_agent.science.history_dft.offline import provenance
from phase_agent.science.history_dft.pool import build_pool
from phase_agent.science.history_dft.archive import load_archive


def plan_training_batch(options, state, *, encoder_factory=FixedFeatures):
    """Train only on approved matches, retaining verified cumulative history."""
    if options.get("enabled") is not True:
        return None, None
    jobs = (state.get("remote_finetune_jobs") or {}).values()
    replacements = state.get("history_dft_replacements") or []
    if not replacements and not any((job.get("report") or {}).get("history_dft_batch") for job in jobs):
        return None, None
    archive = load_archive(options["manifest"], system_id=options["system_id"], protocol_id=options["protocol_id"])
    pool = build_pool(
        archive["records"],
        system_id=options["system_id"],
        protocol_id=options["protocol_id"],
        seed=options.get("seed", 2026),
    )
    if pool.get("blocked_reason"):
        raise ValueError(pool["blocked_reason"])
    features = dict(options.get("features") or {})
    if not features.get("model_path"):
        raise ValueError("history_feature_model_path_missing")
    if not features.get("elements"):
        raise ValueError("history_feature_elements_missing")
    if not features.get("cache_dir"):
        features["cache_dir"] = None
    encoder = encoder_factory(**features)
    pending = []
    for job in jobs:
        batch = (job.get("report") or {}).get("history_dft_batch")
        if not batch:
            continue
        status = job.get("status")
        result = job.get("returned_results") or {}
        if status in {"inputs_prepared", "awaiting_remote_training"} or (
            status == "results_received" and result.get("status") == "metadata_required"
        ):
            pending.append(batch)
    if pending:
        if any(batch != pending[0] for batch in pending):
            raise ValueError("history_pending_batches_conflict")
        batch = pending[0]
        if (
            batch.get("pool_version") != pool["fingerprint"]
            or batch.get("feature_version") != encoder.version
        ):
            raise ValueError("history_pending_batch_version_changed")
        return batch, pool
    previous = completed_batch(
        state, pool_version=pool["fingerprint"], feature_version=encoder.version
    )
    previous_ids = (previous or {}).get("cumulative_ids") or []
    seen = set(previous_ids)
    rows = {row["id"]: row for row in pool["train"]}
    selected = []
    for entry in replacements:
        if entry.get("pool_version") != pool["fingerprint"]:
            raise ValueError("history_replacement_pool_changed")
        identity = entry["history_record_id"]
        if identity not in rows or entry.get("feature_version") != encoder.version:
            raise ValueError("history_replacement_evidence_changed")
        if identity not in seen:
            selected.append(identity)
            seen.add(identity)
    if not selected:
        return previous, pool
    return {
        "mode": "approved_matches",
        "method": "post_mc_reuse",
        "offline_round": (previous or {}).get("offline_round", 0) + 1,
        "pool_version": pool["fingerprint"],
        "feature_version": encoder.version,
        "selected": [provenance(rows[key]) for key in selected],
        "cumulative_ids": previous_ids + selected,
        "remaining": len(rows) - len(seen),
    }, pool


def freeze_training_action(action, state, config):
    """Bind a proposed training action to history evidence before approval."""
    result = deepcopy(action)
    params = result.setdefault("parameters", {})
    params.pop("history_dft_batch", None)
    result.pop("_history_dft_scope", None)
    options = config.get("history_dft") or {}
    if options.get("enabled") is not True:
        return result
    scope = {"config_version": state.get("confirmed_config_version"),
             "model_version": state.get("active_model_version")}
    try:
        batch, _ = plan_training_batch(options, state)
        scope["status"] = "planned" if batch else "empty"
        if batch:
            params["history_dft_batch"] = batch
    except (OSError, ValueError, KeyError, TypeError, ImportError, RuntimeError) as error:
        scope.update(status="unavailable", reason=str(error) or type(error).__name__)
    result["_history_dft_scope"] = scope
    return result
