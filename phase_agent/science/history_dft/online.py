"""Prepare and recheck conservative history substitutions for a DFT proposal."""

from copy import deepcopy
import hashlib
import json
from math import isfinite
from pathlib import Path

from phase_agent.science.history_dft.features import FixedFeatures
from phase_agent.science.history_dft.matching import preview_matches
from phase_agent.science.history_dft.pool import build_pool
from phase_agent.science.history_dft.archive import load_archive
from phase_agent.science.history_dft.preview import selection_queries


def replacement_preview(action, state, config, *, encoder_factory=None):
    """Bind exact training reuse and any eligible calibrated neighbor replacements."""
    options = config.get("history_dft") or {}
    limits = options.get("limits")
    if options.get("enabled") is not True:
        return None
    if isinstance(limits, dict) and not (limits.get("phase") and limits.get("formula")):
        return None
    calibrations = [limits] if isinstance(limits, dict) else ([] if limits is None else limits)
    if not isinstance(calibrations, list) or any(
        not isinstance(item, dict) or not item.get("phase") or not item.get("formula")
        for item in calibrations
    ):
        raise ValueError("history_invalid_calibration_scope")
    keys = [(item["phase"], item["formula"]) for item in calibrations]
    if len(set(keys)) != len(keys):
        raise ValueError("history_duplicate_calibration_scope")
    for job in (state.get("remote_finetune_jobs") or {}).values():
        if job.get("status") in {"inputs_prepared", "awaiting_remote_training"}:
            return None
    archive = load_archive(options["manifest"], system_id=options["system_id"], protocol_id=options["protocol_id"])
    pool = build_pool(
        archive["records"],
        system_id=options["system_id"],
        protocol_id=options["protocol_id"],
        seed=options.get("seed", 2026),
    )
    if pool.get("blocked_reason"):
        return None
    features = dict(options.get("features") or {})
    if not features.get("cache_dir"):
        features["cache_dir"] = None
    encoder = (encoder_factory or FixedFeatures)(**features)
    model = state.get("active_model") or {}
    model_version = state.get("active_model_version") or model.get("version")
    if not model_version:
        return None
    if model.get("dataset_version") or state.get("last_trained_dataset_version"):
        from phase_agent.analysis.convergence.training_provenance import (
            model_with_training_provenance,
        )

        model = model_with_training_provenance(state, model)
        if model.get("training_provenance_complete") is not True:
            return None
        ids = model.get("training_data_ids")
        if not isinstance(ids, list) or any(not isinstance(identity, str) for identity in ids):
            return None
    else:
        ids = []
    prefix = "history:" + pool["fingerprint"] + ":"
    trained_ids = [identity[len(prefix) :] for identity in ids if identity.startswith(prefix)]
    other_ids = set(ids) - {prefix + identity for identity in trained_ids}
    known = {row.get("data_id"): row for row in (state.get("dft_training_records") or [])}
    if other_ids - known.keys():
        return None
    from phase_agent.science.training.prepare_mace_finetune import _to_atoms

    training_structures = [_to_atoms(known[identity], {}) for identity in sorted(other_ids)]
    reserved = {
        row["history_record_id"]
        for row in state.get("history_dft_replacements") or []
        if row.get("pool_version") == pool["fingerprint"]
    }
    available = {
        **pool,
        "train": [
            row for row in pool["train"] if row["id"] not in reserved or row["id"] in trained_ids
        ],
    }
    decisions = (action.get("parameters") or {}).get("decisions") or []
    purposes = (action.get("scientific_decision") or {}).get("selection_purposes") or []
    if not all(isinstance(row, dict) for row in decisions + purposes) or len(
        {row.get("candidate_id") for row in purposes}
    ) != len(purposes):
        return None
    purpose_by_id = {row.get("candidate_id"): row for row in purposes}
    candidates = {row.get("candidate_id"): row for row in state.get("qbc_candidates") or []}
    ground_ids = set()
    from phase_agent.evidence.model_diagram_scope import selection_diagram

    diagram = selection_diagram(state)
    if diagram.get("status") != "completed" or diagram.get("model_version") != model_version:
        return None
    if not any(row.get("is_stable") for row in diagram.get("entries") or []):
        return None
    from phase_agent.analysis.phase.phase_dft_candidates import bind_ground_state_frames

    scoped = {**state, "phase_diagrams": {**(state.get("phase_diagrams") or {}), "mlip": diagram}}
    ground_ids = {
        row["candidate_id"]
        for row in bind_ground_state_frames(scoped, list(candidates.values()))
        if row.get("ground_state_record_ids")
    }
    tasks = [
        row
        for row in (state.get("tasks") or []) + (state.get("pending_tasks") or [])
        if row.get("stage") in {"dft_single_point", "dft_relax"}
    ]
    task_ids = {
        key for row in tasks for key in (row.get("object_id"), row.get("structure_id")) if key
    }
    task_hashes = {
        row.get("input_structure_sha256") for row in tasks if row.get("input_structure_sha256")
    }
    preselected = {
        sha
        for row in (state.get("remote_dft_sampling") or {}).values()
        for sha in row.get("preselected_dft_sha256") or []
    }
    preselected.update(
        sha
        for row in (state.get("relax_mc_batches") or {}).values()
        for sha in row.get("preselected_dft_sha256") or []
    )
    rows, annotations = [], {}
    uncertainty = (config.get("qbc") or {}).get("extreme_uncertainty") or {}
    for decision in decisions:
        identity = decision.get("candidate_id")
        candidate = dict(candidates.get(identity) or {})
        if candidate.get("model_version") not in (None, model_version):
            continue
        if not candidate.get("structure_sha256") and candidate.get("structure_path"):
            try:
                candidate["structure_sha256"] = hashlib.sha256(
                    Path(candidate["structure_path"]).read_bytes()
                ).hexdigest()
            except OSError:
                continue
        purpose = purpose_by_id.get(identity) or {}
        if decision.get("action") not in {"DFT_SINGLE_POINT", "DFT_RELAX"}:
            continue
        rows.append({**candidate, **decision})
        risk = purpose.get("risk")
        if candidate.get("extrapolation_failure") or candidate.get("extrapolation_risk"):
            risk = "extrapolation"
        elif risk == "ordinary":
            qbc = candidate.get("qbc") or {}
            for key in ("f_std_max", "f_std_p95", "energy_std", "energy_per_atom_std"):
                value, threshold = qbc.get(key), uncertainty.get(key)
                if (
                    type(value) in (int, float) and type(threshold) in (int, float)
                    and isfinite(value) and isfinite(threshold) and value >= threshold
                ):
                    risk = "qbc"
                    break
        annotations[identity] = {
            "system_id": options["system_id"],
            "protocol_id": options["protocol_id"],
            "phase": candidate.get("phase"),
            "purpose": purpose.get("purpose"),
            "training_only": purpose.get("training_only") is True,
            "risk": risk,
            "training_version": model.get("dataset_version") or "foundation:" + model_version,
            "submitted": (
                identity in task_ids
                or candidate.get("structure_id") in task_ids
                or candidate.get("structure_sha256") in task_hashes
            ),
            "preselected": bool(
                candidate.get("preselected") or candidate.get("structure_sha256") in preselected
            ),
            "is_ground_state": bool(
                candidate.get("is_ground_state")
                or candidate.get("is_stable")
                or candidate.get("predicted_Ehull") == 0.0
                or identity in ground_ids
            ),
            "independent_audit": identity in (state.get("dft_audit_candidate_ids") or []),
            "competing_phase": bool(candidate.get("competing_phase") or candidate.get("new_phase_flag")),
            "endpoint": candidate.get("x_Na_per_O2") in (0, 1),
        }
    queries = selection_queries(
        {"decisions": rows, "model_version": model_version, "selection_purposes": purposes},
        annotations,
        Path.cwd(),
    )
    # No formal committee-validation receipt exists for a historical B yet.
    # Preserve QBC/extrapolation candidates for DFT until that evidence is available.
    risk_evidence = {}
    results = []
    scoped = {key: [] for key in keys}
    scoped[None] = []
    for q in queries:
        atoms = q.get("structure")
        key = (q.get("phase"), atoms.get_chemical_formula(empirical=True)) if atoms is not None else None
        scoped[key if key in scoped else None].append(q)
    for key, calibration in [(None, None), *zip(keys, calibrations, strict=True)]:
        if not scoped[key]:
            continue
        result = preview_matches(
            available, encoder, scoped[key], trained_ids=trained_ids,
            training_structures=training_structures, limits=calibration,
            risk_evidence=risk_evidence, exact_only=calibration is None,
        )
        results.extend(result["results"])
    matches = [
        {
            "candidate_id": row["id"],
            "history_record_id": row["suggestion"]["id"],
            "history_geometry_id": row["suggestion"]["geometry_id"],
            "geometry_id": row.get("geometry_id"),
            "structure_sha256": row.get("structure_sha256"),
            "match_type": row["match_type"],
        }
        for row in results
        if row.get("suggestion")
    ]
    if not matches:
        return None
    binding = {
        "model_version": model_version,
        "pool_version": pool["fingerprint"],
        "feature_version": encoder.version,
        "limits": limits,
        "matches": matches,
        "trained_ids": sorted(ids),
        "config_version": state.get("confirmed_config_version"),
        "training_geometries": sorted(model.get("training_structure_hashes") or []),
        "hull_version": diagram.get("version"),
        "hull_sha256": hashlib.sha256(
            json.dumps(diagram, sort_keys=True, default=str).encode()
        ).hexdigest(),
        "matching": results,
        "risk_evidence": risk_evidence,
    }
    raw = json.dumps(binding, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return {**deepcopy(binding), "binding_sha256": hashlib.sha256(raw.encode()).hexdigest()}
