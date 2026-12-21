"""Read-only one-to-one proposals. Original DFT selections always stand."""

from collections import defaultdict
from math import isfinite

import numpy as np
from scipy.spatial import cKDTree

from phase_agent.science.history_dft.offline import describe, provenance, stratum
from phase_agent.science.training.prepare_pt_replay import geometry_id, split_geometry_id


def protection_reason(q):
    if q.get("submitted") is not False or q.get("preselected") is not False:
        return "locked_or_submission_unknown"
    if (
        q.get("purpose") not in ("coverage", "model_improvement")
        or q.get("training_only") is not True
    ):
        return "verification_or_unknown_purpose"
    if q.get("selection_mode") == "phase_diagram_gs" or any(
        q.get(k) == 0 for k in ("Ehull", "ehull")
    ):
        return "protected_scientific_target"
    if (
        any(
            q.get(k)
            for k in (
                "is_ground_state",
                "is_stable",
                "competing_phase",
                "endpoint",
                "verification",
                "independent_audit",
                "is_composition_ground_state",
            )
        )
        or q.get("frame_source") == "ground_state"
    ):
        return "protected_scientific_target"
    if q.get("risk") not in ("ordinary", "qbc", "extrapolation"):
        return "unknown_risk"
    if str(q.get("phase") or "").strip().lower() in ("", "unknown", "unidentified", "none"):
        return "unknown_phase"
    if q.get("geometry_unavailable"):
        return "geometry_unavailable"
    if not q.get("model_version") or not q.get("training_version"):
        return "missing_model_or_training_version"
    return None


def _local_distance(a, b):
    """Worst nearest same-element site mismatch, checked in both directions."""
    worst = 0.0
    for z in np.unique(a["numbers"]):
        x = a["local"][a["numbers"] == z]
        y = b["local"][b["numbers"] == z]
        if not len(y):
            return float("inf")
        worst = max(worst, float(cKDTree(x).query(y)[0].max()), float(cKDTree(y).query(x)[0].max()))
    return worst


def _nearest(vector, refs):
    return min((float(np.linalg.norm(vector - r)) for r in refs), default=None)


def preview_matches(
    pool,
    encoder,
    queries,
    *,
    trained_ids=(),
    training_structures=(),
    limits=None,
    risk_evidence=None,
    top_k=8,
    exact_only=False,
):
    """Match exact geometries or screen approximate neighbors with calibrated limits."""
    if type(top_k) is not int or top_k < 1:
        raise ValueError("positive top_k required")
    if limits is not None:
        if limits.get("feature_version") != encoder.version:
            raise ValueError("threshold_feature_version_mismatch")
        for key in ("absolute", "local", "relative"):
            value = limits.get(key)
            if type(value) not in (int, float) or not isfinite(value) or value <= 0:
                raise ValueError("invalid trial distance limits")
    rows = {r["id"]: r for r in pool["train"]}
    trained_ids = set(trained_ids)
    if trained_ids - rows.keys():
        raise ValueError("unknown_or_held_out_training_id")
    if len({q["id"] for q in queries}) != len(queries):
        raise ValueError("duplicate_query_id")
    reserved = pool["valid"] + pool["test"]
    held = {r["geometry_id"] for r in reserved}
    reserved_sources = {
        (key, source[key])
        for r in reserved
        for source in (r, *r["aliases"])
        for key in ("trajectory_id", "near_group", "task_id")
        if source.get(key)
    }
    reserved_sources.update(("source_group", r["original_source_group"]) for r in reserved)
    reserved_sources.update(
        ("source_group", source["source_group"]) for r in reserved for source in r["aliases"]
    )
    refs = [rows[k]["structure"] for k in sorted(trained_ids)] + list(training_structures)
    trained = {split_geometry_id(a) for a in refs}
    if held & trained:
        raise ValueError("training_overlaps_holdout")
    by_scope = defaultdict(list)
    for row in rows.values():
        if row["geometry_id"] not in trained:
            by_scope[row["system_id"], row["protocol_id"], *stratum(row)].append(row)
    geometry_ids = {r["geometry_id"] for r in rows.values()}
    cache, results, pairs = {}, [], []
    ref_vectors = None
    exact_geometries = {}
    for index, q in enumerate(queries):
        result = {
            k: q.get(k)
            for k in (
                "id",
                "purpose",
                "priority",
                "model_version",
                "training_version",
                "risk",
                "phase",
                "source_path",
                "system_id",
                "protocol_id",
                "structure_sha256",
            )
        }
        result.update(
            original_reason=q.get("reason"),
            action="keep_original_dft",
            neighbors=[],
            suggestion=None,
            reason=protection_reason(q),
        )
        results.append(result)
        if result["reason"]:
            if q.get("geometry_unavailable"):
                result["detail"] = q["geometry_unavailable"]
            continue
        if not q.get("structure"):
            result["reason"] = "geometry_unavailable"
            continue
        atoms = q["structure"]
        geom = split_geometry_id(atoms)
        result["geometry_id"] = geom
        if (
            geom in held
            or geom in trained
            or any(q.get(key) == value for key, value in reserved_sources)
        ):
            result["reason"] = "held_out_or_already_trained"
            continue
        candidates = by_scope.get((q.get("system_id"), q.get("protocol_id"), *stratum(q)), [])
        if not candidates:
            result["reason"] = "no_compatible_history"
            continue
        priority = q.get("priority")
        priority_rank = -priority if type(priority) in (int, float) and isfinite(priority) else 0
        if geom in geometry_ids:
            exact = geometry_id(atoms)
            for r in candidates:
                k = r["id"]
                if r["geometry_id"] != geom:
                    continue
                if k not in exact_geometries:
                    exact_geometries[k] = geometry_id(r["structure"])
                if exact_geometries[k] == exact and q["risk"] in {"ordinary", "qbc"}:
                    item = dict(id=k, distance=0.0, local_distance=0.0, ratio=None,
                                source_path=r["source_path"], reason="conflict",
                                match_type="exact_geometry")
                    result["neighbors"].append(item)
                    pairs.append((0, 0.0, 0.0, priority_rank, q["id"], k, index, item))
            result["reason"] = "exact_geometry_requires_shared_dft_review"
            continue
        if exact_only:
            result["reason"] = "approximate_match_requires_calibration"
            continue
        if ref_vectors is None:
            ref_vectors = [describe(encoder, a)["global"] for a in refs]
        a = describe(encoder, atoms)
        distance_t = _nearest(a["global"], ref_vectors)
        result["distance_to_training"] = distance_t
        ranked = []
        for r in candidates:
            k = r["id"]
            if k not in cache:
                cache[k] = describe(encoder, r["structure"])
            ranked.append((float(np.linalg.norm(a["global"] - cache[k]["global"])), k))
        for distance, k in sorted(ranked)[:top_k]:
            local = _local_distance(a, cache[k])
            ratio = distance / (distance_t + 1e-12) if distance_t is not None else None
            item = dict(
                id=k,
                match_type="calibrated_neighbor",
                distance=distance,
                local_distance=local,
                ratio=ratio,
                source_path=rows[k]["source_path"],
            )
            result["neighbors"].append(item)
            evidence = (risk_evidence or {}).get(k, {})
            if limits is None:
                reason = "uncalibrated"
            elif distance > limits["absolute"]:
                reason = "absolute_distance"
            elif local > limits["local"]:
                reason = "local_mismatch"
            elif ratio is not None and (distance_t == 0 or ratio > limits["relative"]):
                reason = "insufficient_relative_match"
            elif ref_vectors and _nearest(cache[k]["global"], ref_vectors) <= distance:
                reason = "insufficient_added_coverage"
            elif q["risk"] != "ordinary" and not (
                evidence.get("risk") == q["risk"]
                and evidence.get("model_version") == q["model_version"]
                and evidence.get("geometry_id") == rows[k]["geometry_id"]
                and evidence.get("confirmed") is True
            ):
                reason = "risk_not_reproduced"
            else:
                reason = "conflict"
                pairs.append(
                    (
                        1,
                        distance,
                        local,
                        priority_rank,
                        q["id"],
                        k,
                        index,
                        item,
                    )
                )
            item["reason"] = reason
        result["reason"] = result["neighbors"][0]["reason"]
    used = set()
    for _, _, _, _, _, k, index, item in sorted(pairs):
        result = results[index]
        if result["suggestion"] or k in used:
            if result["suggestion"]:
                item["reason"] = "lower_ranked"
            else:
                result["reason"] = "conflict"
            continue
        used.add(k)
        item["reason"] = (
            "exact_geometry_match" if item["match_type"] == "exact_geometry" else "preview_match"
        )
        result.update(
            suggestion=provenance(rows[k]), reason=item["reason"],
            match_type=item["match_type"], reevaluate_original=True
        )
    return dict(
        mode="preview_only",
        pool_version=pool["fingerprint"],
        feature_version=encoder.version,
        trial_limits=limits,
        results=results,
        formal_replacements=0,
        new_feedback=0,
    )
