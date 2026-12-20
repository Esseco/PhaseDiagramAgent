"""Build immutable refresh previews from registered, on-disk structures."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path

from phase_agent.analysis.feedback.model_refresh_plan import build_model_refresh_plan
from phase_agent.tools.budget.estimate_stage_cost import estimate_stage_cost


def _hd_reference(snapshot, report):
    from math import isfinite
    from phase_agent.analysis.phase.phase_quality import _hull, _at, snapshot_evidence_digest

    if (
        report.get("hull_version") != snapshot.get("version")
        or report.get("model_version") != snapshot.get("model_version")
        or report.get("snapshot_evidence_digest") != snapshot_evidence_digest(snapshot)
    ):
        raise ValueError("refresh_HD_report_snapshot_mismatch")
    limits = report["screening_policy"]
    from phase_agent.analysis.phase.phase_quality_preview import build_quality_preview

    excluded_keys = set(report.get("preview_excluded_geometry_keys") or [])
    selected = [r for r in report.get("structures") or [] if r.get("geometry_key") in excluded_keys]
    preview = build_quality_preview(snapshot, report, review_ids=[r["review_id"] for r in selected])
    high = set(preview["excluded_record_ids"])
    for row in report.get("structures") or []:
        if row.get("analysis_layer", 0) != 0:
            continue
        h, d = row.get("hull_lift_mev_per_O2"), row.get("D_mev_per_O2")
        if (
            isinstance(h, (float, int))
            and not isinstance(h, bool)
            and isfinite(h)
            and h > limits["hull_shift_mev_per_O2"]
        ) or (
            isinstance(d, (float, int))
            and not isinstance(d, bool)
            and isfinite(d)
            and d > limits["outlier_gap_mev_per_O2"]
        ):
            high.update(row.get("record_ids") or [])
    entries = snapshot.get("entries") or []
    removed = set(preview["excluded_record_ids"])
    remaining = [row for row in entries if row.get("record_id") not in removed]
    if not entries or not remaining:
        raise ValueError("refresh_HD_reference_empty")
    points = [(float(r["x_Na_per_O2"]), float(r["energy_per_O2"])) for r in remaining]
    hull = _hull(points)
    result = {}
    for row in entries:
        if row.get("record_id") in high:
            continue
        baseline = _at(hull, float(row["x_Na_per_O2"]))
        total_atoms = sum(float(v) for v in row["composition"].values())
        oxygen = float(row["composition"].get("O", 0))
        if baseline is None or total_atoms <= 0 or oxygen <= 0:
            raise ValueError("refresh_HD_reference_invalid_composition")
        result[row["record_id"]] = max(
            0.0, (float(row["energy_per_O2"]) - baseline) * oxygen / (2 * total_atoms)
        )
    return high, result


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def refresh_preview(state, manager, config):
    refresh = state["model_refresh"]
    old = refresh["old_model_version"]
    candidates = []
    represented = set()
    structures = manager.data.get("structures") or {}

    def append(entry, *, historical=False, mixed=False, hd_required=False):
        sid = entry.get("structure_id")
        if sid not in structures:
            raise ValueError(f"刷新结构未登记：{sid}")
        path = Path(entry.get("structure_path") or structures[sid].get("source_path") or "")
        if not path.is_file():
            raise ValueError(f"刷新结构文件不存在：{sid}: {path}")
        checksum = hashlib.sha256(path.read_bytes()).hexdigest()
        if entry.get("ehull") is not None:
            if entry.get("ehull_unit") != "eV/atom":
                raise ValueError(f"刷新Ehull缺少明确的eV/atom单位：{sid}")
            if not historical and not mixed and entry.get("source_version") not in {None, old}:
                raise ValueError(f"刷新Ehull来源模型不一致：{sid}")
            expected = entry.get("structure_sha256")
            if expected and expected != checksum:
                raise ValueError(f"旧相图结构内容已改变，需要先核对能量证据：{sid}")
        record = structures[sid]
        composition = entry.get("composition") or record.get("composition") or {}
        atom_count = sum(composition.values())
        if not atom_count:
            raise ValueError(f"刷新结构缺少组成：{sid}")
        oxygen = float(composition.get("O", 0))
        if oxygen <= 0:
            raise ValueError(f"刷新结构不是含氧体系：{sid}")
        if historical and any(r["structure_sha256"] == checksum for r in candidates):
            return  # A more recent old-model assessment already revisited this geometry.
        candidates.append(
            {
                "structure_id": sid,
                "branch_id": record["branch_id"],
                "structure_path": str(path.resolve()),
                "structure_sha256": checksum,
                "atom_count": atom_count,
                "phase": entry.get("phase"),
                "x_Na_per_O2": float(composition.get("Na", 0)) * 2 / oxygen,
                "ehull": None if historical else entry.get("ehull"),
                "source_version": old,
                "energy_source_version": entry.get("source_version") if mixed else old,
                "historical_near_hull": historical,
                "hd_required": hd_required,
            }
        )
        represented.add(sid)

    diagram = refresh.get("old_diagram") or {}
    if diagram.get("model_version") not in {None, old}:
        raise ValueError("刷新旧相图版本不一致")
    latest_policy = (
        state.get("mlip_energy_policy") or (config.get("model_refresh") or {}).get("energy_policy")
    ) == "latest_valid_per_structure_v1"
    recovery = state.get("extrapolation_recovery_cycle") or {}
    recovery_refresh = (
        recovery.get("policy_version") == "epoch_refresh_v1"
        and recovery.get("status") == "awaiting_new_model_refresh"
        and recovery.get("replacement_model_version") == refresh["new_model_version"]
    )
    if recovery_refresh:
        if (
            diagram.get("status") != "completed"
            or diagram.get("version") != recovery.get("baseline_hull_version")
            or diagram.get("model_version") != recovery.get("baseline_model_version")
            or diagram != recovery.get("baseline_diagram")
        ):
            raise ValueError("外推恢复的上一有效凸包证据不一致")
        vertices = []
        for entry in diagram.get("entries") or []:
            ehull = entry.get("ehull")
            is_vertex = entry.get("is_stable") is True or (
                "is_stable" not in entry
                and isinstance(ehull, (int, float))
                and not isinstance(ehull, bool)
                and 0 <= ehull < 0.001
            )
            if is_vertex:
                vertices.append(entry)
        if not vertices:
            raise ValueError("上一有效凸包缺少可核验的基态结构")
        # The failed refresh cannot supply a baseline. Apply the normal H/D
        # screening and full far-hull prediction to the last trusted baseline instead.
        from phase_agent.analysis.phase.phase_quality_reports import get_phase_quality_report

        review_state = {
            **state,
            "active_model_version": old,
            "phase_diagrams": {**(state.get("phase_diagrams") or {}), "mlip": diagram},
        }
        report = get_phase_quality_report(review_state, snapshot=diagram)
        high, reference_ehull = _hd_reference(diagram, report)
        for entry in diagram.get("entries") or []:
            is_high = entry.get("record_id") in high
            selected_entry = (
                entry
                if is_high
                else {
                    **entry,
                    "ehull": reference_ehull[entry["record_id"]],
                    "ehull_unit": "eV/atom",
                }
            )
            append(selected_entry, mixed=True, hd_required=is_high)
    elif latest_policy:
        from phase_agent.analysis.phase.update_phase_diagram import update_phase_diagram

        no_prior_mlip = diagram.get("reason") == "no_results_for_active_model" and not (
            diagram.get("entries") or []
        )
        if not state.get("phase_records"):
            if not no_prior_mlip:
                raise ValueError("新 epoch 刷新缺少可核验的历史相图记录；不能用单模型或空数据替代")
            latest = None
        else:
            latest = update_phase_diagram(
                state["phase_records"],
                active_model_version=old,
                output_state=state,
                latest_per_structure=True,
                latest_only=True,
            )["diagrams"]["mlip"]
            if latest.get("status") != "completed":
                detail = (
                    latest.get("issues")
                    or latest.get("reason")
                    or latest.get("error")
                    or latest.get("status")
                    or "unknown"
                )
                if not (no_prior_mlip and detail == "no_identified_energy_records"):
                    raise ValueError("最新结构能量谱系未解决，不能生成刷新预览：" + str(detail))
                latest = None
        if latest is not None:
            from phase_agent.analysis.phase.phase_quality_reports import get_phase_quality_report

            review_state = {
                **state,
                "active_model_version": old,
                "phase_diagrams": {**(state.get("phase_diagrams") or {}), "mlip": latest},
            }
            report = get_phase_quality_report(review_state, snapshot=latest)
            high, reference_ehull = _hd_reference(latest, report)
            for entry in latest.get("entries") or []:
                is_high = entry.get("record_id") in high
                selected_entry = (
                    entry
                    if is_high
                    else {
                        **entry,
                        "ehull": reference_ehull[entry["record_id"]],
                        "ehull_unit": "eV/atom",
                    }
                )
                append(selected_entry, mixed=True, hd_required=is_high)
    else:
        for entry in diagram.get("entries") or []:
            append(entry)
        for version, prior in (state.get("phase_diagrams_by_model") or {}).items():
            if version in {old, refresh["new_model_version"]}:
                continue
            for entry in prior.get("entries") or []:
                if entry.get("ehull") is not None and float(entry["ehull"]) <= 0.010:
                    append(entry, historical=True)
    # Recovery perturbations are training-only structures; their MH-1 results
    # do not become phase-search history during the next epoch refresh.
    missing = sorted(
        sid
        for sid in set(structures) - represented
        if not (structures[sid].get("metadata") or {}).get("perturbation_recovery_batch")
    )
    for sid in missing:
        if latest_policy:
            path = Path(structures[sid].get("source_path") or "")
            if path.is_file():
                checksum = hashlib.sha256(path.read_bytes()).hexdigest()
                if any(row.get("structure_sha256") == checksum for row in candidates):
                    raise ValueError("注册结构缺少可用于凸包的有效MLIP结果：" + str(sid))
        append({"structure_id": sid})
    history_gaps = []
    active = state.get("active_model") or {}
    trained = (set(active.get("training_data_ids") or [])
               if active.get("version") == refresh["new_model_version"]
               and active.get("training_provenance_complete") is True else set())
    if (state.get("history_dft_replacements") and active.get("version") == refresh["new_model_version"]
        and active.get("training_provenance_complete") is not True):
        history_gaps.append({"reason": "history_replacement_training_provenance_unavailable"})
    for row in state.get("history_dft_replacements") or []:
        identity = "history:" + str(row.get("pool_version")) + ":" + str(row.get("history_record_id"))
        if identity not in trained:
            continue
        sid = row.get("structure_id")
        path = Path(row.get("candidate_structure_path") or "")
        if sid not in structures or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != row.get("structure_sha256"):
            history_gaps.append({"candidate_id": row.get("candidate_id"), "reason": "history_replacement_original_unavailable"})
            continue
        same_frame = next((item for item in candidates if item["structure_sha256"] == row["structure_sha256"]), None)
        if same_frame is not None:
            same_frame.setdefault("history_replacement_ids", []).append(row.get("candidate_id"))
            continue
        from collections import Counter
        from ase.io import read

        try:
            composition = dict(Counter(read(path).get_chemical_symbols()))
        except (OSError, ValueError, RuntimeError, IndexError, KeyError, TypeError) as error:
            history_gaps.append({"candidate_id": row.get("candidate_id"),
                                 "reason": "history_replacement_structure_invalid:" + str(error)})
            continue
        if not composition.get("O"):
            history_gaps.append({"candidate_id": row.get("candidate_id"),
                                 "reason": "history_replacement_missing_oxygen"})
            continue
        append({"structure_id": sid, "structure_path": str(path), "phase": row.get("phase"),
                "composition": composition})
        candidates[-1]["history_replacement_ids"] = [row.get("candidate_id")]
    plan = build_model_refresh_plan(
        candidates,
        old_version=old,
        new_version=refresh["new_model_version"],
        include_all=False,
    )
    plan["coverage_gaps"].extend(history_gaps)
    if recovery_refresh:
        plan["baseline_hull_version"] = diagram["version"]
        plan["refresh_scope"] = "trusted_baseline_hd_and_all_far"
        if latest_policy:
            plan["energy_policy"] = "latest_valid_per_structure_v1"
        plan["hd_refresh_reference"] = {
            "hull_version": diagram["version"],
            "report_digest": report["snapshot_evidence_digest"],
            "thresholds": report["screening_policy"],
            "high_record_ids": sorted(high),
            "reference_scope": "counterfactual_selection_only",
        }
    elif latest_policy and latest is not None:
        plan["energy_policy"] = "latest_valid_per_structure_v1"
        plan["energy_source_models"] = latest.get("source_model_versions", [])
        plan["mixed_model_versions"] = latest.get("mixed_model_versions", False)
        plan["hd_refresh_reference"] = {
            "hull_version": latest["version"],
            "report_digest": report["snapshot_evidence_digest"],
            "thresholds": report["screening_policy"],
            "high_record_ids": sorted(high),
            "reference_scope": "counterfactual_selection_only",
        }
    elif latest_policy:
        plan["energy_policy"] = "latest_valid_per_structure_v1"
        plan["energy_source_models"] = []
        plan["mixed_model_versions"] = False
    if not plan["candidates"]:
        raise ValueError("累计结构池为空，不能生成刷新方案")
    from phase_agent.analysis.cost.calibrate_relative_cost import calibrate_relative_cost

    factor, samples = calibrate_relative_cost(state, "relax_and_feature")
    for row in plan["candidates"]:
        # Relax is an explicit conservative upper bound until single-point
        # observations are available. It is not presented as a measured runtime.
        row["relative_cost"] = (
            estimate_stage_cost(
                "relax_and_feature", atom_count=row["atom_count"], budgets=config["budgets"]
            )["value"]
            * factor
        )
    plan["cost_calibration"] = {"factor": factor, "measured_samples": samples}
    from phase_agent.analysis.cost.predict_runtime import predict_runtime

    timing = [
        predict_runtime("relax_and_feature", atom_count=r["atom_count"], state=state)
        for r in plan["candidates"]
    ]
    plan["runtime_budget"] = {
        "status": "historical_relax_upper_bound"
        if timing and all(t.get("elapsed_seconds") is not None for t in timing)
        else "unavailable",
        "serial_seconds": sum(t["elapsed_seconds"] for t in timing)
        if timing and all(t.get("elapsed_seconds") is not None for t in timing)
        else None,
        "note": "弛豫同类实测的规模粗估；单点暂用弛豫上界，不含排队，不是并行完成时间",
    }
    plan["initial_cost"] = sum(r["relative_cost"] for r in plan["candidates"])
    plan["maximum_supplemental_cost"] = (
        0.0
        if (plan.get("policy") or {}).get("force_followup_version") == 2
        else sum(r["relative_cost"] for r in plan["candidates"] if r["operation"] == "predict")
    )
    plan["maximum_total_cost"] = plan["initial_cost"] + plan["maximum_supplemental_cost"]
    plan["cost_basis"] = "size_aware_relax_upper_bound_for_single_point; runtime_unmeasured"
    plan["model"] = deepcopy(state.get("active_model") or config.get("mlip") or {})
    if plan["model"].get("version") != refresh["new_model_version"]:
        raise ValueError("刷新模型路径与激活版本不一致")
    plan["relax_parameters"] = deepcopy((config.get("mlip") or {}).get("relax_parameters") or {})
    monitor_config = (config.get("mlip") or {}).get("collapse_monitor") or {}
    threshold = monitor_config.get("hull_refresh_threshold", monitor_config.get("feature_difference_threshold", 20.0))
    if type(threshold) not in (int, float) or threshold not in (1.0, 20.0, 30.0, 500.0, 1000.0):
        raise ValueError("invalid_model_refresh_feature_threshold")
    framework = plan["model"].get("framework") or (config.get("mlip") or {}).get("framework", "mace")
    if (str(framework).lower() == "mace" and not recovery_refresh
            and "hull_refresh_threshold" not in monitor_config
            and ("feature_difference_threshold" not in monitor_config
                 or monitor_config.get("refresh_feature_mode") == "record_only")):
        plan["refresh_feature_mode"] = "record_only"
    elif threshold != 20.0:
        plan["feature_difference_threshold"] = threshold
    if refresh.get("reopened_from_plan") and not recovery_refresh:
        from phase_agent.tools.workflows.model_refresh_reuse import (
            archived_refresh,
            matching_refresh_results,
        )

        prior = archived_refresh(state, refresh["reopened_from_plan"])
        if prior is None:
            raise ValueError("缺少重开刷新所绑定的历史任务范围")
        if (prior.get("plan") or {}).get("refresh_feature_mode") != "record_only":
            plan.pop("refresh_feature_mode", None)
        plan["reopened_from_plan"] = refresh["reopened_from_plan"]
        reuse = matching_refresh_results(state, plan, prior)
        plan["reused_results"] = reuse
        plan["initial_cost"] = sum(
            r["relative_cost"] for r in plan["candidates"] if r["structure_sha256"] not in reuse
        )
        plan["maximum_total_cost"] = plan["initial_cost"] + plan["maximum_supplemental_cost"]
    plan["checksum"] = fingerprint(plan)
    return plan


def first_refresh_scope(plan, snapshot):
    return {
        "identity": fingerprint({"config": snapshot, "active_model": plan["model"]}),
        "checksum": plan["checksum"],
        "count": len(plan["candidates"]),
        "relax": sum(row["operation"] == "relax" for row in plan["candidates"]),
        "cost": plan["maximum_total_cost"],
    }


def current_model_refresh(state):
    """Return refresh facts only when they belong to the active model epoch."""
    refresh = state.get("model_refresh") or {}
    active = state.get("active_model_version")
    return refresh if active and refresh.get("new_model_version") == active else {}


def refresh_active(state):
    return bool(
        state.get("model_refresh")
        and state["model_refresh"].get("status") not in {"completed", "abandoned_extrapolation"}
    )
