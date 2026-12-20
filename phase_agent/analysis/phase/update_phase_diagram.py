"""按统一能量口径分别更新 MLIP 与 DFT 凸包。"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
from pymatgen.core import Composition

from phase_agent.analysis.phase.check_na_layer_uniformity import check_na_layer_uniformity
from phase_agent.analysis.phase.export_phase_diagram_csv import export_phase_diagram_csv
from phase_agent.analysis.phase.phase_snapshot_paths import phase_snapshot_directory


def update_phase_diagram(
    records: list[dict[str, Any]],
    *,
    energy_basis: str = "total",
    output_directory: str | Path | None = None,
    parent_versions: dict[str, str] | None = None,
    active_model_version: str | None = None,
    output_state: dict | None = None,
    include_dft: bool = False,
    latest_per_structure: bool = False,
    latest_only: bool = False,
    model_versions_only: list[str] | None = None,
) -> dict[str, Any]:
    """分别构建 mlip/dft 相图，保留原能量并保存可追踪版本。"""
    if energy_basis not in {"total", "per_atom", "per_formula_unit"}:
        raise ValueError("energy_basis 必须是 total/per_atom/per_formula_unit")
    if latest_only and (not latest_per_structure or output_directory is not None):
        raise ValueError("latest_only 仅支持不写文件的最新能量预览")
    if model_versions_only is not None and (
        not isinstance(model_versions_only, list)
        or not model_versions_only
        or any(not isinstance(value, str) or not value for value in model_versions_only)
        or len(set(model_versions_only)) != len(model_versions_only)
        or include_dft
        or latest_only
    ):
        raise ValueError("invalid_model_only_hull_scope")
    output = {"energy_basis": energy_basis, "diagrams": {}, "mlip_by_version": {}}
    recovery = (output_state or {}).get("extrapolation_recovery_cycle") or {}
    if (
        recovery.get("status") == "awaiting_reviewed_dft_labels"
        and recovery.get("invalid_model_version")
        and active_model_version == recovery.get("invalid_model_version")
    ):
        baseline = recovery.get("baseline_diagram") or {}
        if (
            baseline.get("status") != "completed"
            or baseline.get("model_version") != recovery.get("baseline_model_version")
            or baseline.get("version") != recovery.get("baseline_hull_version")
        ):
            raise ValueError("recovery_previous_hull_invalid")
        from copy import deepcopy

        output["diagrams"]["mlip"] = deepcopy(baseline)
        return output
    if (
        output_state
        and active_model_version
        and active_model_version == output_state.get("active_model_version")
    ):
        from phase_agent.agents.reliability.extrapolation_round import assess_current_rounds

        rounds = assess_current_rounds(output_state)
        invalid = [
            row["scope_id"]
            for row in rounds["rounds"]
            if row.get("direct_sampling_required") is True
        ]
        if invalid:
            # Fail closed before generating snapshots or touching latest.  The
            # previous accepted diagram and the raw data remain available.
            output["diagrams"]["mlip"] = {
                "method": "mlip",
                "model_version": active_model_version,
                "status": "invalidated",
                "reason": "large_extrapolation_failure",
                "invalidated_rounds": invalid,
                "entries": [],
            }
            return output
    refresh = (output_state or {}).get("model_refresh") or {}
    refresh_plan = refresh.get("plan") or {}
    current_model_only = (
        refresh.get("hull_source_policy") == "current_model_only_v1"
        and active_model_version == refresh.get("new_model_version")
        and active_model_version is not None
    )
    latest_mode = not current_model_only and (
        latest_per_structure
        or (output_state or {}).get("mlip_energy_policy") == "latest_valid_per_structure_v1"
        or refresh_plan.get("energy_policy") == "latest_valid_per_structure_v1"
    )
    # Freeze the registry before output paths can register a model.
    latest_rounds = dict(
        ((output_state or {}).get("upload_layout") or {}).get("model_rounds") or {}
    )
    latest_normalized = []
    from phase_agent.analysis.phase.phase_boundary import (
        phase_boundary_rule,
        outside_phase_boundary,
    )

    phase_rule = phase_boundary_rule(output_state)
    excluded = {
        ((review.get("source_model_by_record") or {}).get(record_id, review.get("model_version")), record_id)
        for review in (output_state or {}).get("phase_quality_exclusions") or []
        for record_id in review.get("record_ids") or []
    }
    from phase_agent.analysis.phase.phase_quality_restore import restored_records

    excluded -= restored_records(output_state)
    recovery_cycles = [
        *((output_state or {}).get("extrapolation_recovery_history") or []),
        ((output_state or {}).get("extrapolation_recovery_cycle") or {}),
    ]
    invalidated_tasks = {
        tid for cycle in recovery_cycles for tid in cycle.get("invalidated_task_ids") or []
    }
    invalidated_models = {
        version
        for cycle in recovery_cycles
        for version in cycle.get("invalidated_model_versions") or []
    }
    from phase_agent.analysis.convergence.mlip_relaxation import relaxation_failure

    tasks = {t.get("task_id"): t for t in (output_state or {}).get("tasks") or []}
    versions = sorted(
        {
            str(item.get("model_version") or item.get("source_version") or "unknown")
            for item in records
            if item.get("energy_method") == "mlip"
        }
    )
    if model_versions_only is not None:
        versions = [version for version in versions if version in model_versions_only]
        if set(versions) != set(model_versions_only):
            raise ValueError("model_only_hull_scope_missing")
    groups = [("mlip", version) for version in versions] + ([("dft", None)] if include_dft else [])
    layer_cache = {}
    from phase_agent.evidence.dft_extrapolation import failed_dft_task_ids, known_failed_frames

    failed_frames = known_failed_frames(output_state or {})
    failed_dft_tasks = failed_dft_task_ids(output_state or {})
    for method, model_version in groups:
        selected = [
            item
            for item in records
            if str(item.get("energy_method", "")).lower() == method
            and item.get("status", "completed") == "completed"
            and (method != "mlip" or item.get("source_task_id") not in invalidated_tasks)
            and (
                method != "mlip"
                or (item.get("model_version") or item.get("source_version"))
                not in invalidated_models
            )
            and (
                method != "mlip"
                or (item.get("model_version") or item.get("source_version"), item.get("record_id"))
                not in excluded
            )
            and (
                method != "mlip"
                or str(item.get("model_version") or item.get("source_version") or "unknown")
                == model_version
            )
        ]
        selected.sort(
            key=lambda item: (str(item.get("record_id") or ""), str(item.get("structure_id") or ""))
        )
        normalized, rejected = [], []
        for item in selected:
            if (
                method == "mlip"
                and (
                    (item.get("model_version") or item.get("source_version")),
                    item.get("structure_sha256"),
                )
                in failed_frames
            ) or (method == "dft" and item.get("source_task_id") in failed_dft_tasks):
                rejected.append(
                    {"record_id": item.get("record_id"), "reason": "excluded_extrapolation_failure"}
                )
                continue
            try:
                identification = item.get("phase_identification_status")
                if (identification not in (None, "identified")
                    or str(item.get("phase") or "").strip().lower() in {"", "x", "unknown", "unidentified"}):
                    raise ValueError("phase_identification_failed")
                if method == "mlip" and (
                    item.get("checks_passed", True) is not True
                    or relaxation_failure(tasks.get(item.get("source_task_id")) or item)
                ):
                    raise ValueError("MLIP relaxation quality standard not passed")
                if method == "dft":
                    from phase_agent.science.dft.spin_acceptance import spin_standard_passed

                    if item.get("checks_passed", True) is not True or not spin_standard_passed(
                        item
                    ):
                        raise ValueError("DFT quality/spin standard not passed")
                if item.get("energy_unit") != "eV":
                    raise ValueError("相图记录 energy_unit 必须为 'eV'")
                if phase_rule and not item.get("source_phase"):
                    task = tasks.get(item.get("source_task_id")) or {}
                    branch_id = item.get("branch_id") or task.get("branch_id")
                    branch = ((output_state or {}).get("branches") or {}).get(branch_id) or {}
                    source = branch.get("P") or task.get("source_phase")
                    if source:
                        item = {**item, "source_phase": source}
                if outside_phase_boundary(item, phase_rule):
                    raise ValueError("phase_outside_composition_boundary")
                composition = Composition(item["composition"])
                energy = _total_energy(item, composition, energy_basis)
                normalized.append(
                    {
                        **item,
                        "original_energy": item["energy"],
                        "normalized_total_energy": energy,
                        "composition": composition.as_dict(),
                    }
                )
            except (KeyError, TypeError, ValueError) as error:
                rejected.append({"record_id": item.get("record_id"), "reason": str(error)})
        if method == "mlip":
            from phase_agent.persistence.ledger.mc_energy_repair import (
                superseded_mc_energy_record_ids,
            )

            # Filter only verified replacements before both hulls and the read-only preview.
            superseded = superseded_mc_energy_record_ids(normalized, tasks.values())
            if superseded:
                normalized = [row for row in normalized if row.get("record_id") not in superseded]
            if latest_mode:
                latest_normalized.extend(normalized)
                if latest_only:
                    continue
        snapshot = _build_snapshot(
            method,
            normalized,
            rejected,
            energy_basis,
            (parent_versions or {}).get(method),
            phase_rule=phase_rule,
            layer_cache=layer_cache,
        )
        if method == "mlip":
            snapshot["model_version"] = model_version
            snapshot["energy_basis_id"] = f"mlip:{model_version}:{energy_basis}"
            snapshot["version"] = hashlib.sha256(
                f"{model_version}:{snapshot['version']}".encode()
            ).hexdigest()[:12]
            snapshot["parent_version"] = (parent_versions or {}).get(f"mlip:{model_version}")
            output["mlip_by_version"][model_version] = snapshot
        else:
            output["diagrams"][method] = snapshot
        refresh = (output_state or {}).get("model_refresh") or {}
        if (
            method == "mlip"
            and model_version == refresh.get("new_model_version")
            and refresh.get("plan")
        ):
            plan = refresh["plan"]
            successful = {
                t.get("input_structure_sha256")
                for t in (output_state or {}).get("tasks") or []
                if t.get("model_refresh_id") == plan["checksum"]
                and t.get("status") == "completed"
                and (
                    t.get("converged") is True
                    or (t.get("outputs") or {}).get("single_point_completed") is True
                )
                and t.get("checks_passed", True) is True
            }
            refreshed_count = len(successful)
            snapshot["refresh_coverage"] = {
                "refreshed": refreshed_count,
                "deferred": max(0, plan["total_unique"] - refreshed_count),
                "partial": refreshed_count < plan["total_unique"],
            }
        if output_directory is not None and not (
            latest_mode and method == "mlip" and model_version not in latest_rounds
        ):
            root = Path(output_directory)
            output_version = (
                model_version
                or active_model_version
                or (versions[0] if len(versions) == 1 else None)
            )
            directory = phase_snapshot_directory(root, method, output_version, state=output_state)
            if output_state is not None:
                from phase_agent.evidence.model_epoch import model_epoch

                snapshot["epoch"] = model_epoch(output_state, output_version)
            filename = f"phase_diagram_{method}_{snapshot['version']}"
            path = directory / f"{filename}.json"
            legacy_paths = [root / f"{filename}.json"]
            if method == "mlip":
                legacy_paths.insert(0, root / directory.parent.name / f"{filename}.json")
                legacy_paths.insert(0, root / "mlip" / directory.parent.name / f"{filename}.json")
            else:
                legacy_paths.insert(0, root / "dft" / f"{filename}.json")
            if not path.is_file():
                # Keep unchanged historical snapshots in place; do not duplicate them.
                path = next((candidate for candidate in legacy_paths if candidate.is_file()), path)
            if path.is_file():
                # The same input must reuse the original immutable snapshot.
                stored = json.loads(path.read_text(encoding="utf-8"))
                if stored.get("version") == snapshot["version"]:
                    stored["path"] = str(path)
                    snapshot.clear()
                    snapshot.update(stored)
                    archive = snapshot.get("archive_csv_path")
                    if model_versions_only is not None:
                        continue
                    if archive and Path(archive).is_file():
                        from phase_agent.analysis.phase.publish_current_csv import (
                            publish_current_csv,
                        )

                        publish_current_csv(snapshot, archive)
                    elif not snapshot.get("entries"):
                        _publish_empty_current_csv(snapshot, directory, filename)
                    continue
            directory.mkdir(parents=True, exist_ok=True)
            csv_path = directory / f"{filename}.csv"
            if snapshot.get("status") == "completed" and snapshot.get("entries"):
                export_phase_diagram_csv(snapshot, csv_path)
                from phase_agent.analysis.phase.publish_current_csv import publish_current_csv

                if model_versions_only is None:
                    publish_current_csv(snapshot, csv_path)
            elif not snapshot.get("entries") and model_versions_only is None:
                _publish_empty_current_csv(snapshot, directory, filename)
            snapshot["path"] = str(path)
            path.write_text(
                json.dumps(snapshot, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
    if model_versions_only is not None:
        return output
    chosen = active_model_version or (versions[0] if len(versions) == 1 else None)
    output["diagrams"]["mlip"] = output["mlip_by_version"].get(chosen) or {
        "method": "mlip",
        "model_version": chosen,
        "status": "unknown",
        "reason": "active_model_version_required"
        if chosen is None
        else "no_results_for_active_model",
        "entries": [],
    }
    if current_model_only and not latest_mode:
        output["diagrams"]["mlip"].update(
            energy_policy="current_model_only_v1",
            mixed_model_versions=False,
            source_model_versions=[chosen],
        )
    if latest_mode:
        from phase_agent.analysis.phase.latest_mlip_lineage import latest_mlip_records

        rounds = latest_rounds
        from phase_agent.analysis.phase.outside_refresh_hull import outside_refresh_inputs

        outside_inputs = outside_refresh_inputs(
            records, (output_state or {}).get("tasks") or [], rounds
        )
        from phase_agent.analysis.phase.outside_refresh_hull import unidentified_refresh_inputs

        unknown_inputs = unidentified_refresh_inputs(
            records, (output_state or {}).get("tasks") or [], rounds
        )
        from phase_agent.analysis.phase.outside_refresh_hull import rejected_refresh_inputs

        rejected_inputs = rejected_refresh_inputs(
            records,
            (output_state or {}).get("tasks") or [],
            rounds,
            preserve_extrapolation=(
                refresh.get("hull_source_policy") == "latest_valid_per_structure_v1"
                or (
                    not refresh.get("hull_source_policy")
                    and (output_state or {}).get("mlip_energy_policy")
                    == "latest_valid_per_structure_v1"
                )
            ),
        )
        latest_normalized = [
            row for row in latest_normalized
            if (row.get("model_version") or row.get("source_version")) not in rounds
            or rounds[row.get("model_version") or row.get("source_version")]
            >= rejected_inputs.get((row.get("structure_id"), row.get("structure_sha256")), 0)
        ]
        latest_normalized = [
            row for row in latest_normalized
            if (row.get("model_version") or row.get("source_version")) not in rounds
            or rounds[row.get("model_version") or row.get("source_version")]
            >= unknown_inputs.get((row.get("structure_id"), row.get("structure_sha256")), 0)
        ]
        latest_normalized = [
            row for row in latest_normalized
            if (row.get("model_version") or row.get("source_version")) not in rounds
            or rounds[row.get("model_version") or row.get("source_version")]
            >= outside_inputs.get((row.get("structure_id"), row.get("structure_sha256")), 0)
        ]
        try:
            latest, issues, aliases = latest_mlip_records(
                latest_normalized,
                (output_state or {}).get("tasks") or [],
                rounds,
                return_aliases=True,
            )
        except (OSError, ValueError, TypeError) as error:
            latest, issues, aliases = [], [{"reason": str(error)}], {}
        if issues:
            snapshot = {
                "method": "mlip",
                "model_version": chosen,
                "status": "unknown",
                "reason": "latest_structure_lineage_unresolved",
                "issues": issues,
                "entries": [],
                "energy_policy": "latest_valid_per_structure_v1",
                "version": hashlib.sha256(json.dumps(issues, sort_keys=True).encode()).hexdigest()[
                    :12
                ],
            }
        else:
            for record in latest:
                record["source_version"] = record.get("model_version") or record.get(
                    "source_version"
                )
            snapshot = _build_snapshot(
                "mlip",
                latest,
                [],
                energy_basis,
                (parent_versions or {}).get("mlip"),
                phase_rule=phase_rule,
                layer_cache=layer_cache,
            )
            sources = sorted({r["source_version"] for r in latest})
            provenance = [(r.get("record_id"), r["source_version"]) for r in latest]
            snapshot["version"] = hashlib.sha256(
                json.dumps(
                    [snapshot["version"], chosen, sorted(provenance), sorted(aliases.items())],
                    sort_keys=True,
                ).encode()
            ).hexdigest()[:12]
            snapshot["equivalent_record_aliases"] = aliases
            active_snapshot = output["mlip_by_version"].get(chosen) or {}
            if active_snapshot.get("refresh_coverage"):
                snapshot["refresh_coverage"] = active_snapshot["refresh_coverage"].copy()
            snapshot.update(
                model_version=chosen,
                energy_policy="latest_valid_per_structure_v1",
                energy_basis_id=f"mlip:latest-per-structure:{energy_basis}",
                source_model_versions=sources,
                mixed_model_versions=len(sources) > 1,
                independent_model_comparability="not_established",
            )
        if output_directory is not None and chosen in latest_rounds:
            directory = phase_snapshot_directory(
                Path(output_directory), "mlip", chosen, state=output_state
            )
            from phase_agent.evidence.model_epoch import model_epoch

            snapshot["epoch"] = model_epoch(output_state or {}, chosen)
            if snapshot.get("status") == "completed" and snapshot.get("entries"):
                directory.mkdir(parents=True, exist_ok=True)
                filename = f"phase_diagram_mlip_{snapshot['version']}"
                path = directory / f"{filename}.json"
                archive = directory / f"{filename}.csv"
                if path.is_file():
                    stored = json.loads(path.read_text(encoding="utf-8"))
                    if stored.get("version") != snapshot["version"]:
                        raise ValueError("mixed_hull_snapshot_identity_mismatch")
                    snapshot = stored
                else:
                    export_phase_diagram_csv(snapshot, archive)
                    snapshot["path"] = str(path)
                    path.write_text(
                        json.dumps(snapshot, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8",
                    )
                from phase_agent.analysis.phase.publish_current_csv import publish_current_csv

                if archive.is_file():
                    publish_current_csv(snapshot, archive)
            else:
                _publish_empty_current_csv(
                    snapshot, directory, f"phase_diagram_mlip_{snapshot['version']}"
                )
        output["diagrams"]["mlip"] = snapshot
    return output


def _publish_empty_current_csv(snapshot, directory, filename):
    """Do not leave old, now-ineligible points in the discoverable current CSV."""
    current = directory.parent / "phase_diagram.csv"
    if not current.is_file():
        return  # No bootstrap CSV for a system with no phase data yet.
    archive = directory / f"{filename}.csv"
    if not archive.is_file():
        export_phase_diagram_csv({**snapshot, "entries": []}, archive)
    from phase_agent.analysis.phase.publish_current_csv import publish_current_csv

    publish_current_csv(snapshot, archive)


def _total_energy(item, composition, basis):
    energy = float(item["energy"])
    if basis == "per_atom":
        return energy * composition.num_atoms
    if basis == "per_formula_unit":
        units = item.get("formula_units")
        if not isinstance(units, (int, float)) or units <= 0:
            raise ValueError("per_formula_unit 需要正数 formula_units")
        return energy * units
    return energy


def _build_snapshot(method, records, rejected, basis, parent, *, phase_rule=None, layer_cache=None):
    payload = [
        {
            "record_id": item.get("record_id"),
            "structure_id": item.get("structure_id"),
            "structure_path": item.get("structure_path"),
            "structure_sha256": item.get("structure_sha256"),
            "phase": item.get("phase"),
            "composition": item["composition"],
            "energy": item["normalized_total_energy"],
        }
        for item in records
    ]
    identity = {
        "method": method,
        "basis": basis,
        "algorithm": "na_eform_hull_v1",
        "na_layer_observation_rule": "at_least_three_occupied_na_layers_v1",
        "entries": payload,
    }
    if phase_rule is not None:
        identity["phase_boundary_rule"] = phase_rule
    version = hashlib.sha256(
        json.dumps(
            identity,
            sort_keys=True,
        ).encode()
    ).hexdigest()[:12]
    snapshot = {
        "method": method,
        "energy_basis": basis,
        "energy_basis_id": f"{method}:{basis}",
        "version": version,
        "parent_version": parent,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "entries": [],
        "rejected": rejected,
        "status": "completed",
    }
    if phase_rule is not None:
        snapshot["phase_boundary_rule"] = phase_rule
    from phase_agent.analysis.phase.phase_boundary import o1_only_endpoint

    if method == "mlip" and o1_only_endpoint(phase_rule) and not any(
        not float(r["composition"].get("Na", 0)) and (r.get("source_phase") or r.get("phase")) == "O1"
        for r in records
    ):
        snapshot.update({"status": "unknown", "reason": "missing_na0_o1_endpoint"})
        return snapshot
    if not records:
        snapshot.update({"status": "unknown", "reason": "no_identified_energy_records"})
        return snapshot
    try:
        elements = {element for item in records for element in item["composition"]}
        elemental_endpoints = {
            next(iter(item["composition"])) for item in records if len(item["composition"]) == 1
        }
        if records and not elements.issubset(elemental_endpoints):
            from phase_agent.analysis.phase.build_composition_hull_entries import (
                build_composition_hull_entries,
            )

            snapshot["entries"] = build_composition_hull_entries(records, layer_cache=layer_cache)
            snapshot["hull_domain"] = "observed_Na_endpoints"
            return snapshot
        entries = [
            PDEntry(
                item["composition"],
                item["normalized_total_energy"],
                name=item.get("record_id"),
            )
            for item in records
        ]
        diagram = PhaseDiagram(entries)
        for item, entry in zip(records, entries, strict=True):
            from phase_agent.analysis.phase.check_na_layer_uniformity import cached_na_layer_check

            na_check = cached_na_layer_check(check_na_layer_uniformity, item, layer_cache)
            snapshot["entries"].append(
                {
                    "record_id": item.get("record_id"),
                    "structure_id": item.get("structure_id"),
                    "structure_path": item.get("structure_path"),
                    "structure": item.get("structure"),
                    "phase": item.get("phase"),
                    "phase_identification_status": item.get("phase_identification_status"),
                    "unidentified_valid": item.get("unidentified_valid", False),
                    "composition": item["composition"],
                    "original_energy": item["original_energy"],
                    "normalized_total_energy": item["normalized_total_energy"],
                    "ehull": float(diagram.get_e_above_hull(entry)),
                    "ehull_unit": "eV/atom",
                    "is_stable": entry in diagram.stable_entries,
                    "source_version": item.get("source_version"),
                    "na_layer_uniform": na_check["uniform"],
                    "na_layer_occupied": na_check.get("occupied"),
                    "na_layer_status": na_check["status"],
                    "na_layer_rule": na_check["rule"],
                }
            )
    except Exception as error:
        if isinstance(error, ValueError) and "至少需要两个不同 Na 含量" in str(error):
            snapshot.update(
                {"status": "unknown", "reason": "insufficient_Na_endpoints", "error": str(error)}
            )
        else:
            snapshot.update({"status": "failed", "error": f"{type(error).__name__}: {error}"})
    return snapshot
