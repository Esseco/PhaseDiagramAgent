"""Write recovered calculation results to the ledger and refresh feedback."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json

from phase_agent.analysis.feedback.calculate_search_reward import calculate_search_reward
from phase_agent.evidence.summarize_agent_state import summarize_agent_state
from phase_agent.analysis.phase.update_phase_diagram import update_phase_diagram
from phase_agent.analysis.phase.refresh_identified_phases import refresh_identified_phases
from phase_agent.analysis.phase.ensure_phase_identification import ensure_phase_identification
from phase_agent.persistence.ledger.collect_calculation_results import collect_calculation_results
from phase_agent.persistence.ledger.coverage_report import coverage
from phase_agent.tools.state.reconcile_task_results import (
    TERMINAL_STATUSES as TERMINAL,
    merge_task_result,
    task_positions_by_id,
)


def phase_records_checksum(records):
    """Bind a saved diagram to the same canonical records used to build it."""
    return hashlib.sha256(
        json.dumps(
            sorted(
                records or [],
                key=lambda row: (
                    str(row.get("record_id") or ""),
                    str(row.get("structure_id") or ""),
                ),
            ),
            sort_keys=True,
            default=str,
        ).encode()
    ).hexdigest()


def apply_scientific_feedback(
    state,
    recovered_results,
    *,
    manager,
    ledger_path=None,
    phase_diagram_directory=None,
    final_frame_mlip_evaluator=None,
    active_model_version=None,
    phase_references=None,
    phase_identification_cache_path=None,
    _revalidated_task_ids=(),
    _owned=False,
):
    """Persist each terminal result once, then rebuild hull/reward summaries."""
    current = state if _owned else deepcopy(state)
    from phase_agent.persistence.shared_dft import publish, import_records

    if manager is not None:
        publish(current, manager, current.get("confirmed_config") or {})
        import_records(current, current.get("confirmed_config") or {})
    original_phase_records = deepcopy(current.get("phase_records") or [])
    processed = current.setdefault("feedback_processed_task_ids", [])
    current.setdefault("phase_records", [])
    current.setdefault("phase_diagrams", {})
    current.setdefault("phase_diagrams_by_model", {})
    current.setdefault("reward_states", {})
    current.setdefault("rewards", [])
    accepted, rejected, feedback_rows, refreshed = [], [], [], []
    if manager is None:
        rejected = [
            {"task_id": row.get("task_id"), "reason": "manager_unavailable"}
            for row in (recovered_results or [])
            if row.get("status") in TERMINAL
        ]
        current["agent_state_summary"] = summarize_agent_state(current)
        return {"state": current, "recorded": [], "rejected": rejected, "feedback_count": 0}
    from phase_agent.tools.state.dft_result_refresh import DFT_STAGES, validated_magnetic_refresh

    from phase_agent.persistence.ledger.result_validation import (
        validate_result_binding,
        InvalidScientificResult,
    )

    candidates = {}
    from phase_agent.persistence.ledger.mc_energy_repair import missing_verified_repair_tasks

    replay_ids = {t["task_id"] for t in missing_verified_repair_tasks(current)}
    replay_ids.update(_revalidated_task_ids)
    task_positions = task_positions_by_id(current.get("tasks") or [])
    settled_ids = set(current.get("processed_task_ids") or [])
    processed_ids = {identifier for identifier in processed if isinstance(identifier, str)}

    def was_processed(identifier):
        return (
            identifier in processed_ids if isinstance(identifier, str) else identifier in processed
        )

    for incoming in recovered_results or []:
        if not isinstance(incoming, dict):
            rejected.append({"task_id": None, "reason": "result_object_required"})
            continue
        task_id = incoming.get("task_id")
        if isinstance(task_id, str):
            position = task_positions.get(task_id)
        else:
            position = next(
                (
                    i
                    for i, row in enumerate(current.get("tasks", []))
                    if row.get("task_id") == task_id
                ),
                None,
            )
        prior = current["tasks"][position] if position is not None else None
        try:
            validate_result_binding(incoming, prior or {})
        except InvalidScientificResult as error:
            rejected.append({"task_id": task_id, "reason": error.code})
            current.setdefault("result_validation_errors", {})[str(task_id)] = {
                "code": error.code,
                "task_id": task_id if isinstance(task_id, str) else None,
                "scope": "task",
                "automatic_retry": False,
            }
            continue
        if prior and prior.get("recovery_cancelled") is True:
            rejected.append(
                {
                    "task_id": task_id,
                    "reason": "dft_recovery_cancelled_by_user"
                    if prior.get("stage") in {"dft_single_point", "dft_relax"}
                    else "task_wait_cancelled_by_user",
                }
            )
            continue
        # Recovery passes the raw batch again. Never let a later report replace
        # the receipt already used for settlement, even on the first feedback pass.
        if incoming.get("status") not in TERMINAL and (
            was_processed(task_id) or (prior or {}).get("status") in TERMINAL
        ):
            continue
        if was_processed(task_id):
            if task_id in replay_ids and prior is not None:
                result = deepcopy(prior)
            else:
                if incoming.get("stage") not in DFT_STAGES or prior is None:
                    continue
                checked = validated_magnetic_refresh(prior, incoming)
                if checked["status"] == "rejected":
                    rejected.append({"task_id": task_id, "reason": checked["reason"]})
                    continue
                result = checked.get("result", deepcopy(prior))
        elif (
            prior
            and prior.get("status") in TERMINAL
            and (task_id in settled_ids or task_id in candidates)
        ):
            candidates[task_id] = prior
            continue
        else:
            result = deepcopy(merge_task_result(prior or {}, incoming))
        if prior is not None:
            current["tasks"][position] = result
        else:
            tasks = current.setdefault("tasks", [])
            if isinstance(task_id, str):
                task_positions.setdefault(task_id, len(tasks))
            tasks.append(result)
        candidates[task_id] = result
    from phase_agent.persistence.ledger.result_validation import (
        validate_scientific_result,
        InvalidScientificResult,
    )

    invalid = current.setdefault("scientific_feedback_errors", {})
    for task in current.get("tasks") or []:
        task_id = task.get("task_id")
        try:
            validate_scientific_result(task)
        except InvalidScientificResult as error:
            invalid[task_id] = {
                "code": error.code,
                "task_id": task_id,
                "scope": "task",
                "result_path": task.get("result_path"),
                "automatic_retry": False,
                "recovery": "保留原结果；核对并重新导入有效凭据，不重算",
            }
            candidates.pop(task_id, None)
            rejected.append({"task_id": task_id, "reason": error.code})
        else:
            invalid.pop(task_id, None)
    for record in current.get("phase_records") or []:
        if record.get("source_task_id") in invalid:
            record.update(status="excluded_invalid_result", checks_passed=False)
    # Classification is cached by final geometry; reassess legacy DFT records
    # when phase/scope or captured magnetism changes, even without a new return.
    from phase_agent.interface_compatibility import call_with_optimizations

    from phase_agent.runtime.turn_process import timed_call

    current, _ = timed_call(
        "history_phase_identification",
        call_with_optimizations,
        ensure_phase_identification,
        current,
        manager,
        category="processing",
        phase_references=phase_references,
        cache_path=phase_identification_cache_path,
        _optimizations={"_owned": True},
    )
    processed = current.setdefault("feedback_processed_task_ids", [])
    processed_ids = {identifier for identifier in processed if isinstance(identifier, str)}
    for position, task in enumerate(current.get("tasks", [])):
        task_id = task.get("task_id")
        if task_id in invalid or task_positions.get(task_id, position) != position:
            continue
        if task_id in candidates or (was_processed(task_id) and task.get("stage") in DFT_STAGES):
            candidates[task_id] = task
    phase_record_ids = {row.get("record_id") for row in current["phase_records"]}
    for incoming in candidates.values():
        result = deepcopy(incoming)
        task_id = result.get("task_id")
        if not task_id or result.get("status") not in TERMINAL:
            continue
        if result.get("mp_reference_id"):
            if not was_processed(task_id) and result["status"] == "completed":
                from phase_agent.tools.workflows.mp_competing_workflow import recover

                try:
                    recover(result)
                except (ValueError, TypeError, KeyError, OSError) as error:
                    rejected.append({"task_id": task_id, "reason": str(error)})
                    continue
                processed.append(task_id)
                processed_ids.add(task_id)
            continue
        structure_id = result.get("structure_id") or result.get("object_id")
        if structure_id not in manager.data.get("structures", {}):
            rejected.append({"task_id": task_id, "reason": "unknown_structure"})
            continue
        if result.get("stage") not in getattr(manager, "stages", manager.STAGES):
            rejected.append({"task_id": task_id, "reason": "unknown_stage"})
            continue
        from phase_agent.science.dft.spin_acceptance import apply_dft_spin_standard

        result = apply_dft_spin_standard(result, manager)
        from phase_agent.tools.workflows.dft_feedback_refresh import (
            assessment_changed,
            sync_dft_assessment,
        )

        is_refresh = was_processed(task_id)
        if (
            is_refresh
            and task_id not in replay_ids
            and (result.get("stage") not in DFT_STAGES or not assessment_changed(current, result))
        ):
            continue
        if "energy_repair_source_model_version" in result:
            from phase_agent.persistence.ledger.mc_energy_repair import (
                cross_model_repair_binding_valid,
            )

            if not cross_model_repair_binding_valid(current, result):
                rejected.append(
                    {"task_id": task_id, "reason": "cross_model_repair_binding_invalid"}
                )
                continue
        if result.get("stage") in DFT_STAGES:
            sync_dft_assessment(current, result, manager)
        collected = collect_calculation_results(
            manager, structure_id, result, ledger_path=None, refresh_existing=is_refresh
        )
        if not is_refresh:
            _record_cost_observation(current, result, manager, structure_id)
        from phase_agent.analysis.feedback.dft_result_products import record_dft_products

        record_dft_products(
            current, result, final_frame_mlip_evaluator, manager, refresh=is_refresh
        )
        if not is_refresh and (result.get("outputs") or {}).get("training_ready") is not True:
            # Legacy energy-only evidence is kept separate from paired E/F metrics.
            _record_final_frame_error(current, result, manager, structure_id)
        if is_refresh:
            refreshed.append(task_id)
        else:
            processed.append(task_id)
            if isinstance(task_id, str):
                processed_ids.add(task_id)
            accepted.append(collected)
        phase_record = collected.get("phase_record")
        # Recovery perturbations are a training pool, not phase-diagram samples.
        if result.get("perturbation_batch_id") and result.get("stage") == "relax_and_feature":
            phase_record = None
        if phase_record and phase_record["record_id"] not in phase_record_ids:
            phase_record_ids.add(phase_record["record_id"])
            current["phase_records"].append(phase_record)
            if not is_refresh:
                feedback_rows.append({**result, "phase_record": phase_record})

    _restore_revalidated_phase_records(current, manager, _revalidated_task_ids)
    refresh_identified_phases(current)
    # Preserve the existing cached classification for dataset/phase consumers.
    phases = {r.get("source_task_id"): r for r in current.get("phase_records", [])}
    for record in current.get("dft_dataset_records", []):
        phase = phases.get(record.get("task_id"))
        if phase:
            record["actual_phase"] = phase.get("phase")
            record["phase_identification"] = deepcopy(phase.get("phase_identification"))
    selected_model = active_model_version or current.get("active_model_version")
    if selected_model is not None:
        current["active_model_version"] = selected_model
    records_checksum = phase_records_checksum(current.get("phase_records"))
    if (
        current.get("phase_diagram_input_checksum") is None
        and current.get("phase_diagrams")
        and not feedback_rows
        and original_phase_records == (current.get("phase_records") or [])
    ):
        # Adopt the saved legacy diagram without exporting unchanged data once more.
        current["phase_diagram_input_checksum"] = records_checksum
    diagram_updated = False
    if current.get("phase_records") and (
        records_checksum != current.get("phase_diagram_input_checksum")
        or selected_model
        != (current.get("phase_diagrams", {}).get("mlip") or {}).get("model_version")
    ):
        previous = deepcopy(current["phase_diagrams"])
        previous_models = current["phase_diagrams_by_model"]
        output = timed_call(
            "phase_diagram_update",
            update_phase_diagram,
            current["phase_records"],
            category="processing",
            output_directory=phase_diagram_directory,
            parent_versions={
                **{name: row.get("version") for name, row in previous.items()},
                **{f"mlip:{name}": row.get("version") for name, row in previous_models.items()},
            },
            active_model_version=active_model_version or current.get("active_model_version"),
            output_state=current,
            include_dft=False,
        )
        diagrams = {**previous, **output["diagrams"]}  # Historical diagnostic links stay immutable.
        current["phase_diagrams_by_model"].update(output["mlip_by_version"])
        current["phase_diagrams"] = diagrams
        current["phase_diagram_input_checksum"] = records_checksum
        diagram_updated = True
        if feedback_rows:
            _record_convergence_round(current, previous, diagrams)
            _record_rewards(current, previous, diagrams, feedback_rows)
    current["coverage"] = coverage(manager.data, manager.stages, manager.stage_labels)
    current["agent_state_summary"] = summarize_agent_state(current)
    from phase_agent.analysis.feedback.dft_result_products import export_dft_products
    from phase_agent.analysis.feedback.export_dft_products import ensure_output_catalog

    # Publish once, with the new hull and the matching DFT statistics already in state.
    if accepted or refreshed or rejected or not export_dft_products(
        current, phase_diagram_directory, check_reuse_only=True
    ):
        export_dft_products(current, phase_diagram_directory)
    else:
        ensure_output_catalog(current, phase_diagram_directory, changed=diagram_updated)
    if ledger_path is not None and (accepted or refreshed):
        manager.save(ledger_path)
    publish(current, manager, current.get("confirmed_config") or {})
    return {
        "state": current,
        "recorded": accepted,
        "rejected": rejected,
        "feedback_count": len(feedback_rows),
        "metadata_refreshed_task_ids": refreshed,
    }


def _restore_revalidated_phase_records(state, manager, revalidated=()):
    """Re-admit saved evidence only; never replay ledger writes or cost settlement."""
    from phase_agent.persistence.ledger.collect_calculation_results import _phase_record

    tasks = {task.get("task_id"): task for task in state.get("tasks") or []}
    invalid = state.get("scientific_feedback_errors") or {}
    processed = set(state.get("feedback_processed_task_ids") or [])
    for record in state.get("phase_records") or []:
        task_id = record.get("source_task_id")
        task = tasks.get(task_id)
        if (
            (record.get("status") != "excluded_invalid_result"
             and not (task_id in revalidated and record.get("status") == "excluded_extrapolation_failure"))
            or task_id in invalid
            or task_id not in processed
            or not task
            or task.get("status") != "completed"
            or task.get("structure_id") not in manager.data.get("structures", {})
        ):
            continue
        structure = manager.data["structures"][task["structure_id"]]
        if not any(
            row.get("result_id") == record.get("record_id")
            and (row.get("metadata") or {}).get("task_id") == task_id
            for row in (structure.get("stage_history") or {}).get(task.get("stage"), [])
        ):
            continue
        checked = _phase_record(
            manager, task["structure_id"], record.get("record_id"), task.get("stage"), task
        )
        if checked and all(
            record.get(key) == checked.get(key)
            for key in (
                "source_task_id",
                "structure_id",
                "stage",
                "energy",
                "energy_unit",
                "energy_method",
                "model_version",
                "source_version",
                "composition",
                "structure_path",
                "structure_sha256",
            )
        ):
            record.update(status=checked["status"], checks_passed=checked["checks_passed"])


def _record_rewards(state, previous, diagrams, feedback_rows):
    for method in ("mlip",):
        relevant = [
            row
            for row in feedback_rows
            if row["phase_record"].get("energy_method") == method
            and (
                method != "mlip"
                or row["phase_record"].get("model_version")
                == (diagrams.get("mlip") or {}).get("model_version")
            )
        ]
        before, after = previous.get(method), diagrams.get(method)
        if (
            not relevant
            or not before
            or not after
            or after.get("status") != "completed"
            or before.get("energy_basis_id") != after.get("energy_basis_id")
        ):
            continue
        reward = calculate_search_reward(
            before,
            after,
            batch_id="feedback:"
            + method
            + ":"
            + "+".join(sorted(row["task_id"] for row in relevant)),
            task_ids=[row["task_id"] for row in relevant],
            actual_cost=sum(_cost(row.get("actual_cost")) for row in relevant),
            reward_state=state["reward_states"].get(method),
        )
        reward.update(
            {
                "energy_method": method,
                "energy_basis_id": after.get("energy_basis_id"),
                "previous_version": before.get("version"),
                "current_version": after.get("version"),
            }
        )
        state["reward_states"][method] = reward.pop("state")
        state["rewards"].append(reward)


def _cost(value):
    if isinstance(value, dict):
        return float(value.get("value", value.get("relative_cost", 0)) or 0)
    return float(value or 0)


def _record_cost_observation(state, result, manager, structure_id):
    raw_actual = result.get("actual_cost")
    actual = _cost(raw_actual) if raw_actual is not None else None
    estimated = result.get("estimated_cost")
    planned = float(result.get("planned_relative_cost", 0) or 0)
    record = manager.data["structures"].get(structure_id) or {}
    atoms = (record.get("metadata") or {}).get("atom_count") or result.get("outputs", {}).get(
        "atom_count"
    )
    state.setdefault("cost_history", []).append(
        {
            "task_id": result.get("task_id"),
            "stage": result.get("stage"),
            "atom_count": atoms,
            "planned_cost": planned,
            "actual_cost": actual,
            "estimated_cost": estimated,
            "actual_cost_known": actual is not None,
            "actual_gpu_core_hours": result.get("actual_gpu_core_hours"),
            "status": result.get("status"),
            "runtime_observation": deepcopy(result.get("runtime_observation") or {}),
            "actual_mc_steps": result.get("actual_mc_steps"),
        }
    )


def _record_final_frame_error(state, result, manager, structure_id, evaluator=None):
    if result.get("status") != "completed" or result.get("stage") not in {
        "dft_single_point",
        "dft_relax",
    }:
        return
    if result.get("checks_passed", True) is not True:
        return
    outputs = result.get("outputs") or {}
    dft_energy = outputs.get("energy")
    mlip_energy = outputs.get("final_frame_mlip_energy")
    if mlip_energy is None and callable(evaluator):
        evaluated = evaluator(result=deepcopy(result), structure_id=structure_id, manager=manager)
        mlip_energy = evaluated.get("energy") if isinstance(evaluated, dict) else evaluated
    if dft_energy is None or mlip_energy is None:
        return
    record = manager.data["structures"].get(structure_id) or {}
    atoms = outputs.get("atom_count") or (record.get("metadata") or {}).get("atom_count")
    if not atoms:
        composition = record.get("composition") or {}
        atoms = sum(float(value) for value in composition.values())
    if not atoms:
        return
    state.setdefault("final_frame_dft_errors", []).append(
        {
            "task_id": result.get("task_id"),
            "structure_id": structure_id,
            "error_ev_per_atom": abs(float(dft_energy) - float(mlip_energy)) / float(atoms),
            "comparison": "mlip_vs_dft_on_final_stable_structure",
            "dft_energy": float(dft_energy),
            "mlip_energy": float(mlip_energy),
        }
    )


def _record_convergence_round(state, previous, current):
    method = "mlip"
    version = state.get("active_model_version")
    baseline = previous.get("mlip") or {}
    if baseline.get("model_version") == version and baseline.get("entries"):
        state.setdefault("mlip_feedback_baselines", {}).setdefault(version, deepcopy(baseline))
    before, after = previous.get(method) or {}, current.get(method) or {}
    if before.get("energy_basis_id") != after.get("energy_basis_id"):
        return
    if not before.get("entries") or not after.get("entries"):
        return
    from collections import Counter

    counts_before = Counter(row.get("structure_id") for row in before["entries"])
    counts_after = Counter(row.get("structure_id") for row in after["entries"])
    duplicated = {key for counts in (counts_before, counts_after) for key, n in counts.items() if n > 1}

    def frame_map(entries):
        result = {}
        for row in entries:
            identity = row.get("structure_id")
            if not isinstance(identity, str) or not identity:
                return None
            if identity in duplicated:
                sha = row.get("structure_sha256")
                if not isinstance(sha, str) or not sha:
                    return None
                identity = identity + ":frame:" + sha
            if identity in result:
                return None
            result[identity] = row
        return result

    old, new = frame_map(before["entries"]), frame_map(after["entries"])
    if old is None or new is None:
        evidence = {"method": method, "previous_version": before.get("version"),
                    "current_version": after.get("version"), "hull_change": None,
                    "ground_state_ids": [], "ground_state_unchanged": None,
                    "reason": "ambiguous_structure_frame_identity"}
        state.setdefault("convergence_history", []).append(evidence)
        epoch = next((row for row in reversed(state.get("model_update_epochs") or [])
                      if row.get("model_version") == version), None)
        if epoch is not None:
            epoch.update(hull_change=None, ground_state_unchanged=None,
                         convergence_evidence_method=method, hull_version=after.get("version"))
        return
    common = set(old) & set(new)
    hull_change = max(
        (abs(float(old[key]["ehull"]) - float(new[key]["ehull"])) for key in common), default=None
    )
    old_ground = {key for key, row in old.items() if row.get("is_stable")}
    new_ground = {key for key, row in new.items() if row.get("is_stable")}
    evidence = {
        "method": method,
        "previous_version": before.get("version"),
        "current_version": after.get("version"),
        "hull_change": hull_change,
        "ground_state_ids": sorted(new_ground),
        "ground_state_unchanged": old_ground == new_ground,
    }
    state.setdefault("convergence_history", []).append(evidence)
    # Attach evidence to an existing model-update epoch; never create an epoch
    # from an MC/result sub-round under the same model.
    active_version = state.get("active_model_version")
    epoch = next(
        (
            row
            for row in reversed(state.get("model_update_epochs") or [])
            if row.get("model_version") == active_version
        ),
        None,
    )
    if epoch is not None:
        epoch.update(
            {
                "hull_change": hull_change,
                "ground_state_unchanged": old_ground == new_ground,
                "hull_version": after.get("version"),
                "convergence_evidence_method": method,
            }
        )
