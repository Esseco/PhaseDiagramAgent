"""Reconcile a hash-bound external FT run as a new scientific epoch."""

from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from filelock import FileLock
from pymatgen.core import Structure

from phase_agent.configuration.session.resolve_workspace_paths import workspace_root_from_state
from phase_agent.agents.reliability.extrapolation_round import assess_recovered_round
from phase_agent.agents.strategic.codex_team import CodexTeam
from phase_agent.analysis.phase.update_phase_diagram import update_phase_diagram
from phase_agent.evidence.model_epoch import model_epoch
from phase_agent.persistence.ledger.collect_calculation_results import (
    collect_calculation_results,
    phase_record_from_frame,
)
from phase_agent.persistence.ledger.phase_data_manager import PhaseDataManager
from phase_agent.persistence.result_recovery_commit import commit_result_recovery
from phase_agent.policies.workflow_policy import active_tasks
from phase_agent.runtime.codex.formal_trial_intake import _input_records, verify_refresh
from phase_agent.runtime.codex.relax_mc_trials import read_trials
from phase_agent.science.structures.identify_layered_phase_fast import identify_layered_phase_fast
from phase_agent.tools.remote.transfer_bundle import checksum, local_path
from phase_agent.tools.state.reconcile_task_results import reconcile_verified_batch
from phase_agent.tools.step_runner.file_protocol import read_json
from phase_agent.tools.workflows.apply_scientific_feedback import phase_records_checksum
from phase_agent.tools.workflows.create_model_update_handler import complete_candidate_activation
from phase_agent.tools.workflows.model_refresh_gate import advance_refresh

_ALLOWED_PHASES = {"O1", "O3", "P3"}


def _json(archive, name):
    return json.loads(archive.read(name))


def _phase_fields(outputs, phase, scope):
    identified = phase in _ALLOWED_PHASES
    status = "identified" if identified else "unknown" if phase == "unknown" else "outside_boundary"
    outputs["phase_identification"] = {
        "status": status,
        "observed_phase": phase,
        "phase": phase if identified else None,
        "origin": "external_verified_trial",
        "classification_scope": scope,
        "structure_sha256": outputs["structure_checksum"],
    }
    outputs["actual_phase"] = phase if identified else None
    return status


def _bind_model(output, model):
    output["external_worker_model_version"] = output.get("mlip_version")
    output["mlip_version"] = model
    return output


def _refresh_results(source, inputs, model, config, folder, active_folder, scope):
    with ZipFile(inputs) as frozen, ZipFile(source) as archive:
        frozen_tasks = _input_records(frozen)
        details = {row["task_id"]: row for row in _json(archive, "results/refresh_details.json")}
        manifest = _json(archive, "manifest.json")
        prefix = manifest["root"].rstrip("/") + "/"
        output = []
        for task_id, original in frozen_tasks.items():
            row = details[task_id]
            raw = row["structure_path"].removeprefix(prefix)
            parent = raw.rsplit("/", 1)[0]
            worker = _json(archive, parent + "/worker_result.json")
            saved = _json(archive, parent + "/summary.json")
            payload = archive.read(raw)
            if (
                not row["structure_path"].startswith(prefix)
                or any(
                    row[k] != saved[k]
                    for k in (
                        "task_id",
                        "structure_id",
                        "structure_path",
                        "energy",
                        "composition",
                        "operation",
                        "relaxed",
                        "converged",
                        "extrapolation_failure",
                    )
                )
                or sha256(payload).hexdigest() != worker["structure_checksum"]
            ):
                raise ValueError("external_refresh_detail_binding_mismatch:" + task_id)
            name = task_id + ".vasp"
            local_path(folder / name).write_bytes(payload)
            target = str(active_folder / name)
            worker["structure_path"] = target
            if worker.get("energy_per_atom") is not None:
                per_atom = worker["energy"] / sum(worker["composition"].values())
                raw_per_atom = worker["energy_per_atom"]
                if abs(raw_per_atom - per_atom) > 5e-6:
                    raise ValueError("external_FP32_energy_components_inconsistent:" + task_id)
                worker["external_reported_energy_per_atom"] = raw_per_atom
                worker["energy_per_atom"] = per_atom
            _bind_model(worker, model)
            initial = (worker.get("refresh_force_followup") or {}).get("initial_prediction")
            if initial:
                _bind_model(initial, model)
                initial.pop("structure_path", None)
            status = _phase_fields(worker, row["phase"], scope)
            task = {
                "task_id": "FT-" + scope[:12] + "-" + task_id,
                "task_key": "external-ft:" + scope + ":" + task_id,
                "external_task_id": task_id,
                "source_archive_member": raw,
                "structure_id": original["structure_id"],
                "branch_id": original.get("branch_id"),
                "stage": "relax_and_feature",
                "model_version": model,
                "config_version": config,
                "input_structure_sha256": original["input_structure_sha256"],
                "parameters": {
                    **original["parameters"],
                    "mace_head": "target_head",
                    "mace_default_dtype": "float32",
                    "feature_difference_threshold": 30.0,
                },
                "model_refresh_id": scope,
                "status": "completed",
                "outputs": worker,
                "converged": row["converged"] is True
                or worker.get("single_point_completed") is True,
                "checks_passed": True,
                "result_path": target,
                "phase_identification_status": status,
            }
            if status == "unknown":
                task.update(
                    checks_passed=False,
                    result_disposition="discarded_unknown_phase",
                    phase_evidence_recovery={
                        "decision": "discard_unknown",
                        "basis": "external_phase_report",
                    },
                )
            output.append(task)
        return output


def _mc_results(trial, sources, manager, model, config, scope):
    by_index = defaultdict(list)
    for candidate in trial["candidates"]:
        by_index[candidate["candidate_id"].rsplit(":", 2)[-2]].append(candidate)
    tasks, candidates, frames = [], [], []
    with ZipFile(trial["archive_path"]) as archive:
        for task in trial["tasks"]:
            original = sources[task["task_id"]]
            if original["branch_id"] != task["branch_id"]:
                raise ValueError("external_mc_seed_branch_mismatch")
            idx = f"{task['index']:02d}"
            base = f"runs/{idx}_{task['branch_id']}"
            result = _json(archive, base + "/result.json")
            if (
                result["actual_mc_steps"] != task["steps"]
                or result.get("segment_complete") is not True
            ):
                raise ValueError("external_mc_result_binding_mismatch")
            new_id = "FT-MC-" + scope[:12] + "-" + idx
            slots = sorted(by_index[idx], key=lambda row: row["rank"])
            if len(slots) != task["candidate_count"] or len(slots) != len(result["pool_summary"]):
                raise ValueError("external_mc_candidate_count_mismatch")
            records = []
            for frame, raw in zip(slots, result["pool_summary"], strict=True):
                location = local_path(frame["structure_path"])
                if (
                    checksum(location) != frame["sha256"]
                    or raw["energy_main_model_per_atom"] != frame["energy_eV_atom"]
                ):
                    raise ValueError("external_mc_frame_hash_or_energy_mismatch")
                structure = Structure.from_file(location)
                phase = identify_layered_phase_fast(structure)["phase"]
                if phase not in _ALLOWED_PHASES and "X" in phase:
                    phase = "unknown"
                composition = structure.composition.as_dict()
                sid = manager.add_structure(
                    branch_id=task["branch_id"],
                    arrangement={"external_geometry_sha256": frame["sha256"]},
                    composition=composition,
                    source_path=location,
                    metadata={"origin": "external_formal_relax_mc", "trial_id": trial["trial_id"]},
                )
                raw_output = {
                    "structure_path": str(location),
                    "structure_checksum": frame["sha256"],
                    "composition": composition,
                    "energy_per_atom": frame["energy_eV_atom"],
                    "energy": frame["energy_eV_atom"] * len(structure),
                    "energy_unit": "eV",
                    "mlip_name": "MACE",
                    "mlip_version": model,
                    "qbc": {"status": "not_available_single_model", "member_count": 1},
                }
                observation_status = _phase_fields(raw_output, phase, scope)
                candidate = {
                    "candidate_id": sid,
                    "structure_id": sid,
                    "source_task_id": new_id,
                    "branch_id": task["branch_id"],
                    "structure_path": str(location),
                    "structure_sha256": frame["sha256"],
                    "composition": composition,
                    "phase": phase,
                    "phase_identification_status": observation_status,
                    "energy_per_atom": frame["energy_eV_atom"],
                    "model_version": model,
                    "energy_source_version": model,
                    "candidate_origin": "external_formal_relax_mc",
                    "qbc": raw_output["qbc"],
                }
                records.append((candidate, raw_output))
                candidates.append(candidate)
            best, best_output = records[0]
            if best["structure_sha256"] != result["structure_checksum"]:
                raise ValueError("external_mc_best_frame_mismatch")
            output = {**result, **best_output}
            output["pool_summary"] = [
                {
                    **row,
                    "structure_path": data["structure_path"],
                    "structure_id": data["structure_id"],
                }
                for row, (data, _) in zip(result["pool_summary"], records, strict=True)
            ]
            tasks.append(
                {
                    "task_id": new_id,
                    "task_key": new_id,
                    "structure_id": best["structure_id"],
                    "branch_id": task["branch_id"],
                    "stage": "deep_search",
                    "model_version": model,
                    "config_version": config,
                    "status": "completed",
                    "checks_passed": True,
                    "converged": result.get("converged"),
                    "outputs": output,
                    "actual_mc_steps": task["steps"],
                    "relax_mc_bundle_id": trial["trial_id"],
                    "result_path": best["structure_path"],
                    "external_scheduler": task["slurm"],
                    "phase_identification_status": best["phase_identification_status"],
                }
            )
            frames.extend(records[1:])
    return tasks, candidates, frames


def _collect(state, tasks, manager):
    reconcile_verified_batch(
        state, tasks, external_ids={task["task_id"] for task in tasks}, _owned=True
    )
    for task in tasks:
        row = collect_calculation_results(manager, task["structure_id"], task)
        record = row["phase_record"]
        if record is not None:
            if task["phase_identification_status"] == "outside_boundary":
                record.update(
                    status="outside_search_boundary", phase_identification_status="outside_boundary"
                )
            state["phase_records"].append(record)
        state.setdefault("feedback_processed_task_ids", []).append(task["task_id"])


def _diagram(state, model):
    old_diagram = state["phase_diagrams"].get("mlip") or {}
    report = update_phase_diagram(
        state["phase_records"],
        active_model_version=model,
        output_state=state,
        parent_versions={"mlip": old_diagram.get("version")},
        model_versions_only=[model],
    )
    snapshot = report["mlip_by_version"].get(model) or report["diagrams"].get("mlip") or {}
    if (
        snapshot.get("status") != "completed"
        or snapshot.get("model_version") != model
        or any(row.get("source_version") != model for row in snapshot["entries"])
        or {0.0, 1.0} - {row.get("x_Na_per_O2") for row in snapshot["entries"]}
    ):
        raise ValueError(
            f"external_trial_did_not_produce_current_model_hull:{snapshot.get('status')}:{snapshot.get('reason')}:entries={len(snapshot.get('entries', []))}"
        )
    state["phase_diagrams"]["mlip"] = snapshot
    state.setdefault("phase_diagrams_by_model", {})[model] = snapshot
    return snapshot


def _prepare_projection(state, ledger, stored, trial, inputs, source, stage, target, approval):
    model = stored["model"]["version"]
    config = state["confirmed_config_version"]
    old = state["active_model_version"]
    previous_refresh = deepcopy(state["model_refresh"])
    scope = stored["external_trial_intake"]["refresh_evidence"]["archive_sha256"]
    analysis_output = state.pop("analysis_output_directory", None)
    outcome = complete_candidate_activation(state, stored, approval_reason=approval)
    if outcome["status"] != "activated":
        raise ValueError("external_model_activation_rejected:" + str(outcome.get("reason")))
    state = outcome["state"]
    state.setdefault("external_epoch_previous_refreshes", {})[old] = previous_refresh
    cycle = state.pop("extrapolation_recovery_cycle", None)
    if cycle:
        archived = {
            **cycle,
            "status": "superseded_by_external_epoch",
            "prior_status": cycle["status"],
            "superseded_by": model,
            "supersession_source_sha256": scope,
        }
        state.setdefault("extrapolation_recovery_history", []).append(archived)
    state["mlip_energy_policy"] = "current_model_only_v1"

    results = _refresh_results(source, inputs, model, config, stage, target, scope)
    if stage != target:
        if local_path(target).exists():
            if any(
                checksum(path) != checksum(local_path(target / path.name))
                for path in stage.iterdir()
            ):
                raise ValueError("preexisting formal refresh frames differ")
        else:
            stage.rename(local_path(target))
    new_ids = [row["task_id"] for row in results]
    if set(previous_refresh["task_ids"]) != {row["external_task_id"] for row in results}:
        raise ValueError("external_refresh_source_task_scope_changed")
    report = assess_recovered_round(
        results,
        model_version=model,
        scope_complete=True,
        round_kind="epoch_refresh",
    )
    if report["status"] != "complete" or report["failure_count"] != 0:
        raise ValueError("canonical FT extrapolation assessment failed:" + str(report))
    state["model_refresh"].update(
        status="waiting_results",
        task_ids=new_ids,
        wave=0,
        hull_source_policy="current_model_only_v1",
        plan={
            **previous_refresh["plan"],
            "checksum": scope,
            "new_model_version": model,
            "old_model_version": old,
            "model": stored["model"],
            "energy_policy": "current_model_only_v1",
        },
        external_source={"archive_sha256": scope, "trial_id": trial["trial_id"]},
    )
    manager = PhaseDataManager(ledger["boundary"], ledger.get("system_config"))
    manager.data = ledger
    _collect(state, results, manager)
    initial_hull = _diagram(state, model)
    state, blocked = advance_refresh(state, _owned=True, manager=manager)
    if blocked or state["model_refresh"]["status"] != "completed":
        raise ValueError("canonical FT refresh gate blocked:" + str(blocked))
    state["model_refresh"]["refresh_hull_version"] = initial_hull["version"]

    sources = {row["external_task_id"]: row for row in results}
    mc_tasks, mc_candidates, frames = _mc_results(trial, sources, manager, model, config, scope)
    _collect(state, mc_tasks, manager)
    by_task = {row["task_id"]: row for row in mc_tasks}
    for candidate, output in frames:
        if output["phase_identification"]["status"] != "identified":
            continue
        task_id, sid = candidate["source_task_id"], candidate["structure_id"]
        record_id = "FT-P-" + sha256((task_id + ":" + sid).encode()).hexdigest()[:20]
        state["phase_records"].append(
            phase_record_from_frame(by_task[task_id], sid, record_id, output)
        )
    snapshot = _diagram(state, model)
    snapshot["refresh_coverage"] = {
        key: state["model_refresh"][key] for key in ("refreshed", "deferred", "partial")
    }
    entries = {row["structure_id"]: row for row in snapshot["entries"]}
    for candidate in mc_candidates:
        entry = entries.get(candidate["structure_id"])
        candidate.update(
            phase_diagram_version=snapshot["version"],
            predicted_Ehull=(entry or {}).get("ehull"),
            ehull_unit="eV/atom",
        )
    bundle = trial["trial_id"]
    mc_summary = {
        "task_count": len(mc_tasks),
        "candidate_count": len(mc_candidates),
        "actual_mc_steps": sum(task["actual_mc_steps"] for task in mc_tasks),
        "status": "completed",
    }
    state.setdefault("relax_mc_batches", {})[bundle] = {
        "model_version": model,
        "config_version": config,
        "status": "completed",
        "formal_recovery_status": "accepted",
        "import_checksum": trial["archive_sha256"],
        "branch_ids": sorted({task["branch_id"] for task in mc_tasks}),
        "result_summary": mc_summary,
        "return_directory": str(Path(trial["record_path"]).parent),
        "recovery_protocol": "verified_external_trial",
    }
    state.setdefault("relax_mc_returned_candidates", {})[bundle] = {
        "model_version": model,
        "hull_version": snapshot["version"],
        "branch_candidates": mc_candidates,
    }
    state["qbc_candidates"] = [
        row
        for row in {c["candidate_id"]: c for c in mc_candidates}.values()
        if row["predicted_Ehull"] is not None
    ]
    state["phase_diagram_input_checksum"] = phase_records_checksum(state["phase_records"])
    if analysis_output:
        state["analysis_output_directory"] = analysis_output
    summary = {
        "model_version": model,
        "epoch": model_epoch(state, model),
        "tasks": len(results),
        "unique_relaxed": report["structure_count"],
        "extrapolation_failures": report["failure_count"],
        "hull_version": snapshot["version"],
        "hull_entries": len(snapshot["entries"]),
        "phase_status": dict(Counter(t["phase_identification_status"] for t in results)),
        "mc": mc_summary,
        "selectable_mc_frames": len(state["qbc_candidates"]),
        "submitted": False,
    }
    state.setdefault("formal_external_epoch_receipts", {})[model] = summary
    return state, manager.data, summary


def replay_trial(
    control,
    runtime_config,
    *,
    team_id,
    revision,
    model_version,
    trial_id,
    refresh_inputs,
    approval,
    apply=False,
):
    if not isinstance(approval, str) or not approval.strip() or type(apply) is not bool:
        raise ValueError("formal epoch requires the user's explicit adoption wording")
    team = CodexTeam(control)
    session = team._load(team_id)
    draft = (session.get("draft") or {}).get("action") or {}
    if (
        draft.get("operation") != "activate_mlip_candidate"
        or (draft.get("parameters") or {}).get("candidate_model_version") != model_version
        or not any(
            event.get("kind") == "human_accept" and event.get("revision") == revision
            for event in session["events"]
        )
        or session["revision"] != revision
        or session.get("human_directed") is not True
        or {row["role"] for row in session.get("advice", [])} != {"exploration", "reliability"}
    ):
        raise ValueError("formal trial requires both bound project reviews")
    trial = read_trials(runtime_config, trial_id=trial_id, include_candidates=True)
    if (
        checksum(trial["archive_path"]) != trial["archive_sha256"]
        or checksum(trial["model"]["local_path"]) != trial["model"]["sha256"]
    ):
        raise ValueError("formal trial source hash changed")
    state_path = Path(control.state_path).resolve()
    root = workspace_root_from_state(state_path)
    runtime = read_json(runtime_config)
    ledger_path = (root / runtime["ledger_path"]).resolve()
    inputs = Path(refresh_inputs).resolve()
    if not inputs.is_relative_to(root) or not ledger_path.is_relative_to(state_path.parent):
        raise ValueError("formal trial inputs and ledger must belong to this project")
    with (
        control.chat_handler.lock,
        FileLock(
            str(state_path.parent / "langgraph_lifecycle.sqlite") + ".lock",
            timeout=10,
        ),
    ):
        state_hash, ledger_hash = checksum(state_path), checksum(ledger_path)
        state, ledger = read_json(state_path), read_json(ledger_path)
        already = (state.get("formal_external_epoch_receipts") or {}).get(model_version)
        if state["active_model_version"] == model_version and already:
            return {**already, "status": "already_adopted"}
        stored = (state.get("candidate_models") or {}).get(model_version) or {}
        intake = stored.get("external_trial_intake") or {}
        if (
            stored.get("old_model_version") != state["active_model_version"]
            or stored.get("status") != "validated_candidate"
            or intake.get("trial_id") != trial_id
            or active_tasks(state)
            or state.get("pending_execution_policies")
        ):
            raise ValueError("formal candidate, active tasks or pending approvals changed")
        if session.get("binding") != team._binding(team._fresh(session)):
            raise ValueError("formal trial review binding changed")
        old_model = state["active_model_version"]
        receipt = intake["refresh_evidence"]
        source = Path(receipt["archive_path"]).resolve()
        if not source.is_relative_to(root):
            raise ValueError("formal artifact does not belong to this project")
        verified = verify_refresh(
            inputs,
            source,
            expected_parent=old_model,
            model_sha=stored["model"]["sha256"],
            threshold=receipt["threshold"],
        )
        if verified != receipt:
            raise ValueError("formal trial refresh evidence changed")
        target = source.parent / "refresh_frames"
        with TemporaryDirectory(dir=local_path(source.parent), prefix=".replay-") as workspace:
            stage = Path(workspace) / "refresh_frames"
            stage.mkdir()
            desired, new_ledger, summary = _prepare_projection(
                state,
                ledger,
                stored,
                trial,
                inputs,
                source,
                stage,
                target if apply else stage,
                approval,
            )
            if not apply:
                return {**summary, "status": "ready_to_adopt"}
            audited = {
                "operation": "adopt_formal_relax_mc_trial",
                "trial_id": trial_id,
                "team_id": team_id,
                "review_revision": revision,
                "approval": approval,
                "from_model": old_model,
                "to_model": model_version,
                "refresh_archive_sha256": receipt["archive_sha256"],
                "mc_archive_sha256": trial["archive_sha256"],
            }
            desired["formal_external_epoch_receipts"][model_version].update(
                team_id=team_id, review_revision=revision, approval=approval
            )
            committed = commit_result_recovery(
                state_path,
                desired,
                {ledger_path: new_ledger},
                expected_hashes={str(state_path): state_hash, str(ledger_path): ledger_hash},
                evidence=audited,
                model_transition={"from": old_model, "to": model_version},
            )
            return {**summary, "status": "adopted", "recovery_revision": committed["revision"]}
