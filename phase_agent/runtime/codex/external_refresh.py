"""Join verified external refresh results to a separately returned single-point bundle."""
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from phase_agent.configuration.session.resolve_workspace_paths import workspace_root_from_state
from phase_agent.analysis.feedback.model_refresh_plan import build_model_refresh_plan
from phase_agent.persistence.ledger.phase_data_manager import PhaseDataManager
from phase_agent.persistence.result_recovery_commit import commit_result_recovery
from phase_agent.runtime.codex.external_execution import digest, parent_task_id, require, table
from phase_agent.runtime.codex.formal_trial_replay import _collect, _diagram, _phase_fields
from phase_agent.tools.remote.transfer_bundle import checksum, validate_bundle
from phase_agent.tools.workflows.model_refresh_gate import advance_refresh


def force_evidence(row, sample, model, ehull):
    vectors = sample["forces"]
    require(sample["input_sha256"] == row["structure_sha256"]
            and sample["forces_unit"] == "eV/angstrom"
            and len(vectors) == row["atom_count"] > 0
            and all(len(v) == 3 and all(type(x) in (int, float) and math.isfinite(x)
                                        for x in v) for v in vectors), "force_binding")
    measured = max(math.sqrt(sum(x*x for x in v)) for v in vectors)
    threshold = 0.1 if ehull <= 0.010 else 0.2
    # ASE may return FP32 forces. Replay the producer's norm at its native precision.
    import numpy as np
    native = np.asarray(vectors, dtype=np.float32)
    matches_fp32 = (np.array_equal(native, vectors)
                    and float(np.linalg.norm(native, axis=1).max()) == sample["fmax"])
    require((math.isclose(measured, sample["fmax"], rel_tol=1e-12) or matches_fp32)
            and (sample["fmax"] > threshold) == (measured > threshold)
            and abs(measured - row["initial_fmax"]) <= 1e-4
            and abs(sample["energy"] - row["initial_energy_eV"]) <= 1e-5 * len(vectors)
            and (measured > threshold) == (row["status"] == "converged"), "force_replay")
    return dict(force_max_ev_per_angstrom=measured, input_structure_sha256=sample["input_sha256"],
                threshold_ev_per_angstrom=threshold, relaxed=measured > threshold,
                initial_prediction=dict(single_point_completed=True, energy=sample["energy"],
                    forces=vectors, forces_unit=sample["forces_unit"], mlip_version=model,
                    structure_checksum=sample["input_sha256"]))


def _frames(state, manager, source, stage, target):
    from pymatgen.io.vasp import Poscar

    current = state["model_refresh"]
    old = current["old_diagram"]
    rows = table(source, "parent/merged.csv")
    originals = {a["id"]: a for a in rows}
    require(len(originals) == len(rows), "duplicate_parent")
    scope = {e["structure_id"] for e in old["entries"]}
    parents = [r for r in state["phase_records"] if r.get("source_version") == current["old_model_version"]
               and r["structure_id"] in scope]
    records = {r["structure_id"]: r for r in parents}
    require(len(scope) == len(old["entries"]) == len(parents) and records.keys() == scope <= originals.keys(),
            "parent_scope")
    inputs = []
    for entry in old["entries"]:
        key = entry["structure_id"]
        row = originals[key]
        record = records[key]
        branch = record["branch_id"]
        task_id = parent_task_id(row)
        require(record.get("source_task_id", task_id) == task_id
                and entry.get("branch_id", branch) == branch
                and entry["source_version"] == current["old_model_version"], "parent_identity")
        member = ("recovered_relax/" + row["task"] + "/initial_relaxed.vasp"
                  if row["source"] == "Relax" else "parent/" + key + ".vasp")
        payload = source.read(member)
        structure = Poscar.from_str(payload.decode()).structure
        require(digest(payload) == row["sha"] and json.loads(json.dumps(structure.as_dict())) == entry["structure"]
                and record["structure"] == entry["structure"], "parent_geometry")
        name = row["sha"] + ".vasp"
        (stage / name).write_bytes(payload)
        sid = manager.add_structure(branch_id=branch, arrangement={"external_geometry_sha256": row["sha"]},
                source_path=target / name, composition=entry["composition"],
                metadata={"origin": "external_refresh", "external_id": key, "source_task_id": task_id,
                          "source_structure_id": record.get("source_structure_id", key)})
        inputs.append(dict(structure_id=sid, external_id=key, branch_id=branch,
                           structure_sha256=row["sha"], structure_path=str(target / name),
                           atom_count=len(structure), ehull=entry["ehull"], phase=entry["phase"],
                           source_version=entry["source_version"]))
    plan = build_model_refresh_plan(inputs, old_version=current["old_model_version"],
                                   new_version=current["new_model_version"])
    require(len(inputs) == plan["total_unique"] > 0, "duplicate_parent")
    return plan


def _results(state, plan, source, frames, stage, target, exclusions):
    from pymatgen.io.vasp import Poscar
    from phase_agent.science.structures.identify_layered_phase_fast import identify_layered_phase_fast
    from phase_agent.analysis.convergence.mlip_relaxation import DISCARDED

    model = state["active_model_version"]
    results = json.loads(source.read("refresh/results.json"))
    rows = {r["id"]: r for r in results}
    require(len(rows) == len(results), "duplicate_refresh_result")
    scope = plan["checksum"]
    seen, discarded, tasks = set(), set(), []
    for item in plan["candidates"]:
        key = item["external_id"]
        row = rows[key]
        h = item["structure_sha256"]
        require(row["model_sha256"] == state["active_model"]["model_sha256"]
                and row["head"] == state["active_model"]["mace_head"]
                and h == row["structure_sha256"] and row["atom_count"] == item["atom_count"]
                and item["operation"] == row["operation"], "refresh_identity")
        tid = "refresh-" + scope[:12] + "-" + h[:16]
        task = dict(task_id=tid, task_key=tid, structure_id=item["structure_id"],
                    input_structure_sha256=h, branch_id=item["branch_id"], stage="relax_and_feature",
                    model_version=model, config_version=state["confirmed_config_version"],
                    model_refresh_id=scope, status="completed", external_id=key,
                    parameters=dict(model_refresh_operation=item["operation"],
                                    mace_head=row["head"], mace_default_dtype="float32"))
        tasks.append(task)
        if row["status"] == "unconverged":
            discarded.add(key)
            task.update(status="failed", converged=False, checks_passed=False,
                        result_disposition=DISCARDED, phase_identification_status="unknown",
                        failure_reason="external_optimizer_not_converged", outputs={})
            continue
        relaxed = row["status"] == "converged"
        output = dict(energy=row["energy_eV"], energy_unit="eV", composition=row["composition"],
                      energy_per_atom=row["energy_eV"] / row["atom_count"], mlip_name="MACE",
                      mlip_version=model, atom_count=row["atom_count"], mace_head=row["head"],
                      structure_checksum=row["final_sha"], single_point_completed=not relaxed)
        if item["operation"] == "predict":
            seen.add(key)
            output["refresh_force_followup"] = force_evidence(row, frames[key], model, item["ehull"])
        if relaxed:
            raw = source.read("refresh/" + key + ".vasp")
            require(digest(raw) == row["final_sha"] and 0 <= row["final_fmax"] <= 0.1
                    and 0 <= row["delta"] <= plan["threshold"], "relax_evidence")
            (stage / (row["final_sha"] + ".vasp")).write_bytes(raw)
            output.update(optimizer_converged=True, force_max_ev_per_angstrom=row["final_fmax"],
                          external_final_feature_difference=row["delta"])
        else:
            require(row["status"] == "single" and row["final_sha"] == h and key in seen, "single")
            output.update(forces=frames[key]["forces"], forces_unit="eV/angstrom")
        name = row["final_sha"] + ".vasp"
        final = Poscar.from_str((stage / name).read_text(encoding="utf8")).structure
        require(final.composition.as_dict() == row["composition"], "composition")
        output["structure_path"] = str(target / name)
        phase = identify_layered_phase_fast(final)["phase"] if final.composition["Na"] else item["phase"]
        status = _phase_fields(output, "unknown" if "X" in phase else phase, scope)
        if not final.composition["Na"]:
            require(phase == "O1", "endpoint")
            output["phase_identification"]["origin"] = "user_scoped_endpoint_source"
        task.update(outputs=output, phase_identification_status=status, converged=relaxed,
                    checks_passed=status != "unknown", result_path=str(target / name))
        if status == "unknown":
            task.update(result_disposition="discarded_unknown_phase",
                        phase_evidence_recovery=dict(decision="discard_unknown",
                                                     basis="unresolved_final_geometry"))
    require(seen == set(frames) and discarded == set(exclusions), "force_scope")
    return tasks


def import_refresh(path, state, state_hash, prior, *, scope_path, force_archive,
                   force_sha256, job_id, apply=False):
    refresh = state["model_refresh"]
    receipt = refresh.get("external_receipt")
    if receipt:
        require(receipt["force_sha256"] == force_sha256 and receipt["job"] == job_id,
                "refresh_already_registered")
        return receipt
    require(refresh["status"] == "approval_required" and not state.get("pending_tasks")
            and not state.get("pending_execution_policies") and not refresh.get("task_ids")
            and prior["candidate"] == state["active_model_version"] == refresh["new_model_version"]
            and refresh["old_diagram"]["model_version"] == refresh["old_model_version"]
            and state["active_model"]["mace_default_dtype"] == "float32", "active_epoch")
    source = Path(prior["archive"])
    require(checksum(source) == prior["archive_sha256"] and checksum(Path(force_archive)) == force_sha256,
            "archive_hash")
    validate_bundle(force_archive)
    raw = Path(scope_path).read_bytes()
    scope = json.loads(raw)
    with ZipFile(force_archive) as z:
        data = json.loads(z.read("forces.json"))
        binding = json.loads(z.read("transfer_manifest.json"))["batch_binding"]
    require(data["job"] == job_id and scope["archive_sha256"] == prior["archive_sha256"]
            and digest(raw) == data["scope_sha256"] == binding["scope_sha256"]
            and scope["model_sha256"] == data["model_sha256"] == state["active_model"]["model_sha256"]
            and set(data["frames"]) == set(scope["frames"])
            and all(scope["frames"][k]["sha"] == v["input_sha256"] for k,v in data["frames"].items()),
            "scope_binding")
    ledger = path.parent / "ledger.json"
    saved = ledger.read_bytes()
    payload = json.loads(saved)
    manager = PhaseDataManager(payload["boundary"], payload.get("system_config"))
    manager.data = payload
    root = workspace_root_from_state(path)
    from phase_agent.evidence.model_epoch import model_epoch
    epoch = model_epoch(state, state["active_model_version"])
    require(epoch is not None, "model_epoch")
    target = root / "runs" / epoch / "evidence" / ("refresh-" + force_sha256[:12])
    require(target.resolve().is_relative_to(root) and not target.is_symlink(), "target_conflict")
    with TemporaryDirectory(dir=root) as tmp, ZipFile(source) as archive:
        stage = Path(tmp) / "frames"
        stage.mkdir()
        location = target if apply else stage
        plan = _frames(state, manager, archive, stage, location)
        plan.update(checksum=force_sha256, model=state["active_model"],
                    threshold=state["active_model"]["collapse_monitor"]["hull_refresh_threshold"])
        tasks = _results(state, plan, archive, data["frames"], stage, location,
                         prior["refresh"]["excluded"])
        if apply:
            if target.exists():
                require(all(checksum(f) == checksum(target / f.name) for f in stage.iterdir()),
                        "frame_conflict")
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                stage.rename(target)
        refresh.update(status="waiting_results", plan=plan, wave=0,
                       task_ids=[t["task_id"] for t in tasks])
        directory = state.pop("analysis_output_directory")
        try:
            _collect(state, tasks, manager)
            diagram = _diagram(state, state["active_model_version"])
            state, blocked = advance_refresh(state, _owned=True, manager=manager)
            require(not blocked and state["model_refresh"]["status"] == "completed",
                    "refresh_gate:" + str(blocked))
        finally:
            state["analysis_output_directory"] = directory
        result = dict(job=job_id, force_sha256=force_sha256, scope_sha256=digest(raw),
                      version=diagram["version"], entries=len(diagram["entries"]),
                      coverage=diagram["refresh_coverage"], submitted=False,
                      discarded=state["model_refresh"].get("discarded_task_ids", []),
                      outside=state["model_refresh"].get("outside_boundary_count", 0))
        if not apply:
            return dict(result, preview_only=True)
        require(checksum(source) == prior["archive_sha256"] and
                checksum(Path(force_archive)) == force_sha256, "source_changed")
        state["model_refresh"]["external_receipt"] = result
        state["model_refresh"]["refresh_hull_version"] = result["version"]
        commit_result_recovery(path, state, {ledger: manager.data},
                               expected_hashes={str(path): state_hash, str(ledger): digest(saved)},
                               evidence=dict(operation="external_refresh", **result))
        return result

