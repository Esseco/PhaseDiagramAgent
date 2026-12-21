"""Verify split external execution without converting a failed controller to success."""
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile

from phase_agent.analysis.feedback.review_recovery import externally_finished, recovery_status
from phase_agent.persistence.result_recovery_commit import commit_result_recovery
from phase_agent.tools.remote.transfer_bundle import validate_bundle, checksum
from phase_agent.tools.state.reconcile_task_results import reconcile_verified_batch


def require(ok, reason):
    if not ok:
        raise ValueError("external_recovery:" + reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def table(z, name):
    return list(csv.DictReader(io.StringIO(z.read(name).decode())))


def collect(state, bundle, batches, z):
    from pymatgen.io.vasp import Poscar

    batch = state["relax_mc_batches"][bundle]
    summary = json.loads(z.read("original/result_summary.json"))
    source = json.loads(z.read("transfer_manifest.json"))["batch_binding"]
    require(source["source_sha256"] == batches[0]["sha256"], "source")
    require(summary["status"] == "failed" and batch["status"] == "prepared"
            and all(summary[k] == batch[k] for k in
                    ("bundle_id", "plan_checksum", "config_version", "model_version"))
            and batch["model_version"] == state["active_model_version"]
            and batch["config_version"] == state["confirmed_config_version"], "plan")
    expected = set(externally_finished(state).get(bundle, []))
    require(expected and len(expected) == batches[0]["count"], "scope")
    results = {}
    for name in z.namelist():
        if not name.startswith("recovered_relax/") or not name.endswith("/task.finished.json"):
            continue
        folder = name.rsplit("/", 1)[0] + "/"
        receipt = json.loads(z.read(name))
        raw = z.read(folder + "result.json")
        r = json.loads(raw)
        key = r["task_id"]
        require(key in expected and key not in results and r["status"] == "completed"
                and digest(raw) == receipt["result_checksum"]
                and all(receipt[f] == r[f] for f in ("task_id", "task_key", "task_checksum",
                        "batch_id", "status", "config_version", "model_version")), "receipt")
        out = r["outputs"]
        raw = z.read(folder + "initial_relaxed.vasp")
        require(digest(raw) == out["structure_checksum"], "relax_structure")
        structure = Poscar.from_str(raw.decode()).structure
        require(structure.composition.as_dict() == out["composition"], "relax_composition")
        out["structure"] = structure.as_dict()
        results[key] = r
    require(set(results) == expected, "missing_relax")
    rows = table(z, "mc/tasks.csv")
    require(len({r["task"] for r in rows}) == len(rows) == batches[1]["count"]
            and summary["task_count"] == len(rows) + len(expected), "mc_scope")
    for row in rows:
        key = row["task"]
        item = json.loads(z.read("mc/" + key + ".json"))
        task, out = item["task"], item["result"]
        require(task["task_id"] == key and key not in results and task["stage"] == "deep_search"
                and str(item["slurm"]) == row["slurm"] and int(row["slurm"]) in batches[1]["jobs"]
                and all(task[k] == batch[k] for k in ("config_version", "model_version"))
                and out["segment_complete"] is True and out["status"] == "completed"
                and out["relaxation_observations_complete"] is True
                and out["actual_mc_steps"] == int(row["steps"])
                and math.isfinite(out["energy"]), "mc_execution")
        raw = z.read("mc/" + key + ".vasp")
        require(digest(raw) == out["structure_checksum"], "mc_structure")
        structure = Poscar.from_str(raw.decode()).structure
        require(structure.composition.as_dict() == out["composition"], "mc_composition")
        out["structure"] = structure.as_dict()
        results[key] = dict(task, status="completed", outputs=out,
                            actual_mc_steps=out["actual_mc_steps"], stop_reason=out["stop_reason"],
                            external_worker_sha256=item["worker_sha256"], external_job=row["slurm"])
    return reconcile_verified_batch(
        state, list(results.values()), external_ids=results.keys() - expected
    )


def _verified_ft(z, checks, batches, manager, *, inherit=False, legacy=False):
    from ase.io import read
    from pymatgen.io.ase import AseAtomsAdaptor
    import numpy as np
    from pymatgen.io.vasp import Poscar
    from phase_agent.science.dft.layered_spin_scope import LAYERED_PHASES
    from phase_agent.science.dft.spin_acceptance import EXTERNAL_FT_SPIN_VERSION, apply_dft_spin_standard
    from phase_agent.science.training.prepare_pt_replay import split_geometry_id

    require(json.loads(checks.read("transfer_manifest.json"))["batch_binding"]["manifest_sha256"]
            == batches[2]["sha256"], "label_binding")
    labels = json.loads(checks.read("dft_checks.json"))
    require(digest(z.read("dft/manifest.csv")) == batches[2]["sha256"]
            and digest(z.read("training/roles.json")) == batches[3]["sha256"], "split_inventory")
    manifest = table(z, "dft/manifest.csv")
    require(len(labels) == len(manifest) == batches[2]["count"]
            and set(labels) == {m["candidate_id"] for m in manifest}, "label_scope")
    by_id = {m["candidate_id"]: m for m in manifest}
    accepted = {}
    for key, row in labels.items():
        require(row["electronic_converged"] is True, "electronic")
        s = Poscar.from_str(row["poscar"]).structure
        out = dict(structure=s.as_dict(), magnetic_moments=dict(
            moments=row["moments"], elements=[site.specie.symbol for site in s]))
        # Single points preserve the input geometry. A hash-bound layered source
        # can require the moment gate, never waive it or assign a final phase.
        source = by_id[key]
        if not legacy and source.get("POSCAR"):
            require(digest(row["poscar"].encode()) == source["POSCAR"], "poscar_binding")
            if source.get("phase") in LAYERED_PHASES:
                out["verified_layered_single_point"] = True
        spin = apply_dft_spin_standard(dict(stage="dft_single_point", status="completed",
                                           outputs=out, checks_passed=True), manager)
        if spin["checks_passed"]:
            accepted[key] = s, spin["outputs"]
        else:
            require(spin["outputs"]["spin_state_check"]["status"] == "rejected", "spin_unknown")
    roles = json.loads(z.read("training/roles.json"))
    ready = json.loads(z.read("training/ready.json"))
    seen, energies, forces = set(), [], []
    train, geometry_roles = [], {}
    for role in ("ft_train", "ft_valid", "ft_test"):
        raw = z.read("training/" + role + ".xyz")
        require(digest(raw) == ready[role], "training_file")
        for atoms in read(io.StringIO(raw.decode()), format="extxyz", index=":"):
            key = atoms.info["candidate_id"]
            require(key in accepted, "ft_unaccepted_label")
            require(key not in seen and roles[key] == role, "split")
            seen.add(key)
            s, magnetic = accepted[key]
            row = labels[key]
            delta = atoms.get_scaled_positions() - s.frac_coords
            energy = atoms.info["REF_energy"]
            f = atoms.arrays["REF_forces"]
            require(f.shape == np.shape(row["forces"]) == (len(s), 3)
                    and np.isfinite(f).all() and np.isfinite(energy)
                    and atoms.get_chemical_symbols() == [site.specie.symbol for site in s]
                    and np.max(abs(atoms.cell.array - s.lattice.matrix)) < 1e-7
                    and np.max(abs(delta - np.rint(delta))) < 1e-7
                    and abs(energy - row["energy"]) < 1e-5
                    and np.max(abs(f - row["forces"])) < 1e-6, "label_mismatch")
            geometries = {split_geometry_id(atoms)}
            if not legacy:
                geometries.add(split_geometry_id(AseAtomsAdaptor.get_atoms(s)))
            for geometry in geometries:
                require(geometry_roles.setdefault(geometry, role) == role, "ft_holdout_overlap")
            if inherit and role == "ft_train":
                identity = f"external:{batches[2]['sha256']}:{key}"
                record = dict(
                    data_id=identity, task_id=identity, structure_id=identity, candidate_id=key,
                    stage="dft_single_point", status="completed", converged=True,
                    training_ready=True, checks_passed=True, dft_data_role="external_ft_train",
                    structure=s.as_dict(), energy=row["energy"], energy_unit="eV",
                    forces=row["forces"], forces_unit="eV/angstrom",
                    spin_state_check=magnetic["spin_state_check"],
                    magnetic_check=magnetic["magnetic_check"],
                    magnetic_moments=magnetic["magnetic_moments"],
                )
                if row.get("stress_unit") == "eV/angstrom^3" and row.get("stress_convention") == "ASE_tension_positive":
                    stress = np.asarray(row["stress"], dtype=float)
                    require(stress.shape in {(3, 3), (6,), (9,)} and np.isfinite(stress).all()
                            and np.allclose(stress.ravel(), np.asarray(atoms.info["REF_stress"]).ravel(),
                                            rtol=0, atol=1e-6), "stress_mismatch")
                    record.update(stress=stress.tolist(), stress_unit=row["stress_unit"],
                                  stress_convention=row["stress_convention"])
                if not legacy:
                    record.update(external_ft_spin_version=EXTERNAL_FT_SPIN_VERSION,
                                  external_ft_geometry_ids=sorted(geometries))
                train.append(record)
            if role == "ft_test":
                energies.append(energy / len(s))
                forces.extend(f.flatten())
    require(seen == set(accepted) == {k for k,v in roles.items() if v.startswith("ft_")}, "ft")
    held_out = {key for key, role in geometry_roles.items() if role != "ft_train"}
    dft = {
        "accepted": sorted(seen), "rejected": sorted(set(labels) - seen),
        "scope": "training_only", "roles_sha256": batches[3]["sha256"],
    }
    return ready, dft, energies, forces, train, held_out


def heldout(z, checks, batches, foundation, manager=None):
    import numpy as np
    from phase_agent.runtime.codex.external_committee import _verified_remote_file

    ready, dft, energies, forces, _, _ = _verified_ft(z, checks, batches, manager)
    evidence = json.loads(z.read("training/evidence.json"))
    require(evidence["foundation"] == foundation, "foundation")
    models = [_verified_remote_file(m) for m in evidence["models"]]
    require(len(models) == len({m["sha256"] for m in models}) == batches[3]["count"]
            and {m["sha256"] for m in models} == set(batches[3]["models"].values()), "models")
    parity = json.loads(z.read("training/" + Path(models[0]["path"]).stem + "/parity.json"))
    metrics = {}
    for name, ref, pairs in zip(("energy_per_atom", "forces"), (energies, forces), parity, strict=True):
        a = np.asarray(pairs)
        require(len(ref) and a.shape == (len(ref), 2) and np.isfinite(a).all()
                and np.max(abs(a[:, 0] - ref)) < 1e-6, "parity_" + name)
        errors = (a[:, 1] - a[:, 0])
        metrics[name] = dict(mae=float(np.mean(abs(errors))), rmse=float(np.mean(errors**2)**.5))
    return models, metrics, len(energies), len(forces), ready, dft


def refresh(z, batch, model):
    manifest = {m["id"]: m for m in table(z, "refresh/manifest.csv")}
    rows = json.loads(z.read("refresh/results.json"))
    require(len(rows) == len(manifest) == batch["count"]
            and {r["id"] for r in rows} == set(manifest), "refresh_scope")
    rejected = []
    parent = {m["id"]: m for m in table(z, "parent/merged.csv")}
    for r in rows:
        k = r["id"]
        a = parent[k]
        src = ("recovered_relax/" + a["task"] + "/initial_relaxed.vasp"
               if a["source"] == "Relax" else "parent/" + k + ".vasp")
        require(all(r[f] == v for f, v in manifest[k].items())
                and r["model_sha256"] == model["sha256"] and r["head"] == "target_head"
                and r["structure_sha256"] == a["sha"] == digest(z.read(src)), "refresh_binding")
        if r["status"] == "unconverged":
            rejected.append(k)
            continue
        require(math.isfinite(r["energy_eV"]), "energy")
        if r["status"] == "single":
            require(r["final_sha"] == a["sha"] and r["delta"] is None, "single")
        else:
            require(r["status"] == "converged" and 0 <= r["final_fmax"] <= 0.1
                    and math.isfinite(r["delta"])
                    and digest(z.read("refresh/" + k + ".vasp")) == r["final_sha"], "refresh")
    require(set(rejected) == set(batch["excluded"])
            and len(rows) - len(rejected) == batch["accepted"], "exclusions")
    return dict(usable=batch["accepted"], excluded=rejected, formal_refresh=False)


def _inherit_ft_train(path, state, state_hash, batches, prior, archive, checks, manager, *, apply):
    """Bind checked labels without converting them into new DFT or hull evidence."""
    from phase_agent.science.dft.spin_acceptance import EXTERNAL_FT_SPIN_VERSION
    from phase_agent.science.training.cumulative_training_records import (
        HOLDOUT_GEOMETRY_VERSION, reserved_holdouts, reserved_record,
    )

    bundle_id = batches[0]["bundle_id"]
    archive_sha256, checks_sha256 = prior["archive_sha256"], prior["checks_sha256"]
    batch = state["relax_mc_batches"][bundle_id]
    previous_import = prior.get("training_import")
    legacy = previous_import is not None and not (
        "external_ft_spin_version" in previous_import or "holdout_geometry_version" in previous_import
    )

    def checked_import(z, c, *, legacy=False):
        ready, dft, _, _, train, held_out = _verified_ft(z, c, batches, manager, inherit=True, legacy=legacy)
        require(train and ready == prior["split_sha256"] and dft == prior["dft"], "training_receipt")
        for row in train:
            row.update(model_version=batch["model_version"], external_bundle_id=bundle_id,
                       source_sha256=checks_sha256)
        result = dict(operation="inherit_external_ft_train", bundle_id=bundle_id,
                      archive_sha256=archive_sha256, checks_sha256=checks_sha256,
                      data_ids=sorted(row["data_id"] for row in train),
                      holdout_geometry_ids=sorted(held_out), submitted=False)
        if not legacy:
            result.update(external_ft_spin_version=EXTERNAL_FT_SPIN_VERSION,
                          holdout_geometry_version=HOLDOUT_GEOMETRY_VERSION)
        return result, train, held_out

    with ZipFile(archive) as z, ZipFile(checks) as c:
        result, train, held_out = checked_import(z, c)
        expected, expected_rows = result, train
        if legacy:
            # Reproduce the old evidence only for exact comparison with the stored
            # receipt and records. The current verification above controls acceptance.
            expected, expected_rows, _ = checked_import(z, c, legacy=True)

    selected = set(result["data_ids"])
    ledger = state.get("dft_training_records", [])
    existing = [row for row in ledger if row.get("data_id") in selected]
    if previous_import is not None:
        # Pymatgen's lattice pbc tuple is stored as a JSON array in the ledger.
        by_id = {row["data_id"]: row for row in existing}
        require(previous_import == expected and len(existing) == len(expected_rows)
                and all(by_id.get(row["data_id"]) == json.loads(json.dumps(row)) for row in expected_rows),
                "training_import_changed")
        if not legacy:
            return result

    # A later budget or generation edit can advance the config version. Only
    # revalidate previously bound rows across that change, with the current
    # manager and both the exact old evidence and current checks above.
    same_config = batch["config_version"] == state["confirmed_config_version"]
    require(not state.get("pending_execution_policies") and not state.get("pending_tasks")
            and (same_config or (legacy and manager is not None)), "training_scope")
    require((legacy or not existing)
            and not any(row.get("data_id") in selected for row in state.get("new_dft_records", [])),
            "training_id_conflict")

    previous = reserved_holdouts(state, allow_legacy=legacy)
    require(not any(reserved_record(row, previous) for row in train)
            and not any(reserved_record(row, (set(), held_out))
                        for row in ledger if row.get("data_id") not in selected
                        and row.get("dft_data_role") == "external_ft_train"), "ft_holdout_overlap")
    if not apply:
        return dict(result, preview_only=True)
    require(checksum(Path(archive)) == archive_sha256 and checksum(Path(checks)) == checks_sha256,
            "changed")
    if legacy:
        prior["legacy_training_import"] = previous_import
        prior["legacy_ft_spin_evidence"] = {
            row["data_id"]: {key: row[key] for key in ("spin_state_check", "magnetic_check", "magnetic_moments")}
            for row in existing
        }
        replacements = {row["data_id"]: row for row in train}
        state["dft_training_records"] = [replacements.get(row.get("data_id"), row) for row in ledger]
    else:
        state.setdefault("dft_training_records", []).extend(train)
    prior["training_import"] = result
    commit_result_recovery(path, state, {}, expected_hashes={str(path): state_hash}, evidence=result)
    return result


def review(control, bundle_id, archive, checks, archive_sha256, checks_sha256, *,
           accept_external=False, project_initial_search=False, approved_initial_threshold=None,
           returned_forces=None, inherit_ft_train=False):
    from copy import deepcopy
    from phase_agent.tools.local.training_cv_review import register_cv_candidate

    path = Path(control.state_path).resolve()
    raw = path.read_bytes()
    state = json.loads(raw)
    handler = getattr(control, "chat_handler", None)
    manager = (getattr(handler, "workflow_kwargs", None) or {}).get("manager")
    batches = recovery_status(state["analysis_output_directory"])["batches"]
    require(len(batches) == 5 and batches[0]["bundle_id"] == bundle_id, "batch")
    require(type(accept_external) is bool and type(project_initial_search) is bool, "mode")
    for file, sha in [(archive, archive_sha256), (checks, checks_sha256)]:
        require(checksum(Path(file)) == sha, "hash")
        validate_bundle(file, extra_result_suffixes=(".csv", ".xyz"))
    prior = state["relax_mc_batches"][bundle_id].get("external_execution")
    require(type(inherit_ft_train) is bool, "mode")
    if inherit_ft_train:
        require(prior and returned_forces is None and not project_initial_search
                and approved_initial_threshold is None
                and prior["archive_sha256"] == archive_sha256 and prior["checks_sha256"] == checks_sha256,
                "training_parent")
        return _inherit_ft_train(path, state, digest(raw), batches, prior, archive, checks, manager, apply=accept_external)
    if returned_forces is not None:
        from phase_agent.runtime.codex.external_refresh import import_refresh

        require(prior and not project_initial_search and approved_initial_threshold is None
                and prior["archive_sha256"] == archive_sha256
                and prior["checks_sha256"] == checks_sha256, "refresh_parent")
        return import_refresh(path, state, digest(raw), prior, apply=accept_external, **returned_forces)
    if prior:
        require(prior["archive_sha256"] == archive_sha256 and prior["checks_sha256"] == checks_sha256,
                "already_registered")
        if approved_initial_threshold is not None:
            return reassess_search(state, prior, path, raw, approved_initial_threshold, accept_external)
        if not project_initial_search or prior.get("initial_search"):
            return prior
        require(not state.get("pending_execution_policies") and not state["pending_tasks"],
                "pending_work")
        with ZipFile(archive) as z:
            projection = project_search(state, bundle_id, z)
        if not accept_external:
            return dict(preview_only=True, initial_search=projection)
        prior["initial_search"] = projection
        require(checksum(Path(archive)) == archive_sha256, "changed")
        commit_result_recovery(path, state, {}, expected_hashes={str(path): digest(raw)},
                               evidence=dict(operation="external_initial_search",
                                             archive_sha256=archive_sha256, **projection))
        return projection
    require(not project_initial_search, "execution_required")
    with ZipFile(archive) as z, ZipFile(checks) as c:
        for batch, name in ((batches[1], "mc/tasks.csv"), (batches[4], "refresh/manifest.csv")):
            require(digest(z.read(name)) == batch["sha256"], "inventory")
        updated = collect(state, bundle_id, batches, z)
        models, metrics, count, components, ready, dft = heldout(
            z, c, batches, state["active_model"]["model_sha256"], manager)
        preview = refresh(z, batches[4], models[0])
    members = []
    for i, m in enumerate(models):
        members.append(dict(model_path=m["path"], model_sha256=m["sha256"], sha256=m["sha256"],
                            model_id=Path(m["path"]).stem, mace_head="target_head",
                            mace_default_dtype="float32", is_main_model=i == 0))
    main = members[0]
    snapshot = deepcopy(state["active_model"])
    snapshot.update(main, training_provenance_complete=False, name=main["model_id"], model_name=main["model_id"],
                    model_paths=[m["model_path"] for m in members])
    snapshot["relax_parameters"]["mace_default_dtype"] = "float32"
    snapshot["mc_parameters"]["save_relax_traj"] = True
    snapshot["collapse_monitor"]["hull_refresh_threshold"] = batches[4]["warning_threshold"]
    fingerprint = digest(json.dumps(ready, sort_keys=True).encode())
    report = dict(structures=0, returned_structures=count, force_components=components,
                  old={}, new=metrics, all_test=metrics, limitations=[
                      "External split, exploration only. No independent convergence evidence.",
                      "Only the main member was evaluated. No matched baseline."])
    result = dict(test_metrics=dict(force_components=components), models=members,
                  fingerprint=fingerprint)
    key = main["model_id"]
    version = "remote-" + key + "-" + fingerprint[:12]
    require(version not in state.get("candidate_models", {}) and not updated["pending_tasks"],
            "candidate_conflict")
    for field in ("version", "model_path", "dataset_version", "members"):
        snapshot.pop(field, None)
    job = dict(original_model_version=state["active_model_version"],
               report=dict(training_round=fingerprint, training_snapshot=snapshot))
    require(register_cv_candidate(updated, key, job, result, report), "registration")
    updated["candidate_models"][version]["external_source"] = dict(
        bundle_id=bundle_id, archive_sha256=archive_sha256, checks_sha256=checks_sha256
    )
    evidence = dict(operation="external_exploration_receipts", bundle_id=bundle_id,
                    archive=str(Path(archive).resolve()), checks=str(Path(checks).resolve()),
                    archive_sha256=archive_sha256, checks_sha256=checks_sha256,
                    controller_status="failed", candidate=version, refresh=preview,
                    test=report, split_sha256=ready, dft=dft, submitted=False, activated=False)
    batch = updated["relax_mc_batches"][bundle_id]
    batch.update(status="failed", external_execution=evidence)
    if not accept_external:
        return dict(evidence, preview_only=True)
    require(checksum(Path(archive)) == archive_sha256 and checksum(Path(checks)) == checks_sha256,
            "changed")
    commit = commit_result_recovery(path, updated, {}, expected_hashes={str(path): digest(raw)},
                                    evidence=evidence)
    return dict(evidence, commit=commit)


def parent_task_id(row):
    require(row["source"] in {"Relax", "MC"}, "parent_source")
    if row["source"] == "MC":
        return row["task"]
    _, _, task_id = row["task"].partition("-")
    require(task_id, "parent_task")
    return task_id


def project_search(state, bundle_id, z):
    """Recover the prior exploration hull from the scope bound by the refresh manifest."""
    from pymatgen.io.vasp import Poscar
    from phase_agent.analysis.convergence.mlip_relaxation import reconcile_relaxation_quality
    from phase_agent.persistence.ledger.collect_calculation_results import phase_record_from_frame
    from phase_agent.science.structures.identify_layered_phase_fast import identify_layered_phase_fast

    model = state["active_model_version"]
    batch = state["relax_mc_batches"][bundle_id]
    require(not state["phase_records"] and not state["phase_diagrams"].get("mlip")
            and model == batch["model_version"]
            and state["confirmed_config_version"] == batch["config_version"], "projection_state")
    mc_ids = {row["task"] for row in table(z, "mc/tasks.csv")}
    tasks = {
        t["task_id"]: t for t in state["tasks"]
        if (t.get("stage") == "relax_and_feature" and t.get("relax_mc_bundle_id") == bundle_id)
        or (t.get("stage") == "deep_search" and t["task_id"] in mc_ids)
    }
    require(tasks.keys() <= set(state.get("processed_task_ids") or []) and mc_ids <= tasks.keys(),
            "unsettled_parent_tasks")
    manifest = table(z, "refresh/manifest.csv")
    scope = {r["id"] for r in manifest}
    require(len(scope) == len(manifest), "duplicate_refresh_scope")
    root = Path(state["analysis_output_directory"])
    request = json.loads((root.parent / ".phase/analysis/external_recovery.json").read_bytes())["request"]
    source = request["steps"][0]["files"]["phase_diagram.csv"]
    csv_path = (root / source).resolve()
    require(csv_path.is_relative_to(root.resolve()) and checksum(csv_path) == request["checksums"][source],
            "parent_table_hash")
    with csv_path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    original = {r["record_id"]: r for r in rows}
    require(scope == set(original) and len(original) == len(rows), "source_scope")
    reviewed = set()
    seen = set()
    mobile, = state["confirmed_config"]["system"]["species"]["mobile"]
    allowed = state["confirmed_config"]["system"]["boundary"]["P"]
    from fractions import Fraction
    from phase_agent.science.structures.boundary_utils import allowed_phases_at_x
    for a in table(z, "parent/merged.csv"):
        key = a["id"]
        if key not in scope:
            continue
        require(key not in seen, "duplicate_parent")
        seen.add(key)
        task_id = parent_task_id(a)
        relax = a["source"] == "Relax"
        t = tasks.get(task_id)
        require(t and t["status"] == "completed" and t["model_version"] == model
                and t["config_version"] == batch["config_version"]
                and t["stage"] == ("relax_and_feature" if relax else "deep_search"), "parent_task")
        reviewed.add(task_id)
        out = t["outputs"]
        if relax:
            require(a["sha"] == out["structure_checksum"]
                    and abs(float(a["energy"]) - out["energy"]) < 1e-6, "parent_relax")
        else:
            observations = [o for o in out["relaxation_observations"] if o["structure_checksum"] == a["sha"]]
            require(observations and all(
                o.get("energy") is None or (
                    o.get("energy_unit", "eV") == "eV" and abs(float(a["energy"]) - o["energy"]) < 1e-6
                ) for o in observations
            ), "parent_mc")
        src = ("recovered_relax/" + a["task"] + "/initial_relaxed.vasp"
               if relax else "parent/" + key + ".vasp")
        raw = z.read(src)
        require(digest(raw) == a["sha"], "parent_hash")
        s = Poscar.from_str(raw.decode()).structure
        comp = s.composition.as_dict()
        require(comp == json.loads(a["composition"]) and math.isfinite(float(a["energy"])), "parent")
        require(abs(float(original[key]["energy_per_O2"]) * comp["O"] / 2 - float(a["energy"])) < 1e-7
                and original[key]["phase"] == a["phase"], "parent_energy")
        x = Fraction(2 * int(comp.get(mobile, 0)), int(comp["O"]))
        phase = identify_layered_phase_fast(s)["phase"] if x else a["phase"]
        if phase not in allowed_phases_at_x(allowed, x):
            require(original[key]["is_stable"] == "False", "stable_phase_outside_scope")
            continue
        require(x or phase != "O3", "excluded_endpoint")
        frame = dict(
            structure=s.as_dict(), composition=comp, energy=float(a["energy"]), energy_unit="eV",
            actual_phase=phase, phase_identification=dict(
                phase=phase, status="identified", structure_sha256=a["sha"],
                method="layered_fast" if x else "user_scoped_endpoint_source",
            ),
        )
        record = phase_record_from_frame(t, key, key, frame)
        record.update(branch_id=t["branch_id"], source_structure_id=t.get("structure_id"),
                      external_quality=a["check"], exploration_only=True)
        state["phase_records"].append(record)
    processed = state.setdefault("feedback_processed_task_ids", [])
    require(scope == seen and not reviewed.intersection(processed), "scope")
    processed.extend(sorted(reviewed))
    reconcile_relaxation_quality(
        {"tasks": [tasks[tid] for tid in reviewed], "phase_records": state["phase_records"]},
        _owned=True,
    )
    snapshot = _search_diagram(state, model)
    return dict(entries=len(snapshot["entries"]), version=snapshot["version"],
                screened=len(seen), model=model, reviewed_task_ids=sorted(reviewed))


def _search_diagram(state, model):
    from phase_agent.runtime.codex.formal_trial_replay import _diagram

    directory = state.pop("analysis_output_directory")
    try:
        return _diagram(state, model)
    finally:
        state["analysis_output_directory"] = directory


def reassess_search(state, prior, path, raw, threshold, commit):
    from phase_agent.tools.relax_mc_batch.threshold_transition import reassess_monitor_events

    search = prior["initial_search"]
    require(type(threshold) in (int, float) and search["model"] == state["active_model_version"]
            and search["version"] == state["phase_diagrams"]["mlip"]["version"]
            and not state["pending_tasks"] and not state.get("pending_execution_policies"),
            "search_binding")
    from phase_agent.analysis.convergence.mlip_relaxation import (
        EXTRAPOLATION_EXCLUDED, reconcile_relaxation_quality,
    )
    processed = set(state.get("feedback_processed_task_ids") or [])
    reviewed = set(search.get("reviewed_task_ids", processed))
    tasks = [t for t in state["tasks"] if not reviewed or t.get("task_id") in reviewed]
    if "reviewed_task_ids" in search:
        require(reviewed and reviewed <= processed and len(tasks) == len(reviewed)
                and {t["task_id"] for t in tasks} == reviewed
                and all(t["model_version"] == search["model"] and t["status"] == "completed"
                        for t in tasks), "search_task_scope")
    require({t["outputs"]["feature_difference_threshold"] for t in tasks
             if t.get("stage") == "deep_search"} == {threshold}, "mc_threshold")
    if search.get("review_threshold") == threshold:
        return search
    changed = 0
    restored = set()
    for task in tasks:
        if task.get("stage") != "relax_and_feature":
            continue
        out = task["outputs"]
        monitor = out["extrapolation_monitor"]
        obs = out["relaxation_observation"]
        require(task["model_version"] == search["model"] and out["optimizer_converged"] is True
                and obs["monitor_complete"] is True
                and obs["extrapolation_failure"] is monitor["extrapolation_failure"], "monitor")
        if monitor.get("policy") == "initial_relax_warning" and not monitor["extrapolation_failure"]:
            continue
        review = reassess_monitor_events(monitor, monitor["feature_difference_threshold"], threshold)
        task["external_threshold_review"] = dict(review, original_monitor=monitor,
                                                 original_observation=obs)
        events = review["effective_failure_events"]
        if not events and task.get("result_disposition") == "excluded_extrapolation_failure":
            require(task.get("relaxation_quality") == {"reason": "extrapolation_failure",
                    "status": "rejected"} and not task.get("quality_rejection_reasons")
                    and task.get("converged") is True, "additional_rejection")
            task["external_threshold_review"]["original_quality"] = {
                key: task.pop(key) for key in ("result_disposition", "relaxation_quality",
                                               "checks_passed")}
            task["checks_passed"] = True
            restored.add(task.get("task_id"))
        out["extrapolation_monitor"] = dict(monitor, failures=events, failure_count=len(events),
                                             extrapolation_failure=bool(events),
                                             feature_difference_threshold=threshold)
        out["relaxation_observation"] = dict(obs, extrapolation_failure=bool(events))
        changed += int(review["original_failure"] != bool(events))
    records = state.get("phase_records") or []
    for record in records:
        if (record.get("exploration_only") and record.get("source_task_id") in restored
                and record["status"] == EXTRAPOLATION_EXCLUDED):
            record.update(status="completed", checks_passed=True)
            record.pop("relaxation_quality", None)
    reconcile_relaxation_quality({"tasks": tasks, "phase_records": records}, _owned=True)
    diagram = _search_diagram(state, search["model"])
    search.update(previous_version=search["version"], version=diagram["version"],
                  entries=len(diagram["entries"]), review_threshold=threshold, changed=changed)
    if commit:
        commit_result_recovery(path, state, {}, expected_hashes={str(path): digest(raw)},
                               evidence=dict(operation="external_search_monitor_review", **search))
    return search


