"""Review a pinned, externally calculated single-point batch without replaying jobs."""

from hashlib import sha256
import json
from pathlib import Path
import re

from filelock import FileLock
import numpy as np
from pymatgen.core import Structure

from phase_agent.analysis.convergence.independent_evidence import (
    geometry_key,
    ground_state_validation,
)
from phase_agent.analysis.feedback.dft_comparison_tables import (
    build_comparison_tables,
    comparison_metrics,
)
from phase_agent.configuration.session.resolve_workspace_paths import workspace_root_from_state
from phase_agent.persistence.result_recovery_commit import commit_result_recovery
from phase_agent.science.dft.spin_acceptance import apply_dft_spin_standard


def require(condition, reason):
    if not condition:
        raise ValueError("external_single_point:" + reason)


def _inside(path, root):
    """Compare resolved ancestors by directory identity across Windows path namespaces."""
    if path.is_relative_to(root):
        return True
    return path.drive != root.drive and any(parent.samefile(root) for parent in path.parents)


def _record(item, label, frame, version, digest, root, overrides):
    key = item["sha256"]
    path = Path(frame["structure_path"]).resolve()
    require(_inside(path, root) and sha256(path.read_bytes()).hexdigest() == key, "geometry")
    atoms = Structure.from_file(path)
    n = len(atoms)
    for field, shape in (
        ("moments", (n,)),
        ("forces", (n, 3)),
        ("mlip_forces", (n, 3)),
        ("energy", ()),
        ("mlip_energy", ()),
    ):
        a = np.asarray(item[field])
        require(a.dtype.kind in "ifu" and a.shape == shape and np.isfinite(a).all(), field)
    require(
        item["source"] in {"original", "release", "train"}
        and item["origin"]
        and item["origin"] == label["origin"]
        and item["label_sha256"] == label["label_sha256"]
        and label["converged"] is True
        and item.get("converged", True) is True
        and re.fullmatch("[a-f0-9]{64}", item["label_sha256"]),
        "label_source",
    )
    phase = frame.get("phase")
    outputs = dict(
        structure=atoms.as_dict(),
        actual_phase=phase,
        verified_layered_single_point=True,
        magnetic_moments={"moments": item["moments"]},
        magnetic_check={"explicit_elements": list(overrides), "expected_abs_ranges": overrides},
    )
    checked = apply_dft_spin_standard(
        dict(stage="dft_single_point", checks_passed=True, outputs=outputs)
    )
    require(checked["checks_passed"] is True, "spin")
    return dict(
        task_id=f"external-{digest}-{key}",
        stage="dft_single_point",
        structure_id=frame.get("structure_id"),
        structure_path=str(path),
        structure_sha256=key,
        structure=atoms.as_dict(),
        atom_count=n,
        model_version=version,
        actual_phase=phase,
        composition=atoms.composition.as_dict(),
        status="completed",
        converged=label["converged"],
        checks_passed=True,
        training_ready=True,
        dft_data_role="reference" if item["source"] == "train" else "external_validation",
        spin_state_check=checked["outputs"]["spin_state_check"],
        energy=item["energy"],
        forces=item["forces"],
        energy_unit="eV",
        forces_unit="eV/angstrom",
        mlip_prediction=dict(
            model_version=version,
            energy=item["mlip_energy"],
            energy_unit="eV",
            forces=item["mlip_forces"],
            forces_unit="eV/angstrom",
        ),
    )


def verified_records(state, root, report, digest, plan):
    """Only accept an exact inventory from an independently pinned calculation plan."""
    version = state["active_model_version"]
    model = state["active_model"]
    batch = state["relax_mc_batches"][report["bundle_id"]]
    snapshot = state["phase_diagrams_by_model"][version]
    require(
        report["schema"] == "external-sp-v1"
        and report["energy_unit"] == "eV"
        and report["forces_unit"] == "eV/angstrom",
        "schema",
    )
    require(
        batch["status"] == "completed"
        and batch["import_checksum"] == report["return_sha256"]
        and batch["model_version"] == version == report["model_version"] == model["version"]
        and model["sha256"] == report["model_sha256"]
        and model["mace_head"] == report["head"],
        "model_or_batch",
    )
    require(
        snapshot["status"] == "completed"
        and snapshot["model_version"] == version
        and snapshot["version"] == report["hull_version"]
        and snapshot["entries"]
        and all(e.get("source_version") == version for e in snapshot["entries"]),
        "hull",
    )
    require(
        report["job"] == plan["job"]
        and report["inputs"] == plan["inputs"]
        and report["script_sha256"] == plan["script_sha256"],
        "provenance",
    )
    sampling = batch["remote_dft_sampling"]
    require(sampling["status"] == "accepted", "sampling")
    path = Path(sampling["result_path"]).resolve()
    require(_inside(path, root), "sampling_path")
    pool = json.loads(path.read_bytes())
    require(
        pool["bundle_id"] == report["bundle_id"] and pool["model_version"] == version,
        "sampling_binding",
    )
    frames = {
        i["structure_sha256"]: {**i, "structure_path": path.parent / i["structure_path"]}
        for i in pool["selected"]
    }
    frames.update({i["structure_sha256"]: i for i in snapshot["entries"]})
    items = report["rows"]
    require(
        items
        and len(items) == len(plan["sources"])
        and set(plan["labels"]) == set(plan["sources"])
        and {r["sha256"]: r["source"] for r in items} == plan["sources"],
        "inventory",
    )
    overrides = state["confirmed_config"].get("system", {}).get("dft_magnetic_abs_ranges", {})
    records = []
    for item in items:
        require(item["sha256"] in frames, "unknown_frame")
        records.append(
            _record(
                item,
                plan["labels"][item["sha256"]],
                frames[item["sha256"]],
                version,
                digest,
                root,
                overrides,
            )
        )
    keys = {geometry_key(r) for r in records}
    require(None not in keys and len(keys) == len(records), "duplicate_geometry")
    return records, [dict(task_id=r["task_id"], status="completed") for r in records]


def review(state, root, report, digest, plan):
    records, pairs = verified_records(state, root, report, digest, plan)
    version = state["active_model_version"]
    snapshot = state["phase_diagrams_by_model"][version]
    fresh = [r for r in records if r["dft_data_role"] != "reference"]
    energies, forces = build_comparison_tables(fresh, pairs, round_name=report["bundle_id"])
    require(
        len(energies) == len(fresh) > 0
        and all(e["comparison_status"] == "completed" for e in energies),
        "unpaired",
    )
    gs = ground_state_validation(
        dict(
            phase_diagrams={"mlip": snapshot},
            dft_dataset_records=records,
            dft_mlip_comparisons=pairs,
        ),
        version,
    )
    return dict(
        bundle_id=report["bundle_id"],
        model_version=version,
        hull_version=snapshot["version"],
        source_counts={
            s: list(plan["sources"].values()).count(s)
            for s in sorted(set(plan["sources"].values()))
        },
        count=len(fresh),
        references=len(records) - len(fresh),
        ground_state=gs,
        metrics=comparison_metrics(energies, forces, {"model_version": version}),
        evidence_sha256=digest,
        job=report["job"],
    )


def register(control, *, evidence_path, evidence_sha256, plan_path, plan_sha256, commit=False):
    """Save an audit receipt only. No training, scheduler, policy or acceptance flag changes."""
    path = Path(control.state_path).resolve()
    root = workspace_root_from_state(path)

    def read(file, expected):
        p = Path(file).resolve()
        require(_inside(p, root), "outside_project")
        raw = p.read_bytes()
        require(sha256(raw).hexdigest() == expected, "checksum")
        return json.loads(raw)

    with (
        control.chat_handler.lock,
        FileLock(str(path.parent / "langgraph_lifecycle.sqlite") + ".lock", timeout=30),
    ):
        report = read(evidence_path, evidence_sha256)
        plan = read(plan_path, plan_sha256)
        raw = path.read_bytes()
        state = json.loads(raw)
        summary = review(state, root, report, evidence_sha256, plan)
        receipt = dict(
            summary,
            plan_sha256=plan_sha256,
            evidence_path=str(Path(evidence_path).resolve()),
            plan_path=str(Path(plan_path).resolve()),
        )
        prior = state.get("external_single_point_receipts", {}).get(report["bundle_id"])
        if prior:
            require(prior == receipt, "conflicting_receipt")
            return dict(status="already_registered", **summary)
        if commit is not True:
            return dict(status="preview", **summary)
        state.setdefault("external_single_point_receipts", {})[report["bundle_id"]] = receipt
        commit_result_recovery(
            path,
            state,
            {},
            expected_hashes={str(path): sha256(raw).hexdigest()},
            evidence=dict(operation="external_single_point_review", **receipt),
        )
        control._codex_context_cache = None
        return dict(status="registered", **summary)
