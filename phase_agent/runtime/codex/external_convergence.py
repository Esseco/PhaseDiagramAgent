"""Explicit, receipt-bound assessment of one external search/DFT cycle."""

from collections import Counter
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
from zipfile import ZipFile

from ase.io import read
from filelock import FileLock
import numpy as np
from pymatgen.core import Structure

from phase_agent.analysis.convergence.check_global_convergence import check_global_convergence
from phase_agent.analysis.convergence.feedback_cycles import compare_phase_envelopes
from phase_agent.analysis.convergence.independent_evidence import geometry_key
from phase_agent.configuration.session.resolve_workspace_paths import workspace_root_from_state
from phase_agent.persistence.result_recovery_commit import commit_result_recovery
from phase_agent.runtime.codex.external_single_points import _inside, require, verified_records


def _read(root, filename, digest=None):
    path = Path(filename).resolve()
    require(_inside(path, root), "outside_project")
    raw = path.read_bytes()
    require(digest is None or sha256(raw).hexdigest() == digest, "checksum")
    return raw


def _matches(s, a):
    if len(s) != len(a) or not np.allclose(s.lattice.matrix, a.cell.array, rtol=0, atol=1e-6):
        return False
    delta = s.frac_coords[:, None, :] - a.get_scaled_positions()[None, :, :]
    same = np.max(abs(delta - np.rint(delta)), axis=2) <= 1e-6
    same &= np.asarray(s.atomic_numbers)[:, None] == a.numbers[None, :]
    return bool((same.sum(axis=0) == 1).all() and (same.sum(axis=1) == 1).all())


def _check_split(root, intake, model, report, records):
    require(
        intake["candidate"] == model["version"]
        and intake["scope"]["model_sha256"] == model["sha256"],
        "training_model",
    )
    prior = []
    with ZipFile(BytesIO(_read(root, intake["archive"], intake["archive_sha256"]))) as z:
        info = json.loads(z.read("receipt.json"))
        require(
            info["job"] == intake["job"]
            and info["dtype"] == model["mace_default_dtype"]
            and info["head"] == model["mace_head"]
            and [m["sha256"] for m in info["members"] if m["seed"] == info["main_seed"]]
            == [model["sha256"]],
            "training_receipt",
        )
        for split in ("train", "valid", "test"):
            key = "ft_" + split
            raw = z.read(key + ".xyz")
            digest = sha256(raw).hexdigest()
            require(
                digest == intake["split_sha256"][key] and digest in report["inputs"].values(),
                "training_digest",
            )
            frames = read(StringIO(raw.decode()), index=":", format="extxyz")
            require(
                len(frames) == intake["splits"][split] == len(info["split"][split]),
                "training_count",
            )
            prior.extend((split, a) for a in frames)
    excluded = []
    for row in records:
        s = Structure.from_dict(row["structure"])
        matches = [split for split, a in prior if _matches(s, a)]
        ref = row["dft_data_role"] == "reference"
        require(matches == (["train"] if ref else []), "split_overlap")
        if ref:
            excluded.append(geometry_key(row))
    return excluded


def _cycle(state, root, bundle, hull, excluded):
    version = state["active_model_version"]
    batch = state["relax_mc_batches"][bundle]
    summary = batch["result_summary"]
    require(
        batch["formal_recovery_status"] == "accepted"
        and summary["bundle_id"] == bundle
        and summary["model_version"] == version
        and summary["completed_mc_waves"]
        and not summary["failed_task_ids"],
        "incomplete_search",
    )
    archive = Path(hull["archive_csv_path"]).with_suffix(".json")
    require(archive.name == f"phase_diagram_mlip_{hull['version']}.json", "archive")
    current = json.loads(_read(root, archive))
    require(
        current["entries"] == hull["entries"]
        and current["version"] == hull["version"]
        and current["parent_version"] == hull["parent_version"]
        and current["energy_basis_id"] == hull["energy_basis_id"],
        "stale_hull",
    )
    parent = json.loads(
        _read(root, archive.with_name(f"phase_diagram_mlip_{hull['parent_version']}.json"))
    )
    require(
        parent["status"] == "completed"
        and parent["version"] == hull["parent_version"] != hull["version"]
        and all(e["source_version"] == version for e in parent["entries"]),
        "parent",
    )
    refresh = state["model_refresh"]
    require(
        refresh["status"] == "completed"
        and refresh["new_model_version"] == version
        and refresh["handoff_status"] == "complete"
        and not refresh["outside_boundary_count"]
        and sorted(excluded) == sorted(refresh.get("discarded_task_ids") or [])
        and len(set(excluded)) == len(excluded) == refresh["deferred"],
        "refresh_scope",
    )
    ids = set(refresh["task_ids"])
    tasks = {t["task_id"]: t for t in state["tasks"] if t["task_id"] in ids}
    require(
        ids == tasks.keys()
        and ids.issuperset(excluded)
        and len(ids) == len(refresh["task_ids"]) == refresh["refreshed"] + len(excluded)
        and all(
            t["status"] == "completed" and t["model_version"] == version for t in tasks.values()
        ),
        "refresh_tasks",
    )
    dropped = {tasks[k]["structure_id"] for k in excluded}
    require(
        not dropped.intersection(e["structure_id"] for e in parent["entries"] + hull["entries"])
        and len(parent["entries"]) == refresh["refreshed"]
        and all(
            not tasks[k].get("actual_phase")
            and tasks[k]["outputs"]["phase_identification"]["status"] == "unknown"
            for k in excluded
        ),
        "refresh_exclusions",
    )
    from phase_agent.analysis.phase.build_composition_hull_entries import (
        build_composition_hull_entries,
    )

    # Rebuild the baseline from frozen energies, not the archive's stability flags.
    retained = Counter(tasks[k]["structure_id"] for k in ids - set(excluded))
    current_by_id = {e["record_id"]: e for e in hull["entries"]}
    prior = parent["entries"]
    fields = (
        "structure_sha256",
        "structure_id",
        "composition",
        "normalized_total_energy",
        "phase",
        "phase_identification_status",
    )
    require(
        Counter(e["structure_id"] for e in prior) == retained
        and len(current_by_id) == len(hull["entries"])
        and len({e["record_id"] for e in prior}) == len(prior)
        and all(
            e["record_id"] in current_by_id
            and all(e.get(k) == current_by_id[e["record_id"]].get(k) for k in fields)
            for e in prior
        ),
        "baseline_binding",
    )
    rebuilt = build_composition_hull_entries(
        [dict(e, structure_path=None, structure=None) for e in prior]
    )
    require(
        all(a["is_stable"] == b["is_stable"] for a, b in zip(prior, rebuilt, strict=True)),
        "parent_stability",
    )
    delta, same = compare_phase_envelopes(parent, hull)
    require(delta is not None, "hull_basis")
    return dict(
        cycle_id=bundle,
        method="mlip",
        model_version=version,
        complete=True,
        hull_version=hull["version"],
        parent_version=parent["version"],
        phase_hull_change=delta,
        phases_unchanged=same,
    )


def _evaluate(state, root, bundle, rules_path, excluded, accept):
    receipt = state["external_single_point_receipts"][bundle]
    report = json.loads(_read(root, receipt["evidence_path"], receipt["evidence_sha256"]))
    plan = json.loads(_read(root, receipt["plan_path"], receipt["plan_sha256"]))
    require(report["bundle_id"] == receipt["bundle_id"] == bundle, "receipt")
    rows, pairs = verified_records(state, root, report, receipt["evidence_sha256"], plan)
    version = state["active_model_version"]
    model = state["active_model"]
    intake = state["candidate_models"][version]["heldout_intake"]
    refs = _check_split(root, intake, model, report, rows)
    require(
        len(rows) - len(refs) == receipt["count"] > 0 and len(refs) == receipt["references"],
        "inventory",
    )
    hull = state["phase_diagrams_by_model"][version]
    cycle = _cycle(state, root, bundle, hull, excluded)
    rules = json.loads(_read(root, rules_path))["config"]["convergence"]
    allowed = {
        "final_force_rmse_tolerance",
        "ground_state_energy_mae_tolerance",
        "ground_state_force_rmse_tolerance",
        "minimum_ground_state_dft_fraction",
        "gs_only_convergence_mode",
        "hull_change_tolerance",
    }
    ceilings = dict(
        final_energy_mae_tolerance=0.005,
        final_force_rmse_tolerance=0.10,
        ground_state_energy_mae_tolerance=0.003,
        ground_state_force_rmse_tolerance=0.05,
        hull_change_tolerance=0.001,
    )
    base = state["confirmed_config"]["convergence"]
    require(
        all(rules.get(k) == base.get(k) for k in (rules.keys() | base.keys()) - allowed)
        and rules["minimum_ground_state_dft_fraction"] == 1
        and rules["stable_feedback_cycles"] == 1
        and rules["gs_only_convergence_mode"] is False
        and all(
            type(rules[k]) in (int, float) and 0 < rules[k] <= limit
            for k, limit in ceilings.items()
        ),
        "rules",
    )
    # Scope independence to these exact rows. Never upgrade the stored model's provenance.
    scoped = dict(
        state,
        active_model=dict(
            model,
            training_structure_hashes=refs,
            training_data_ids=[],
            training_provenance_complete=True,
        ),
        phase_diagrams={"mlip": hull},
        feedback_cycles=[cycle],
        dft_dataset_records=rows,
        dft_mlip_comparisons=pairs,
        user_accepted_convergence=accept,
    )
    result = check_global_convergence(scoped, rules=rules)
    validation = result.get("single_point_validation") or {}
    metrics = validation.get("metrics") or {}
    require(metrics.get("matched_structures") == receipt["count"], "incomplete_validation")
    return dict(
        status=result["status"],
        converged=result["converged"],
        criteria_satisfied=result["criteria_satisfied"],
        checks=result["checks"],
        coverage_risk=result["coverage_risk"],
        cycle=cycle,
        rules=rules,
        base_config_version=state["confirmed_config_version"],
        rules_sha256=sha256(json.dumps(rules, sort_keys=True).encode()).hexdigest(),
        model_sha256=model["sha256"],
        evidence_sha256=receipt["evidence_sha256"],
        plan_sha256=receipt["plan_sha256"],
        training_archive_sha256=intake["archive_sha256"],
        splits=intake["splits"],
        excluded_refresh_tasks=sorted(excluded),
        references=len(refs),
        independent=metrics["matched_structures"],
        energy_mae=metrics["energy_per_atom"]["mae"],
        force_rmse=metrics["forces"]["rmse"],
        ground_state=validation["ground_state"],
    )


def review_convergence(control, *, bundle_id, rules_path, excluded_task_ids, accept_digest=None):
    """Require explicit approval of the exact preview and recheck all inputs under lock."""
    path = Path(control.state_path).resolve()
    root = workspace_root_from_state(path)
    with (
        control.chat_handler.lock,
        FileLock(str(path.parent / "langgraph_lifecycle.sqlite") + ".lock", timeout=30),
    ):
        raw = path.read_bytes()
        state = json.loads(raw)
        args = (state, root, bundle_id, rules_path, excluded_task_ids)
        preview = _evaluate(*args, False)
        digest = sha256(
            sha256(raw).digest() + json.dumps(preview, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
        if accept_digest is None:
            return dict(preview, preview_digest=digest)
        require(
            preview["criteria_satisfied"] and accept_digest == digest, "stale_or_failed_preview"
        )
        require(not state.get("user_accepted_convergence"), "already_accepted")
        final = _evaluate(*args, True)
        require(final == dict(preview, status="finished", converged=True), "changed_assessment")
        final["accepted_preview"] = digest
        state.update(
            user_accepted_convergence=True,
            convergence_result=final,
            external_convergence_acceptance=digest,
        )
        commit_result_recovery(
            path,
            state,
            {},
            expected_hashes={str(path): sha256(raw).hexdigest()},
            evidence=dict(operation="accept_external_convergence", **final),
        )
        control._codex_context_cache = None
        return final
