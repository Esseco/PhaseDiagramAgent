"""Read-only branch diagnosis, portable input inventory and conservative workload preview."""

from copy import deepcopy
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

from phase_agent.tools.remote.integrity import file_checksum, payload_checksum
from phase_agent.science.mc.continuation_policy import effective_mc_policy
from phase_agent.science.mlip.slurm_executor import remote_model_references
from phase_agent.configuration.defaults.default_slurm_cluster_config import (
    default_slurm_cluster_config,
)
from phase_agent.analysis.cost.predict_runtime import predict_runtime
from phase_agent.tools.budget.check_budget import history_only_dft
from phase_agent.tools.budget.estimate_stage_cost import estimate_stage_cost


def _external_refresh_view(state, diagram, version):
    """Recover missing policy metadata only for a receipted, single-model import."""
    refresh = state.get("model_refresh") or {}
    receipt = refresh.get("external_receipt") or {}
    if not receipt or diagram.get("energy_policy") is not None:
        return state, diagram
    if not (
        refresh.get("status") == "completed"
        and refresh.get("hull_source_policy") in (None, "current_model_only_v1")
        and refresh.get("new_model_version") == version
        and receipt.get("version") == refresh.get("refresh_hull_version") == diagram.get("version")
        and diagram.get("version")
        and receipt.get("entries") == len(diagram.get("entries") or [])
        and receipt.get("coverage") == diagram.get("refresh_coverage")
        and diagram.get("source_model_versions") is None
        and diagram.get("mixed_model_versions") is None
    ):
        return state, diagram
    policy = "current_model_only_v1"
    return (
        {**state, "model_refresh": {**refresh, "hull_source_policy": policy}},
        dict(diagram, energy_policy=policy, mixed_model_versions=False,
             source_model_versions=[version]),
    )


def _accepted_refresh_history(state, version, scope):
    """Bind a user-selected refresh to its previously verified record digest."""
    refresh = state.get("model_refresh") or {}
    receipt = refresh.get("external_receipt") or {}
    model = (state.get("phase_diagrams_by_model") or {}).get(version) or {}
    excluded = set(scope["exclude_record_ids"])
    entries = model.get("entries") or []
    if not (
        scope["version"] and scope["version"] == receipt.get("version")
        == refresh.get("refresh_hull_version")
        and refresh.get("status") == "completed"
        and refresh.get("new_model_version") == version == state.get("active_model_version")
        and model.get("status") == "completed" and model.get("model_version") == version
        and model.get("refresh_coverage") == receipt.get("coverage")
        and all(e.get("source_version") == version for e in entries)
        and excluded <= {e["record_id"] for e in entries}
    ):
        raise ValueError("accepted_refresh_binding_changed")
    selected = [e for e in entries if e["record_id"] not in excluded]
    if not selected or len(selected) != receipt["entries"]:
        raise ValueError("accepted_refresh_count_changed")
    policy = "current_model_only_v1"
    view = {**state, "model_refresh": {**refresh, "hull_source_policy": policy}}
    # Only the records are exported. The worker computes a new hull after Relax.
    subset = dict(model, entries=selected, energy_policy=policy,
                  mixed_model_versions=False, source_model_versions=[version])
    rows = _latest_diagram_history(view, subset, version)
    identity = sorted((r["record_id"], r["structure_sha256"], r["phase"], r["energy"])
                      for r in rows)
    if payload_checksum(identity) != scope["digest"]:
        raise ValueError("accepted_refresh_records_changed")
    return rows


def _latest_diagram_history(state, diagram, version):
    """Freeze only current total-hull entries, retaining exact source model and geometry."""
    from phase_agent.analysis.phase.mc_snapshot import is_current_model_only_hull

    if (
        diagram.get("status") != "completed"
        or diagram.get("model_version") != version
        or (
            diagram.get("energy_policy") != "latest_valid_per_structure_v1"
            and not is_current_model_only_hull(state, diagram, version)
        )
    ):
        raise ValueError("latest_hull_not_ready")
    from phase_agent.analysis.phase.phase_boundary import assert_snapshot_boundary

    assert_snapshot_boundary(state, diagram)
    rounds = (state.get("upload_layout") or {}).get("model_rounds") or {}
    records = {}
    for row in state.get("phase_records") or []:
        key = row.get("record_id")
        if key in records:
            raise ValueError("duplicate_phase_record_id")
        records[key] = row
    tasks_by_id = {}
    for task in state.get("tasks") or []:
        tasks_by_id.setdefault(task.get("task_id"), []).append(task)
    result, seen = [], set()
    for entry in diagram.get("entries") or []:
        key = entry.get("record_id")
        row = records.get(key)
        if not key or key in seen or row is None:
            raise ValueError("latest_hull_record_missing_or_duplicate")
        seen.add(key)
        source = row.get("model_version") or row.get("source_version")
        value = row.get("energy")
        normalized = entry.get("normalized_total_energy")
        from phase_agent.analysis.phase.unidentified_mlip import (
            unidentified_hull_entry,
            verified_unidentified_mlip,
        )

        matching = tasks_by_id.get(row.get("source_task_id"), [])
        valid_unknown = (
            unidentified_hull_entry(entry)
            and len(matching) == 1
            and verified_unidentified_mlip(row, matching[0])
        )
        if (
            (row.get("status") != "completed" and not valid_unknown)
            or row.get("checks_passed", True) is not True
            or row.get("structure_id") != entry.get("structure_id")
            or not row.get("structure_sha256")
            or row.get("structure_sha256") != entry.get("structure_sha256")
            or not source
            or source != entry.get("source_version")
            or type(rounds.get(source)) is not int
            or rounds[source] < 1
            or not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not isinstance(normalized, (int, float))
            or isinstance(normalized, bool)
            or not math.isfinite(value)
            or not math.isfinite(normalized)
            or not math.isclose(value, normalized, rel_tol=0, abs_tol=1e-6)
        ):
            raise ValueError("latest_hull_record_binding_invalid")
        result.append(deepcopy(row))
    if not result or len(set(rounds.values())) != len(rounds):
        raise ValueError("latest_hull_records_or_model_rounds_invalid")
    return result


def profiles(config):
    supplied = (config.get("manual_upload") or {}).get("stage_profiles") or (
        config.get("supercomputer") or {}
    ).get("stage_profiles")
    result = deepcopy(supplied or default_slurm_cluster_config())
    from phase_agent.tools.relax_mc_batch.files import coordinator_profile

    from phase_agent.configuration.defaults.default_slurm_cluster_config import mlip_gpu_memory

    for profile in result.values():
        opts = profile.get("slurm_options", {})
        partitions = profile.get("partition_pool") or [opts.get("partition")]
        if "mem" in opts and set(profile.get("stages", ())).intersection({"relax_and_feature", "deep_search"}):
            opts["mem"] = mlip_gpu_memory(partitions, opts.get("gres"), opts["mem"])
    result["relax_mc_cpu"] = coordinator_profile(result)
    return result


def context_config(config, context):
    result = deepcopy(config)
    overrides = context.get("relax_mc_runtime") or {}
    cluster = result.setdefault("supercomputer", {})
    if overrides.get("stage_profiles"):
        cluster["stage_profiles"] = deepcopy(overrides["stage_profiles"])
    if overrides.get("batch_sizes"):
        cluster["batch_sizes"] = deepcopy(overrides["batch_sizes"])
    if overrides.get("worker_command"):
        cluster["worker"] = {"command": list(overrides["worker_command"])}
    return result


def _relax_signature(config):
    settings = (config.get("mlip") or {}).get("relax_parameters") or {}
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:12]


def _relax_key(version, signature, structure_id):
    return f"relax-screen:{version}:{signature}:{structure_id}"


def _selected_structure_ids(branch, records, valid_ids, count):
    return [
        sid for sid in branch.get("structure_ids") or [] if sid in records and sid in valid_ids
    ][:count]


def _validate_initial_na_layers(source, full, x, structure_id):
    """Reject existing nonzero-Na structures that violate the approved layer rule."""
    if Fraction(str(x)) == 0:
        return
    from phase_agent.science.structures.boundary_utils import load_structure
    from phase_agent.science.structures.identify_branch import calculate_x
    from phase_agent.science.structures.rank_na_orderings_by_electrostatics import (
        _has_na_in_each_layer,
        _na_layer_groups,
    )

    template = load_structure(full)
    na = [i for i, site in enumerate(template) if site.is_ordered and site.specie.symbol == "Na"]
    structure = load_structure(source)
    if not na or Fraction(calculate_x(structure)) != Fraction(str(x)):
        raise ValueError(f"invalid_na_composition_or_template:{structure_id}")
    if not _has_na_in_each_layer(structure, _na_layer_groups(template, na), template, na):
        raise ValueError(f"na_layer_occupancy_invalid:{structure_id}")


def registration_facts(state, manager, config):
    """Exact registered keys for current recommended inputs, without IO or new tasks."""
    from collections import Counter

    model = config.get("mlip") or {}
    version = model.get("version") or model.get("name")
    signature = _relax_signature(config)
    count = min(3, int((config.get("bohb") or {}).get("relax_structures_per_branch", 3)))
    records = manager.data.get("structures") or {}
    valid = set((state.get("dedup_gate") or {}).get("valid_structure_ids") or records)
    by_key = {}
    for task in state.get("tasks") or []:
        if task.get("task_key"):
            by_key.setdefault(task["task_key"], []).append(task)
    conflicts = []
    for bid, branch in sorted((manager.data.get("branches") or {}).items()):
        selected = _selected_structure_ids(branch, records, valid, count)
        matches = [
            task for sid in selected for task in by_key.get(_relax_key(version, signature, sid), [])
        ]
        if matches:
            conflicts.append(
                {
                    "branch_id": bid,
                    "task_ids": sorted({t["task_id"] for t in matches if t.get("task_id")}),
                    "status_counts": dict(Counter(str(t.get("status")) for t in matches)),
                }
            )
    return {
        "model_version": version,
        "relax_parameter_signature": signature,
        "blocked_branches": conflicts,
        "instruction": "这是原任务键的重复封装限制，不是路线推荐。含cancelled在内的登记任务仍保留身份；取消封装不释放原任务键，不能通过换批次或重新封装重置。blocked_branches不得用于本参数/模型下的新Relax+MC封装。可由Agent比较未冲突候选、新增branch或原任务维护；旧任务维护须走已有入口，不代表可重算。未冲突只表示未占用Relax键，其他模型、MC、文件、相图、收益及审批校验仍必须满足。",
    }


def registration_conflicts(action, facts):
    if (action.get("parameters") or {}).get("mode") != "relax_mc_inputs":
        return []
    targets = set(action.get("target_ids") or [])
    return [row for row in facts.get("blocked_branches") or [] if row["branch_id"] in targets]


def relax_tasks(plan, config):
    settings = deepcopy((config.get("mlip") or {}).get("relax_parameters") or {})
    signature = _relax_signature(config)
    adoption = plan.get("adopted_relax") or {}
    existing_ids = adoption.get("task_ids_by_structure") or {}
    return [
        {
            "task_id": existing_ids.get(row["structure_id"]) or (
                "RELAX-" + hashlib.sha256(
                    f"{plan['model_version']}:{signature}:{row['structure_id']}".encode()
                ).hexdigest()[:12]
            ),
            **({"parent_decision_id": adoption["decision_id"]} if adoption else {}),
            "task_key": _relax_key(plan["model_version"], signature, row["structure_id"]),
            "stage": "relax_and_feature",
            "status": "pending",
            "branch_id": row["branch_id"],
            "structure_id": row["structure_id"],
            "structure_path": row["source_path"],
            "model_version": plan["model_version"],
            "config_version": plan["config_version"],
            "parameters": deepcopy(settings),
            **({"initial_feature_warning": True} if plan.get("initial_feature_warning") else {}),
            "atom_count": row["atom_count"],
            "planned_relative_cost": row["cost"],
            "relax_mc_bundle_id": plan["bundle_id"],
        }
        for row in plan["structures"]
    ]


def diagnose(
    branch_ids,
    state,
    manager,
    config,
    config_version,
    *,
    max_concurrent_jobs=None,
    phase_references=None,
    bundle_post_mc_dft=None,
    max_dft_frames=None,
    max_small_det_h=6,
    adopted_relax=None,
    accepted_refresh=None,
):
    from phase_agent.analysis.phase.energy_consistency import assert_snapshot_energy_consistency
    from phase_agent.policies.model_generation import new_model_search_errors

    assert_snapshot_energy_consistency(state, (state.get("phase_diagrams") or {}).get("mlip") or {})
    prerequisite_errors = new_model_search_errors(state, branch_ids)
    if prerequisite_errors:
        raise ValueError("; ".join(prerequisite_errors))
    from phase_agent.tools.relax_mc_batch.branch_limit import validate_branch_scope

    validate_branch_scope(branch_ids)
    if (state.get("dedup_gate") or {}).get("status") != "ready":
        raise ValueError("structure_dedup_not_ready")
    model = config.get("mlip") or {}
    version = model.get("version") or model.get("name")
    if not version or state.get("active_model_version", version) != version:
        raise ValueError("active_model_version_mismatch")
    if any(
        row.get("stage") == "deep_search"
        and row.get("branch_id") in branch_ids
        and row.get("model_version") == version
        for row in state.get("tasks") or []
    ):
        raise ValueError(
            "branches_already_searched_under_current_model; use existing continuation instead of resetting MC counts"
        )
    main, models, evidence = remote_model_references(model)
    count = min(3, int((config.get("bohb") or {}).get("relax_structures_per_branch", 3)))
    if count <= 0:
        raise ValueError("relax_structures_per_branch must be positive")
    records = manager.data.get("structures") or {}
    valid_ids = set((state.get("dedup_gate") or {}).get("valid_structure_ids") or records)
    selected, structures, inputs = [], [], []
    references = (
        phase_references or (manager.data.get("system_config") or {}).get("phase_references") or {}
    )
    reference_fingerprints = {}
    for name, reference in references.items():
        if hasattr(reference, "as_dict"):
            reference_fingerprints[name] = payload_checksum(reference.as_dict())
        else:
            path = Path(reference)
            if not path.is_file():
                raise ValueError(f"missing_phase_reference:{name}")
            reference_fingerprints[name] = file_checksum(path)
    from phase_agent.science.structures.boundary_utils import allowed_phases

    expected_phases = set()
    target_structure_ids = {
        sid
        for bid in branch_ids
        for sid in manager.data["branches"].get(bid, {}).get("structure_ids", [])
    }
    for history in state.get("generation_history") or []:
        if not target_structure_ids.intersection(history.get("registered_ids") or []):
            continue
        if history.get("model_version") not in (None, version):
            continue
        expected_phases.update(
            ((history.get("summary") or {}).get("phase_coverage") or {}).get("expected") or []
        )
        for row in history.get("generation_plan") or []:
            if row.get("quota", 0):
                expected_phases.update(
                    allowed_phases(manager.boundary["P"])
                    if row["phase"] == "all"
                    else {row["phase"]}
                )
    target_phases = {
        manager.data["branches"][bid]["P"] for bid in branch_ids if bid in manager.data["branches"]
    }
    missing_phases = expected_phases - target_phases
    if missing_phases:
        raise ValueError("generation_phase_coverage_incomplete:" + ",".join(sorted(missing_phases)))
    for bid in branch_ids:
        branch = (manager.data.get("branches") or {}).get(bid)
        if branch is None:
            raise ValueError(f"unknown_branch:{bid}")
        selected.append(deepcopy(branch))
        ids = _selected_structure_ids(branch, records, valid_ids, count)
        if not ids:
            raise ValueError(f"branch_has_no_valid_structure:{bid}")
        full = None
        if Fraction(str(branch["x"])) > 0:
            full = branch.get("full_na_structure_path") or records[ids[0]].get(
                "full_na_structure_path"
            )
            if not full or not Path(full).is_file():
                raise ValueError(
                    f"missing_full_na_template:{bid}; prepare the existing template before packaging"
                )
        if full and Fraction(str(branch["x"])) == 1:
            from phase_agent.science.structures.boundary_utils import load_structure

            full_na = float(load_structure(full).composition.get("Na", 0))
            counts = []
            for sid in ids:
                source = Path(records[sid].get("source_path") or "")
                if not source.is_file():
                    raise ValueError(f"missing_structure:{sid}")
                counts.append(float(load_structure(source).composition.get("Na", 0)))
            if full_na <= 0 or any(count > full_na for count in counts):
                raise ValueError(f"invalid_na_template_capacity:{bid}")
            if all(count == full_na for count in counts):
                selected[-1]["mc_no_vacancies"] = True
        for sid in ids:
            source = Path(records[sid].get("source_path") or "")
            if not source.is_file():
                raise ValueError(f"missing_structure:{sid}")
            _validate_initial_na_layers(source, full, branch["x"], sid)
            atoms = sum((records[sid].get("composition") or {}).values())
            if not atoms:
                from pymatgen.core import Structure

                atoms = len(Structure.from_file(source))
            cost = estimate_stage_cost(
                "relax_and_feature", atom_count=int(atoms), budgets=config["budgets"]
            )["value"]
            structures.append(
                {
                    "branch_id": bid,
                    "structure_id": sid,
                    "source_path": str(source),
                    "atom_count": int(atoms),
                    "composition": deepcopy(records[sid].get("composition")),
                    "cost": cost,
                }
            )
            inputs.append(
                {
                    "kind": "structure",
                    "id": sid,
                    "path": str(source),
                    "sha256": file_checksum(source),
                }
            )
        if Fraction(str(branch["x"])) > 0:
            inputs.append(
                {
                    "kind": "full_na",
                    "id": bid,
                    "path": str(full),
                    "sha256": file_checksum(full),
                }
            )
    diagram = (state.get("phase_diagrams") or {}).get("mlip") or {}
    if diagram.get("entries") and diagram.get("model_version") != version:
        raise ValueError("existing_phase_diagram_model_mismatch")
    latest_required = state.get("mlip_energy_policy") == "latest_valid_per_structure_v1"
    if (
        latest_required
        and diagram
        and (diagram.get("status") != "completed" or not diagram.get("entries"))
    ):
        raise ValueError("latest_hull_not_ready")
    latest_policy = latest_required and bool(diagram.get("entries"))
    if accepted_refresh is not None and not latest_policy:
        raise ValueError("accepted_refresh_requires_history")
    if latest_policy and accepted_refresh is None:
        state, diagram = _external_refresh_view(state, diagram, version)
    history = (
        _accepted_refresh_history(state, version, accepted_refresh)
        if accepted_refresh is not None else _latest_diagram_history(state, diagram, version)
        if latest_policy
        else [
            deepcopy(row)
            for row in state.get("phase_records") or []
            if row.get("energy_method") == "mlip"
            and row.get("model_version", row.get("source_version")) == version
            and row.get("status") == "completed"
            and row.get("phase_identification_status") == "identified"
        ]
    )
    if not history and diagram.get("status") == "completed":
        for row in diagram.get("entries") or []:
            history.append(
                {
                    **deepcopy(row),
                    "energy": row["normalized_total_energy"],
                    "energy_unit": "eV",
                    "energy_method": "mlip",
                    "model_version": version,
                    "status": "completed",
                }
            )
    unknown_ids = [
        r["record_id"] for r in history if r.get("status") == "pending_phase_identification"
    ]
    evidence_tasks = []
    for row in history:
        if row.get("record_id") not in unknown_ids:
            continue
        matches = [
            t for t in state.get("tasks") or [] if t.get("task_id") == row.get("source_task_id")
        ]
        if len(matches) != 1:
            raise ValueError("historical_phase_evidence_task_invalid")
        task = matches[0]
        # Preserve all fields that the existing convergence and frame checks use,
        # without transferring worker logs, arrays, or unrelated task metadata.
        keys = (
            "task_id",
            "status",
            "stage",
            "model_version",
            "converged",
            "checks_passed",
            "parameters",
            "result_disposition",
            "extrapolation_review",
            "worker_job",
        )
        output_keys = (
            "energy",
            "energy_unit",
            "composition",
            "structure_path",
            "structure_checksum",
            "phase_identification",
            "structure",
            "optimizer_converged",
            "final_frame_valid",
            "extrapolation_monitor",
            "force_max_ev_per_angstrom",
            "fmax_target_ev_per_angstrom",
            "single_point_completed",
        )
        item = {k: deepcopy(task[k]) for k in keys if k in task}
        item["outputs"] = {
            k: deepcopy(task["outputs"][k]) for k in output_keys if k in task.get("outputs", {})
        }
        from phase_agent.analysis.phase.unidentified_mlip import verified_unidentified_mlip

        if not verified_unidentified_mlip(row, item):
            raise ValueError("historical_phase_evidence_incomplete")
        evidence_tasks.append(item)
    bootstrap = not bool(history)
    for row in history:
        path = row.get("structure_path")
        if latest_policy and (
            not path
            or not Path(path).is_file()
            or file_checksum(path) != row.get("structure_sha256")
        ):
            raise ValueError("latest_hull_geometry_missing_or_changed")
        if path and Path(path).is_file():
            inputs.append(
                {
                    "kind": "history_geometry",
                    "id": str(len(inputs)),
                    "path": path,
                    "sha256": file_checksum(path),
                }
            )
    mobile = [
        b for b in selected if Fraction(str(b["x"])) > 0 and b.get("mc_no_vacancies") is not True
    ]
    if any(Fraction(str(b["x"])) == 0 for b in selected) and not references:
        raise ValueError("phase_references_required_for_empty_mobile_sites")
    sizes = (config.get("supercomputer") or {}).get("batch_sizes") or {}
    relax_size, mc_size = (
        int(sizes.get("relax_and_feature", 100)),
        int(sizes.get("deep_search", 20)),
    )
    if min(relax_size, mc_size) <= 0:
        raise ValueError("batch_sizes must be positive")
    settings = (config.get("supercomputer") or {}).get("relax_mc_batch") or {}
    concurrency = (
        max_concurrent_jobs
        if max_concurrent_jobs is not None
        else settings.get("max_concurrent_jobs", 1)
    )
    if type(concurrency) is not int or concurrency <= 0:
        raise ValueError("max_concurrent_jobs must be a positive integer")
    bcount = len(mobile)
    upper = [bcount, bcount if bcount >= 10 else 0, bcount if bcount >= 10 else 0]
    reference = [bcount]
    for _ in range(2):
        reference.append(min(bcount, max(10, math.ceil(reference[-1] / 2))) if bcount >= 10 else 0)
    from phase_agent.tools.relax_mc_batch.files import balanced_batch_size, gpu_profile

    effective_profiles = profiles(config)

    def job_count(count, size, stage):
        if not count:
            return 0
        if gpu_profile(effective_profiles, stage).get("partition_pool") and stage == "relax_and_feature":
            size = balanced_batch_size(count, size)
        return math.ceil(count / size)

    jobs_upper = [job_count(len(structures), relax_size, "relax_and_feature")] + [
        job_count(n, mc_size, "deep_search") for n in upper
    ]
    cost_mc = sum(
        estimate_stage_cost(
            "deep_search",
            atom_count=max(r["atom_count"] for r in structures if r["branch_id"] == b["branch_id"]),
            mc_steps=100 + (400 if bcount >= 10 else 0),
            budgets=config["budgets"],
        )["value"]
        for b in mobile
    )
    timings = [
        predict_runtime("relax_and_feature", atom_count=r["atom_count"], state=state)
        for r in structures
    ]
    phase_counts = {
        p: sum(b.get("P") == p for b in selected) for p in sorted({b.get("P") for b in selected})
    }
    small_det_limit = int(max_small_det_h)
    small_supercell_only = all(int(b.get("det_H") or 1) <= small_det_limit for b in selected)
    if bundle_post_mc_dft is True and history_only_dft(config):
        raise ValueError("history_only_dft_disallows_bundled_dft")
    if bundle_post_mc_dft is True and (config.get("history_dft") or {}).get("enabled") is True:
        raise ValueError("historical_dft_matching_requires_post_mc_selection_review")
    if bundle_post_mc_dft is True and not small_supercell_only:
        raise ValueError("bundle_post_mc_dft_requires_small_supercells")
    bundled_dft = bundle_post_mc_dft is True
    from phase_agent.agents.reliability.selection.dft_round_policy import (
        dft_task_limit,
        round_dft_tasks,
    )
    from phase_agent.science.qbc.remote_dft_sampling import (
        INITIAL_DIRECT_POLICY, TRAJECTORY_SAMPLING_POLICY,
    )
    from phase_agent.policies.branch_conditions import first_mlip_search_pending

    target = dft_task_limit(config)
    if bundled_dft and max_dft_frames is not None:
        if type(max_dft_frames) is not int or max_dft_frames < 1:
            raise ValueError("max_dft_frames_must_be_positive")
        target = min(target, max_dft_frames)

    preselected_dft = [
        {
            "task_id": task["task_id"],
            "structure_path": task.get("structure_path"),
            "sha256": task.get("input_structure_sha256"),
        }
        for task in round_dft_tasks(state, config)
        if task.get("status") not in {"failed", "rejected", "superseded"}
    ]
    for row in preselected_dft:
        path = row["structure_path"]
        if not path or not row["sha256"] or not Path(path).is_file():
            raise ValueError("relax_mc_preselected_dft_geometry_missing:" + row["task_id"])
        if file_checksum(path) != row["sha256"]:
            raise ValueError("relax_mc_preselected_dft_geometry_mismatch:" + row["task_id"])

    plan = {
        "dft_sampling_policy": (
            INITIAL_DIRECT_POLICY if first_mlip_search_pending(state) else TRAJECTORY_SAMPLING_POLICY
        ),
        "dft_sample_target": target,
        "preselected_dft": sorted(preselected_dft, key=lambda row: row["task_id"]),
        "schema_version": 1,
        "config_version": config_version,
        "model_version": version,
        "config_checksum": payload_checksum(config),
        "branches": selected,
        "boundary": deepcopy(manager.boundary),
        "branch_ids": list(branch_ids),
        "structures": structures,
        "inputs": inputs,
        "history_records": history,
        "historical_phase_evidence_tasks": evidence_tasks,
        "historical_unidentified_required_ids": unknown_ids,
        **(
            {
                "history_energy_policy": ("current_model_only_v1" if accepted_refresh is not None
                                          else diagram["energy_policy"]),
                **({"accepted_refresh": deepcopy(accepted_refresh)} if accepted_refresh is not None else {}),
                "history_model_rounds": deepcopy(state["upload_layout"]["model_rounds"]),
            }
            if latest_policy
            else {}
        ),
        "bootstrap_first_mc": bootstrap,
        "initial_feature_warning": (
            bootstrap
            and first_mlip_search_pending(state)
            and str(model.get("framework", "mace")).lower() == "mace"
            and not model.get("dataset_version")
            and model.get("epoch") in (None, 0, "epoch0")
        ),
        "require_hull_before_first_mc": True,
        "model_references": {
            "model_path": main,
            "model_paths": models,
            "model_file_evidence": evidence,
        },
        "mc_policy": effective_mc_policy(config),
        "stage_profiles": effective_profiles,
        "phase_reference_checksums": reference_fingerprints,
        "diagnosis": {
            "phases": phase_counts,
            "Na_contents": sorted({str(b["x"]) for b in selected}),
            "small_supercell_only": small_supercell_only,
            "warnings": [
                "Relax must build a valid current-model hull before any MC; missing Na endpoints pauses the package"
            ]
            if bootstrap
            else [],
        },
        **(
            {
                "prepare_dft_on_remote": True,
                "bundled_dft_policy": {
                    "enabled": True,
                    "small_supercell_only": True,
                    "max_small_det_h": small_det_limit,
                    "max_dft_frames": target,
                    "selection_policy": "final_hull_gs_first_then_weighted_kmeans",
                },
            }
            if bundled_dft
            else {}
        ),
        "workload": {
            "relax_structure_tasks": len(structures),
            "mc_task_reference": reference,
            "mc_task_upper": upper,
            "mc_step_upper": bcount * (500 if bcount >= 10 else 100),
            "gpu_jobs_upper_by_wave": jobs_upper,
            "coordinator_jobs": 0,
            "cpu_control_jobs_upper": 5,
            "submission_policy": "phase_dependencies",
            "max_concurrent_jobs": max(jobs_upper),
            "relax_serial_seconds": sum(r["elapsed_seconds"] for r in timings)
            if all(r.get("elapsed_seconds") is not None for r in timings)
            else None,
            "note": "Scientific task counts differ from Slurm jobs/ntasks; actual continuation is feedback-dependent; no queue ETA.",
        },
        "estimated_relative_cost_upper": sum(r["cost"] for r in structures) + cost_mc,
        "seed": int((config.get("run") or {}).get("seed", 42)),
        "batch_sizes": {"relax_and_feature": relax_size, "deep_search": mc_size},
    }
    if adopted_relax:
        if set(adopted_relax["task_ids_by_structure"]) != {row["structure_id"] for row in structures}:
            raise ValueError("adopted_relax_structure_scope_changed")
        plan["adopted_relax"] = deepcopy(adopted_relax)
    plan["checksum"] = payload_checksum(plan)
    plan["bundle_id"] = "relax-mc-" + plan["checksum"].split(":")[-1][:16]
    future = relax_tasks(plan, config)
    adopted_ids = set((adopted_relax or {}).get("task_ids_by_structure", {}).values())
    existing = {
        r.get("task_key") for r in state.get("tasks") or [] if r.get("task_id") not in adopted_ids
    }
    if any(row["task_key"] in existing for row in future):
        raise ValueError(
            "recommended structures already have Relax tasks; do not duplicate the original pipeline"
        )
    return plan


def frozen_plan_matches(action, state):
    """Check the saved approval's scientific identity without constructing a plan."""
    preview = (action.get("parameters") or {}).get("relax_mc_preview") or {}
    if not preview.get("checksum") or not preview.get("bundle_id"):
        return False
    return (
        preview.get("config_version") == state.get("confirmed_config_version")
        and preview.get("model_version") == state.get("active_model_version")
        and preview.get("branch_ids") == action.get("target_ids")
        and preview.get("accepted_refresh") == action["parameters"].get("accepted_refresh")
        and preview["checksum"]
        == payload_checksum(
            {key: value for key, value in preview.items() if key not in {"checksum", "bundle_id"}}
        )
        and preview["bundle_id"] == "relax-mc-" + preview["checksum"].split(":")[-1][:16]
    )


def attach_preview(action, state, context, config):
    if (action.get("parameters") or {}).get("mode") != "relax_mc_inputs":
        return action
    result = deepcopy(action)
    config = context_config(config, context)
    params = action.get("parameters") or {}
    plan = diagnose(
        action.get("target_ids") or [],
        state,
        context["manager"],
        config,
        context.get("config_version") or state.get("confirmed_config_version"),
        max_concurrent_jobs=params.get("max_concurrent_jobs"),
        phase_references=context.get("phase_references"),
        accepted_refresh=params.get("accepted_refresh"),
        bundle_post_mc_dft=params.get("bundle_post_mc_dft"),
        max_dft_frames=params.get("max_dft_frames"),
        max_small_det_h=int(params.get("max_small_det_h", 6)),
        adopted_relax=context.get("adopted_relax"),
    )
    result.setdefault("parameters", {})["relax_mc_preview"] = plan
    result["budget"] = plan["estimated_relative_cost_upper"]
    result["expected_purpose"] = (
        f"一次打包Relax+最多三段MC；{len(plan['branch_ids'])}分支，GPU计算作业上限{sum(plan['workload']['gpu_jobs_upper_by_wave'])}个，CPU控制作业上限{plan['workload']['cpu_control_jobs_upper']}个；固定模型，人工上传提交。"
    )
    return result


def batch_facts(state):
    from phase_agent.analysis.feedback.review_recovery import externally_finished

    recovered = externally_finished(state)
    return [
        {
            **{
                key: deepcopy(row.get(key))
                for key in (
                    "bundle_id",
                    "status",
                    "model_version",
                    "branch_ids",
                    "workload",
                    "upload_archive",
                    "script_path",
                    "expected_results_archive",
                    "return_error",
                    "return_diagnostic",
                    "remote_diagnostics",
                    "driver_diagnostic",
                    "local_recovery",
                    "import_checksum",
                    "plan_checksum",
                    "result_summary",
                    "phase_analysis",
                )
            },
            "return_available": Path(row.get("expected_results_archive") or "").is_file(),
            **({"status": "external_completed_pending_verification",
                "ledger_status": row.get("status"), "script_path": None, "upload_archive": None}
               if row.get("bundle_id") in recovered else {}),
        }
        for row in list((state.get("relax_mc_batches") or {}).values())[-5:]
    ]
