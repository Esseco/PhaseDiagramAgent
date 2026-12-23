"""Round-scoped evidence for the decision after DFT recovery, not a retrain rule."""

import math

from phase_agent.evidence.dft_failure_policy import TECHNICAL_FAILURES, failure_kind, needs_failure_review
from phase_agent.evidence.dft_round_status import dft_recovery_rounds
from phase_agent.analysis.feedback.dft_comparison_tables import (
    build_comparison_tables,
    comparison_metrics,
)


def _sampling_coverage(state, tasks, row, eligible):
    """Compare intended phase/composition groups with usable labels in this round."""
    from fractions import Fraction

    branches = {b["branch_id"]: b for b in state.get("branch_candidates") or []
                if isinstance(b, dict) and b.get("branch_id")}
    usable = {r.get("task_id") for r in eligible}
    expected, retained, unknown = set(), set(), []
    for tid in row["recovered_task_ids"]:
        branch = branches.get(tasks[tid].get("branch_id")) or {}
        phase = branch.get("P")
        try:
            counts = [(el, Fraction(str(n))) for el, n in sorted(branch["composition"].items()) if n]
            total = sum(n for _, n in counts)
            if not phase or total <= 0 or any(n < 0 for _, n in counts):
                raise ValueError
        except (KeyError, AttributeError, ValueError, TypeError, ZeroDivisionError):
            unknown.append(tid)
            continue
        key = (str(phase), tuple((el, str(n / total)) for el, n in counts if n))
        expected.add(key)
        if tid in usable:
            retained.add(key)
    return {"expected_groups": len(expected), "retained_groups": len(retained),
            "missing_groups": [{"phase": p, "atomic_fractions": dict(c)}
                               for p, c in sorted(expected - retained)],
            "unknown_task_ids": sorted(unknown)}


def post_dft_assessment(state, config=None):
    if any(
        task.get("stage") in {"dft_single_point", "dft_relax"}
        and task.get("status")
        in {"pending", "running", "submitted", "unknown", "submission_unknown"}
        for task in state.get("tasks") or []
    ):
        return None
    config = config or {}
    model = config.get("mlip") or {}
    version = state.get("active_model_version") or model.get("version") or model.get("name")
    consumed = set(state.get("post_dft_decided_rounds") or [])
    rounds = [
        row
        for row in dft_recovery_rounds(state, by_upload=True)
        if row["recovered_tasks"]
        and not row["pending_task_ids"]
        and not row["waived_task_ids"]
        and row["resolved_tasks"] == row["expected_tasks"]
        and row["scope_key"] not in consumed
        and not consumed.intersection(row.get("group_keys", []))
        and (not version or row["scope"].get("model_version") == version)
    ]
    if not rounds:
        return None
    row = rounds[-1]
    ids = set(row["recovered_task_ids"]) | set(row["cancelled_task_ids"])
    successful = set(row["successful_task_ids"])
    records = [
        item for item in state.get("dft_dataset_records") or [] if item.get("task_id") in successful
    ]
    comparisons = [
        item for item in state.get("dft_mlip_comparisons") or [] if item.get("task_id") in successful
    ]
    energies, forces = build_comparison_tables(records, comparisons, round_name=row["scope_key"])
    metrics = comparison_metrics(energies, forces, row["scope"])

    # Task/record labels describe this DFT round. Use a verified snapshot only
    # for older tasks lacking a selection label, never the union of past models.
    tasks = {t["task_id"]: t for t in state.get("tasks") or [] if t.get("task_id") in ids}
    labelled = {}
    sampling_conflict = None
    for item in [*tasks.values(), *records]:
        if type(item.get("is_ground_state")) is bool or item.get("selection_mode") in {
            "phase_diagram_gs", "direct", "weighted_kmeans_pp",
        }:
            is_gs = (
                item.get("is_ground_state") is True
                or item.get("selection_mode") == "phase_diagram_gs"
            )
            if labelled.setdefault(item["task_id"], is_gs) != is_gs:
                sampling_conflict = "conflicting_ground_state_labels"
    gs_ids = {tid for tid, is_gs in labelled.items() if is_gs}
    unlabeled = {
        tid: task["input_structure_sha256"]
        for tid, task in tasks.items()
        if tid not in labelled and task.get("input_structure_sha256")
    }
    if unlabeled:
        from phase_agent.tools.workflows.post_mc_dft_policy import (
            SamplingConflict,
            current_sampling,
        )

        try:
            sampling = current_sampling(state)
        except SamplingConflict as error:
            sampling, sampling_conflict = None, str(error)
        if sampling and sampling["model_version"] == row["scope"].get("model_version"):
            gs_hashes = {
                item["structure_sha256"]
                for item in sampling["selected"]
                if item.get("selection_mode") == "phase_diagram_gs"
            }
            selected = {item["structure_sha256"] for item in sampling["selected"]}
            for tid, sha in unlabeled.items():
                if sha not in selected:
                    continue
                labelled[tid] = sha in gs_hashes
                if labelled[tid]:
                    gs_ids.add(tid)
    gs_records = [item for item in records if item.get("task_id") in gs_ids]
    gs_comparisons = [item for item in comparisons if item.get("task_id") in gs_ids]
    sample_records = [item for item in records if item.get("task_id") not in gs_ids]
    sample_comparisons = [item for item in comparisons if item.get("task_id") not in gs_ids]
    gs_e, gs_f = build_comparison_tables(
        gs_records, gs_comparisons, round_name=row["scope_key"] + ":GS"
    )
    sample_e, sample_f = build_comparison_tables(
        sample_records, sample_comparisons, round_name=row["scope_key"] + ":sample"
    )
    gs_metrics = comparison_metrics(gs_e, gs_f, row["scope"])
    sample_metrics = comparison_metrics(sample_e, sample_f, row["scope"])
    gs_paired = sum(item.get("comparison_status") == "completed" for item in gs_e)
    sample_paired = sum(item.get("comparison_status") == "completed" for item in sample_e)
    eligible = [
        item
        for item in records
        if item.get("status") == "completed"
        and item.get("converged") is True
        and item.get("checks_passed") is True
        and item.get("training_ready") is True
    ]
    paired = sum(item.get("comparison_status") == "completed" for item in energies)
    from phase_agent.policies.workflow_policy import settings

    minimum = settings(config)["finetune_min_new_dft"]
    from phase_agent.science.dft.spin_acceptance import spin_standard_passed

    excluded = set(row["failed_task_ids"]) | set(row["cancelled_task_ids"])
    untrained_valid_ids = {
        item.get("task_id") or item.get("structure_id")
        for item in state.get("dft_dataset_records") or []
        if isinstance(item, dict)
        and item.get("status") == "completed"
        and item.get("converged") is True
        and item.get("checks_passed") is True
        and item.get("training_ready") is True
        and item.get("task_id") not in excluded
        and spin_standard_passed(item)
        and (not version or item.get("model_version") == version)
    } - {None}
    from phase_agent.analysis.convergence.check_global_convergence import feedback_rules

    conv = feedback_rules(config.get("convergence") or {})
    energy_tol = float(conv["final_energy_mae_tolerance"])
    force_tol = float(conv["final_force_rmse_tolerance"])
    gs_energy_tol = float(conv.get("ground_state_energy_mae_tolerance", energy_tol))
    gs_force_tol = float(conv.get("ground_state_force_rmse_tolerance", force_tol))

    def _metric_val(metric_dict, name, stat):
        entry = (metric_dict or {}).get(name)
        return entry.get(stat) if isinstance(entry, dict) else None

    gs_e_mae = _metric_val(gs_metrics, "energy_per_atom", "mae")
    gs_f_rmse = _metric_val(gs_metrics, "forces", "rmse")
    sample_e_mae = _metric_val(sample_metrics, "energy_per_atom", "mae")
    sample_f_rmse = _metric_val(sample_metrics, "forces", "rmse")
    gs_error_high = bool(
        (gs_e_mae is not None and gs_e_mae >= gs_energy_tol)
        or (gs_f_rmse is not None and gs_f_rmse >= gs_force_tol)
    )
    sample_error_high = bool(
        (sample_e_mae is not None and sample_e_mae >= energy_tol)
        or (sample_f_rmse is not None and sample_f_rmse >= force_tol)
    )
    untrained_count = len(untrained_valid_ids)
    data_sufficient = untrained_count >= minimum
    kinds = {tid: failure_kind(tasks[tid]) for tid in row["failed_task_ids"]}
    high_loss = needs_failure_review(row["failed_tasks"], row["recovered_tasks"])
    failure_review = any(kind not in TECHNICAL_FAILURES for kind in kinds.values())
    role_review = any(labelled.get(tid) is not False for tid in kinds)
    ordinary_failures = sorted(tid for tid in row["failed_task_ids"] if labelled.get(tid) is False)
    gs_complete = (
        gs_paired > 0 and gs_paired == len(gs_ids)
        and {item["task_id"] for item in gs_e if item["comparison_status"] == "completed"} == gs_ids
        and all(value is not None and math.isfinite(value) for value in (gs_e_mae, gs_f_rmse))
        and not sampling_conflict
    )
    gs_only_mode = bool(conv.get("gs_only_convergence_mode", True))
    gs_converged = gs_complete and gs_e_mae < gs_energy_tol and gs_f_rmse < gs_force_tol
    if high_loss or failure_review or role_review or not gs_complete:
        route_hint = "review"
    elif gs_error_high or (sample_error_high and not gs_only_mode):
        route_hint = "finetune" if data_sufficient else "accumulate_dft_or_explore"
    elif gs_converged and (gs_only_mode or (
        sample_f_rmse is not None and sample_f_rmse < force_tol
        and sample_e_mae is not None and sample_e_mae < energy_tol
    )):
        route_hint = "explore_or_converge"
    else:
        route_hint = "accumulate_dft_or_explore"
    from phase_agent.analysis.phase.mp_global_ehull import (
        compute_gs_global_dft_ehull,
        reference_entries,
    )

    elements = {el for rec in gs_records for el in (rec.get("composition") or {})}
    competing_entries, reference_status = reference_entries(state, config, elements)
    gs_global_dft_ehull = (
        {**compute_gs_global_dft_ehull(gs_records, competing_entries),
         "reference_scope": reference_status}
        if competing_entries and gs_records
        else {"status": "no_gs_dft_records", "reference_scope": reference_status}
        if not gs_records else reference_status
    )
    export = next(
        (
            item
            for item in (state.get("dft_result_exports") or {}).values()
            if item.get("round_scope") == row["scope"]
        ),
        {},
    )
    return {
        **row,
        "status": "evaluated" if eligible and paired == len(eligible) else "evaluation_incomplete",
        "parity_plots": export.get("parity_plots") or {},
        "remote_finetune_jobs": [
            {
                key: job.get(key)
                for key in (
                    "directory",
                    "status",
                    "original_model_version",
                    "submitted",
                    "activated",
                )
            }
            for job in (state.get("remote_finetune_jobs") or {}).values()
        ],
        "eligible_structures": len(eligible),
        "untrained_valid_dft_count": untrained_count,
        "post_dft_decision_signals": {
            "energy_mae_tolerance": energy_tol,
            "force_rmse_tolerance": force_tol,
            "gs_energy_mae_tolerance": gs_energy_tol,
            "gs_force_rmse_tolerance": gs_force_tol,
            "gs_energy_mae": gs_e_mae,
            "gs_force_rmse": gs_f_rmse,
            "sample_energy_mae": sample_e_mae,
            "sample_force_rmse": sample_f_rmse,
            "gs_error_high": gs_error_high,
            "sample_error_high": sample_error_high,
            "gs_converged": gs_converged,
            "gs_only_convergence_mode": gs_only_mode,
            "data_sufficient_for_finetune": data_sufficient,
            "gs_complete": gs_complete,
            "recommended_route_hint": route_hint,
            "convergence_rule": "基态误差均低于阈值后检查覆盖、稳定性和独立终验，不直接判定全局收敛。",
        },
        "failure_review": {
            "requires_diagnosis": failure_review,
            "failure_kinds": kinds,
            "coverage_review": high_loss,
            "sampling_coverage": _sampling_coverage(state, tasks, row, eligible) if high_loss else None,
            "role_review": role_review,
            "ordinary_failed_ids": ordinary_failures,
            "failure_fraction": row["failed_tasks"] / row["recovered_tasks"]
            if row["recovered_tasks"]
            else None,
            "majority_failed": row["failed_tasks"] > row["recovered_tasks"] * 0.5,
            "instruction": "仅自动排除原因明确的普通失败。未知原因、磁性、基态或身份不明需复核。失败率达到20%另查采样覆盖。",
        },
        "paired_structures": paired,
        "metrics": metrics,
        "gs_expected_structures": len(gs_ids),
        "gs_paired_structures": gs_paired,
        **({"gs_sampling_conflict": sampling_conflict} if sampling_conflict else {}),
        "gs_metrics": gs_metrics,
        "gs_global_dft_ehull": gs_global_dft_ehull,
        "sample_paired_structures": sample_paired,
        "sample_metrics": sample_metrics,
        "minimum_new_dft_records": minimum,
        "mlip_phase_diagram": {
            key: ((state.get("phase_diagrams") or {}).get("mlip") or {}).get(key)
            for key in (
                "status",
                "version",
                "model_version",
                "excluded_structures",
                "reason",
                "csv_path",
            )
        },
        "finetune_enabled": (config.get("mlip_finetune") or {}).get("enabled") is True,
        "decision_requirement": "基态全部配对、误差超标且数据充足时准备微调。基态不完整或失败超限时复核，误差达标后仍需检查覆盖和终验。",
        "instruction": "只处理未决的科学问题。区分预算暂停和收敛，不重复派发已计算任务。",
    }
