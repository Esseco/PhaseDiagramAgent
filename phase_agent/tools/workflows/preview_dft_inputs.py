"""Validate a concrete DFT input plan before human approval."""

from copy import deepcopy
import math
from phase_agent.science.qbc.build_candidate_metrics import build_qbc_candidate_metrics
from phase_agent.agents.reliability.selection.dft_round_policy import (
    dft_task_limit,
)
from phase_agent.tools.workflows.validate_dft_agent_decisions import validate_dft_agent_decisions
from phase_agent.tools.budget.check_budget import history_only_dft

DFT_ACTIONS = {"DFT_RELAX", "DFT_SINGLE_POINT"}


def realized_dft_decisions(decisions, replaced, *, history_only, keep_replaced=False):
    actual, gaps = [], []
    for row in decisions:
        candidate_id = row.get("candidate_id")
        if candidate_id in replaced:
            if not keep_replaced:
                continue
        elif history_only and row.get("action") in DFT_ACTIONS:
            gaps.append(candidate_id)
            row = {**row, "action": "DEFER", "reason": "历史 DFT 无合格替代，本次暂缓"}
        actual.append(row)
    return actual, gaps


def stale_dft_preview(proposal):
    tool = proposal.get("recommended_action") or (proposal.get("raw_action") or {}).get("tool")
    if tool != "select_dft_candidates":
        return False
    params = (
        proposal.get("action_parameters")
        or (proposal.get("raw_action") or {}).get("parameters")
        or {}
    )
    preview = params.get("dft_input_preview")
    if not preview and params.get("prepare_inputs_after_approval") is True:
        # Scientific approval stores the validated selection separately from
        # the input batch, which can only be created after approval.
        preview = params.get("dft_selection_preview")
    preview = preview or {}
    replacements = params.get("history_replacements") or {}
    accounted_zero_tasks = preview.get("task_count") == 0 and bool(
        replacements.get("matches") or preview.get("history_coverage_gaps")
    )
    return preview.get("schema_version") != 2 or not (
        preview.get("selected_structures") or accounted_zero_tasks
    )


def preview_dft_inputs(action, state, config):
    decisions = (action.get("parameters") or {}).get("decisions")
    if (
        not isinstance(decisions, list)
        or not decisions
        or any(not isinstance(row, dict) for row in decisions)
    ):
        return None, "DFT 方案为空或格式无效；请重新提出具体结构优化方案。"
    original = [row for row in decisions if row.get("action") in DFT_ACTIONS]
    history = (action.get("parameters") or {}).get("history_replacements") or {}
    matches = history.get("matches") or []
    replaced = {row.get("candidate_id") for row in matches if isinstance(row, dict)}
    if replaced - {row.get("candidate_id") for row in original}:
        return None, "历史 DFT 替换与选点不一致。"
    history_only = history_only_dft(config)
    actual_decisions, gaps = realized_dft_decisions(decisions, replaced, history_only=history_only)
    selected = [row for row in actual_decisions if row.get("action") in DFT_ACTIONS]
    if not original:
        return None, "未选择实际 DFT 结构；不能生成输入文件。"
    from phase_agent.tools.workflows.create_dft_selection_handler import (
        registered_retry_input_ids,
        static_ediff_per_atom,
    )

    from phase_agent.tools.workflows.post_mc_dft_policy import require_sampled_frames

    try:
        require_sampled_frames(action, state)
        retry_inputs = registered_retry_input_ids(action, state)
        static_ediff_per_atom(action.get("parameters") or {})
    except ValueError as error:
        return None, str(error)
    if history_only and retry_inputs:
        return None, "仅使用历史 DFT 的项目不生成重算输入。"
    try:
        max_tasks = dft_task_limit(config)
    except ValueError as error:
        return None, f"DFT 数量配置无效：{error}"
    if len(selected) > max_tasks:
        return None, (
            f"本次 DFT 选点超过上限（单点与优化合计最多 {max_tasks} 个，"
            f"本次 {len(selected)} 个），请按需要减少选点后重新预览。"
        )
    qbc = deepcopy(config.get("qbc") or {})
    qbc["selection_policy"] = deepcopy((config.get("dft") or {}).get("selection") or {})
    qbc["budget_limits"] = deepcopy(config.get("budgets") or {})
    if history_only:
        # Keep uncertainty evidence, but defer points whose new calculations are disabled.
        qbc.pop("extreme_uncertainty", None)
    from phase_agent.tools.workflows.create_dft_selection_handler import _state_candidates

    candidates = _state_candidates(state, None, {})
    candidate_map = {row.get("candidate_id"): row for row in candidates}
    selected_rows = [candidate_map.get(row.get("candidate_id")) or {} for row in selected]
    available_phases = {row.get("phase") for row in candidates if row.get("phase")}
    selected_phases = {row.get("phase") for row in selected_rows if row.get("phase")}
    warnings = []
    if gaps:
        warnings.append(f"{len(gaps)} 个候选缺少合格历史 DFT，本轮暂缓。")
    if available_phases - selected_phases:
        warnings.append(
            "未覆盖相："
            + "、".join(sorted(available_phases - selected_phases))
            + "；请核对LLM取舍理由。"
        )
    metrics = build_qbc_candidate_metrics(candidates)["metrics"]
    try:
        validation = validate_dft_agent_decisions(
            {"decisions": actual_decisions, "source": action.get("decision_source", "llm_agent")},
            metrics,
            state,
            config=qbc,
            config_version=state.get("confirmed_config_version"),
            remaining_budget=float("inf"),
            require_all_ground_states=not history_only,
        )
    except (KeyError, TypeError, ValueError) as error:
        return None, f"DFT 成本或筛选配置不完整：{error}"
    warnings.extend(
        reason
        for row in validation.get("accepted") or []
        for reason in row.get("budget_warnings") or []
    )
    accepted = [
        row for row in validation["accepted"] if row["action"] in {"DFT_RELAX", "DFT_SINGLE_POINT"}
    ]
    relax_rejected = [
        row
        for row in validation["rejected"]
        if row.get("reason") == "dft_relax_reserved_for_limited_geometry_checks"
    ]
    if relax_rejected:
        fraction = float(qbc["selection_policy"].get("max_relax_fraction", 0.10))
        return None, (
            f"当前配置只允许最多 {fraction:.0%} 的 DFT 候选做结构优化，"
            f"本次 {len(selected)} 个优化候选中 {len(relax_rejected)} 个被限制。"
            "请按单点优先策略重新分配，不能自动转换计算类型。未生成任务。"
        )
    if not validation["valid"] or validation["rejected"] or len(accepted) != len(selected):
        return None, "DFT 方案未通过筛选/预算校验，需修订后再批准：" + str(
            validation.get("errors") or validation.get("rejected")
        )
    from phase_agent.tools.workflows.dft_coverage_review import coverage_errors

    from phase_agent.tools.workflows.validate_dft_agent_decisions import (
        _is_direct_recovery_selection,
    )

    from phase_agent.evidence.unknown_gs_dft import is_authorized_unknown_gs_scope

    selected_ids = {row["candidate_id"] for row in original}
    unknown_gs_scope = is_authorized_unknown_gs_scope(state, decisions)
    missing_review = (
        []
        if _is_direct_recovery_selection(state, selected_ids) or unknown_gs_scope
        else coverage_errors(action, candidates)
    )
    if missing_review:
        return None, "DFT 的 D/H 独立疑点未完整审阅；增加或替换代表，或明确暂缓理由：" + "; ".join(
            missing_review
        )
    total = sum(row["relative_cost"] for row in accepted)
    if not math.isfinite(total) or total < 0 or (total == 0 and not (replaced or gaps)):
        return None, "DFT 成本尚未确定，不能以零成本批准。"
    return {
        "schema_version": 2,
        "ground_state_policy": "defer_unmatched_history_v1" if history_only else "all_eligible_gs_v1",
        **({"history_coverage_gaps": gaps} if history_only else {}),
        "task_count": len(accepted),
        "registered_retry_input_ids": retry_inputs,
        "total_input_task_count": len(accepted) + len(retry_inputs),
        "relative_cost": total,
        "warnings": warnings,
        "workload": [
            {
                "stage": stage,
                "tasks": sum(row["action"] == name for row in accepted),
                "initial_cost": sum(
                    row["relative_cost"] for row in accepted if row["action"] == name
                ),
            }
            for name, stage in (
                ("DFT_SINGLE_POINT", "dft_single_point"),
                ("DFT_RELAX", "dft_relax"),
            )
            if any(row["action"] == name for row in accepted)
        ],
        "single_point_count": sum(row["action"] == "DFT_SINGLE_POINT" for row in accepted),
        "relax_count": sum(row["action"] == "DFT_RELAX" for row in accepted),
        "candidate_ids": [row["candidate_id"] for row in accepted],
        "candidate_costs": {row["candidate_id"]: row["relative_cost"] for row in accepted},
        "selected_structures": [
            {
                "candidate_id": row.get("candidate_id"),
                "x_Na_per_O2": row.get("x_Na_per_O2"),
                "phase": row.get("phase"),
                "ehull": row.get("predicted_Ehull"),
                "ehull_unit": "eV/atom",
            }
            for row in selected_rows
        ],
        "qbc_available_count": sum(
            not str((row.get("qbc") or {}).get("status", "")).startswith(("not_", "failed"))
            and any(
                isinstance((row.get("qbc") or {}).get(key), (int, float))
                for key in ("f_std_max", "force_max_atom_disagreement", "energy_per_atom_std")
            )
            for row in selected_rows
        ),
        "reasons": [row.get("reason") for row in selected],
        "calculation_type": "单点/结构优化",
    }, None
