"""Read-only approval cards and factual revision differences."""

from phase_agent.policies.file_approval import proposal_hash

LABELS = {
    "generate_branches": "生成候选结构",
    "prepare_local_batch_files": "准备计算输入",
    "select_dft_candidates": "补充 DFT 决策",
    "allocate_mc_bohb": "分配 MC 采样",
    "update_mlip": "准备模型微调",
    "adjust_strategy": "调整搜索策略",
    "check_convergence": "检查收敛",
    "pause_search": "暂停搜索",
}


def proposal_changes(record):
    proposal = record.get("agent_proposal") or {}
    history = record.get("feedback_history") or []
    previous = next(
        (
            item.get("prior_proposal")
            for item in reversed(history)
            if isinstance(item.get("prior_proposal"), dict)
        ),
        None,
    )
    if previous is None:
        return []
    changes = []
    old = previous.get("raw_action") or {}
    new = proposal.get("raw_action") or {}

    def compare(before, after, path):
        if before == after:
            return
        if isinstance(before, dict) and isinstance(after, dict):
            for key in sorted(set(before) | set(after)):
                compare(before.get(key), after.get(key), path + "." + key)
        else:
            changes.append({"field": path, "before": before, "after": after})

    for key in (
        "tool",
        "target_ids",
        "parameters",
        "budget",
        "reason",
        "expected_purpose",
    ):
        compare(old.get(key), new.get(key), key)
    return changes


def review_card(plan_id, record):
    from phase_agent.runtime.decision_visibility import team_review

    proposal = record.get("agent_proposal") or {}
    action = proposal.get("raw_action") or {}
    tool = action.get("tool") or proposal.get("recommended_action")
    params = action.get("parameters") or proposal.get("action_parameters") or {}
    preview = params.get("refresh_preview") or {}
    targets = action.get("target_ids") or []
    scope = f"已指定 {len(targets)} 个目标"
    if tool == "select_dft_candidates" and isinstance(params.get("decisions"), list):
        selected = [
            row
            for row in params["decisions"]
            if row.get("action") in {"DFT_SINGLE_POINT", "DFT_RELAX"}
        ]
        targets = list(dict.fromkeys(row["candidate_id"] for row in selected))
        single = sum(row["action"] == "DFT_SINGLE_POINT" for row in selected)
        relax = sum(row["action"] == "DFT_RELAX" for row in selected)
        scope = f"选中 {len(targets)} 个结构；DFT单点 {single} 个，结构优化 {relax} 个"
        retry_inputs = params.get("registered_retry_input_ids") or []
        if retry_inputs and params.get("prepare_inputs_after_approval"):
            scope += (
                f"；另含 {len(retry_inputs)} 个已登记重试，合计 {len(targets) + len(retry_inputs)} 个输入"
                "；重试预算不重复预留"
            )
    if tool == "generate_branches" and params.get("total_quota") is not None:
        scope = f"计划生成 {params['total_quota']} 个 branch，实际数量生成后核验"
    if preview:
        scope = f"首批刷新 {len(preview.get('candidates') or [])} 个结构；暂缓 {preview.get('deferred', '未记录')} 个"
        if "reused_results" in preview:
            scope += (
                f"；复用 {len(preview['reused_results'])} 条已完成结果，准备 {len(targets)} 个输入"
            )
        if "supplemental_relax_parameters" in params:
            scope = f"追加弛豫 {len(targets)} 个单点候选；首批结果保留"
    boundary = "完成本次动作后停止；后续新动作需另行审阅。"
    if tool in {"prepare_local_batch_files", "select_dft_candidates", "update_mlip"}:
        boundary = "完成本批输入准备后停止；提交超算属于后续操作。"
    if tool == "generate_branches" and params.get("module_execution_scope"):
        boundary = "生成并登记 branch，按已展示范围准备 Relax+MC 输入后停止；不提交超算。"
    if preview:
        boundary = "仅准备本次已展示目标的输入；回收后直接审阅新模型 branch 生成方案。"
        if "supplemental_relax_parameters" in params:
            boundary = "仅准备本批补充弛豫输入后停止；不提交计算，不自动延长或重试。"
    from phase_agent.runtime.chat_approval_rules import is_sensitive_proposal

    region_mode = tool == "generate_branches" and params.get("sampling_mode") == "region_adaptive"
    if region_mode:
        scope = f"重点区域 {len(params.get('regions') or [])} 个；新增branch数量生成后统计"
        if params.get("module_execution_scope"):
            boundary = (
                "生成并登记branch后，按已批准范围自动准备对应Relax+MC输入；不运行或提交超算。"
            )
        else:
            boundary = "仅生成并登记branch；后续Relax/MC输入需另行提案和审批，不运行或提交超算。"

    deferred = region_mode and not params.get("regions")
    if deferred:
        scope = "暂不新增branch，优先复用已有池"
        boundary = "仅确认暂缓新增；后续搜索输入需另行提案和审批，不计算或提交。"

    cost = proposal.get("estimated_cost")
    dft_preview = params.get("dft_input_preview") or params.get("dft_selection_preview") or {}
    preview_cost = dft_preview.get("relative_cost")
    if (
        tool == "select_dft_candidates"
        and isinstance(cost, dict)
        and cost.get("estimated_total_cost") == 0
        and type(preview_cost) in (int, float)
        and preview_cost > 0
    ):
        # Legacy recorded estimate omitted the frozen selection preview. Repair
        # presentation only; never rewrite the approved proposal or its hash.
        cost = {
            **cost,
            "estimated_total_cost": preview_cost,
            "workload": dft_preview.get("workload") or cost.get("workload"),
            "calibration": "validated DFT selection preview",
        }
    return {
        "plan_id": plan_id,
        "revision": record.get("revision", 0),
        "proposal_hash": proposal_hash(proposal),
        "title": "暂缓新增branch（复用已有池）"
        if deferred
        else "生成branch（按需）"
        if region_mode
        else "生成新模型刷新文件"
        if params.get("mode") == "model_refresh_inputs"
        else LABELS.get(tool, tool or "待审阅动作"),
        "purpose": proposal.get("expected_purpose") or proposal.get("reason") or "未记录",
        "reason": proposal.get("reason") or "未记录",
        "team_review": team_review(action),
        "scope": scope,
        "target_count": None if region_mode else len(targets),
        "region_count": len(params.get("regions") or []) if region_mode else None,
        "target_ids": targets,
        "estimated_cost": cost,
        "budget": action.get("budget"),
        "approval_boundary": boundary,
        "sensitive": is_sensitive_proposal(proposal),
        "evidence_refs": proposal.get("evidence_refs") or action.get("evidence_refs") or [],
        "changes": proposal_changes(record),
    }


def revision_lines(record):
    changes = proposal_changes(record)
    if not changes:
        return []
    import json
    from phase_agent.text_safety import clean

    def short(value):
        text = json.dumps(clean(value), ensure_ascii=False)
        return text if len(text) <= 100 else text[:97] + "…"

    return [
        "本次修改（旧值 → 新值）：",
        *[
            f"- {row['field']}：{short(row['before'])} → {short(row['after'])}"
            for row in changes[:8]
        ],
        "旧版批准不适用于新版方案。",
    ]
