"""Read-only projection of stated scientific decisions, never inferred reasoning."""

NAMES = {
    "generate_branches": "生成初始结构或扩展搜索",
    "select_dft_candidates": "补充 DFT",
    "update_mlip": "准备微调方案",
    "allocate_mc_bohb": "分配 MC 搜索",
    "prepare_local_batch_files": "准备计算输入",
    "check_convergence": "检查收敛",
    "pause_search": "暂停搜索",
    "adjust_strategy": "修订策略",
}


def team_review(action):
    """Summarize existing opinions for pending review, without inferring agreement."""
    team = action.get("_decision_team")
    if not isinstance(team, dict) or not isinstance(team.get("advice"), list):
        return {}
    roles = {"exploration": "探索建议", "reliability": "可靠性建议"}
    names = {
        "explore": "扩展搜索",
        "deepen": "加深搜索",
        "dft": "补充 DFT",
        "finetune": "微调模型",
        "validate": "核验模型",
        "defer": "暂缓",
        "insufficient_evidence": "证据不足",
    }

    def brief(value, limit=72):
        line = " ".join(str(value).split())
        return line if len(line) <= limit else line[:limit] + "…"

    review = {}
    for row in team["advice"]:
        if not isinstance(row, dict):
            continue
        label = roles.get(str(row.get("role")))
        choice = names.get(str(row.get("recommendation")))
        if label and choice and row.get("assessment"):
            review[label] = choice + "。" + brief(row["assessment"])
    if not review:
        return {}
    rationale = (
        team.get("rationale")
        or (action.get("scientific_decision") or {}).get("rationale")
        or action.get("reason")
    )
    if rationale:
        review["决策取舍"] = brief(rationale, 160)
    checks = (action.get("_simulation_plan") or {}).get("checks")
    if isinstance(checks, list) and checks:
        review["执行检查"] = f"计划核对 {len(checks)} 项，首项为{brief(checks[0])}。尚未执行。"
    elif (action.get("_simulation_program") or {}).get("status") == "passed":
        review["执行检查"] = "程序预检通过，尚未执行。"
    return review


def decision_summary(action):
    if not isinstance(action, dict) or not (action.get("tool") or action.get("action_type")):
        return {}
    tool = action.get("tool") or action.get("action_type")
    budget = action.get("round_budget_review") or {}
    dft = action.get("post_dft_review") or {}
    scientific = action.get("scientific_decision") or {}
    return {
        "tool": tool,
        "recommendation": NAMES.get(tool, tool),
        "team_review": team_review(action),
        "reason": action.get("reason") or budget.get("reason") or "方案未登记判断理由",
        "assessments": {
            name: dft[key]
            for name, key in (
                ("微调取舍", "finetune_assessment"),
                ("补DFT取舍", "dft_assessment"),
                ("搜索取舍", "search_assessment"),
                ("收敛判断", "convergence_assessment"),
                ("数据局限", "limitations"),
            )
            if dft.get(key)
        },
        "scientific_decision": scientific,
        "research_plan": action.get("research_plan") or {},
        "alternatives": scientific.get("alternatives") or budget.get("alternatives") or [],
        "uncertainty": budget.get("uncertainty") or "",
        "evidence_refs": action.get("evidence_refs") or [],
    }


def pending_decision(state):
    from phase_agent.runtime.pending_plan_state import visible_pending

    records = list(visible_pending(state).values())
    if len(records) != 1:
        return {}
    proposal = records[0].get("agent_proposal") or {}
    action = proposal.get("raw_action") or {}
    summary = decision_summary(action)
    if not summary:
        return {}
    summary["strategic_review"] = proposal.get("strategic_review") or {}
    summary["simulation_plan"] = (
        proposal.get("simulation_plan") or action.get("_simulation_plan") or {}
    )
    return summary


def render_decision_card(state):
    from html import escape
    import json

    decision = pending_decision(state)
    if not decision:
        return "<p>暂无唯一待审批科学方案。</p>"
    reason = str(decision["reason"])
    brief = reason if len(reason) <= 180 else reason[:180] + "…"
    detail = {
        k: v
        for k, v in decision.items()
        if k
        in {
            "assessments",
            "alternatives",
            "uncertainty",
            "evidence_refs",
            "scientific_decision",
            "research_plan",
        }
        and v
    }
    if brief != reason:
        detail["完整理由"] = reason
    review = decision.get("strategic_review") or {}
    waiting_direction = review.get("status") == "awaiting_human_input"
    if decision.get("simulation_plan"):
        detail["Simulation 执行计划"] = decision["simulation_plan"]
    review_lines = decision["team_review"]
    if "决策取舍" in review_lines:
        detail["完整理由"] = reason
    return (
        "<p><b>推荐：</b>"
        + escape(str(decision["recommendation"]))
        + "</p>"
        + "".join(
            f"<p><b>{label}：</b>{escape(value)}</p>" for label, value in review_lines.items()
        )
        + ("" if "决策取舍" in review_lines else "<p><b>原因：</b>" + escape(brief) + "</p>")
        + (
            "<p><b>状态：</b>待审阅研究方向；可提出建议。接受方向后还需单独批准执行。</p>"
            if waiting_direction
            else "<p><b>状态：</b>待批准，尚未执行。</p>"
        )
        + (
            '<p style="color:#616161"><b>Simulation：</b>执行计划已冻结，批准后按方案执行并检查结果。</p>'
            if decision.get("simulation_plan") and "执行检查" not in review_lines
            else ""
        )
        + (
            "<details><summary>备选取舍与依据</summary><pre>"
            + escape(json.dumps(detail, ensure_ascii=False, indent=2))
            + "</pre></details>"
            if detail
            else ""
        )
    )
