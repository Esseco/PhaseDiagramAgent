from phase_agent.runtime.decision_visibility import decision_summary, render_decision_card


def test_projection_preserves_declared_tradeoffs_without_inventing():
    action = {"tool": "select_dft_candidates", "reason": "近凸包缺少DFT", "post_dft_review": {
        "finetune_assessment": "暂缓微调"}, "evidence_refs": ["report-1"]}
    result = decision_summary(action)
    assert result["recommendation"] == "补充 DFT"
    assert result["assessments"] == {"微调取舍": "暂缓微调"}
    assert result["alternatives"] == []


def test_card_is_short_escaped_and_details_collapsed():
    state = {"pending_execution_policies": {"p": {"agent_proposal": {"raw_action": {
        "tool": "generate_branches", "reason": "<script>bad</script>",
        "evidence_refs": ["report-1"]}}}}}
    text = render_decision_card(state)
    assert "<script>" not in text and "&lt;script&gt;" in text
    assert "待批准，尚未执行" in text
    assert "<details>" in text and "<details open" not in text
    assert "暂无唯一" in render_decision_card({})


def test_pending_chat_card_and_queue_preserve_independent_views_and_authority():
    from copy import deepcopy

    from phase_agent.runtime.concise_dialogue import approval_reply, concise_body
    from phase_agent.runtime.interaction_reports import short_reply
    from phase_agent.runtime.review_presentation import review_card

    action = {
        "tool": "select_dft_candidates",
        "reason": "暂缓扩展，优先核验",
        "_decision_team": {
            "backend": "codex_native",
            "advice": [
                {"role": "reliability", "recommendation": "dft", "assessment": "近凸包误差偏高"},
                {
                    "role": "exploration",
                    "recommendation": "explore",
                    "assessment": "边界缺样\n<候选>" + "长" * 160,
                },
            ],
            "rationale": "误差可翻转排序，补边界的收益较低",
        },
        "_simulation_plan": {"checks": ["核对回传数", "核对结构"]},
    }
    record = {"agent_proposal": {"recommended_action": action["tool"], "raw_action": action}}
    state = {"pending_execution_policies": {"p": record}}
    before = deepcopy(state)
    queue = review_card("p", record)
    chat = short_reply(concise_body(approval_reply(record["agent_proposal"], state), state))
    panel = render_decision_card(state)
    for view in (chat, panel, str(queue)):
        for statement in (
            "扩展搜索",
            "边界缺样",
            "补充 DFT",
            "近凸包误差偏高",
            "误差可翻转排序",
            "计划核对",
            "核对回传数",
        ):
            assert statement in view
        assert "长" * 100 not in view
        assert "已通过" not in view
    assert "<候选>" not in panel and "&lt;候选&gt;" in panel
    assert "确认范围：" in chat and "尚未执行" in panel
    assert state == before


def test_only_report_recorded_advice_and_distinguish_preflight_from_execution():
    action = {
        "tool": "generate_branches",
        "reason": "补齐空缺区域",
        "_decision_team": {
            "advice": [
                None,
                {"role": "other", "recommendation": "dft", "assessment": "不应出现"},
                {"role": "exploration", "recommendation": "explore", "assessment": "边界稀疏"},
            ]
        },
        "_simulation_program": {"status": "passed", "checks": ["check_scope"]},
    }
    review = str(decision_summary(action)["team_review"])
    assert "边界稀疏" in review and "补齐空缺区域" in review
    assert "可靠性" not in review and "不应出现" not in review
    assert "预检通过" in review and "尚未执行" in review
    assert not decision_summary({"tool": "generate_branches"}).get("team_review")
