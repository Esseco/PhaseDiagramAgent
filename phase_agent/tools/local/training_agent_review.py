"""Scientific choice precedes human execution approval."""

from copy import deepcopy

REVIEW_POLICY = "trained_model_switch_v4"


def _first_refresh(state, candidate, manager, snapshot, config):
    """Preview the normal first wave without activating the candidate or reserving tasks."""
    if (
        manager is None
        or not snapshot
        or not config
        or candidate.get("status") != "validated_candidate"
        or candidate.get("old_model_version") != state.get("active_model_version")
        or (state.get("extrapolation_recovery_cycle") or {}).get("status") == "awaiting_reviewed_dft_labels"
        or "prepare_local_batch_files" not in snapshot["config"]["agent"]["allowed_tools"]
    ):
        return None
    from phase_agent.persistence.models.require_structure_refresh import require_structure_refresh
    from phase_agent.tools.workflows.model_refresh_state import refresh_preview, first_refresh_scope

    model = candidate["model"]
    view = dict(
        state,
        active_model=model,
        active_model_version=model["version"],
        upload_layout=deepcopy(state.get("upload_layout") or {}),
        mlip_feedback_baselines=dict(state.get("mlip_feedback_baselines") or {}),
    )
    require_structure_refresh(view, candidate["old_model_version"], model["version"])
    config = {**config, "mlip": {**(config.get("mlip") or {}), **model}}
    plan = refresh_preview(view, manager, config)
    if not plan.get("coverage_gaps") and not plan.get("maximum_supplemental_count"):
        return first_refresh_scope(plan, snapshot)


def review_training_choice(
    state, waits, agent_client, *, state_path=None, user_message=None, revise_approved=False,
    manager=None, snapshot=None, config=None,
):
    from phase_agent.policies.recovery_transition import RETURN_NOTICES

    feedback = str(user_message or "").strip()
    if feedback.lower().rstrip("。.!！") in RETURN_NOTICES | {
        "继续", "继续原运行", "同意", "拒绝", "continue", "approve", "reject"
    }:
        feedback = ""
    for handoff in waits:
        if handoff.get("stage") not in {
            "awaiting_activation_approval",
            "awaiting_direction_approval",
            "execution_plan_ready",
            "execution_plan_approved",
        } or handoff.get("evidence_type") not in {
            "grouped_cross_validation_review",
            "heldout_test_review",
        }:
            continue
        version = handoff["candidate_model_version"]
        candidate = state["candidate_models"][version]
        review = candidate.get("agent_review")
        if review and review.get("followup_result") and not feedback:
            handoff.update(
                stage="followup_completed", direction_status=review["followup_result"]["status"]
            )
            for job in state.get("remote_finetune_jobs", {}).values():
                if (job.get("training_handoff") or {}).get("candidate_model_version") == version:
                    job["training_handoff"] = deepcopy(handoff)
            continue
        revised = bool(
            review
            and (feedback and review.get("user_feedback") != feedback)
            and (revise_approved or handoff.get("direction_status") not in {"approved", "rejected"})
        )
        if revised:
            candidate.setdefault("superseded_agent_reviews", []).append(deepcopy(review))
            candidate.pop("agent_review", None)
            handoff.pop("direction_status", None)
            handoff.pop("direction_proposal", None)
            review = None
        if (
            review
            and review.get("choice") != "activate"
            and not isinstance(review.get("followup_action"), dict)
        ):
            review = None  # Older direction-only records need a concrete plan.
        if not review:
            review = {
                "choice": "activate",
                "review_policy": REVIEW_POLICY,
                "user_feedback": feedback,
                "reason": "训练成功回收，按已确认流程申请进入下一 epoch：切换新模型，再刷新已有结构与凸包。"
                + (
                    "同帧比较覆盖不完整，具体范围和限制见本轮报告。"
                    if (candidate.get("validation") or {}).get("checks", {}).get("fully_matched")
                    is False
                    else ""
                ),
                "alternatives": "DFT补采样与独立误差验收由后续搜索评估，不重复选择是否切换。",
                "followup_action": None,
            }
            if not feedback:
                try:
                    scope = _first_refresh(state, candidate, manager, snapshot, config)
                except (OSError, KeyError, TypeError, ValueError):
                    scope = None  # Incomplete evidence keeps the separate refresh review.
                if scope:
                    review["first_refresh"] = scope
            candidate["agent_review"] = review
        first = review.get("first_refresh") if review["choice"] == "activate" else None
        proposal = {
            **({"first_refresh": first} if first else {}),
            "direction": review["choice"],
            "review_policy": review.get("review_policy"),
            "user_feedback": review.get("user_feedback", ""),
            "candidate_model_version": version,
            "training_fingerprint": handoff.get("training_fingerprint"),
            "review_sha256": handoff.get("review_sha256"),
            "reason": review["reason"],
            "alternatives": deepcopy(review["alternatives"]),
            "plan": "switch_model"
            if review["choice"] == "activate"
            else deepcopy(review["followup_action"]),
        }
        handoff["direction_proposal"] = proposal
        handoff.setdefault("direction_status", "awaiting_approval")
        if state_path:
            from phase_agent.graphs.recovery.direction_review_graph import direction_checkpoint

            checkpoint = direction_checkpoint(state_path, proposal)
            handoff["direction_status"] = checkpoint.get("status", "awaiting_approval")
        if review["choice"] == "activate":
            handoff["stage"] = "awaiting_activation_approval"
            handoff["reason"] = (
                "结果：本轮微调分析已完成。"
                + review["reason"][:350]
                + (
                    f"\n本轮微调结果报告：`{handoff['training_report_path']}`。"
                    if handoff.get("training_report_path")
                    else ""
                )
                + f"\n下一步：是否进入 {handoff.get('next_epoch') or '下一 epoch'}？回复‘同意’切换到 {version}，或‘拒绝’保留当前模型。"
                + (
                    f"\n审批范围：切换模型并准备首批 {first['count']} 个结构的本地刷新输入"
                    f"（弛豫 {first['relax']} 个，其余单点，预计相对成本上限 {first['cost']:.6g}）。"
                    "不提交计算，范围变化或追加任务另审。"
                    if first else "切换后另审结构刷新范围和成本。"
                )
            )
        else:
            approved = handoff.get("direction_status") == "approved"
            rejected = handoff.get("direction_status") == "rejected"
            plan = review["followup_action"]
            plan_text = (
                "\n具体方案："
                + str(plan.get("expected_purpose") or plan.get("reason"))[:140]
                + f"；目标 {len(plan.get('target_ids') or [])} 个；相对成本 {plan.get('budget', 0)}。"
            )
            handoff.update(
                stage="direction_rejected"
                if rejected
                else "execution_plan_approved"
                if approved
                else "execution_plan_ready",
                reason="方向判断已完成。Agent建议："
                + review["reason"][:220]
                + plan_text
                + (
                    "；该动作已批准，复用原方案核对执行条件。"
                    if approved
                    else "；方向已拒绝，未执行。"
                    if rejected
                    else "；接下来核对并展示完整动作与成本，在执行方案处统一审批。"
                ),
            )
        for job in state.get("remote_finetune_jobs", {}).values():
            if (job.get("training_handoff") or {}).get("candidate_model_version") == version:
                job["training_handoff"] = deepcopy(handoff)
    return state, [row for row in waits if row.get("stage") != "followup_completed"]
