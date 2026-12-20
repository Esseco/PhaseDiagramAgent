"""Propose exact post-recovery work. Approval and execution stay in the workflow."""

from phase_agent.tools.remote.integrity import payload_checksum
from phase_agent.tools.workflows.post_mc_dft_policy import (
    current_sampling, pending_sampled_frames, require_sampled_frames,
)


def sampled_action(state, sampling):
    binding = state.get("active_dft_sampling") or {}
    if not sampling or not binding or binding.get("bundle_id") != sampling.get("bundle_id"):
        return None
    frames = pending_sampled_frames(state, sampling)
    if not frames or len({r["structure_sha256"] for r in frames}) != len(frames):
        return None
    reason = f"沿用已核验批次 {sampling['bundle_id']} 的 {len(frames)} 个待算结构，保持原几何。"
    action = {
        "tool": "select_dft_candidates", "operation": "select_dft_candidates",
        "task_key": "sampled-dft:" + payload_checksum([binding, [r["candidate_id"] for r in frames]]),
        "target_ids": [], "decision_source": "verified_round", "reason": reason,
        "expected_purpose": "审批后为当前 FT 选点准备单点输入，PT 不计入新增 DFT。",
        "parameters": {"decisions": [
            {"candidate_id": r["candidate_id"], "action": "DFT_SINGLE_POINT",
             "reason": "核验采样记录：" + str(r.get("selection_mode") or sampling["sampling_method"])}
            for r in frames
        ]},
    }
    require_sampled_frames(action, state)
    from phase_agent.tools.workflows.dft_coverage_review import coverage_errors

    if coverage_errors(action, state.get("qbc_candidates") or []):
        return None  # Deferring an uncovered D/H group needs scientific reasoning.
    return action


def training_action(state, assessment):
    if not assessment or not assessment.get("finetune_enabled"):
        return None
    version = state.get("active_model_version")
    if not version or assessment["scope"].get("model_version") != version:
        return None
    if any(job.get("original_model_version") in (None, version)
           and job.get("status") not in {"abandoned", "cancelled", "superseded"}
           for job in (state.get("remote_finetune_jobs") or {}).values()):
        return None
    signals = assessment["post_dft_decision_signals"]
    n = assessment["untrained_valid_dft_count"]
    gs = assessment["gs_expected_structures"]
    if (signals["recommended_route_hint"] != "finetune" or not signals["gs_error_high"]
            or not signals["gs_complete"] or assessment.get("gs_sampling_conflict")
            or gs != assessment["gs_paired_structures"]
            or n < assessment["minimum_new_dft_records"]
            or assessment["failed_tasks"] != len(assessment["failure_review"]["ordinary_failed_ids"])):
        return None
    energy, force = signals["gs_energy_mae"], signals["gs_force_rmse"]
    reason = f"当前模型有 {n} 个有效训练结构，{gs} 个基态均已配对，误差超出配置容差。"
    return {
        "tool": "update_mlip", "operation": "prepare_mlip_training",
        "task_key": "round-ft:" + assessment["scope_key"], "target_ids": [],
        "decision_source": "verified_round", "reason": reason, "expected_purpose": "准备本轮 FT/PT 训练清单。",
        "parameters": {"action": "RETRAIN_MLIP", "prepare_inputs_only": True, "handoff_scope": ["manifest"]},
        "post_dft_review": {
            "choice": "finetune", "stop_status": "continue", "finetune_recommendation": "now",
            "error_assessment": f"基态能量 MAE {energy:.6g} eV/atom，力 RMSE {force:.6g} eV/Å。",
            "coverage_assessment": f"已配对 {gs} 个基态，不能据此推断整个配置空间的覆盖率。",
            "finetune_assessment": reason, "round_findings": f"同帧配对 {assessment['paired_structures']}/{assessment['expected_tasks']}，排除 {assessment['failed_tasks']} 个普通采样失败。",
            "search_assessment": "先更新当前模型，再按刷新相图判断搜索缺口。",
            "reference_assessment": "仅比较同帧 DFT 与原模型，不推断全局相稳定性。",
            "dft_assessment": "新增有效样本达到配置下限，本次不追加 DFT。",
            "convergence_assessment": "基态误差尚未达标，继续迭代。",
            "limitations": "训练效果仍需留出集检验，未授权模型切换。",
        },
    }


def round_record(action, state, assessment=None):
    """Recheck current evidence at the frozen-plan boundary, including after approval."""
    if action["tool"] == "select_dft_candidates":
        sampling = current_sampling(state)
        expected = sampled_action(state, sampling)
        evidence = state.get("active_dft_sampling")
    else:
        from phase_agent.evidence.post_dft_assessment import post_dft_assessment

        evidence = assessment or post_dft_assessment(state, state.get("confirmed_config"))
        expected = training_action(state, evidence)
    if not expected or any(action.get(k) != expected[k] for k in ("tool", "operation", "task_key", "target_ids")):
        raise ValueError("verified_round_scope_changed")
    params = action.get("parameters") or {}
    if any(params.get(k) != v for k, v in expected["parameters"].items()):
        raise ValueError("verified_round_parameters_changed")
    return {
        "protocol": "verified_round/v1", "handler": "program", "status": "passed",
        "model_version": state["active_model_version"], "config_version": state["confirmed_config_version"],
        "task_digest": payload_checksum(evidence), "checks": ["verified_round_scope"],
        "execution_checks": "not_executed", "scientific_completion": "unknown",
        "authorization": "deferred_to_existing_approval_and_tool_validation",
    }


def budget_review(action):
    selecting = action["tool"] == "select_dft_candidates"
    return {
        "choice": "supplement_dft" if selecting else "finetune",
        "reason": action["reason"],
        "uncertainty": "未计算结构的真实误差及微调收益未知。",
        "revisit_when": "核验名单、预算或同帧误差发生变化时重新评估。",
        "alternatives": [
            {"path": "supplement_dft", "benefit_status": "hypothesis",
             "expected_benefit": "补足当前模型的同帧标签，检验误差。",
             "expected_relative_cost": action.get("budget") if selecting else None,
             "cost_basis": "本次单点输入预览" if selecting else "本次无新增单点清单，未估算。"},
            {"path": "new_search", "benefit_status": "hypothesis",
             "expected_benefit": "新分支可能扩展覆盖，但不能替代本轮同帧标签或更新模型。",
             "expected_relative_cost": None, "cost_basis": "未指定新增分支及 MC 步数，未估算。"},
        ],
    }


def recovery_stop(state, assessment=None, awaiting_validation=False):
    """Describe the next real boundary without inventing an authorization."""
    from phase_agent.tools.state.task_waiting import active_pending_tasks

    pending = active_pending_tasks(state.get("tasks") or [])
    status = "scientific_review_required"
    reason = "未找到可直接交接的已绑定采样或已预留预算的任务。"
    if pending:
        status = "tasks_in_progress"
        reason = f"还有 {len(pending)} 个未结任务，请核对提交或回传状态。未重复派发。"
    elif awaiting_validation:
        reason = "训练已回收，需核对验证结果和模型切换条件。"
    elif assessment:
        signals = assessment.get("post_dft_decision_signals") or {}
        failure = assessment["failure_review"]
        if failure["requires_diagnosis"]:
            next_step = f"失败率 {failure['failure_fraction']:.1%}，需诊断。"
        elif failure.get("role_review"):
            next_step = "技术原因已分类，需核对失败结构的基态身份和采样覆盖。"
        elif failure.get("coverage_review"):
            next_step = "技术原因已分类，失败率达到20%，需核对剩余样本覆盖。"
        elif not signals["gs_complete"]:
            next_step = "基态证据不完整，需核对标签和同帧误差。"
        elif signals["recommended_route_hint"] == "explore_or_converge":
            next_step = "误差达标，需检查探索覆盖和独立终验。"
        elif not assessment["finetune_enabled"]:
            next_step = "配置未启用微调，未准备训练。"
        else:
            next_step = "请核对新增训练数据、预算和已有任务。"
        coverage = failure.get("sampling_coverage")
        if coverage:
            next_step += (
                f"本轮已识别的相与组分组合中，{coverage['retained_groups']}/{coverage['expected_groups']} "
                f"组有有效数据，另有 {len(coverage['unknown_task_ids'])} 个任务无法归组。"
            )
        reason = (
            f"当前 DFT 批次同帧配对 {assessment['paired_structures']}/{assessment['expected_tasks']}，"
            f"基态配对 {assessment['gs_paired_structures']}/{assessment['gs_expected_structures']}，"
            f"失败 {assessment['failed_tasks']}。{next_step}"
        )
    return {"status": status, "state": state, "submitted": False, "reason": reason}
