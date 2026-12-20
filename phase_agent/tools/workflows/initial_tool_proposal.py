"""Initial scientific proposal selection and bounded preparation; no execution."""

from copy import deepcopy
from phase_agent.tools.budget.record_budget_usage import record_budget_usage
from phase_agent.policies.execution_policy import build_agent_proposal
from phase_agent.agents.common.post_dft_review import valid_post_dft_review


def _deterministic_cold_start_action(current, effective_config, allowed, *, context=None):
    """Prepare initial search or a verified history-only training partition."""
    from phase_agent.policies.branch_conditions import (
        first_mlip_search_completed,
        first_mlip_search_pending,
    )

    manager = (context or {}).get("manager")
    if first_mlip_search_pending(current) and manager is not None:
        return _deterministic_post_generation_relax_mc_action(
            current, context, effective_config, allowed, context=context
        )
    history = (effective_config or {}).get("history_dft") or {}
    if (
        history.get("enabled") is True
        and "update_mlip" in allowed
        and not current.get("dft_dataset_records")
        and not current.get("remote_finetune_jobs")
        and current.get("history_dft_replacements")
        and first_mlip_search_completed(current)
    ):
        try:
            from phase_agent.science.history_dft.planning import plan_training_batch
            from phase_agent.science.history_dft.offline import history_only_partition
            from phase_agent.tools.workflows.post_mc_dft_policy import sampling_candidate_scope

            if sampling_candidate_scope(current):
                return None
            batch, pool = plan_training_batch(history, current)
            if not batch or not batch.get("selected"):
                raise ValueError("历史训练分区没有可选样本")
            history_only_partition(pool, batch, effective_config.get("mlip_finetune") or {})
        except (OSError, ValueError, KeyError, TypeError, ImportError, RuntimeError) as error:
            if context is not None and "decision_context" in context:
                context["decision_context"]["history_dft_startup_diagnostic"] = str(error)
        else:
            return {
                "tool": "update_mlip",
                "action_type": "update_mlip",
                "operation": "prepare_mlip_training",
                "target_ids": [],
                "parameters": {
                    "action": "RETRAIN_MLIP",
                    "prepare_inputs_only": True,
                    "handoff_scope": ["manifest"],
                },
                "reason": "首轮采点已处理，获批复用的历史标签作为 FT，已回收轨迹供 PT 采样。",
                "decision_source": "deterministic_history_start_policy",
            }
    return None


def _deterministic_generation_action(decision_state, effective_config, current=None):
    """Build deterministic generate_branches proposal using dynamic strategy quotas."""
    from phase_agent.agents.strategic.strategy.choose_generation_strategy import (
        choose_generation_strategy,
        compute_strategy_efficiency,
    )

    context = (decision_state or {}).get("decision_context") or {}
    pool = context.get("branch_pool_facts") or {}
    metrics = dict(context.get("exploration_metrics") or {})
    if "coverage_and_marginal_matrix" not in metrics and pool.get("coverage_and_marginal_matrix"):
        metrics["coverage_and_marginal_matrix"] = pool["coverage_and_marginal_matrix"]
    if "strategy_efficiency" not in metrics and current is not None:
        metrics["strategy_efficiency"] = compute_strategy_efficiency(
            current, pool.get("existing_branches") or []
        )
    total_quota = int(
        ((effective_config or {}).get("exploration") or {}).get("branches_per_round", 10)
    )
    plan = choose_generation_strategy(
        metrics, total_quota=max(1, total_quota), config=effective_config
    )
    return {
        "tool": "generate_branches",
        "action_type": "generate_branches",
        "operation": "generate_branches",
        "target_ids": [],
        "parameters": {"quotas": plan["quotas"]},
        "reason": "按相图覆盖度、边际收益和已有策略效率分配新 branch 配额。",
        "decision_source": "deterministic_generation_policy",
    }


def _deterministic_post_generation_relax_mc_action(
    current, decision_state, effective_config, allowed, *, context=None
):
    """Go straight from finished branch generation to prepare_relax_mc_batch without extra LLM calls."""
    workflow_cfg = (effective_config or {}).get("workflow") or {}
    if workflow_cfg.get("direct_relax_mc_after_generation") is False:
        return None
    if (
        "prepare_local_batch_files" not in allowed
        or (current.get("dedup_gate") or {}).get("status") != "ready"
    ):
        return None
    manager = (context or {}).get("manager")
    if manager is None:
        return None
    branches = (getattr(manager, "data", None) or {}).get("branches") or {}
    if not branches:
        return None
    dctx = (decision_state or {}).get("decision_context") or {}
    facts = dctx.get("relax_mc_entry_conditions")
    if facts is None:
        from phase_agent.tools.relax_mc_batch.plan import registration_facts

        facts = registration_facts(current, manager, effective_config)
    conflicts = {
        row.get("branch_id") for row in facts.get("blocked_branches") or [] if row.get("branch_id")
    }
    latest = _latest_generation_branches(current, current.get("active_model_version"), branches)
    scope = set(branches) if latest is None else latest
    conflicts.update(
        row.get("branch_id")
        for row in current.get("tasks") or []
        if row.get("stage") == "deep_search"
        and row.get("model_version") == current.get("active_model_version")
    )
    # A conflict changes the scope. Let the decision maker handle it explicitly.
    if not scope or conflicts.intersection(scope):
        return None
    target_ids = sorted(scope)
    params = {"mode": "relax_mc_inputs", "bundle_post_mc_dft": False}
    return {
        "tool": "prepare_local_batch_files",
        "action_type": "prepare_local_batch_files",
        "operation": "prepare_relax_mc_batch",
        "target_ids": target_ids,
        "parameters": params,
        "reason": "本轮 branch 已生成且无登记冲突，准备 Relax-MC 输入。",
        "decision_source": "deterministic_post_generation_relax_mc_policy",
    }


def _latest_generation_branches(current, version, branches):
    for hist in reversed(current.get("generation_history") or []):
        if hist.get("model_version") in (None, version) and hist.get("registered_ids"):
            registered = set(hist["registered_ids"])
            return {
                bid
                for bid, branch in branches.items()
                if registered.intersection(branch.get("structure_ids") or [])
            }
    return None


def _has_unsearched_latest_generation(current, version, context):
    manager = (context or {}).get("manager")
    branches = (getattr(manager, "data", None) or {}).get("branches") or {}
    latest = _latest_generation_branches(current, version, branches)
    if not latest:
        return False
    return bool(
        latest.difference(
            row.get("branch_id")
            for row in current.get("tasks") or []
            if row.get("stage") == "deep_search" and row.get("model_version") == version
        )
    )


def _post_dft_allowed_tools(allowed, *, awaiting_first_search=False):
    from phase_agent.agents.common.post_dft_review import REVIEW_TOOLS

    return [
        tool
        for tool in allowed
        if tool in REVIEW_TOOLS or (awaiting_first_search and tool == "prepare_local_batch_files")
    ]


def _post_mc_allowed_tools(allowed, generation, *, post_mc, allow_continue_exploration=False):
    """Apply the post-MC route gate without hiding a new model's first search."""
    tools = list(allowed)
    if not post_mc:
        return tools
    pending_post_refresh_search = (
        generation.get("post_refresh")
        and generation.get("new_branch_count", 0) > 0
        and not generation.get("first_search_completed")
    )
    blocked = {"allocate_mc_bohb", "run_calculation_stage"}
    if not allow_continue_exploration:
        blocked.add("generate_branches")
        if not pending_post_refresh_search:
            blocked.add("prepare_local_batch_files")
    return [tool for tool in tools if tool not in blocked]


def _post_dft_candidate_pool(candidates, state, *, frozen_dft_action=False):
    """Keep frozen selection and deferral frames available for identity validation."""
    if frozen_dft_action:
        return list(candidates)
    previous_dft = {
        t.get("structure_id")
        for t in state.get("tasks") or []
        if t.get("stage") in {"dft_single_point", "dft_relax"} and t.get("status") != "cancelled"
    }
    prior_relax = {
        t.get("structure_id")
        for t in state.get("tasks") or []
        if t.get("stage") == "dft_relax" and t.get("status") != "cancelled"
    }
    return [
        r
        for r in candidates
        if r.get("candidate_id") not in previous_dft
        or (r.get("geometry_optimization_evidence") and r.get("candidate_id") not in prior_relax)
    ]


def _blocked(current, reason, *, status="not_configured", **details):
    return {"status": status, "state": current, "submitted": False, "reason": reason, **details}


def _pending_direct_round(current):
    from phase_agent.agents.reliability.extrapolation_round import required_direct_round

    required = required_direct_round(current)
    if required:
        from phase_agent.evidence.parent_first_recovery import valid_parent_first_cycle
        from phase_agent.agents.reliability.extrapolation_round import recovery_dft_failure_settled

        cycle = current.get("extrapolation_recovery_cycle") or {}
        batch = (current.get("parent_first_recovery_batches") or {}).get(
            cycle.get("batch_id")
        ) or {}
        if (
            cycle.get("scope_id") == required["scope_id"]
            and batch.get("round_evidence_digest") == required["evidence_digest"]
            and valid_parent_first_cycle(current)
            and not (
                cycle.get("policy_version") == "epoch_refresh_v1"
                and recovery_dft_failure_settled(current, cycle)
            )
        ):
            required = None
    return required


def _direct_recovery(current, required, decision_state, manager, allowed, request, selected):
    from phase_agent.evidence.extrapolation_recovery import epoch_recovery_policy
    from phase_agent.tools.dispatch.scientific_operations import new_operation_errors

    if any(
        b.get("scope_id") == required["scope_id"]
        and b.get("round_evidence_digest") == required["evidence_digest"]
        and b.get("status") in {"prepared", "submitted", "running", "waiting_dft_results"}
        for b in (current.get("parent_first_recovery_batches") or {}).values()
    ):
        return _blocked(
            current,
            "母帧先弛豫恢复任务已登记，等待原批次结果或处理提交状态；不重复准备。",
            status="waiting_results",
        )
    if "prepare_local_batch_files" not in allowed:
        return _blocked(current, "可靠性要求外推恢复，但采样处理器不可用。")
    if request is None:
        return _blocked(current, "可靠性要求外推恢复，等待 Strategic 提出路线。")
    batch = current.get("perturbation_recovery_batch") or {}
    if batch:
        if (
            batch.get("scope_id") != required["scope_id"]
            or batch.get("round_evidence_digest") != required["evidence_digest"]
        ):
            return _blocked(current, "微扰任务与当前外推轮次不一致；保留原任务等待核对。")
        task_map = {t.get("task_id"): t for t in current.get("tasks") or []}
        ids = batch.get("task_ids") or []
        if not ids or any(
            i not in task_map or task_map[i].get("status") not in {"completed", "failed"}
            for i in ids
        ):
            return _blocked(
                current,
                "等待已批准的 MH-1 微扰弛豫任务回收；已完成任务不重算。",
                status="waiting_results",
            )
        return _blocked(
            current,
            "new_recovery_requires_parent_first_perturbation。"
            "旧批次结果已保留，不能按旧顺序生成新的 DIRECT 方案。"
            "请核对原审批与回收记录，新方案须先弛豫母帧再微扰。",
        )
    policy = epoch_recovery_policy(current, required)
    if policy["status"] != "sampling_required":
        reasons = {
            "attempt_limit": "本 epoch 已补充5次，合格结构不足50个；暂停并保留结果。",
            "unknown": "外推比例、轮次或补充记录不完整，需先核对。",
            "waiting_results": "补充批次尚有任务未结束，等待原结果，不重复提交。",
            "complete": "补充数量已达标，进入现有微调流程。",
            "clear": "当前外推比例未达到补充门槛。",
        }
        return _blocked(
            current,
            reasons.get(policy["status"], "外推补充状态未知。"),
            extrapolation_policy=policy,
        )
    evidence = decision_state.setdefault("decision_context", {})
    evidence["extrapolation_sampling_policy"] = policy
    evidence["mandatory_direct_round"] = deepcopy(required)
    evidence.setdefault("reliability_extrapolation_rounds", {"rounds": [deepcopy(required)]})
    evidence["mandatory_direct_instruction"] = (
        "可靠性确认本轮大量外推失败；按 extrapolation_sampling_policy.route 提出对应方案。"
        "新恢复仅允许微扰路线：Agent 提供已验证小扩胞母帧和 DFT 参考，"
        "由 HPC 先用原始 MH-1 弛豫母帧，再微扰、合理性检查、相对弛豫母帧特征差<=1筛选、DIRECT 和恢复DFT；微扰后不再MLIP弛豫；使用 prepare_parent_first_recovery。"
        "批准范围须绑定本轮 scope 和证据摘要，并明确 DFT 目标。"
    )
    if manager is not None:
        from phase_agent.evidence.perturbation_recovery import (
            build_perturbation_recovery_pool,
        )

        try:
            evidence["perturbation_parent_pool"] = build_perturbation_recovery_pool(
                current, manager.data, max_det_H=6
            )
        except (ValueError, OSError, KeyError) as error:
            evidence["perturbation_parent_pool"] = {
                "status": "unavailable",
                "reason": str(error),
            }
    action = request(allowed_tools=["prepare_local_batch_files"])
    if errors := new_operation_errors(action):
        return _blocked(current, "，".join(errors) + "。新恢复方案须先弛豫母帧再微扰。")
    params = action.get("parameters") or {}
    if (
        policy["route"] != "perturbation"
        or action.get("operation") != "prepare_parent_first_recovery"
        or params.get("mode") != "parent_first_recovery_inputs"
        or action.get("tool") != "prepare_local_batch_files"
        or params.get("scope_id") != required["scope_id"]
        or params.get("round_evidence_digest") != required["evidence_digest"]
    ):
        return _blocked(current, "Strategic 尚未确认与可靠性证据绑定的外推恢复方案。")
    action = deepcopy(action)
    action.setdefault("parameters", {})["extrapolation_policy_version"] = "epoch_refresh_v1"
    return selected(current, action)


def _has_recovery_dft(current, recovery):
    from hashlib import sha256
    from pathlib import Path

    expected = {r.get("structure_sha256") for r in recovery.get("selected") or []}
    for task in current.get("tasks") or []:
        if task.get("stage") not in {"dft_single_point", "dft_relax"}:
            continue
        try:
            digest = sha256(Path(task["structure_path"]).read_bytes()).hexdigest()
        except (KeyError, OSError, TypeError):
            continue
        if digest in expected:
            return True
    return False


def _recovery_labels(
    current, recovery, decision_state, effective, allowed, request, revise, selected
):
    from phase_agent.evidence.extrapolation_recovery import recovery_context, training_covers_labels

    facts = recovery_context(current)
    evidence = decision_state.setdefault("decision_context", {})
    evidence["extrapolation_recovery"] = facts
    if facts["labels"]["status"] != "complete":
        if not recovery.get("recovery_approval_record_id"):
            return None
        if _has_recovery_dft(current, recovery):
            return _blocked(
                current,
                "恢复选中帧的 DFT 任务已登记；等待有效结果或处理失败任务，不重复创建。",
                status="waiting_results",
            )
        if request is None or "select_dft_candidates" not in allowed:
            return _blocked(current, "等待 Strategic 为恢复选中帧提出 DFT 计算方式。")
        evidence["recovery_dft_instruction"] = (
            "对本轮 DIRECT 的全部选中帧提出 DFT 单点或弛豫计算；不得加入其他帧，不追加 GS。"
            "此范围属于已批准的外推恢复路线。"
        )
        action = request(allowed_tools=["select_dft_candidates"])
        decisions = (action.get("parameters") or {}).get("decisions") or []
        expected_ids = {r.get("candidate_id") for r in recovery.get("selected") or []}
        if (
            action.get("tool") != "select_dft_candidates"
            or not isinstance(decisions, list)
            or len(decisions) != len(expected_ids)
            or any(not isinstance(r, dict) for r in decisions)
            or {r.get("candidate_id") for r in decisions} != expected_ids
            or any(r.get("action") not in {"DFT_SINGLE_POINT", "DFT_RELAX"} for r in decisions)
        ):
            return _blocked(current, "Strategic 的 DFT 方案未精确覆盖恢复选中帧；未创建任务。")
        from phase_agent.tools.workflows.prepare_dft_proposal import prepare_dft_proposal

        preparation = prepare_dft_proposal(
            action, current, decision_state, effective, agent_client=None, revise=revise
        )
        if preparation.status == "rejected":
            return _blocked(preparation.state, preparation.error, status="rejected")
        return selected(preparation.state, preparation.action)

    for job in (current.get("remote_finetune_jobs") or {}).values():
        if job.get("original_model_version") != recovery.get("invalid_model_version"):
            continue
        if job.get("status") in {
            "inputs_prepared",
            "awaiting_remote_training",
            "running",
            "submitted",
        }:
            return None
        if training_covers_labels(job, facts["labels"].get("label_task_ids")):
            return None
    if request is None or "update_mlip" not in allowed:
        return _blocked(current, "DIRECT 选中结构的 DFT 标签已完成，等待 Strategic 提出微调方案。")
    action = request(allowed_tools=["update_mlip"])
    params = action.get("parameters") or {}
    if (
        action.get("operation") != "prepare_mlip_training"
        or action.get("tool") != "update_mlip"
        or params.get("action") != "RETRAIN_MLIP"
        or params.get("prepare_inputs_only") is not True
    ):
        return _blocked(current, "等待 Strategic 确认 DIRECT 补数后的微调方案；未启动其他搜索。")
    return selected(current, action)


def _saved_selection(current, decision_state, effective, revise, selected):
    from phase_agent.tools.workflows.reuse_dft_selection import reusable_selection

    saved = reusable_selection(current)
    if saved is None:
        return None
    if saved.pop("reuse_requires_preview", False):
        from phase_agent.tools.workflows.prepare_dft_proposal import prepare_dft_proposal

        preparation = prepare_dft_proposal(
            saved["raw_action"],
            current,
            decision_state,
            effective,
            agent_client=None,
            revise=revise,
        )
        if preparation.status == "rejected":
            return _blocked(
                current,
                "原 DFT 选点仍未通过当前预检；原方案保留，请修订后再批准：" + preparation.error,
                status="rejected",
            )
        saved = {
            **build_agent_proposal(preparation.action, decision_state, runtime_state=current),
            "reuse_source_record_id": saved["reuse_source_record_id"],
        }
    return selected(current, saved=saved)


def _branch_evidence(current, context, effective, evidence, *, assessment):
    from phase_agent.evidence.scientific_decision_brief import decision_brief

    evidence["scientific_decision_brief"] = decision_brief(current)
    mp_options = effective.get("mp_competing_phases") or {}
    if mp_options.get("enabled") and mp_options.get("shared_repo_path"):
        evidence["mp_competing_reference"] = {
            "configured": bool(mp_options.get("protocol_id")),
            "prepared": bool(current.get("mp_competing_reference_scope")),
            "operation": "prepare_mp_competing_dft",
            "instruction": "全局 Ehull 的竞争相用独立审批准备。首批 Relax-MC 可先执行；"
            "用户要求核对参考或需要全局 Ehull 时用此操作列出复用和缺项。",
        }
    manager = context.get("manager")
    if manager is None:
        return
    from phase_agent.policies.region_sampling import ledger_context
    from phase_agent.agents.exploration.branch_pool_review import pool_context
    from phase_agent.tools.relax_mc_batch.plan import registration_facts

    evidence["branch_ledger_facts"] = ledger_context(manager)
    evidence["branch_pool_facts"] = pool_context(current, manager.data["branches"])
    evidence["relax_mc_entry_conditions"] = registration_facts(current, manager, effective)
    if current.get("branch_region_review"):
        evidence["branch_region_review"] = deepcopy(current["branch_region_review"])
    if assessment:
        from phase_agent.analysis.cost.generation_preflight import generation_framework_costs

        try:
            costs = generation_framework_costs(
                manager, context.get("phase_references") or {}, effective, current
            )
            fields = ("phase", "det_H", "atom_count_upper", "stage_costs", "mc_steps_upper")
            evidence["generation_framework_costs"] = [
                {key: row[key] for key in fields} for row in costs[:64]
            ]
        except ValueError as error:
            evidence["generation_cost_warning"] = str(error)


def _post_mc_ready(current, version):
    from phase_agent.policies.branch_conditions import first_mlip_search_completed
    from phase_agent.science.mc.second_round_state import second_round_completed

    initial_search_recovered = (
        not current.get("initial_direct_sampling")
        and not current.get("dft_dataset_records")
        and not current.get("remote_finetune_jobs")
        and first_mlip_search_completed(current)
    )
    if not (initial_search_recovered or second_round_completed(current, version)):
        return False
    mc_ids = sorted(
        str(row.get("task_id"))
        for row in current.get("tasks") or []
        if row.get("stage") == "deep_search" and row.get("model_version") == version
    )
    consumed_mc = (current.get("post_dft_decided_mc_tasks") or {}).get(version)
    return mc_ids != consumed_mc


def _continuations_without_dft(current, version):
    if any(r.get("model_version") == version for r in current.get("dft_dataset_records") or []):
        return 0
    generated = sum(
        h.get("model_version") in (None, version) for h in current.get("generation_history") or []
    )
    return max(0, generated - 1)


def _hull_decision_facts(current, evidence, cycles, limit):
    from collections import Counter

    matrix = (evidence.get("branch_pool_facts") or {}).get("coverage_and_marginal_matrix") or []
    counts = Counter(row.get("exploration_status") for row in matrix)
    candidates = current.get("qbc_candidates") or []
    return {
        "unexplored_count": counts["unexplored"],
        "high_gain_count": counts["high_gain"],
        "saturated_count": counts["saturated"],
        "has_remote_dft_sampling": bool(evidence.get("remote_dft_sampling_ready")),
        "qbc_candidate_count": len(candidates),
        "near_hull_candidate_count": sum(
            1
            for row in candidates
            if isinstance(row, dict)
            and isinstance(row.get("ehull"), (int, float))
            and row["ehull"] <= 0.05
        ),
        "continuation_cycles_without_dft": cycles,
        "max_post_mc_continuations": limit,
        "continuation_limit_reached": cycles >= limit,
    }


def _sampling_evidence(current, frozen_sampling):
    from phase_agent.science.qbc.remote_dft_sampling import accepted_sampling_method
    from phase_agent.tools.workflows.post_mc_dft_policy import pending_sampled_frames

    fields = (
        "bundle_id",
        "selected_count",
        "gs_count",
        "kmeans_count",
        "direct_count",
        "sampling_method",
    )
    return {
        **{name: frozen_sampling.get(name) for name in fields},
        "instruction": (
            "沿用当前已核验采点，不得另行分组或替换候选。"
            if accepted_sampling_method(frozen_sampling)
            else "当前批次需完成加权 FPS 重采样并回收，才能生成常规 DFT 方案。"
        ),
        "required_candidate_ids": [
            row["candidate_id"] for row in pending_sampled_frames(current, frozen_sampling)
        ],
    }


def _attach_previews(action, current, context, effective, *, is_mp_preparation):
    from phase_agent.tools.local.prepare_mc_energy_repair import attach_preview as energy_preview
    from phase_agent.tools.local.prepare_ordering_search import attach_ordering_preview
    from phase_agent.analysis.cost.generation_preflight import attach_generation_preflight

    if (action.get("parameters") or {}).get("mode") == "relax_mc_inputs":
        from phase_agent.tools.relax_mc_batch.plan import attach_preview

        snapshot = {
            **context,
            "config_version": current.get("confirmed_config_version")
            or context.get("config_version"),
        }
        try:
            action = attach_preview(action, current, snapshot, effective)
        except ValueError as error:
            return action, _blocked(current, str(error), status="rejected")
    try:
        action = energy_preview(action, current, context, effective)
    except (ValueError, OSError) as error:
        return action, _blocked(current, str(error), status="rejected")
    try:
        action = attach_ordering_preview(action, current, context, effective)
    except (ValueError, OSError, RuntimeError) as error:
        return action, _blocked(current, str(error))
    if is_mp_preparation:
        from phase_agent.tools.workflows.mp_competing_workflow import preview

        try:
            action = preview(action, current, effective)
        except (ValueError, RuntimeError, OSError, KeyError, TypeError) as error:
            return action, _blocked(current, f"MP 竞争相暂无法准备：{error}。可继续 Relax-MC。")
    try:
        return attach_generation_preflight(action, current, context, effective), None
    except ValueError as error:
        return action, _blocked(current, str(error), post_dft_review=action.get("post_dft_review"))


def _model_rejection(action, current):
    if action.get("_llm_usage"):
        current = record_budget_usage(
            current, {"llm_usage": action["_llm_usage"], "iteration": current.get("iteration", 0)}
        )
    review = action.get("failed_post_dft_review")
    if errors := action.get("validation_errors"):
        return _blocked(
            current,
            "方案未通过校验，未执行任务。" + "，".join(errors),
            status="rejected",
            validation={"valid": False, "errors": errors},
            post_dft_review=review,
        )
    return _blocked(
        current,
        "模型未能返回完整有效方案，未暂停搜索或执行任务。请继续重试。原因："
        + str(action.get("fallback_reason")),
        post_dft_review=review,
    )


def select_initial_proposal(
    *,
    current,
    mode,
    config,
    context,
    decision_state,
    registry,
    agent_client,
    invocation_id,
    propose,
    revise,
    prepare_debug,
    is_verified_second,
    mc_block,
    model_failed,
    record_id_factory,
):
    from functools import partial

    context = context or {}
    effective = context.get("effective_config") or config

    def selected(state, action=None, *, saved=None):
        if saved is None:
            saved = build_agent_proposal(action, decision_state, runtime_state=state)
        return {
            "_proposal_selected": True,
            "current": state,
            "decision_state": decision_state,
            "proposal": saved,
            "record_id": record_id_factory(state, invocation_id),
        }

    fixed_only = getattr(agent_client, "_decision_source", None) == "fixed_recovery"
    if fixed_only:
        propose = None  # Exceptional recovery routes must stop before model planning.
    allowed = [
        name
        for name in (config.get("agent") or {}).get("allowed_tools") or []
        if callable((registry.get(name) or {}).get("handler"))
    ]
    required = _pending_direct_round(current)
    recovery = current.get("extrapolation_recovery_cycle") or {}
    if required or recovery.get("status") == "awaiting_reviewed_dft_labels":
        request = (
            partial(propose, decision_state, agent_client=agent_client, config=config)
            if callable(agent_client) and callable(propose)
            else None
        )
        if required:
            return _direct_recovery(
                current,
                required,
                decision_state,
                context.get("manager"),
                allowed,
                request,
                selected,
            )
        result = _recovery_labels(
            current, recovery, decision_state, effective, allowed, request, revise, selected
        )
        if result is not None:
            return result

    post_recovery_only = bool(
        current.get("post_recovery_next_step_pending") or current.get("_recovery_just_approved")
    )
    if post_recovery_only:
        from phase_agent.policies.recovery_transition import post_recovery_tools

        stage_tools = post_recovery_tools(current)
        allowed = [tool for tool in allowed if tool in stage_tools]
        if not allowed:
            if fixed_only:
                from phase_agent.agents.strategic.fixed_round import recovery_stop

                return recovery_stop(current)
            return _blocked(
                current, "回收后缺少本轮阶段可用的科学建议动作；未生成 Relax/MC 方案或执行新任务。"
            )
    if (
        mode == "interactive"
        and "select_dft_candidates" in allowed
        and (
            context.get("frozen_selection_only") is True
            or str(context.get("user_message") or "").strip().lower()
            in {"继续", "下一步", "然后呢", "continue", "next"}
        )
    ):
        result = _saved_selection(current, decision_state, effective, revise, selected)
        if result is not None:
            return result
    if context.get("frozen_selection_only"):
        return _blocked(
            current,
            "原 DFT 选点的复用条件已变化；本次停止，未调用模型重新决策或执行任务。",
            status="saved_selection_changed",
        )

    from phase_agent.policies.branch_conditions import decision_branch_facts
    from phase_agent.evidence.workflow_blockers import execution_facts
    from phase_agent.runtime.turn_process import process_event

    facts, generation = decision_branch_facts(current)
    generation_required = facts["new_model_branch_required"]
    evidence = decision_state.setdefault("decision_context", {})
    evidence.update(
        branch_conditions=facts, new_model_generation=generation, **execution_facts(current)
    )
    process_event("科学分支进入条件", facts)
    unified = bool(context.get("unified_dialogue"))
    model_owned = callable(agent_client)
    if unified:
        evidence["unified_dialogue"] = True
        # This project dispatches HPC inputs, never local scientific calculations.
        allowed = [name for name in allowed if name != "run_calculation_stage"]
    from phase_agent.agents.strategic.choose_debug_next_action import (
        choose_debug_next_action,
    )

    debug = mode == "interactive" and not unified and not model_owned
    from phase_agent.policies.recovery_transition import RETURN_NOTICES

    message = str(context.get("user_message") or "").strip().lower().rstrip("。.!！")
    continue_requested = message in {"继续", "继续原运行", "下一步", "然后呢", "continue", "next"}
    returned = message in RETURN_NOTICES and post_recovery_only
    mp_options = effective.get("mp_competing_phases") or {}
    model = effective.get("mlip") or {}
    version = current.get("active_model_version") or model.get("version") or model.get("name")
    from phase_agent.evidence.post_dft_assessment import post_dft_assessment

    assessment = post_dft_assessment(current, effective)
    evidence["post_dft_assessment"] = assessment
    has_unsearched_new_gen = _has_unsearched_latest_generation(current, version, context)
    post_mc = not (assessment or generation_required or has_unsearched_new_gen) and _post_mc_ready(
        current, version
    )
    allow_hull_branching = bool(
        effective.get("workflow", {}).get("allow_post_mc_hull_branching", True)
        and not getattr(agent_client, "_frozen_dft_action", None)
    )
    max_post_mc_continuations = int(
        effective.get("workflow", {}).get("max_post_mc_continuations", 2)
    )
    continuation_cycles_without_dft = _continuations_without_dft(current, version) if post_mc else 0
    continuation_limit_reached = (
        post_mc and continuation_cycles_without_dft >= max_post_mc_continuations
    )
    from phase_agent.tools.workflows.post_mc_dft_policy import (
        SamplingConflict,
        current_sampling,
        merge_sampled_candidates,
    )

    try:
        frozen_sampling = current_sampling(current)
    except SamplingConflict as error:
        frozen_sampling = None
        evidence["post_mc_dft_sampling_conflict"] = str(error)
        allowed = [tool for tool in allowed if tool != "select_dft_candidates"]
        if not allowed:
            return _blocked(current, str(error))
    if post_mc or assessment:
        from phase_agent.science.qbc.post_mc_candidates import post_mc_candidates

        current["qbc_candidates"] = post_mc_candidates(current, version)
        if post_mc and frozen_sampling is not None:
            current["qbc_candidates"] = merge_sampled_candidates(
                current["qbc_candidates"], frozen_sampling
            )
        if assessment:
            current["qbc_candidates"] = _post_dft_candidate_pool(
                current["qbc_candidates"],
                current,
                frozen_dft_action=bool(getattr(agent_client, "_frozen_dft_action", None)),
            )
        if (
            not current["qbc_candidates"]
            and not assessment
            and not (
                "generate_branches" in allowed
                and (
                    post_recovery_only or (allow_hull_branching and not continuation_limit_reached)
                )
            )
        ):
            return _blocked(
                current,
                "第二轮 MC 已完成；DFT 候选缺少当前相图中唯一匹配的已识别结构与 Ehull/atom。未追加 MC 或回退 Relax。",
            )
    if "select_dft_candidates" in allowed and "qbc_candidates" in current:
        from phase_agent.tools.workflows.dft_proposal_evidence import refresh_dft_evidence

        refresh_dft_evidence(current, decision_state, effective)
    evidence.pop("remote_dft_sampling_ready", None)
    if frozen_sampling and "select_dft_candidates" in allowed and not assessment:
        evidence["remote_dft_sampling_ready"] = _sampling_evidence(current, frozen_sampling)

    has_mc_tasks = False
    safe_next = None
    if debug:
        from phase_agent.science.mc.second_round_state import has_relevant_mc_tasks

        has_mc_tasks = has_relevant_mc_tasks(current)
        safe_next = choose_debug_next_action(
            current,
            context.get("manager"),
            effective,
            allowed_tools=allowed,
            user_message=context.get("user_message"),
        )
    mp_preparation_available = (
        "prepare_local_batch_files" in allowed
        and mp_options.get("enabled") is True
        and bool(mp_options.get("shared_repo_path") and mp_options.get("protocol_id"))
    )
    if assessment:
        safe_next = None
        awaiting_first_search = (
            generation.get("post_refresh")
            and generation.get("ready")
            and not generation.get("first_search_completed")
        )
        allowed = _post_dft_allowed_tools(allowed, awaiting_first_search=awaiting_first_search)
    # A completed MC round normally moves the next proposal to DFT/convergence
    # review.  Keep Relax preparation available while a refreshed model still
    # has an unsearched first-generation branch set.
    gated_tools = _post_mc_allowed_tools(
        allowed,
        generation,
        post_mc=post_mc and not post_recovery_only,
        allow_continue_exploration=allow_hull_branching and not continuation_limit_reached,
    )
    if gated_tools != allowed:
        safe_next = None
        allowed = gated_tools
    mp_preparation_only = mp_preparation_available and "prepare_local_batch_files" not in allowed
    if mp_preparation_only:
        allowed.append("prepare_local_batch_files")
    from phase_agent.tools.state.approved_direction import (
        action_direction,
        direction_hash,
        TOOLS,
    )

    direction = action_direction(current)
    if direction:
        safe_next = None
        allowed = [tool for tool in allowed if tool in TOOLS[direction["direction"]]]
        evidence["approved_direction"] = {
            **deepcopy(direction),
            "instruction": "复用已保存的方向及具体动作，禁止重新选择方向或生成同一动作的新版本。尚未批准时只展示完整执行范围及成本；一次具体动作审批同时确认方向。",
        }
    if has_mc_tasks and not (post_mc or assessment or direction or safe_next):
        mc_files_pending = any(
            row.get("stage") == "deep_search"
            and row.get("status") == "pending"
            and not row.get("slurm_batch_id")
            for row in current.get("tasks") or []
        )
        if mc_files_pending or continue_requested:
            return mc_block(current, mode, effective)
    from phase_agent.tools.state.training_pending_validation import model_update_error

    awaiting_validation = facts["training_review_pending"]
    if awaiting_validation:
        if safe_next and model_update_error(safe_next, current):
            safe_next = None
        evidence["training_already_completed"] = {
            "instruction": "本轮微调已完成且结果回收，不重复相同数据的训练。应比较切换候选模型后刷新并搜索，与针对明确覆盖缺口补采样/DFT、回收新增数据后再微调的收益；不要默认转向独立验证配置修订。"
        }
    from phase_agent.tools.local.training_followup_plan import saved_followup

    _branch_evidence(current, context, effective, evidence, assessment=assessment)
    initial_search = facts["initial_relax_mc_required"]
    if initial_search and not assessment and not direction:
        startup_tools = {
            "generate_branches",
            "prepare_local_batch_files",
            "pause_search",
            "restart_failed_task",
            "check_convergence",
        }
        if not unified:
            # The public runner supports diagnostic checks and validated BOHB previews.
            startup_tools.update({"run_calculation_stage", "allocate_mc_bohb"})
        allowed = [tool for tool in allowed if tool in startup_tools]
        if safe_next and safe_next.get("parameters", {}).get("mode") != "relax_mc_inputs":
            safe_next = None
        evidence["initial_relax_mc_required"] = (
            "先用当前原始 MLIP 完成首批 Relax-MC 并回收相图；没有可用 branch 时先生成 branch。"
            "历史 DFT 与新增 DFT 在搜索完成后评估。"
        )
    excluded = set((assessment or {}).get("failure_review", {}).get("ordinary_failed_ids", []))
    fixed_request = (
        mode == "interactive"
        and (continue_requested or returned or current.get("_recovery_just_approved"))
        and not getattr(agent_client, "_codex_structured", False)
        and getattr(agent_client, "_decision_source", None) != "codex"
        and not getattr(agent_client, "_frozen_dft_action", None)
        and not current.get("pending_execution_policies")
        and all(t["task_id"] in excluded for t in evidence["retryable_tasks"])
        and not evidence.get("post_mc_dft_sampling_conflict")
        and current.get("confirmed_config_version")
        and version
        and version == current.get("active_model_version")
    )
    can_advance = (
        not safe_next
        and not direction
        and not generation_required
        and not facts["model_refresh_pending"]
        and not awaiting_validation
    )
    fixed_action = None
    if can_advance and fixed_request and (post_mc or assessment):
        from phase_agent.agents.strategic.fixed_round import training_action, sampled_action
        from phase_agent.policies.workflow_policy import active_tasks, action_errors

        if not active_tasks(current):
            if assessment and "update_mlip" in allowed and current.get("confirmed_config"):
                fixed_action = training_action(current, assessment)
            elif post_mc and "select_dft_candidates" in allowed:
                fixed_action = sampled_action(current, frozen_sampling)
            if fixed_action and action_errors(fixed_action, current, effective):
                fixed_action = None
            safe_next = fixed_action
    allow_automatic_setup = (
        not unified or not message or continue_requested or returned or context.get("proposal_only")
    )
    allow_setup = can_advance and not safe_next and not assessment and allow_automatic_setup
    if (
        allow_setup
        and fixed_request
        and model_owned
        and continue_requested
        and not post_mc
        and not mp_preparation_only
        and "prepare_local_batch_files" in allowed
        and not initial_search
    ):
        from phase_agent.agents.simulation.program_checks import reserved_input_action
        from phase_agent.evidence.round_budget_evidence import round_budget_evidence

        safe_next = reserved_input_action(current)
        if (
            safe_next
            and safe_next["parameters"]["mode"] == "dft_inputs"
            and round_budget_evidence(current)["required"]
        ):
            safe_next = None
    if allow_setup:
        if not safe_next and not fixed_only:
            safe_next = _deterministic_cold_start_action(
                current,
                effective,
                allowed,
                context={**context, "decision_context": evidence},
            )
        refreshed_search = (
            generation.get("post_refresh")
            and generation.get("ready")
            and not generation.get("first_search_completed")
        )
        if (
            not safe_next
            and not post_mc
            and (not fixed_only or fixed_request)
            and (refreshed_search or has_unsearched_new_gen)
        ):
            safe_next = _deterministic_post_generation_relax_mc_action(
                current, decision_state, effective, allowed, context=context
            )
    if fixed_only and not safe_next:
        from phase_agent.agents.strategic.fixed_round import recovery_stop

        return recovery_stop(current, assessment, awaiting_validation)
    if generation_required:
        # The user requires branch generation before downstream searches in a new epoch.
        allowed = [tool for tool in allowed if tool in {"generate_branches", "pause_search"}]
        safe_next = None
        if direction:
            return {
                "status": "rejected",
                "state": current,
                "reason": "新模型刷新后须先生成新branch并展示结果；旧方向方案需重新审阅。",
            }
        if (
            "generate_branches" in allowed
            and effective.get("workflow", {}).get("direct_generation_without_llm", True)
            and allow_automatic_setup
        ):
            safe_next = _deterministic_generation_action(decision_state, effective, current=current)
    if (
        post_mc
        and not safe_next
        and not direction
        and allow_hull_branching
        and allow_automatic_setup
    ):
        hull = _hull_decision_facts(
            current, evidence, continuation_cycles_without_dft, max_post_mc_continuations
        )
        evidence["post_mc_hull_decision_facts"] = hull
        if (
            not continuation_limit_reached
            and not hull["has_remote_dft_sampling"]
            and (not hull["qbc_candidate_count"] or (hull["unexplored_count"] and not model_owned))
            and "generate_branches" in allowed
        ):
            safe_next = _deterministic_generation_action(decision_state, effective, current=current)
    planned_action = saved_followup(direction) if direction else None
    if planned_action:
        planned_action["decision_source"] = "saved_agent_direction_plan"
    action = planned_action or safe_next
    if action and not planned_action:
        from phase_agent.agents.strategic.propose_tool_action import ensure_task_key

        action = ensure_task_key(action, decision_state)
    if not action:
        from phase_agent.tools.workflows.relax_proposal_feedback import propose_with_relax_feedback

        action, prior_usage, preflight_error = propose_with_relax_feedback(
            decision_state,
            agent_client=agent_client,
            allowed_tools=allowed,
            config=config,
            propose=propose,
        )
        if prior_usage:
            current = record_budget_usage(current, {"llm_usage": prior_usage})
        if preflight_error:
            if action.get("_llm_usage"):
                current = record_budget_usage(current, {"llm_usage": action["_llm_usage"]})
            return {"status": "rejected", "state": current, "reason": preflight_error}
    from phase_agent.agents.common.dialogue_contract import (
        is_dialogue,
        dialogue_result,
    )

    if unified and is_dialogue(action):
        if action.get("_llm_usage"):
            current = record_budget_usage(current, {"llm_usage": action["_llm_usage"]})
        return dialogue_result(action, current)
    if error := model_update_error(action, current):
        return {
            "status": "not_configured",
            "state": current,
            "reason": f"训练或候选审阅条件未满足（{error}）。请核对本轮候选与训练回执。",
        }
    is_mp_preparation = (
        action.get("operation") == "prepare_mp_competing_dft"
        or (action.get("parameters") or {}).get("mode") == "mp_competing_dft_inputs"
    )
    if (
        mp_preparation_only
        and (action.get("tool") or action.get("action_type")) == "prepare_local_batch_files"
        and not is_mp_preparation
    ):
        return {
            "status": "rejected",
            "state": current,
            "reason": "当前额外开放的输入准备仅用于 MP 竞争相。",
        }
    if model_failed(action):
        return _model_rejection(action, current)
    if assessment and not is_mp_preparation:
        if not valid_post_dft_review(action):
            return {
                "status": "not_configured",
                "state": current,
                "reason": "DFT 后方案缺少误差、覆盖和微调/搜索取舍分析；未生成 branch 或训练。请继续重新评估。",
            }
        action["_post_dft_review_version"] = 5
        action["_post_dft_scope_key"] = assessment["scope_key"]
    if debug and not post_mc and not assessment and action.get("decision_source") == "rule":
        recovery = choose_debug_next_action(
            current,
            context.get("manager"),
            effective,
            allowed_tools=allowed,
            user_message=context.get("user_message"),
        )
        if recovery:
            recovery["_llm_usage"] = action.get("_llm_usage")
            recovery["fallback_reason"] = action.get("fallback_reason")
            action = recovery
    if (
        has_mc_tasks
        and action.get("tool") == "allocate_mc_bohb"
        and not is_verified_second(action, current, effective)
    ):
        safe_next = choose_debug_next_action(
            current,
            context.get("manager"),
            effective,
            allowed_tools=allowed,
            user_message="继续",
        )
        if safe_next and safe_next.get("parameters", {}).get("round_kind") == "second":
            action = safe_next
        else:
            return mc_block(current, mode, effective)
    if debug and not fixed_action:
        original_usage = action.get("_llm_usage")
        original_evidence = action.get("evidence_refs")
        action = prepare_debug(
            action, current, context, config, allowed, invocation_id=invocation_id
        )
        if original_usage:
            action["_llm_usage"] = original_usage
        if original_evidence:
            action["evidence_refs"] = original_evidence
    if action.get("_llm_usage"):
        current = record_budget_usage(
            current,
            {
                "llm_usage": action["_llm_usage"],
                "iteration": current.get("iteration", 0),
            },
        )
    mc_intent = current.get("mc_budget_intent") or {}
    if action.get("tool") == "allocate_mc_bohb" and (action.get("parameters") or {}).get(
        "mc_budget"
    ) == mc_intent.get("steps"):
        current.pop("mc_budget_intent", None)
    if mode == "interactive" and action.get("tool") == "select_dft_candidates":
        from phase_agent.tools.workflows.prepare_dft_proposal import (
            prepare_dft_proposal,
        )

        preparation = prepare_dft_proposal(
            action,
            current,
            decision_state,
            effective,
            agent_client=None if fixed_action else agent_client,
            revise=revise,
        )
        current = preparation.state
        if preparation.status == "rejected":
            return {
                "status": "rejected",
                "state": current,
                "reason": preparation.error,
                "post_dft_review": preparation.action.get("post_dft_review"),
            }
        action = preparation.action
    if action.get("tool") == "allocate_mc_bohb":
        from phase_agent.tools.workflows.prepare_mc_proposal import prepare_mc_proposal

        action, current, error = prepare_mc_proposal(
            action,
            current,
            decision_state,
            context,
            effective,
            agent_client=agent_client,
            revise=revise,
        )
        if error:
            return {"status": "rejected", "state": current, "reason": error}
    action, blocked = _attach_previews(
        action, current, context, effective, is_mp_preparation=is_mp_preparation
    )
    if blocked is not None:
        return blocked
    if direction:
        if (action.get("tool") or action.get("action_type")) not in TOOLS[direction["direction"]]:
            return {
                "status": "not_configured",
                "state": current,
                "reason": "具体方案偏离已批准方向，已拦截；未执行。",
            }
        action["_approved_direction_hash"] = direction_hash(direction)
        action.setdefault("task_key", "direction-action:" + direction_hash(direction))
    if fixed_action:
        from phase_agent.agents.strategic.fixed_round import round_record, budget_review

        action["_simulation_program"] = round_record(action, current, assessment)
        action["round_budget_review"] = budget_review(action)
    return selected(current, action)
