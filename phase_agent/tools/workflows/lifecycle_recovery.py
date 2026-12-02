"""Result collection, scientific feedback, waiting and round assessment."""

from copy import deepcopy
from phase_agent.interface_compatibility import call_with_optimizations
from phase_agent.runtime.turn_process import timed_call
from phase_agent.tools.state.reconcile_task_results import reconcile_task_results
from phase_agent.tools.workflows.apply_scientific_feedback import apply_scientific_feedback
from phase_agent.tools.workflows.lifecycle_support import (
    _save_runner_state,
    _branch_candidates_for_agent,
    _count_newly_recovered,
    _dft_comparison_evaluator,
)


def _collect_workflow_results(frame):
    automatic_results = frame["automatic_results"]
    collection_report = frame["collection_report"]
    loaded_state = frame["loaded_state"]
    manager = frame["manager"]
    task_runner = frame["task_runner"]
    result_collector = frame["result_collector"]
    recovered_results = frame["recovered_results"]
    effective_config = frame["effective_config"]
    execution_mode = frame["execution_mode"]
    runtime_adapters = frame["runtime_adapters"]
    state_path = frame["state_path"]
    from phase_agent.tools.state.restore_generation_gate import restore_generation_gate

    loaded_state = timed_call(
        "history_generation_gate",
        call_with_optimizations,
        restore_generation_gate,
        loaded_state,
        manager,
        _optimizations={"_owned": True},
        category="processing",
    )
    from phase_agent.tools.local.recover_remote_training import recover_remote_training

    loaded_state, training_returns = timed_call(
        "training_return_inspection",
        call_with_optimizations,
        recover_remote_training,
        loaded_state,
        _optimizations={"_owned": True},
        category="processing",
    )
    recovery_before = {
        key: (row.get("import_checksum"), row.get("formal_recovery_status"))
        for key, row in (loaded_state.get("relax_mc_batches") or {}).items()
    }
    if loaded_state.get("relax_mc_batches"):
        from phase_agent.tools.relax_mc_batch.results import recover_available

        loaded_state = timed_call(
            "relax_mc_return_inspection",
            call_with_optimizations,
            recover_available,
            loaded_state,
            {
                "manager": manager,
                "effective_config": effective_config,
                "config_version": frame["snapshot"]["config_version"],
                "phase_references": frame["phase_references"],
            },
            _optimizations={"_owned": True},
            category="processing",
        )
    recovery_after = {
        key: (row.get("import_checksum"), row.get("formal_recovery_status"))
        for key, row in (loaded_state.get("relax_mc_batches") or {}).items()
    }
    collector = task_runner or result_collector
    if collector is not None:
        if hasattr(collector, "collect_results_with_report"):
            collected = timed_call(
                "scientific_return_collection",
                collector.collect_results_with_report,
                loaded_state,
                category="processing",
            )
            automatic_results = collected["results"]
            collection_report = collected["report"]
        else:
            automatic_results = collector.collect_results(loaded_state)
    from phase_agent.persistence.shared_dft import publish, import_records, reusable_results

    publish(loaded_state, manager, effective_config)
    import_records(loaded_state, effective_config)
    shared_results = reusable_results(loaded_state, manager, effective_config)
    combined_results = [*(recovered_results or []), *automatic_results, *shared_results]
    pre_reconciled = timed_call(
        "history_task_reconciliation",
        call_with_optimizations,
        reconcile_task_results,
        loaded_state,
        combined_results,
        _optimizations={"_owned": True},
        category="processing",
    )
    from phase_agent.tools.workflows.comparison_model_registry import remember_comparison_models

    remember_comparison_models(pre_reconciled["state"], effective_config)
    if execution_mode == "interactive":
        from phase_agent.tools.state.dft_recovery_decision import update_dft_recovery_question

        pre_reconciled["state"] = timed_call(
            "dft_recovery_question_refresh",
            call_with_optimizations,
            update_dft_recovery_question,
            pre_reconciled["state"],
            runtime_adapters.get("dft_recovery_decision"),
            _optimizations={"_owned": not combined_results},
            category="processing",
        )
    runtime_state_path = state_path or effective_config.get("state_path")
    phase_cache_path = runtime_adapters.get("phase_identification_cache_path")
    if phase_cache_path is None and runtime_state_path:
        from phase_agent.configuration.session.phase_cache_location import phase_cache_location

        phase_cache_path = phase_cache_location(runtime_state_path)
    return {
        **frame,
        "training_returns": training_returns,
        "relax_recovery_updated": recovery_before != recovery_after,
        "loaded_state": loaded_state,
        "automatic_results": automatic_results,
        "collection_report": collection_report,
        "combined_results": combined_results,
        "pre_reconciled": pre_reconciled,
        "runtime_state_path": runtime_state_path,
        "phase_cache_path": phase_cache_path,
    }


def _advance_training_workflow(frame, *, graph=None):
    from phase_agent.tools.local.training_handoff import advance_training_handoffs

    current, waits = call_with_optimizations(
        advance_training_handoffs,
        frame["pre_reconciled"]["state"],
        frame["effective_config"],
        state_path=frame.get("state_path") or frame["effective_config"].get("state_path"),
        graph=graph,
        _optimizations={"_owned": True},
    )
    frame["pre_reconciled"]["state"] = current
    return {**frame, "loaded_state": current, "training_handoffs": waits}


def _review_training_direction(frame):
    from phase_agent.tools.local.training_agent_review import review_training_choice

    feedback = frame.get("human_feedback")
    decision = feedback.get("decision") if isinstance(feedback, dict) else feedback
    message = (frame.get("runtime_adapters") or {}).get("user_message")
    if decision in {"approve", "reject", "confirm_sensitive"}:
        message = None  # Approval consumes the saved plan; it never requests a new review.
    current, waits = review_training_choice(
        frame["pre_reconciled"]["state"],
        frame.get("training_handoffs") or [],
        frame.get("agent_client"),
        state_path=frame.get("state_path") or frame.get("runtime_state_path"),
        user_message=message,
    )
    frame["pre_reconciled"]["state"] = current
    return {**frame, "loaded_state": current, "training_handoffs": waits}


def _analyze_workflow_results(frame):
    pre_reconciled = frame["pre_reconciled"]
    combined_results = frame["combined_results"]
    manager = frame["manager"]
    effective_config = frame["effective_config"]
    runtime_adapters = frame["runtime_adapters"]
    phase_references = frame["phase_references"]
    phase_cache_path = frame["phase_cache_path"]
    execution_mode = frame["execution_mode"]
    collection_report = frame["collection_report"]
    from phase_agent.tools.workflows.saved_dft_input_frame import reuse_exact_after_collection

    reuse = reuse_exact_after_collection(frame)
    if reuse:
        feedback = {
            "state": pre_reconciled["state"],
            "recorded": [],
            "rejected": [],
            "feedback_count": 0,
        }
    else:
        feedback = timed_call(
            "scientific_feedback_processing",
            call_with_optimizations,
            apply_scientific_feedback,
            pre_reconciled["state"],
            combined_results,
            manager=manager,
            ledger_path=effective_config.get("ledger_path"),
            phase_diagram_directory=effective_config.get("phase_diagram_directory"),
            final_frame_mlip_evaluator=_dft_comparison_evaluator(
                runtime_adapters, effective_config, pre_reconciled["state"]
            ),
            active_model_version=(effective_config.get("mlip") or {}).get("version")
            or (effective_config.get("mlip") or {}).get("name"),
            phase_references=phase_references,
            phase_identification_cache_path=phase_cache_path,
            _optimizations={"_owned": True},
            category="processing",
        )
    from phase_agent.analysis.phase.update_local_mlip_hull_pool import update_local_mlip_hull_pool
    from phase_agent.tools.cost.gpu_usage_ledger import update_gpu_usage

    timed_call(
        "history_gpu_accounting",
        update_gpu_usage,
        feedback["state"],
        effective_config,
        combined_results,
        category="processing",
    )

    feedback["state"] = timed_call(
        "mlip_pool_processing",
        call_with_optimizations,
        update_local_mlip_hull_pool,
        feedback["state"],
        config=effective_config,
        path=effective_config.get("branch_energy_pool_ledger_path"),
        _optimizations={"_owned": True},
        category="processing",
    )
    feedback["state"]["budget_limits"] = deepcopy(effective_config.get("budgets") or {})
    feedback["state"]["branch_candidates"] = _branch_candidates_for_agent(manager)
    total_limit = (effective_config.get("budgets") or {}).get("total_relative_cost")
    if total_limit is not None:
        used = float(
            (feedback["state"].get("budget_usage") or {}).get("total_relative_cost", 0) or 0
        )
        reserved = float(feedback["state"].get("reserved_relative_cost", 0) or 0)
        feedback["state"]["budget_remaining"] = max(0.0, float(total_limit) - used - reserved)
    else:
        feedback["state"]["budget_remaining"] = None
    recovered_count = _count_newly_recovered(pre_reconciled["reconciled"])
    from phase_agent.tools.remote.summarize_manual_upload_wait import summarize_manual_upload_wait

    manual_wait = (
        summarize_manual_upload_wait(feedback["state"], recovered_count=recovered_count)
        if execution_mode == "interactive"
        else None
    )
    if manual_wait is not None and collection_report is not None:
        manual_wait["result_collection"] = deepcopy(collection_report)
    from phase_agent.tools.local.rebuild_relax_inputs import is_relax_rebuild_request

    rebuilding = is_relax_rebuild_request(runtime_adapters.get("user_message")) or any(
        (((row.get("agent_proposal") or {}).get("raw_action") or {}).get("parameters") or {}).get(
            "rebuild_inputs"
        )
        for row in feedback["state"].get("pending_execution_policies", {}).values()
    )
    recovery_question = feedback["state"].get("pending_dft_recovery_question")
    return {
        **frame,
        "feedback": feedback,
        "idle_exact_feedback_reused": reuse,
        "recovered_count": recovered_count,
        "manual_wait": manual_wait,
        "rebuilding": rebuilding,
        "recovery_question": recovery_question,
    }


def _workflow_wait_gate(frame):
    recovery_question = frame["recovery_question"]
    execution_mode = frame["execution_mode"]
    feedback = frame["feedback"]
    state_path = frame["state_path"]
    effective_config = frame["effective_config"]
    recovered_count = frame["recovered_count"]
    collection_report = frame["collection_report"]
    snapshot = frame["snapshot"]
    pre_reconciled = frame["pre_reconciled"]
    manual_wait = frame["manual_wait"]
    rebuilding = frame["rebuilding"]
    retry_input_only = _failed_retry_input_only(frame)
    runtime_path = state_path or effective_config.get("state_path")
    from phase_agent.tools.workflows.reference_dft_startup import startup_gate

    human = frame.get("human_feedback")
    startup = startup_gate(
        feedback["state"],
        effective_config,
        message=(frame.get("runtime_adapters") or {}).get("user_message"),
        decision=human.get("decision") if isinstance(human, dict) else human,
    )
    if startup is not None:
        _save_runner_state(startup["state"], runtime_path)
        return startup
    if runtime_path:
        from phase_agent.graphs.recovery.execution_recovery_graph import execution_recovery_report

        report = execution_recovery_report(runtime_path, feedback["state"])
        feedback["state"]["execution_recovery_report"] = report
        if report["unsettled"]:
            _save_runner_state(feedback["state"], runtime_path)
            return {
                "status": "execution_reconciliation_required",
                "state": feedback["state"],
                "recovery_report": report,
                "steps_executed": 0,
                "submitted": False,
                "recovered_count": recovered_count,
            }
    from phase_agent.evidence.dft_failure_policy import (
        completed_failure_batches,
        diagnose_failure_batch,
        valid_failure_diagnosis,
    )

    failure_batches = completed_failure_batches(
        feedback["state"], pre_reconciled.get("reconciled") or []
    )
    if failure_batches:
        state = feedback["state"]
        history = state.setdefault("dft_failure_reviews", [])
        prior = {r.get("batch", {}).get("failure_evidence_digest"): r for r in history}
        reports, changed = [], False
        for batch in failure_batches:
            digest = batch["failure_evidence_digest"]
            existing = prior.get(digest)
            if existing and valid_failure_diagnosis(existing):
                reports.append({**deepcopy(existing), "batch": batch})
                continue
            # A diagnostic request without a usable client is not analysis.
            # Retry only when a compatible client becomes available.
            from phase_agent.agents.simulation.agent import client_for

            if existing and client_for(frame.get("agent_client")) is None:
                reports.append({**deepcopy(existing), "batch": batch})
                continue
            report = diagnose_failure_batch(batch, frame.get("agent_client"))
            if report.get("llm_usage"):
                from phase_agent.agents.simulation.agent import _record_usage

                _record_usage(state, report["llm_usage"])
            item = {"batch": batch, **report}
            history.append(deepcopy(item))
            reports.append(item)
            changed = True
        pending = [r for r in reports if not valid_failure_diagnosis(r)]
        state["dft_failure_guard"] = {
            "status": "awaiting_analysis" if pending else "analyzed",
            "threshold": 0.2,
            "batches": [deepcopy(r["batch"]) for r in reports],
            "reports": deepcopy(reports),
            "instruction": "DFT失败达到20%：先核查原因和风险；保留成功结果，不自动重试或创建后续计算。"
            "分析后由 Strategic 提出具体方案并沿用既有审批；未回收任务不视为失败。",
        }
        if changed or pending:
            _save_runner_state(state, runtime_path)
            return {
                "status": "dft_failure_review",
                "state": state,
                "dft_failure_reviews": reports,
                "steps_executed": 0,
                "submitted": False,
                "recovered_count": recovered_count,
            }
    else:
        feedback["state"].pop("dft_failure_guard", None)
    training_waits = frame.get("training_handoffs") or []
    review_ready = bool(training_waits) and all(
        row.get("stage")
        in {"validation_prerequisites_required", "execution_plan_ready", "execution_plan_approved"}
        and row.get("cv_review")
        for row in training_waits
    )
    if review_ready:
        feedback["state"]["training_validation_planning"] = {
            "status": "active",
            "scope": {
                "model_version": feedback["state"].get("active_model_version"),
                "config_version": feedback["state"].get("confirmed_config_version"),
            },
            "reviews": [deepcopy(row["cv_review"]) for row in training_waits],
            "agent_model_reviews": [
                deepcopy(candidate.get("agent_review"))
                for candidate in feedback["state"].get("candidate_models", {}).values()
                if candidate.get("old_model_version")
                == feedback["state"].get("active_model_version")
                and candidate.get("agent_review")
            ],
            "instruction": "微调后已有方向与具体计划。复用保存的followup_action，经现有动作校验形成完整执行方案，统一展示执行范围、成本与目的，一次审批确认方向和本次动作。不要重新选择方向，不默认改为独立验证配置，不重复本轮训练或自动激活；新增科学动作仍另行审批。",
        }
        pending = feedback["state"].get("pending_execution_policies") or {}
        for record_id, record in list(pending.items()):
            proposal = record.get("agent_proposal") or {}
            action = proposal.get("raw_action") or {}
            if (
                action.get("tool")
                or action.get("action_type")
                or proposal.get("recommended_action")
            ) == "update_mlip":
                feedback["state"].setdefault("superseded_training_proposals", []).append(
                    {
                        "record_id": record_id,
                        "record": deepcopy(record),
                        "reason": "Training results already recovered; proceed to validation planning.",
                    }
                )
                pending.pop(record_id)
        # Training report is evidence for the next action, not an external-result wait.
    if training_waits and not review_ready:
        from phase_agent.persistence.memory.collect_memory_candidates import (
            collect_memory_candidates,
        )

        feedback["state"] = collect_memory_candidates(feedback["state"])
        _save_runner_state(feedback["state"], runtime_path)
        return {
            "status": "training_handoff",
            "state": feedback["state"],
            "training_handoffs": frame["training_handoffs"],
            "reason": "\n".join(row["reason"] for row in frame["training_handoffs"]),
            "steps_executed": 0,
            "submitted": False,
        }
    if frame.get("training_returns") and "training_handoffs" not in frame:
        from phase_agent.tools.local.recover_remote_training import training_result_message

        _save_runner_state(feedback["state"], runtime_path)
        return {
            "status": "training_results_received",
            "state": feedback["state"],
            "reason": "\n".join(training_result_message(r) for r in frame["training_returns"]),
            "steps_executed": 0,
            "submitted": False,
        }
    if recovery_question and execution_mode == "interactive" and not retry_input_only:
        _save_runner_state(feedback["state"], state_path or effective_config.get("state_path"))
        return {
            "status": "awaiting_dft_recovery_decision",
            "state": feedback["state"],
            "dft_recovery_question": recovery_question,
            "steps_executed": 0,
            "submitted": False,
            "scientific_feedback": {
                key: value for key, value in feedback.items() if key != "state"
            },
            "recovered_count": recovered_count,
            "result_collection": collection_report,
            "effective_config": effective_config,
            "config_version": snapshot["config_version"],
            "reconciled": pre_reconciled["reconciled"],
        }
    from phase_agent.tools.workflows.model_refresh_state import refresh_active
    from phase_agent.tools.workflows.manual_dft_coexistence import allowed as disjoint_frozen_dft
    from phase_agent.tools.workflows.manual_training_coexistence import allowed as verified_training

    if (
        manual_wait
        and not rebuilding
        and not retry_input_only
        and not disjoint_frozen_dft(frame)
        and not verified_training(frame)
        and not refresh_active(feedback["state"])
    ):
        wait_state = feedback["state"]
        _save_runner_state(wait_state, state_path or effective_config.get("state_path"))
        return {
            "status": "awaiting_manual_submission",
            "state": wait_state,
            "manual_wait": manual_wait,
            "recovered_count": recovered_count,
            "scientific_feedback": {
                key: value for key, value in feedback.items() if key != "state"
            },
            "reconciled": pre_reconciled["reconciled"],
            "steps_executed": 0,
            "submitted": False,
            "config_version": snapshot["config_version"],
            "effective_config": effective_config,
            "result_collection": collection_report,
        }
    return frame


def _failed_retry_input_only(frame):
    """Let an explicit failed-task input request reach normal validation/approval.

    Other pending tasks and their recovery question remain unchanged.
    """
    state = frame["feedback"]["state"]
    target = getattr(frame.get("agent_client"), "_failed_retry_target", None)
    if target is None and frame.get("human_feedback"):
        for record in state.get("pending_execution_policies", {}).values():
            proposal = record.get("agent_proposal") or {}
            action = proposal.get("raw_action") or proposal
            parameters = action.get("parameters") or {}
            if (action.get("tool") or action.get("action_type")) == "restart_failed_task" and (
                parameters.get("prepare_inputs_after_approval")
                or parameters.get("repair_profile") == "dft_recalculation"
            ):
                targets = action.get("target_ids") or []
                if targets and (
                    len(targets) == 1
                    or parameters.get("repair_profile")
                    in {"vasp_symmetry_single_gpu", "dft_scf_diagnostic", "dft_recalculation"}
                ):
                    target = targets[0]
                    break
    return bool(
        target
        and any(
            t.get("task_id") == target
            and t.get("stage") in {"dft_single_point", "dft_relax"}
            and t.get("status") in {"failed", "timeout"}
            for t in state.get("tasks", [])
        )
    )


def _assess_workflow_round(frame):
    feedback = frame["feedback"]
    effective_config = frame["effective_config"]
    manager = frame["manager"]
    runtime_adapters = frame["runtime_adapters"]
    state_path = frame["state_path"]
    from phase_agent.evidence.post_dft_assessment import post_dft_assessment
    from phase_agent.tools.workflows.refresh_dft_comparisons import refresh_dft_comparisons

    assessment = timed_call(
        "round_dft_assessment", post_dft_assessment, feedback["state"], effective_config
    )
    if frame.get("idle_exact_feedback_reused") and (
        not assessment or assessment.get("status") == "evaluated"
    ):
        from phase_agent.analysis.convergence.feedback_cycles import record_feedback_cycle

        timed_call("round_feedback_cycle", record_feedback_cycle, feedback["state"])
        timed_call(
            "round_state_save",
            _save_runner_state,
            feedback["state"],
            state_path or effective_config.get("state_path"),
            category="io",
        )
        return {**frame, "feedback": feedback}
    before_state = feedback["state"]
    feedback["state"] = timed_call(
        "round_same_frame_checks",
        refresh_dft_comparisons,
        before_state,
        assessment=assessment,
        manager=manager,
        evaluator=_dft_comparison_evaluator(runtime_adapters, effective_config, before_state),
    )
    comparisons_refreshed = feedback["state"] is not before_state
    # Persist analysis products before asking the LLM what to do next. The
    # proposal must follow the recovered-round analysis, not precede its export.
    from phase_agent.analysis.feedback.export_dft_products import export_dft_products

    phase_diagram_directory = effective_config.get("phase_diagram_directory")
    if comparisons_refreshed or not export_dft_products(
        feedback["state"], phase_diagram_directory, check_reuse_only=True
    ):
        timed_call(
            "round_dft_export",
            export_dft_products,
            feedback["state"],
            phase_diagram_directory,
        )
    from phase_agent.analysis.convergence.feedback_cycles import record_feedback_cycle

    timed_call("round_feedback_cycle", record_feedback_cycle, feedback["state"])
    timed_call(
        "round_state_save",
        _save_runner_state,
        feedback["state"],
        state_path or effective_config.get("state_path"),
        category="io",
    )
    return {
        **frame,
        "feedback": feedback,
    }
