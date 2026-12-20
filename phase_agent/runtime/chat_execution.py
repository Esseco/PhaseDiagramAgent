"""Build one approved workflow call from a user turn; no HTTP dependencies."""

from phase_agent.tools.step_runner.file_protocol import read_json


_STALE_LIFECYCLE_ERRORS = {
    "Cannot replay a new invocation after an execution or approval stage",
    "Lifecycle configuration changed; cannot replay old invocation",
}


def _stale_lifecycle_reconciliation(handler, invocation_id, error):
    """Return a read-only result for a stale lifecycle checkpoint.

    The durable runner deliberately refuses to replay an unsafe checkpoint.
    Chat must expose that boundary as a normal reconciliation result instead
    of surfacing an uncaught exception (or attempting a second invocation).
    """
    state = read_json(handler.state_path, {}) or {}
    from phase_agent.tools.state.execution_receipts import recovery_report
    from phase_agent.runtime.chat_state_presentation import waiting_training_job
    from phase_agent.runtime.review_requests import pending_reviews
    from phase_agent.tools.workflows.recover_saved_results import _training_return_facts

    report = recovery_report(handler.state_path, state)
    training = waiting_training_job(state)
    training_returns = (
        any(
            (state.get("remote_finetune_jobs") or {}).get(row["job_id"]) is training
            for row in _training_return_facts(state)
        )
        if training
        else False
    )
    if (
        report.get("status") == "clear"
        and not report.get("unsettled")
        and training
        and not training_returns
        and not pending_reviews(state)
    ):
        # The input-generation action already settled. A checkpoint refusing
        # replay is not evidence of an interrupted business action. Report the
        # registered handoff without re-entering the runner or claiming work.
        return {
            "status": "awaiting_remote_training",
            "state": state,
            "submitted": False,
            "steps_executed": 0,
            "checkpoint_replay_skipped": True,
        }
    identity = {
        "invocation_id": invocation_id,
        "tool": "scientific_lifecycle",
    }
    return {
        "status": "execution_reconciliation_required",
        "state": state,
        "recovery_report": {
            "unsettled": [
                {
                    "identity": identity,
                    "reason": "stale_lifecycle_checkpoint",
                    "next_action": (
                        "核对旧生命周期检查点、动作审批及执行回执后再提出新方案；本轮未重放原动作。"
                    ),
                }
            ],
            "checks": [],
        },
        "reason": str(error),
        "submitted": False,
        "steps_executed": 0,
    }


def run_workflow_turn(
    handler,
    invocation_id,
    human_feedback,
    user_message,
    *,
    approve_config_migration=False,
    dft_recovery_decision=None,
    explicit_branch_request=False,
    fixed_recovery=False,
):
    if isinstance(human_feedback, dict) and human_feedback.get("decision") == "approve":
        from phase_agent.evidence.project_authority import project_identity

        state = read_json(handler.state_path, {}) or {}
        if not project_identity(state)["model_consistent"]:
            return {
                "status": "proposal_context_changed",
                "state": state,
                "reason": "当前模型版本与文件登记不一致，需先核对；未执行。",
                "submitted": False,
                "steps_executed": 0,
            }
        pending = (state.get("pending_execution_policies") or {}).get(invocation_id) or {}
        if pending.get("project_identity") and pending["project_identity"] != project_identity(
            state
        ):
            return {
                "status": "proposal_context_changed",
                "state": state,
                "reason": "当前模型文件或生效设置已变化，需更新具体方案；未执行。",
                "submitted": False,
                "steps_executed": 0,
            }
    workflow = handler.workflow
    if workflow is None:
        from phase_agent.runtime.main import run_workflow

        workflow = run_workflow
    kwargs = {
        key: value
        for key, value in handler.workflow_kwargs.items()
        if key
        not in {
            "state",
            "execution_mode",
            "human_feedback",
            "replay_record",
            "max_steps",
            "invocation_id",
            "state_path",
            "config_session_path",
        }
    }
    # The config session can be confirmed by another project entry point while
    # this handler remains alive. Use the current saved session for each turn.
    from phase_agent.runtime.project_context import current_config_session

    if "config_session" in kwargs or getattr(handler, "config_session_path", None):
        session = current_config_session(handler)
        client = kwargs.get("agent_client")
        proposal = bool(
            getattr(client, "_frozen_generation_draft", False)
            or getattr(client, "_bound_branch_relax_draft", False)
        )
        reviewed = False
        if isinstance(human_feedback, dict) and human_feedback.get("decision") == "approve":
            raw = (pending.get("agent_proposal") or {}).get("raw_action") or {}
            from phase_agent.agents.simulation.program_checks import is_bound_branch_relax

            reviewed = (
                (raw.get("_decision_team") or {}).get("backend") == "codex_native"
                and (
                    raw.get("operation") == "generate_branches"
                    or is_bound_branch_relax(raw)
                )
            )
        if (proposal or reviewed) and not approve_config_migration:
            bound = (read_json(handler.state_path, {}) or {}) if proposal else state
            version = bound.get("confirmed_config_version")
            config = bound.get("confirmed_config")
            if version and isinstance(config, dict) and session.get("status") == "confirmed":
                # The local action is approved against the running configuration.
                # A newer session snapshot belongs to a separate migration.
                session = {
                    **session,
                    "confirmed_snapshot": {"config_version": version, "config": config},
                }
        kwargs["config_session"] = session
    kwargs["user_message"] = user_message
    if getattr(handler, "unified_dialogue", False):
        kwargs["unified_dialogue"] = True
    if dft_recovery_decision is not None:
        kwargs["dft_recovery_decision"] = dft_recovery_decision
    if approve_config_migration:
        # This approval only authorizes a safe, versioned config migration;
        # it never approves a scientific action or remote submission.
        kwargs["approve_budget_extension"] = True
    if kwargs.get("frozen_selection_only"):

        def reject_new_decision(_payload):
            raise ValueError("原选点复用请求禁止重新调用决策模型")

        kwargs["agent_client"] = reject_new_decision
    base_agent_client = kwargs.get("agent_client")
    from phase_agent.agents.exploration.resolve_explicit_generation_request import (
        resolve_explicit_generation_request,
    )
    from phase_agent.tools.local.rebuild_relax_inputs import (
        is_relax_rebuild_request,
        plan_relax_rebuild,
    )

    if (
        callable(base_agent_client)
        or explicit_branch_request
        or is_relax_rebuild_request(user_message)
    ):

        def user_contextualized_agent(payload):
            # Codex structured proposals already contain the validated action and
            # decision context. Re-running the Agent summary model would duplicate
            # generation and can mutate a plan that is meant to follow the saved
            # Agent memory verbatim.
            if getattr(base_agent_client, "_codex_structured", False):
                return base_agent_client(payload)
            if not getattr(handler, "unified_dialogue", False) and is_relax_rebuild_request(
                user_message
            ):
                plan = plan_relax_rebuild(
                    read_json(handler.state_path, {}) or {},
                    kwargs["run_config"]["upload_batches_directory"],
                )
                return {
                    "tool": "prepare_local_batch_files",
                    "task_key": f"rebuild-relax:{invocation_id}",
                    "target_ids": [],
                    "budget": 0.0,
                    "parameters": {
                        "mode": "relax_inputs",
                        "rebuild_inputs": True,
                        "cleanup_plan": plan,
                    },
                    "reason": f"请确认旧批次尚未在超算提交；批准后删除 {len(plan['directories'])} 个旧输入批次并重建，保留原结构、任务编号和预算。",
                    "expected_purpose": "重建Relax输入，每个作业最多100个结构；不提交计算。",
                }
            direct_action = (
                None
                if callable(base_agent_client)
                else resolve_explicit_generation_request(
                    user_message,
                    allowed_tools=payload.get("allowed_tools") or [],
                    state=payload.get("state") or {},
                )
            )
            if direct_action is not None:
                direct_action["task_key"] = f"generate_branches:user-request:{invocation_id}"
                return direct_action
            if not callable(base_agent_client):
                raise ValueError("DeepSeek Agent 未配置")
            from time import monotonic
            from phase_agent.runtime.turn_process import process_event, record_timing

            started = monotonic()
            outcome = "失败"
            try:
                from phase_agent.runtime.project_context import handler_project_context

                actual = handler_project_context(handler, read_json(handler.state_path, {}) or {})
                observed = payload.get("state") or {}
                observed = observed if isinstance(observed, dict) else {}
                card = {
                    **(observed.get("current_project") or actual),
                    "project": actual["project"],
                    "project_path": actual["project_path"],
                    "draft": actual["draft"],
                    "editable_file": actual.get("editable_file"),
                }
                from phase_agent.evidence.requests import request_summary_first

                response = request_summary_first(
                    base_agent_client,
                    {
                        **payload,
                        "state": {**observed, "current_project": card}
                        if isinstance(payload.get("state"), dict)
                        else payload.get("state"),
                        "decision_context": {
                            **(payload.get("decision_context") or {}),
                            "current_project": card,
                        },
                        "user_instruction": user_message,
                        "conversation_facts": {
                            **getattr(handler, "turn_context", {}),
                            "current_project": card,
                            "project_settings": card["configuration"]["effective_settings"],
                        },
                    },
                )
                outcome = "已返回"
                return response
            finally:
                elapsed = monotonic() - started
                record_timing(
                    "search_model",
                    elapsed,
                    category="cache"
                    if getattr(base_agent_client, "last_call_reused", False)
                    else "model",
                    status=outcome,
                    mode=payload.get("mode"),
                )
                process_event(
                    "模型调用耗时",
                    {
                        "mode": payload.get("mode"),
                        "耗时秒": round(elapsed, 3),
                        "结果": outcome,
                    },
                )

        from phase_agent.models.capabilities import copy_model_capabilities

        copy_model_capabilities(base_agent_client, user_contextualized_agent)
        kwargs["agent_client"] = user_contextualized_agent
        user_contextualized_agent._failed_retry_target = getattr(
            base_agent_client, "_failed_retry_target", None
        )
        user_contextualized_agent.decision_backend = handler.decision_backend
        user_contextualized_agent._decision_source = getattr(
            base_agent_client, "_decision_source", None
        )
        user_contextualized_agent._codex_structured = getattr(
            base_agent_client, "_codex_structured", False
        )
        user_contextualized_agent._frozen_refresh_draft = getattr(
            base_agent_client, "_frozen_refresh_draft", False
        )
    if fixed_recovery:
        from phase_agent.runtime.codex.no_project_model import FixedRecovery

        kwargs["agent_client"] = FixedRecovery()
        kwargs["unified_dialogue"] = True
    try:
        return workflow(
            **kwargs,
            execution_mode="interactive",
            human_feedback=human_feedback,
            max_steps=1,
            invocation_id=invocation_id,
            state_path=str(handler.state_path),
        )
    except ValueError as error:
        if str(error) not in _STALE_LIFECYCLE_ERRORS:
            raise
        return _stale_lifecycle_reconciliation(handler, invocation_id, error)
