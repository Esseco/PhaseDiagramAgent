"""Serializable graph progress projected from durable project records."""

import json
from pathlib import Path


def scientific_progress(config_path):
    config = Path(config_path)
    settings = json.loads(config.read_text(encoding="utf-8"))
    if not settings.get("state_path"):
        return {}
    state_path = Path(settings["state_path"])
    if not state_path.is_absolute():
        state_path = config.parent / state_path
    if not state_path.is_file():
        return {}
    state = json.loads(state_path.read_text(encoding="utf-8"))
    session = None
    if settings.get("config_session_path"):
        session_path = Path(settings["config_session_path"])
        if not session_path.is_absolute():
            session_path = config.parent / session_path
        if session_path.is_file():
            session = json.loads(session_path.read_text(encoding="utf-8"))
    return project_progress(state, state_path, session=session)


def project_progress(state, state_path, *, session=None):
    """One projection shared by Studio and the authenticated status endpoint."""
    progress = {
        "active_model_version": state.get("active_model_version"),
        "pending_action_count": len(state.get("pending_execution_policies") or {}),
        "directions": [],
    }
    for job in state.get("remote_finetune_jobs", {}).values():
        handoff = job.get("training_handoff") or {}
        proposal = handoff.get("direction_proposal")
        if proposal:
            progress["directions"].append(
                {
                    "proposal": proposal,
                    "status": handoff.get("direction_status"),
                    "waiting_at": handoff.get("stage"),
                    "activated": bool(job.get("activated")),
                }
            )
    pending = state.get("pending_execution_policies") or {}
    progress["execution_approvals"] = pending
    waiting = [
        row
        for row in progress["directions"]
        if row.get("status") == "awaiting_approval"
        and row.get("waiting_at") != "execution_plan_ready"
        and not row["activated"]
    ]
    progress["waiting_for"] = (
        "direction_approval"
        if waiting
        else "execution_approval"
        if pending
        else "project_input_or_results"
    )
    from phase_agent.runtime.result_recovery_status import result_recovery_facts
    from phase_agent.runtime.partial_recovery import partial_recovery_facts

    progress["result_recoveries"] = result_recovery_facts(state)
    progress["partial_recoveries"] = partial_recovery_facts(state)
    from phase_agent.evidence.workflow_blockers import refresh_result_facts

    refresh_facts = refresh_result_facts(state)
    progress["refresh_result_facts"] = refresh_facts
    tasks = state.get("tasks") or []
    if isinstance(tasks, dict):
        tasks = list(tasks.values())
    pending_ids = {row.get("task_id") for row in tasks if row.get("status") == "pending"}
    from phase_agent.analysis.feedback.review_recovery import externally_finished

    recovered_ids = {tid for ids in externally_finished(state).values() for tid in ids}
    prepared_batches = {
        task_id: batch
        for batch in (state.get("slurm_batches") or [])
        for task_id in (batch.get("task_ids") or [])
        if task_id in pending_ids
    }
    prepared_not_submitted = bool(prepared_batches) and all(
        batch.get("status") == "prepared" and not batch.get("job_id")
        for batch in prepared_batches.values()
    )
    active = any(row.get("status") in {"pending", "running", "submitted"} for row in tasks)
    fallback = (
        "已有任务待执行或回收；下一步核对任务结果"
        if active
        else "已有任务记录；下一步评估结果并提出方案"
        if tasks
        else "尚未开始搜索；下一步生成初始结构方案，批准后执行"
    )
    progress["summary"] = (
        "等待方向审批"
        if waiting
        else "等待执行方案审批"
        if pending
        else "模型已切换，等待后续处理"
        if any(row["activated"] for row in progress["directions"])
        else "已有方向判断，等待后续处理"
        if progress["directions"]
        else fallback
    )
    from phase_agent.runtime.review_requests import pending_reviews

    progress["review_requests"] = pending_reviews(state, session)
    progress["pending_review_count"] = len(progress["review_requests"])
    progress["plan_cards"] = [row["review_card"] for row in progress["review_requests"]]
    status, label, action = "ready", "可提出下一步方案", "回复继续，由 Agent 核对现有结果并提出方案"
    from phase_agent.graphs.recovery.execution_recovery_graph import execution_recovery_report

    report = execution_recovery_report(state_path, state)
    progress["recovery_report"] = report
    reconciliation = report.get("unsettled") or []
    if reconciliation:
        status, label, action = (
            "reconciliation",
            "需要核对中断执行",
            "核对已有文件、任务和账本，再决定恢复；不要重复批准",
        )
    elif progress["review_requests"]:
        status, label, action = (
            "human_review",
            "等待人工审阅",
            "查看具体方案后批准、修改或拒绝；继续不代表批准",
        )
    elif any(row["kind"] == "blocked" for row in progress["result_recoveries"]):
        status, label, action = (
            "recovery_blocked",
            "结果回收受阻",
            "保留原包，查看具体校验错误；不要重投计算",
        )
    elif any(row["kind"] == "awaiting_verification" for row in progress["result_recoveries"]):
        status, label, action = (
            "result_verification",
            "已有结果待核验",
            "核对原作业和结果，继续回收；不要整批重投",
        )
    elif progress["partial_recoveries"]:
        status, label, action = (
            "partial_recovery",
            "结果部分回收",
            "可继续使用已回收成功结果，或只补全失败任务；不会整批重跑",
        )
    elif refresh_facts.get("status") == "waiting_results" and (
        refresh_facts.get("status_counts", {}).get("failed", 0)
        or refresh_facts.get("status_counts", {}).get("timeout", 0)
        or refresh_facts.get("discarded_unconverged_count", 0)
    ):
        failed = sum(refresh_facts["status_counts"].get(k, 0) for k in ("failed", "timeout"))
        discarded = refresh_facts["discarded_unconverged_count"]
        suspect = refresh_facts["extrapolation_review"].get("suspected_count")
        confirmed = refresh_facts["extrapolation_review"].get("failure_count")
        evidence = (f"外推失败 {confirmed} 项" if confirmed is not None else
                    f"疑似外推失败 {suspect} 项" if suspect is not None else "外推失败数量待核验")
        status, label, action = (
            "refresh_blocked", "模型刷新结果需审查",
            f"已回收失败 {failed} 项，未收敛已排除 {discarded} 项，{evidence}；外推证据不完整，灾难性遗忘和微调需进一步判断。",
        )
    elif recovered_ids and pending_ids == recovered_ids:
        status, label, action = (
            "result_verification",
            f"外部计算已完成 {len(recovered_ids)} 项，待正式验收",
            "查看 outputs 的轮次复核记录，核对原始回执。不要重新提交旧任务。",
        )
    elif prepared_not_submitted:
        status, label, action = (
            "prepared_not_submitted",
            "任务输入已准备但未确认提交",
            "按登记的 input 目录提交原有脚本；提交后回复继续并回传对应 output，不要重复生成输入",
        )
    elif any(row.get("status") == "running" for row in tasks):
        status, label, action = (
            "task_running",
            "计算任务记录为运行中",
            "核对超算状态并回传结果；Studio 聊天状态不代表超算状态",
        )
    elif active:
        status, label, action = (
            "external_results",
            "等待任务执行或结果回传",
            "确认已提交任务，回传结果后回复继续；未回传结果不算完成",
        )
    progress["waiting_state"] = {"kind": status, "label": label, "next_action": action}
    progress["summary"] = label
    return progress
