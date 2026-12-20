"""After activation, propose refresh inputs through the existing workflow gate."""


def propose_refresh_after_activation(handler, result, previous_version):
    state = result["state"]
    active = state.get("active_model_version")
    refresh = state.get("model_refresh") or {}
    if (
        not active
        or active == previous_version
        or refresh.get("new_model_version") != active
        or refresh.get("status") != "approval_required"
    ):
        return None
    from phase_agent.graphs.invocation_context import new_invocation
    from phase_agent.graphs.dialogue.support import bind_presented_proposal
    from phase_agent.tools.step_runner.file_protocol import read_json
    from phase_agent.runtime.workflow_reply_presentation import format_workflow_reply

    try:
        following = handler._run(
            new_invocation(),
            None,
            "按已批准的首批范围核对并准备本地刷新输入，范围变化则重新提请审批，不提交。"
            if refresh.get("approved_first_inputs")
            else "请展示刷新文件的目标、范围和预算，询问是否批准生成文件，不执行或提交。",
        )
        reply = format_workflow_reply(following, handler.state_path)
        if following.get("status") == "awaiting_approval":
            bind_presented_proposal(handler, read_json(handler.state_path, {}) or {})
    except Exception as error:
        # Activation is already persisted: never turn a preview failure into a
        # failed activation that a caller could retry or roll back.
        return {
            "status": "refresh_proposal_failed",
            "activation_status": "activated",
            "reason": f"结果：新模型已切换。生成刷新文件方案失败：{type(error).__name__}: {error}。请修复后重新提出刷新方案；不要重复切换模型。",
        }
    return {
        "status": following.get("status"),
        "activation_status": "activated",
        "result": following,
        "reason": "结果：新模型已切换。\n" + reply,
    }
