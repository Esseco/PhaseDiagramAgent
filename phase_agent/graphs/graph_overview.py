"""Read-only documentation projection of compiled graphs; never invokes them."""

LABELS = {
    "prepare_evidence": "绑定本轮科学事实",
    "consultation_plan": "Strategic 确定咨询范围",
    "exploration": "探索专家",
    "reliability": "可靠性专家",
    "scientific_proposal": "普通对话或兼容提案",
    "coordinated_proposal": "Strategic 综合形成一个方案",
    "simulation_plan": "Simulation 执行规划（灰色角色）",
    "simulation_check": "Simulation 结果检查与异常诊断",
    "validate_proposal": "校验最终提案",
    "receive_message": "接收并检查消息",
    "agent": "对话与决策流程",
    "respond": "输出回复",
    "read_project": "读取项目",
    "prepare_context": "准备上下文与控制请求",
    "decide": "Agent理解与决策",
    "configure": "修改配置",
    "inspect_configuration": "查看配置",
    "review": "处理人工审批",
    "scientific_workflow": "科研流程",
    "present": "整理答复",
    "initialize": "加载已确认项目",
    "observe": "回收与核对事实",
    "wait": "判断是否等待",
    "analyze": "分析本轮事实",
    "react": "单次模型决策、审批与执行",
    "finalize": "保存结果",
    "branch_search": "生成与去重branch",
    "structure_and_batch_inputs": "筛选结构与准备批次输入（Relax/MC/DFT）",
    "mc_search": "分配MC搜索",
    "dft_inputs": "筛选DFT并准备输入",
    "mlip_finetune": "准备MLIP微调训练输入",
    "model_refresh": "新模型刷新结构",
    "convergence_and_control": "收敛、暂停与维护",
    "__start__": "开始",
    "__end__": "返回本次结果",
    "initialize_confirmed_run": "加载已确认运行",
    "collect_and_reconcile": "回收与核对结果",
    "batch_recovery": "Relax/MC/DFT回收汇合子图",
    "wait_for_project_input": "等待审批或结果回传（原生暂停）",
    "edge_direction_review": "Agent方向判断（执行前审批）",
    "training_lifecycle": "训练回收与原生暂停子图",
    "scientific_feedback": "分析科学反馈",
    "results_wait_gate": "判断是否等待回传",
    "assess_and_export_round": "评估本轮并更新输出",
    "bounded_action_graph": "执行并记录本轮唯一动作",
    "prepare_inputs_and_finalize": "汇总本次结果",
    "initialize_action": "初始化动作与防重检查",
    "model_refresh_barrier": "检查模型刷新前置条件",
    "prepare_proposal": "形成决策与方案",
    "approval_gate": "执行审批策略：待确认则返回",
    "validate_action": "校验权限、参数与预算",
    "audit_outcome": "审计动作结果",
    "selected_scientific_action": "执行唯一获准动作：准备输入或其他操作",
}


def mermaid_overview(compiled_graph, *, group_tools=False):
    """Collapse only tool leaves in the documentation, not the executable graph."""
    topology = compiled_graph.get_graph()

    def project(name):
        return "selected_scientific_action" if group_tools and name.startswith("tool__") else name

    names = list(dict.fromkeys(project(name) for name in topology.nodes))
    identifiers = {name: f"n{index}" for index, name in enumerate(names)}
    lines = ["```mermaid", "flowchart TD"]
    for name in names:
        lines.append(f'  {identifiers[name]}["{LABELS.get(name, name)}"]')
    edges = set()
    for edge in topology.edges:
        source, target = project(edge.source), project(edge.target)
        key = (source, target, edge.conditional)
        if key not in edges:
            edges.add(key)
            arrow = "-.->" if edge.conditional else "-->"
            lines.append(f"  {identifiers[source]} {arrow} {identifiers[target]}")
    lines.append("```")
    return "\n".join(lines)


def render_overview():
    from phase_agent.graphs.scientific_graph import scientific_graph

    from phase_agent.graphs.studio_chat_graph import build_studio_graph
    from phase_agent.graphs.dialogue.graph import build_project_turn_graph

    from phase_agent.graphs.decision_team.graph import build_proposal_graph

    lifecycle = scientific_graph()
    children = dict(lifecycle.get_subgraphs(recurse=True))
    actions = children["react"]
    all_names = set(actions.get_graph().nodes)
    for _, child in actions.get_subgraphs(recurse=True):
        all_names.update(child.get_graph().nodes)
    tools = sorted(name.removeprefix("tool__") for name in all_names if name.startswith("tool__"))
    sections = [
        "# 科学流程总览",
        "本文件由 `python -m phase_agent.graphs.graph_overview` 从编译图生成。实线为固定连线，虚线为条件路由。",
        "## 顶层请求流程",
        mermaid_overview(build_studio_graph()),
        "展开 agent 可查看对话分支。每次聊天请求只推进一个动作。",
        mermaid_overview(build_project_turn_graph(lifecycle)),
        "## 1. 本轮生命周期",
        mermaid_overview(lifecycle),
        "## 计算阶段回收子图",
        mermaid_overview(children["observe|batch_recovery"]),
        "一次遍历按阶段汇总已登记任务。部分回传保留检查点，失败项沿用原审批重试入口。",
        "## 训练回收与验证子图",
        mermaid_overview(children["observe|training_lifecycle"]),
        "Python 负责核对清单、准备验证和登记候选。持久化运行用原生 interrupt 等待回传、修复或审批，恢复时重新核对当前文件及状态。检查点保存在项目 `workflow_state/langgraph_training.sqlite`。",
        "## 科学策略决策与专家咨询",
        mermaid_overview(build_proposal_graph()),
        "Strategic 按需咨询 Exploration 和 Reliability。Simulation 负责执行方案与诊断。专家意见不授予权限。",
        "## 2. 单次决策、审批与动作执行",
        mermaid_overview(actions, group_tools=True),
        "图中合并显示可选工具，每次只调用其中一个。",
        "\n".join(f"- `{name}`" for name in tools),
        "## Studio 阅读方式",
        "聊天入口为 `phase_chat`。可沿以下路径查看子图。",
        "1. `agent` → `scientific_workflow` → `project_react_workflow`：回收、分析、等待和评估。\n"
        "展开 `training_lifecycle` 查看回收、记录和等待节点。\n"
        "2. `react` → `approved_scientific_action` 展示提案、审批、校验和具体工具。执行后保存事实并结束本轮。",
        "交互模式批准后通常只准备超算输入。提交和回传各有独立步骤，DFT 每批提交均须确认。等待、拒绝和失败都可能提前结束本轮。",
    ]
    return "\n\n".join(sections) + "\n"


if __name__ == "__main__":
    print(render_overview(), end="")
