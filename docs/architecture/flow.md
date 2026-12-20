# 科学流程总览

本文件由 `python -m phase_agent.graphs.graph_overview` 从编译图生成。实线为固定连线，虚线为条件路由。

## 顶层请求流程

```mermaid
flowchart TD
  n0["开始"]
  n1["接收并检查消息"]
  n2["对话与决策流程"]
  n3["输出回复"]
  n4["返回本次结果"]
  n0 --> n1
  n2 --> n3
  n1 -.-> n2
  n1 -.-> n3
  n3 --> n4
```

展开 agent 可查看对话分支。每次聊天请求只推进一个动作。

```mermaid
flowchart TD
  n0["开始"]
  n1["读取项目"]
  n2["修改配置"]
  n3["查看配置"]
  n4["处理人工审批"]
  n5["Agent理解与决策"]
  n6["整理答复"]
  n7["read_evidence"]
  n8["科研流程"]
  n9["准备上下文与控制请求"]
  n10["返回本次结果"]
  n0 --> n1
  n5 -.-> n10
  n5 -.-> n2
  n5 -.-> n3
  n5 -.-> n6
  n5 -.-> n7
  n5 -.-> n4
  n5 -.-> n8
  n9 -.-> n10
  n9 -.-> n2
  n9 -.-> n5
  n9 -.-> n3
  n9 -.-> n4
  n9 -.-> n8
  n7 -.-> n5
  n7 -.-> n6
  n1 -.-> n10
  n1 -.-> n9
  n8 --> n6
  n2 --> n10
  n3 --> n10
  n6 --> n10
  n4 --> n10
```

## 1. 本轮生命周期

```mermaid
flowchart TD
  n0["开始"]
  n1["加载已确认项目"]
  n2["回收与核对事实"]
  n3["判断是否等待"]
  n4["分析本轮事实"]
  n5["单次模型决策、审批与执行"]
  n6["保存结果"]
  n7["等待审批或结果回传（原生暂停）"]
  n8["返回本次结果"]
  n0 --> n1
  n4 --> n5
  n6 -.-> n8
  n6 -.-> n7
  n1 -.-> n8
  n1 -.-> n2
  n1 -.-> n5
  n2 --> n3
  n5 --> n6
  n3 -.-> n8
  n3 -.-> n4
  n3 -.-> n7
  n7 --> n8
```

## 计算阶段回收子图

```mermaid
flowchart TD
  n0["开始"]
  n1["recover_registered_tasks"]
  n2["audit_interrupted_execution"]
  n3["返回本次结果"]
  n0 --> n1
  n1 --> n2
  n2 --> n3
```

一次遍历按阶段汇总已登记任务。部分回传保留检查点，失败项沿用原审批重试入口。

## 训练回收与验证子图

```mermaid
flowchart TD
  n0["开始"]
  n1["collect_training_results"]
  n2["persist_training_transition"]
  n3["wait_for_manifest_return"]
  n4["wait_for_validation_return"]
  n5["wait_for_activation_decision"]
  n6["wait_for_configuration_or_repair"]
  n7["返回本次结果"]
  n0 --> n1
  n1 -.-> n7
  n1 -.-> n2
  n2 -.-> n7
  n2 -.-> n5
  n2 -.-> n6
  n2 -.-> n3
  n2 -.-> n4
  n5 --> n1
  n6 --> n1
  n3 --> n1
  n4 --> n1
```

Python 负责核对清单、准备验证和登记候选。持久化运行用原生 interrupt 等待回传、修复或审批，恢复时重新核对当前文件及状态。检查点保存在项目 `workflow_state/langgraph_training.sqlite`。

## 科学策略决策与专家咨询

```mermaid
flowchart TD
  n0["开始"]
  n1["绑定本轮科学事实"]
  n2["Strategic 确定咨询范围"]
  n3["探索专家"]
  n4["可靠性专家"]
  n5["普通对话或兼容提案"]
  n6["Strategic 综合形成一个方案"]
  n7["校验最终提案"]
  n8["返回本次结果"]
  n0 --> n1
  n2 -.-> n6
  n2 -.-> n3
  n2 -.-> n4
  n6 --> n7
  n3 -.-> n6
  n3 -.-> n4
  n1 -.-> n2
  n1 -.-> n5
  n4 -.-> n6
  n4 -.-> n3
  n5 -.-> n2
  n5 -.-> n7
  n7 --> n8
```

Strategic 按需咨询 Exploration 和 Reliability。Simulation 负责执行方案与诊断。专家意见不授予权限。

## 2. 单次决策、审批与动作执行

```mermaid
flowchart TD
  n0["开始"]
  n1["初始化动作与防重检查"]
  n2["检查模型刷新前置条件"]
  n3["形成决策与方案"]
  n4["Simulation 执行规划（灰色角色）"]
  n5["Simulation 结果检查与异常诊断"]
  n6["执行审批策略：待确认则返回"]
  n7["校验权限、参数与预算"]
  n8["审计动作结果"]
  n9["生成与去重branch"]
  n10["筛选结构与准备批次输入（Relax/MC/DFT）"]
  n11["收敛、暂停与维护"]
  n12["分配MC搜索"]
  n13["筛选DFT并准备输入"]
  n14["准备MLIP微调训练输入"]
  n15["新模型刷新结构"]
  n16["返回本次结果"]
  n0 --> n1
  n6 -.-> n16
  n6 -.-> n7
  n9 --> n5
  n11 --> n5
  n13 --> n5
  n1 -.-> n16
  n1 -.-> n2
  n12 --> n5
  n14 --> n5
  n15 --> n5
  n2 -.-> n16
  n2 -.-> n3
  n3 -.-> n16
  n3 -.-> n4
  n5 --> n8
  n4 -.-> n16
  n4 -.-> n6
  n10 --> n5
  n7 -.-> n8
  n7 -.-> n9
  n7 -.-> n11
  n7 -.-> n13
  n7 -.-> n12
  n7 -.-> n14
  n7 -.-> n15
  n7 -.-> n10
  n8 --> n16
```

图中合并显示可选工具，每次只调用其中一个。

- `adjust_strategy`
- `allocate_mc_bohb`
- `check_convergence`
- `generate_branches`
- `pause_search`
- `prepare_dedup_batch`
- `prepare_local_batch_files`
- `prepare_nepkit_initial_dataset`
- `reevaluate_candidates`
- `restart_failed_task`
- `run_calculation_stage`
- `select_candidates`
- `select_dft_candidates`
- `update_mlip`

## Studio 阅读方式

聊天入口为 `phase_chat`。可沿以下路径查看子图。

1. `agent` → `scientific_workflow` → `project_react_workflow`：回收、分析、等待和评估。
展开 `training_lifecycle` 查看回收、记录和等待节点。
2. `react` → `approved_scientific_action` 展示提案、审批、校验和具体工具。执行后保存事实并结束本轮。

交互模式批准后通常只准备超算输入。提交和回传各有独立步骤，DFT 每批提交均须确认。等待、拒绝和失败都可能提前结束本轮。
