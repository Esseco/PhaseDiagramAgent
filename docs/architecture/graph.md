# Graph 架构与审批恢复

<a id="doc-graph_architecture"></a>

## 实际入口与职责

| 层次 | 实现 | 职责 |
| --- | --- | --- |
| Studio 网关 | runtime/studio_service.py；graphs/studio_chat_graph.py | 服务、消息接收和答复，不代替科学流程 |
| 对话 | graphs/dialogue/graph.py | 读取项目、上下文、语义决策、配置、审阅、科研调用与展示 |
| 科研主图 | graphs/project/graph.py | initialize → observe → wait → analyze → react → finalize |
| 专家咨询 | graphs/decision_team/graph.py | 不可变证据、按需 Exploration/Reliability、Strategic 最终提案 |
| 单次动作 | graphs/actions/graph.py | 提案与预检、按需规划、审批、执行前复核、一次工具调用和审计 |
| 恢复 | graphs/recovery/ | 连接批次等待、方向审阅和训练交接的检查点。结果核验与结算由业务函数完成 |

[编译图](flow.md) 直接由 graph_overview.render_overview 生成，测试检查文档与实际拓扑一致。[四 Agent](four-agents.md) 定义角色与权限；具体函数仍在 tools/science/analysis，不为展示另建调度器。

## 状态与执行边界

图 State 只含可序列化事实。客户端、manager、锁和回调放 Runtime context。科学事实以原 state/ledger 为准；模型说明、图追踪和检查点不构成计算成功或授权证据。

状态文件写入时可生成仅含字段偏移、校验和与源版本的可重建索引；Codex 只读上下文及 Agent/Codex 共用的待审批队列可据此按需读取权威状态字段。索引不保存科学事实或授权，源状态或控制记录不一致、索引损坏、遇到不兼容访问、已有未转移的本轮状态时回退完整读取。旧项目缺少索引时直接读取原格式；正常状态写入后才生成索引。正式生命周期的训练输入结算预检也可按索引检查：没有可结算记录时避免预先读取完整状态；发现可结算记录、索引不可信或本轮未转移状态时退回完整读取。结算写入以及 DFT 失败诊断、等待决定、候选刷新、DIRECT 候选绑定、端点证据登记与未提交的 DFT 交接包修复和命名，以及长期记忆提案、人工审核和技能导入，均绑定读取时的 state/control 版本，期间发生跨进程更新则拒绝覆盖并要求重读。已发布的证据和交接包在冲突时保留，仅能按原身份、文件校验和目标路径重新核验后复用；这不替代台账校验，也不代表所有写入入口已采用相同保护。长期记忆控制入口可就独占读取的临时状态原位处理，公共记忆接口默认仍返回与输入隔离的副本，审核失败不保存临时状态。正式科学动作、审批和恢复仍按原权威状态和台账执行。

审批入口先查检查点中的请求标识、节点、暂停状态和配置快照，跳过外置业务状态的解码。续跑由原 LangGraph 执行读取完整业务帧；重送已完成请求时按需读取原回复。此读取方式与 state.json 字段索引互补，旧版内联检查点仍按原格式读取。从原生等待节点开始新请求时，只在已选定的旧检查点内共享摘要校验后的大列表。等待节点随后清除旧业务帧与回复；正常恢复和回执重送保持原有的独立可变数据。

项目主图将分离后的大列表封装为只读检查点字段。在同一次持久化调用内，待处理写入与常规检查点可复用同一字段的内容引用。普通列表与分块审计列表的引用缓存各保留最多 16 项。保存器在 SQLite 写事务中核对数据是否仍然存在，回滚后缺失则重新编码。恢复解码仍检查内容摘要，业务节点取得独立可变副本。读取端兼容旧内联格式和 CAS v1、v2。新写入使用 CAS v3，调用 ID 与分块顺序共同校验，子图入口也可以引用外置状态。升级前需停用同库读写器并备份完整数据库，所有进程一起升级。旧读写器无法读取 v3，禁止混用。需要回退时保留新版数据库，并在停用服务后恢复升级前的备份，单独核对升级后产生的记录。

项目主图保留线程和持久节点身份。`bounded_action_graph` 每次只推进一个科学动作（`max_steps=1`）。问答、等待、预检退回均不创建计算任务。一项获批封装中的子任务仍受原计划约束。

<a id="doc-execution_policy"></a>

## 提案、授权与唯一执行链

`policies/branch_conditions.py` 提供阶段条件，供操作列表、草案预检和执行复核共用。`select_dft_candidates` 需要满足首次搜索及当前轮次的前置条件。`update_mlip` 以 `parameters.action` 区分训练、激活和拒绝候选。训练回传待审期间禁止重复训练，激活还需核对候选、回传来源、验证证据和在途任务。

`review_blocker` 在排入审批前检查动作、方向、环境与训练授权。固定协议由程序预检，其余执行计划由 Simulation 在审批前冻结。批准后复用冻结动作，执行前按当前证据复核，经 `execute_tool_action` 派发。诊断不触发重试。旧冻结方案沿用原契约。

用户已指定范围的固定输入及单一候选激活可直接进入执行审批。重大决策、严重冲突、新增范围和高成本风险仍须审阅方向。策略授权只来自已确认的 `workflow.auto_approved_operations`，默认列表为空。`dry-run` 不执行工具，`replay` 校验身份、版本和回执。

<a id="doc-native_approval_recovery"></a>

## 持久审批和暂停恢复

项目主图在 wait_for_project_input 使用原生 interrupt，reconcile 信号以新事实恢复。无检查点的动作图不直接 interrupt；其待审方案复用外层持久审批、身份和数据库。

`tools/local/training_handoff.py` 共用同一套回传校验与候选登记。没有持久化路径时直接执行 Python 函数。持久化路径在 `collect_training_results` 读取本轮证据，`persist_training_transition` 记录转换，沿用清单、验证、激活和配置修复四个等待节点。恢复时重新读取项目状态和产物。精简检查点中的大列表时，激活检查仍保留在途任务。

审批、派发和回传共用项目生命周期锁。只有请求、动作、最新终态检查点和唯一拒绝事件匹配且没有任何执行证据时，才允许按未执行处理。回执缺失或冲突时先核对原任务，禁止重放。旧记录的人工核对见 [Codex 协作指南](../guides/codex-team.md#提案校验失败的零执行核销)。

<a id="doc-batch_recovery_and_trace"></a>

## 观察、回收与等待

observe 内依次 collect_and_reconcile、batch_recovery、training_lifecycle、edge_direction_review、scientific_feedback；这些阶段先核对已登记结果，再进入等待判断和本轮分析。准备成功、上传、提交、运行和科学结果验收是不同状态。

`batch_stage_reports` 直接汇总各阶段，`audit_execution` 核对中断回执。已校验的分批结果、外部计算与试算回放通过 `reconcile_verified_batch` 对账。控制器失败保留原状态，成功任务按各自的回执和质量入账。只有同一模型、配置、结构、分支和阶段的成功补跑才能解除原失败对首轮完成的阻塞。重复回收不再扣费。

外部训练标签须单独预览与确认，只有验证通过的 FT 训练帧进入累计账本，不计作新增 DFT 或独立收敛证据。独立测试帧和外部验证、测试帧按编号或几何隔离。外部刷新需要原结构对应关系、模型和力证据，并通过 `advance_refresh`。追踪事件和检查点均不能替代科学验收。

## 维护与验证

图连线在 graph.py，业务适配在 nodes.py，科学逻辑放原业务包。更改持久节点名、线程或副作用协议前须检查历史恢复测试。入口和操作见 [开发指南](development.md)、[恢复](../guides/recovery.md)、[训练](../guides/training.md)、[Codex](../guides/codex-team.md)。

在 py1 下检查 `test_graph_overview`、`test_native_training_graph`、`test_codex_submission_rejection`、`test_external_execution`、`test_external_refresh` 及 `tests/integration/test_two_epoch_handoff.py`。两轮测试使用合成分支和模拟计算回传。真实 API 与 HPC 需要单独验证。
