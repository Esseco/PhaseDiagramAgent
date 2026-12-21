# Codex 原生专家协作、人工介入与记忆

本入口实现方案 A：当前 Codex 是 Strategic Agent，Codex 原生子 Agent 提供探索、可靠性意见及 Simulation 执行计划/诊断。MCP 负责提供任务和核对意见，不负责创建原生子 Agent，不调用项目配置的 DeepSeek。原有 LangGraph 主图继续负责科学动作的校验、审批、执行、收据和恢复。

## 项目 Codex 接手已有 run

打开目标运行目录下的 `agent_runtime.json`。如果曾在对话中选择“新建”，使用当时返回的独立运行目录。项目根配置仍指向原来的运行。核对配置版本、当前模型、待审动作和回执后再继续。

- 本地离线接手可复用一个 [`CodexOffline`](../../phase_agent/runtime/codex/offline.py) 实例。先用 `pending()` 读原审批单，用 `context()` 核对科学依据。有待审单时，`advance_round()` 停在审批处。没有待审单时，这个调用可能推进流程。
- 同意一项动作前核对原单的 `plan_id`、`state_version` 和 `proposal_hash`。摘要失配就重读，遇到 `already_processed` 查原记录。提交状态不明时先核对回执。每批 DFT 提交仍需单独确认。
- 独立运行共用原项目的母结构输入。确认母结构相对路径时，从来源运行配置所在的项目目录解析。台账、审批和结果写入目标运行目录。

[接手与交还的合成回归](../../tests/test_codex_agent_handoff.py)

## 连接与使用

客户端通过仓库里的 `codex-mcp.cmd` 启动服务。例如在 PowerShell 中可使用以下参数。

~~~powershell
& 'E:\jupyter notebook\1-AL_for_PhaseDiagram\Process_PhaseDiagram\codex-mcp.cmd' --repo-root 'E:\jupyter notebook\1-AL_for_PhaseDiagram\Process_PhaseDiagram' --project-root 'E:\0-PhaseDiagram'
~~~

命令行默认使用 `--tool-view standard`，列出项目状态、证据、团队协作、审批、回收、绘图和记忆入口。需要专项修复、旧接口或维护工具时，在同一启动命令后加 `--tool-view all`。视图只影响工具列表，已知工具的直接调用仍需通过原权限检查。只读和分析模式各自保留专用列表。Python 直接构造 `CodexMcpServer` 时默认兼容完整列表。

由 MCP 客户端拉起 stdio 服务，单独启动终端进程不会自动连接对话。选择项目后，可以向 Codex 说明协作边界。

> 以四 Agent 方式接管这个项目。你担任Strategic，按需调用探索、可靠性子 Agent，并将计算草案交给 Simulation 子 Agent 规划。先读取当前讨论和项目记忆；新方案先给我看方向和取舍，允许我补充约束，接受方向后再生成独立待审批方案。现在只讨论，不执行计算。

项目级原生角色定义在 .codex/agents/phase_exploration.toml 与 phase_reliability.toml、phase_simulation.toml；均继承用户当前模型。客户端没有加载自定义角色时，Strategic仍可用原生子 Agent 加载返回的角色请求。若原生子 Agent 能力不可用，应明确报告，不能把单模型扮演多个角色冒充原生协作。

## 严格只读连接

只检查旧项目状态、记忆和待审方案时，MCP 启动参数增加 --read-only，可用 --runtime-config 绑定一个已有项目。该模式直接绑定已保存文件，不初始化或迁移科研运行时，不创建模型客户端，不依赖已启动的项目 HTTP 服务。

只暴露 phase_status、phase_memory、phase_pending 和项目列表/选择/当前身份。服务端拒绝其余调用，包括绘图、提案、审批、回收、创建项目及记忆写入。--analysis-only 是允许派生图表文件的独立模式，不能与 --read-only 同时使用。

完整四角色科研接管仍走下述原入口；只读配置不授权生成或执行新动作。Codex 用户配置还可用 enabled_tools 限定相同工具列表；修改配置后需重连 MCP 或重启客户端加载。

## 接管首轮采样

Codex 在提出科学方向前读取当前项目配置、`region_sampling_policy`、`initial_coverage`、预算和已有结果。合法相/H/Na 列表只表示可采空间，数量不是采样目标，也不要求穷举；不得自行把少数示例组分替代全范围需求，或把所有合法组合转换成待执行任务。首轮使用 coverage，在允许相和 Na 范围内按需求广泛采样；每个 region 必须给出 sample_count（本轮补充候选数），在 reason 中说明需求依据；全轮合计不超过 1000。程序按获批需求采样后统一去重，不因重复或候选不足自动补足，不将 1000 或固定默认数当作目标。生成后报告实际分布及未覆盖区域。资源阈值是上限而非目标，未采区域不表示收敛。规则、成本预检和现有冻结审批有冲突时停止并核对，不猜测或绕过。

## 一次决策

1. 要求回收并继续时，调用一次 `phase_recover(advance=true)`。每次最多推进一个科学动作。仅观察回传时省略 `advance`。已有审批直接展示，已有讨论用 `phase_team_read` 读取。需要科学复核时用 `phase_context` 查事实、可用动作和 `codex_team_workflow`。若返回 `training_recovery_required`，先补全训练交接。回收不授予提交或切换模型的权限。
2. 新讨论用 `phase_team_start`。已知动作时设置 `target_tool`，省略 `consult` 让程序按需选择角色。用户明确指定范围时设置 `human_directed=true`。首轮覆盖与采样规模、跨阶段取舍和收敛判断要求 Exploration 与 Reliability 独立评估同一 `snapshot_id`。前者查覆盖，后者查排序与模型风险。只传各自的 `requests.<role>`，不转发另一方的首轮意见。
3. Strategic 用 phase_team_advise(team_id, revision, advice) 登记意见。检查 remaining_roles，遇到 handoff_roles 补请尚未回答的专家，同一角色不重复发起。重复登记相同意见有效，修改已登记的意见需按修订或定向澄清流程处理。Strategic 直接评估取舍，说明关键证据、为何暂缓另一项和什么结果会改变决定。
4. Strategic 用 `phase_team_draft` 保存一个动作、理由及实际使用的 `memory_ids`。缺少必要意见时按 `missing_roles` 和 `requests` 补齐，空的 `consult` 不会免除已知风险审查。固定协议由程序检查并记录 `_simulation_program`。需要执行规划时，将 `requests.simulation` 交给 Simulation，再用 `phase_team_simulate` 登记计划。

   用户已指定范围、配置已确认且预检通过时，固定 DFT 输入、指定分支 Relax、冻结的 Relax+MC 打包及指定单个合格候选的激活可直接进入执行审批。已有匹配的模型审阅时复用原 `plan_id`。收到 `awaiting_approval` 后展示原方案，不再发起方向反馈或第二次提案。仅讨论用 `single_review=false`。范围变更、成本超限、明确复核要求或新科学判断仍保留方向审阅。

5. awaiting_human_input 时向用户说明动作、理由、路线与风险，等待明确意见，不能自行接受自己的方向。只有已确认 workflow.auto_approved_operations 明确允许且没有重大/高成本/敏感风险的动作，程序才可标注 policy_authorized 并进入 ready_to_propose；Codex 不自行增加授权。
6. phase_team_feedback 仅转达用户明确意见：
   - revise：加入本次指导，递增 revision，清除旧意见与草案，用新快照重新咨询。附带新条件的“同意”应按 revise 处理。
   - pause：暂停讨论，不执行、不生成方案。
   - accept：仅接受当前方向，进入 ready_to_propose；不是科学执行批准。
7. phase_team_propose 提交已审阅或确认策略授权的冻结草案，进入原 LangGraph 校验和审批。人工模式返回 pending，核对并明确批准后用 phase_decide 及方案身份字段处理；确认策略允许的普通动作可执行，记录 execution_authorization.source=confirmed_policy，不产生虚假人工反馈。只凭返回状态不能重复执行，须核对精确匹配的持久动作和回执。上传、提交及模型激活仍服从现有边界。

当前 Codex 的原生调度由 Codex 客户端完成。Python 代码不另建主控制器，也不通过 SDK 再启动一套 Codex。工具契约不能鉴别一句自然语言是否确实来自人；Strategic必须忠实转达用户的明确决定。原生子 Agent 继承父会话权限，角色文件的只读指令并不形成额外沙箱。

### 减少协调等待与编码返工

- 复用客户端已经启动的同一个 stdio MCP 进程。服务端按已选项目保留 `CodexOffline` 实例；不要为 context、read、advise、draft 每一步另起 Python、重新构造运行时。没有已连接 MCP 的离线调用可在一个 `CodexOffline` 实例中顺序完成已授权的相关操作。
- 完成回收和训练交接后才固定专家事实快照。两位专家可并行；回收期间不提前发出即将失效的咨询。事实真正变化仍须 revise 和重新核对，不能为加速关闭绑定检查。
- 每次加锁团队操作只构建一份新上下文，校验与响应复用它；下一次操作重新读取校验，未增加跨调用的缓存或放宽配置、模型、记忆失效规则。
- MCP stdin/stdout 均为 UTF-8。人工离线交接 JSON 使用 `Path(...).read_text(encoding="utf-8")`，或在输出时用 `ensure_ascii=True`；避免把中文 JSON 通过采用 GBK 解码的临时管道传入。交接文件登记后删除；不要把整个项目状态复制给专家。
- 候选激活只使用当前修订的真实接受反馈或执行审批时的明确意见。单次审阅不伪造 `human_accept`。训练文件、评估报告、候选版本或在途任务发生变化时，先核对证据。批准激活不包含刷新文件或提交计算。

Strategic 可在 action 中附 research_plan 与 human_review_request；前者只有 active_step 对应本次动作，后续步骤没有执行权。严重冲突与重大决策必须说明审核理由；权限矩阵和确认策略可从 phase_context.decision_context 读取。

## 记忆怎样参与

decision_context.memory_context 是普通项目模型与 Codex 共用的有界投影：
- 当前决策可用的已审核知识，保留适用体系、动作、模型、成熟度和 knowledge_id。
- 短期事实和最近已登记动作状态；历史经历保留版本，不能把待执行收益说成实测。
- 待审核记忆只有数量提示，不作为已生效知识。

Strategic和专家共享这些信息。草案中的 memory_ids 必须确实存在于本轮已检索知识。当前事实、确认配置与权限优先；记忆不是自动执行规则，也不改变科学参数。

人的临时修改保存在当前讨论，默认不晋升为长期规则。值得复用的经验通过 phase_memory_propose(record) 进入现有证据核验和冲突审核；用户明确同意该记忆提案后用 phase_memory_review(proposal_id, approved)。接受策略方向、批准科学动作与批准长期记忆是三件独立的事。phase_memory 查看现有记忆和队列。

执行后的任务、实际结果和费用继续由原有 state_manager / collect_memory_candidates 处理，团队不会另建科学记忆数据库或自动批准经验。团队意见、人工反馈和采用知识随 raw_action._decision_team 保留在原动作记录中。

## 恢复与旧入口

常规回传用 `phase_recover`。历史控制器失败且已登记分批结果时，按[分批外部执行验收](../maintenance/external-execution.md)区分探索验收、FT 标签继承和正式刷新。DFT 重算另见[失败 DFT 的补算审阅](dft.md#失败-dft-的补算审阅)。

讨论只在 workflow_state/codex_team.json 和 codex_teams/<team_id>.json 保存咨询与人机交互；科学事实仍在原 state/ledger 和检查点。每个项目独立；讨论恢复无需重跑专家。事实、配置、模型或已审核记忆变化后，旧讨论会标记 stale，必须 revise 并重新咨询。

人工修订会改变 `revision`，原专家回复不能用于新的事实版本。已接受的草案在派发前记录 `submitting`。遇到 `submission_uncertain` 先查 `phase_pending`、原检查点与执行回执。不得绕过活跃讨论、删除收据或覆盖待审方案。

未启用讨论的历史 Codex 调用保留原接口；项目模型的新四 Agent LangGraph 路径增加按风险触发的持久方向审阅及 Simulation 计划；旧冻结方案保留历史契约；普通 callable 的提案接口保留，但新的科学选择同样不得绕过必要专家，能力不足会明确阻断。只有显式项目接管的科学决策使用本原生流程，源码开发任务不自动触发科研 Agent。

### 等待同一审批请求

- 发送一次 `phase_decide`，保留 `plan_id`、`state_version`、`proposal_hash` 与客户端请求标识。默认收简明回执，需要审计细节时再查原记录。
- 请求仍在运行时等待同一调用。只有阶段变化、确认完成、明确失败或需要人工操作时才更新用户。需要刷新队列时，把上次的 `queue_revision` 作为 `phase_pending.if_queue_revision` 传回，收到 `unchanged` 后继续等待。
- 超时或响应丢失时，先查原请求、同一方案的持久审批和执行回执。队列中找不到方案只说明当前没有这条待审项。完成须有相匹配的回执，无法核实时保留未知状态，避免重复提案、审批或执行。

## 代码与测试

- agents/strategic/codex_team.py：有版本绑定的讨论、人的介入和冻结提交。
- runtime/codex/team.py：严格工具契约和原生工作流说明。
- persistence/memory/decision_context.py：共享记忆投影。
- runtime/local_agent_control.py：复用原提案/审批入口。
- tests/test_codex_native_team.py：失效、修改、角色/引用校验、记忆审核和防重放。
- tests/test_codex_offline_cold.py：旧直接调用与原生团队均走真实应用主图的合成新项目测试。

真实项目服务、模型 API 和超算作业仍由用户按原流程管理，本次开发验证不操作真实科研数据。


## 验证范围

本次变更与测试结果见 [四 Agent 验收](../architecture/four-agents-validation.md)。真实客户端原生调度、真实模型 API 与超算未由合成测试替代。服务和 MCP 由用户明确启动/重连，新代码不会自动重启现有进程。

## Codex 桌面 App 的只读连接验证（2026-11-01）

本机已在 C:/Users/Esseco/.codex/config.toml 增加 phase_diagram，默认 py1、--read-only，并绑定 O3-NiCo。该配置供桌面 App 使用；用户直接在 Codex 对话提出读取请求，不需要打开终端或使用 CLI。配置中的命令由 MCP 客户端在后台启动。当前会话不会保证热加载新增工具；重启 Codex App 后再读取，或按客户端支持的方式重连 MCP。

当前 Codex 担任 Strategic，三个原生角色定义同时放在用户 ~/.codex/agents/ 与仓库 .codex/agents/，继承当前模型。只读连接只供读取；角色指令不会授予执行权，尚未在桌面当前会话现场派生三个角色。完整科学动作须另行明确授权并切换原完整连接。

实际使用配置中的 stdio 命令完成 initialize、工具发现、phase_current_project、phase_status、phase_memory、phase_pending；只读模式只暴露六个查询/项目选择工具。NiCo 返回 epoch0、模型 mace-mh-1、待审方案 0，长期记忆记录与记忆审核队列 0；任务登记 completed=1893、pending=114。实际等待状态为 recovery_blocked（结果回收受阻），未进行回收或修复。

读取前后比较 20,277 个文件的路径/大小/修改时间及 51 个状态、配置和数据库文件的 SHA256，完全一致。该结果证明读取成功，不代表科研流程没有阻塞。未启动真实科研服务、API 或 HPC 作业。

本轮只读/完整/分析三种入口及旧接口合成回归：68 passed（64.74 秒）；ruff 检查通过。后台 CLI 仅用于校验配置是否被识别，不是用户使用方式。桌面窗口自动化工具拒绝操作 ChatGPT 窗口，所以未声称已替用户完成 App 内重连；需用户重启 App 加载。


## 提案校验失败的零执行核销
新派发把请求身份和冻结动作绑定到 `proposal_rejection`。在项目锁内核对最新终态检查点，只有唯一拒绝事件、零执行步、没有提交且没有执行回执时，讨论才会进入 `validation_rejected`。退回保留审计证据，不增加科学任务或替换原科学快照。错误文案不能证明未执行。

证据不完整、执行已经开始或请求身份不符时保留 `submission_uncertain`，禁止自动重试。维护视图中的 `phase_team_reconcile(team_id, revision, checkpoint_id, request_id, checkpoint_sha256, evidence_note)` 用于人工核对。旧记录沿用原证据规则。核对通过后只能修订，不能自动批准或执行。

## 采样规模偏好

空池首轮和较广区域补充应优先评估数百候选，按相、Na区间、扩胞多样性和初态成本说明依据。不能把每区域十几个或全轮几十个作为默认；选择较小规模时应说明有限空间、明确局部需求、已有覆盖或资源约束。后续补充同样按需求广度判断，不机械沿用小批数量。数百不是固定配额或最低要求，1000仍是保护上限。

## Codex 接管的项目模型边界

Codex 接管的离线和 MCP 运行时禁止调用项目模型；已有方案的审批和执行失败诊断也不会回退到 DeepSeek。需要修改待审方案时交回 Codex 重新形成并展示，不由项目模型修订。普通 Agent 对话仍使用其原有模型配置。已运行的 MCP 或服务须由用户重连或重启后才加载新代码。


## 上下文投影与响应读取

普通专家和原生专家复用 `evidence.snapshot.role_context`。先绑定事实、模型、配置和用户目标，再投影各自的上下文。候选指标、预算、审批、已审核记忆、跨阶段风险和相互冲突的来源共同保留。Strategic 可查完整事实。

| 角色 | 优先使用的明细 |
|---|---|
| Exploration | 可用分支、候选分支、近期分配、已有分支表。没有覆盖矩阵时，已有分支表也保留给 Reliability |
| Reliability | DFT 候选成本、数据记录、训练排除清单。只使用当前请求实际提供的明细 |

`context_projection.omitted_detail_counts` 标出交给对方的表和行数。缺失明细表示未读取，不代表没有风险或任务已经完成。来源值或类型不一致时保留双方证据。较大的原生证据若标为 `deferred_evidence_v1`，按原快照用 `phase_team_evidence` 分页读取。

原生咨询从当前 state 复用 build_decision_context 补齐摘要中没有的证据；读取前后校验强 state/control 身份，变化则拒绝本次读取。控制层从当前台账得到的 branch_pool_facts 继续优先。该读取不运行项目模型，但比原摘要读取增加本地解析、派生事实及校验开销；没有新增跨调用事实缓存。

有待办请求时，默认顶层 snapshot 只含身份、snapshot_id 和引用键。每个 requests.<role> 自带角色任务、事实视图、限制与契约，可独立交给对应子 Agent。原生任务包复用无损表格编码，evidence_encoding 说明解读方法。包内编码的表可用 models.transport_tables.expand_evidence_tables 还原，需分页的证据按上述索引单独取回。

phase_team_read 新增可选参数：request_role="strategic" 返回完整当前战略事实且不重复返回专家任务；指定 exploration/reliability/simulation 只返回该角色当前仍待办的任务。没有待办任务时，默认响应也包含完整当前战略事实。请求角色已完成时不会制造新任务。include_history=true 返回全部持久事件；默认仅显示当前 revision 的事件元数据，略去与 advice/草案重复的意见和计划正文。event_count 是持久事件总数。磁盘中的历史、旧草案和审批记录不因响应裁剪而删除。

Simulation 的 facts 采用同一自包含契约：身份/版本、当前任务与输入校验事实、预算/预留、未结清审批、审核记忆、人类指导及相关诊断事实；操作目录只含与冻结动作 tool/operation/parameters/stage 相符的契约。新计划必须原样返回 request.context_binding；普通路径绑定 snapshot_id，原生路径另绑定 team_id 和 revision。缺失、错轮或旧事实计划拒绝登记，即使 action_hash 未变。新草案直接提供 simulation_plan 时也需绑定当前讨论快照。已冻结历史计划的恢复仍按原契约校验，不追溯要求新增字段；方向接受和执行批准依旧分离。

升级后的团队事实绑定多了强来源身份，升级前讨论可能显示 stale；使用既有 revise/重新咨询流程，不能删除讨论或复用旧意见绕过。已批准的科学方案仍走原恢复入口。详细核实、验证和字节测量见 [上下文审查记录](../architecture/context-projection-review.md)。


## 原生团队性能与确认响应

phase_team_advise 现在默认 compact=true：只返回绑定本轮身份的登记确认、registered_role、remaining_roles，execution_approved 仍为 false。协调者复用 start/read 已返回的独立任务包及子 Agent 原意见；不要为了确认登记成功重新索取整份事实。缺少某个待办包时用 phase_team_read(request_role="reliability" 等)；需要完整战略事实时 request_role="strategic"；需要完整登记响应时显式 compact=false。Python CodexTeam.advise 默认完整响应保持兼容，持久意见和历史不删。

每次只读咨询优先复用经完整验证的字段索引，在同一请求内复用字段、检查状态和快照；旧格式/索引失效/不兼容访问及未转移初始状态仍完整回退。前后强 state/control 校验保留，没有跨请求完整状态缓存。角色包中的所有科学候选、预算、用户约束、审批边界及未知风险继续保留。Simulation 新计划绑定和旧冻结方案恢复不变。

详细测量方法、进程内存、耗时、响应字节、来源读取次数与限制见 [原生团队性能审查](../architecture/native-team-performance-review.md)。这些是源码及隔离合成验证，不代表运行中 MCP 已加载新版本，也不意味着真实大项目或模型/客户端延迟已经解决。不得以超时或取消为由自动重放有副作用动作。


## 未接受草案修改、指导替代和缺口澄清

- start 的 question 是共同目标；role_tasks 可按角色指定 question 和 completion_criteria。原生任务与普通团队共用此契约，初次分析保持独立。
- 事实、目标、指导和子问题未变时，可用 `phase_team_draft(replace_draft=true)` 修正未接受或已证实未执行的退回草案。原专家意见可复用，动作和 Simulation 计划需重新绑定，不继承原审批。事实变化时用 `revise`。
- 用户明确替代旧要求时，用 phase_team_feedback(decision="revise", supersedes=[当前 guidance_id])。默认 guidance/effective_guidance 为当前要求；include_history=true 查看全部原文。未明确替代的要求仍有效，不自动解释文本、不升级长期规则。revise 总是清空当前意见及计划，旧子问题归档；可同时传新 role_tasks。
- 专家用 insufficient_evidence 和 evidence_gaps 声明缺口；phase_team_clarify(role, gap_index) 仅允许同快照下每角色每修订一次定向澄清。新结果必须 revise；未知不能靠反复讨论变成事实，也不授权补算。
- operation_readiness 的已注册和已知门槛通过不代表完整输入就绪或获准执行。Simulation 的 checks 是计划文字；程序前检、结构校验、实际执行检查及科学完成各自独立。
- 旧讨论保留原快照编码，显式修订后才启用新指导契约；旧冻结方案不追溯改变规则。细节与假模型流程指标见 docs/architecture/decision-flow-review.md。

## 轻量状态与确认回执

MCP phase_team_read 不带选项时只读取已保存的团队会话，返回当前状态、修订号、剩余角色、草案目标数和已有选点图。stale=null 表示本次没有重新核验科学事实。需要某个角色的任务包时传 request_role。include_details=true 或 include_history=true 走完整视图。Python CodexTeam.read 保留完整行为。

MCP 登记 Simulation 后以及接受方向、暂缓后默认只返回回执。需要完整视图时传 compact=false。修订返回新版本的专家任务包，按新角色任务生成证据绑定。接受方向仍核验当前事实并保持原执行审批门槛。


### DFT 提交前确认

可以自动完成选点、生成输入和检查。每次提交 DFT 前向用户列明体系、Epoch、集群、批次、结构数量、资源预算、最多两轮计算及例外情况，等待明确同意。常规继续、打包审批和历史确认不授权提交。补交、换包、重新提交均重新询问。同一作业内的自动补算包含在该批说明中。

`dft_confirmation_required` 的确认码只用于绑定本批范围。实际 Slurm 提交按站点规范核对本地脚本、上传后文件和控制器子任务，使用 Electerm 的 `hpc_preflight` 与 `hpc_submit`。缺少子任务检查、预检失败或提交状态不明时先停止。启动情况用 `hpc_status` 和实际日志核对。

### DFT 回收后的固定判据

同一模型、上传、母帧轮次和重试次数内合并搜索组。基态均有可信同帧能量和力，能量 MAE 或力 RMSE 超过确认阈值，且新增有效数据达到配置下限时，启用微调的项目直接准备训练提案。已存在当前模型训练时不重复准备。原因明确的普通失败可排除。失败率达到 20% 时统计本轮计划相和归一化组分组合的有效覆盖，保留科学复核。取消项不计入分母，未回传项不算失败，基态失败和身份不明的失败均需复核。误差严格低于阈值后还要核对覆盖、凸包稳定性和独立终验，保留最终接受步骤。

## DFT 磁矩验收与补算

新生成的单点和弛豫任务最多执行两轮 atomate2 工作流。首轮通过即结束。计算失败、未收敛、训练标签无效或磁矩验收失败时，从原始结构在 magnetic_retry/ 补算一次。atomate2 内部纠错可能多次启动 VASP。

层状氧化物默认检查 Fe、Mn。其他元素需在 system_config.dft_magnetic_abs_ranges 配置绝对磁矩范围（μB）。补算降低 AMIX_MAG，允许重设初始磁矩时使用目标区间中点。两轮均失败时标记 dft_discarded，排除训练，保留 atomate_attempts.json 和失败统计。基态缺失仍阻止自动放行。旧冻结包需重新生成。
