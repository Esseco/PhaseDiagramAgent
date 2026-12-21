# 项目开发原则

## 默认环境

- 未特别说明时，普通项目管理、分析和测试代码使用 `py1` 环境。
- 科学计算后端继续使用项目已配置的原有环境。

## DFT 提交确认

每次向调度器提交 DFT 前，先向用户核对本批体系、Epoch、集群、结构数量、资源预算和任务内补算范围，收到针对本批的明确同意后才提交。补交、重提、换包均重新确认。“继续”、准备输入、旧审批和程序生成的确认码均不代表本次授权。一次确认只覆盖列明的批次及同一作业内的补算。

## 开发助手与项目 Agent 的操作边界

- 本节约束负责开发、调试和维护源码的 Codex；项目运行中的 Agent 仍按用户指令及既有审批流程操作其负责的科研子项目。
- 开发用 Codex 默认只能修改应用源码仓库内的源码、测试和开发文档。真实科研子项目（例如 `E:/0-PhaseDiagram/*`）未经用户明确要求时仅可只读查看以定位问题，不得直接写入、修改、迁移或删除。
- 未经用户明确要求，禁止代项目 Agent 改写子项目的配置、台账、审批状态、检查点、候选模型登记、epoch 状态、任务、费用、输入文件或分析报告；不得通过临时脚本、低层函数、数据库或文件补丁绕过项目 Agent。仅当用户明确要求对真实子项目执行文件优化或离线维护（如运行 `phase_agent.persistence.state.archive_history`、`phase_agent.persistence.checkpoint_maintenance` 等仓库既有受控维护入口）时，方可在停用对应服务后按授权范围执行，且不得改变科学事实与审批状态。
- 发现问题时先修源码，以假模型、假超算和临时合成项目验证；交付时说明源码变更及用户应向项目 Agent 发出的操作指令，不直接把修复应用为真实子项目的业务操作。
- 真实结果回收、分析、报告生成、方案生成、审批、模型切换及 epoch 推进，由用户向项目 Agent 发指令后，通过该 Agent 的现有入口和审批流程完成。用户明确要求开发用 Codex 代为操作项目 Agent 时，只能通过现有 Agent 交互入口传达已授权指令，不能自行改写子项目文件或状态。
- 当用户明确说“由 Codex 接管”或“用 Codex 运行”时，控制模块使用 `operator=codex` 语义：Codex 只读项目状态、遵守同一套验证与审批规则，并禁止调用 `continue`、`propose` 或 `chat` 触发项目配置的模型；已有冻结方案仍必须通过现有审批入口处理。未明确接管时保持 `operator=agent`，不改变原 Agent+API 流程。
- 修改源码的授权不等于启动真实科研流程或批准后续科学动作。未明确指定的业务操作不代为发起；真实服务仍由用户手动启动、停止或重启。

## Codex 可读性

- 代码应让 Codex 和开发者都能快速理解：使用清楚的命名、明确的数据流和简短的函数；避免隐式副作用、过度抽象和重复实现。
- 修改应贴合现有架构与接口；不确定的数据显式报告，不猜测，不用静默回退掩盖错误。
- 不留下明知会误导后续开发的占位实现、死代码或过期说明。

## 功能模块化

- 每个模块承担清晰、单一的职责；优先复用已存在的实现和公共接口，避免循环依赖、巨型文件及平行重复流程。
- 所有功能优先采用满足需求的最小实现；先检查已有代码和调用方，只改必要范围，并用针对性验证覆盖行为。
- 不引入可避免的技术债。若确实存在暂时无法解决的权衡，必须说明原因、影响和后续处理条件，不得把临时绕行伪装成完整实现。
- 跨多个模块、改变接口/数据格式/运行流程或存在显著设计取舍的复杂功能，开始编码前必须在仓库根目录创建 `TEMP_PLAN.md`，写明目标、现有实现复用点、拟改文件、接口/状态影响、风险和验证方式。完成后删除临时规划书；若计划仍有未完成事项，应先转成正式文档并在交付说明中指出。


# Working on this project

- 默认使用 py1：`C:/ProgramData/anaconda3/envs/py1/python.exe`。
- 先读 `docs/architecture/graph.md` 和对应 `graph.py`，再修改节点或业务适配器。
- 普通用户语义由 LLM 理解；不要向在线路径增加关键词意图分类器或隐藏动作选择规则。
- 配置可直接编辑草稿；计算、输入准备、提交、模型激活等受现有审批策略约束。批准复用原方案，不再次请求模型。
- 每轮最多一个科学动作。等待、答疑和拒绝不得准备任务或提交作业。
- 图 State 只保存可序列化事实；模型、manager、锁和回调放在 Runtime context。
- 用假模型/假超算验证；没有明确授权不得运行真实计算或提交 HPC 作业。
- 实际程序源可能在 E:/jupyter notebook/1-AL_for_PhaseDiagram/Process_PhaseDiagram；修改暂存副本不等于部署。部署前比对基线哈希并备份原文件。
- 不删除项目 structures、parameters、workflow_state、结果或模型。源码入口删除前检查所有引用并跑相关回归。
- Windows 测试使用短的可写 basetemp 父目录；TEMP/TMP 由测试入口隔离到本次临时目录，结束自动清理。

## 源码布局约束

- 唯一生产应用包是 phase_agent；不要恢复顶层 run、orchestration 或 *_layer 包。
- graphs 中的 graph.py 组织连线，nodes.py 适配业务，state.py 定义状态；配置、分析与科学算法放在各自包。
- 启动命令：python -m phase_agent.runtime.local_project_launcher；Studio 配置注册 phase_agent 包内入口。
- settings 保存运行时示例；真实科学项目的数据与源码独立，不加入应用包。
- 保存的旧模块描述符只由 compatibility/module_references.py 转换，不增加旧模块转发文件。
- 历史源码和测试产物在同级 _Process_PhaseDiagram_source_backups，不能作为应用依赖。

## 生成文件布局约束

- 应用源码、测试和文档分别放在 `phase_agent/`、`tests/` 和 `docs/`；真实科研项目数据与源码仓库分开，测试与开发临时文件使用受控临时目录并在结束时清理。
- 项目 `analysis_outputs/` 的可见主目录为已登记的 `epochN/`、`latest/`、`out_data/` 和 `history/`。所有历史版本、内部快照、旧格式产物和失败 epoch 归档集中在 `history/`，全部数据保留。每轮 DFT 批次归入 `epochN/dft/`，采样和恢复诊断归入 `epochN/diagnostics/`。用户已批准保留经过目标校验的隐藏目录兼容入口，维持冻结记录和检查点中的旧路径可读；不改写历史事实。文件夹搬移必须通过项目 Agent 的现有整理入口、逐文件哈希验证和失败回滚。根 `README.md` 与每轮说明提供完整导航。
- 每轮只使用一个 `phase_diagram/`，按可核实的实际先后保存步骤，如 `0_update_phasediagram/`、`1_relaxmc-1/`、`2_dft-selection-1/`；每步保存对应图和信息，发生 DIRECT 时加入相应步骤。未知顺序不得编造。正式 MLIP 总相图包含全部有效点，D/H 图单独呈现，DFT 选点图绑定同帧结构与对应凸包。
- 跨轮索引、汇总与无法可靠绑定 epoch 的新证据保存于 `workflow_state/analysis/`，不得猜测轮次。发布和整理通过项目 Agent 入口；不移动仍被项目状态、冻结记录引用的旧路径，未能安全迁移的历史目录如实报告。新产物生成器和回归测试必须逐步落实该目录约定。

## 可读性与检查

- 源码阅读入口见 docs/architecture/development.md，各包 README 指向实际模块。
- 使用 ruff.toml 的统一格式；提交前运行 python -m ruff check phase_agent 和 python -m ruff format --check phase_agent。
- 框架升级不保留平行 scheduler 或自动科学提交链；有效科学断言迁到当前生产接口测试。
- 数据迁移兼容与旧执行框架分别判断，不能因名字带 legacy 删除历史结果读取能力。

## 用户手动管理真实服务

- 用户负责真实科研/HPC 服务和作业的启动、停止与提交。对于本地 Agent 控制服务，用户明确要求接管时，Codex 可以通过仓库根目录的 `codex-agent.cmd start|stop|takeover --runtime-config <path>` 管理与该 runtime config 精确匹配的服务；不得按端口扫描或终止其他项目进程。代码更新、迁移、页面查看和验证不得自行重启本地 Agent 服务；只有明确的生命周期指令可以启动、停止或接管。新代码由服务下次启动加载。启动器与服务测试使用假进程，不触碰真实科研服务。
- 默认只显示当前轮次与当前模型；内部配置、模型、审批标识保留在详情和机器记录中，不重新编号历史记录。

## 测试产物生命周期

- 测试代码副本、项目快照、数据库和解压产物仅放本次拥有的 TemporaryDirectory 中，结束必须清理，失败也默认清理。不要在 build 中不断创建持久验证副本。
- 普通测试用小型合成数据；读取真实项目的大型测试标记 real_project，只有明确需要时使用 --run-real-project-tests。不得为了缩小副本删减已有科学回归断言。
- pytest 的 --basetemp 是短的可写父目录，本项目 conftest 负责隔离子目录和 TEMP/TMP；不得直接递归删除调用者提供的父目录。
- 任务交付前检查新增产物及残留大小；清理失败明确报告。故障现场仅按明确要求导出最小必要样本，不默认长期留存。



## Codex 接管的数据传输限制

- Codex 接管、MCP、离线入口与项目 Agent 遵守同一数据管理规则：每次提交和回收只传必须的数据文件，并以压缩包传输；必须复用仓库已有的裁剪、清单、打包、校验和回收入口，不另建整目录复制流程。
- 传输前检查包内清单、每类文件用途、文件数、压缩前后大小与 SHA256。压缩包存在或名为 results.zip 不代表已满足最小范围；旧冻结脚本产生的包也必须检查。
- 必须文件按现有消费者的真实依赖确定：输入准备、任务身份与完成校验、本地分析、训练数据及已验证续跑协议需要的数据必须保留。未引用的 pool 结构、原始日志、轨迹、诊断副本及本地不需要的大模型/检查点留在远端，登记路径与校验和；不擅自删除科学数据或仅用路径替代本地必须读取的数据。
- 已批准提交或回收不豁免最小传输范围。旧包不满足规则时先使用现有导出/裁剪入口；入口不支持则报告缺口，不直接下载整个工作目录或扩大回收范围。回收不得重算已完成结果，不改变原审批和项目 Agent 入账边界。

## 四 Agent 维护

- agents/exploration 负责探索充分性，agents/reliability 负责模型与相稳定性可信度，agents/strategic 负责科研目标、资源与跨阶段路线取舍；agents/simulation 负责受审范围内的执行规划、检查与诊断。专家不直接执行工具或授予审批。
- graphs/decision_team 仅组织有界咨询；project/actions/recovery 仍是唯一科研推进、执行与恢复机制。
- models 维护客户端和用量，evidence 组织事实，policies 校验约束，compatibility 集中解析历史模块。
- 当前支持专家协议的模型客户端默认启用四个角色；普通旧callable保持原提案接口；Codex接管与冻结方案复用禁止触发项目模型咨询。


## Codex 原生科研团队

- 仅当用户明确要求 Codex 接管科研项目并生成新科学方案时，当前 Codex 担任 Strategic Agent，使用 MCP 返回的 codex_team_workflow。源码开发/修复任务不因此启动科研流程。
- 先 phase_team_read 恢复讨论，无讨论再 phase_team_start；把返回的 exploration/reliability 请求交给原生子 Agent，复用当前选中模型，登记真实子 Agent 意见。客户端支持时使用 .codex/agents 下的 phase_exploration/phase_reliability/phase_simulation。能力不可用时明确报告，不伪称已调用。
- 专家只接收共享快照、审核记忆和本轮问题，返回严格 JSON 意见；不写项目、不批准、不执行、不递归派生 Agent。原生角色指令不等于独立权限沙箱。
- Strategic保存 phase_team_draft 并展示路线取舍；awaiting_human_input 时等待用户明确反馈，仅程序核对已确认自动授权后可 policy_authorized；接受方向不等于执行授权。带新条件的接受按 revise 处理，重新咨询后再审阅。不得自行接受自己的草案。
- 当前讨论的用户意见只影响该讨论；长期经验须经 phase_memory_propose 和单独人工审核，不自动晋升。采用的 memory_ids 应在草案中列明。
- 方向接受或程序核对确认策略后 phase_team_propose 进入原科学校验。人工模式仍须 phase_decide 明确批准；仅确认配置明确授权的普通动作可自动执行，重大/高成本/敏感风险仍需人工。事实变化时 revise；响应不确定先查待审方案与回执，不重复提交，不删讨论文件绕过保护。
- 详情见 docs/guides/codex-team.md。

- 新计算草案先完成 Simulation 检查：已覆盖的固定协议可记录明确的程序检查；其余返回 requests.simulation 时，通过 phase_team_simulate 登记真实模型计划。再按风险和确认策略决定方向审阅；方向接受与执行批准分离。Simulation 不授予权限、不自动重试或改变科学范围。旧冻结方案按历史契约恢复。

## 本地终端搜索禁忌

- 禁止在 `run_command` 中直接调用 `rg` / `C:\ProgramData\anaconda3\Library\bin\rg.exe`（在当前 Windows 沙箱下会触发宿主服务 `server restart` 导致页面闪退）。代码与文本搜索统一改用 PowerShell `Select-String`（例如 `Get-ChildItem ... | Select-String ...`）或 `python`。

