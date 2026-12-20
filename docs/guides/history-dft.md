# 每轮选点与历史 DFT 复用

## 全局 DFT Ehull 的竞争相

全局凸包参考与下面的历史 FT 数据分别配置。填写 `mp_competing_phases.shared_repo_path` 和 `protocol_id`，再向 Agent 请求“准备 MP 竞争相 DFT”。可以用同组的 `dft_parameters` 固定已核验的参考协议参数，其缺省值继承项目 `dft.parameters`。Na–Mn–O 要查询到三元时设 `max_arity: 3`。MP 查询使用运行环境里的 `MP_API_KEY`。审批前显示本批复用和缺算规模，这个操作可以在新项目首批 Relax-MC 前单独审批，参考计算等待回执时仍能准备主搜索。

可选 `reference_manifest` 指向已核验的本地 JSON 清单，含 `records` 数组。每条记录给出 `input_structure`（用于与 MP 输入结构匹配）、`structure`（DFT 完成结构）、`energy`、`energy_unit: "eV"`、`source`、`protocol_id`、`dft_parameters`、`converged: true` 和 `checks_passed: true`。两种结构均为 pymatgen Structure 字典。协议标识须涵盖约定的赝势、泛函、U、色散、磁态和能量定义。新库按协议标识和完整输入参数分区。DFT-refer 的原始目录或旧能量表需先整理出这些已核验字段。

结果齐备后，DFT 后评估与逐轮报告读取同一个参考范围。缺项显示待补状态，普通 Relax-MC 的相图、电压和截面 Ehull 仍随搜索更新。竞争相回执只登记到参考库，历史 FT 仍使用独立配置。

参考相齐备且已有同协议、经核验的项目 DFT 时，`analysis_outputs/latest/thermodynamic_stability/composition_ehull.csv` 只发布组分与全局 Ehull（eV/atom）。同一组分有多条记录时，使用 DFT 每原子能量最低的项目结构。0 K DFT 凸包的参考范围为完整化学空间，Na–Mn–O 需要查到三元。数据未齐时可查看 `latest/thermodynamic_stability_status.json`。

每轮先跑 Relax-MC 并回收当前模型的相图与轨迹。首轮在本轮候选上用 DIRECT，后续用加权 KMeans++ FPS。选点以后，Agent 在待算名单上检查历史 DFT。可复用的标签纳入本轮 FT，剩余候选按原 DFT 审批流程出任务。

启用 `history_dft.enabled` 后，用 `manifest` 指定归档，填写 `system_id`、已核验的 `protocol_id` 和固定特征配置 `features`。相对路径以初始配置文件为基准。旧的 `startup_mode` 和 `initial_batch` 可读取，正式轮次以当轮采点审批为准。每次微调从相图和轨迹取 PT 候选，用原始 MLIP 标注，并排除 FT 和留出样本。下文离线模式可以独立检查档案覆盖，供人工核对。

主动学习新增的 DFT 默认采用 pymatgen 的 MP PBE/GGA(+U) 口径。单点使用 `MPStaticSet` 倒空间密度 100，弛豫使用 `MPRelaxSet` 密度 64，`EDIFF = 5e-5 × 原子数` eV。项目显式指定的网格或电子收敛设置优先。全局凸包竞争相的 DFT 使用已核验的参考协议。

启用历史 DFT 且将 `budgets.stage_limits.dft_single_point.max_tasks` 和 `budgets.stage_limits.dft_relax.max_tasks` 都设为 0 时，选点预览记录未覆盖候选并暂缓，MP 参考只导入已核验结果，缺项继续标记为缺失。需要计算缺项的项目按原流程保留相应预算。

数据集可以是下述 JSON 清单，也可以直接是 ASE extended XYZ（`.xyz` 或 `.extxyz`）。XYZ 每帧须含 ASE 标准的同帧 `energy` 和 `forces`，也可使用 MACE 常见的 `REF_energy` 和 `REF_forces`，并在帧信息中显式提供 `source_group`、`task_id`、`phase`、`status="completed"`、`converged=True`、`checks_passed=True`；这些质量与来源声明由数据提供方核实。可选 `system_id`、`protocol_id` 如有则必须和配置一致，缺省使用用户配置的目标体系和协议。XYZ 的单位须为 ASE 标准 eV 和 eV/angstrom；不要把未经核验的数据标为已通过。轨迹中相关帧须共用来源组，必要时填写 `trajectory_id`、`near_group`；不得将单条轨迹的帧当成独立来源。其他归档可整理为清单，当前不自动推断其物理标签或收敛状态。

如果复用后本轮新 DFT 的独立来源组不足以划分训练、验证与测试，可从历史验证分区取独立来源组做训练监测。历史最终测试分区仍保留在本地，训练监测误差不计入正式收敛。

## 入口

在源码根目录执行以下命令。请求、归档、可信权重、缓存和预览报告均放在科研项目外。相对路径以请求文件为基准，选点记录里的结构路径相对于选点文件。命令输出 JSON 到标准输出，可手动保留用于下一轮。只有指定 `cache_dir` 才写特征缓存。

```powershell
python -X utf8 -B -m phase_agent.science.history_dft.preview request.json
```

先用 py1 做清点。下面的体系、文件名均为示例。

```json
{
  "enabled": true,
  "mode": "inventory",
  "system_id": "target-01",
  "protocol_id": "reviewed-protocol-01",
  "manifest": "history.json",
  "seed": 2026
}
```

### 清单契约

`history.json` 是含 `records` 数组的对象。每条记录对应原始结构 B 的一个真实标注帧。数据可来自手工单点、历史主动学习或弛豫轨迹。先由数据提供方把它们整理到统一约定。此入口不扫描归档，也不从文件名推断收敛、磁态和单位。

准备检索清单时保留每条轨迹全部合格帧，不设每轨迹帧数上限。逐帧标明原始 `trajectory_id` 和 `frame`。训练预算只约束选点。扩池时按原来源隔离验证和测试轨迹，核对新旧划分后再使用。若清单声明 `staged_cohort.sampled_per_trajectory`，`inventory` 会提示上游抽样。旧清单缺失的帧需要从原归档重新导入。

| 字段 | 内容 |
| --- | --- |
| `id, source_path, source_group, task_id, frame` | 唯一字符串 ID、来源、独立来源族、任务和非负整数帧号。使用稳定的带命名空间标识 |
| `trajectory_id, near_group, source_record` | 同一轨迹和已识别的近重复分别共用编号。共享归档文件内的独立记录用 source_record 区分。若缺失则按整个路径合组 |
| `system_id, protocol_id, phase` | 必须与目标体系及协议一致，晶相来自已核对的标注。协议标识应绑定泛函、U、赝势、磁性、K 点与 EDIFF、能量定义、计算阶段和力、应力约定 |
| `structure` | 原帧的 pymatgen `Structure.as_dict()`。Python 接口 `build_pool` 也接受周期 ASE Atoms |
| `energy, energy_unit, forces, forces_unit` | 同帧总能量 `eV` 和与原子顺序一致的 N×3 力 `eV/angstrom` |
| `stress, stress_unit, magnetic_moments, magnetic_state` | 可选。应力为 ASE 约定的 6、9 或 3×3 分量，单位 `eV/angstrom^3`。磁矩按原子顺序。不同磁态冲突需核验 |
| `status, converged, checks_passed` | 分别为 `"completed", true, true`。由提供方确认电子收敛与同帧标签质量，沿用 Agent 自旋门槛。弛豫中间帧不授予平衡相资格 |
| `split` | 可选已有 `train/valid/test` 归属。与本次分组划分冲突则整池停止预览，不强行移动留出样本 |

先按路径、来源族、轨迹、已标注近重复和等价几何传递归组，再对副本去重。使用现有 `split_geometry_id` 识别周期平移和原子重排。不同晶胞表示、畸变近重复需在外部核对并提供 `near_group`。同一来源帧的几何冲突、等价几何的标签或晶相冲突进入 `rejected`。复用项目分组 80/10/10 划分，比例受组大小约束。独立组不足时看 `blocked_reason`。保留 `partitions` 和 `pool_version`，跨轮不更换清单或种子。

## 离线分轮

在清点请求中把 `mode` 改为 `offline`，补入以下字段。模型文件由使用者提供，示例元素顺序按实际体系调整。首次提取需要能导入 Joey mlip-kit 和 mace-torch 的环境。py1 可以用已验证缓存回放，仍需原权重文件核对摘要。

```json
{
  "budget": 8,
  "features": {
    "model_path": "encoder.model",
    "family": "MACE-OMAT",
    "head": null,
    "elements": ["Li", "O"],
    "num_layers": -1,
    "device": "cpu",
    "cache_dir": "feature_cache"
  },
  "targets": [{"phase": "P", "formula": "LiO"}]
}
```

- 也支持 `MACE-MH-1`，head 与元素顺序需同权重匹配。固定提取器版本绑定权重内容、模型族、head、层数、元素顺序和特征规则。每元素不变量均值拼接存在标记与原子分数，检索不缩放、不用 PCA。保留原子级特征。不要混用远端候选平均向量或不同版本的阈值。
- 首轮按晶相与 ASE 约简化学式分层，层内调用 Joey DIRECT，按层轮换并优先未选来源。只有 DIRECT 在本层训练侧做标准化和 PCA。检查 `coverage` 内的帧、来源和簇数，`uncovered_targets` 表示训练侧缺失的目标。端元也应列入 targets。这里不自动判定搜索充分。
- 下一轮加 `"previous": "round1.json"` 指向上轮完整输出。已选历史样本作固定中心，调用现有加权 KMeans++ FPS。可传 `weights` 字典，键为训练侧 ID，值为非负权重，可来自当前委员会 QBC。缺省权重 1。禁止把留出侧误差送入选点。每轮仍显式指定 budget。
- `offline_round` 与 `cumulative_ids` 只跟踪模拟选点。不会微调、变更 epoch、加载委员会或把历史训练当作新反馈。
- 若要核对选中样本的原始训练标签，可把 `mode` 设为 `training_records` 并用 `previous` 指向离线预览输出。入口重新验证池指纹和训练分区，只返回所选结构自身的标签与来源。该输出仍是预览，尚未登记训练或作为训练成功回执。

## 在线预览

沿用清点请求和 features，设置 `mode` 为 `online`。以下字段示范如何关联已有选点 JSON。支持 Agent 的 decisions 和远端 selected 记录，保持原候选顺序。使用原结构路径或内嵌结构，文件有 SHA256 时核对。缺少几何就拒绝该候选。

```json
{
  "selection": "original_selection.json",
  "trained_ids": [],
  "training_structures": [],
  "top_k": 8,
  "annotations": {
    "A": {
      "system_id": "target-01", "protocol_id": "reviewed-protocol-01",
      "phase": "P", "purpose": "coverage", "training_only": true,
      "submitted": false, "preselected": false, "risk": "ordinary",
      "training_version": "dataset-01", "priority": 1
    }
  }
}
```

`trained_ids` 为已实际入训的历史池规范 ID。`training_structures` 为其他已入训几何，每项用 `structure` 字典或 `structure_path` 加可选 `structure_index, format, structure_sha256`。只有已核实训练集为空时才用两个空数组。人工核对完整来源与结构绑定，已有审批和提交事实优先。不要使用不可信模型或归档文件。

1. 将真实用途与保护标志放入 annotations。仅 `coverage/model_improvement` 且明确仅训练可匹配。基态、端元、竞争相、验证、独立审计、混合用途、预选、已准备或已提交任务保留原计划。缺少用途或风险说明时同样保留。对普通风险候选，同协议、同相、同组成的精确周期几何命中可给出建议。
2. 同体系、协议、相与约简组成内按全局欧氏距离召回。按元素做双向最近原子环境检查，取最坏距离。若有训练集 T，再检查相对距离 d(A,B)/(d(A,T)+1e-12)，要求 d(B,T) 大于 d(A,B)。
3. 首次省略 `limits` 即可查看距离及 `uncalibrated`。只有提供与输出 `feature_version` 一致的 `limits` 对象（字段 `feature_version, absolute, local, relative`，后三项为正数）才试算建议。不同相或组成需分开标定，暂未设统一阈值。阈值由调用方提供，不能视为已验证。
4. 高分歧和外推点的 `risk` 分别为 `qbc` 和 `extrapolation`。需提供 `risk_evidence[B的ID]`，包含相同的 `risk`、当前 `model_version`、B 的 `geometry_id` 和独立核对后的 `confirmed: true`。本工具不会自行运行委员会。
5. 一对一按全局距离、局部距离、优先级和 ID 排序，冲突时尝试下一近邻。每项输出 `neighbors, suggestion, reason`，原动作始终是 `keep_original_dft`。B 只以自己的结构来源出现，不给 A 回填任何标签。

正式审批可直接提出精确几何的训练复用。近邻替代另外要求在 `history_dft.limits` 提供按独立来源数据标定的阈值，每条带明确的 `phase` 和 ASE 约简 `formula`，并绑定固定模型的 `feature_version`。模型须明确标记候选 `training_only: true`。普通风险和 QBC 训练候选可精确命中，近邻替代只用于普通风险。程序还会保护端元、基态、已提交任务、外推点和独立审计。

审批预览列出 A→B、实际计算数和成本。执行前重算同一计划，模型、候选、数据池、训练集或阈值变化时返回重审。获批的 B 优先进入下一轮历史训练批次，A 保留其原始结构并在训练模型启用后列入刷新评估。B 的结果不计为新 DFT，不作为相图收敛证据。

## 科学验收

冻结来源与特征版本，用训练侧按来源留组标定，比较加入 A、加入 B 和不加入的独立验证收益。对比原流程、一次性训练、分批预训练及在线替换，核算到达相同收敛标准的 DFT、GPU 时与补算成本。检查关键相召回、能量排序、电压平台与误替换，最终测试在方案锁定后使用。

真实体系验收时，核对训练输入、模型回收与版本变更后的历史来源分组和项目数据交叉情况。正式反馈与收敛仍使用现有独立证据规则。若以后要对 QBC 高分歧或外推候选使用历史替换，需要独立的委员会核验，并在真实体系上评估替换效果。
