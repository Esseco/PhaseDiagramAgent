"""Describe existing parameter paths without exposing their additional values."""


def build_config_field_catalog(config):
    meanings = {
        "mp_competing_phases.shared_repo_path": "全局 Ehull 使用的竞争相 DFT 库 JSON 路径",
        "mp_competing_phases.reference_manifest": "可选的已核验竞争相 DFT 来源清单路径",
        "mp_competing_phases.protocol_id": "竞争相 DFT 协议标识，包括赝势、U、色散、磁态及能量口径",
        "mp_competing_phases.dft_parameters": "可选的竞争相专用 VASP 参数，缺省继承项目 DFT 参数",
        "mp_competing_phases.max_arity": "MP 查询的组分元数上限；Na–Mn–O 全局分解检查设为 3",
        "history_dft.enabled": "是否使用已有历史 DFT 数据，默认关闭",
        "history_dft.startup_mode": "旧配置兼容字段；每轮按 Relax-MC 后的采点决定历史复用",
        "history_dft.manifest": "历史 DFT 数据清单文件路径",
        "history_dft.initial_batch": "旧配置兼容字段；正式流程由当前采点决定 FT 样本",
        "history_dft.system_id": "历史 DFT 目标体系标识",
        "history_dft.protocol_id": "历史 DFT 计算协议标识",
        "history_dft.budget": "每轮历史 DFT 选点预算",
        "history_dft.features.model_path": "本地固定特征模型权重路径",
        "history_dft.features.family": "固定特征模型系列，MACE-OMAT 或 MACE-MH-1",
        "history_dft.features.head": "固定特征模型的head",
        "history_dft.features.elements": "特征向量使用的元素顺序",
        "history_dft.features.cache_dir": "固定模型特征缓存目录",
        "run.initial_states_per_branch": "每个branch初态数量上限；静电能前10随机选，实际最多3个；不足时保留实际数量",
        "run.batch_size": "本轮入选branch数量上限",
        "run.total_quota": "本轮生成候选branch总配额",
        "run.seed": "随机种子",
        "budgets.total_relative_cost": "总相对成本预算",
        "mlip.model_path": "超算端MLIP模型路径",
        "mlip.framework": "MLIP框架（mace/sevennet/chgnet/orb/nep）",
        "mlip.model_name": "本地MLIP模型预设或名称",
        "mlip.local_repo_path": "旧配置兼容字段，已停用",
        "calculation.mlip_version": "科学计算MLIP版本，与对话模型不同",
    }
    meanings.update(
        {
            "system.boundary.P": "用户允许的相边界；列表表示所有Na含量使用同一相列表，对象表示按Na端点/区间分相",
            "system.boundary.TM_ratio": "用户指定的过渡金属元素及正比例，完整替换元素映射",
            "system.H_generation.size_max": "生成H的尺寸上限",
            "python_environments.remote_python": "超算DFT/提取环境",
            "python_environments.remote_mlip": "超算Relax/MC/MACE环境",
        }
    )
    meanings.update(
        {
            "system.H_generation.size_min": "超胞体积倍数下限；未指定时保留现值，不代表用户限制",
            "system.H_generation.size_step": "体积倍数枚举步长；默认1，奇偶限制须用户明确指定",
            "system.H_generation.selected_recommendation_indices": "用户明确选择的周期包含约束；空列表表示不额外限制",
            "system.H_generation.min_distance_angstrom": "最短层内周期距离的一半下限，单位Å，不是原子间距",
            "budgets.structure_limits.max_det_H": "全局超胞体积倍数上限，与生成范围一致",
            "budgets.structure_limits.max_atoms": "单结构原子数上限",
            "convergence.final_energy_mae_tolerance": "最终能量MAE阈值，单位eV/atom；meV/atom需除1000",
            "convergence.final_energy_rmse_tolerance": "DFT同帧单点能量RMSE阈值，eV/atom；为空时仅报告",
            "convergence.final_force_mae_tolerance": "DFT同帧单点力分量MAE阈值，eV/Å；为空时仅报告",
            "convergence.final_force_rmse_tolerance": "DFT同帧单点力分量RMSE阈值，eV/Å；为空时仅报告",
            "convergence.ground_state_energy_mae_tolerance": "基态同帧单点能量 MAE 上限，eV/atom",
            "convergence.ground_state_force_rmse_tolerance": "基态同帧单点力分量 RMSE 上限，eV/Å",
            "convergence.phase_competition_gap_ev_per_atom": "同成分竞争相距MLIP最低能相小于此能差时需DFT单点排序复核，eV/atom",
            "convergence.hull_change_tolerance": "凸包变化阈值，采用相图定义的能量归一化",
            "convergence.stable_model_update_epochs": "连续稳定模型更新轮数，不是训练epoch数",
            "dft.parameter_source": "DFT参数来源；采用默认值需说明来源",
            "dft.parameters": "用户DFT设置；单点与弛豫设置须区分",
            "python_environments.local_python": "本地管理和分析环境；未另指定使用py1",
            "energy_conventions.voltage_references.Na": "Na 电压参考化学势，单位 eV/atom；默认 -1.288，若不适用当前体系请在确认前修改并提供来源",
        }
    )
    derived = {
        "system.constraints.phases": "system.boundary.P",
        "system.constraints.TM_ratio": "system.boundary.TM_ratio",
        "system.species.substitutional": "system.boundary.TM_ratio",
        "system.occupancy_rules.substitutional_sites": "system.boundary.TM_ratio",
    }
    atomic = {"system.boundary.P", "system.boundary.TM_ratio", *derived}
    fields = {}

    def visit(value, path):
        if isinstance(value, dict) and value and path not in atomic:
            for key, child in value.items():
                if any(
                    word in str(key).upper() for word in ("API_KEY", "PASSWORD", "SECRET", "TOKEN")
                ):
                    continue
                if path == "system.boundary.H":
                    continue
                visit(child, f"{path}.{key}" if path else str(key))
        else:
            fields[path] = {"type": type(value).__name__, "editable": path not in derived}
            if path in derived:
                fields[path]["derived_from"] = derived[path]
            if path == "system.boundary.P":
                fields[path]["replace_types"] = ["list", "dict"]
            elif path == "system.boundary.TM_ratio":
                fields[path]["replace_types"] = ["dict"]
            if path in meanings:
                fields[path]["meaning"] = meanings[path]

    visit(config, "")
    return fields


def config_patch_field_errors(response, catalog):
    """Reject derived fields before a patch reaches filesystem mutation."""
    if not isinstance(response, dict) or not isinstance(response.get("patch", {}), dict):
        return ["patch must be an object"]

    def paths(patch, prefix=""):
        for key, value in patch.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            yield path
            if isinstance(value, dict):
                yield from paths(value, path)

    errors = []
    for path in paths(response.get("patch", {})):
        for field, contract in catalog.items():
            if not contract["editable"] and (path == field or path.startswith(field + ".")):
                errors.append(
                    f"{path}: read-only derived field; write source {contract['derived_from']}"
                )
                break
    return errors
