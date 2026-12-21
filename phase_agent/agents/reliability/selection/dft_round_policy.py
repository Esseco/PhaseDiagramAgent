"""Count current-round DFT tasks independently of advisory cost budgets."""


def dft_task_limit(config):
    selection = (config.get("dft") or {}).get("selection") or {}
    limit = selection.get("max_tasks_per_round", 100)
    if type(limit) is not int or limit < 1:
        raise ValueError("dft.selection.max_tasks_per_round must be a positive integer")
    return limit


def dft_selection_policy(config):
    """Use the same evidence and round limit for new and revised proposals."""
    from phase_agent.analysis.phase.phase_dft_sampling import dft_sampling_reference

    return {
        "reference_framework": dft_sampling_reference(),
        **((config.get("dft") or {}).get("selection") or {}),
        "max_tasks_per_round": dft_task_limit(config),
        "single_point_cost_per_round": None,
        "round_task_scope": "single_point_and_relax_combined_including_registered_tasks",
        "batch_size_instruction": "Size the batch from scientific evidence. Costs are estimates. Do not fill the cap.",
        "supported_input_types": ["DFT_SINGLE_POINT", "DFT_RELAX"],
        "instruction": "单点优先，遵守 max_relax_fraction。单点不先优化，勿依赖执行器改写所选类型。",
    }


def round_dft_tasks(state, config):
    model = config.get("mlip") or {}
    version = state.get("active_model_version") or model.get("version") or model.get("name")
    generation_cycle = len(state.get("generation_history") or [])
    return [
        row
        for row in state.get("tasks") or []
        if row.get("stage") in {"dft_single_point", "dft_relax"}
        and not row.get("mp_reference_id")
        and row.get("model_version") == version
        and row.get("generation_cycle") == generation_cycle
        and row.get("status") != "cancelled"
    ]
