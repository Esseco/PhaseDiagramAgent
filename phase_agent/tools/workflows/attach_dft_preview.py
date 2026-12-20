"""Single preview boundary for both initial and human-revised DFT actions."""

from copy import deepcopy
from phase_agent.tools.workflows.preview_dft_inputs import preview_dft_inputs


def attach_dft_preview(action, state, config):
    if action.get("tool") != "select_dft_candidates":
        return deepcopy(action), None
    clean = deepcopy(action)
    clean.setdefault("parameters", {}).pop("dft_input_preview", None)
    clean["parameters"].pop("history_replacements", None)
    from phase_agent.tools.workflows.dft_selection_plot import require_dft_selection_plot
    diagnostic = None
    try:
        require_dft_selection_plot(state, clean["parameters"].get("decisions") or [])
    except (ValueError, OSError, TypeError, KeyError, ImportError) as error:
        return None, "dft_selection_plot_required: " + str(error)
    try:
        from phase_agent.science.history_dft.online import replacement_preview

        history = replacement_preview(clean, state, config)
    except (ValueError, OSError, TypeError, KeyError, ImportError, RuntimeError) as error:
        history = None
        diagnostic = "历史 DFT 匹配未使用：" + str(error)
    if history:
        clean["parameters"]["history_replacements"] = history
    preview, error = preview_dft_inputs(clean, state, config)
    if error:
        return None, error
    if diagnostic:
        preview.setdefault("warnings", []).append(diagnostic)
    if history:
        replaced = {row["candidate_id"] for row in history["matches"]}
        preview["history_replacement_count"] = len(replaced)
        preview["history_replacements"] = [
            {"candidate_id": row["candidate_id"], "history_record_id": row["history_record_id"]}
            for row in history["matches"]
        ]
        preview.setdefault("warnings", []).append("历史结构仅用于训练，原候选待模型更新后复评。")
    clean["parameters"]["dft_input_preview"] = preview
    clean["budget"] = preview["relative_cost"]
    return clean, None
