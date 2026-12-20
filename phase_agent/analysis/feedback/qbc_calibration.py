"""Same-model, same-input single points only. Diagnostic samples are not a test set."""

from collections import defaultdict
import math


def paired_errors(state, model, forces):
    scores = defaultdict(set)
    for row in state.get("qbc_candidates") or []:
        sha = row.get("structure_sha256")
        q = row.get("f_std_max")
        if (sha and row.get("model_version") == model and (row.get("force_qbc_members") or 0) >= 2
                and type(q) in (float, int) and math.isfinite(q) and q >= 0):
            scores[sha].add(q)
    if not scores:
        return []
    errors = defaultdict(list)
    for row in forces:
        if row["comparison_status"] == "completed" and row.get("model_version") == model:
            errors[row["task_id"]].append(float(row["force_abs_error_eV_per_A"]))
    pairs = []
    for task in state.get("tasks") or []:
        key = task.get("task_id")
        values = scores.get(task.get("input_structure_sha256"), set())
        if (task.get("stage") == "dft_single_point" and task.get("model_version") == model
                and len(values) == 1 and key in errors):
            pairs.append(dict(task_id=key, force_std_max_mev_a=1000 * next(iter(values)),
                              force_mae_mev_a=1000 * math.fsum(errors[key]) / len(errors[key])))
    return pairs


def publish_qbc(folder, pairs):
    from matplotlib.figure import Figure
    from phase_agent.analysis.feedback.export_dft_products import _publish_csv

    _publish_csv(folder / "qbc_error.csv", list(pairs[0]), pairs)
    fig = Figure(figsize=(6, 4), layout="constrained")
    ax = fig.subplots()
    ax.scatter([p["force_std_max_mev_a"] for p in pairs],
               [p["force_mae_mev_a"] for p in pairs], color="#2F5D9B", alpha=.7)
    ax.axvline(5, ls="--", color="#747881", label="Reference QBC = 5")
    ax.axhline(100, ls=":", color="#C66A32", label="Reference MAE = 100")
    ax.set(xlabel="Max atomic force disagreement (meV/Å)", ylabel="Force MAE (meV/Å)",
           title=f"DFT single points (n={len(pairs)})")
    for i, (label, group) in enumerate((
        ("QBC ≤ 5", [p for p in pairs if p["force_std_max_mev_a"] <= 5]),
        ("QBC > 5", [p for p in pairs if p["force_std_max_mev_a"] > 5]),
    )):
        if group:
            high = sum(p["force_mae_mev_a"] > 100 for p in group)
            ax.text(.02, .96 - i * .07, f"{label}: MAE > 100 in {high}/{len(group)}",
                    transform=ax.transAxes, va="top", fontsize=9,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=.8))
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    fig.savefig(folder / "qbc_error.png", dpi=240)
