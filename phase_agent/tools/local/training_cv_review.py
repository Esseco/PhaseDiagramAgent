"""Compare the main model's test predictions or historical folds on matched DFT labels."""

import csv
import json
import math
from pathlib import Path

from phase_agent.analysis.feedback.dft_comparison_tables import (
    build_comparison_tables,
    comparison_metrics,
)


def prepare_cv_review(state, job, result):
    root = Path(job["directory"]) / "results"

    def rows(name):
        with (root / name).open(encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))

    energies = rows("energy_comparison.csv")
    forces = rows("force_comparison.csv")
    ids = {row.get("task_id") for row in energies if row.get("task_id")}
    records = [
        r
        for r in state.get("dft_dataset_records", [])
        if r.get("task_id") in ids and r.get("model_version") == job["original_model_version"]
    ]
    baseline, baseline_forces = build_comparison_tables(
        records, state.get("dft_mlip_comparisons", []), round_name=Path(job["directory"]).name
    )
    old = {r["task_id"]: r for r in baseline if r["comparison_status"] == "completed"}
    matched = [
        r
        for r in energies
        if r.get("task_id") in old
        and abs(float(r["E_DFT_eV_per_atom"]) - old[r["task_id"]]["dft_energy_eV_per_atom"]) < 1e-8
    ]
    matched_ids = {r["task_id"] for r in matched}
    # Compare only identical labeled force components, with unchanged atom order.
    old_forces = {
        (r["task_id"], int(r["atom_index"]), "xyz".index(r["component"])): r
        for r in baseline_forces
        if r["comparison_status"] == "completed"
    }
    force_errors = []
    matched_old_forces = []
    for row in forces:
        if row.get("task_id") not in matched_ids:
            continue
        key = (
            row["task_id"],
            int(row["atom_index"]),
            int(row["component"]) if row["component"].isdigit() else "xyz".index(row["component"]),
        )
        previous = old_forces.get(key)
        if previous and abs(float(row["F_DFT_eV_per_A"]) - previous["dft_force_eV_per_A"]) < 1e-8:
            force_errors.append(float(row["F_MLIP_eV_per_A"]) - float(row["F_DFT_eV_per_A"]))
            matched_old_forces.append(previous)

    def stats(values):
        return (
            {
                "mae": sum(abs(v) for v in values) / len(values),
                "rmse": math.sqrt(sum(v * v for v in values) / len(values)),
            }
            if values
            else None
        )

    holdout = "test_metrics" in result
    sample = "测试" if holdout else "折外"
    model_label = "主模型" if holdout else "折外模型"
    report = {
        "evaluation_type": "baseline_vs_grouped_holdout"
        if holdout
        else "baseline_vs_grouped_out_of_fold",
        "activatable": False,
        "training_fingerprint": result["fingerprint"],
        "structures": len(matched),
        "force_components": len(force_errors),
        "returned_structures": len(energies),
        "old": comparison_metrics([old[k] for k in matched_ids], matched_old_forces, {}),
        "new": {
            "energy_per_atom": stats(
                [float(r["E_MLIP_eV_per_atom"]) - float(r["E_DFT_eV_per_atom"]) for r in matched]
            ),
            "forces": stats(force_errors),
        },
        "limitations": [
            (
                "测试集未参与本轮拟合与早停，跨轮比较仍需核实数据重合。"
                if holdout
                else "K折评估训练方法，不是最终全数据模型的独立测试。"
            ),
            "未匹配旧模型同帧预测的结构不用于改善幅度计算；未评估近凸包排序。",
        ],
        "next_proposal": "按已确认路线申请切换本轮新模型，刷新结构与MLIP相图，进入下一轮科学决策。独立验证不因切换或刷新而自动完成。",
    }
    source_epoch = (job.get("report") or {}).get("epoch") or (
        result.get("test_metrics") or result.get("kfold_metrics") or {}
    ).get("epoch")
    import re

    epoch_match = re.fullmatch(r"epoch(\d+)", str(source_epoch or ""))
    next_epoch = f"epoch{int(epoch_match[1]) + 1}" if epoch_match else "下一 epoch"
    report.update(
        source_epoch=source_epoch,
        next_epoch=next_epoch,
        report_path=str(root / "finetuning_results.md"),
    )
    overall = {
        "structures": len(energies),
        "force_components": len(forces),
        "energy_per_atom": stats(
            [float(r["E_MLIP_eV_per_atom"]) - float(r["E_DFT_eV_per_atom"]) for r in energies]
        ),
        "forces": stats([float(r["F_MLIP_eV_per_A"]) - float(r["F_DFT_eV_per_A"]) for r in forces]),
    }
    report["all_test" if holdout else "all_out_of_fold"] = overall
    path = root / ("test_baseline_review.json" if holdout else "cv_baseline_review.json")
    content = json.dumps(report, ensure_ascii=False, indent=2)
    if not path.exists() or path.read_text(encoding="utf-8") != content:
        path.write_text(content, encoding="utf-8")

    def metric(value, unit):
        return (
            f"{value['mae'] * 1000:.2f}/{value['rmse'] * 1000:.2f} {unit}"
            if value and value.get("mae") is not None
            else "缺少匹配数据"
        )

    markdown = "\n".join(
        [
            f"# {source_epoch or '本轮'} 微调结果",
            "",
            f"原模型：`{job['original_model_version']}`",
            "",
            "## 主模型留出测试集评估" if holdout else "## 本轮分组 K 折评估",
            "",
            f"本轮回传 {len(energies)} 个结构、{len(forces)} 个力分量。下表为{sample}误差。",
            "",
            "| 证据范围 | 能量 MAE/RMSE (meV/atom) | 力 MAE/RMSE (meV/Å) |",
            "| --- | --- | --- |",
            f"| 全部{sample}样本 | "
            + metric(overall["energy_per_atom"], "")
            + " | "
            + metric(overall["forces"], "")
            + " |",
            "| 匹配样本：旧模型 | "
            + metric(report["old"]["energy_per_atom"], "")
            + " | "
            + metric(report["old"]["forces"], "")
            + " |",
            f"| 匹配样本：{model_label} | "
            + metric(report["new"]["energy_per_atom"], "")
            + " | "
            + metric(report["new"]["forces"], "")
            + " |",
            "",
            f"可比范围：匹配结构 {len(matched)}/{len(energies)}；匹配力分量 {len(force_errors)}/{len(forces)}。",
            "仅同帧、同标签和同分量的新旧指标可用于改善幅度比较。",
            "",
            "## 证据限制",
            "",
            *["- " + text for text in report["limitations"]],
            "",
            "## 下一步审批",
            "",
            f"候选结果交接及前置核对通过后，请批准是否进入 {next_epoch}（切换本轮新模型）。",
            "当前模型保持不变；只有批准已展示的候选方案后才执行切换。",
            "首批本地刷新输入以切换审批单展示的范围和成本为准，未列明时另审。提交计算另审。",
            "",
            "## 原始证据",
            "",
            *[
                f"- `{root / name}`"
                for name in (
                    "training.finished.json",
                    "models.json",
                    "test_metrics.csv" if holdout else "kfold_metrics.csv",
                    "energy_comparison.csv",
                    "force_comparison.csv",
                    path.name,
                )
            ],
            "",
        ]
    )
    markdown_path = Path(report["report_path"])
    if not markdown_path.exists() or markdown_path.read_text(encoding="utf-8") != markdown:
        markdown_path.write_text(markdown, encoding="utf-8")
    message = (
        f"本轮微调结果报告已生成：{markdown_path}。匹配结构 {len(matched)}/{len(energies)}，力分量 {len(force_errors)}。"
        + f"\n旧模型→{model_label}：能量MAE/RMSE "
        + metric(report["old"]["energy_per_atom"], "meV/atom")
        + " → "
        + metric(report["new"]["energy_per_atom"], "meV/atom")
        + "；力MAE/RMSE "
        + metric(report["old"]["forces"], "meV/Å")
        + " → "
        + metric(report["new"]["forces"], "meV/Å")
        + "。\n执行方案："
        + report["next_proposal"]
        + " 本报告不激活模型。"
    )
    return report, message


def register_cv_candidate(current, key, job, result, report, handoff=None):
    """Register reviewed evidence. Only a local handoff needs a review-file digest."""
    holdout = "test_metrics" in result
    metric = result.get("test_metrics") or result.get("kfold_metrics") or {}
    evaluation = "heldout_test_review" if holdout else "grouped_cross_validation_review"
    complete = (
        report["structures"] > 0
        and report["structures"] == report["returned_structures"]
        and report["force_components"] == int(metric["force_components"])
    )
    improved = complete and all(
        report["new"][name][metric] <= report["old"][name][metric]
        for name in ("energy_per_atom", "forces")
        for metric in ("mae", "rmse")
    )
    if not holdout and (report["structures"] <= 0 or report["force_components"] <= 0):
        return False
    from copy import deepcopy
    from phase_agent.tools.local.training_handoff import digest_file

    model = deepcopy(next(row for row in result["models"] if row["is_main_model"]))
    version = "remote-" + key + "-" + result["fingerprint"][:12]
    model.update(
        version=version,
        model_path=model.get("remote_model_path") or model["model_path"],
        dataset_version=job["report"].get("training_round") or Path(job["directory"]).name,
        members=deepcopy(result["models"]),
        **deepcopy(job.get("report", {}).get("training_snapshot") or {}),
    )
    validation = {
        "status": "completed",
        "passed": True,
        "evaluation_type": evaluation,
        **({"heldout_test_completed": True, "test_metrics": report["all_test"]} if holdout else {}),
        "evidence_status": "research_candidate",
        "independent_test_completed": False,
        "checks": {"fully_matched": complete},
        "energy_and_force_improved": improved,
        "old_metrics": report["old"],
        "new_metrics": report["new"],
        "validation_data_version": "cv-" + result["fingerprint"],
        "limitations": [
            *report["limitations"],
            *(
                []
                if complete
                else [
                    f"同帧新旧模型比较仅覆盖 {report['structures']}/{report['returned_structures']} 个结构；其余样本不用于改善判断。"
                ]
            ),
        ],
        "activate_new_model": False,
    }
    stored = current.setdefault("candidate_models", {}).get(version)
    if stored and stored.get("status") == "user_rejected":
        if handoff is None:
            return False
        handoff.update(stage="candidate_rejected", candidate_model_version=version,
                       reason="该候选已被拒绝，未重新申请激活。")
        return True
    current["candidate_models"][version] = {
        "model": model,
        "validation": validation,
        "old_model_version": job["original_model_version"],
        "dft_data_version": model["dataset_version"],
        "validation_data_version": validation["validation_data_version"],
        "status": "validated_candidate",
        "evidence_status": "research_candidate",
    }
    if stored and stored.get("validation") == validation and stored.get("model") == model:
        for field in ("agent_review", "agent_review_diagnostic", "superseded_agent_reviews"):
            if field in stored:
                current["candidate_models"][version][field] = deepcopy(stored[field])
    if handoff is None:
        return True
    filename = "test_baseline_review.json" if holdout else "cv_baseline_review.json"
    artifact = Path(job["directory"]) / "results" / filename
    handoff.update(
        stage="awaiting_activation_approval",
        candidate_model_version=version,
        evidence_type=evaluation,
        training_report_path=report.get("report_path"),
        source_epoch=report.get("source_epoch"),
        next_epoch=report.get("next_epoch"),
        review_sha256=digest_file(artifact),
        reason=(
            f"主模型已在 {report['returned_structures']} 帧留出测试集上完成评估。"
            f"可比旧模型的同帧结构有 {report['structures']} 帧。切换候选 {version} 仍需审批。"
            if holdout
            else f"本轮微调已完成，K折同帧评估已完成，改善情况见指标。按已确认路线切换候选 {version}，随后刷新已有结构与凸包，进入下一轮科学决策。K折不等同最终模型独立测试。\n如同意，回复：激活候选 {version} 原因：本轮训练完成，采用新模型刷新凸包后评估收敛与DFT缺口。"
        ),
    )
    return True
