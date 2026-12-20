"""Publish test and historical out-of-fold plots from verified training receipts."""

import csv
import hashlib
import json
from os.path import relpath
from pathlib import Path
import re

from phase_agent.analysis.feedback.export_dft_products import _publish_bytes
from phase_agent.analysis.feedback.output_paths import summary_paths
from phase_agent.evidence.model_epoch import model_epoch
from phase_agent.tools.local.recover_remote_training import training_result_files


def _verified(job, key):
    result = job.get("returned_results") or {}
    fingerprint = result.get("fingerprint") or ""
    if len(fingerprint) != 64 or result.get("status") not in {
        "validation_required",
        "metadata_required",
    }:
        raise ValueError("训练结果未登记或未通过回收校验")
    root = Path(job["directory"]) / "results"
    selected = job.get("model_manifest_file") or (job.get("training_handoff") or {}).get(
        "manifest_result"
    )
    manifest = Path(selected) if selected else root / "models.json"
    if manifest.resolve().parent != root.resolve():
        raise ValueError("模型清单路径不属于该训练结果")
    paths = {name: root / name for name in training_result_files(job)}
    paths["models.json"] = manifest
    digest = hashlib.sha256()
    for name in paths:
        digest.update(name.encode())
        with paths[name].open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    if digest.hexdigest() != fingerprint:
        raise ValueError("训练文件与已登记指纹不一致")
    version = (job.get("training_handoff") or {}).get("candidate_model_version")
    expected = f"remote-{key}-{fingerprint[:12]}"
    if version and version != expected:
        raise ValueError("训练任务与模型版本绑定不一致")
    marker = json.loads(paths["training.finished.json"].read_text(encoding="utf-8-sig"))
    if marker.get("status") != "completed" or marker.get("original_model_version") != job.get(
        "original_model_version"
    ):
        raise ValueError("训练完成标记或来源模型不一致")

    def rows(name):
        with paths[name].open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    energies, forces, metrics = (
        rows("energy_comparison.csv"),
        rows("force_comparison.csv"),
        rows("test_metrics.csv" if "test_metrics.csv" in paths else "kfold_metrics.csv"),
    )
    holdout = "test_metrics.csv" in paths
    totals = [r for r in metrics if r.get("split") == "test"] if holdout else [
        r for r in metrics if r.get("fold") == "all_out_of_fold"
    ]
    if (
        len(totals) != 1
        or int(totals[0]["structures"]) != len(energies)
        or int(totals[0]["force_components"]) != len(forces)
        or marker.get("test_structures" if holdout else "out_of_fold_structures") != len(energies)
    ):
        raise ValueError("评估点数与训练汇总不一致")
    folds = {r.get("fold") for r in energies}
    if not holdout and (
        None in folds
        or len(folds) != marker.get("folds")
        or {r.get("fold") for r in forces} != folds
    ):
        raise ValueError("折外数据折数不一致")
    energy = [
        {
            "comparison_status": "completed",
            "task_id": r["task_id"],
            "dft_energy_eV_per_atom": float(r["E_DFT_eV_per_atom"]),
            "mlip_energy_eV_per_atom": float(r["E_MLIP_eV_per_atom"]),
        }
        for r in energies
    ]
    force = [
        {
            "comparison_status": "completed",
            "task_id": r["task_id"],
            "dft_force_eV_per_A": float(r["F_DFT_eV_per_A"]),
            "mlip_force_eV_per_A": float(r["F_MLIP_eV_per_A"]),
        }
        for r in forces
    ]
    return fingerprint, version, energy, force


def _publish_loss(folder, history):
    from io import BytesIO
    from matplotlib.figure import Figure

    if not history:
        return False
    fig = Figure(figsize=(6.4, 4.2), layout="constrained")
    ax = fig.subplots()
    for split, color in (("train", "#2F5D9B"), ("valid", "#C66A32")):
        for member in sorted({r["member"] for r in history if r["split"] == split}):
            rows = sorted((r["epoch"], r["loss"]) for r in history
                          if r["member"] == member and r["split"] == split)
            ax.plot(*zip(*rows), color=color, marker=".", alpha=.8, label=f"{member} {split}")
    ax.set(xlabel="Epoch", ylabel="Loss")
    ax.legend(frameon=False, fontsize=8, bbox_to_anchor=(1, 1), loc="upper left")
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=240)
    _publish_bytes(folder / "loss.png", buffer.getvalue())
    return True


def publish_training_parity(state, directory):
    from phase_agent.analysis.feedback.dft_parity_plots import export_parity_plots

    root = Path(directory).resolve()
    registered = state.get("analysis_output_directory")
    clean_layout = registered and root.name == "outputs" and root == Path(registered).resolve()
    if not root.is_dir() or (root.name != "analysis_outputs" and not clean_layout):
        raise ValueError("分析输出目录未登记")
    from phase_agent.evidence.dft_extrapolation import failed_dft_task_ids

    failed_ids = failed_dft_task_ids(state)
    active = state.get("active_model_version")
    outcomes = []
    candidates = []
    for key, job in (state.get("remote_finetune_jobs") or {}).items():
        if not re.fullmatch(r"[A-Za-z0-9_-]+", str(key)):
            continue
        holdout = "test_metrics.csv" in training_result_files(job)
        scope = "Held-out test" if holdout else "K-fold out-of-fold"
        if ((job.get("report") or {}).get("history_dft_scope") or {}).get("monitoring_only"):
            scope = "Historical monitoring"
        epoch = model_epoch(state, job.get("original_model_version"))
        row = {"job_id": key, "source_epoch": epoch, "status": "unavailable",
               "evaluation_type": "grouped_holdout" if holdout else "kfold_out_of_fold",
               "model_version": (job.get("training_handoff") or {}).get("candidate_model_version")}
        try:
            if not epoch:
                raise ValueError("无法确认训练来源轮次")
            fingerprint, version, energies, forces = _verified(job, key)
            excluded = sorted({r["task_id"] for r in energies if r["task_id"] in failed_ids})
            energies = [r for r in energies if r["task_id"] not in failed_ids]
            forces = [r for r in forces if r["task_id"] not in failed_ids]
            row["excluded_extrapolation_failed_task_ids"] = excluded
            round_name = Path(job["directory"]).name
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", round_name) or round_name in {".", ".."}:
                raise ValueError("训练轮次名称不可安全用于目录")
            parent = root / epoch / ("Test_Error" if holdout else "KFold_Error")
            folder = parent / round_name
            number = 2
            while folder.exists():
                identity = folder / "training_identity.json"
                if (
                    identity.is_file()
                    and json.loads(identity.read_text(encoding="utf8")).get("job_id") == key
                ):
                    break
                folder = parent / f"{round_name}-{number:02d}"
                number += 1
            if not energies or not forces:
                if folder.is_dir():
                    import uuid

                    archive = (
                        root / "history" / "training_parity" / ("filtered-" + uuid.uuid4().hex)
                    )
                    archive.parent.mkdir(parents=True, exist_ok=True)
                    folder.rename(archive)
                raise ValueError("剔除外推失败结构后没有完整评估配对")
            label = f"{scope} | {epoch} | {key}"
            if excluded:
                from phase_agent.analysis.feedback.dft_parity_plots import archive_filtered_parity

                archive_filtered_parity(root, folder, energies, forces, label)
            plot = export_parity_plots(energies, forces, folder, label)
            if plot.get("status") != "completed":
                raise ValueError(plot.get("reason", "绘图失败"))
            receipt = Path(job["directory"]) / "results" / "training.finished.json"
            history = json.loads(receipt.read_text(encoding="utf-8-sig")).get("loss_history")
            row["loss_available"] = _publish_loss(folder, history)
            _publish_bytes(
                folder / "training_identity.json",
                (
                    json.dumps(
                        {"job_id": key, "fingerprint": fingerprint}, ensure_ascii=False, indent=2
                    )
                    + "\n"
                ).encode("utf8"),
            )
            row.update(
                status="completed",
                model_version=version,
                fingerprint=fingerprint,
                directory=str(folder),
                metrics=plot["metrics"],
            )
            _publish_bytes(
                folder / "README.md",
                (
                    f"# {scope} | {epoch} | {key}\n\n"
                    + ("[Loss](loss.png)\n\n" if row["loss_available"] else "Loss unavailable.\n\n")
                    + ("主模型在本轮独立留出的测试集上评估。" if holdout else "折外预测只评估训练方法。")
                    + "图中剔除已确认外推失败的结构，未重新训练。\n\n[能量](energy_parity.png) · [受力](force_parity.png) · [指标](parity_metrics.json)\n"
                ).encode("utf8"),
            )
            if version == active and job.get("activated") is True:
                candidates.append((row, energies, forces))
        except (OSError, ValueError, KeyError, TypeError) as error:
            row["reason"] = str(error)
        outcomes.append(row)
    is_test = len(candidates) == 1 and candidates[0][0]["evaluation_type"] == "grouped_holdout"
    latest = root / "latest" / ("Test_Error" if is_test else "KFold_Error")
    old_status_path = root / "latest" / "training_parity_status.json"
    try:
        old_status = json.loads(old_status_path.read_text(encoding="utf8"))
    except (OSError, ValueError):
        old_status = {}
    current_identity = candidates[0][0]["fingerprint"] if len(candidates) == 1 else None
    for previous in (root / "latest/KFold_Error", root / "latest/Test_Error"):
        if not previous.is_dir() or (
            previous == latest and current_identity and old_status.get("fingerprint") == current_identity
        ):
            continue
        import uuid

        archive = root / "history" / "training_parity" / ("previous-" + uuid.uuid4().hex)
        archive.parent.mkdir(parents=True, exist_ok=True)
        previous.rename(archive)
    status = {
        "status": "unavailable",
        "model_version": active,
        "reason": "当前模型没有唯一匹配且已校验的微调评估结果",
    }
    if len(candidates) == 1:
        row, energies, forces = candidates[0]
        scope = "Held-out test" if is_test else "K-fold out-of-fold"
        label = f"{scope} | {row['source_epoch']} | {row['job_id']}"
        if row.get("excluded_extrapolation_failed_task_ids"):
            from phase_agent.analysis.feedback.dft_parity_plots import archive_filtered_parity

            archive_filtered_parity(root, latest, energies, forces, label)
        if row.get("loss_available"):
            _publish_bytes(latest / "loss.png", (Path(row["directory"]) / "loss.png").read_bytes())
        plot = export_parity_plots(energies, forces, latest, label)
        if plot.get("status") == "completed":
            status = {
                "status": "completed",
                "model_version": active,
                "job_id": row["job_id"],
                "source_epoch": row["source_epoch"],
                "loss_available": row.get("loss_available", False),
                "fingerprint": row["fingerprint"],
                "metrics": plot["metrics"],
                "evaluation_type": row["evaluation_type"],
            }
    _publish_bytes(
        root / "latest" / "training_parity_status.json",
        (json.dumps(status, ensure_ascii=False, indent=2) + "\n").encode("utf8"),
    )
    reports, trends = summary_paths(root)
    trend_prefix = "latest/" if trends != reports else ""
    current = Path(relpath(latest, reports)).as_posix()
    report = {
        "latest": status,
        "jobs": outcomes,
        "interpretation": "主模型测试集和历史 K 折结果分开统计，跨轮比较需注意样本变化。",
    }
    _publish_bytes(
        reports / "training_parity_index.json",
        (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode("utf8"),
    )
    from phase_agent.analysis.feedback.kfold_error_trend import publish_kfold_error_trend

    lines = ["# 微调模型误差", "", report["interpretation"], ""]
    for holdout, prefix, title in (
        (True, "Test_Error", "主模型留出测试集"),
        (False, "KFold_Error", "历史 K 折折外评估"),
    ):
        jobs = [row for row in outcomes if (row["evaluation_type"] == "grouped_holdout") == holdout]
        if not jobs:
            continue
        trend = publish_kfold_error_trend(state, root, jobs, holdout=holdout)
        if holdout == is_test or "trend" not in report:
            report["trend"] = trend
        lines.append(
            f"- {title} · [能量]({trend_prefix}{prefix}_E_MAE_by_epoch.png) · "
            f"[受力]({trend_prefix}{prefix}_F_MAE_by_epoch.png) · [数据]({trend_prefix}{prefix}_MAE_by_epoch.csv)"
        )
    def figure_links(folder, row):
        links = [f"[能量]({folder}/energy_parity.png)", f"[受力]({folder}/force_parity.png)"]
        if row.get("loss_available"):
            links.append(f"[Loss]({folder}/loss.png)")
        return " · ".join(links)

    if status["status"] == "completed":
        lines.append("当前模型：" + figure_links(current, status))
    else:
        lines.append("当前模型不可用：" + str(status["reason"]))
    for item in outcomes:
        lines.append("")
        title = f"{item.get('source_epoch') or '轮次未知'} · {item['job_id']}"
        if item["status"] == "completed":
            folder = Path(relpath(item["directory"], reports)).as_posix()
            lines.append(
                f"- {title}：{figure_links(folder, item)} · [说明]({folder}/README.md)"
            )
        else:
            lines.append(f"- {title}：未生成；{item.get('reason', '未知原因')}")
    _publish_bytes(reports / "training_parity.md", ("\n".join(lines) + "\n").encode("utf8"))
    return report
