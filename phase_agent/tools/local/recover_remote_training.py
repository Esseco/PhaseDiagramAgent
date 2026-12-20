"""Validate lightweight returned training artifacts; never load or activate models."""

import csv
import hashlib
import json
import math
from copy import deepcopy
from pathlib import Path, PurePosixPath

FILES = (
    "training.finished.json",
    "models.json",
    "kfold_metrics.csv",
    "energy_comparison.csv",
    "force_comparison.csv",
)
INACTIVE = {"abandoned", "cancelled", "superseded"}


def training_result_files(job):
    if ((job.get("report") or {}).get("main_model") or {}).get(
        "evaluation_type"
    ) == "grouped_holdout":
        return (*FILES[:2], "test_metrics.csv", *FILES[3:])
    return FILES


def _csv(path, columns):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not set(columns).issubset(reader.fieldnames or []):
            raise ValueError(f"{path.name} 缺少必要列")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path.name} 无数据")
    for row in rows:
        for column in columns:
            if not math.isfinite(float(row[column])):
                raise ValueError(f"{path.name} 含非有限数值")
    return rows


def _verify_external_results(report, models, energies, forces):
    external = report.get("external_committee")
    if not external:
        return
    trusted = {row["model_id"]: row for row in external["members"]}
    for model in models:
        member = trusted[model["model_id"]]
        if (
            any(
                model.get(k) != member[k]
                for k in (
                    "model_path",
                    "sha256",
                    "mace_head",
                    "mace_default_dtype",
                )
            )
            or model["remote_model_path"] != member["model_path"]
            or model["is_committee_member"] is not True
            or model["is_main_model"] != (model["model_id"] == report["main_model"]["final_model"])
        ):
            raise ValueError("External checkpoint identity differs from registration")
    if report["main_model"].get("evaluation_type") == "grouped_holdout":
        return
    expected = {
        (fold["model_id"], identity): count
        for fold in report["main_model"]["fold_jobs"]
        for identity, count in fold["heldout_atoms"].items()
    }
    observed = [(row["fold"], row["data_id"]) for row in energies]
    if len(set(observed)) != len(observed) or set(observed) != set(expected):
        raise ValueError("External CV energy predictions differ from registered holdouts")
    components = {
        (fold, identity, atom, axis)
        for (fold, identity), count in expected.items()
        for atom in range(count)
        for axis in "xyz"
    }
    observed = [
        (row["fold"], row["data_id"], int(row["atom_index"]), row["component"]) for row in forces
    ]
    if len(set(observed)) != len(observed) or set(observed) != components:
        raise ValueError("External CV forces differ from registered holdouts")


def _verify_replay_results(report, marker, models):
    replay = report.get("replay")
    if not replay:
        return None
    receipt = marker.get("replay") or {}
    # Older frozen submissions did not issue this digest. Never downgrade a new submission.
    if "replay_input_sha256" in report:
        from phase_agent.science.training.prepare_pt_replay import replay_input_sha256

        if receipt.get("input_sha256") != replay_input_sha256(report):
            raise ValueError("PT 采样回执与训练方案不符")
    training = report["config"]["training"]
    size = receipt.get("pt_frames")
    if (
        type(size) is not int
        or not 0 < size <= replay["pt_target"]
        or receipt.get("ft_sha256") != replay["ft_sha256"]
        or receipt.get("method") != replay["method"]
        or receipt.get("foundation_head") != training["foundation_head"]
        or receipt.get("foundation_sha256")
        != replay.get("foundation_sha256", receipt.get("foundation_sha256"))
        or not PurePosixPath(receipt.get("path") or "").is_absolute()
        or ".." in PurePosixPath(receipt["path"]).parts
        or type(receipt.get("valid_frames")) is not int
        or receipt["valid_frames"] < 1
        or type(receipt.get("reused_labels")) is not int
        or not 0 <= receipt["reused_labels"] <= size
    ):
        raise ValueError("PT 采样回执与训练方案不符")
    for key in ("sha256", "valid_sha256", "foundation_sha256"):
        digest = receipt.get(key, "")
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("PT 回执缺少有效校验和")
    if any(
        row.get("mace_head") != "target_head"
        or row.get("mace_default_dtype") != training["default_dtype"]
        for row in models
    ):
        raise ValueError("多头模型推理头或精度不匹配")
    if len({row.get("sha256") for row in models}) != len(models):
        raise ValueError("多头委员会模型存在重复校验和")
    return receipt


def _legacy_fold_metrics(job, marker, metrics, energies, forces):
    totals = [row for row in metrics if row.get("fold") == "all_out_of_fold"]
    if (
        len(totals) != 1
        or int(totals[0]["structures"]) != len(energies)
        or int(totals[0]["force_components"]) != len(forces)
    ):
        raise ValueError("K折总计与逐点数据数量不一致")
    if marker.get("out_of_fold_structures") != len(energies):
        raise ValueError("完成标记与能量数据数量不一致")
    folds = {row.get("fold") for row in energies}
    if (
        None in folds
        or len(folds) != marker.get("folds")
        or {r.get("fold") for r in forces} != folds
    ):
        raise ValueError("K折划分与完成标记不一致")
    expected_folds = {
        r["model_id"] for r in job.get("report", {}).get("main_model", {}).get("fold_jobs", [])
    }
    if expected_folds and folds != expected_folds:
        raise ValueError("K折成员与已登记训练方案不匹配")
    fold_rows = [
        row
        for row in metrics
        if row.get("fold") not in {"all_out_of_fold", "current_round_out_of_fold"}
    ]
    if len(fold_rows) != len(folds) or {r.get("fold") for r in fold_rows} != folds:
        raise ValueError("K折指标缺少逐折记录或包含重复记录")
    return totals[0]


def _test_metrics(report, marker, models, metrics, energies, forces):
    main = report["main_model"]
    name = main["final_model"]
    ids = report["dataset_scope"]["test_ids"]
    atoms = main["test_atoms"]
    if (
        marker.get("evaluation_type") != "grouped_holdout"
        or marker.get("test_sha256") != main["split_sha256"]["test"]
        or marker.get("tested_model") != name
        or not any(m.get("model_id") == name and m["is_main_model"] for m in models)
        or len(metrics) != 1
        or metrics[0].get("evaluation_type") != "grouped_holdout"
        or marker.get("test_structures") != len(energies)
        or len(energies) != len(ids)
        or len(atoms) != len(ids)
        or int(metrics[0]["structures"]) != len(energies)
        or int(metrics[0]["force_components"]) != len(forces)
        or len(forces) != 3 * sum(atoms)
        or any(
            row.get("split") != "test" or row.get("model_id") != name
            for rows in (metrics, energies, forces)
            for row in rows
        )
    ):
        raise ValueError("测试集、主模型或回传数量与训练计划不一致")
    if any(
        int(row["structure_index"]) != i or row["data_id"] != (ids[i] or "")
        for i, row in enumerate(energies)
    ):
        raise ValueError("测试集结构身份不匹配")
    expected = ((i, j, axis) for i, size in enumerate(atoms) for j in range(size) for axis in "xyz")
    for row, (i, j, axis) in zip(forces, expected):
        if (
            int(row["structure_index"]),
            int(row["atom_index"]),
            row["component"],
            row["data_id"],
        ) != (i, j, axis, ids[i] or ""):
            raise ValueError("测试集受力分量身份不匹配")
    from phase_agent.tools.remote.collect_training_results import summary

    verified = summary(energies, forces, {"split": "test", "model_id": name})
    if any(
        not math.isclose(float(metrics[0][key]), value, rel_tol=1e-8, abs_tol=1e-8)
        for key, value in verified.items()
        if isinstance(value, float)
    ):
        raise ValueError("测试误差汇总与逐点预测不一致")
    return metrics[0]


def inspect_training_results(job):
    """Read-only inspection, including legacy manifests with unresolved paths."""
    root = Path(job["directory"]) / "results"
    from phase_agent.tools.remote.submission_storage import restore_storage_directory

    restore_storage_directory(root, "results")
    files = training_result_files(job)
    if not root.is_dir() or not any((root / name).exists() for name in files):
        return None
    try:
        report = job.get("report") or {}
        metric_file = files[2]
        holdout = metric_file == "test_metrics.csv"
        paths = {name: root / name for name in files}
        selected = job.get("model_manifest_file") or (job.get("training_handoff") or {}).get(
            "manifest_result"
        )
        if selected:
            candidate = Path(selected).resolve()
            if (
                candidate.parent != root.resolve()
                or not candidate.name.startswith("models-")
                or candidate.suffix != ".json"
            ):
                raise ValueError("Invalid registered model manifest path")
            if candidate.is_file():
                paths["models.json"] = candidate
        if paths[FILES[0]].is_file():
            marker = json.loads(paths[FILES[0]].read_text(encoding="utf-8-sig"))
            if marker.get("status") == "failed" and marker.get("failed_training_tasks"):
                names = [str(row.get("model_id")) for row in marker["failed_training_tasks"]]
                raise ValueError(
                    "训练失败或未完成：" + "、".join(names) + "；已保留其他成员产出，未自动重训"
                )
        missing = [name for name, path in paths.items() if not path.is_file()]
        if missing:
            raise ValueError("缺少 " + "、".join(missing))
        marker = json.loads((root / FILES[0]).read_text(encoding="utf-8-sig"))
        models = json.loads(paths[FILES[1]].read_text(encoding="utf-8-sig"))
        version = job["original_model_version"]
        if marker.get("status") != "completed" or marker.get("original_model_version") != version:
            raise ValueError("完成标记状态或原模型版本不匹配")
        if not isinstance(models, list) or not models:
            raise ValueError("模型清单为空或格式错误")
        ids = [row.get("model_id") for row in models]
        expected = {row["model_id"] for row in job.get("report", {}).get("committees", [])}
        if len(set(ids)) != len(ids) or not all(ids) or (expected and set(ids) != expected):
            raise ValueError("模型成员与已登记训练方案不匹配")
        if sum(row.get("is_main_model") is True for row in models) != 1:
            raise ValueError("主模型必须唯一")
        if marker.get("committee_count") != sum(
            row.get("is_committee_member") is True for row in models
        ):
            raise ValueError("committee 数量不匹配")
        blocked = []
        for row in models:
            if row.get("source_model_version") != version:
                raise ValueError("模型清单原模型版本不匹配")
            if row.get("training_round") != Path(job["directory"]).name:
                raise ValueError("模型清单训练轮次不匹配")
            remote = row.get("remote_model_path") or row.get("model_path") or ""
            if not PurePosixPath(remote).is_absolute() or ".." in PurePosixPath(remote).parts:
                blocked.append(f"{row['model_id']} 缺少超算绝对模型路径")
            digest = row.get("sha256", "")
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest.lower()):
                blocked.append(f"{row['model_id']} 缺少有效模型SHA256")
        metric_columns = (
            "energy_MAE_meV_per_atom",
            "energy_RMSE_meV_per_atom",
            "force_MAE_meV_per_A",
            "force_RMSE_meV_per_A",
        )
        metrics = _csv(paths[metric_file], metric_columns)
        energies = _csv(root / "energy_comparison.csv", ("E_DFT_eV_per_atom", "E_MLIP_eV_per_atom"))
        forces = _csv(root / "force_comparison.csv", ("F_DFT_eV_per_A", "F_MLIP_eV_per_A"))
        if holdout:
            total = _test_metrics(report, marker, models, metrics, energies, forces)
        else:
            total = _legacy_fold_metrics(job, marker, metrics, energies, forces)
        _verify_external_results(report, models, energies, forces)
        replay = _verify_replay_results(job.get("report", {}), marker, models)
        fingerprint = hashlib.sha256()
        for name in paths:
            fingerprint.update(name.encode())
            with paths[name].open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    fingerprint.update(chunk)
        return {
            "status": "metadata_required" if blocked else "validation_required",
            "directory": str(root),
            "fingerprint": fingerprint.hexdigest(),
            "models": models,
            **({"evaluation_role": "historical_monitoring_only"}
               if (report.get("history_dft_scope") or {}).get("monitoring_only") else {}),
            **({"replay": replay} if replay else {}),
            ("test_metrics" if holdout else "kfold_metrics"): total,
            "issues": blocked,
            "activated": False,
        }
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        return {"status": "invalid_results", "directory": str(root), "issues": [str(error)]}


def training_result_message(result):
    if result["status"] == "invalid_results":
        return "训练结果待修正：" + "；".join(result["issues"]) + "。未重新训练或激活。"
    holdout = "test_metrics" in result
    text = "训练结果已回传，逐点 CSV 已核对，模型尚未激活。"
    metric = result.get("test_metrics") or result["kfold_metrics"]
    scope = ("历史监测集" if result.get("evaluation_role") == "historical_monitoring_only"
             else "主模型测试集" if holdout else "K折汇总")
    text += (
        f"\n{scope}能量 MAE/RMSE {float(metric['energy_MAE_meV_per_atom']):.1f}/"
        f"{float(metric['energy_RMSE_meV_per_atom']):.1f} meV/atom；受力 "
        f"{float(metric['force_MAE_meV_per_A']):.1f}/{float(metric['force_RMSE_meV_per_A']):.1f} meV/Å。"
    )
    if result["issues"]:
        return (
            text
            + "\n模型清单需补齐超算绝对路径及SHA256；说“继续”生成模型清单核对批次，上传对应_input文件夹并执行 sbatch submit_all.sh；回传对应_output文件夹即可，无需重训或下载模型。"
        )
    if holdout:
        if result.get("evaluation_role") == "historical_monitoring_only":
            return text + "\n该监测集不作为最终独立测试或相图收敛证据。"
        return text + "\n测试误差只适用于本轮留出集。模型切换遵循已确认的验收和审批策略。"
    return (
        text
        + "\n说“继续”检查独立验证数据与标准并准备计算节点验证作业；验证通过后单独审批激活，不自动激活或重训。K折结果不等于全数据主模型的独立测试。"
    )


def receive_training_results(job):
    """Use the files on disk for both observation and a resumed handoff."""
    result = inspect_training_results(job)
    if result is not None:
        job["returned_results"] = result
        if result["status"] != "invalid_results":
            job["status"] = "results_received"
        elif job.get("status") == "results_received":
            job["status"] = "results_invalid"
    return result


def recover_remote_training(state, *, _owned=False):
    current = state if _owned else deepcopy(state)
    reports = []
    for job in (current.get("remote_finetune_jobs") or {}).values():
        if job.get("status") in INACTIVE or job.get("activated"):
            continue
        from phase_agent.tools.remote.transfer_bundle import (
            import_registered_bundles,
            registered_return_locations,
        )

        errors = import_registered_bundles(
            [Path(job["directory"]), Path(job["directory"]) / "results"],
            locations={
                source: target
                for source, target in registered_return_locations(current).items()
                if Path(target["directory"]) == Path(job["directory"])
                or Path(target["directory"]).is_relative_to(Path(job["directory"]))
            },
        )
        if errors:
            reports.append(
                {
                    "status": "invalid_results",
                    "directory": job["directory"],
                    "transfer_errors": errors,
                    "issues": [row["reason"] for row in errors],
                }
            )
            continue
        result = receive_training_results(job)
        if result is not None:
            reports.append(result)
    return current, reports
