"""Prepare portable MACE inputs after approval; never train on the local host."""

from copy import deepcopy
from pathlib import Path
import hashlib
import json
import re
import yaml

from phase_agent.science.training.prepare_mace_finetune import prepare_mace_finetune
from phase_agent.science.training.multihead_replay import (
    configure_replay,
    monitoring_head,
    replay_parents,
    replay_policy,
)
from phase_agent.tools.remote.write_training_submission import training_environment
from phase_agent.runtime.turn_process import timed_call


def _awaiting_training(current, handoff, report):
    sizes = report.get("split_counts") or {}
    summary = ""
    if (report.get("main_model") or {}).get("evaluation_type") == "grouped_holdout":
        summary = f"项目 DFT 按来源分组抽样，训练 {sizes['train']}、验证 {sizes['valid']}、测试 {sizes['test']} 帧。"
        replay = report.get("replay")
        if replay:
            method = {"direct": "DIRECT", "kmeans_pp_fps": "KMeans++ FPS"}[replay["method"]]
            summary += (f"多头微调使用 {method}，PT 目标 {replay['pt_target']} 帧，"
                        f"每帧 FT 权重 {replay['ft_weight']:g}、PT 权重 {replay['pt_weight']:g}。")
        else:
            summary += "按已配置的单头方案训练。"
        history = report.get("history_dft_scope")
        if history:
            summary += f"包含 {len(history['training_ids'])} 条历史 DFT 训练帧。"
            if history["monitoring_only"]:
                summary += "本轮测试用于训练监测，历史最终测试集仍保留。"
    destination = handoff.get("return_directory") or handoff["results_directory"]
    diagnostic = current.get("history_dft_diagnostic")
    if diagnostic:
        summary += f"历史 DFT 本轮未使用：{diagnostic}。"
    return {
        "status": "awaiting_remote_training",
        "handoffs": [deepcopy(handoff)],
        "submitted": False,
        "state": current,
        "reason": (
            f"{summary}上传文件夹为 {handoff['folder']}。上传后执行 sbatch submit_all.sh 一次。"
            f"完成后把对应批次 _output 文件夹传回 {destination}，再说“继续”。无需手动解压。"
        ),
    }


def prepare_remote_finetune(
    state,
    config,
    *,
    replacement_directory=None,
    training_action=None,
    transition_policy=None,
    transition_approval_reason=None,
):
    current = timed_call("finetune_state_copy", deepcopy, state, category="training_inputs")
    from phase_agent.tools.workflows.manual_training_coexistence import blocking_tasks

    if blocking_tasks(current, training_action):
        return {
            "status": "tasks_awaiting_results",
            "state": current,
            "reason": "model_training_waits_for_inflight_tasks",
        }
    settings = deepcopy(config.get("mlip_finetune") or {})
    from phase_agent.policies.training_transition import (
        resolve_training_transition,
        same_training_transition,
    )

    transition = resolve_training_transition(
        config,
        requested=transition_policy,
        approval_reason=transition_approval_reason,
    )
    from phase_agent.configuration.defaults.default_mace_committee_config import (
        default_mace_committee_config,
    )

    defaults = default_mace_committee_config()
    training = settings.get("training") or {}
    if training.get("multiheads_finetuning", True):
        settings["training"] = {**defaults["training"], **training}
    if not settings.get("committee"):
        settings["committee"] = defaults["committee"]
    root = config.get("upload_batches_directory")
    base = current.get("active_model") or config.get("mlip") or {}
    from phase_agent.analysis.convergence.training_provenance import model_with_training_provenance

    base = model_with_training_provenance(current, base)
    # The active model identifies the search epoch; every training run starts
    # from the original foundation model recorded in the confirmed config.
    initial_mlip = (current.get("confirmed_config") or {}).get("mlip") or {}
    foundation_path = (settings.get("training") or {}).get("foundation_model")
    model_path = initial_mlip.get("model_path") or foundation_path
    if not model_path and not current.get("active_model"):
        model_path = (config.get("mlip") or {}).get("model_path")
    if not root or not model_path or not settings.get("committee"):
        return {
            "status": "not_configured",
            "state": current,
            "reason": "微调需配置上传目录、原轮次远端模型路径和训练成员；未训练。",
        }
    try:
        environment, environment_source = training_environment(config)
    except ValueError as error:
        return {"status": "not_configured", "state": current, "reason": str(error)}
    from phase_agent.science.training.cumulative_training_records import (
        cumulative_training_records, reserved_holdouts,
    )
    from phase_agent.science.training.prepare_pt_replay import split_geometry_id

    holdout_policy = current.get("training_preflight_policy")
    holdout_records, holdout_plan = [], None
    if holdout_policy:
        from phase_agent.science.training.training_preflight_selection import (
            selected_records, split_independent_holdout,
        )

        records = selected_records(current, holdout_policy)
        records, holdout_records, holdout_plan = split_independent_holdout(
            records, base, settings, holdout_policy
        )
        from phase_agent.science.training.training_preflight_selection import (
            group_equivalent_training_records,
        )

        records, grouping = group_equivalent_training_records(records, settings)
        settings["group_keys"] = ["independent_group_id"]
        holdout_plan["grouping"] = grouping
    else:
        records = timed_call(
            "finetune_dataset", cumulative_training_records, current, category="training_inputs"
        )
    reserved_ids, reserved_geometry = reserved_holdouts(current)
    from phase_agent.science.training.prepare_main_model import (
        InsufficientTrainingGroups, split_for_training,
    )

    settings.pop("cross_validation", None)
    settings.setdefault("split", {"train": 0.8, "valid": 0.1, "test": 0.1})
    history_batch = (training_action or {}).get("parameters", {}).get("history_dft_batch")
    history_pool = None
    options = config.get("history_dft") or {}
    scope = (training_action or {}).get("_history_dft_scope")
    if scope is not None:
        if (not isinstance(scope, dict) or scope.get("status") not in {"planned", "empty", "unavailable"}
            or scope.get("config_version") != current.get("confirmed_config_version")
            or scope.get("model_version") != current.get("active_model_version")
            or (scope.get("status") == "planned") != (history_batch is not None)):
            return {"status": "not_configured", "state": current,
                    "reason": "历史 DFT 训练方案或模型身份已变化，请重新生成提案。"}
        if scope.get("status") == "unavailable":
            current["history_dft_diagnostic"] = scope.get("reason") or "历史数据不可用"
    elif options.get("enabled") is True:
        if history_batch is not None:
            return {"status": "not_configured", "state": current,
                    "reason": "历史 DFT 批次未绑定审批前提案，请重新生成方案。"}
        current["history_dft_diagnostic"] = "本次旧方案没有冻结历史数据，沿用原训练数据"
    if history_batch is not None:
        try:
            from phase_agent.science.history_dft.planning import plan_training_batch

            planned, history_pool = plan_training_batch(options, current)
            if planned != history_batch:
                raise ValueError("history_approved_batch_changed")
            current.pop("history_dft_diagnostic", None)
        except (OSError, ValueError, KeyError, TypeError, ImportError, RuntimeError) as error:
            return {"status": "not_configured", "state": current,
                    "reason": f"历史 DFT 批次无法核验：{error}。未生成训练输入。"}
    if options.get("enabled") is True:
        if history_batch is None and current.get("history_dft_replacements"):
            return {"status": "not_configured", "state": current,
                    "reason": "已批准的历史训练样本未包含在方案中，请重新生成提案。"}
        if training_action is not None:
            from phase_agent.policies.workflow_policy import new_dft_ids, settings as policy_settings

            minimum = policy_settings(config)["finetune_min_new_dft"]
            from phase_agent.science.history_dft.completion import completed_batch

            try:
                previous = (completed_batch(current, pool_version=history_batch["pool_version"],
                                            feature_version=history_batch["feature_version"])
                            if history_batch and history_pool else None)
            except (OSError, ValueError, KeyError, TypeError) as error:
                return {"status": "not_configured", "state": current,
                        "reason": f"历史训练回执校验失败：{error}。"}
            if (history_batch is None or history_batch == previous) and len(new_dft_ids(current, config)) < minimum:
                diagnostic = current.get("history_dft_diagnostic") or "历史训练侧无可选新样本"
                return {"status": "insufficient_new_data", "state": current,
                        "reason": f"{diagnostic}，且新增 DFT 未达到训练门槛。"}
    if history_batch is not None:
        if options.get("enabled") is not True:
            return {"status": "not_configured", "state": current,
                    "reason": "历史 DFT 未启用，未生成训练输入。"}
        try:
            from phase_agent.science.history_dft.pool import build_pool

            if history_pool is None:
                manifest = Path(options["manifest"])
                archive = json.loads(manifest.read_text(encoding="utf-8-sig"))
                history_pool = build_pool(archive["records"], system_id=options["system_id"],
                                          protocol_id=options["protocol_id"],
                                          seed=options.get("seed", 2026))
        except (OSError, ValueError, KeyError, TypeError) as error:
            return {"status": "not_configured", "state": current,
                    "reason": f"历史 DFT 清单校验失败：{error}。未生成训练输入。"}
    try:
        index = settings.get("main_model_index", 0)
        if type(index) is not int or not 0 <= index < len(settings["committee"]):
            raise ValueError("main_model_index 超出 committee 范围")
        if history_pool is not None and not records and not holdout_records:
            from phase_agent.science.history_dft.offline import history_only_partition

            partition = history_only_partition(history_pool, history_batch, settings)
        else:
            try:
                partition = timed_call(
                    "finetune_group_validation",
                    split_for_training,
                    records,
                    settings,
                    test_records=holdout_records,
                    protected_tasks={row["task_id"] for row in (holdout_policy or {}).get("include_extrapolated_dft", [])},
                    category="training_inputs",
                )
            except InsufficientTrainingGroups:
                if history_pool is None or holdout_records or holdout_policy:
                    raise
                from phase_agent.science.history_dft.offline import history_only_partition

                partition = history_only_partition(
                    history_pool, history_batch, settings, project_records=records
                )
            else:
                if history_pool is not None:
                    from phase_agent.science.history_dft.offline import add_to_training_partition

                    partition = add_to_training_partition(history_pool, history_batch, partition, settings)
        splits, _ = partition
        if any(
            row.get("data_id") in reserved_ids or (reserved_geometry and split_geometry_id(atoms) in reserved_geometry)
            for name in ("train", "valid") for _, atoms, row in splits[name]
        ):
            raise ValueError("训练或验证数据与既有独立留出集重合")
        external = {r["data_id"] for r in records if r.get("dft_data_role") == "external_ft_train"}
        if external - {row.get("data_id") for _, _, row in splits["train"]}:
            raise ValueError("已验收的外部 FT 标签未全部进入训练集，请核对能量、力和应力标签")
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        return {
            "status": "insufficient_new_data",
            "state": current,
            "reason": f"无法划分训练、验证和测试集。{error}。未生成输入或训练。"
                      + (f"历史 DFT 未使用：{current['history_dft_diagnostic']}。"
                         if current.get("history_dft_diagnostic") else ""),
        }
    try:
        replay = replay_policy(current, len(splits["train"]), settings)
    except ValueError as error:
        return {"status": "not_configured", "state": current, "reason": str(error)}
    digest_payload = ["training-split-v1", records, settings, base, model_path, environment]
    if history_batch is not None:
        digest_payload.extend(["history-training-v1", history_batch,
                               [row for _, _, row in splits["train"] if row.get("history_pool_version")]])
    if replay:
        foundation = initial_mlip if initial_mlip.get("model_path") else config.get("mlip") or {}
        if foundation.get("model_path") != model_path:
            foundation = {}
        configure_replay(settings, replay, foundation)
        from phase_agent.science.history_dft.features import fixed_sampling_spec

        if fixed := fixed_sampling_spec(config):
            replay["fixed_features"] = fixed
        for rows in splits.values():
            for _, atoms, _ in rows:
                atoms.info.update(head="target_head", config_weight=replay["ft_weight"])
        parents = replay_parents(current) if not holdout_plan else {}
        if history_pool is not None:
            reserved_geometry.update(row["geometry_id"] for row in history_pool["test"])
        if reserved_geometry or history_pool is not None:
            replay["history_test_geometry_ids"] = sorted(reserved_geometry)
        replay["parent_sha256"] = sorted(parents)
        # A completed job becomes its own most recent replay on a retry. Key
        # the request on its inputs, keeping history-derived choices frozen
        # in the original report and the checksummed submission.
        digest_payload.extend([
            "multihead-replay-v1",
            {k: v for k, v in replay.items() if k not in {"method", "previous"}},
        ])
    if holdout_plan is not None:
        digest_payload.extend(["independent-holdout-v1", holdout_policy, holdout_plan, holdout_records])
    if transition is not None:
        digest_payload.extend(["post-training-transition-v1", transition])
    digest = hashlib.sha256(
        json.dumps(digest_payload, sort_keys=True, default=str).encode()
    ).hexdigest()[:16]
    version = (
        base.get("version")
        or base.get("name")
        or current.get("active_model_version")
        or "unknown-model"
    )
    # The digest names one immutable approved dataset/settings combination.
    existing = (current.get("remote_finetune_jobs") or {}).get(digest)
    if existing and not same_training_transition(
        existing.get("post_training_transition"), transition
    ):
        return {
            "status": "confirmation_required",
            "state": current,
            "reason": "已有训练交接的模型切换策略不同；未修改不可变训练记录。",
        }
    from phase_agent.tools.remote.model_upload_directory import model_upload_directory

    epoch_root = model_upload_directory(root, current, version)
    prior = [
        job
        for job in (current.get("remote_finetune_jobs") or {}).values()
        if job.get("original_model_version") == version
        and job.get("status") not in {"superseded", "cancelled", "abandoned"}
    ]
    if existing and Path(existing["directory"]).is_dir():
        if existing.get("status") == "results_received":
            from phase_agent.tools.local.recover_remote_training import (
                training_result_message,
            )

            return {
                "status": "training_results_received",
                "state": current,
                "reason": training_result_message(existing["returned_results"]),
            }
        submission = Path(existing["directory"]) / "inputs"
        if not submission.is_dir():
            submission = Path(existing["directory"])
        from phase_agent.tools.remote.submission_storage import restore_storage_directory
        from phase_agent.tools.remote.write_training_submission import prepare_training_handoff

        restore_storage_directory(Path(existing["directory"]) / "inputs", "inputs")
        handoff = existing.get("handoff")
        if not handoff or not Path(handoff["upload_archive"]).is_file():
            handoff = prepare_training_handoff(Path(existing["directory"]), submission)
            existing["handoff"] = handoff
        return _awaiting_training(current, handoff, existing["report"])
    for job_key, job in (current.get("remote_finetune_jobs") or {}).items():
        if job not in prior:
            continue
        if not Path(job["directory"]).is_dir():
            return {
                "status": "confirmation_required",
                "state": current,
                "reason": f"训练记录与文件不一致：{job['directory']} 不存在。需先确认恢复或废弃旧方案；未递增编号、未生成。",
            }
        if job is not existing and job.get("status") in {
            "inputs_prepared",
            "awaiting_remote_training",
        }:
            current["finetune_input_conflict"] = {
                "job_key": job_key,
                "directory": job["directory"],
                "model_version": version,
            }
            return {
                "status": "confirmation_required",
                "state": current,
                "reason": f"已有未完成训练输入：{job['directory']}；参数或数据已改变，请先确认是否废弃并重新生成原轮输入。未追加训练轮次、未覆盖。",
            }
    indices = []
    for job in prior:
        match = re.fullmatch(r"MLIP-finetune-round-(\d+)", Path(job["directory"]).name)
        if not match:
            return {
                "status": "confirmation_required",
                "state": current,
                "reason": "训练记录仍使用旧目录名称，需先核对轮次；未生成。",
            }
        indices.append(int(match[1]))
    directory = (
        Path(existing["directory"])
        if existing
        else epoch_root / f"MLIP-finetune-round-{max(indices, default=0) + 1:04d}"
    )
    if replacement_directory is not None:
        replacement = Path(replacement_directory).resolve()
        abandoned = [
            job
            for job in (current.get("remote_finetune_jobs") or {}).values()
            if job.get("status") == "abandoned"
            and job.get("original_model_version") == version
            and Path(job["directory"]).resolve() == replacement
        ]
        if (
            not abandoned
            or replacement.parent != epoch_root.resolve()
            or not re.fullmatch(r"MLIP-finetune-round-\d+", replacement.name)
        ):
            raise ValueError("未经确认的微调替换目录")
        directory = replacement
    if directory.exists():
        return {
            "status": "not_configured",
            "state": current,
            "reason": f"训练目录已存在但未登记：{directory}；需先确认是否重新生成，未覆盖。",
        }
    settings.setdefault("training", {})["foundation_model"] = model_path
    settings["training"].setdefault("amsgrad", True)
    settings["training"].setdefault("scaling", "rms_forces_scaling")
    if not replay and base.get("mace_head"):
        settings["training"]["foundation_head"] = base["mace_head"]
    settings["training"].pop("minimum_new_dft_records", None)
    # All members share the same grouped split, differing only by their training settings.
    for member in settings["committee"]:
        member.pop("bootstrap_seed", None)
    inputs = directory / "inputs"
    report = timed_call(
        "finetune_committee_files",
        prepare_mace_finetune,
        records,
        inputs,
        config=settings,
        partition=partition,
        category="training_inputs",
    )
    if replay:
        from ase.io import write

        shared = inputs / "_shared_data"
        replay["ft_sha256"] = hashlib.sha256((shared / "train.xyz").read_bytes()).hexdigest()
        if parents:
            path = shared / "parents.xyz"
            write(path, [parents[key] for key in replay["parent_sha256"]], format="extxyz")
            replay["parents_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        report["replay"] = replay
    if holdout_plan is not None:
        report["independent_holdout"] = {
            **holdout_plan, "status": "reserved_for_main_model_test",
            "geometry_ids": sorted({split_geometry_id(atoms) for _, atoms, _ in splits["test"]}),
            "count": len(holdout_records), "relative_path": "_shared_data/test.xyz",
            "policy": deepcopy(holdout_policy),
        }
    from phase_agent.analysis.convergence.independent_evidence import training_snapshot

    training_records = [row for _, _, row in splits["train"]]
    report["training_snapshot"] = training_snapshot(training_records, initial_mlip)
    report["dataset_scope"] = {
        "cumulative_records": report["accepted"],
        "current_round_records": sum(r["is_current_round"] for r in training_records),
        "data_ids": [r.get("data_id") for r in training_records],
        "validation_ids": [r.get("data_id") for _, _, r in splits["valid"]],
        "test_ids": [r.get("data_id") for _, _, r in splits["test"]],
    }
    if history_batch is not None:
        report["history_dft_batch"] = deepcopy(history_batch)
        report["history_dft_scope"] = {
            "pool_version": history_pool["fingerprint"],
            "training_ids": list(history_batch["cumulative_ids"]),
            "monitoring_only": any(
                row.get("dft_data_role") == "historical_monitor" for _, _, row in splits["test"]
            ),
            "final_test_reserved": [row["id"] for row in history_pool["test"]],
        }
    report["remote_environment"] = {"name": environment, "source": environment_source}
    report["original_model_version"] = version
    report["post_training_transition"] = deepcopy(transition)
    from phase_agent.evidence.model_epoch import model_epoch

    report["epoch"] = model_epoch(current, version)
    report["training_round"] = directory.name
    for member in report["committees"]:
        parameters = member["parameters"]
        for split in ("train", "valid"):
            parameters[f"{split}_file"] = f"../_shared_data/{split}.xyz"
        parameters.pop("test_file", None)
        parameters["valid_fraction"] = 0.0
        parameters.setdefault("patience", 20)
        if replay:
            monitoring_head(parameters)
        Path(member["config_path"]).write_text(
            yaml.safe_dump(parameters, sort_keys=False), encoding="utf-8"
        )
    models = [row["model_id"] for row in report["committees"]]
    report["main_model"] = {
        "evaluation_type": "grouped_holdout",
        "final_model": models[index],
        "test_atoms": [len(atoms) for _, atoms, _ in splits["test"]],
        "split_sha256": {
            split: hashlib.sha256((inputs / "_shared_data" / f"{split}.xyz").read_bytes()).hexdigest()
            for split in splits
        },
    }
    if replay:
        from phase_agent.science.training.prepare_pt_replay import replay_input_sha256

        replay["config_sha256"] = {
            name: hashlib.sha256((inputs / name / "mace_train.yaml").read_bytes()).hexdigest()
            for name in models
        }
        report["replay_input_sha256"] = replay_input_sha256(report)
    report["execution"] = {
        "mode": "slurm_array",
        "training_models": models,
        "gpus_per_job": 1,
        "max_parallel_training_jobs": min(4, len(models)),
        "collection_dependency": "afterany",
        "collection_gpu_jobs": 1,
    }
    scripts = ["collect_training_results.py", "transfer_bundle.py", "run_training_task.py"]
    if replay:
        source = Path(__file__).parents[1] / "remote/train_external_cv_fold.py"
        (inputs / "train_multihead.py").write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
        source = Path(__file__).parents[2] / "science/training/prepare_pt_replay.py"
        (inputs / source.name).write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    for name in scripts:
        source = Path(__file__).parents[1] / "remote" / name
        (inputs / name).write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    (inputs / "training_plan.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    # The portable training plan is the authoritative report; the lower-level
    # preparation report is superseded before this directory is published.
    (inputs / "finetune_report.json").unlink(missing_ok=True)
    (inputs / "run_training.sh").write_text(
        '#!/bin/bash\nset -euo pipefail\ncd "$(dirname "$0")"\n'
        ': "${SLURM_ARRAY_TASK_ID:?Submit the training array through submit_all.sh}"\n'
        "python run_training_task.py\n",
        encoding="utf-8",
        newline="\n",
    )
    from phase_agent.tools.remote.write_training_submission import (
        write_training_submission,
    )

    timed_call(
        "finetune_submission_script",
        write_training_submission,
        inputs,
        environment,
        category="training_inputs",
    )
    (directory / "results").mkdir(exist_ok=True)
    from phase_agent.tools.remote.write_training_submission import prepare_training_handoff

    handoff = timed_call(
        "finetune_delivery_bundle",
        prepare_training_handoff,
        directory,
        inputs,
        category="training_inputs",
    )
    current.setdefault("remote_finetune_jobs", {})[digest] = {
        "upload_archive": handoff["upload_archive"],
        "directory": str(directory),
        "status": "inputs_prepared",
        "original_model_version": version,
        "report": report,
        "submitted": False,
        "activated": False,
    }
    if transition is not None:
        current["remote_finetune_jobs"][digest]["post_training_transition"] = transition
    current["remote_finetune_jobs"][digest]["handoff"] = handoff
    from phase_agent.tools.remote.submission_layout import write_submission_index

    timed_call(
        "finetune_submission_index",
        write_submission_index,
        root,
        current,
        category="training_inputs",
    )
    return _awaiting_training(current, handoff, report)
