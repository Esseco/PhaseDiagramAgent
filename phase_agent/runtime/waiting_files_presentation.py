"""Read-only, actionable file handoffs for waiting calculations."""

from pathlib import Path

from phase_agent.tools.state.task_waiting import awaiting_task_result
from phase_agent.runtime.response_preferences import detailed_response
from phase_agent.tools.relax_mc_batch.handoff import input_directory, output_directory


def waiting_file_lines(state):
    from phase_agent.runtime.local_return_status import pending_dft_return_facts

    arrived = pending_dft_return_facts(state)
    covered = {task_id for row in arrived for task_id in row["task_ids"]}
    recovery_lines = []
    if arrived:
        recovery_lines = ["本地回传包已到，待本地校验与分析；任务尚未登记不代表超算仍在计算。"]
        recovery_lines.extend("待校验回传目录：`" + row["directory"] + "`。" for row in arrived)
        recovery_lines.append(
            "下一步：已有结果等待你的回收批准；回复“回收”或“同意回收”执行本地校验与入账，无需重新上传输入或提交计算。"
        )
    from phase_agent.analysis.feedback.review_recovery import externally_finished

    for ids in externally_finished(state).values():
        covered.update(ids)
        recovery_lines.append(f"已有 {len(ids)} 项外部计算回执，等待科学验收，不要重投。")
    from phase_agent.tools.remote.legacy_recovery import recovery_handoffs

    pending = {
        t.get("task_id") for t in state.get("tasks", []) if awaiting_task_result(t)
    } - covered
    if pending:
        for handoff in recovery_handoffs(state):
            members = pending.intersection(handoff["task_ids"]) - covered
            if not members:
                continue
            covered.update(members)
            recovery_lines.extend(
                [
                    "仅回收旧任务：上传整个文件夹 `"
                    + handoff["folder"]
                    + "`（提交路径），放在超算原批次文件夹旁。",
                    "执行 `sbatch submit_all.sh`，只运行 CPU 回收打包，不提交 DFT/MLIP 子任务；缺结果也不会补交或重算。",
                    "回收路径：配对 `_output` 文件夹 `"
                    + handoff["return_directory"]
                    + "`，再说“已回传”；原选点、任务与审批不变。",
                ]
            )
    if covered:
        other = {
            **state,
            "tasks": [t for t in state.get("tasks", []) if t.get("task_id") not in covered],
        }
        return recovery_lines + _ordinary_waiting_file_lines(other)
    return _ordinary_waiting_file_lines(state)


def _ordinary_waiting_file_lines(state):
    from phase_agent.evidence.dft_round_status import is_dft_batch

    tasks = [t for t in state.get("tasks", []) if awaiting_task_result(t)]
    if any(t.get("status") == "submission_unknown" for t in tasks):
        return ["存在未核实的提交回执。请先核对原作业和回传目录，勿重复提交。"]
    pending = {t["task_id"]: t for t in tasks if t.get("task_id")}
    batches = state.get("slurm_batches", [])
    legacy = set()
    for batch in batches:
        handoff = batch.get("handoff") or {}
        members = [pending[k] for k in batch.get("task_ids", []) if k in pending]
        if (members and handoff.get("folder") and not handoff.get("requires_dft_confirmation")
                and is_dft_batch(batch, members)):
            legacy.add(handoff["folder"])
    if legacy:
        covered, lines = set(), []
        for batch in batches:
            handoff = batch.get("handoff") or {}
            folder = handoff.get("folder")
            if folder in legacy:
                covered.update(batch.get("task_ids", []))
                lines.extend([f"旧 DFT 包原提交路径：`{folder}`（仅核对，禁止直接提交）。",
                              "先核对远端作业与回执，已提交只回收，确认未提交后重新打包并征得用户同意。",
                              "原回收目录：" + str(handoff.get("return_directory") or "未登记")])
        other = {**state, "tasks": [t for t in state["tasks"] if t.get("task_id") not in covered]}
        return list(dict.fromkeys(lines)) + _ordinary_waiting_file_lines(other)
    owned = [t for t in tasks if t.get("relax_mc_bundle_id")]
    if owned:
        lines = []
        for bid in dict.fromkeys(row["relax_mc_bundle_id"] for row in owned):
            batch = (state.get("relax_mc_batches") or {}).get(bid) or {}
            directory = batch.get("directory")
            folder = input_directory(directory) if directory else None
            destination = output_directory(directory) if directory else None
            verification = batch.get("verification") or {}
            if verification.get("status") == "failed":
                lines.extend(_validation_failure_lines(verification))
                continue
            if batch.get("return_error"):
                lines.append("回传核对失败：" + str(batch["return_error"]))
                lines.append("结果包已回传但尚未登记；请保留原包，无需重新上传输入或提交计算。")
                if destination:
                    lines.append(
                        "待核对结果目录：`"
                        + str(destination)
                        + "`。修复接收问题后，再说“已回传”重试回收。"
                    )
                continue
            summary = batch.get("result_summary") or {}
            if batch.get("import_checksum"):
                count = sum(row.get("relax_mc_bundle_id") == bid for row in owned)
                reason = str(summary.get("reason") or "")
                lines.extend(
                    [
                        f"结果：已回传部分的本地回收校验已完成；仍缺 {count} 项结果的核验凭据，尚不能确认它们是否已计算完成。",
                        (
                            "原因：旧回传记录显示 Slurm 队列查询失败；这不能证明计算失败，超算当前状态仍未核实。"
                            if "squeue" in reason
                            else f"原因：这 {count} 项缺少已核验结果，现有证据不足以判断计算成功或失败。"
                        ),
                        "回传包内的历史控制器诊断（不是本次本地回收错误，也不是当前作业状态）："
                        + (reason or "请核对原批次诊断记录"),
                        f"下一步：请回传原作业的 sacct 状态和 _output 诊断文件；Agent 据此核对这 {count} 项。不要重新上传输入或提交整批。",
                    ]
                )
                if destination:
                    lines.append("原回传目录：`" + str(destination) + "`。")
                continue
            if (
                folder is None
                or not folder.is_dir()
                or not (folder / "submit_all.sh").is_file()
                or not (folder / "inputs.zip").is_file()
                or not (folder / "run_upload.py").is_file()
                or not folder.name.endswith("_input")
                or not destination
            ):
                lines.append("输入包准备未完成，尚不能提交；需补齐上传包和回传位置。")
                continue
            lines.extend(
                [
                    "本批："
                    + str(batch.get("package_label") or folder.name)
                    + " · 模型 "
                    + str(batch.get("model_version") or "未登记"),
                    "提交路径：`" + str(folder) + "`（本地上传文件夹）",
                    "提交脚本：`"
                    + str(folder / "submit_all.sh")
                    + "`；提交命令：`sbatch submit_all.sh`。上传 run_upload.py 和 inputs.zip；Python 仅在计算节点自动解压并运行。",
                    "回收路径：将超算自动生成的同名 `_output` 文件夹整体下载至本地 `"
                    + str(destination)
                    + "`。回传后说“已回传”。",
                ]
            )
        other = {
            **state,
            "tasks": [row for row in state.get("tasks", []) if not row.get("relax_mc_bundle_id")],
        }
        return lines + _ordinary_waiting_file_lines(other)
    if not tasks:
        return []
    refresh = state.get("model_refresh") or {}
    refreshing = []
    if refresh.get("status") == "waiting_results":
        refresh_ids = set(refresh.get("task_ids") or [])
        refreshing = [row for row in tasks if row.get("task_id") in refresh_ids]
    tasks = refreshing or tasks
    ids = {row["task_id"] for row in tasks if row.get("task_id")}
    batches = [row for row in batches if ids.intersection(row.get("task_ids") or [])]
    if detailed_response():
        return _detailed_waiting_file_lines(tasks, batches, ids, bool(refreshing))
    return _brief_waiting_file_lines(tasks, batches)


def _brief_waiting_file_lines(tasks, batches):
    handoffs = [row.get("handoff") or {} for row in batches]
    failed = next(
        (
            h["verification"]
            for h in handoffs
            if (h.get("verification") or {}).get("status") == "failed"
        ),
        None,
    )
    if failed:
        return _validation_failure_lines(failed)
    folders = list(
        dict.fromkeys(
            Path(h["folder"])
            for h in handoffs
            if h.get("folder")
            and h.get("upload_archive")
            and Path(h["upload_archive"]).is_file()
            and all(
                (Path(h["folder"]) / name).is_file()
                for name in ("inputs.zip", "submit_all.sh", "dispatch_tasks.py")
            )
        )
    )
    if (
        not batches
        or not folders
        or any(
            not h.get("folder")
            or not h.get("return_directory")
            or not all(
                (Path(h["folder"]) / name).is_file()
                for name in ("inputs.zip", "submit_all.sh", "dispatch_tasks.py")
            )
            for h in handoffs
        )
    ):
        return [
            "输入包尚未准备完整，尚不能提交；需补齐 inputs.zip、submit_all.sh、dispatch_tasks.py 和回传位置。"
        ]
    # Do not broaden unrelated rounds into an arbitrary common disk directory.
    links = [str(folder) for folder in folders]
    lines = ["提交路径：" + "、".join(f"`{path}`" for path in links)]
    models = list(
        dict.fromkeys(
            row.get("model_version") for row in [*batches, *tasks] if row.get("model_version")
        )
    )
    if models:
        lines[0] += " · 模型 " + "、".join(models)
    scripts = "、".join(f"`{folder / 'submit_all.sh'}`" for folder in folders)
    if any(h.get("requires_dft_confirmation") for h in handoffs):
        lines.append(f"DFT 待确认，共 {len(tasks)} 个任务。每次提交前请先核对本批范围和预算。")
        lines.extend(dict.fromkeys(
            f"用户确认后在 {h['folder']} 执行 `{h.get('command') or 'sbatch submit_all.sh'}`。"
            for h in handoffs if h.get("folder")
        ))
    else:
        lines.append(f"提交脚本：{scripts}；在各自超算上传目录执行 `sbatch submit_all.sh`。")
    returns = list(
        dict.fromkeys(
            (row.get("handoff") or {}).get("return_directory")
            for row in batches
            if (row.get("handoff") or {}).get("return_directory")
        )
    )
    if returns:
        remote_outputs = list(
            dict.fromkeys(
                "对应批次的 `_output` 文件夹"
                if handoff.get("layout_version", 0) >= 4
                else "`return-results` 文件夹"
                if handoff.get("layout_version", 0) >= 2
                else "`results/transfer/all.results.zip`"
                for handoff in handoffs
            )
        )
        lines.append(
            "回收路径："
            + "、".join(f"`{path}`" for path in returns)
            + "；超算端结果目录："
            + "、".join(remote_outputs)
            + "。整体回传后说“已回传”，Agent 继续核对。"
        )
    else:
        lines.append(
            "下一步：上传本轮文件夹完成计算；把结果放回本轮对应 results 后说“继续”。已提交的无需重复提交。"
        )
    return lines


def _detailed_waiting_file_lines(tasks, batches, ids, refreshing):
    if not batches:
        inputs = list(dict.fromkeys(row["input_path"] for row in tasks if row.get("input_path")))
        results = list(
            dict.fromkeys(
                str(Path(row["result_path"]).parent) for row in tasks if row.get("result_path")
            )
        )
        lines = [f"任务输入文件（提交内容）：`{path}`" for path in inputs]
        lines += [f"回收路径（本地结果目录）：`{path}`" for path in results]
        if not inputs:
            lines.append("输入位置未记录；需先核对任务文件，不能直接提交。")
        if not results:
            lines.append("结果回传位置未记录；需先核对任务记录。")
        lines.append(
            "下一步：已提交的任务等待完成，将结果回传到上述对应位置后说“继续”；未提交的任务先核对提交脚本。"
        )
        return lines
    lines = [f"本次待回传 {len(tasks)} 个任务，涉及 {len(batches)} 个提交批次。"]
    if refreshing:
        predict = sum(
            len(ids.intersection(row.get("task_ids") or []))
            for row in batches
            if row.get("refresh_operation") == "predict"
        )
        relax = sum(
            len(ids.intersection(row.get("task_ids") or []))
            for row in batches
            if row.get("refresh_operation") == "relax"
        )
        if predict or relax:
            lines.append(
                f"计算内容：MLIP 单点 {predict} 个、MLIP 弛豫 {relax} 个，使用新模型更新能量和结构。"
            )
    shown_handoffs, destinations = set(), []
    for batch in batches:
        handoff = batch.get("handoff") or {}
        if (handoff.get("verification") or {}).get("status") == "failed":
            lines.extend(_validation_failure_lines(handoff["verification"]))
            continue
        if handoff.get("upload_archive") and handoff.get("submit_script"):
            key = (handoff["upload_archive"], handoff["submit_script"])
            if key not in shown_handoffs:
                shown_handoffs.add(key)
                folder = handoff.get("folder") or str(Path(key[0]).parent)
                if handoff.get("requires_dft_confirmation"):
                    lines.append("本批 DFT 每次提交前均需用户明确确认。")
                command = handoff.get("command") or f"sbatch {Path(key[1]).name}"
                lines.append(
                    f"提交路径：`{folder}`（本地上传文件夹）；提交脚本：`{key[1]}`；提交命令：`{command}`。"
                )
                lines.append(
                    "超算端结果目录：对应批次的 `_output` 文件夹；整体下载至下方回收路径，无需手动解压。"
                    if handoff.get("layout_version", 0) >= 4
                    else "超算端结果目录：`return-results`；整体下载至下方回收路径，无需手动解压。"
                    if handoff.get("layout_version", 0) >= 2
                    else "超算端结果目录：`results/transfer/all.results.zip`；下载后放入下方回收路径。"
                )
        else:
            directory = batch.get("upload_directory")
            script = batch.get("script_path")
            archive = Path(str(directory) + ".upload.zip") if directory else None
            if archive is not None and archive.is_file():
                lines.append(f"提交路径（上传包）：`{archive}`")
            elif directory:
                lines.append(f"提交路径（任务输入目录）：`{directory}`")
            else:
                lines.append("输入位置未记录；需先核对任务文件。")
            if script:
                lines.append(f"提交脚本：`{script}`；提交命令：`sbatch {Path(script).name}`。")
            else:
                lines.append("提交脚本未记录；先核对，不猜测命令。")
        destination = (
            handoff.get("return_directory")
            or handoff.get("results_directory")
            or batch.get("results_directory")
        )
        if destination and destination not in destinations:
            destinations.append(destination)
    lines += [f"回收路径（本地结果目录）：`{path}`" for path in destinations]
    if not destinations:
        lines.append("结果回传位置未记录；需先核对批次记录。")
    lines.append(
        "下一步：若尚未提交，按上述文件和脚本操作；已提交的不要重复提交。计算完成后回传对应结果，保留任务子目录，再说“继续”。"
    )
    return lines


def _validation_failure_lines(report):
    issue = next(iter(report.get("issues") or []), {})
    location = str(issue.get("file") or "交付文件")
    if issue.get("line"):
        location += ":" + str(issue["line"])
    return [
        "输入验收未通过，尚不能提交：" + str(issue.get("code") or "需核对") + " · " + location,
        report.get("next_step") or "修复后重新检查原交付目录，保留已登记任务和回执。",
    ]
