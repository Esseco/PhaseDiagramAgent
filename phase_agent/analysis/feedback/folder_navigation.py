"""Folder-level navigation: list all outputs without reading scientific data."""

import json
from pathlib import Path
import re
from os.path import relpath
from urllib.parse import quote

START = "<!-- analysis-folder-navigation:start -->"
END = "<!-- analysis-folder-navigation:end -->"


def _link(path, base):
    relative = path.relative_to(base).as_posix()
    label = path.name.replace("[", "\\[").replace("]", "\\]")
    return f"[{label}](<{quote(relative, safe='/')}>)"


def _category(name):
    if name == "phase_diagram":
        return "相图与按顺序登记的分析步骤"
    if name == "thermodynamic_stability":
        return "0 K DFT 各组分全局 Ehull"
    if name == "dft" or name.startswith("Search-group-"):
        return "DFT：各批次结果、磁矩与累计误差"
    if name == "Round_Error":
        return "本轮模型与 DFT 同帧误差图"
    if name == "KFold_Error":
        return "微调训练 K 折误差图"
    if name == "Test_Error":
        return "主模型留出测试集误差图"
    if name == "training":
        return "微调训练的能量与受力对比"
    if name == "dft_error" or name == "round_metrics.csv":
        return "本模型DFT误差与轮次汇总"
    if name in {"phase_diagrams", "DFT_Selection", "Historical_Reports"}:
        return "历史兼容文件：保留原路径，不代表当前结果"
    if name in {"diagnostics", "direct_sampling", "extrapolation_review", "recovery"}:
        return "采样、外推与恢复证据"
    return "其他输出（全部保留）"


def _write_section(path, body):
    from phase_agent.analysis.feedback.export_dft_products import _publish_bytes

    original = path.read_text(encoding="utf-8") if path.is_file() else ""
    if START in original:
        if original.count(START) != 1 or original.count(END) != 1:
            raise ValueError("ambiguous analysis navigation markers")
        before, tail = original.split(START, 1)
        _, after = tail.split(END, 1)
        text = before + START + "\n" + body + "\n" + END + after
    else:
        text = original.rstrip() + "\n\n" + START + "\n" + body + "\n" + END + "\n"
    _publish_bytes(path, text.lstrip().encode("utf-8"))


def _order(path):
    return tuple(int(part) if part.isdigit() else part for part in re.split(r"([0-9]+)", path.name))


def _local_directory(path):
    return not path.is_symlink() and not path.is_junction() and path.is_dir()


def voltage_notice(folder):
    """A placeholder PNG can exist even when the voltage is unavailable."""
    path = folder / "voltage_curve_status.json"
    if not path.is_file():
        return ""
    try:
        status = json.loads(path.read_text(encoding="utf8"))
        if status.get("status") == "completed":
            return ""
        return "电压未就绪 · " + str(status.get("reason") or "缺少有效数据")
    except (OSError, ValueError, AttributeError):
        return "电压状态不可读"


def _step_links(epoch, index):
    phase = epoch / "phase_diagram"
    try:
        if not index.is_file() or not _local_directory(phase):
            return []
        data = json.loads(index.read_text(encoding="utf8"))
        if data["epoch"] != epoch.name or not isinstance(data["events"], list):
            raise ValueError("invalid step index")
        rows = []
        for event in data["events"]:
            if not isinstance(event["files"], dict):
                raise ValueError("invalid step files")
            name = event["directory"]
            if not re.fullmatch(r"[0-9]+_[a-z0-9_-]+", name):
                raise ValueError("invalid step name")
            folder = phase / name
            if not _local_directory(folder):
                continue
            info = event["information"]
            hull = info.get("hull_version") or ", ".join(map(str, info.get("hull_versions") or []))
            links = []
            notice = voltage_notice(folder) if "voltage_curve_status.json" in event["files"] else ""
            if notice:
                links.append(notice)
            for file in sorted(event["files"]):
                if notice and file.startswith("voltage_curve"):
                    continue
                if file not in {"main.png", "hd_cross.png", "phase_diagram.csv", "voltage_curve.png", "voltage_curve.svg", "voltage_curve.csv", "ehull.png", "ehull.svg", "selection.md", "selection_pca.png", "selection_pca.csv"} and not re.fullmatch(
                    r"selection_[0-9]+[.]png", file
                ):
                    continue
                path = folder / file
                if path.is_file() and not path.is_symlink():
                    links.append(_link(path, epoch))
            if links:
                model = info.get("model_version") or "未知模型"
                basis = f" · 凸包 `{hull}`" if hull else ""
                label = f"{name} · {info['sampling_method']}" if info.get("sampling_method") else name
                if info.get("evidence") == "external_review_only":
                    label += " · 外部复核"
                rows.append(f"- `{label}` · 模型 `{model}`{basis} · " + " · ".join(links))
        return rows
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return ["步骤索引不可用，请查看下方原始目录。"]


def _round_links(epoch, metadata, reports):
    steps = _step_links(epoch, metadata / "steps" / (epoch.name + ".json"))
    lines = ["## 本轮结果", "", "[返回轮次总览](../README.md)", "",
             "### MLIP 相图、电压、Ehull 与选点", "",
             "按登记步骤列出已有文件，selection.md 为选点方案。", ""]
    lines.extend(steps or ["暂无可链接的登记图件或方案。"])
    dft = epoch / "dft"
    if _local_directory(dft) and _local_directory(dft / "summary"):
        lines.append("- 本轮 DFT 误差汇总 " + _link(dft / "summary", epoch))
    phase = epoch / "phase_diagram"
    if _local_directory(phase):
        for path in sorted(phase.iterdir(), key=_order):
            if (_local_directory(path) and path.name not in {"versions", "_internal", "latest"}
                    and not re.fullmatch(r"[0-9]+_[a-z0-9_-]+", path.name)):
                lines.append("- 未登记目录，需核对来源和步骤顺序：" + _link(path, epoch))
    receipt = metadata / "external_recovery.json"
    if receipt.is_file():
        record = json.loads(receipt.read_text(encoding="utf8"))
        batches = [b for b in record["batches"] if b["epoch"] == epoch.name]
        if batches:
            lines += ["", "### 外部计算记录（未替代正式验收）", ""]
            lines += [f"- {b['label']} · {b['count']} · {b['detail']}" for b in batches]
    for directory, label in (("Test_Error", "留出测试集"), ("KFold_Error", "历史 K 折评估")):
        training = epoch / directory
        if not _local_directory(training):
            continue
        try:
            folders = sorted(training.iterdir(), key=_order)
        except OSError:
            lines.append(f"{label}目录暂时不可读。")
            continue
        rows = []
        for folder in folders:
            if not _local_directory(folder):
                continue
            links = [_link(path, epoch) for path in
                     (folder / "loss.png", folder / "parity.png", folder / "energy_parity.png", folder / "force_parity.png")
                     if path.is_file() and not path.is_symlink()]
            if links:
                rows.append(f"- `{folder.name}` · " + " · ".join(links))
        if rows:
            lines += ["", f"### 本轮发起的微调 · {label}", "", *rows]
    if _local_directory(epoch / "Round_Error"):
        lines += ["", "另见 [本轮模型与新增 DFT 的同帧误差](Round_Error/)。"]
    elif (reports / "round_dft_parity.md").is_file():
        report = Path(relpath(reports / "round_dft_parity.md", epoch)).as_posix()
        lines += ["", f"[各轮 DFT 同帧误差与配对情况]({report})"]
    return lines + [""]


def publish_folder_navigation(directory):
    """Link existing outputs without opening scientific data or moving files."""
    root = Path(directory)
    if not root.is_dir():
        return
    from phase_agent.analysis.feedback.output_paths import analysis_metadata_directory, summary_paths

    from phase_agent.analysis.feedback.physical_layout import managed_alias

    metadata = analysis_metadata_directory(root)
    reports, _ = summary_paths(root)
    lines = ["# 分析结果目录", "", "按模型轮次回看结果。图件链接仅用于查找，验收状态以发布记录为准。", ""]
    receipt = metadata / "external_recovery.json"
    if receipt.is_file():
        relative = Path(relpath(receipt, root)).as_posix()
        lines += [f"[外部计算记录](<{relative}>) · 按下方轮次查看复核结果。旧待办不可直接重投，latest 仅显示正式验收结果。", ""]
    linked = set()
    for title, path in (
        ("当前结果", root / "latest" / "README.md"),
        ("跨轮汇总", metadata / "round_summary.csv"),
        ("训练误差趋势", reports / "training_parity.md"),
        ("DFT 同帧误差", reports / "round_dft_parity.md"),
        ("完整索引", metadata / "output_index.md"),
    ):
        if path.is_file():
            linked.add(path)
            target = quote(Path(relpath(path, root)).as_posix(), safe="/")
            lines.append(f"- [{title}](<{target}>)")
    if _local_directory(root / "out_data"):
        lines.append("- [导出数据表](out_data/)")
        linked.add(root / "out_data")
    if root.name == "outputs" and _local_directory(root.parent / "runs"):
        lines.append("- [原始计算包](../runs/)")
    if _local_directory(root / "summary"):
        lines.append("- [跨轮图表与报告](summary/)")
    lines += ["", "## 各轮结果", ""]
    other = []
    for child in sorted(root.iterdir(), key=_order):
        if child.name == "README.md" or child in linked or managed_alias(root, child):
            continue
        if child.name == "summary" and _local_directory(child):
            continue
        if child.name == "latest":
            if child / "README.md" not in linked:
                other.append(f"- {_link(child, root)}（当前结果说明尚未生成）")
            continue
        if child.is_symlink() or child.is_junction():
            other.append(f"- {_link(child, root)}（链接，未展开）")
            continue
        if child.is_dir() and re.fullmatch(r"epoch\d+", child.name):
            lines.append(f"- [{child.name}](<{child.name}/README.md>)：本轮全部输出")
            sections = {}
            for entry in sorted(child.iterdir(), key=_order):
                if entry.name != "README.md" and not managed_alias(root, entry):
                    sections.setdefault(_category(entry.name), []).append(entry)
            detail = _round_links(child, metadata, reports) + ["<details>", "<summary>全部文件夹</summary>", ""]
            for category, entries in sections.items():
                detail += [f"### {category}", ""]
                for entry in entries:
                    detail.append("- " + _link(entry, child))
                detail.append("")
            detail.append("</details>")
            _write_section(child / "README.md", "\n".join(detail))
        else:
            purpose = (
                "跨轮当前表格与附属信息" if child.name == "out_data" else "保留的历史归档或其他输出"
            )
            other.append(f"- {_link(child, root)}：{purpose}")
    if other:
        lines += ["", "## 数据与归档", "", *other]
    if root.name == "analysis_outputs":
        lines += ["", "隐藏兼容入口只保留旧路径可读性，不是额外数据副本；实际历史文件集中在 history。"]
    _write_section(root / "README.md", "\n".join(lines))
    history = root / "history"
    if _local_directory(history):
        entries = ["# 完整历史与内部数据", "", "所有文件保留；当前结果请查看 ../latest。", ""]
        for item in sorted(history.iterdir(), key=_order):
            if item.name != "README.md":
                entries.append("- " + _link(item, history))
                if item.is_dir() and not item.is_symlink() and not item.is_junction():
                    for sub in sorted(item.iterdir(), key=_order):
                        entries.append("  - " + _link(sub, history))
        _write_section(history / "README.md", "\n".join(entries))
