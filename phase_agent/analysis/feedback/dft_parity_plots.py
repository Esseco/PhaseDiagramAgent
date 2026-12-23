"""Round-scoped parity figures from verified pairs, with content-based reuse."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np

PLOT_VERSION = 9
# Display half-ranges (meV/atom and meV/angstrom), not acceptance thresholds.
_MIN_RESIDUAL_RANGE = {"energy": 5.0, "force": 50.0}


def archive_filtered_parity(root, directory, energies, forces, model_label):
    """Preserve the old visible plot before replacing a filtered dataset."""
    import shutil
    import uuid

    root, directory = Path(root).resolve(), Path(directory).resolve()
    if root.name != "analysis_outputs" or not directory.is_relative_to(root):
        return
    content = [
        [{key: value for key, value in row.items() if not key.endswith("_path")} for row in rows]
        for rows in (energies, forces)
    ]
    fingerprint = hashlib.sha256(
        json.dumps([PLOT_VERSION, model_label, *content], sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    manifest = directory / "parity_metrics.json"
    try:
        if json.loads(manifest.read_text(encoding="utf8")).get("fingerprint") == fingerprint:
            return
    except (OSError, ValueError):
        pass
    names = ["parity_metrics.json"] + [
        f"{kind}_parity.{extension}"
        for kind in ("energy", "force")
        for extension in ("png", "pdf", "svg")
    ]
    existing = [directory / name for name in names if (directory / name).is_file()]
    if not existing:
        return
    archive = root / "history" / "filtered_parity" / uuid.uuid4().hex
    archive.mkdir(parents=True)
    for path in existing:
        shutil.copy2(path, archive / path.name)
    (archive / "source.txt").write_text(str(directory.relative_to(root)), encoding="utf8")
    for path in existing:
        path.unlink()


def export_parity_plots(energies, forces, directory, model_label):
    try:
        return _export_parity_plots(energies, forces, directory, model_label)
    except OSError as error:
        return {
            "status": "unavailable",
            "reason": f"对角线图文件发布失败：{error}；数据保留，可在释放文件占用后重试。",
        }


def _export_parity_plots(energies, forces, directory, model_label):
    directory = Path(directory)
    # Local transport paths do not change plotted scientific data.
    content = [
        [{key: value for key, value in row.items() if not key.endswith("_path")} for row in rows]
        for rows in (energies, forces)
    ]
    fingerprint = hashlib.sha256(
        json.dumps([PLOT_VERSION, model_label, *content], sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    manifest = directory / "parity_metrics.json"
    if manifest.is_file():
        try:
            saved = json.loads(manifest.read_text(encoding="utf-8"))
            saved["files"] = {
                key: str(directory / Path(path).name) for key, path in saved["files"].items()
            }
            if (
                saved.get("fingerprint") == fingerprint
                and saved.get("status") == "completed"
                and all(Path(path).is_file() for path in saved["files"].values())
            ):
                return saved
        except (ValueError, KeyError):
            pass  # Corrupt manifest is rebuilt from verified tables, never guessed.
    groups = [
        (
            "energy",
            energies,
            "dft_energy_eV_per_atom",
            "mlip_energy_eV_per_atom",
            "meV/atom",
            "Energy per atom",
        ),
        (
            "force",
            forces,
            "dft_force_eV_per_A",
            "mlip_force_eV_per_A",
            "meV/Å",
            "Atomic force components",
        ),
    ]
    data, metrics = {}, {}
    for name, rows, xkey, ykey, unit, title in groups:
        paired = [
            r
            for r in rows
            if isinstance(r, dict)
            and r.get("comparison_status") == "completed"
            and xkey in r
            and ykey in r
        ]
        if not paired:
            return {"status": "unavailable", "reason": "无完整同帧能量/受力配对，未绘图"}
        x, y = (np.asarray([r[key] for r in paired], dtype=float) for key in (xkey, ykey))
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            return {"status": "unavailable", "reason": "配对数据存在非有限值，未绘图"}
        error = 1000 * (y - x)
        metrics[name] = {
            "mae": float(np.abs(error).mean()),
            "rmse": float(np.sqrt((error**2).mean())),
            "mae_unit": unit,
            "rmse_unit": unit,
            "points": len(x),
            "structures": len({r["task_id"] for r in paired}),
            "excluded_rows": len(rows) - len(paired),
        }
        data[name] = x, y, error
    x, y, _ = data["force"]
    dft_rms = float(np.sqrt(np.mean(x * x)))
    mlip_rms = float(np.sqrt(np.mean(y * y)))
    ratio = mlip_rms / dft_rms if dft_rms > 0 else None
    diagnostics = {
        "dft_force_rms": dft_rms,
        "mlip_force_rms": mlip_rms,
        "force_rms_unit": "eV/Å",
        "force_rms_ratio": ratio,
        "warning": "MLIP受力尺度小于DFT的10%；需核查同帧预测接口及模型，不代表已确定原因。"
        if ratio is not None and ratio < 0.1
        else None,
    }
    try:
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib import rc_context
        from matplotlib.ticker import MaxNLocator
    except ImportError as error:
        return {
            "status": "unavailable",
            "reason": f"绘图依赖不可用：{error}",
            "metrics": metrics,
            "diagnostics": diagnostics,
        }
    directory.mkdir(parents=True, exist_ok=True)
    files = {}
    with rc_context(
        {
            "font.family": "sans-serif",
            "font.size": 18,
            "axes.labelsize": 21,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    ):
        for name, _, _, _, unit, title in groups:
            x, y, residual = data[name]
            fig = Figure(figsize=(8, 10))
            FigureCanvasAgg(fig)
            ax, lower = fig.subplots(2, 1, sharex=True, height_ratios=(3, 1))
            # Six-inch square parity panel and a two-inch residual panel.
            fig.subplots_adjust(left=0.19, right=0.94, bottom=0.08, top=0.90, hspace=0.05)
            lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
            pad = max(float(hi - lo) * 0.06, 0.01)
            limits = (lo - pad, hi + pad)
            for panel, values in ((ax, y), (lower, residual)):
                panel.scatter(
                    x,
                    values,
                    s=28 if name == "energy" else 7,
                    alpha=0.8 if name == "energy" else 0.28,
                    color="#3679A2",
                    linewidths=0,
                    rasterized=True,
                )
            ax.plot(limits, limits, "--", color="#666666", linewidth=1.2)
            axis_unit = unit.replace("meV", "eV")
            symbol = "E" if name == "energy" else "F"
            ax.set(
                xlim=limits, ylim=limits, ylabel=rf"${symbol}_{{\mathrm{{MLIP}}}}$ ({axis_unit})"
            )
            ax.set_aspect("equal", adjustable="box")
            lower.axhline(0, ls="--", color="#444444", linewidth=1.2)
            bound = max(_MIN_RESIDUAL_RANGE[name], 1.10 * float(np.max(np.abs(residual))))
            lower.set(
                ylim=(-bound, bound),
                xlabel=rf"${symbol}_{{\mathrm{{DFT}}}}$ ({axis_unit})",
                ylabel=rf"$\Delta {symbol}$ ({unit})",
            )
            for axis in (lower.xaxis, ax.yaxis):
                axis.set_major_locator(MaxNLocator(nbins=6, min_n_ticks=5))
            lower.yaxis.set_major_locator(MaxNLocator(nbins=2, symmetric=True, min_n_ticks=3))
            fig.align_ylabels()
            ax.set_title(f"{title}\n{model_label}", loc="left", fontsize=18, pad=14)
            m = metrics[name]
            ax.text(
                0.04,
                0.96,
                f"MAE = {m['mae']:.1f} {unit}\nRMSE = {m['rmse']:.1f} {unit}\nn = {m['points']:,}",
                transform=ax.transAxes,
                va="top",
                ha="left",
                fontsize=17,
            )
            for extension in ("png",):
                path = directory / f"{name}_parity.{extension}"
                buffer = io.BytesIO()
                fig.savefig(buffer, format=extension, dpi=600, bbox_inches="tight", pad_inches=0.18)
                from phase_agent.analysis.feedback.export_dft_products import _publish_bytes

                _publish_bytes(path, buffer.getvalue())
                files[f"{name}_{extension}"] = str(path)
            fig.clear()
    report = {
        "status": "completed",
        "fingerprint": fingerprint,
        "files": files,
        "metrics": metrics,
        "diagnostics": diagnostics,
        "averaging": "energy: equal structures; forces: pooled atomic xyz components",
        "selection": "verified completed same-frame pairs only; no outlier removal; not an independent test-set claim",
    }
    temporary = manifest.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    temporary.replace(manifest)
    return report
