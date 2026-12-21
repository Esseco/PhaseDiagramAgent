"""Plot the saved MLIP composition hull, never the separate global DFT hull."""

from collections import defaultdict
import csv
from io import BytesIO
from math import isfinite


def plot_point(row):
    try:
        x = float(row["x_Na_per_O2"])
        energy = 1000 * float(row["ehull_eV_per_atom"])
    except (KeyError, TypeError, ValueError):
        return None
    if not (isfinite(x) and isfinite(energy)) or x < 0 or energy < 0:
        return None
    return x, energy, row.get("phase") or "Unknown", row.get("is_stable") == "True"


def write_ehull_plot(folder, epoch, model, hull):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    groups = defaultdict(list)
    skipped = 0
    with (folder / "phase_diagram.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            point = plot_point(row)
            if point is None:
                skipped += 1
                continue
            x, energy, phase, stable = point
            groups[phase].append((x, energy, stable))
    if not groups:
        return "Ehull unavailable (no valid composition and energy pairs)."

    figure = Figure(figsize=(7.2, 4.6), constrained_layout=True)
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#E2E8F0")
    axis.spines[["top", "right"]].set_visible(False)
    axis.axhline(0, color="#64748B", linewidth=1)
    stable_points = []
    for phase, points in sorted(groups.items()):
        xs, ys, _ = zip(*points)
        axis.scatter(xs, ys, s=23, alpha=0.75, linewidths=0, label=phase)
        stable_points.extend((x, y) for x, y, stable in points if stable)
    if stable_points:
        axis.scatter(*zip(*stable_points), facecolors="none", edgecolors="#162C41",
                     linewidths=1.1, s=64, label="Stable", zorder=4)
    axis.set_xlabel("Na content (Na per O₂)")
    axis.set_ylabel("Energy above hull (meV/atom)")
    axis.set_title(f"MLIP   /   {epoch}   /   {model}   /   {hull}", loc="left", fontsize=11)
    axis.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1, 1))
    top = max(1.0, axis.get_ylim()[1])
    axis.set_ylim(-0.045 * top, top)
    axis.set_yticks([y for y in axis.get_yticks() if 0 <= y <= top])
    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=220)
    (folder / "ehull.png").write_bytes(buffer.getvalue())
    return f"[MLIP Ehull](ehull.png) · meV/atom · {skipped} invalid or missing rows excluded."
