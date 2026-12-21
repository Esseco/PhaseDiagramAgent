"""Batch-local PCA view of the feature rows used by DIRECT and FPS."""

import csv
from pathlib import Path

import numpy as np

def render_selection(directory, coords, selected, method, epoch):
    from phase_agent.science.training.joint_sampling import selection_figure

    n, refs = coords["n_frames"], coords["reference_count"]
    chosen = coords["selected_rows"]
    prior = coords.get("preselected_rows", [])
    gs = coords.get("ground_state_count", 0)
    points = np.column_stack((coords["pc1"], coords["pc2"])).astype(float)
    variance = np.asarray(coords["explained_variance_ratio"], dtype=float)
    if (
        any(type(i) is not int for i in (n, refs, gs, *chosen, *prior))
        or not 0 <= refs < n
        or not 0 <= gs <= len(chosen)
        or not selected
        or len(chosen) != len(selected)
        or any(
            (item["selection_mode"] == "phase_diagram_gs") != (rank < gs)
            for rank, item in enumerate(selected)
            if item.get("selection_mode") in {"phase_diagram_gs", "weighted_kmeans_pp", "direct"}
        )
        or len(set(chosen)) != len(chosen)
        or any(not refs <= i < n for i in chosen)
        or len(set(prior)) != len(prior)
        or any(not 0 <= i < refs for i in prior)
        or points.shape != (n, 2)
        or not np.isfinite(points).all()
        or variance.shape not in {(1,), (2,)}
        or not np.isfinite(variance).all()
        or np.any((variance < 0) | (variance > 1))
    ):
        raise ValueError("selection_projection_invalid")
    roles = np.full(n, "candidate", dtype=object)
    roles[:refs] = "reference"
    roles[prior] = "preselected"
    roles[chosen[:gs]] = "ground_state"
    roles[chosen[gs:]] = "selected"
    pt = coords.get("pt_rows", [])
    if (any(type(i) is not int or not refs <= i < n for i in pt)
            or len(set(pt)) != len(pt) or set(pt).intersection(chosen)):
        raise ValueError("selection_projection_invalid")
    roles[pt] = "pt"  # display as PT, split retained in joint_selection.csv
    ranks = {row: rank for rank, row in enumerate(chosen, 1)}
    table = Path(directory) / "selection_pca.csv"
    with table.open("w", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "feature_row",
                "pc1",
                "pc2",
                "role",
                "selection_rank",
                "candidate_id",
                "structure_sha256",
            ]
        )
        for i, (x, y) in enumerate(points):
            rank = ranks.get(i)
            item = selected[rank - 1] if rank else {}
            writer.writerow(
                [
                    i,
                    x,
                    y,
                    roles[i],
                    rank,
                    item.get("candidate_id") or item.get("path"),
                    item.get("structure_sha256") or item.get("sha256"),
                ]
            )

    fig = selection_figure(roles, coords, f"{method} / {epoch}")
    plot = Path(directory) / "selection_pca.png"
    fig.savefig(plot, dpi=180)
    return {plot.name: plot, table.name: table}
