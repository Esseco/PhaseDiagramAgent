"""Joint coverage on frozen training geometries and one Relax-MC feature matrix."""
import csv
import json

import numpy as np

from phase_agent.science.training.prepare_pt_replay import (
    geometry, select_ids, sha256, split_geometry_id,
)


def history_inputs(pool):
    """Freeze the split without using historical training frames as FT centers."""
    if pool.get("blocked_reason") or not pool.get("fingerprint"):
        raise ValueError("A verified historical training pool is required")
    return dict(fingerprint=pool["fingerprint"],
                excluded=[r["geometry_id"] for k in ("valid", "test") for r in pool[k]])


def prepare_pool(spec, protected, frames):
    from ase.io import read

    blocked = set(spec["excluded"])
    for r in protected:
        key = split_geometry_id(read(r["structure_path"], format="vasp"))
        if key in spec["excluded"]:
            raise ValueError("Protected geometry overlaps holdout")
        if key in blocked:
            raise ValueError("Resolve duplicate FT/protected geometry before sampling")
        blocked.add(key)
    kept = []
    for row in frames:
        key = split_geometry_id(row["atoms"])
        if key not in blocked:
            kept.append(row)
            blocked.add(key)
    return kept


def cached_features(path, encoder, atoms, *, previous=None):
    """A single versioned global matrix, no per-atom cache or pickle."""
    from phase_agent.science.training.prepare_pt_replay import geometry_id

    keys = [geometry_id(a) for a in atoms]
    if previous is not None:
        with np.load(previous, allow_pickle=False) as old:
            if old["version"].item() != encoder.version:
                raise ValueError("Joint feature version mismatch")
            by_key = {key: i for i, key in enumerate(old["keys"].tolist())}
            if len(by_key) != len(old["keys"]) or not set(keys).issubset(by_key):
                raise ValueError("Incomplete or ambiguous prior feature cache")
            return old["features"][[by_key[key] for key in keys]]
    if path.is_file():
        with np.load(path, allow_pickle=False) as old:
            if old["version"].item() == encoder.version and old["keys"].tolist() == keys:
                matrix = old["features"]
                if matrix.ndim == 2 and len(matrix) == len(keys) and np.isfinite(matrix).all():
                    return matrix
        raise ValueError("Joint cache does not match model or input geometries")
    matrix = np.stack([encoder.describe(a)["global"] for a in atoms])
    with path.open("xb") as f:
        np.savez(f, features=matrix, keys=keys, version=encoder.version)
    return matrix


def publish(root, spec, features, atoms, protected, frames, chosen, coords, seed, fixed):
    from ase.io import write
    from phase_agent.science.training.multihead_replay import pt_ratio

    labels = ["protected"] * len(protected)
    ids = [r["candidate_id"] for r in protected + frames]
    n = len(labels)
    ft = list(range(n)) + [n + int(i) for i in chosen]
    refs = {str(i): features[i] for i in ft}
    candidates = {str(i): features[i] for i in range(n, len(features)) if str(i) not in refs}
    target = len(ft) * pt_ratio(len(ft))
    total = target + max(1, round(target / 8))
    pt = list(select_ids(candidates, refs, {"method": "direct", "pt_target": total, "spread": True}))
    if len(pt) != total or len(set(pt)) != total or not set(pt).issubset(candidates):
        raise ValueError("Insufficient distinct uncovered Relax-MC frames for joint PT")
    pt = [int(i) for i in pt]
    np.random.default_rng(seed).shuffle(pt)
    labels.extend(["pool"] * len(frames))
    for i in ft[n:]:
        labels[i] = "new_ft"
    for rank, i in enumerate(pt):
        labels[i] = "pt_train" if rank < target else "pt_valid"
    path = root / "joint_pt.traj"
    write(path, [geometry(atoms[i]) for i in pt], format="traj")
    with (root / "joint_selection.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "role", "pc1", "pc2"])
        writer.writerows(zip(ids, labels, coords["pc1"], coords["pc2"], strict=True))
    coords["pt_rows"] = pt
    plot(root, labels, coords)
    info = dict(selection_order="trajectory_first", history=spec.get("fingerprint"),
                trajectory_ft={ids[i]: split_geometry_id(atoms[i]) for i in ft[n:]}, ft_count=len(ft), pt_target=target,
                valid_count=total-target, fixed_features=fixed, path=str(path.resolve()),
                sha256=sha256(path), ft_ids=sorted(split_geometry_id(atoms[i]) for i in ft),
                roles={k: labels.count(k) for k in sorted(set(labels))},
                variance=coords["explained_variance_ratio"])
    (root / "joint_selection.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    return info


def selection_figure(labels, coords, title):
    """Keep detailed roles in the table, but use one legend across workflows."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(8.6, 5.6), layout="constrained")
    ax = fig.subplots()
    x, y = np.asarray(coords["pc1"]), np.asarray(coords["pc2"])
    for group, name, color, marker, size in [
        (["pool", "candidate", "new_ft", "selected", "pt_train", "pt_valid", "pt"],
         "Candidate pool", "#A6AFBA", "o", 6),
        (["history", "reference"], "Previous DFT", "#2F5D9B", "o", 25),
        (["pt_train", "pt_valid", "pt"], "Current PT", "#147D73", "^", 30),
        (["new_ft", "protected", "ground_state", "selected", "preselected"],
         "Current FT", "#C66A32", "s", 37),
    ]:
        mask = np.isin(labels, group)
        if mask.any():
            pool = name == "Candidate pool"
            ax.scatter(x[mask], y[mask], c=color, marker=marker, s=size,
                       alpha=.28 if pool else .88, rasterized=pool,
                       edgecolors="white", linewidths=0 if pool else .4,
                       label=f"{name} ({mask.sum():,})")
    ax.spines[["top", "right"]].set_visible(False)
    a, b = (list(coords["explained_variance_ratio"]) + [0])[:2]
    ax.set(xlabel=f"PC1 ({a:.1%})", ylabel=f"PC2 ({b:.1%})", title=title)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False, markerscale=1.25)
    return fig


def plot(root, labels, coords, *, stem="joint_selection", title="FT / PT selection"):
    fig = selection_figure(labels, coords, title)
    for ext in ("png", "pdf"):
        fig.savefig(root / f"{stem}.{ext}", dpi=300)
