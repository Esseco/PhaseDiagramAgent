"""Prepare one immutable PT file on the training host for the whole committee."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def geometry_id(atoms):
    """Match the NaCoO2 periodic, order-independent geometry comparison."""
    frac = atoms.get_scaled_positions(wrap=True).round(7) % 1
    sites = np.column_stack((atoms.numbers, frac))
    rows = sites[np.lexsort(sites.T[::-1])]
    values = np.concatenate((atoms.cell.array.round(7).ravel(), rows.ravel()))
    return hashlib.sha256((values + 0.0).astype("<f8").tobytes()).hexdigest()


def split_geometry_id(atoms):
    """Ignore the periodic origin for data separation, keeping label keys unchanged."""
    frac = atoms.get_scaled_positions(wrap=True)
    elements, counts = np.unique(atoms.numbers, return_counts=True)
    anchors = frac[atoms.numbers == elements[counts.argmin()]]
    cell = (atoms.cell.array.round(7) + 0.0).astype("<f8").tobytes()

    def relative_sites(origin):
        sites = np.column_stack((atoms.numbers, ((frac - origin) % 1).round(7) % 1))
        return sites[np.lexsort(sites.T[::-1])].astype("<f8").tobytes()

    # Try every occurrence of the rarest element so atom order cannot pick the origin.
    return hashlib.sha256(cell + min(map(relative_sites, anchors))).hexdigest()


def geometry(atoms):
    from ase import Atoms

    return Atoms(numbers=atoms.numbers, positions=atoms.positions, cell=atoms.cell, pbc=atoms.pbc)


def candidate_pool(parents, references, excluded, previous, policy):
    """Keep non-FT parents and variants. Never turn a reference label into PT."""
    from ase.neighborlist import neighbor_list
    from mlip_kit.al.generators import PerturbGenerator

    target, seed = policy["pt_target"], policy["seed"]
    held_out = {split_geometry_id(a) for a in excluded}
    held_out.update(policy.get("history_test_geometry_ids") or [])
    blocked = held_out.union(map(split_geometry_id, references))
    bases = {geometry_id(a): geometry(a) for a in parents if split_geometry_id(a) not in held_out}
    # One gentle variant, two stronger ones and one c-axis compression in the
    # reference recipe. Add stronger variants if too few parents are available.
    if len(bases) * 5 < target:
        bases.update({geometry_id(a): geometry(a) for a in references})
    pool = {}

    def add(atoms):
        key = split_geometry_id(atoms)
        if key not in blocked and not len(neighbor_list("d", atoms, 1.30)):
            pool[geometry_id(atoms)] = atoms
            blocked.add(key)

    for atoms in previous.values():
        add(atoms)
    extra = max(2, math.ceil(1.2 * target / len(bases)) - 2)
    for key, parent in sorted(bases.items()):
        add(parent)
        # Per-geometry seeds keep existing variants reproducible when the pool grows.
        local_seed = seed + int(key[:12], 16)
        for n, strain, displacement, offset in (
            (1, (0.015, 0.015, 0.035), 0.035, 0),
            (extra, (0.035, 0.035, 0.08), 0.085, 1),
        ):
            generator = PerturbGenerator(
                frames_per_parent=n,
                cell_strain=strain,
                atom_displacement=displacement,
                min_distance=1.30,
                volume_ratio=(0.8, 1.25),
                seed=local_seed + offset,
            )
            for atoms in generator.generate([parent]):
                add(atoms)
        compressed = parent.copy()
        cell = parent.cell.array.copy()
        cell[2] *= np.random.default_rng(local_seed).uniform(0.92, 0.98)
        compressed.set_cell(cell, scale_atoms=True)
        add(compressed)
    return pool


def select_ids(candidates, references, policy):
    """Joint DIRECT excludes FT clusters. FPS starts with all FT as fixed centers."""
    from mlip_kit.al.samplers import DIRECTSampler, KMeansPlusPlusSampler

    target = policy["pt_target"]
    if policy["method"] == "kmeans_pp_fps":
        return (
            KMeansPlusPlusSampler(mode="fps")
            .select(candidates, labeled=references, n_select=target)
            .selected_ids
        )
    if policy["method"] != "direct":
        raise ValueError("Unknown replay sampling method")
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    joint = {**candidates, **references}
    if len(joint) <= 1:
        return list(candidates)[:target]
    scaled = StandardScaler().fit_transform(np.stack(list(joint.values())))
    if not np.any(scaled):
        return []
    reduced = dict(zip(joint, PCA(n_components=0.95).fit_transform(scaled)))
    # Shrink the radius only when the uncovered clusters do not fill the budget.
    best = []
    for radius in (1.0, 0.5, 0.25, 0.125, 0.0625, 1e-7):
        result = DIRECTSampler(scaler="none", n_components=None, threshold=radius).select(reduced)
        clusters = result.all_weights_df["cluster_id"].to_dict()
        covered = {clusters[key] for key in references}
        chosen = [key for key in result.selected_ids if clusters[key] not in covered]
        if len(chosen) > target and policy.get("spread"):
            # DIRECT orders by occupancy. Spend a limited budget on distinct clusters.
            return KMeansPlusPlusSampler(mode="fps").select(
                {k: reduced[k] for k in chosen},
                labeled={k: reduced[k] for k in references}, n_select=target,
            ).selected_ids
        if len(chosen) >= target:
            return chosen[:target]
        if len(chosen) > len(best):
            best = chosen
    return best


def fixed_element_descriptor(local, numbers, element_numbers):
    """Pool invariant atom features in a fixed element order."""
    local = np.asarray(local)
    if (
        local.ndim != 2
        or local.shape[0] != len(numbers)
        or not len(numbers)
        or not local.shape[1]
        or not np.issubdtype(local.dtype, np.floating)
        or not np.isfinite(local).all()
        or not np.isin(numbers, element_numbers).all()
    ):
        raise ValueError("invalid fixed MACE atom descriptors")
    masks = np.asarray(element_numbers)[:, None] == numbers
    counts = masks.sum(axis=1)
    means = (masks @ local) / np.maximum(counts, 1)[:, None]
    return np.concatenate((means.ravel(), counts > 0, counts / len(numbers)))


def descriptors(frames, calc, *, fixed=None):
    from mlip_kit.al.mlip_features import MACEFeaturizer

    if fixed is not None:
        from ase.data import atomic_numbers

        elements = [atomic_numbers[symbol] for symbol in fixed["elements"]]
        encoder = MACEFeaturizer(
            calculator=calc, invariants_only=True, num_layers=fixed["num_layers"]
        )
        return {
            key: fixed_element_descriptor(encoder.extract_atomic(atoms), atoms.numbers, elements)
            for key, atoms in frames.items()
        }
    encoder = MACEFeaturizer(calculator=calc)
    elements = sorted({z for atoms in frames.values() for z in atoms.numbers})
    result = {}
    for key, atoms in frames.items():
        desc = encoder.extract_atomic(atoms)
        blocks = [
            desc[atoms.numbers == z].mean(axis=0) if z in atoms.numbers else np.zeros(desc.shape[1])
            for z in elements
        ]
        fractions = [np.mean(atoms.numbers == z) for z in elements]
        result[key] = np.concatenate([*blocks, fractions])
    return result


def previous_frames(policy, digest, head):
    from ase.io import read

    old = policy.get("previous") or {}
    if old.get("foundation_sha256") != digest or old.get("foundation_head") != head:
        return {}
    path = Path(old.get("path") or "")
    if not path.is_file() or sha256(path) != old.get("sha256"):
        return {}
    frames = read(path, ":")
    valid = path.with_name("pt_valid.extxyz")
    if old.get("valid_sha256") and valid.is_file() and sha256(valid) == old["valid_sha256"]:
        frames.extend(read(valid, ":"))
    return {geometry_id(a): a for a in frames if a.info.get("head") == "pt_head"}


def label(atoms, cached, calculator, labels, weight):
    energy = labels.get("energy_key", "REF_energy")
    forces = labels.get("forces_key", "REF_forces")
    stress = labels.get("stress_key", "REF_stress") if labels.get("include_stress") else None
    reuse = (
        cached is not None
        and energy in cached.info
        and forces in cached.arrays
        and (not stress or stress in cached.info)
    )
    # A permutation-invariant match must retain the cached atom/force ordering.
    frame = geometry(cached if reuse else atoms)
    frame.info.update(head="pt_head", config_weight=weight, config_type="Default")
    if not reuse:
        frame.calc = calculator
    frame.info[energy] = cached.info[energy] if reuse else frame.get_potential_energy()
    frame.arrays[forces] = cached.arrays[forces] if reuse else frame.get_forces()
    if stress:
        frame.info[stress] = cached.info[stress] if reuse else frame.get_stress(voigt=False)
    frame.calc = None
    if (
        not np.isfinite(frame.info[energy])
        or frame.arrays[forces].shape != (len(frame), 3)
        or not np.isfinite(frame.arrays[forces]).all()
        or (stress and not np.isfinite(frame.info[stress]).all())
    ):
        raise ValueError("Invalid PT pseudo-label")
    return frame, reuse


def replay_input_sha256(plan):
    """Bind the receipt to the frozen selection, partitions and labeling recipe."""
    config = plan["config"]
    inputs = [
        plan["replay"],
        plan["main_model"]["split_sha256"],
        config["labels"],
        config["training"].get("default_dtype"),
    ]
    encoded = json.dumps(inputs, sort_keys=True, allow_nan=False, separators=(",", ":"))
    digest = hashlib.sha256(encoded.encode()).hexdigest()
    if plan.get("replay_input_sha256", digest) != digest:
        raise ValueError("PT replay inputs differ from approved training plan")
    return digest


def verify_replay(root, plan):
    policy = plan["replay"]
    shared = root / "_shared_data"
    path = shared / "pt_replay.extxyz"
    receipt = json.loads((shared / "replay.json").read_text(encoding="utf-8"))
    training = plan["config"]["training"]
    if (
        receipt.get("input_sha256") != replay_input_sha256(plan)
        or (
            policy.get("parents_sha256")
            and sha256(shared / "parents.xyz") != policy["parents_sha256"]
        )
        or receipt["sha256"] != sha256(path)
        or receipt["valid_sha256"] != sha256(shared / "pt_valid.extxyz")
        or receipt["path"] != str(path.resolve())
        or receipt["foundation_sha256"]
        != policy.get("foundation_sha256", receipt["foundation_sha256"])
        or receipt["foundation_sha256"] != sha256(training["foundation_model"])
        or receipt["foundation_head"] != training["foundation_head"]
        or receipt["ft_sha256"] != policy["ft_sha256"]
        or receipt["ft_sha256"] != sha256(shared / "train.xyz")
        or any(
            sha256(shared / f"{key}.xyz") != value
            for key, value in plan["main_model"]["split_sha256"].items()
            if key != "train"
        )
        or receipt["method"] != policy["method"]
        or not 0 < receipt["pt_frames"] <= policy["pt_target"]
    ):
        raise ValueError("PT replay does not match the approved training plan")
    return receipt


def joint_pool(policy, ft, holdout):
    """Reuse a frozen joint selection only for the exact finalized training split."""
    from ase.io import read

    info = policy["joint_selection"]
    path = Path(info["path"])
    if (policy["method"] != "direct" or not policy.get("fixed_features")
            or info["fixed_features"] != policy["fixed_features"]
            or info["pt_target"] != policy["pt_target"]
            or info["ft_ids"] != sorted(split_geometry_id(a) for a in ft)
            or sha256(path) != info["sha256"]):
        raise ValueError("Joint FT split, feature identity or PT archive changed; reselect")
    frames = read(path, ":", format="traj")
    blocked = {split_geometry_id(a) for a in [*ft, *holdout]}
    blocked.update(policy.get("history_test_geometry_ids") or [])
    keys = {split_geometry_id(a) for a in frames}
    if (len(frames) != info["pt_target"] + info["valid_count"] or info["valid_count"] < 1
            or len(keys) != len(frames) or not keys.isdisjoint(blocked)):
        raise ValueError("Invalid or overlapping joint PT partitions")
    return {geometry_id(a): geometry(a) for a in frames}


def prepare(root, plan, calculator=None):
    from ase.io import read, write
    from mlip_kit.md.calculators import create_mace_calculator

    shared = root / "_shared_data"
    policy, training = plan["replay"], plan["config"]["training"]
    path = shared / "pt_replay.extxyz"
    marker = shared / "replay.json"
    if marker.is_file():
        return verify_replay(root, plan)
    input_digest = replay_input_sha256(plan)
    foundation, head = training["foundation_model"], training["foundation_head"]
    digest = sha256(foundation)
    if (
        policy.get("foundation_sha256", digest) != digest
        or sha256(shared / "train.xyz") != policy["ft_sha256"]
    ):
        raise ValueError("Foundation or FT data changed")
    ft = read(shared / "train.xyz", ":")
    if len(ft) != policy["ft_frames"] or any(
        a.info.get("head") != "target_head" or a.info.get("config_weight") != policy["ft_weight"]
        for a in ft
    ):
        raise ValueError("FT count, head or weight changed")
    parents = []
    if policy.get("parents_sha256"):
        if sha256(shared / "parents.xyz") != policy["parents_sha256"]:
            raise ValueError("Replay parents changed")
        parents = read(shared / "parents.xyz", ":")
    holdout = []
    for split in ("valid", "test"):
        source = shared / f"{split}.xyz"
        if sha256(source) != plan["main_model"]["split_sha256"][split]:
            raise ValueError(f"Changed FT {split} partition")
        holdout.extend(read(source, ":"))
    previous = previous_frames(policy, digest, head)
    # PT validation is disjoint from replay training and never counts toward the FT:PT ratio.
    selection = {
        **policy,
        "pt_target": policy["pt_target"] + max(1, round(policy["pt_target"] / 8)),
    }
    joint = policy.get("joint_selection")
    pool = (joint_pool(policy, ft, holdout) if joint
            else candidate_pool(parents, ft, holdout, previous, selection))
    if not pool:
        raise ValueError("No non-FT replay geometries")
    if calculator is None:
        calculator = create_mace_calculator(
            foundation,
            device=training["device"],
            head=head,
            default_dtype=training["default_dtype"],
        )
    if calculator.head != head:
        raise ValueError("Foundation head mismatch")
    refs = {geometry_id(a): geometry(a) for a in ft}
    fixed = policy.get("fixed_features")
    if fixed and (fixed["sha256"] != digest or fixed["head"] != head):
        raise ValueError("Fixed sampling feature model differs from the PT foundation")
    if joint:
        chosen = list(pool)
    else:
        vectors = (
            descriptors({**pool, **refs}, calculator, fixed=fixed)
            if fixed
            else descriptors({**pool, **refs}, calculator)
        )
        chosen = select_ids(
            {key: vectors[key] for key in pool}, {key: vectors[key] for key in refs}, selection
        )
        if len(chosen) < 2:
            raise ValueError("Insufficient uncovered PT representatives for training and validation")
        np.random.default_rng(policy["seed"]).shuffle(chosen)
    labeled = [
        label(
            pool[key], previous.get(key), calculator, plan["config"]["labels"], policy["pt_weight"]
        )
        for key in chosen
    ]
    n_train = min(policy["pt_target"], len(labeled) - 1)
    valid_path = shared / "pt_valid.extxyz"
    write(path, [a for a, _ in labeled[:n_train]], format="extxyz")
    write(valid_path, [a for a, _ in labeled[n_train:]], format="extxyz")
    written = read(path, ":")
    valid = read(valid_path, ":")
    ids = {split_geometry_id(a) for a in [*written, *valid]}
    excluded = {split_geometry_id(a) for a in [*ft, *holdout]}
    excluded.update(policy.get("history_test_geometry_ids") or [])
    if len(ids) != len(chosen) or not ids.isdisjoint(excluded):
        raise ValueError("Duplicate or overlapping PT geometries")
    receipt = {
        "input_sha256": input_digest,
        "path": str(path.resolve()),
        "sha256": sha256(path),
        "ft_sha256": policy["ft_sha256"],
        "foundation_sha256": digest,
        "foundation_head": head,
        "method": policy["method"],
        "pt_frames": len(written),
        "candidate_frames": len(pool),
        "valid_sha256": sha256(valid_path),
        "valid_frames": len(valid),
        "reused_labels": sum(used for _, used in labeled[:n_train]),
        "reused_valid_labels": sum(used for _, used in labeled[n_train:]),
    }
    temporary = marker.with_suffix(".tmp")
    temporary.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    temporary.replace(marker)
    return receipt


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    print(
        json.dumps(
            prepare(folder, json.loads((folder / "training_plan.json").read_text(encoding="utf-8")))
        )
    )
