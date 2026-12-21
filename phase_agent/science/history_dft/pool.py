"""Normalize a curated history manifest and freeze source-grouped data partitions."""

from collections import Counter, defaultdict
from collections.abc import Mapping
from copy import deepcopy

import numpy as np
from ase import Atoms
from ase.stress import voigt_6_to_full_3x3_stress

from phase_agent.persistence.shared_dft import digest
from phase_agent.science.training.prepare_main_model import split_for_training
from phase_agent.science.training.prepare_pt_replay import split_geometry_id

SPLITS = ("train", "valid", "test")
SOURCE_FIELDS = (
    "id",
    "source_path",
    "source_group",
    "source_record",
    "task_id",
    "frame",
    "trajectory_id",
    "near_group",
    "split",
)


def _source(row):
    return {name: row[name] for name in SOURCE_FIELDS if type(row.get(name)) in (str, int)}


def _array(value, shape, field):
    values = np.asarray(value, dtype=float)
    if values.shape != shape or not np.isfinite(values).all():
        raise ValueError(f"invalid {field}")
    return values + 0.0


def _structure(value):
    if isinstance(value, Atoms):
        atoms = value.copy()
    else:
        from pymatgen.core import Structure
        from pymatgen.io.ase import AseAtomsAdaptor

        if not isinstance(value, Mapping):
            raise ValueError("structure must be ASE Atoms or a pymatgen Structure dictionary")
        atoms = AseAtomsAdaptor.get_atoms(Structure.from_dict(value))
    if (
        not len(atoms)
        or not atoms.pbc.all()
        or not np.isfinite(atoms.cell.array).all()
        or atoms.cell.rank != 3
        or not np.isfinite(atoms.positions).all()
        or abs(np.linalg.det(atoms.cell.array)) < 1e-9
    ):
        raise ValueError("a finite three-dimensional periodic structure is required")
    return atoms


def _site_labels(atoms, forces, moments):
    """Compare per-site labels in the same periodic origin and atom order."""
    scaled = atoms.get_scaled_positions(wrap=True)
    elements, counts = np.unique(atoms.numbers, return_counts=True)
    anchors = scaled[atoms.numbers == elements[counts.argmin()]]
    labels = forces
    if moments is not None:
        labels = np.column_stack((labels, moments))
    if atoms.has("initial_magmoms"):
        labels = np.column_stack((labels, atoms.get_initial_magnetic_moments()))

    def order(origin):
        sites = np.column_stack((atoms.numbers, ((scaled - origin) % 1).round(7) % 1))
        indices = np.lexsort(sites.T[::-1])
        return (sites[indices].tolist(), (labels[indices] + 0.0).tolist())

    return min(map(order, anchors))[1]


def _normalize(raw, system_id, protocol_id):
    from phase_agent.science.dft.spin_acceptance import spin_standard_passed

    for key in (
        "id",
        "source_path",
        "source_group",
        "task_id",
        "system_id",
        "protocol_id",
        "phase",
    ):
        if not isinstance(raw.get(key), str) or not raw[key].strip():
            raise ValueError(f"missing {key}")
    for key in ("source_record", "trajectory_id", "near_group"):
        if raw.get(key) is not None and (not isinstance(raw[key], str) or not raw[key].strip()):
            raise ValueError(f"invalid {key}")
    if type(raw.get("frame")) is not int or raw["frame"] < 0:
        raise ValueError("frame must be a nonnegative integer")
    if raw["system_id"] != system_id or raw["protocol_id"] != protocol_id:
        raise ValueError("system or DFT protocol mismatch")
    if (
        raw.get("status") != "completed"
        or raw.get("converged") is not True
        or raw.get("checks_passed") is not True
        or raw.get("training_ready") is False
    ):
        raise ValueError("DFT labels failed the completion or quality requirements")
    if raw.get("energy_unit") != "eV" or raw.get("forces_unit") != "eV/angstrom":
        raise ValueError("DFT labels require total energy in eV and forces in eV/angstrom")
    atoms = _structure(raw.get("structure"))
    energy = float(raw.get("energy"))
    if not np.isfinite(energy) or isinstance(raw["energy"], bool):
        raise ValueError("invalid energy")
    forces = _array(raw.get("forces"), (len(atoms), 3), "forces")
    raw_moments = raw.get("magnetic_moments")
    moments = raw_moments.get("moments") if isinstance(raw_moments, Mapping) else raw_moments
    magnetic = dict(raw_moments) if isinstance(raw_moments, Mapping) else {}
    magnetic["elements"] = sorted(set(atoms.get_chemical_symbols()))
    if moments is not None:
        moments = _array(moments, (len(atoms),), "magnetic moments")
        magnetic["moments"] = moments.tolist()
    if atoms.has("initial_magmoms") and not np.isfinite(atoms.get_initial_magnetic_moments()).all():
        raise ValueError("invalid initial magnetic moments")
    outputs = raw.get("outputs") or {}
    spin = raw.get("spin_state_check") or outputs.get("spin_state_check") or {}
    if not spin_standard_passed(
        {**raw, "outputs": {}, "spin_state_check": spin, "magnetic_moments": magnetic}
    ):
        raise ValueError("DFT spin standard not passed")
    stress = raw.get("stress")
    if stress is not None:
        if raw.get("stress_unit") != "eV/angstrom^3":
            raise ValueError("stress requires eV/angstrom^3")
        stress = np.asarray(stress, dtype=float)
        if stress.shape == (6,):
            stress = voigt_6_to_full_3x3_stress(stress)
        elif stress.shape == (9,):
            stress = stress.reshape(3, 3)
        stress = _array(stress, (3, 3), "stress")
    label_hash = digest(
        {
            "energy": energy + 0.0,
            "sites": _site_labels(atoms, forces, moments),
            "moments_present": moments is not None,
            "initial_moments_present": atoms.has("initial_magmoms"),
            "stress": None if stress is None else stress.tolist(),
            "phase": raw["phase"],
            "magnetic_state": raw.get("magnetic_state"),
        }
    )
    record = deepcopy({key: value for key, value in raw.items() if key != "structure"})
    return {
        **record,
        "spin_state_check": spin,
        "structure": atoms,
        "energy": energy,
        "forces": forces.tolist(),
        "stress": None if stress is None else stress.tolist(),
        "magnetic_moments": magnetic,
        "geometry_id": split_geometry_id(atoms),
        "label_hash": label_hash,
        "structure_id": raw["id"],
        "original_source_group": raw["source_group"],
    }


def _source_key(row, undifferentiated_paths):
    path = row["source_path"]
    return path, None if path in undifferentiated_paths else row.get("source_record")


def _source_families(rows, undifferentiated_paths):
    """Join all source relationships before collapsing duplicate geometries."""
    parent = {row["id"]: row["id"] for row in rows}

    def root(key):
        while key != parent[key]:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    seen = {}
    for row in rows:
        key = row["id"]
        relationships = [
            ("path", *_source_key(row, undifferentiated_paths)),
            ("group", row["source_group"]),
            ("structure", row["geometry_id"]),
        ]
        relationships.extend(
            (name, row[name]) for name in ("trajectory_id", "near_group") if row.get(name)
        )
        for rel in relationships:
            a, b = sorted((root(key), root(seen.setdefault(rel, key))))
            parent[b] = a
    return {key: root(key) for key in parent}


def build_pool(records, *, system_id, protocol_id, seed=2026):
    """Freeze an offline pool from explicitly reviewed and unit-normalized DFT records."""
    if not all(isinstance(value, str) and value.strip() for value in (system_id, protocol_id)):
        raise ValueError("system_id and protocol_id are required")
    records = list(records)
    counts = Counter(
        record["id"]
        for record in records
        if isinstance(record, dict) and isinstance(record.get("id"), str)
    )
    accepted, rejected = [], []
    for raw in records:
        if not isinstance(raw, dict):
            rejected.append({"reason": "invalid manifest row"})
            continue
        try:
            row = _normalize(raw, system_id, protocol_id)
            if counts[row["id"]] > 1:
                raise ValueError("duplicate manifest id")
            accepted.append(row)
        except (
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            IndexError,
            OverflowError,
        ) as error:
            rejected.append({**_source(raw), "reason": str(error)})

    accepted.sort(key=lambda row: row["id"])
    undifferentiated_paths = {
        row["source_path"] for row in accepted if not row.get("source_record")
    }
    families = _source_families(accepted, undifferentiated_paths)
    by_frame = defaultdict(set)
    for row in accepted:
        key = (*_source_key(row, undifferentiated_paths), row["frame"])
        by_frame[key].add(row["geometry_id"])
    conflicting_geometries = {
        geometry
        for geometries in by_frame.values()
        if len(geometries) > 1
        for geometry in geometries
    }
    by_geometry = defaultdict(list)
    for row in accepted:
        if row["geometry_id"] in conflicting_geometries:
            rejected.append(
                {**_source(row), "reason": "conflicting geometries for the same source frame"}
            )
        else:
            by_geometry[row["geometry_id"]].append(row)
    clean = []
    for rows in by_geometry.values():
        if len({row["label_hash"] for row in rows}) > 1:
            rejected.extend(
                {**_source(row), "reason": "conflicting labels or phases for equivalent geometry"}
                for row in rows
            )
            continue
        canonical = rows[0]
        canonical["aliases"] = [_source(other) for other in rows[1:]]
        canonical["source_group"] = families[canonical["id"]]
        clean.append(canonical)

    result = {split: [] for split in SPLITS}
    try:
        partitions, bad = split_for_training(clean, {"group_keys": ["source_group"], "seed": seed})
        if bad:
            raise ValueError(f"{len(bad)} rows failed the training label gate: {bad[0]['reason']}")
        for split in SPLITS:
            for _, _, row in partitions[split]:
                for source in (row, *row["aliases"]):
                    if source.get("split", split) != split:
                        raise ValueError("declared split conflicts with frozen source groups")
        for split in SPLITS:
            result[split] = sorted((row for _, _, row in partitions[split]), key=lambda r: r["id"])
    except ValueError as error:
        result["blocked_reason"] = str(error)
        rejected.extend(
            {
                **_source(row),
                "aliases": row["aliases"],
                "reason": "usable labels but no independent train/valid/test split",
            }
            for row in clean
        )
    result["rejected"] = sorted(
        rejected, key=lambda row: (str(row.get("id")), str(row.get("source_path")), row["reason"])
    )
    result["fingerprint"] = digest(
        {
            "system": system_id,
            "protocol": protocol_id,
            "seed": seed,
            "partitions": {
                split: [
                    {
                        **_source(row),
                        "original_source_group": row["original_source_group"],
                        "geometry": row["geometry_id"],
                        "numbers": row["structure"].numbers.tolist(),
                        "cell": row["structure"].cell.array.tolist(),
                        "positions": row["structure"].positions.tolist(),
                        "labels": row["label_hash"],
                        "aliases": row["aliases"],
                    }
                    for row in result[split]
                ]
                for split in SPLITS
            },
        }
    )
    return result
