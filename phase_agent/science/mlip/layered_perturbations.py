"""Layered-oxide perturbation policy and portable frame identities."""

import json
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read, write
from mlip_kit.al.generators.perturb import PerturbGenerator, _is_valid_geometry

CELL_STRAIN = (0.01, 0.01, 0.02)
DISPLACEMENT = {"Na": 0.12, "Li": 0.12, "O": 0.08, "TM": 0.05}


def valid_geometry(atoms, reference_volume, min_distance_A, volume_ratio):
    return _is_valid_geometry(atoms, reference_volume, min_distance_A, volume_ratio)


def perturb_layered_oxide_structure(
    structure,
    output_dir,
    *,
    frames_per_parent=36,
    seed=42,
    min_distance_A=1.0,
    volume_ratio=(0.75, 1.25),
    metadata=None,
):
    if type(frames_per_parent) is not int or frames_per_parent < 1:
        raise ValueError("frames_per_parent must be a positive integer")
    if (
        isinstance(min_distance_A, bool)
        or not np.isfinite(min_distance_A)
        or min_distance_A <= 0
        or len(volume_ratio) != 2
        or not np.isfinite(volume_ratio).all()
        or not 0 < volume_ratio[0] <= 1 <= volume_ratio[1]
    ):
        raise ValueError("invalid geometry filter parameters")
    base = structure if isinstance(structure, Atoms) else read(structure, index=0)
    if not len(base) or not base.pbc.all() or abs(base.get_volume()) <= 0:
        raise ValueError("input structure must have atoms and a periodic nonzero cell")
    reference_volume = abs(float(base.get_volume()))
    if not valid_geometry(base, reference_volume, min_distance_A, volume_ratio):
        raise ValueError("input structure fails geometry filter")
    root = Path(output_dir)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"output directory is not empty: {root}")
    root.mkdir(parents=True, exist_ok=True)

    generator = PerturbGenerator(
        cell_strain=CELL_STRAIN,
        atom_displacement={
            "Na": DISPLACEMENT["Na"],
            "Li": DISPLACEMENT["Li"],
            **dict.fromkeys(("O", "F", "S", "Se"), DISPLACEMENT["O"]),
            "default": DISPLACEMENT["TM"],
        },
    )
    rng = np.random.default_rng(seed)
    frames = [base.copy()]
    identities = [dict(perturbation_index=0, **(metadata or {}))]
    # Keep attempt indices and the fixed draw budget so rejected geometries can
    # be audited and historical seeds reproduce the same candidate sequence.
    for index in range(1, frames_per_parent):
        trial = base.copy()
        trial.set_cell(base.cell @ np.diag(generator._strain_vector(rng)), scale_atoms=True)
        for atom_index, symbol in enumerate(trial.get_chemical_symbols()):
            trial.positions[atom_index] += rng.normal(0.0, generator._disp_sigma(symbol), 3)
        if valid_geometry(trial, reference_volume, min_distance_A, volume_ratio):
            frames.append(trial)
            identities.append(dict(perturbation_index=index, **(metadata or {})))

    structure_path = root / "structures.extxyz"
    write(structure_path, frames, format="extxyz")
    manifest_path = root / "manifest.json"
    manifest = {
        "schema": "layered-oxide-perturbation-v1",
        "n_frames": len(frames),
        "metadata": dict(metadata or {}),
        "parameters": {
            "frames_per_parent": frames_per_parent,
            "cell_scale_fraction": dict(zip("abc", CELL_STRAIN)),
            "atom_displacement_A": DISPLACEMENT,
            "seed": int(seed),
            "min_distance_A": float(min_distance_A),
            "volume_ratio": list(volume_ratio),
        },
        "structures": str(structure_path),
        "identities": identities,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf8")
    return {"manifest": str(manifest_path), "structures": str(structure_path), "n_frames": len(frames)}

