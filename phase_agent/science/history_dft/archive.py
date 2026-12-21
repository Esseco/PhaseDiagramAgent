"""Read curated manifests or explicitly annotated ASE extended XYZ datasets."""

import hashlib
import json
from pathlib import Path


def load_archive(path, *, system_id, protocol_id):
    path = Path(path)
    if path.suffix.lower() not in {".xyz", ".extxyz"}:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    from ase.io import iread
    from ase.calculators.calculator import PropertyNotImplementedError

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    records = []
    for index, atoms in enumerate(iread(path, index=":", format="extxyz")):
        info = dict(atoms.info)
        if info.get("system_id", system_id) != system_id or info.get("protocol_id", protocol_id) != protocol_id:
            raise ValueError(f"history_dataset_scope_mismatch:{index}")
        if info.get("energy_unit", "eV") != "eV" or info.get("forces_unit", "eV/angstrom") != "eV/angstrom":
            raise ValueError(f"history_dataset_units_mismatch:{index}")
        try:
            energy = atoms.get_potential_energy()
            forces = atoms.get_forces()
        except (RuntimeError, PropertyNotImplementedError) as error:
            if "REF_energy" not in info or "REF_forces" not in atoms.arrays:
                raise ValueError(f"history_dataset_labels_missing:{index}") from error
            energy = info["REF_energy"]
            forces = atoms.arrays["REF_forces"]
        identity = info.get("id") or f"extxyz:{digest}:{index}"
        record = {**info, "id": identity, "source_path": str(path.resolve()),
                  "source_record": str(index), "frame": index,
                  "system_id": system_id, "protocol_id": protocol_id,
                  "structure": atoms, "energy": float(energy), "energy_unit": "eV",
                  "forces": forces.tolist(), "forces_unit": "eV/angstrom"}
        records.append(record)
    return {"records": records}
