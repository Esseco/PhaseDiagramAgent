"""Training provenance and geometric validation identities, never inferred errors."""

import hashlib
import json
from pathlib import Path


def geometry_key(record):
    if record.get("structure"):
        from phase_agent.persistence.shared_dft import geometry

        try:
            payload = geometry(record["structure"])
        except (ValueError, TypeError, KeyError, OSError):
            return None
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return record.get("structure_sha256")


def training_snapshot(records, base=None):
    """Preserve inherited training identities when finetuning a previous model."""
    base = base or {}
    return {
        "training_provenance_complete": base.get(
            "training_provenance_complete", not base.get("dataset_version")
        )
        and all(geometry_key(r) for r in records),
        "training_data_ids": sorted(
            set(base.get("training_data_ids") or [])
            | {r["data_id"] for r in records if r.get("data_id")}
        ),
        "training_structure_hashes": sorted(
            set(base.get("training_structure_hashes") or [])
            | {key for r in records if (key := geometry_key(r))}
        ),
    }


def independent_records(state, version):
    model = (state.get("model_registry", {}).get(version) or {}).get("model") or {}
    if (state.get("active_model") or {}).get("version") == version:
        model = state["active_model"]
    from phase_agent.analysis.convergence.training_provenance import model_with_training_provenance

    model = model_with_training_provenance(state, model)
    known = "training_data_ids" in model and "training_structure_hashes" in model
    if (model.get("dataset_version") or state.get("last_trained_dataset_version")) and (
        not known or model.get("training_provenance_complete") is False
    ):
        return {"status": "missing_training_provenance", "records": [], "excluded": []}
    trained_ids = set(model.get("training_data_ids") or [])
    trained_geometry = set(model.get("training_structure_hashes") or [])
    selected, excluded = [], []
    for row in state.get("dft_dataset_records") or []:
        if row.get("model_version") != version or row.get("stage") != "dft_single_point":
            continue
        key = geometry_key(row)
        if (
            row.get("data_id") in trained_ids
            or key in trained_geometry
            or row.get("dft_data_role") == "reference"
            or not key
        ):
            excluded.append(row.get("task_id"))
        else:
            selected.append(row)
    return {"status": "completed", "records": selected, "excluded": excluded}


def _same_prediction(per_atom, total, count, fp32):
    if abs(per_atom - total / count) <= 1e-8:
        return True
    if not fp32:
        return False
    import numpy as np

    # Compare total energies on the model's native grid, never round DFT errors.
    predicted = per_atom * count
    a, b = np.float32(total), np.float32(predicted)
    return bool(
        np.isfinite(a)
        and np.isfinite(b)
        and float(a) == total
        and abs(float(b) - predicted) <= 1e-12
        and np.nextafter(a, b) == b
    )


def ground_state_validation(state, version):
    """Score one verified current prediction per distinct stable geometry, including trained ones."""
    from phase_agent.analysis.feedback.dft_comparison_tables import (
        build_comparison_tables,
        comparison_metrics,
    )

    snapshot = (state.get("phase_diagrams") or {}).get("mlip") or {}
    if snapshot.get("model_version") != version or snapshot.get("status") != "completed":
        return {"fraction": None, "validated": 0, "total": 0}
    stable = [r for r in snapshot.get("entries", []) if r.get("is_stable")]

    # A hull row can carry just a POSCAR digest, while the label also has coordinates.
    # Bind both representations through a verified single-point record.
    def stable_key(row):
        path = row.get("structure_path")
        digest = row.get("structure_sha256")
        if not row.get("structure") and path and digest and Path(path).is_file():
            if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
                return None
            return geometry_key({"structure": path}) or digest
        return geometry_key(row)

    records = [
        r
        for r in state.get("dft_dataset_records") or []
        if r.get("checks_passed") is True
        and r.get("model_version") == version
        and r.get("stage") == "dft_single_point"
    ]
    by_task = {r["task_id"]: stable_key(r) for r in records}
    aliases = {
        r["structure_sha256"]: by_task[r["task_id"]]
        for r in records
        if r.get("structure_sha256") and by_task[r["task_id"]]
    }
    model = state.get("active_model") or {}
    fp32 = model.get("version") == version and model.get("mace_default_dtype") == "float32"
    expected = {}
    for row in stable:
        key = stable_key(row)
        key = aliases.get(key, key)
        try:
            n = sum(map(float, row["composition"].values()))
            energy = float(row["normalized_total_energy"]) if n > 0 else float("nan")
        except (KeyError, TypeError, ValueError, AttributeError, ZeroDivisionError):
            energy, n = float("nan"), 1
        expected.setdefault(key, []).append((energy, n))
    keys = set(expected)
    total = len(stable) if None in keys else len(keys)
    keys.discard(None)
    energies, forces = build_comparison_tables(
        [r for r in records if by_task[r["task_id"]] in keys],
        state.get("dft_mlip_comparisons") or [],
        round_name="ground_state",
    )
    valid = {
        r["task_id"]
        for r in energies
        if r["comparison_status"] == "completed"
        and all(
            _same_prediction(r["mlip_energy_eV_per_atom"], energy, n, fp32)
            for energy, n in expected[by_task[r["task_id"]]]
        )
    }
    # Keep the latest valid pair in ledger order, independent of task name ordering.
    chosen = {by_task[t]: t for t in by_task if t in valid}
    ids = set(chosen.values())
    metrics = comparison_metrics(
        [r for r in energies if r["task_id"] in ids],
        [r for r in forces if r["task_id"] in ids],
        {"model_version": version},
    )
    return {
        "fraction": len(ids) / total if total else None,
        "validated": len(ids),
        "total": total,
        "energy_mae": metrics["energy_per_atom"]["mae"],
        "force_rmse": metrics["forces"]["rmse"],
    }
