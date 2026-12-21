"""Select cumulative accepted records without introducing scientific deduplication."""

from copy import deepcopy

from phase_agent.science.dft.spin_acceptance import spin_standard_passed


HOLDOUT_GEOMETRY_VERSION = 2


def reserved_holdouts(state, *, allow_legacy=False):
    """Keep explicit independent tests and external validation/test frames out of FT and PT."""
    ids, geometries = set(), set()
    for job in (state.get("remote_finetune_jobs") or {}).values():
        if not job.get("activated"):
            continue
        holdout = (job.get("report") or {}).get("independent_holdout") or {}
        ids.update(holdout.get("data_ids") or [])
        geometries.update(holdout.get("geometry_ids") or [])
    for batch in (state.get("relax_mc_batches") or {}).values():
        receipt = (batch.get("external_execution") or {}).get("training_import") or {}
        if receipt and receipt.get("holdout_geometry_version") != HOLDOUT_GEOMETRY_VERSION and not allow_legacy:
            raise ValueError("External FT holdouts require revalidation of the original archive")
        geometries.update(receipt.get("holdout_geometry_ids") or [])
    return ids, geometries


def reserved_record(record, holdouts):
    """A later calculation can relabel the same held-out geometry under a new ID."""
    ids, geometries = holdouts
    if record.get("data_id") in ids:
        return True
    if geometries.intersection(record.get("external_ft_geometry_ids") or []):
        return True
    if not geometries or record.get("structure") is None:
        return False
    from phase_agent.science.training.prepare_mace_finetune import structure_atoms
    from phase_agent.science.training.prepare_pt_replay import split_geometry_id

    atoms = structure_atoms(record["structure"])
    return split_geometry_id(atoms) in geometries


def cumulative_training_records(state):
    from phase_agent.evidence.dft_extrapolation import failed_dft_task_ids

    excluded_tasks = failed_dft_task_ids(state)
    holdouts = reserved_holdouts(state)
    new = state.get("new_dft_records") or []
    new_ids = {r.get("data_id") for r in new if r.get("data_id")}
    rows, seen = [], set()
    for record in [*(state.get("dft_training_records") or []), *new]:
        if record.get("task_id") in excluded_tasks:
            continue
        identity = record.get("data_id")
        if identity and identity in seen:
            continue  # The same ledger record is mirrored in the new-data queue.
        if record.get("checks_passed") is not True or not spin_standard_passed(record):
            continue
        if reserved_record(record, holdouts):
            continue
        row = deepcopy(record)
        row["is_current_round"] = identity in new_ids if identity else record in new
        rows.append(row)
        if identity:
            seen.add(identity)
    return rows


def sampling_references(state):
    """Verified DFT geometries shared by remote FPS and local GS verification."""
    from phase_agent.analysis.convergence.independent_evidence import geometry_key

    held = reserved_holdouts(state)
    seen = set()
    for row in [*(state.get("dft_dataset_records") or []), *cumulative_training_records(state)]:
        # Dataset mirrors bypass cumulative_training_records. Apply the same
        # external-label gate before accepting either source as an FPS center.
        if row.get("dft_data_role") == "external_ft_train" and (
            row.get("external_ft_spin_version") != 1 or not spin_standard_passed(row)
        ):
            continue
        if not (
            row.get("status") == "completed"
            and row.get("checks_passed") is True
            and row.get("converged") is True
            and (row.get("final_frame_valid") is True or (
                row.get("dft_data_role") == "external_ft_train" and row.get("source_sha256")
                and "final_frame_valid" not in row
            ))
            and row.get("training_ready") is True
            and isinstance(row.get("structure"), dict)
            and not reserved_record(row, held)
        ):
            continue
        key = geometry_key(row)
        if key and key not in seen:
            seen.add(key)
            yield row
