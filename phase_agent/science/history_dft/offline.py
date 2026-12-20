"""Separate offline batches. No labels, holdouts or formal epochs enter selection."""

from collections import defaultdict
from math import isfinite

import numpy as np

from phase_agent.science.qbc.remote_dft_sampling import select_weighted_kmeans_pp


def stratum(row):
    return row["phase"], row["structure"].get_chemical_formula(empirical=True)


def provenance(row):
    return {
        key: row[key]
        for key in (
            "id",
            "geometry_id",
            "source_path",
            "task_id",
            "frame",
            "source_group",
            "trajectory_id",
            "source_record",
            "original_source_group",
            "aliases",
            "phase",
            "protocol_id",
            "system_id",
        )
        if key in row
    }


def describe(encoder, atoms):
    data = encoder.describe(atoms)
    if data["version"] != encoder.version:
        raise ValueError("feature_version_mismatch")
    return data


def _representatives(rows, features):
    from mlip_kit.al.samplers import DIRECTSampler

    # Run DIRECT within exact composition/phase strata. Never fill a batch
    # with arbitrary points from one large cluster just to exhaust budget.
    groups = defaultdict(dict)
    for key, row in rows.items():
        groups[stratum(row)][key] = features[key]
    queues, coverage = {}, []
    for (phase, formula), vectors in sorted(groups.items()):
        first = next(iter(vectors))
        if all(np.array_equal(v, vectors[first]) for v in vectors.values()):
            reps = [first]
        else:
            reps = DIRECTSampler().select(vectors).selected_ids
        queues[phase, formula] = list(reps)
        coverage.append(
            dict(
                phase=phase,
                formula=formula,
                frames=len(vectors),
                clusters=len(reps),
                sources=len({rows[k]["source_group"] for k in vectors}),
            )
        )
    return queues, coverage


def _first_batch(rows, queues, budget):
    picked, sources, phases = [], set(), set()
    while queues and len(picked) < budget:
        active = set(queues)
        while active:
            group = min(active, key=lambda g: (g[0] in phases, g))
            active.remove(group)
            keys = queues[group]
            key = next((k for k in keys if rows[k]["source_group"] not in sources), keys[0])
            keys.remove(key)
            picked.append(key)
            sources.add(rows[key]["source_group"])
            phases.add(group[0])
            if not keys:
                del queues[group]
            if len(picked) == budget:
                break
    return picked


def offline_batch(pool, encoder, *, budget, previous=None, weights=None, targets=(), priority_ids=(), distance_power=2.0):
    """Previous is the prior preview report, never a claim of completed training."""
    if type(budget) is not int or budget < 1:
        raise ValueError("positive integer budget required")
    rows = {r["id"]: r for r in sorted(pool["train"], key=lambda r: r["id"])}
    if not rows:
        raise ValueError(pool.get("blocked_reason") or "no eligible training rows")
    previous = {} if previous is None else previous
    if previous and (
        previous.get("pool_version") != pool["fingerprint"]
        or previous.get("feature_version") != encoder.version
    ):
        raise ValueError("frozen_pool_or_feature_version_changed")
    centers = list(previous.get("cumulative_ids", []))
    if len(set(centers)) != len(centers) or set(centers) - rows.keys():
        raise ValueError("invalid previous training candidates")
    if previous and (
        not centers
        or type(previous.get("offline_round")) is not int
        or previous["offline_round"] < 1
    ):
        raise ValueError("invalid previous offline batch")
    weights = {} if weights is None else weights
    if set(weights) - rows.keys() or any(
        type(w) not in (int, float) or not isfinite(w) or w < 0 for w in weights.values()
    ):
        raise ValueError("weights must be finite, nonnegative and training-only")
    if weights and not centers:
        raise ValueError("first batch uses DIRECT without weights")
    if (not isinstance(priority_ids, (list, tuple)) or len(set(priority_ids)) != len(priority_ids)
        or set(priority_ids) - rows.keys() or set(priority_ids) & set(centers)):
        raise ValueError("invalid priority training candidates")
    priority = list(priority_ids[:budget])
    features = {k: describe(encoder, r["structure"])["global"] for k, r in rows.items()}
    available = {stratum(r) for r in rows.values()}
    gaps = [
        {"phase": t["phase"], "formula": t["formula"]}
        for t in targets
        if (t["phase"], t["formula"]) not in available
    ]
    if not centers:
        available_rows = {k: row for k, row in rows.items() if k not in priority}
        queues, coverage = _representatives(rows, features)
        queues = {group: [key for key in keys if key not in priority] for group, keys in queues.items()}
        queues = {group: keys for group, keys in queues.items() if keys}
        picked = priority + _first_batch(available_rows, queues, budget - len(priority)) if len(priority) < budget else priority
        method = "direct"
    else:
        coverage = previous["coverage"]
        method = "weighted_kmeans_pp_fps"
        seen = {features[k].tobytes() for k in centers + priority}
        candidates = []
        for k in sorted(rows, key=lambda k: -weights.get(k, 1.0)):
            signature = features[k].tobytes()
            if signature not in seen:
                candidates.append(k)
                seen.add(signature)
        indices = (
            select_weighted_kmeans_pp(
                np.asarray([features[k] for k in candidates]),
                np.asarray([weights.get(k, 1.0) for k in candidates]),
                reference_features=np.asarray([features[k] for k in centers + priority]),
                n_select=budget - len(priority),
                fps=True,
                distance_power=distance_power,
            )
            if candidates and len(priority) < budget
            else []
        )
        picked = priority + [candidates[i] for i in indices]
    return dict(
        mode="preview_only",
        method=method,
        distance_power=distance_power if method == "weighted_kmeans_pp_fps" else None,
        pool_version=pool["fingerprint"],
        feature_version=encoder.version,
        offline_round=previous.get("offline_round", 0) + 1,
        selected=[provenance(rows[k]) for k in picked],
        cumulative_ids=centers + picked,
        coverage=coverage,
        uncovered_targets=gaps,
        budget=budget,
        remaining=len(rows) - len(centers) - len(picked),
    )


def training_records(pool, batch):
    """Resolve selected identities to their own immutable, labelled structures."""
    from copy import deepcopy
    from pymatgen.io.ase import AseAtomsAdaptor

    if pool.get("blocked_reason") or batch.get("pool_version") != pool["fingerprint"]:
        raise ValueError("history_pool_changed_or_unavailable")
    selected = batch.get("cumulative_ids")
    rows = {row["id"]: row for row in pool["train"]}
    if (
        not isinstance(selected, list)
        or not selected
        or any(not isinstance(key, str) or key not in rows for key in selected)
        or len(set(selected)) != len(selected)
    ):
        raise ValueError("history_training_ids_invalid")
    result = []
    for key in selected:
        row = deepcopy(rows[key])
        row["structure"] = AseAtomsAdaptor.get_structure(row["structure"]).as_dict()
        row.update(
            data_id="history:" + pool["fingerprint"] + ":" + key,
            is_current_round=False,
            dft_data_role="historical_training",
            history_pool_version=pool["fingerprint"],
            history_record_id=key,
        )
        result.append(row)
    return result


def add_to_training_partition(pool, batch, partition, settings):
    """Append historic training frames while preserving existing split membership."""
    from copy import deepcopy
    from phase_agent.science.training.prepare_mace_finetune import accepted_rows
    from phase_agent.science.training.prepare_pt_replay import split_geometry_id

    splits, rejected = partition
    if set(splits) != {"train", "valid", "test"}:
        raise ValueError("history_training_partition_invalid")
    selected = training_records(pool, batch)
    rows, invalid = accepted_rows(selected, {**settings, "group_keys": ["source_group"]})
    if invalid or len(rows) != len(selected):
        raise ValueError("history_training_labels_invalid")
    from pymatgen.io.ase import AseAtomsAdaptor

    reserved = {
        row["geometry_id"] for split in ("valid", "test") for row in pool[split]
    }
    for split in ("train", "valid", "test"):
        for _, atoms, _ in splits[split]:
            if split_geometry_id(atoms) in reserved:
                raise ValueError("history_holdout_overlaps_project_data")
    held_out = {
        split_geometry_id(atoms)
        for split in ("valid", "test")
        for _, atoms, _ in splits[split]
    }
    known_train = {split_geometry_id(atoms) for _, atoms, _ in splits["train"]}
    for _, atoms, _ in rows:
        identity = split_geometry_id(atoms)
        if identity in held_out or identity in known_train:
            raise ValueError("history_training_overlaps_project_data")
        known_train.add(identity)
    # Check the original holdout structures too, including alternate cell representations.
    from phase_agent.science.training.training_preflight_selection import structure_conflicts

    project_rows = [row for split in splits.values() for _, _, row in split]
    source_fields = ("source_path", "source_group", "trajectory_id", "near_group", "task_id")
    reserved_sources = {
        (key, source[key]) for split in ("valid", "test") for row in pool[split]
        for source in (row, *row.get("aliases", [])) for key in source_fields if source.get(key)
    }
    reserved_sources.update(("source_group", row["original_source_group"])
                            for split in ("valid", "test") for row in pool[split])
    if any((key, source[key]) in reserved_sources for row in project_rows
           for source in (row, *row.get("aliases", [])) for key in source_fields if source.get(key)):
        raise ValueError("history_holdout_source_overlaps_project_data")
    selected_sources = {
        (key, source[key]) for row in selected for source in (row, *row.get("aliases", []))
        for key in source_fields if source.get(key)
    }
    selected_sources.update(("source_group", row["original_source_group"]) for row in selected)
    project_holdout = [row for name in ("valid", "test") for _, _, row in splits[name]]
    if any((key, source[key]) in selected_sources for row in project_holdout
           for source in (row, *row.get("aliases", [])) for key in source_fields if source.get(key)):
        raise ValueError("history_training_source_overlaps_project_holdout")
    holdout_rows = [
        {**row, "data_id": "history-holdout:" + row["id"],
         "structure": AseAtomsAdaptor.get_structure(row["structure"]).as_dict()}
        for split in ("valid", "test") for row in pool[split]
    ]
    if project_rows and structure_conflicts(project_rows, holdout_rows):
        raise ValueError("history_holdout_overlaps_project_data")
    if project_rows and structure_conflicts(selected, project_rows):
        raise ValueError("history_training_overlaps_project_data")
    updated = deepcopy(splits)
    updated["train"].extend(rows)
    return updated, deepcopy(rejected)


def history_only_partition(pool, batch, settings, *, project_records=()):
    """Use training-side selections and two monitoring groups, reserving final test."""
    from copy import deepcopy
    from pymatgen.io.ase import AseAtomsAdaptor
    from phase_agent.science.training.prepare_mace_finetune import accepted_rows

    if project_records:
        project, rejected_project = accepted_rows(project_records, settings)
        split, rejected_project = add_to_training_partition(
            pool, batch, ({"train": project, "valid": [], "test": []}, rejected_project), settings
        )
    else:
        selected = training_records(pool, batch)
        training, rejected = accepted_rows(selected, {**settings, "group_keys": ["source_group"]})
        if rejected or len(training) != len(selected):
            raise ValueError("history_training_labels_invalid")
        split, rejected_project = {"train": training}, []
    grouped = defaultdict(list)
    for row in pool["valid"]:
        grouped[row["source_group"]].append(row)
    if len(grouped) < 2:
        raise ValueError("history_monitor_requires_two_independent_groups")
    groups = sorted(grouped)
    monitors = {"valid": [], "test": []}
    for i, group in enumerate(groups):
        target = "valid" if i % 2 == 0 else "test"
        for original in grouped[group]:
            row = deepcopy(original)
            row["structure"] = AseAtomsAdaptor.get_structure(row["structure"]).as_dict()
            row.update(data_id="history-monitor:" + pool["fingerprint"] + ":" + row["id"],
                       is_current_round=False, dft_data_role="historical_monitor")
            monitors[target].append(row)
    for name, records in monitors.items():
        split[name], rejected = accepted_rows(records, {**settings, "group_keys": ["source_group"]})
        if rejected or len(split[name]) != len(records):
            raise ValueError("history_training_labels_invalid")
    elements = {z for _, atoms, _ in split["train"] for z in atoms.numbers}
    if any(z not in elements for name in ("valid", "test") for _, atoms, _ in split[name] for z in atoms.numbers):
        raise ValueError("history_training_missing_monitor_elements")
    return split, rejected_project
