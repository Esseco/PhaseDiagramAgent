"""Publish 0 K DFT stability by composition independently of charge-discharge plots."""

import csv
from copy import deepcopy
from math import isfinite

from phase_agent.analysis.feedback.versioned_products import (
    digest,
    publication_status,
    publish_bundle,
)
from phase_agent.analysis.phase.mp_global_ehull import build_global_dft_hull, reference_entries
from phase_agent.evidence.model_epoch import model_epoch


KIND = "thermodynamic_stability"
COMPOSITIONS = "composition_ehull.csv"


def _same_parameters(task, expected):
    actual = task.get("parameters") or {}
    if actual == expected:
        return True
    # Selection may replace only the static electronic stopping tolerance.
    rate = ((actual.get("incar_settings") or {}).get("static") or {}).get("EDIFF_PER_ATOM")
    if (
        task.get("stage") != "dft_single_point"
        or type(rate) not in (float, int)
        or not isfinite(rate)
        or rate <= 0
    ):
        return False
    allowed = deepcopy(expected)
    static = allowed.setdefault("incar_settings", {}).setdefault("static", {})
    static.pop("EDIFF", None)
    static["EDIFF_PER_ATOM"] = rate
    return actual == allowed


def _project_candidates(state, protocol, elements):
    from phase_agent.evidence.dft_extrapolation import failed_dft_task_ids
    from phase_agent.science.dft.spin_acceptance import spin_standard_passed

    tasks = {row.get("task_id"): row for row in state.get("tasks") or []}
    failed = failed_dft_task_ids(state)
    selected = []
    for row in state.get("dft_dataset_records") or []:
        task = tasks.get(row.get("task_id")) or {}
        comp, energy = row.get("composition") or {}, row.get("energy")
        if (
            row.get("task_id") in failed
            or row.get("stage") not in {"dft_relax", "dft_single_point"}
            or task.get("mp_reference_id")
            or task.get("status") != "completed"
            or row.get("status") != "completed"
            or row.get("converged") is not True
            or row.get("checks_passed") is not True
            or not spin_standard_passed(row)
            or task.get("config_version") != state.get("confirmed_config_version")
            or not task.get("config_version")
            or not _same_parameters(task, protocol["dft_parameters"])
            or not comp
            or not set(comp).issubset(elements)
            or row.get("energy_unit") != "eV"
            or type(energy) not in (float, int)
            or not isfinite(energy)
        ):
            continue
        selected.append(
            {
                key: row.get(key)
                for key in ("task_id", "structure_id", "composition", "energy", "stage")
            }
        )
    return sorted(selected, key=lambda row: str(row["task_id"]))


def publish_thermodynamic_stability(state, root):
    """Evaluate compositions against the full approved chemical space."""
    config = state.get("confirmed_config") or {}
    options = config.get("mp_competing_phases") or {}
    scope = state.get("mp_competing_reference_scope") or {}
    if not scope and not options.get("protocol_id"):
        return None
    version = state.get("active_model_version")
    epoch = model_epoch(state, version)

    def pending(reason, **details):
        return publication_status(
            root, KIND, version, epoch, status="not_ready", reason=reason, **details
        )

    elements = scope.get("elements") or []
    references, status = reference_entries(state, config, elements)
    if status["status"] != "ready":
        return pending(status["status"], reference_scope=status)
    if len(elements) < 2 or status.get("max_arity") != len(elements):
        return pending("full_chemical_space_reference_scope_required", reference_scope=status)
    if not epoch:
        return pending("current_epoch_unknown", reference_scope=status)
    candidates = _project_candidates(state, scope["protocol"], elements)
    if not candidates:
        return pending("no_compatible_project_dft_results", reference_scope=status)

    def build(folder):
        diagram, matched, hull_status = build_global_dft_hull(candidates, references)
        if diagram is None:
            raise ValueError(hull_status)
        if {str(element) for element in diagram.elements} != set(elements):
            raise ValueError("element_reference_missing")
        _write_ehull(folder / COMPOSITIONS, diagram, matched)

    try:
        return publish_bundle(
            root,
            kind=KIND,
            epoch=epoch,
            model=version,
            identity={
                "input_digest": digest([scope["protocol"], references, candidates]),
                "table_rule": 1,
            },
            required=(COMPOSITIONS,),
            build=build,
        )
    except (OSError, TypeError, ValueError, RuntimeError) as error:
        return pending(str(error), reference_scope=status)


def _write_ehull(path, diagram, matched):
    best = {}
    for _, entry in matched:
        formula = entry.composition.reduced_formula
        if formula not in best or entry.energy_per_atom < best[formula].energy_per_atom:
            best[formula] = entry
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["composition", "global_ehull_eV_per_atom"])
        for formula, entry in sorted(best.items()):
            writer.writerow([formula, max(0.0, float(diagram.get_e_above_hull(entry)))])
