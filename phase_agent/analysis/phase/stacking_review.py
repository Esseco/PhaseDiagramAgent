"""Re-evaluate saved MLIP slab geometry without rewriting frozen results or approvals."""

from collections import Counter
import csv
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from phase_agent.analysis.phase.phase_boundary import outside_phase_boundary, phase_boundary_rule
from phase_agent.analysis.phase.update_phase_diagram import _build_snapshot
from phase_agent.evidence.model_epoch import model_epoch
from phase_agent.science.structures.identify_layered_phase_fast import (
    STACKING_ADAPTER_SHA256,
    STACKING_REGISTRY_SHA256,
    STACKING_VERSION,
    identify_layered_phase_fast,
)
from phase_agent.tools.step_runner.file_protocol import write_json


def reclassify(snapshot, rule):
    from pymatgen.core import Structure
    from pymatgen.io.vasp import Poscar

    kept, audit, times = [], [], []
    for row in snapshot["entries"]:
        if row.get("structure") is not None:
            # Covered by the verified indexed state digest.
            structure = Structure.from_dict(row["structure"])
        else:
            raw = Path(row["structure_path"]).read_bytes()
            if sha256(raw).hexdigest() != row["structure_sha256"]:
                raise ValueError("Changed structure: " + row["record_id"])
            structure = Poscar.from_str(raw.decode("utf-8")).structure
        if structure.composition.get_el_amt_dict() != row["composition"]:
            raise ValueError("Composition mismatch: " + row["record_id"])
        start = perf_counter()
        detected = identify_layered_phase_fast(structure)
        times.append((perf_counter() - start) * 1000)
        phase = detected["phase"]
        reason = detected["reason"]
        updated = dict(
            row, phase=phase, phase_identification_status="identified", unidentified_valid=False
        )
        if not reason and outside_phase_boundary(updated, rule):
            reason = "outside_boundary"
        if not reason:
            kept.append(updated)
        audit.append(
            dict(
                record_id=row["record_id"],
                model=row["source_version"],
                x=row["x_Na_per_O2"],
                source=row.get("source_phase"),
                previous=row["phase"],
                observed=phase,
                disposition=reason or "included",
                was_stable=row["is_stable"],
                sha256=row["structure_sha256"],
            )
        )
    return kept, audit, times


def _render(folder, state, old, records, title):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from mat_core.struct.phasediagram import plot_phase_diagram
    from phase_agent.analysis.phase.export_phase_diagram_csv import export_phase_diagram_csv
    from phase_agent.analysis.phase.voltage_curve import write_voltage_outputs
    from phase_agent.analysis.phase.ehull_plot import write_ehull_plot

    hull = _build_snapshot(
        "mlip",
        records,
        [],
        old["energy_basis"],
        old["version"],
        phase_rule=phase_boundary_rule(state),
    )
    if hull["status"] != "completed":
        raise ValueError(str(hull.get("error") or hull.get("reason")))
    entries = hull["entries"]
    domain = lambda rows: (min(r["x_Na_per_O2"] for r in rows), max(r["x_Na_per_O2"] for r in rows))
    if domain(entries) != domain(old["entries"]):
        raise ValueError("Review would drop a composition endpoint")
    model = state["active_model_version"]
    versions = sorted({r["source_version"] for r in entries})
    epoch = model_epoch(state, model)
    hull.update(
        epoch=epoch,
        model_version=model,
        source_model_versions=versions,
        mixed_model_versions=len(versions) > 1,
        stacking_rule=STACKING_VERSION,
    )
    folder.mkdir(exist_ok=True)
    export_phase_diagram_csv(hull, folder / "phase_diagram.csv")
    fig = Figure(figsize=(7.2, 5), constrained_layout=True)
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    plot_phase_diagram(
        [r["x_Na_per_O2"] for r in entries],
        [1000 * r["eform_per_O2"] for r in entries],
        [r["phase"] for r in entries],
        [r["is_stable"] for r in entries],
        phase_hulls=True,
        unstable_alpha=0.55,
        ylabel="Formation energy (meV/O2)",
        ax=ax,
    )
    ax.set_title(f"{epoch}   /   {title}   /   stacking review", fontsize=12)
    fig.savefig(folder / "main.png", dpi=220)
    write_ehull_plot(folder, epoch, model, hull["version"])
    write_voltage_outputs(
        hull,
        state,
        folder / "voltage_curve.png",
        folder / "voltage_curve.csv",
        folder / "voltage_curve_status.json",
    )
    return dict(
        version=hull["version"],
        included=len(entries),
        models=versions,
        stable=[r["record_id"] for r in entries if r["is_stable"]],
    )


def _write_assignments(folder, audit):
    with (folder / "assignments.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(audit[0]))
        writer.writeheader()
        writer.writerows(audit)


def publish(control, expected):
    import numpy as np
    from phase_agent.analysis.phase.phase_boundary import assert_snapshot_boundary
    from phase_agent.evidence.model_diagram_scope import active_model_diagram
    from phase_agent.persistence.state.field_index import open_indexed_state
    from phase_agent.runtime.phase_diagram_chat import _current_snapshot

    index = open_indexed_state(control.state_path)
    if index is None:
        raise ValueError("Verified state index required")
    index.verify(strong=True)
    state = {
        k: index[k]
        for k in (
            "active_model_version",
            "upload_layout",
            "phase_diagrams",
            "confirmed_config",
            "tasks",
            "analysis_output_directory",
        )
    }
    for name in ("relax_mc_batches", "phase_diagrams_by_model", "model_refresh"):
        state[name] = index.get(name, {})
    snapshot = _current_snapshot(state, "mlip")
    model = state["active_model_version"]
    epoch = model_epoch(state, model)
    if not epoch or expected != snapshot.get("version") or snapshot.get("status") != "completed":
        raise ValueError("Review requires the expected complete model hull")
    active = active_model_diagram(state, fallback=snapshot)
    if active.get("status") != "completed" or not active.get("entries"):
        raise ValueError("Review requires a complete current-model hull")
    assert_snapshot_boundary(state, active)
    rule = phase_boundary_rule(state)
    if not rule:
        rule = state["confirmed_config"]["system"]["boundary"]["P"]
    root = Path(state["analysis_output_directory"]) / epoch / "phase_diagram"
    identity = json.dumps(
        [model, active["version"], rule, STACKING_REGISTRY_SHA256, STACKING_ADAPTER_SHA256],
        sort_keys=True, allow_nan=False,
    )
    key = sha256(identity.encode()).hexdigest()[:16]
    target = root / f"stacking_{snapshot['version']}_{STACKING_VERSION}_{key}"
    if target.exists():
        raise FileExistsError(target)
    kept, audit, times = reclassify(active, rule)
    result = dict(
        parent=expected,
        active_parent=active["version"],
        rule=STACKING_VERSION,
        stacking_registry_sha256=STACKING_REGISTRY_SHA256,
        stacking_adapter_sha256=STACKING_ADAPTER_SHA256,
        model=model,
        submitted=False,
        total=len(audit),
        dispositions=dict(Counter(r["disposition"] for r in audit)),
        milliseconds_p50_p95=np.percentile(times, [50, 95]).tolist(),
        directory=str(target),
    )
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp) / "review"
        folder.mkdir()
        _write_assignments(folder, audit)
        result["active"] = _render(folder, state, active, kept, "current MLIP")
        if active is not snapshot:
            mixed, mixed_audit, _ = reclassify(snapshot, rule)
            result["combined"] = _render(
                folder / "mixed", state, snapshot, mixed, "latest MLIP models"
            )
            _write_assignments(folder / "mixed", mixed_audit)
        write_json(folder / "summary.json", result)
        index.verify(strong=True)
        folder.rename(target)
    return result
