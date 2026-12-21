from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Structure

from phase_agent.science.structures.identify_layered_phase_fast import review_o_stacking


def slab(shift):
    a = np.array([3., 0., 0.])
    b = np.array([1.5, np.sqrt(3.) * 1.5, 0.])
    site = (a + b) / 3
    return Structure(
        [a, b, shift * site + [0, 0, 5.6]], ["Mn", "O", "O"],
        [[0, 0, 0], site + [0, 0, 1], -site - [0, 0, 1]], coords_are_cartesian=True
    )


@pytest.mark.parametrize("shift,label", [(0, "O1-like"), (1, "O3-like"), (0.5, "unknown")])
def test_tilt_and_cell_representation(shift, label):
    initial = slab(shift)
    for matrix in ([1, 1, 1], [1, 1, 3], [2, 1, 5], [[1, 0, 0], [0, 1, 0], [2, -1, 1]]):
        s = initial * matrix
        s.translate_sites(range(len(s)), [0.13, 0.4, 0.98])
        assert review_o_stacking(s)["stacking"] == label


def test_mixed_interfaces_and_missing_na_layers():
    s = slab(0) * [1, 1, 3]
    s.translate_sites([1, 4, 7], [1 / 3, 1 / 3, 0])
    assert review_o_stacking(s)["stacking"] == "unknown"
    s = slab(0) * [1, 1, 3]
    s.append("Na", [0, 0, 1 / 6])
    assert review_o_stacking(s)["stacking"] == "O1-like"


@pytest.mark.parametrize("prism, expected", [(False, "O1"), (True, "P1")])
def test_batch_preserves_periodic_oxygen_triangles(prism, expected):
    from phase_agent.science.structures.identify_layered_phase_fast import identify_layered_phase_fast

    s = slab(0)
    if prism:
        s.translate_sites([2], [2 / 3, 2 / 3, 0])
    s.append("Na", [0, 0, 0.5])
    s.make_supercell([2, 3, 1])
    assert identify_layered_phase_fast(s)["phase"] == expected
    if prism:
        assert review_o_stacking(s)["stacking"] == "unknown"


def test_no_oxygen_within_cutoff_is_ambiguous():
    from phase_agent.science.structures.identify_layered_phase_fast import identify_layered_phase_fast

    s = Structure(np.eye(3) * 20, ["Na", "O", "O"], [[0, 0, 0], [.5, .5, .5], [.5, .5, .4]])
    assert identify_layered_phase_fast(s)["phase"] == "X"


def test_review_rejects_changed_structure_before_reclassification(tmp_path):
    from phase_agent.analysis.phase.stacking_review import reclassify

    path = tmp_path / "POSCAR"
    path.write_bytes(b"changed")
    row = dict(record_id="A", structure_path=str(path), structure_sha256="0" * 64)
    with pytest.raises(ValueError, match="Changed structure: A"):
        reclassify({"entries": [row]}, {})
    assert "phase" not in row


def test_invalid_slab_retains_explicit_single_phase_fallback():
    from types import SimpleNamespace
    from phase_agent.analysis.phase.identify_result_phase import identify_result_phase

    initial = slab(0)
    collapsed = Structure([*initial.lattice.matrix[:2], [0, 0, 3.1]],
                          initial.species, initial.frac_coords)
    manager = SimpleNamespace(data={}, boundary={"P": ["O1"]})
    result = identify_result_phase(
        {"stage": "deep_search", "status": "completed",
         "outputs": {"structure": collapsed.as_dict()}}, manager,
    )
    report = result["outputs"]["phase_identification"]
    assert report["status"] == "identified" and report["phase"] == "O1"
    assert report["method"] == "unique_configured_phase"


@pytest.mark.parametrize("independent", [False, True])
def test_review_publication_uses_each_hull_endpoints(tmp_path, monkeypatch, independent):
    from types import SimpleNamespace
    from phase_agent.analysis.phase import stacking_review as review

    class Index(dict):
        def verify(self, *, strong):
            assert strong

    structure = slab(0)
    row = dict(record_id="A", phase="O1", source_phase="O1", source_version="m",
               x_Na_per_O2=0, is_stable=True, structure_sha256="sha",
               structure=structure.as_dict(), composition=structure.composition.get_el_amt_dict())
    hull = dict(status="completed", version="v1", entries=[row])
    if independent:
        hull["entries"] = [row, dict(row, record_id="B", source_version="m0", x_Na_per_O2=1)]
    data = Index(active_model_version="m", upload_layout={}, phase_diagrams={"mlip": hull},
                 confirmed_config={"system": {"boundary": {"P": ["O1"]}}},
                 tasks=[], analysis_output_directory=str(tmp_path))
    if independent:
        data["phase_diagrams_by_model"] = {
            "m": dict(status="completed", version="v2", model_version="m", entries=[
                row, dict(row, record_id="C", x_Na_per_O2=.75)
            ])
        }
    monkeypatch.setattr("phase_agent.persistence.state.field_index.open_indexed_state", lambda _: data)
    monkeypatch.setattr("phase_agent.runtime.phase_diagram_chat._current_snapshot", lambda *_: hull)
    monkeypatch.setattr(review, "model_epoch", lambda *_: "epoch0")
    def render(folder, state, old, rows, title):
        folder.mkdir(exist_ok=True)
        assert [r["x_Na_per_O2"] for r in old["entries"]] == [r["x_Na_per_O2"] for r in rows]
        return old["version"], [r["record_id"] for r in rows]

    monkeypatch.setattr(review, "_render", render)
    control = SimpleNamespace(state_path=tmp_path / "state.json")
    result = review.publish(control, "v1")
    assert result["submitted"] is False
    if independent:
        assert result["active"] == ("v2", ["A", "C"])
        assert result["combined"] == ("v1", ["A", "B"])
        assert (Path(result["directory"]) / "mixed" / "assignments.csv").is_file()
    else:
        assert result["active"] == ("v1", ["A"])
        assert "combined" not in result
    with pytest.raises(FileExistsError):
        review.publish(control, "v1")
    if independent:
        data["phase_diagrams_by_model"]["m"]["version"] = "v3"
        revised = review.publish(control, "v1")
        assert revised["directory"] != result["directory"]
        monkeypatch.setattr(review, "STACKING_REGISTRY_SHA256", "changed")
        assert review.publish(control, "v1")["directory"] != revised["directory"]


def test_alternating_op2_matches_the_structure_and_configured_branch():
    from types import SimpleNamespace
    from phase_agent.analysis.phase.identify_result_phase import identify_result_phase
    from phase_agent.science.structures.identify_layered_phase_fast import identify_layered_phase_fast

    a, b = slab(0).lattice.matrix[:2]
    site = (a + b) / 3
    structure = Structure(
        [a, b, [0, 0, 11.2]],
        ["Mn", "O", "O", "Mn", "O", "O", "Na", "Na"],
        [[0, 0, 0], site + [0, 0, 1], -site - [0, 0, 1],
         site + [0, 0, 5.6], 2 * site + [0, 0, 6.6], 3 * site + [0, 0, 4.6],
         2 * site + [0, 0, 2.8], [0, 0, 8.4]],
        coords_are_cartesian=True,
    )
    for expanded in [structure, structure * [1, 1, 3]]:
        detected = identify_layered_phase_fast(expanded)
        assert detected["phase"] == "OP2" and detected["reason"] is None
    for phases in [["OP2"], ["OP2", "O3"]]:
        result = identify_result_phase(
            {"stage": "deep_search", "status": "completed",
             "outputs": {"structure": structure.as_dict()}},
            SimpleNamespace(data={}, boundary={"P": phases}),
        )
        assert result["observed_phase"] == "OP2"


def test_alternating_interfaces_with_long_registry_period_are_unresolved(monkeypatch):
    from phase_agent.science.structures import identify_layered_phase_fast as stacking

    # The O/P sequence alternates, but one pair of mappings does not close.
    report = dict(phase="OP", phase_with_layers="X", layer_types=["P", "O"] * 2,
                  site_types=["O", "P"], reason="mixed_or_long_period",
                  registry=[(2, 0, 1), (0, 1, 2)] * 2)
    monkeypatch.setattr(stacking.registry, "classify_layered_phase", lambda *_a, **_kw: report)
    assert stacking.identify_layered_phase_fast(slab(0))["phase"] == "X"


def test_local_and_portable_scopes_bind_frozen_registry_bytes(tmp_path):
    import json
    import subprocess
    import sys

    from phase_agent.tools.remote.prepare_phase_analysis import copy_phase_runtime

    copy_phase_runtime(tmp_path)
    command = """
import json
from types import SimpleNamespace
from phase_agent.analysis.phase.identify_result_phase import (
    _classification_scope, _portable_classification_scope,
)
manager = SimpleNamespace(data={})
print(json.dumps([_classification_scope(manager, {}), _portable_classification_scope(manager, {})]))
"""
    def scopes():
        return json.loads(subprocess.check_output(
            [sys.executable, "-B", "-c", command], cwd=tmp_path, text=True
        ))

    from phase_agent.analysis.phase.identify_result_phase import (
        _classification_scope, _portable_classification_scope,
    )
    from types import SimpleNamespace

    manager = SimpleNamespace(data={})
    expected = [_classification_scope(manager, {}), _portable_classification_scope(manager, {})]
    assert all(expected)
    assert scopes() == expected
    frozen = tmp_path / "phase_agent/science/structures/_frozen_registry.py"
    with frozen.open("ab") as stream:
        stream.write(b"\n# Same version, different bytes\n")
    assert all(a != b for a, b in zip(scopes(), expected))
