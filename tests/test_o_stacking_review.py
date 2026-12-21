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


def test_review_publication_without_remote_batches_or_composition_map(tmp_path, monkeypatch):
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
    data = Index(active_model_version="m", upload_layout={}, phase_diagrams={"mlip": hull},
                 confirmed_config={"system": {"boundary": {"P": ["O1"]}}},
                 tasks=[], analysis_output_directory=str(tmp_path))
    monkeypatch.setattr("phase_agent.persistence.state.field_index.open_indexed_state", lambda _: data)
    monkeypatch.setattr("phase_agent.runtime.phase_diagram_chat._current_snapshot", lambda *_: hull)
    monkeypatch.setattr(review, "model_epoch", lambda *_: "epoch0")
    monkeypatch.setattr(review, "_render", lambda folder, state, old, rows, title: len(rows))
    control = SimpleNamespace(state_path=tmp_path / "state.json")
    result = review.publish(control, "v1")
    assert result["active"] == 1 and result["submitted"] is False
    with pytest.raises(FileExistsError):
        review.publish(control, "v1")
