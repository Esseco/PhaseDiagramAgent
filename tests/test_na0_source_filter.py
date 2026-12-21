from phase_agent.analysis.phase.phase_boundary import outside_phase_boundary
from phase_agent.science.structures.boundary_utils import source_phases_at_x

RULE = {"at_x": {"0": ["O3", "O1"], "1": ["O3"]}, "intermediate": ["O3", "O1"]}


def test_na0_excludes_original_o3_even_if_reclassified():
    assert source_phases_at_x(RULE, 0) == {"O1"}
    assert source_phases_at_x(RULE, "1/8") == {"O3", "O1"}
    assert source_phases_at_x({"at_x": {"0": ["O3"]}, "intermediate": ["O3"]}, 0) == {"O3"}
    row = {"composition": {"Mn": 1, "O": 2}, "phase": "O1"}
    assert outside_phase_boundary(dict(row, source_phase="O3"), RULE)
    assert not outside_phase_boundary(dict(row, source_phase="O1"), RULE)


def test_stale_hull_rejected_and_missing_o1_not_silently_rebased():
    import pytest
    from phase_agent.analysis.phase.update_phase_diagram import _build_snapshot
    from phase_agent.science.qbc.remote_dft_sampling import _cleaned_hull_snapshot

    row = {"composition": {"Mn": 1, "O": 2}, "phase": "O3", "normalized_total_energy": -1}
    assert _build_snapshot("mlip", [row], [], "eV", None, phase_rule=RULE)["reason"] == "missing_na0_o1_endpoint"
    with pytest.raises(ValueError, match="requires_hull_rebuild"):
        _cleaned_hull_snapshot({}, {"phase_boundary_rule": RULE, "entries": [row]})


def test_trajectory_filter_before_dedup(tmp_path):
    import json
    from pymatgen.core import Lattice, Structure
    from phase_agent.science.qbc.remote_dft_sampling import collect_trajectory_frames

    atoms = Structure(Lattice.cubic(5), ["Mn","O","O"], [[0,0,0],[.5,0,0],[0,.5,0]])
    frame = {"structure": atoms.as_dict(), "ehull": 0, "energy_per_atom_std": .01, "f_std_max": .1}
    (tmp_path / "initial_relax_traj.json").write_text(json.dumps([frame]))
    tasks = [dict(task_id=p, stage="relax_and_feature", status="completed",
                  result_path="result.json", source_phase=p) for p in ["O3", "O1"]]
    rows = collect_trajectory_frames(tmp_path, {"tasks": tasks}, {"phase_boundary_rule": RULE},
                                     existing_hashes=set())
    assert [r["source_task_id"] for r in rows] == ["O1"]


def test_old_na0_o3_receipt_cannot_be_reused(tmp_path):
    import hashlib
    import json
    import pytest
    from ase import Atoms
    from ase.io import write
    from phase_agent.science.qbc.remote_dft_sampling import SAMPLING_SCHEMA, verify_remote_dft_sampling

    path = tmp_path / "zero.vasp"
    write(path, Atoms("MnO2", cell=[4, 4, 4], pbc=True), format="vasp")
    row = dict(structure_path=path.name, structure_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
               selection_mode="phase_diagram_gs", source_task_id="old")
    (tmp_path / "dft_sampling_result.json").write_text(
        json.dumps(dict(schema=SAMPLING_SCHEMA, selected=[row]))
    )
    state = {"tasks": [{"task_id": "old", "source_phase": "O3"}]}
    with pytest.raises(ValueError, match="invalid_na0_source"):
        verify_remote_dft_sampling(tmp_path, state, snapshot={"phase_boundary_rule": RULE})
