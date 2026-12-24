"""New convergence defaults use independent errors, exact single points and phase envelopes."""

from copy import deepcopy

import pytest

from phase_agent.analysis.convergence.check_global_convergence import check_global_convergence
from phase_agent.analysis.convergence.feedback_cycles import compare_phase_envelopes
from phase_agent.configuration.defaults.default_layered_search_config import (
    default_layered_search_config,
)
from tests.test_workflow_alignment import evidence


def assess(state):
    return check_global_convergence(state, rules=default_layered_search_config()["convergence"])


def test_separate_independent_and_ground_state_limits():
    state = evidence()
    state["phase_diagrams"]["mlip"]["entries"][1]["is_stable"] = False
    sample = state["dft_dataset_records"][1]
    sample["forces"] = [[0.084] * 3]
    sample["mlip_prediction"]["energy"] += 0.004
    state["active_model"]["training_structure_hashes"] = ["geometry-a"]
    result = assess(state)
    assert result["criteria_satisfied"]
    assert result["single_point_validation"]["metrics"]["task_ids"] == ["b"]
    assert result["single_point_validation"]["ground_state"]["validated"] == 1
    sample["forces"] = [[0.101] * 3]
    assert not assess(state)["checks"]["final_force_rmse_tolerance"]
    sample["forces"] = [[0.084] * 3]
    state["dft_dataset_records"][0]["forces"] = [[0.06] * 3]
    assert not assess(state)["checks"]["ground_state_accuracy"]


def test_missing_one_of_four_fails_even_if_above_sixty_percent():
    s = evidence()
    for name in ("c", "d"):
        entry = deepcopy(s["phase_diagrams"]["mlip"]["entries"][0])
        entry.update(structure_id=name, structure_sha256=name)
        s["phase_diagrams"]["mlip"]["entries"].append(entry)
    rec = deepcopy(s["dft_dataset_records"][0])
    rec.update(task_id="c", structure_id="c", structure_sha256="c")
    s["dft_dataset_records"].append(rec)
    s["dft_mlip_comparisons"].append({"task_id": "c", "status": "completed"})
    result = assess(s)
    assert result["single_point_validation"]["ground_state"]["fraction"] == 0.75
    assert not result["criteria_satisfied"]


def test_strict_hull_threshold_and_missing_cycle_evidence():
    s = evidence()
    cycle = s["feedback_cycles"][0]
    for change in (0.001, 0.0015, None):
        cycle["phase_hull_change"] = change
        assert not assess(s)["criteria_satisfied"]
    cycle.update(phase_hull_change=0.0009, phases_unchanged=False)
    assert not assess(s)["criteria_satisfied"]
    cycle["phases_unchanged"] = True
    assert assess(s)["criteria_satisfied"]


def diagram():
    return dict(
        model_version="m",
        energy_basis_id="mlip:m:total",
        entries=[
            dict(
                structure_id=str(n),
                phase="O3",
                is_stable=True,
                composition={"Na": n, "Mn": 2, "O": 4},
                normalized_total_energy=-2 * (6 + n),
            )
            for n in (0, 2)
        ],
    )


def test_new_cell_and_new_vertex_compare_the_envelope():
    old, new = diagram(), diagram()
    new["entries"][1].update(
        structure_id="other",
        composition={"Na": 1, "Mn": 1, "O": 2},
        normalized_total_energy=-8.0012,
    )
    assert compare_phase_envelopes(old, new) == (pytest.approx(0.0003), True)
    mid = dict(
        new["entries"][0], composition={"Na": 1, "Mn": 2, "O": 4}, normalized_total_energy=-14.014
    )
    new["entries"].append(mid)
    assert compare_phase_envelopes(old, new) == (pytest.approx(0.002), True)
    mid["phase"] = "O1"
    assert compare_phase_envelopes(old, new)[1] is False
    mid["source_version"] = "stale"
    assert compare_phase_envelopes(old, new) == (None, None)


def test_active_prediction_required_and_duplicate_frames_count_once():
    s = evidence()
    rows = s["phase_diagrams"]["mlip"]["entries"]
    rows.append(deepcopy(rows[0]))
    assert assess(s)["single_point_validation"]["ground_state"]["total"] == 2
    s["dft_dataset_records"][0]["model_version"] = "prior"
    assert not assess(s)["criteria_satisfied"]


def test_legacy_thresholds_keep_old_cycle_and_competition_contract():
    rules = default_layered_search_config()["convergence"]
    rules.pop("ground_state_energy_mae_tolerance")
    rules.pop("ground_state_force_rmse_tolerance")
    rules.update(
        minimum_ground_state_dft_fraction=0.6,
        hull_change_tolerance=0.003,
        final_force_rmse_tolerance=0.05,
    )
    s = evidence()
    cycle = s["feedback_cycles"][0]
    cycle.pop("phase_hull_change")
    cycle.pop("phases_unchanged")
    result = check_global_convergence(s, rules=rules)
    assert result["criteria_satisfied"]
    assert result["checks"]["competing_phases_agree"]
    assert not assess(s)["criteria_satisfied"]


def test_poscar_comment_does_not_duplicate_a_verified_geometry(tmp_path):
    import hashlib
    from pymatgen.core import Structure

    s = evidence()
    entries = s["phase_diagrams"]["mlip"]["entries"]
    for name in ("first", "second"):
        path = tmp_path / (name + ".vasp")
        path.write_text(name + "\n1.0\n4 0 0\n0 4 0\n0 0 4\nNa\n1\nDirect\n0 0 0\n")
        row = dict(
            entries[0],
            structure_path=str(path),
            structure_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        if name == "first":
            entries[0] = row
        else:
            entries.append(row)
    s["dft_dataset_records"][0]["structure"] = Structure.from_file(path).as_dict()
    result = assess(s)
    assert result["single_point_validation"]["ground_state"]["total"] == 2
    assert result["criteria_satisfied"]
    path.write_text("corrupt")
    assert not assess(s)["criteria_satisfied"]


def test_ground_state_mae_counts_training_labels_without_claiming_independence():
    s = evidence()
    s["active_model"]["training_structure_hashes"] = ["geometry-a"]
    s["dft_dataset_records"][0]["energy"] -= 0.007
    result = assess(s)
    assert result["checks"]["final_frame_dft_calibrated"]
    assert not result["checks"]["ground_state_accuracy"]
    assert result["single_point_validation"]["ground_state"]["energy_mae"] == pytest.approx(0.0035)


def test_cycle_binds_phase_change_even_when_ids_match():
    before, after = diagram(), diagram()
    after["entries"][0]["phase"] = "P2"
    assert compare_phase_envelopes(before, after) == (0.0, False)
    after["entries"][0]["composition"]["Mn"] = 3
    assert compare_phase_envelopes(before, after) == (None, None)


@pytest.mark.parametrize("version", [None, "old"])
def test_feedback_must_refer_to_current_hull(version):
    s = evidence()
    s["feedback_cycles"][0]["hull_version"] = version
    assert not assess(s)["criteria_satisfied"]


def test_stale_prediction_cannot_validate_current_ground_state():
    s = evidence()
    entry = s["phase_diagrams"]["mlip"]["entries"][0]
    entry["normalized_total_energy"] += 1.0
    result = assess(s)
    assert not result["checks"]["ground_state_dft_validated"]
    assert not result["criteria_satisfied"]
