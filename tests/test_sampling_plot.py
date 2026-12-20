import csv

import pytest

from phase_agent.analysis.feedback.analysis_events import sampling_event
from phase_agent.science.mlip.parent_first_sampling import project_selection


def test_sampling_event_tracks_all_roles_and_replays(tmp_path):
    state = {"upload_layout": {"model_rounds": {"m": 3}}}
    coords = project_selection([[i, i * i] for i in range(6)], [2, 5, 3], reference_count=2)
    coords.update(preselected_rows=[1], ground_state_count=1)
    payload = {
        "model_version": "m",
        "sampling_method": "weighted_kmeans_pp_fps",
        "pca_coords": coords,
        "selected": [{"candidate_id": x} for x in ("gs", "first", "second")],
    }
    payload["selected"][0]["selection_mode"] = "phase_diagram_gs"
    step = sampling_event(state, tmp_path, payload, digest="a" * 64)
    assert step == sampling_event(state, tmp_path, payload, digest="a" * 64)
    folder = tmp_path / "epoch2" / "phase_diagram" / "0_sampling-1"
    assert (folder / "selection_pca.png").is_file()
    with (folder / "selection_pca.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    assert [row["role"] for row in rows] == [
        "reference",
        "preselected",
        "ground_state",
        "selected",
        "candidate",
        "selected",
    ]
    assert [(r["candidate_id"], r["selection_rank"]) for r in rows if r["selection_rank"]] == [
        ("gs", "1"),
        ("second", "3"),
        ("first", "2"),
    ]
    assert not (tmp_path / "latest").exists()


@pytest.mark.parametrize(
    "bad",
    [
        {"selected_rows": [0]},
        {"selected_rows": [2]},
        {"pc1": [0, float("nan")]},
        {"preselected_rows": [1]},
        {"selected_rows": [1, 1]},
    ],
)
def test_optional_projection_does_not_publish_bad_rows(tmp_path, bad):
    coords = project_selection([[0], [0]], [1], reference_count=1)
    payload = {
        "model_version": "m",
        "sampling_method": "direct",
        "pca_coords": {**coords, **bad},
        "selected": [{}],
    }
    state = {"upload_layout": {"model_rounds": {"m": 1}}}
    assert sampling_event(state, tmp_path, payload, digest="a" * 64) is None
    assert not list(tmp_path.rglob("*.png"))
