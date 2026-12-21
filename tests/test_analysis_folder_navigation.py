from phase_agent.analysis.feedback.folder_navigation import publish_folder_navigation
from phase_agent.analysis.feedback.output_paths import dft_round_directory
import pytest


def test_navigation_preserves_all_products_and_user_notes(tmp_path):
    root = tmp_path / "analysis_outputs"
    epoch = root / "epoch0"
    names = [
        "phase_diagram",
        "dft_error",
        "phase_diagrams",
        "DFT_Selection",
        "Search-group-0001",
        "outlier data",
        "dft",
    ]
    for name in names:
        path = epoch / name / "data.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"scientific evidence")
    (root / "README.md").write_text("user note", encoding="utf8")
    (epoch / "README.md").write_text("existing report", encoding="utf8")
    before = {p: p.read_bytes() for p in epoch.rglob("*.csv")}
    publish_folder_navigation(root)
    first = (epoch / "README.md").read_text(encoding="utf8")
    assert "existing report" in first
    assert all(name in first for name in names)
    assert "user note" in (root / "README.md").read_text(encoding="utf8")
    publish_folder_navigation(root)
    assert (epoch / "README.md").read_text(encoding="utf8") == first
    assert {p: p.read_bytes() for p in epoch.rglob("*.csv")} == before


def test_dft_directory_new_legacy_and_conflict(tmp_path):
    legacy = tmp_path / "Search-group-0001" / "DFT-round-0001"
    current = tmp_path / "dft" / "Search-group-0001" / "DFT-round-0001"
    assert dft_round_directory(tmp_path, legacy.parent.name, legacy.name) == current
    legacy.mkdir(parents=True)
    assert dft_round_directory(tmp_path, legacy.parent.name, legacy.name) == legacy
    current.mkdir(parents=True)
    with pytest.raises(ValueError, match="duplicate"):
        dft_round_directory(tmp_path, legacy.parent.name, legacy.name)


def test_registered_missing_dft_round_keeps_its_path(tmp_path):
    from phase_agent.analysis.feedback.export_dft_products import _product_directory

    state = {"upload_layout": {"model_rounds": {"m": 1}}}
    scope = {"model_version": "m", "search_group_index": 1}
    old = tmp_path / "epoch0" / "Search-group-0001" / "DFT-round-unassigned-id"
    state["dft_result_exports"] = {"id": {"directory": str(old)}}
    assert _product_directory(tmp_path, state, scope, [], "id") == old
    assert not old.exists()

def test_round_navigation_uses_numbered_steps_and_separate_training(tmp_path):
    import json
    from phase_agent.analysis.feedback.output_paths import analysis_metadata_directory

    root = tmp_path / "analysis_outputs"
    epoch = root / "epoch2"
    (root / "epoch10").mkdir(parents=True)
    events = []
    for name, files in [
        ("2_relaxmc-1", ["main.png", "phase_diagram.csv", "voltage_curve.png", "voltage_curve.csv", "ehull.png"]),
        ("10_dft-selection-1", ["selection_01.png", "selection_02.png"]),
        ("11_direct-1", ["selection.md"]),
    ]:
        folder = epoch / "phase_diagram" / name
        folder.mkdir(parents=True)
        for file in files:
            (folder / file).touch()
        events.append({"directory": name, "files": dict.fromkeys(files, "hash"),
                       "information": {"model_version": "m2", "hull_version": "h3"}})
    (folder / "main.png").touch()  # not registered
    index = analysis_metadata_directory(root) / "steps" / "epoch2.json"
    index.parent.mkdir(parents=True)
    index.write_text(json.dumps({"epoch": "epoch2", "events": events}), encoding="utf8")
    train = epoch / "Test_Error" / "round_01"
    train.mkdir(parents=True)
    for name in ("energy_parity.png", "force_parity.png", "loss.png"):
        (train / name).touch()
    publish_folder_navigation(root)
    overview = (root / "README.md").read_text("utf8")
    assert overview.index("epoch2") < overview.index("epoch10")
    assert "latest/README.md" not in overview
    detail = (epoch / "README.md").read_text("utf8")
    assert detail.index("2_relaxmc") < detail.index("10_dft-selection")
    assert "m2" in detail and "h3" in detail
    for event in events:
        for file in event["files"]:
            assert f"phase_diagram/{event['directory']}/{file}" in detail
    assert "11_direct-1/main.png" not in detail
    assert "Test_Error/round_01/energy_parity.png" in detail
    assert "Test_Error/round_01/force_parity.png" in detail
    assert "Test_Error/round_01/loss.png" in detail
    assert "历史 K 折评估" not in detail
    archived = epoch / "KFold_Error" / "old"
    archived.mkdir(parents=True)
    (archived / "loss.png").touch()
    publish_folder_navigation(root)
    detail = (epoch / "README.md").read_text("utf8")
    assert "历史 K 折评估" in detail and "KFold_Error/old/loss.png" in detail
    index.write_text("{", encoding="utf8")
    publish_folder_navigation(root)
    detail = (epoch / "README.md").read_text("utf8")
    assert "索引不可用" in detail and "2_relaxmc-1/main.png" not in detail
    assert "Test_Error/round_01/energy_parity.png" in detail


def test_summary_layout_preserves_old_paths(tmp_path):
    from phase_agent.analysis.feedback.output_paths import summary_paths

    root = tmp_path / "analysis_outputs"
    latest = root / "latest"
    latest.mkdir(parents=True)
    assert summary_paths(root) == (root / "summary", root / "summary")
    (latest / "Round_Error_MAE_by_epoch.csv").touch()
    assert summary_paths(root) == (root, latest)


def test_new_round_report_links_original_plots(tmp_path):
    from phase_agent.analysis.feedback.export_dft_products import _write_round_parity_index

    root = tmp_path / "analysis_outputs"
    batch = root / "epoch0/dft/Search-group-0001/DFT-round-0001"
    plots = batch / "comparisons/plots"
    plots.mkdir(parents=True)
    for name in ("energy_parity.png", "force_parity.png", "loss.png"):
        (plots / name).touch()
    state = {"upload_layout": {"model_rounds": {"m": 1}}}
    row = {"directory": str(batch), "round_scope": {"model_version": "m"},
           "parity_plots": {"status": "completed"}}
    _write_round_parity_index(state, root, {"r": row})
    assert not (root / "epoch0/Round_Error").exists()
    report = root / "summary/round_dft_parity.md"
    assert "../epoch0/dft/Search-group-0001/DFT-round-0001/comparisons/plots/energy_parity.png" in report.read_text("utf8")
    publish_folder_navigation(root)
    assert "summary/round_dft_parity.md" in (root / "README.md").read_text("utf8")


def test_organizer_keeps_summary_and_latest_links_on_refresh(tmp_path):
    from phase_agent.analysis.feedback.analysis_output_organization import organize_analysis_outputs

    root = tmp_path / "analysis_outputs"
    summary = root / "summary"
    summary.mkdir(parents=True)
    (summary / "training_parity.md").write_bytes(b"test")
    (summary / "Round_Error_E_MAE_by_epoch.png").touch()
    (root / "latest").mkdir()
    for _ in range(2):
        organize_analysis_outputs({}, root)
        assert (summary / "training_parity.md").read_bytes() == b"test"
        latest = (root / "latest/README.md").read_text("utf8")
        assert "../summary/training_parity.md" in latest
        assert "../summary/Round_Error_E_MAE_by_epoch.png" in latest
        assert not (root / "latest/Round_Error").exists()


def test_legacy_training_reports_and_trends_stay_flat(tmp_path):
    from phase_agent.analysis.feedback.training_parity import publish_training_parity
    from phase_agent.analysis.feedback.round_error_trend import publish_round_error_trend

    root = tmp_path / "analysis_outputs"
    (root / "epoch0").mkdir(parents=True)
    (root / "training_parity.md").touch()
    publish_training_parity({}, root)
    publish_round_error_trend({}, root)
    assert (root / "training_parity_index.json").is_file()
    assert (root / "latest/Round_Error_MAE_by_epoch.csv").is_file()
    assert not (root / "summary").exists()
