from phase_agent.analysis.feedback.output_paths import analysis_metadata_directory

"""Synthetic publication regression; no real project, model or HPC access."""

from copy import deepcopy
import json
from pathlib import Path

import pytest

from phase_agent.analysis.feedback.analysis_publication import publish_analysis_products
from phase_agent.analysis.feedback.versioned_products import publish_bundle, validate_bundle
from tests.test_official_dft_products import result, predict
from tests.test_phase_quality import sample


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def phase_state():
    state = sample()
    state["upload_layout"] = {"model_rounds": {"m1": 1, "m2": 2}}
    for row in state["phase_diagrams"]["mlip"]["entries"]:
        row.update(ehull=0, is_stable=True)
    return state


def files(directory):
    return {
        p.relative_to(directory).as_posix(): p.read_bytes()
        for p in Path(directory).rglob("*")
        if p.is_file()
    }


def test_real_phase_pair_version_reuse_increment_and_failed_hd(tmp_path, monkeypatch):
    state = phase_state()
    publish_analysis_products(state, tmp_path)
    publication = state["analysis_publications"]["phase_diagram"]
    assert publication["status"] == "completed", publication
    archive = Path(publication["directory"])
    assert publication["voltage_curve"]["status"] == "not_ready"
    original = files(archive)
    from PIL import Image

    for name in ("main.png", "hd_cross.png", "ehull.png"):
        with Image.open(archive / name) as image:
            assert image.format == "PNG" and min(image.size) > 500
    for name in ("voltage_curve.png", "voltage_curve.csv", "voltage_curve_status.json"):
        assert (archive / name).is_file()
        assert (tmp_path / "latest" / "phase_diagram" / name).is_file()
    for folder in ("latest/phase_diagram", "epoch0/phase_diagram/0_update_phasediagram"):
        assert (tmp_path / folder / "ehull.png").read_bytes() == original["ehull.png"]
    assert "ehull.png" in load(archive / "manifest.json")["files"]
    first_time = (archive / "manifest.json").stat().st_mtime_ns
    publish_analysis_products(state, tmp_path)
    assert state["analysis_publications"]["phase_diagram"] == publication
    assert (archive / "manifest.json").stat().st_mtime_ns == first_time
    assert files(archive) == original
    state["phase_diagrams"]["mlip"]["entries"][1]["eform_per_O2"] -= 0.01
    state["phase_diagrams"]["mlip"]["version"] = "h2"
    publish_analysis_products(state, tmp_path)
    newer = state["analysis_publications"]["phase_diagram"]
    assert newer["status"] == "completed" and newer["version"] != publication["version"]
    assert validate_bundle(tmp_path / "latest" / "phase_diagram")["version"] == newer["version"]
    assert files(archive) == original
    before = files(tmp_path / "latest" / "phase_diagram")
    import phase_agent.analysis.phase.phase_quality_comparison as hd

    monkeypatch.setattr(
        hd,
        "publish_quality_comparison",
        lambda *a, **kw: {"status": "unavailable", "reason": "injected HD failure"},
    )
    state["phase_diagrams"]["mlip"]["version"] = "h3"
    publish_analysis_products(state, tmp_path)
    assert state["analysis_publications"]["phase_diagram"]["status"] == "not_ready"
    assert "injected HD failure" in state["analysis_publications"]["phase_diagram"]["reason"]
    assert files(tmp_path / "latest" / "phase_diagram") == before
    assert load(tmp_path / "latest" / "phase_diagram_status.json")["status"] == "not_ready"
    assert len(list((tmp_path / "epoch0" / "phase_diagram" / "versions").iterdir())) == 2
    assert not list(tmp_path.rglob(".build-*")) and not list(tmp_path.rglob(".latest-*"))


def add_dft(state, task, operation, energy=-7.0, force=0.2, model="m1"):
    from phase_agent.analysis.feedback.dft_result_products import record_dft_products

    row = deepcopy(result())
    row.update(task_id=task, model_version=model)
    state.setdefault("tasks", []).append(
        {"task_id": task, "upload_operation_id": operation, "model_version": model}
    )
    record_dft_products(
        state,
        row,
        lambda **kw: {
            **predict(),
            "energy": energy,
            "forces": [[force] * 3] * 2,
            "model_version": model,
        },
    )


def test_dft_epoch_cumulative_dedup_original_model_and_latest(tmp_path):
    state = {"active_model_version": "m1", "upload_layout": {"model_rounds": {"m1": 1, "m2": 2}}}
    add_dft(state, "T1", "round1")
    publish_analysis_products(state, tmp_path)
    first = deepcopy(state["analysis_publications"]["dft_error"])
    assert first["status"] == "completed", first
    original = files(Path(first["directory"]))
    add_dft(state, "T2", "round2", energy=-5.0, force=0.4)
    # Duplicate receipt must not count a frame twice.
    state["dft_dataset_records"].append(deepcopy(state["dft_dataset_records"][0]))
    publish_analysis_products(state, tmp_path)
    second = state["analysis_publications"]["dft_error"]
    assert second["status"] == "completed", second
    metrics = load(Path(second["directory"]) / "metrics.json")
    assert metrics["matched_structures"] == 2
    assert metrics["energy_total"]["mae"] == 2
    assert metrics["energy_total"]["rmse"] == pytest.approx(5**0.5)
    assert metrics["forces"]["rmse"] == pytest.approx(0.1**0.5)
    assert files(Path(first["directory"])) == original
    stamp = (Path(second["directory"]) / "manifest.json").stat().st_mtime_ns
    publish_analysis_products(state, tmp_path)
    assert state["analysis_publications"]["dft_error"] == second
    assert (Path(second["directory"]) / "manifest.json").stat().st_mtime_ns == stamp
    state["active_model_version"] = "m2"
    publish_analysis_products(state, tmp_path)
    assert state["analysis_publications"]["dft_error"]["status"] == "not_ready"
    assert load(tmp_path / "latest" / "dft_error_status.json")["model_version"] == "m2"
    assert validate_bundle(tmp_path / "latest" / "dft_error")["version"] == second["version"]
    add_dft(state, "T3", "round3", model="m2", energy=-6.0)
    publish_analysis_products(state, tmp_path)
    third = state["analysis_publications"]["dft_error"]
    assert third["status"] == "completed" and third["epoch"] == "epoch1"
    assert load(Path(third["directory"]) / "metrics.json")["matched_structures"] == 1
    assert (
        validate_bundle(tmp_path / "epoch0" / "dft" / "summary" / "latest")["version"]
        == second["version"]
    )
    assert validate_bundle(tmp_path / "latest" / "dft_error")["version"] == third["version"]


def test_model_switch_marks_old_phase_unavailable_without_relabeling(tmp_path):
    from phase_agent.persistence.models.mark_model_dependent_results_stale import (
        mark_model_dependent_results_stale,
    )

    state = phase_state()
    publish_analysis_products(state, tmp_path)
    assert state["analysis_publications"]["phase_diagram"]["status"] == "completed"
    before = files(tmp_path / "latest" / "phase_diagram")
    updated = mark_model_dependent_results_stale(
        state, old_model_version="m1", new_model_version="m2"
    )["state"]
    assert updated["analysis_publications"]["phase_diagram"]["status"] == "not_ready"
    assert load(tmp_path / "latest" / "phase_diagram_status.json")["model_version"] == "m2"
    assert files(tmp_path / "latest" / "phase_diagram") == before
    assert not list((tmp_path / "epoch1").rglob("main.png"))
    fresh = updated["phase_diagrams"]["mlip"]
    fresh.update(model_version="m2", version="new-model-hull", validity="valid")
    for row in fresh["entries"]:
        row["source_version"] = "m2"
    publish_analysis_products(updated, tmp_path)
    current = updated["analysis_publications"]["phase_diagram"]
    assert current["status"] == "completed" and current["epoch"] == "epoch1"
    assert (
        validate_bundle(tmp_path / "latest" / "phase_diagram")["identity"]["model_version"] == "m2"
    )
    assert files(tmp_path / "epoch0" / "phase_diagram" / "latest") == before


def test_archive_integrity_and_complete_bundle_failure_keep_latest(tmp_path, monkeypatch):
    def build(folder):
        from PIL import Image

        for name in ("main.png", "hd_cross.png"):
            Image.new("RGB", (2, 2)).save(folder / name)

    kwargs = dict(
        kind="phase_diagram",
        epoch="epoch0",
        model="m1",
        required=("main.png", "hd_cross.png"),
        build=build,
    )
    first = publish_bundle(tmp_path, identity={"input": 1}, **kwargs)
    before = files(tmp_path / "latest" / "phase_diagram")
    import phase_agent.analysis.feedback.versioned_products as module

    original_copy = module.shutil.copytree

    def fail_global(src, dst, *args, **kw):
        if Path(dst).parent.parent == tmp_path / "latest":
            raise OSError("injected copy failure")
        return original_copy(src, dst, *args, **kw)

    monkeypatch.setattr(module.shutil, "copytree", fail_global)
    with pytest.raises(OSError, match="injected"):
        publish_bundle(tmp_path, identity={"input": 2}, **kwargs)
    assert files(tmp_path / "latest" / "phase_diagram") == before
    monkeypatch.setattr(module.shutil, "copytree", original_copy)
    (Path(first["directory"]) / "main.png").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        publish_bundle(tmp_path, identity={"input": 1}, **kwargs)


def test_missing_original_prediction_stays_pending(tmp_path):
    state = {"active_model_version": "m1", "upload_layout": {"model_rounds": {"m1": 1}}}
    add_dft(state, "T1", "round1")
    state["dft_dataset_records"][0]["mlip_prediction"]["model_version"] = "wrong-model"
    publish_analysis_products(state, tmp_path)
    assert state["analysis_publications"]["dft_error"]["status"] == "not_ready"
    assert not list(tmp_path.rglob("energy_parity.png"))


def test_default_only_mlip_and_legacy_dft_is_explicit(tmp_path):
    from phase_agent.analysis.phase.update_phase_diagram import update_phase_diagram
    from phase_agent.analysis.feedback.output_catalog import output_catalog
    from tests.test_na_eform_phase_csv import record

    records = [record("left", 0, -3), record("right", 1, -4)]
    for row in records:
        row["energy_method"] = "dft"
    ordinary = update_phase_diagram(records, output_directory=tmp_path)
    assert "dft" not in ordinary["diagrams"]
    assert not list(tmp_path.rglob("*dft*"))
    legacy = update_phase_diagram(records, output_directory=tmp_path, include_dft=True)
    assert legacy["diagrams"]["dft"]["status"] == "completed"
    state = {"phase_diagrams": legacy["diagrams"]}
    assert not any(row["product"] == "phase_diagram_dft" for row in output_catalog(state))
    assert Path(legacy["diagrams"]["dft"]["csv_path"]).is_file()


def test_idle_turn_reuses_plots_and_restores_a_missing_latest_copy(tmp_path, monkeypatch):
    from phase_agent.analysis.feedback import export_dft_products as products

    state = phase_state()
    products.ensure_output_catalog(state, tmp_path, changed=True)
    latest = tmp_path / "latest" / "phase_diagram" / "main.png"
    original = latest.read_bytes()
    saved = state["analysis_publications"]["phase_diagram"]["version"]
    with monkeypatch.context() as patch:
        patch.setattr(products, "publish_output_catalog", lambda *_: pytest.fail("idle export"))
        products.ensure_output_catalog(state, tmp_path)
    latest.unlink()
    products.ensure_output_catalog(state, tmp_path)
    assert latest.read_bytes() == original
    assert state["analysis_publications"]["phase_diagram"]["version"] == saved


def test_existing_export_entry_updates_latest_and_catalog(tmp_path):
    from phase_agent.analysis.feedback.export_dft_products import export_dft_products

    state = {"active_model_version": "m1", "upload_layout": {"model_rounds": {"m1": 1}}}
    add_dft(state, "T1", "round1")
    export_dft_products(state, tmp_path)
    assert state["analysis_publications"]["dft_error"]["status"] == "completed"
    assert (tmp_path / "latest" / "dft_error" / "energy_parity.png").is_file()
    index = (analysis_metadata_directory(tmp_path) / "output_index.md").read_text(encoding="utf-8")
    assert "dft error latest" in index and "dft error versions" in index
    assert state["dft_result_exports"]


def test_conflicting_dataset_or_model_fingerprint_keeps_last_complete(tmp_path):
    state = {"active_model_version": "m1", "upload_layout": {"model_rounds": {"m1": 1}}}
    add_dft(state, "T1", "round1")
    publish_analysis_products(state, tmp_path)
    before = files(tmp_path / "latest" / "dft_error")
    duplicate = deepcopy(state["dft_dataset_records"][0])
    duplicate["energy"] += 1
    state["dft_dataset_records"].append(duplicate)
    publish_analysis_products(state, tmp_path)
    assert (
        "Conflicting DFT dataset identity" in state["analysis_publications"]["dft_error"]["reason"]
    )
    assert files(tmp_path / "latest" / "dft_error") == before
    state["dft_dataset_records"].pop()
    state["model_registry"] = {"m1": {"comparison_binding_error": "model bytes changed"}}
    publish_analysis_products(state, tmp_path)
    assert "model bytes changed" in state["analysis_publications"]["dft_error"]["reason"]
    assert files(tmp_path / "latest" / "dft_error") == before


def test_round_never_accepts_main_without_hd(tmp_path, monkeypatch):
    import phase_agent.runtime.phase_diagram_chat as plotting
    from phase_agent.analysis.phase.phase_round_analysis import publish_relax_mc_analysis
    from tests.test_phase_round_analysis import registered

    image = tmp_path / "only-main.png"
    image.write_bytes(b"synthetic-stand-in")

    def plot(*args, **kwargs):
        kwargs["artifacts"]["main"] = [str(image)]
        return "main only"

    monkeypatch.setattr(plotting, "_plot", plot)
    assert (
        publish_relax_mc_analysis(registered(tmp_path), "b1")["status"] == "diagnostic_unavailable"
    )


def test_latest_swap_rollback_restores_previous_copy(tmp_path, monkeypatch):
    from PIL import Image

    def build(folder):
        for name in ("main.png", "hd_cross.png"):
            Image.new("RGB", (2, 2)).save(folder / name)

    kwargs = dict(
        kind="phase_diagram",
        epoch="epoch0",
        model="m1",
        required=("main.png", "hd_cross.png"),
        build=build,
    )
    publish_bundle(tmp_path, identity={"input": 1}, **kwargs)
    before = files(tmp_path / "epoch0" / "phase_diagram" / "latest")
    original = Path.rename

    def fail_rename(source, target):
        if source.name == "new" and source.parent.name.startswith(".latest-"):
            raise OSError("injected rename failure")
        return original(source, target)

    monkeypatch.setattr(Path, "rename", fail_rename)
    with pytest.raises(OSError, match="injected rename"):
        publish_bundle(tmp_path, identity={"input": 2}, **kwargs)
    assert files(tmp_path / "epoch0" / "phase_diagram" / "latest") == before
    assert files(tmp_path / "latest" / "phase_diagram") == before
    assert load(tmp_path / "latest" / "phase_diagram_status.json")["status"] == "not_ready"
    assert not list(tmp_path.rglob(".latest-*"))


def test_invalid_active_model_cannot_overwrite_previous_latest(tmp_path, monkeypatch):
    import phase_agent.analysis.feedback.analysis_publication as module

    marker = tmp_path / "latest-status.txt"
    marker.write_text("valid baseline", encoding="utf8")

    def forbidden(*args, **kwargs):
        raise AssertionError("invalid model phase publication attempted")

    monkeypatch.setattr(module, "_phase", forbidden)
    monkeypatch.setattr(module, "_dft", lambda *args: {"status": "not_ready"})
    state = {
        "active_model_version": "bad",
        "extrapolation_recovery_cycle": {
            "status": "awaiting_reviewed_dft_labels",
            "invalid_model_version": "bad",
        },
        "analysis_publications": {"phase_diagram": {"version": "old"}},
    }
    module.publish_analysis_products(state, tmp_path)
    assert marker.read_text(encoding="utf8") == "valid baseline"
    assert state["analysis_publications"]["phase_diagram"] == {"version": "old"}


def test_historical_invalid_model_is_not_republished(tmp_path, monkeypatch):
    import phase_agent.analysis.feedback.analysis_publication as module

    called = []

    def phase(state, root, *, current=True):
        called.append((state["active_model_version"], current))
        return {"status": "not_ready"}

    monkeypatch.setattr(module, "_phase", phase)
    monkeypatch.setattr(module, "_dft", lambda *args: {"status": "not_ready"})
    state = {
        "active_model_version": "new",
        "upload_layout": {"model_rounds": {"new": 3, "bad": 2}},
        "extrapolation_recovery_cycle": {
            "status": "completed",
            "invalidated_model_versions": ["bad"],
        },
        "phase_diagrams_by_model": {"bad": {"model_version": "bad"}},
    }
    module.publish_analysis_products(state, tmp_path)
    assert called == [("new", True)]


def test_failed_dft_is_excluded_from_published_epoch_without_erasing_records(tmp_path):
    state = {"active_model_version": "m1", "upload_layout": {"model_rounds": {"m1": 1}}}
    add_dft(state, "T1", "round1")
    add_dft(state, "T2", "round2", energy=-5.0)
    state["tasks"][0].update(stage="dft_single_point", input_structure_sha256="badsha")
    state["tasks"].append(
        {
            "task_id": "source",
            "model_version": "m1",
            "outputs": {
                "structure_checksum": "badsha",
                "extrapolation_monitor": {"extrapolation_failure": True},
            },
        }
    )
    publish_analysis_products(state, tmp_path)
    result = state["analysis_publications"]["dft_error"]
    assert result["status"] == "completed", result
    manifest = load(Path(result["directory"]) / "dataset_manifest.json")
    assert [r["task_id"] for r in manifest["records"]] == ["T2"]
    assert manifest["excluded_extrapolation_failed_task_ids"] == ["T1"]
    assert {r["task_id"] for r in state["dft_dataset_records"]} == {"T1", "T2"}


def test_new_exclusion_refreshes_dft_report_without_new_comparison(tmp_path):
    state = {"active_model_version": "m1", "upload_layout": {"model_rounds": {"m1": 1}}}
    add_dft(state, "T1", "round1")
    publish_analysis_products(state, tmp_path)
    first = Path(state["analysis_publications"]["dft_error"]["directory"])

    # A failed frame was registered but never evaluated against the model.
    state["dft_dataset_records"].append(dict(state["dft_dataset_records"][0], task_id="T2"))
    state["tasks"].extend([
        dict(task_id="T2", stage="dft_single_point", model_version="m1", input_structure_sha256="bad"),
        dict(task_id="source", model_version="m1", outputs={
            "structure_checksum": "bad", "extrapolation_monitor": {"extrapolation_failure": True},
        }),
    ])
    publish_analysis_products(state, tmp_path)
    current = Path(state["analysis_publications"]["dft_error"]["directory"])
    assert current != first
    assert load(first / "dataset_manifest.json")["excluded_extrapolation_failed_task_ids"] == []
    assert load(current / "dataset_manifest.json")["excluded_extrapolation_failed_task_ids"] == ["T2"]
    assert "excluded confirmed extrapolation failures: 1." in (current / "report.md").read_text("utf-8")
    publish_analysis_products(state, tmp_path)
    assert Path(state["analysis_publications"]["dft_error"]["directory"]) == current


def test_failed_only_dataset_archives_old_latest_instead_of_showing_failed_frame(tmp_path):
    state = {"active_model_version": "m1", "upload_layout": {"model_rounds": {"m1": 1}}}
    add_dft(state, "T1", "round1")
    publish_analysis_products(state, tmp_path)
    assert (tmp_path / "latest/dft_error/energy_parity.png").is_file()
    state["tasks"][0].update(stage="dft_single_point", input_structure_sha256="badsha")
    state["tasks"].append(
        {
            "task_id": "source",
            "model_version": "m1",
            "outputs": {
                "structure_checksum": "badsha",
                "extrapolation_monitor": {"extrapolation_failure": True},
            },
        }
    )
    publish_analysis_products(state, tmp_path)
    assert state["analysis_publications"]["dft_error"]["status"] == "not_ready"
    assert not (tmp_path / "latest/dft_error").exists()
    archives = list((tmp_path / "history/filtered_dft_latest").iterdir())
    assert len(archives) == 2
    assert all((path / "energy_parity.png").is_file() for path in archives)
    assert len(state["dft_dataset_records"]) == 1


def test_ehull_points_keep_zero_and_use_mev_per_atom():
    from phase_agent.analysis.phase.ehull_plot import plot_point

    row = {"x_Na_per_O2": "0.5", "ehull_eV_per_atom": "0.025", "phase": "O3"}
    assert plot_point(row) == (0.5, 25.0, "O3", False)
    assert plot_point(dict(row, ehull_eV_per_atom="0", is_stable="True")) == (0.5, 0, "O3", True)
    for value in ("", "nan", "inf", "-0.1"):
        assert plot_point(dict(row, ehull_eV_per_atom=value)) is None


def test_ehull_render_failure_does_not_block_phase_publication(tmp_path, monkeypatch):
    from phase_agent.analysis.phase import ehull_plot

    def fail(folder, *args):
        (folder / "ehull.png").write_bytes(b"incomplete")
        raise RuntimeError("injected failure")

    monkeypatch.setattr(ehull_plot, "write_ehull_plot", fail)
    state = phase_state()
    publish_analysis_products(state, tmp_path)
    publication = state["analysis_publications"]["phase_diagram"]
    assert publication["status"] == "completed", publication
    folder = Path(publication["directory"])
    assert not (folder / "ehull.png").exists()
    assert "Ehull unavailable" in (folder / "report.md").read_text("utf8")
