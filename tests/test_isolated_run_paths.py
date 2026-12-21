from pathlib import Path
from phase_agent.runtime.isolated_run_paths import isolate_runtime_outputs


def test_all_standard_outputs_are_inside_new_run(tmp_path):
    original = {"state_path": "old/state.json", "qbc": {"output_path": "old/qbc.json"},
                "mlip": {"model": "shared-model"}}
    config, paths = isolate_runtime_outputs(original, tmp_path / "new")
    root = (tmp_path / "new").resolve()
    for key, value in config.items():
        if key.endswith("_path") or key.endswith("_directory"):
            assert Path(value).is_relative_to(root)
    assert Path(config["qbc"]["output_path"]).is_relative_to(root)
    assert original["qbc"]["output_path"] == "old/qbc.json"
    assert config["mlip"] == original["mlip"]


def test_run_keeps_shared_inputs_and_rebinds_all_outputs(tmp_path):
    import json

    import pytest

    from phase_agent.configuration.session.resolve_workspace_paths import default_workspace_storage
    from phase_agent.runtime.codex.offline import CodexOffline
    from phase_agent.runtime.isolated_run_paths import publish_run_descriptor
    from phase_agent.runtime.local_project_launcher import validate_project_paths
    from phase_agent.runtime.runtime_config_io import runtime_phase_references
    from phase_agent.tools.step_runner.file_protocol import write_json

    original = tmp_path / "diagrams" / "diagram_default" / "agent_runtime.json"
    write_json(tmp_path / "system.json", {"default_diagram": "diagram_default"})
    write_json(tmp_path / "inputs" / "phases.json", {"O3": "inputs/O3.vasp"})
    settings = {
        "shared_dft": {"diagram_id": "diagram_default"},
        "phase_references_path": "inputs/phases.json",
        "phase_diagram_directory": str(tmp_path / "analysis_outputs"),
        "new_runs_directory": str(tmp_path / "runs"),
        "manual_upload": {"batches_directory": str(tmp_path / "submissions")},
    }
    write_json(original, settings)
    config = {"storage": default_workspace_storage(tmp_path)}
    session = {"status": "confirmed", "confirmed_snapshot": {"config": config}}
    source = original
    for root in (tmp_path / "runs/one", tmp_path / "runs/one/open_webui_runs/two"):
        source = publish_run_descriptor(settings, session, root, source_config=source)
        settings = json.loads(source.read_text(encoding="utf-8"))
        validate_project_paths(source)
        assert Path(settings["source_runtime_config"]) == original
        assert Path(settings["manual_upload"]["batches_directory"]) == root / "submissions"
        assert Path(settings["phase_diagram_directory"]) == root / "analysis_outputs"
        references = runtime_phase_references(
            settings, config, root, Path(settings["phase_references_path"])
        )
        assert references == {"O3": str(tmp_path / "inputs/O3.vasp")}
    outside = tmp_path / "sibling" / "session.json"
    write_json(source, {**settings, "config_session_path": str(outside)})
    with pytest.raises(ValueError, match="isolated_run_config_session_path_mismatch"):
        CodexOffline(source)
    assert not outside.exists()
    settings["runtime_storage_override"]["workspace_root"] = str(tmp_path)
    write_json(source, settings)
    with pytest.raises(ValueError, match="isolated_run_workspace_mismatch"):
        validate_project_paths(source)
