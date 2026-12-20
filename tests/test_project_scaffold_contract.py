import json
from pathlib import Path

import pytest

from phase_agent.runtime.local_project_launcher import create_project


@pytest.mark.parametrize("mode", ["debug", "automatic"])
def test_new_project_has_one_entry_and_one_action_per_turn(tmp_path, mode):
    config = create_project(tmp_path / mode, registry=tmp_path / "registry.json", execution_mode=mode)
    settings = json.loads(config.read_text(encoding="utf-8"))
    assert settings["run_steps_per_click"] == 1
    assert settings["project_layout"] == "clean_v2"
    assert (config.parent / "run_project.py").is_file()
    assert (config.parent / "inputs/structures").is_dir()
    assert (config.parent / "inputs/references").is_dir()
    assert (config.parent / "outputs/latest").is_dir()
    assert (config.parent / "runs").is_dir()
    assert not (config.parent / "phase_agent").exists()
    assert not (config.parent / ".phase/state.json").exists()
    assert not (config.parent / "workflow_state").exists()
    assert not (config.parent / "analysis_outputs").exists()
    assert not (config.parent / "交互记录").exists()
    assert "run_project.py --check" in (config.parent / "README.md").read_text(encoding="utf-8")


def test_entry_never_starts_services_when_checking(tmp_path, monkeypatch):
    from phase_agent.runtime import local_project_launcher as launcher
    config = create_project(tmp_path / "project", registry=tmp_path / "registry.json")
    monkeypatch.setattr(launcher, "start_agent", lambda *a, **k: pytest.fail("service started"))
    monkeypatch.setattr(launcher, "register_project", lambda *a, **k: pytest.fail("read-only modified registry"))
    assert launcher.main(["--project", str(config), "--check"]) == 0


def test_history_dft_setup_is_optional_and_roundtrips(tmp_path):
    from phase_agent.configuration.session.project_config_json import expand_project_config
    from phase_agent.configuration.session.split_project_config import (
        patch_split_project, read_document,
    )

    root = create_project(tmp_path / "project", registry=tmp_path / "registry.json").parent
    path = root / "inputs/search_config.json"
    initial = read_document(path)
    assert initial["config"]["history_dft"]["enabled"] is False
    patch_split_project(path, {
        "history_dft.enabled": True,
        "history_dft.manifest": "archive/history.json",
        "history_dft.system_id": "test-system",
        "history_dft.protocol_id": "test-protocol",
    })
    config = expand_project_config(read_document(path), source=path)
    assert {k: config["history_dft"][k] for k in ("enabled", "manifest", "system_id", "protocol_id")} == {
        "enabled": True,
        "manifest": str((path.parent / "archive/history.json").resolve()),
        "system_id": "test-system",
        "protocol_id": "test-protocol",
    }


def test_existing_user_entry_is_not_overwritten(tmp_path):
    from phase_agent.configuration.runtime.project_template import write_project_entry
    root = tmp_path / "project"
    root.mkdir()
    path = root / "run_project.py"
    path.write_text("my own entry")
    with pytest.raises(FileExistsError):
        write_project_entry(root)
    assert path.read_text() == "my own entry"


def test_partial_publication_cleans_only_owned_files(tmp_path, monkeypatch):
    from phase_agent.configuration.session import project_scaffold as scaffold
    root = tmp_path / "project"
    mother = root / "structures/reference_structures/O3.vasp"
    mother.parent.mkdir(parents=True)
    mother.write_text("preexisting scientific input")
    original = scaffold.shutil.copyfileobj
    calls = []
    def interrupted(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise OSError("synthetic disk failure")
        return original(*args, **kwargs)
    monkeypatch.setattr(scaffold.shutil, "copyfileobj", interrupted)
    with pytest.raises(OSError, match="synthetic disk failure"):
        create_project(root, registry=tmp_path / "registry.json")
    assert mother.read_text() == "preexisting scientific input"
    assert not (root / "agent_runtime.json").exists()
    assert not list(root.glob(".project-*"))
    assert not (root / "parameters").exists()


def test_new_project_output_navigation_and_publication(tmp_path):
    from phase_agent.analysis.feedback.export_dft_products import export_dft_products

    root = create_project(tmp_path / "新项目 demo", registry=tmp_path / "registry.json").parent
    outputs = root / "outputs"
    assert "[结果总览](outputs/README.md)" in (root / "README.md").read_text("utf8")
    guide = outputs / "README.md"
    assert "首次发布" in guide.read_text("utf8")
    from tests.test_analysis_publication import phase_state

    state = phase_state()
    for _ in range(2):
        export_dft_products(state, outputs)
        assert not (root / "workflow_state").exists()
        assert (root / ".phase/analysis/output_index.md").is_file()
        text = guide.read_text("utf8")
        assert "首次发布" not in text
        assert "../runs/" in text
        assert not (root / "analysis_outputs").exists()
        for name in ("summary/training_parity.md", "summary/round_dft_parity.md", "latest/README.md"):
            assert name in text and (outputs / name).is_file()
        assert (outputs / "summary/Round_Error_MAE_by_epoch.csv").is_file()
        assert not (outputs / "latest/Round_Error").exists()
        for view in ("latest", "epoch0"):
            page = (outputs / view / "README.md").read_text("utf8")
            assert "main.png" in page and "phase_diagram.csv" in page
            assert "ehull.png" in page
            assert "电压未就绪" in page and "voltage_curve.png" not in page
        assert "../summary/round_dft_parity.md" in (outputs / "latest/README.md").read_text("utf8")
