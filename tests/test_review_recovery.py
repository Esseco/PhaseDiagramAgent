import json
from pathlib import Path

import pytest
from PIL import Image

from phase_agent.analysis.feedback.analysis_steps import _hash
from phase_agent.analysis.feedback.review_recovery import scope_digest, organize_clean_outputs
from phase_agent.runtime.codex.mcp import CodexMcpServer


def example(tmp_path):
    root = tmp_path / "outputs"
    phase = root / "epoch0" / "phase_diagram" / "run01"
    phase.mkdir(parents=True)
    internal = tmp_path / ".phase"
    internal.mkdir()
    (internal / "config_session.json").write_text("{}")
    runtime = tmp_path / "agent_runtime.json"
    runtime.write_text(
        json.dumps(dict(state_path=".phase/state.json", phase_diagram_directory="outputs"))
    )
    task = dict(
        task_id="a",
        task_key="k",
        structure_id="s",
        stage="relax_and_feature",
        model_version="m",
        config_version="v",
        relax_mc_bundle_id="b",
        status="pending",
    )
    state = dict(tasks=[task], analysis_output_directory=str(root), relax_mc_batches={"b": {}})
    (internal / "state.json").write_text(json.dumps(state))
    Image.new("RGB", (10, 10)).save(phase / "main.png")
    (phase / "data.csv").write_text(
        "record_id,phase,x_Na_per_O2,eform_per_O2\na,O1,0,0\nb,O1,0.5,-0.1\nc,O3,1,0\n"
    )
    files = {p.relative_to(root).as_posix(): _hash(p) for p in phase.iterdir()}
    prefix = phase.relative_to(root).as_posix()
    batch = dict(
        bundle_id="b",
        epoch="epoch0",
        count=1,
        scope_sha256=scope_digest([task]),
        label="Relax",
        detail="external",
        source="cluster/results.zip",
        sha256="1" * 64,
    )
    step = dict(
        id="h",
        epoch="epoch0",
        model="m",
        kind="update_phasediagram",
        ordinal=0,
        scope="test",
        files={"main.png": prefix + "/main.png", "phase_diagram.csv": prefix + "/data.csv"},
    )
    return (
        root,
        state,
        dict(root=str(root), steps=[step], checksums=files, batches=[batch], archive=[prefix]),
    )


def test_clean_recovery_through_agent(tmp_path):
    root, state, req = example(tmp_path)
    server = CodexMcpServer(runtime_config=tmp_path / "agent_runtime.json", analysis_only=True)
    for _ in range(2):
        result = server._call_tool(
            "phase_plot", dict(organize_analysis=True, recovered_evidence=req)
        )
        assert result["external_computation"]["bound_relaxations"] == {"b": 1}
    assert (root / "epoch0/phase_diagram/0_update_phasediagram/hd_cross.png").is_file()
    assert (root / "epoch0/phase_diagram/run01/main.png").samefile(
        root / "history/epoch0/phase_diagram/run01/main.png"
    )
    assert json.loads((tmp_path / ".phase/state.json").read_text()) == state
    assert not (root / "latest").exists()
    assert "0_update_phasediagram" in (root / "epoch0/README.md").read_text(encoding="utf8")


def test_preflight_mismatch(tmp_path):
    root, state, req = example(tmp_path)
    for k in ["scope_sha256", "sha256"]:
        bad = {**req, "batches": [{**req["batches"][0], k: "bad"}]}
        with pytest.raises(ValueError):
            organize_clean_outputs(state, root, bad)
    (root / "epoch0/phase_diagram/run01/data.csv").write_text("changed")
    with pytest.raises(ValueError, match="checksum"):
        organize_clean_outputs(state, root, req)
    assert not (root / "history").exists()
    assert not (tmp_path / ".phase/analysis/steps").exists()


def test_protect_only_matching_scope(tmp_path):
    from phase_agent.analysis.feedback.review_recovery import externally_finished
    from phase_agent.tools.relax_mc_batch.revise_delivery import _pending_scope

    root, state, req = example(tmp_path)
    organize_clean_outputs(state, root, req)
    assert externally_finished(state) == {"b": ["a"]}
    from phase_agent.tools.relax_mc_batch.plan import batch_facts
    from phase_agent.runtime.waiting_files_presentation import waiting_file_lines
    from phase_agent.runtime.result_recovery_status import result_recovery_facts

    state["relax_mc_batches"]["b"]["bundle_id"] = "b"
    assert batch_facts(state)[0]["status"] == "external_completed_pending_verification"
    assert result_recovery_facts(state)[0]["kind"] == "external_completed_pending_verification"
    assert "不要重投" in waiting_file_lines(state)[0]
    more = {
        **req,
        "batches": [
            *req["batches"],
            dict(
                label="DFT",
                detail="done",
                source="cluster/df",
                count=1,
                epoch="epoch0",
                sha256="2" * 64,
            ),
        ],
    }
    assert len(organize_clean_outputs(state, root, more)["external_computation"]["batches"]) == 2
    with pytest.raises(ValueError, match="external_recovery_conflict"):
        organize_clean_outputs(state, root, req)
    with pytest.raises(ValueError, match="do_not_repackage"):
        _pending_scope(state, "b", {"a"})
    state["tasks"][0]["model_version"] = "another"
    assert not externally_finished(state)


def test_clean_organization_lists_unregistered_without_moving(tmp_path):
    from phase_agent.analysis.feedback.analysis_output_organization import organize_analysis_outputs

    root, state, _ = example(tmp_path)
    assert organize_analysis_outputs(state, root)["epochs"] == ["epoch0"]
    assert "run01" in (root / "epoch0/README.md").read_text(encoding="utf8")
    assert not (root / "history").exists()


def test_bad_archive_cannot_move_live_outputs(tmp_path):
    root, state, req = example(tmp_path)
    req["archive"] = ["epoch0/phase_diagram/latest"]
    with pytest.raises(ValueError, match="invalid_review_archive"):
        organize_clean_outputs(state, root, req)
    assert not (root / "history").exists()
