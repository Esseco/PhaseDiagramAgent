import json
from threading import RLock
from types import SimpleNamespace

import pytest

from phase_agent.runtime.relax_mc_delivery import deliver
from phase_agent.tools.remote.transfer_bundle import checksum, create_bundle


def fixture(tmp_path):
    project = tmp_path / "project"
    work = project / "workflow_state"
    work.mkdir(parents=True)
    batch = project / "batch"
    out = project / "batch_output"
    out.mkdir()
    record = {"directory": str(batch), "expected_results_archive": str(out / "results.zip"),
              "plan_checksum": "p", "model_version": "m", "config_version": "c", "status": "prepared"}
    state = {"active_model_version": "m", "relax_mc_batches": {"b": record}}
    (work / "state.json").write_text(json.dumps(state))
    source_root = tmp_path / "remote"
    source_root.mkdir()
    (source_root / "result_summary.json").write_text(json.dumps({"bundle_id":"b", "plan_checksum":"p", "model_version":"m", "config_version":"c", "status":"completed", "task_count":1}))
    (source_root / "workflow_state.json").write_text(json.dumps({"tasks":[{"task_id":"t", "status":"completed"}]}))
    archive = tmp_path / "return.zip"
    create_bundle(source_root, list(source_root.iterdir()), archive, kind="results")
    control = SimpleNamespace(state_path=work / "state.json", chat_handler=SimpleNamespace(lock=RLock()))
    return control, archive, out / "results.zip"


def test_verified_delivery_and_idempotence(tmp_path):
    c, archive, target = fixture(tmp_path)
    kwargs = {"bundle_id":"b", "archive_path":str(archive), "archive_sha256":checksum(archive)}
    assert deliver(c, **kwargs)["status"] == "delivered"
    assert checksum(target) == checksum(archive)
    assert deliver(c, **kwargs)["status"] == "already_present"
    assert not list(target.parent.glob("*.part"))


def test_invalid_binding_and_conflict_do_not_overwrite(tmp_path):
    c, archive, target = fixture(tmp_path)
    kwargs = {"bundle_id":"wrong", "archive_path":str(archive), "archive_sha256":checksum(archive)}
    with pytest.raises(ValueError, match="unknown_or_cancelled"):
        deliver(c, **kwargs)
    assert not target.exists()
    target.write_bytes(b"existing")
    kwargs["bundle_id"] = "b"
    with pytest.raises(ValueError, match="conflicting_target"):
        deliver(c, **kwargs)
    assert target.read_bytes() == b"existing"


def test_source_digest_is_required(tmp_path):
    c, archive, target = fixture(tmp_path)
    with pytest.raises(ValueError, match="checksum_mismatch"):
        deliver(c, bundle_id="b", archive_path=str(archive), archive_sha256="bad")
    assert not target.exists()


@pytest.mark.parametrize("name", ["other", "state", "current"])
def test_isolated_run_rejects_registered_return_into_a_sibling(tmp_path, name):
    control, archive, target = fixture(tmp_path)
    other = tmp_path / name
    other.mkdir()
    if name != "other":
        (other / "agent_runtime.json").write_text('{"state_path":"state.json"}', encoding="utf-8")
    state = json.loads(control.state_path.read_bytes())
    control.state_path = other / "state.json"
    control.state_path.write_text(json.dumps(state), encoding="utf-8")
    args = dict(bundle_id="b", archive_path=archive, archive_sha256=checksum(archive))
    with pytest.raises(ValueError, match="return_delivery_invalid_target"):
        deliver(control, **args)
    assert not target.exists()

    own = other / "batch_output" / "results.zip"
    own.parent.mkdir()
    state["relax_mc_batches"]["b"]["expected_results_archive"] = str(own)
    control.state_path.write_text(json.dumps(state), encoding="utf-8")
    assert deliver(control, **args)["status"] == "delivered"
    assert deliver(control, **args)["status"] == "already_present"
    assert own.read_bytes() == archive.read_bytes() and not target.exists()


def test_manual_return_is_confined_to_the_selected_run(tmp_path):
    from phase_agent.runtime.manual_return_delivery import deliver as deliver_manual

    run = tmp_path / "run"
    run.mkdir()
    control = SimpleNamespace(state_path=run / "state.json", chat_handler=SimpleNamespace(lock=RLock()))
    payload = tmp_path / "task.json"
    payload.write_text("{}", encoding="utf-8")
    archive = tmp_path / "manual.results.zip"
    create_bundle(
        tmp_path, [payload], archive, kind="results",
        binding={"batch": "manual", "input_sha256": checksum(payload)},
    )
    archives = [{"archive_path": archive, "archive_sha256": checksum(archive)}]
    for root in (tmp_path / "sibling", run):
        output = root / "manual_output"
        output.mkdir(parents=True)
        handoff = {
            "layout_version": 4,
            "folder": str(root / "manual_input"),
            "return_directory": str(output),
            "import_directory": str(root / "import"),
            "upload_archive": str(payload),
        }
        control.state_path.write_text(
            json.dumps({"slurm_batches": [{"handoff": handoff}]}), encoding="utf-8"
        )
        if root != run:
            with pytest.raises(ValueError, match="manual_return_directory_invalid"):
                deliver_manual(control, return_directory=output, archives=archives)
            assert not list(output.iterdir())
        else:
            result = deliver_manual(control, return_directory=output, archives=archives)
            assert result["status"] == "delivered"
            assert (output / archive.name).read_bytes() == archive.read_bytes()
