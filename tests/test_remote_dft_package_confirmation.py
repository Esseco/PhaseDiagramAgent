import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from phase_agent.tools.remote.openssh_runtime import OpenSSHJobScheduler
from phase_agent.tools.remote.transport import LocalMirrorTransport
from phase_agent.tools.remote.verified_mock import FileBackedMockRemoteScheduler
from phase_agent.tools.remote.workflow import submit_remote, sync_tasks
from phase_agent.tools.step_runner.file_protocol import read_json, write_json


@pytest.fixture
def dft_batch(tmp_path):
    local, remote = tmp_path / "local", tmp_path / "remote"
    state_path = tmp_path / "state.json"
    batch = local / "b"
    batch.mkdir(parents=True)
    for name in ("submit.sbatch", "manifest.json", "batch.snapshot.json", "POSCAR"):
        (batch / name).write_text("original", encoding="utf-8")
    write_json(state_path, {"slurm_batches": [{
        "batch_id": "b", "requires_dft_confirmation": True, "status": "prepared",
        "manifest_path": str(batch / "manifest.json"), "script_path": str(batch / "submit.sbatch"),
    }]})
    sync_tasks(state_path, local_batch_root=local, remote_batch_root=remote,
               transport=LocalMirrorTransport())
    remote_path = Path(read_json(state_path)["slurm_batches"][0]["remote_path"])
    return state_path, batch, remote_path


@pytest.mark.parametrize("name", ["submit.sbatch", "manifest.json", "POSCAR", "unexpected"])
def test_remote_dft_drift_consumes_confirmation(dft_batch, tmp_path, name):
    state_path, _, remote = dft_batch
    scheduler = FileBackedMockRemoteScheduler(tmp_path / "receipts")
    code = submit_remote(state_path, scheduler=scheduler)["confirmation_code"]
    target = remote / name
    original = target.read_bytes() if target.exists() else None
    target.write_text("changed", encoding="utf-8")

    result = submit_remote(state_path, scheduler=scheduler, confirm_dft=code)
    assert result["reason"] == "remote_package_changed"
    assert scheduler.submit_calls == 0
    batch = result["state"]["slurm_batches"][0]
    assert batch["status"] == "synced" and "dft_confirmation" not in batch

    if original is None:
        target.unlink()
    else:
        target.write_bytes(original)
    replacement = submit_remote(state_path, scheduler=scheduler, confirm_dft=code)
    assert replacement["confirmation_code"] != code
    result = submit_remote(state_path, scheduler=scheduler, confirm_dft=replacement["confirmation_code"])
    assert result["status"] == "submitted"
    assert scheduler.submit_calls == 1


def test_confirmation_is_bound_to_one_remote_batch(dft_batch, tmp_path):
    state_path, _, _ = dft_batch
    scheduler = FileBackedMockRemoteScheduler(tmp_path / "receipts")
    state = read_json(state_path)
    first = state["slurm_batches"][0]
    # Even identical bytes do not authorize two different batches.
    second = dict(first, batch_id="second")
    state["slurm_batches"].append(second)
    write_json(state_path, state)

    def send(code=None):
        return submit_remote(state_path, scheduler=scheduler, confirm_dft=code)

    pending = send()
    pending["state"]["slurm_batches"][0]["checksum"] = "changed"
    write_json(state_path, pending["state"])
    updated = send(pending["confirmation_code"])
    assert scheduler.submit_calls == 0
    next_batch = send(updated["confirmation_code"])
    assert next_batch["batch_id"] == "second" and scheduler.submit_calls == 1
    assert send(updated["confirmation_code"])["status"] == "dft_confirmation_required"
    assert scheduler.submit_calls == 1
    assert send(next_batch["confirmation_code"])["status"] == "submitted"
    assert scheduler.submit_calls == 2


def test_local_change_requires_resync(dft_batch, tmp_path):
    state_path, batch, _ = dft_batch
    scheduler = FileBackedMockRemoteScheduler(tmp_path / "receipts")
    code = submit_remote(state_path, scheduler=scheduler)["confirmation_code"]
    (batch / "POSCAR").write_text("changed", encoding="utf-8")
    assert submit_remote(state_path, scheduler=scheduler, confirm_dft=code)["reason"] == "local_package_changed"
    assert scheduler.submit_calls == 0


def test_dft_never_falls_back_to_unverified_submit(dft_batch):
    class NoVerification:
        def submit(self, **kwargs):
            pytest.fail("DFT was submitted without verifying the remote package")

    state_path, _, _ = dft_batch
    assert submit_remote(state_path, scheduler=NoVerification())["reason"] == "verified_scheduler_required"


def test_legacy_synced_dft_package_requires_resync(dft_batch, tmp_path):
    state_path, _, _ = dft_batch
    state = read_json(state_path)
    state["slurm_batches"][0].pop("remote_package_digest")
    write_json(state_path, state)
    scheduler = FileBackedMockRemoteScheduler(tmp_path / "receipts")
    assert submit_remote(state_path, scheduler=scheduler)["reason"] == "resync_required"
    assert scheduler.submit_calls == 0


def test_openssh_verified_wrapper_executes_the_same_check_as_local(dft_batch):
    state_path, _, remote = dft_batch
    digest = read_json(state_path)["slurm_batches"][0]["remote_package_digest"]
    script = remote / "submit.sbatch"

    # Execute the guarded Python program locally. Substitute a short fake
    # wrapper which prints a Slurm-style receipt and persists no state.
    def runner(argv, **kwargs):
        python, flag, program, remote_script, wrapper, expected = shlex.split(argv[2])
        assert (python, flag, wrapper) == ("python3", "-c", "/bin/submit-wrapper")
        program = program.replace(
            "[wrapper, script]", "[sys.executable, '-c', 'print(12345)']"
        )
        return subprocess.run([sys.executable, "-B", "-c", program, remote_script, wrapper, expected], **kwargs)

    scheduler = OpenSSHJobScheduler(
        "mock", submit_script="/bin/submit-wrapper", query_script="/bin/query",
        cancel_script="/bin/cancel", runner=runner,
    )
    path = script.as_posix()
    if not path.startswith("/"):
        # OpenSSH validates POSIX paths. The injected runner translates its
        # synthetic relative mapping back to the Windows local fixture.
        path = "/" + path
        run = scheduler.runner
        scheduler.runner = lambda argv, **kwargs: run(
            [*argv[:2], argv[2].replace(path, script.as_posix())], **kwargs
        )
    assert scheduler.submit_verified(script_path=path, submission_token="t", expected_digest=digest)["job_id"] == "12345"
    script.unlink()
    assert scheduler.submit_verified(script_path=path, submission_token="t", expected_digest=digest) == {
        "status": "dft_package_mismatch"
    }
