from pathlib import Path

import pytest

from phase_agent.tools.relax_mc_batch.files import read, write
from phase_agent.tools.relax_mc_batch.recover_initial_submission import recover_initial_submission
from phase_agent.tools.relax_mc_batch.run import SlurmIO
from phase_agent.tools.remote.integrity import file_checksum


@pytest.fixture
def interrupted_wave(tmp_path):
    batches, tasks = [], []
    bundle = "relax-mc-test"
    for i in range(1, 5):
        batch_id, tid = f"remote-{i}", f"task-{i}"
        folder = tmp_path / batch_id
        folder.mkdir()
        script = folder / "submit.sh"
        script.write_text(
            f"#!/bin/bash\n#SBATCH --job-name={bundle}-{batch_id}\n#SBATCH --partition=v100g32\n#SBATCH --gres=gpu:1\n#SBATCH --mem=32G\ntrue\n",
            encoding="utf-8",
        )
        batch = {"batch_id": batch_id, "task_ids": [tid], "script_path": str(script)}
        identity = {"task_id": tid, "batch_id": batch_id, "task_key": tid, "task_checksum": tid}
        task = {
            **identity,
            "relax_mc_bundle_id": bundle,
            "stage": "relax_and_feature",
            "input_path": str(folder / "task.json"),
            "result_path": str(folder / "result.json"),
        }
        write(task["input_path"], identity)
        if i == 1:
            batch.update(job_id="101", submission_state="submitted")
            write(task["result_path"], {**identity, "status": "completed"})
            write(
                folder / "task.finished.json",
                {
                    **identity,
                    "status": "completed",
                    "result_checksum": file_checksum(task["result_path"]),
                },
            )
        if i == 2:
            batch["submission_state"] = "submitting"
        batches.append(batch)
        tasks.append(task)
    write(
        tmp_path / "batch.json",
        {
            "bundle_id": bundle,
            "stage_profiles": {
                "mlip_gpu": {
                    "stages": ["relax_and_feature"],
                    "partition_pool": ["v100m3", "v100g32"],
                }
            },
        },
    )
    write(tmp_path / "transfer_manifest.json", {"files": []})
    write(
        tmp_path / "manager_checkpoint.json",
        {"boundary": {"P": ["O3"], "H": {"max_det": 16}, "TM_ratio": {"Mn": 1}}},
    )
    write(
        tmp_path / "workflow_state.json",
        {
            "relax_mc_remote": {
                "phase": 0,
                "status": "failed",
                "phase_controllers": {"0": {"batch_ids": [row["batch_id"] for row in batches]}},
            },
            "slurm_batches": batches,
            "tasks": tasks,
        },
    )
    rows = [["100", bundle, "FAILED", "1:0"], ["101", bundle + "-remote-1", "COMPLETED", "0:0"]]
    return tmp_path, rows


class FakeSlurm:
    def __init__(self):
        self.calls = []
        self.fail = False

    def submit(self, path, *, dependency=None):
        self.calls.append((Path(path), dependency))
        if self.fail:
            raise RuntimeError("lost response")
        return str(101 + len(self.calls))


def recover(wave, **kwargs):
    root, rows = wave
    return recover_initial_submission(
        root,
        since="2026-12-14",
        partition="v100m3",
        scheduler=lambda _: ([], rows),
        **kwargs,
    )


def test_recovers_only_unsubmitted_shards(interrupted_wave):
    root, _ = interrupted_wave
    io = FakeSlurm()
    checkpoint = root / "workflow_state.json"
    before = file_checksum(checkpoint)
    preview = recover(interrupted_wave, io=io)
    assert file_checksum(checkpoint) == before
    assert not io.calls
    assert preview["retry_task_count"] == 3
    assert preview["preserved_task_count"] == 1
    retained = root / "remote-1" / "result.json"
    retained_hash = file_checksum(retained)
    outcome = recover(interrupted_wave, expected_plan=preview["plan_id"], io=io)
    assert outcome["gpu_job_ids"] == ["101", "102_1", "102_2", "102_3"]
    assert io.calls[-1][1] == "afterany:101:102"
    assert len(io.calls) == 2
    script = io.calls[0][0].read_text()
    assert "--array=1-3" in script and "remote-1" not in script
    assert all(f"remote-{i}" in script for i in range(2, 5))
    assert all("--partition=v100m3" in p.read_text() for p, _ in io.calls[:-1])
    assert "--partition=v100g32" in (root / "remote-2" / "submit.sh").read_text()
    assert all("--mem=30G" in p.read_text() for p, _ in io.calls[:-1])
    assert "--mem=32G" in (root / "remote-2" / "submit.sh").read_text()
    assert file_checksum(retained) == retained_hash


def test_blocks_stale_plan_or_unrecorded_job(interrupted_wave):
    _, rows = interrupted_wave
    io = FakeSlurm()
    with pytest.raises(ValueError, match="plan_changed"):
        recover(interrupted_wave, expected_plan="wrong", io=io)
    rows.append(["102", "relax-mc-test-remote-2", "COMPLETED", "0:0"])
    with pytest.raises(ValueError, match="unrecorded_job_found"):
        recover(interrupted_wave, io=io)
    assert not io.calls


def test_lost_retry_receipt_cannot_be_replayed(interrupted_wave):
    root, _ = interrupted_wave
    io = FakeSlurm()
    preview = recover(interrupted_wave, io=io)
    io.fail = True
    with pytest.raises(RuntimeError, match="lost response"):
        recover(interrupted_wave, expected_plan=preview["plan_id"], io=io)
    state = read(root / "workflow_state.json")
    assert (
        state["relax_mc_remote"]["initial_submission_recovery"]["status"] == "submission_uncertain"
    )
    with pytest.raises(ValueError, match="requires_failed_initial"):
        recover(interrupted_wave, expected_plan=preview["plan_id"], io=io)
    assert len(io.calls) == 1


def test_resume_checks_whole_wave_before_any_new_submission(interrupted_wave, monkeypatch):
    from types import SimpleNamespace
    from phase_agent.tools.relax_mc_batch import dependencies

    root, _ = interrupted_wave
    state = read(root / "workflow_state.json")
    io = FakeSlurm()
    monkeypatch.setattr(dependencies, "prepare_wave", lambda *args: (state, None))
    batches = state["slurm_batches"]
    batches[1].pop("submission_state")
    batches[-1]["submission_state"] = "submitted"
    with pytest.raises(RuntimeError, match="receipt_uncertain"):
        dependencies.submit_phase(root, state, SimpleNamespace(data={}), {}, io)
    with pytest.raises(ValueError, match="unrecorded_job_found"):
        write(root / "workflow_state.json", state)
        recover(interrupted_wave, io=io)
    assert io.calls == []


def test_confirmed_job_is_never_submitted_twice(interrupted_wave):
    from types import SimpleNamespace
    from phase_agent.tools.relax_mc_batch.run import submit_once

    root, _ = interrupted_wave
    state = read(root / "workflow_state.json")
    io = FakeSlurm()
    batch = state["slurm_batches"][-1]
    # The idempotence test needs an admissible new submission, not the rejected legacy file.
    Path(batch["script_path"]).write_bytes(b"#!/bin/bash\n#SBATCH -p v100g32 --gres=gpu:1 --mem=30G\ntrue\n")
    manager = SimpleNamespace(data=read(root / "manager_checkpoint.json"))
    for _ in range(2):
        assert submit_once(root, state, manager, io, batch, batch["script_path"]) == "102"
    assert len(io.calls) == 1
    assert read(root / "workflow_state.json")["slurm_batches"][-1]["job_id"] == "102"


def test_failed_sbatch_reports_scheduler_stderr(monkeypatch, tmp_path):
    import subprocess

    def reject(command, **kwargs):
        raise subprocess.CalledProcessError(
            1, command, output="", stderr="sbatch: error: invalid partition"
        )

    monkeypatch.setattr(subprocess, "run", reject)
    (tmp_path / "job.sh").write_bytes(b"#!/bin/bash\n#SBATCH -p invalid\ntrue\n")
    with pytest.raises(RuntimeError, match=r"exit 1.*invalid partition"):
        SlurmIO().submit(tmp_path / "job.sh")

def test_single_gpu_defaults_and_existing_bj_pool():
    from phase_agent.tools.relax_mc_batch.plan import profiles

    original = profiles({})
    assert original["mlip_gpu"]["slurm_options"]["mem"] == "30G"
    opts = original["mlip_gpu"]["slurm_options"]
    opts["mem"] = "32G"
    config = {"supercomputer": {"stage_profiles": original}}
    assert profiles(config)["mlip_gpu"]["slurm_options"]["mem"] == "30G"
    assert opts["mem"] == "32G"
    opts["mem"] = "16G"
    assert profiles(config)["mlip_gpu"]["slurm_options"]["mem"] == "16G"


def test_hold_requires_bound_preview_and_never_starts_mc(interrupted_wave):
    io = FakeSlurm()
    preview = recover(interrupted_wave, hold_after_relax=True, io=io)
    with pytest.raises(ValueError, match="plan_changed"):
        recover(interrupted_wave, expected_plan=preview["plan_id"], io=io)
    result = recover(interrupted_wave, hold_after_relax=True, expected_plan=preview["plan_id"], io=io)
    assert result["status"] == "awaiting_relax_review"
    assert len(io.calls) == 1 and io.calls[0][1] is None
    assert "--array=1-3" in io.calls[0][0].read_text()
    assert read(interrupted_wave[0] / "workflow_state.json")["relax_mc_remote"]["status"] == "paused"
