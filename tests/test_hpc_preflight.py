"""No real clusters, scientific data or scheduler execution."""

from pathlib import Path
import subprocess

import pytest

from phase_agent.tools.slurm.hpc_policy import check_profiles, inspect_job
from phase_agent.tools.relax_mc_batch import run
from phase_agent.tools.remote.submission_handoff import DRIVER, write_dispatch_entry


def script(partition, mem):
    return f"#!/bin/bash\n#SBATCH --partition={partition}\n#SBATCH --gres=gpu:1\n#SBATCH --mem={mem}\ntrue\n"


def test_second_partition_rejected_before_materializing_first_worker(monkeypatch, tmp_path):
    called = []
    monkeypatch.setattr(run, "ManualUploadBatchRunner", lambda *args, **kwargs: called.append(1))
    profiles = {
        "mlip_gpu": {
            "partition_pool": ["v100m3", "v100g32"],
            "slurm_options": {"partition": "v100m3", "mem": "32768M", "gres": "gpu:1"},
        }
    }
    with pytest.raises(ValueError, match="v100g32.*30720"):
        run.prepare_wave(tmp_path, {}, None, {"stage_profiles": profiles})
    assert not called
    assert not list(tmp_path.iterdir())
    profiles["mlip_gpu"]["slurm_options"]["mem"] = "30G"
    assert len(check_profiles(profiles)) == 2


def test_invalid_final_child_does_not_mark_intent(monkeypatch, tmp_path):
    called = []
    monkeypatch.setattr(run, "checkpoint", lambda *args: called.append("checkpoint"))
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: called.append("sbatch"))
    target = tmp_path / "job.sh"
    target.write_bytes(script("v100g32", "32G").encode())
    record = {}
    with pytest.raises(ValueError, match="30720"):
        run.submit_once(tmp_path, {}, None, run.SlurmIO(), record, target)
    assert record == {}
    with pytest.raises(ValueError, match="30720"):
        run.SlurmIO().submit(target)
    assert not called


def test_portable_dispatcher_has_identical_guard(tmp_path):
    namespace = {"__name__": "portable"}
    exec(compile(DRIVER, "dispatch_tasks.py", "exec"), namespace)
    for check in (namespace["inspect_job"], inspect_job):
        with pytest.raises(ValueError, match="30720"):
            check(script("v100g32", "32G"))
        check(script("v100g32", "30G"))
    target, _ = write_dispatch_entry(
        tmp_path, script("v100m3", "30G") + "source /opt/conda/bin/activate\nconda activate mace\n"
    )
    text = Path(target).read_text()
    assert text.index('confirmation="${1:-}"') < text.index("set --") < text.index("source /opt")
    assert 'dispatch_tasks.py "$PWD" "$confirmation"' in text


def test_bj_controller_uses_supported_python_without_changing_the_vasp_job(tmp_path):
    first = "#!/bin/bash\n#SBATCH -p v100g32\n#SBATCH --gres=gpu:1\nvasp_std\n"
    target, _ = write_dispatch_entry(tmp_path, first)
    script_text = target.read_text()
    assert "conda activate /data/home/lichaoyue/.conda/envs/mace" in script_text
    assert "#SBATCH --partition=v100g32" in script_text
    assert "vasp_std" not in script_text
    inspect_job(script_text, "BJ", strict=True, has_args=True)
