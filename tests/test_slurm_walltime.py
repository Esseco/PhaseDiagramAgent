"""Unit tests for Slurm walltime estimation and #SBATCH --time injection."""

from __future__ import annotations

import json
import re

import pytest

from phase_agent.tools.relax_mc_batch.files import script as render_relax_mc_script
from phase_agent.tools.remote.slurm_walltime import (
    apply_slurm_time,
    estimate_slurm_walltime,
    format_slurm_time,
)
from phase_agent.tools.remote.write_training_submission import write_training_submission


def test_format_and_estimate_slurm_walltime_scaling():
    assert format_slurm_time(45) == "00:45:00"
    assert format_slurm_time(120) == "02:00:00"
    assert format_slurm_time(2880) == "48:00:00"

    pred = estimate_slurm_walltime("mlip_predict", count=50)
    relax_small = estimate_slurm_walltime("mlip_relax", count=10, relax_steps=500)
    relax_large = estimate_slurm_walltime("mlip_relax", count=100, relax_steps=500)
    mc = estimate_slurm_walltime("mlip_mc", count=10, mc_steps=30)
    dft_sp_small = estimate_slurm_walltime("dft_single_point", atom_count=32)
    dft_sp_large = estimate_slurm_walltime("dft_single_point", atom_count=96)
    dft_rlx = estimate_slurm_walltime("dft_relax", atom_count=64)
    train = estimate_slurm_walltime("mlip_training", dataset_size=300, max_epochs=200)
    collect = estimate_slurm_walltime("mlip_training_collect")

    for row in (
        pred,
        relax_small,
        relax_large,
        mc,
        dft_sp_small,
        dft_sp_large,
        dft_rlx,
        train,
        collect,
    ):
        assert re.fullmatch(r"\d{2,}:\d{2}:00", row["slurm_time"])

    assert pred["estimated_minutes"] <= relax_small["estimated_minutes"]
    assert relax_small["estimated_minutes"] < relax_large["estimated_minutes"]
    assert relax_large["estimated_minutes"] <= 180
    assert dft_sp_small["estimated_minutes"] < dft_sp_large["estimated_minutes"]
    assert dft_sp_small["estimated_minutes"] < dft_rlx["estimated_minutes"]
    assert mc["estimated_minutes"] >= 120
    assert collect["slurm_time"] == "00:45:00"


def test_apply_slurm_time_insert_preserve_and_overwrite():
    base = "#!/bin/bash\n#SBATCH --job-name=test\n#SBATCH --gres=gpu:1\npython3 run.py\n"
    inserted = apply_slurm_time(base, "02:30:00")
    assert "#SBATCH --gres=gpu:1\n#SBATCH --time=02:30:00\npython3 run.py" in inserted

    preserved = apply_slurm_time(inserted, "08:00:00", overwrite=False)
    assert "#SBATCH --time=02:30:00" in preserved
    assert "#SBATCH --time=08:00:00" not in preserved

    overwritten = apply_slurm_time(inserted, "08:00:00", overwrite=True)
    assert "#SBATCH --time=08:00:00" in overwritten
    assert "#SBATCH --time=02:30:00" not in overwritten

    with pytest.raises(ValueError, match="invalid_slurm_walltime"):
        apply_slurm_time(base, "02:00:00\nrm -rf /")


def test_relax_mc_script_sets_walltime_only_when_missing():
    profile = {"slurm_options": {"partition": "v100m3", "gres": "gpu:1"}, "shell_preamble": []}
    out = render_relax_mc_script(profile, "python3 run.py", name="b1", walltime="06:00:00")
    assert "#SBATCH --time=06:00:00" in out

    explicit = {
        "slurm_options": {"partition": "v100m3", "time": "12:00:00"},
        "shell_preamble": [],
    }
    out_explicit = render_relax_mc_script(
        explicit, "python3 run.py", name="b2", walltime="06:00:00"
    )
    assert "#SBATCH --time=12:00:00" in out_explicit
    assert "#SBATCH --time=06:00:00" not in out_explicit


def test_write_training_submission_injects_walltime(tmp_path):
    plan = {
        "execution": {
            "mode": "slurm_array",
            "training_models": [{"name": "com_0"}, {"name": "com_1"}],
            "max_parallel_training_jobs": 2,
        },
        "dataset": {"total_structures": 250},
        "training": {"max_num_epochs": 150},
        "main_model": {"final_model": "com_0"},
    }
    (tmp_path / "training_plan.json").write_text(json.dumps(plan), encoding="utf-8")
    write_training_submission(tmp_path, "mace")

    gpu_text = (tmp_path / "GPU.sh").read_text(encoding="utf-8")
    collect_text = (tmp_path / "collect_results.sh").read_text(encoding="utf-8")
    assert re.search(r"(?m)^#SBATCH --time=\d{2,}:\d{2}:00$", gpu_text)
    assert "#SBATCH --time=00:45:00" in collect_text
