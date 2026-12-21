"""Use the existing dispatcher for DFT jobs created after HPC DIRECT selection."""

from __future__ import annotations

import json
from pathlib import Path


def prepare_parent_first_dft_handoff(input_dir, result_dir, operation_dir):
    """Prepare only; the existing dispatcher owns submission and replay checks."""
    from phase_agent.tools.remote.submission_handoff import prepare_handoff
    from phase_agent.tools.workflows.parent_first_dft import prepare_parent_first_dft

    operation = Path(operation_dir)
    settings = json.loads((Path(input_dir) / "input_manifest.json").read_text(encoding="utf8")).get(
        "dft_settings"
    )
    directory = operation / "inputs" / "batch"
    prepared = prepare_parent_first_dft(input_dir, result_dir, directory, settings)
    from phase_agent.tools.remote.slurm_walltime import (
        apply_slurm_time,
        estimate_slurm_walltime,
    )

    dft_time = estimate_slurm_walltime("dft_single_point", count=1)["slurm_time"]
    scripts = [directory / row["directory"] / "submit_gpu.sh" for row in prepared["tasks"]]
    for script_file in scripts:
        if script_file.is_file():
            raw = script_file.read_text(encoding="utf8")
            updated = apply_slurm_time(raw, dft_time, overwrite=False)
            if updated != raw:
                script_file.write_text(updated, encoding="utf8", newline="\n")
    handoff = prepare_handoff(operation, scripts, requires_dft_confirmation=True)
    if not handoff or handoff.get("job_count") != prepared["task_count"]:
        raise ValueError("parent_first_dft_handoff_invalid")
    return {
        "status": "prepared",
        "submitted": False,
        "dft_manifest": str(directory / "dft_manifest.json"),
        "task_count": prepared["task_count"],
        "handoff": handoff,
    }
