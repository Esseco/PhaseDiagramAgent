"""Estimate backfill-friendly Slurm walltimes and inject #SBATCH --time directives."""

from __future__ import annotations

import math
import re
from typing import Any

_TIME_DIRECTIVE_RE = re.compile(r"(?m)^\s*#SBATCH\s+(?:--time(?:=|\s+)|-t\s+)\S+.*$")
_SBATCH_LINE_RE = re.compile(r"(?m)^\s*#SBATCH\b.*$")

_DEFAULT_MIN_MINUTES = 30
_DEFAULT_MAX_MINUTES = 48 * 60
_SAFETY_FACTOR = 1.5


def format_slurm_time(minutes: int | float) -> str:
    """Format a positive minute budget as Slurm HH:MM:SS."""
    total_minutes = max(1, int(math.ceil(float(minutes))))
    hours, rem_minutes = divmod(total_minutes, 60)
    return f"{hours:02d}:{rem_minutes:02d}:00"


def _round_walltime_minutes(
    minutes: float,
    *,
    min_minutes: int = _DEFAULT_MIN_MINUTES,
    max_minutes: int = _DEFAULT_MAX_MINUTES,
) -> int:
    bounded = max(float(min_minutes), min(float(max_minutes), float(minutes)))
    if bounded <= 240:
        step = 15
    elif bounded <= 720:
        step = 30
    else:
        step = 60
    rounded = int(math.ceil(bounded / step) * step)
    return max(min_minutes, min(max_minutes, rounded))


def estimate_slurm_walltime(
    kind: str,
    *,
    count: int = 1,
    atom_count: int | None = None,
    relax_steps: int | None = None,
    mc_steps: int | None = None,
    dataset_size: int | None = None,
    max_epochs: int | None = None,
    safety_factor: float = _SAFETY_FACTOR,
    max_hours: int | None = None,
) -> dict[str, Any]:
    """Return a backfill-friendly Slurm walltime estimate for a submission job."""
    n = max(1, int(count or 1))
    factor = max(1.0, float(safety_factor))
    cap_minutes = max(30, int(max_hours) * 60) if max_hours is not None else _DEFAULT_MAX_MINUTES
    min_minutes = _DEFAULT_MIN_MINUTES

    if kind in {"mlip_predict", "energy_repair"}:
        # ~6s per structure + 5 min model-load overhead
        raw = (5.0 + (n * 6.0) / 60.0) * factor
        cap_minutes = min(cap_minutes, 12 * 60)
        basis = f"predict:{n}_structures"
    elif kind in {"mlip_relax", "relax_and_feature"}:
        steps = max(50, int(relax_steps or 500))
        per_structure = 1.0 * (steps / 500.0)
        raw = (5.0 + n * per_structure) * factor
        cap_minutes = min(cap_minutes, 24 * 60)
        basis = f"mlip_relax:{n}_structures@{steps}_steps"
    elif kind in {"mlip_mc", "deep_search"}:
        steps = max(5, int(mc_steps or 30))
        per_task = 0.35 * steps
        raw = (10.0 + n * per_task) * factor
        cap_minutes = min(cap_minutes, 36 * 60)
        basis = f"mlip_mc:{n}_tasks@{steps}_steps"
    elif kind == "parent_first_sampling":
        raw = (10.0 + n * 2.0) * factor
        cap_minutes = min(cap_minutes, 6 * 60)
        basis = f"parent_first:{n}_parents"
    elif kind == "dft_single_point":
        atoms = max(8, int(atom_count or 48))
        # GPU VASP single-point scales super-linearly with atom count (~15m at 32 atoms)
        per_task = 15.0 * ((atoms / 32.0) ** 1.5)
        raw = (10.0 + n * per_task) * factor
        min_minutes = 60
        cap_minutes = min(cap_minutes, 12 * 60)
        basis = f"dft_sp:{n}_tasks@{atoms}_atoms"
    elif kind == "dft_relax":
        atoms = max(8, int(atom_count or 48))
        per_task = 45.0 * ((atoms / 32.0) ** 1.5)
        raw = (10.0 + n * per_task) * factor
        min_minutes = 120
        cap_minutes = min(cap_minutes, 24 * 60)
        basis = f"dft_relax:{n}_tasks@{atoms}_atoms"
    elif kind in {"mlip_training", "update_mlip"}:
        size = max(50, int(dataset_size or 200))
        epochs = max(20, int(max_epochs or 150))
        raw = (10.0 + 30.0 * (size / 200.0) * (epochs / 100.0)) * factor
        min_minutes = 60
        cap_minutes = min(cap_minutes, 24 * 60)
        basis = f"mlip_train:{size}_frames@{epochs}_epochs"
    elif kind == "mlip_training_collect":
        raw = 45.0
        min_minutes = 45
        cap_minutes = min(cap_minutes, 4 * 60)
        basis = "mlip_train_collect"
    elif kind == "phase_analysis_cpu":
        raw = (5.0 + (n * 10.0) / 60.0) * factor
        cap_minutes = min(cap_minutes, 4 * 60)
        basis = f"phase_analysis:{n}_tasks"
    elif kind == "branch_gen_cpu":
        raw = (5.0 + n * 1.5) * factor
        cap_minutes = min(cap_minutes, 4 * 60)
        basis = f"branch_gen:{n}_parents"
    elif kind == "dft_prep_cpu":
        raw = (5.0 + (n * 20.0) / 60.0) * factor
        cap_minutes = min(cap_minutes, 2 * 60)
        basis = f"dft_prep:{n}_tasks"
    elif kind == "relax_mc_coordinator":
        raw = (15.0 + n * 15.0) * factor
        min_minutes = 60
        cap_minutes = min(cap_minutes, 48 * 60)
        basis = f"relax_mc_coordinator:{n}_batches"
    else:
        raw = (10.0 + n * 3.0) * factor
        cap_minutes = min(cap_minutes, 12 * 60)
        basis = f"generic:{kind}:{n}"

    rounded = _round_walltime_minutes(raw, min_minutes=min_minutes, max_minutes=cap_minutes)
    return {
        "slurm_time": format_slurm_time(rounded),
        "estimated_minutes": rounded,
        "kind": kind,
        "basis": basis,
    }


def apply_slurm_time(script_text: str, walltime: str, *, overwrite: bool = False) -> str:
    """Insert or update #SBATCH --time=<walltime> in a Slurm submission script."""
    if not walltime or "\n" in walltime or "\r" in walltime:
        raise ValueError("invalid_slurm_walltime")
    directive = f"#SBATCH --time={walltime}"
    if _TIME_DIRECTIVE_RE.search(script_text):
        if not overwrite:
            return script_text
        return _TIME_DIRECTIVE_RE.sub(directive, script_text, count=1)

    matches = list(_SBATCH_LINE_RE.finditer(script_text))
    if matches:
        insert_at = matches[-1].end()
        return f"{script_text[:insert_at]}\n{directive}{script_text[insert_at:]}"

    if script_text.startswith("#!"):
        newline = script_text.find("\n")
        if newline != -1:
            return f"{script_text[: newline + 1]}{directive}\n{script_text[newline + 1 :]}"
    return f"{directive}\n{script_text}"
