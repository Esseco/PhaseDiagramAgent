"""Deterministic joint convergence and reliability evidence checklist."""

from __future__ import annotations

import math
from typing import Any


def paired_error_summary(state, post_dft=None):
    """Use a single set of verified pairs for phase errors and uncertainty checks."""
    from phase_agent.analysis.feedback.dft_comparison_tables import verified_energy_errors

    tasks = {t["task_id"]: t for t in state.get("tasks") or [] if t.get("task_id")}
    candidates = {}
    for row in state.get("qbc_candidates") or []:
        model, digest = row.get("model_version"), row.get("structure_sha256")
        if not model or not digest:
            continue
        if (
            row.get("qbc_model_version", model) != model
            or row.get("qbc_frame_sha256", digest) != digest
        ):
            continue
        key = (model, digest)
        candidates[key] = row.get("qbc") if key not in candidates else None

    phases = {}
    qbc_stds, dft_errs = [], []
    qbc_blind_spots = 0
    for rec, err in verified_energy_errors(state, post_dft):
        task = tasks.get(rec["task_id"], {})
        phase = (
            rec.get("actual_phase") or task.get("actual_phase") or task.get("phase") or "unknown"
        )
        phases.setdefault(str(phase), []).append(err)
        qbc = rec.get("qbc")
        # Input uncertainty describes the final geometry only for single-point DFT.
        if (
            not qbc
            and rec.get("stage") == "dft_single_point"
            and task.get("model_version") == rec["model_version"]
        ):
            qbc = candidates.get((rec["model_version"], task.get("input_structure_sha256")))
        if not isinstance(qbc, dict) or qbc.get("status", "completed") != "completed":
            continue
        std = qbc.get("energy_per_atom_std")
        if type(std) not in (int, float) or not math.isfinite(std) or std < 0:
            continue
        qbc_stds.append(std)
        dft_errs.append(err)
        if std < 0.005 and err > 0.020:
            qbc_blind_spots += 1

    qbc_paired = len(qbc_stds)
    qbc_error_r = None
    if len(qbc_stds) >= 3:
        mean_s = sum(qbc_stds) / len(qbc_stds)
        mean_e = sum(dft_errs) / len(dft_errs)
        num = sum((s - mean_s) * (e - mean_e) for s, e in zip(qbc_stds, dft_errs))
        den_s = math.sqrt(sum((s - mean_s) ** 2 for s in qbc_stds))
        den_e = math.sqrt(sum((e - mean_e) ** 2 for e in dft_errs))
        if den_s > 1e-12 and den_e > 1e-12:
            qbc_error_r = round(num / (den_s * den_e), 4)
    breakdown = [
        {
            "phase": phase,
            "count": len(errors),
            "energy_mae_eV_per_atom": round(math.fsum(errors) / len(errors), 6),
        }
        for phase, errors in phases.items()
    ]
    breakdown.sort(key=lambda row: (-row["energy_mae_eV_per_atom"], row["phase"]))
    return {
        "phase_error_breakdown": breakdown[:10],
        "qbc_paired_count": qbc_paired,
        "qbc_blind_spot_count": qbc_blind_spots,
        "qbc_blind_spot_fraction": round(qbc_blind_spots / qbc_paired, 4) if qbc_paired else None,
        "qbc_error_pearson_r": qbc_error_r,
    }


def joint_convergence_checklist(
    state: dict[str, Any],
    *,
    post_dft: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute a compact, zero-LLM scientific convergence checklist."""
    from phase_agent.evidence.model_diagram_scope import decision_diagram

    snapshot = decision_diagram(state)
    entries = snapshot.get("entries") or []

    competitor_ehulls = [
        float(e["ehull"])
        for e in entries
        if not e.get("is_stable")
        and e.get("ehull") is not None
        and math.isfinite(float(e["ehull"]))
        and float(e["ehull"]) > 1e-6
    ]
    min_margin = min(competitor_ehulls) if competitor_ehulls else None
    near_hull_count = sum(
        1
        for e in entries
        if e.get("ehull") is not None
        and math.isfinite(float(e["ehull"]))
        and 0.0 <= float(e["ehull"]) <= 0.020
    )

    gs_mae = ((post_dft or {}).get("gs_metrics") or {}).get("energy_per_atom", {}).get("mae")
    sample_mae = (
        ((post_dft or {}).get("sample_metrics") or {}).get("energy_per_atom", {}).get("mae")
    )
    ordering_margin_safe = (
        bool(gs_mae < min_margin) if gs_mae is not None and min_margin is not None else None
    )

    hotspot_counts: dict[tuple[str, str], int] = {}
    extrapolation_failures = 0
    for t in state.get("tasks") or []:
        output = t.get("outputs") or {}
        if not isinstance(output, dict):
            continue
        monitor = output.get("extrapolation_monitor") or {}
        failed = (
            isinstance(monitor, dict) and monitor.get("extrapolation_failure") is True
        ) or bool(output.get("extrapolation_failures"))
        if not failed:
            continue
        extrapolation_failures += 1
        phase = str(t.get("actual_phase") or t.get("source_phase") or t.get("phase") or "unknown")
        x_na = t.get("x_Na_per_O2")
        na_bin = f"{round(float(x_na), 1):.1f}" if isinstance(x_na, (int, float)) else "unknown"
        key = (phase, na_bin)
        hotspot_counts[key] = hotspot_counts.get(key, 0) + 1
    top_hotspots = [
        {"phase": phase, "x_Na_per_O2_bin": na_bin, "count": count}
        for (phase, na_bin), count in sorted(
            hotspot_counts.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1])
        )[:5]
    ]

    recent_gains: list[int] = []
    for batch in (state.get("relax_mc_batches") or {}).values():
        if not isinstance(batch, dict):
            continue
        rs = batch.get("remote_dft_sampling") or {}
        if rs.get("status") == "accepted":
            recent_gains.append(int(rs.get("gs_count") or 0))
    if not recent_gains:
        for gen in state.get("generation_history") or []:
            if isinstance(gen, dict):
                recent_gains.append(len(gen.get("registered_ids") or []))
    recent_gains = recent_gains[-3:]
    marginal_saturated = (
        bool(len(recent_gains) >= 2 and recent_gains[-1] == 0 and recent_gains[-2] == 0)
        if len(recent_gains) >= 2
        else None
    )

    return {
        "hull_status": snapshot.get("status"),
        "min_competitor_margin_eV_per_atom": (
            round(min_margin, 6) if min_margin is not None else None
        ),
        "gs_energy_mae_eV_per_atom": round(gs_mae, 6) if gs_mae is not None else None,
        "sample_energy_mae_eV_per_atom": (round(sample_mae, 6) if sample_mae is not None else None),
        "ordering_margin_safe": ordering_margin_safe,
        "near_hull_count": near_hull_count,
        **paired_error_summary(state, post_dft),
        "extrapolation_failure_count": extrapolation_failures,
        "extrapolation_hotspots": top_hotspots,
        "recent_exploration_gains": recent_gains,
        "marginal_gain_saturated": marginal_saturated,
    }
