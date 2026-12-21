"""Freeze the FT/PT schedule and original-model binding before training."""

from __future__ import annotations

import hashlib
import io
import math
from pathlib import Path


def pt_ratio(ft_frames):
    return 5 if ft_frames < 100 else 2 if ft_frames < 200 else 1


def bind_replacements(info, sampling, state):
    """Translate only approved training slots, never protected or unrelated frames."""
    if info.get("selection_order") != "trajectory_first":
        return info
    ids = set(info["ft_ids"])
    slots = info["trajectory_ft"]
    for row in state.get("history_dft_replacements") or []:
        if row.get("sampling_bundle_id") != sampling.get("bundle_id"):
            continue
        key = row["candidate_id"]
        if key not in slots or row.get("pool_version") != info["history"]:
            raise ValueError("Replacement not bound to a training trajectory")
        if row.get("geometry_id") != slots[key] or not row.get("history_geometry_id"):
            raise ValueError("Replacement geometry changed")
        ids.remove(slots[key])
        ids.add(row["history_geometry_id"])
    if len(ids) != len(info["ft_ids"]):
        raise ValueError("Duplicate FT replacement geometry")
    return {**info, "ft_ids": sorted(ids)}


def replay_policy(state, ft_frames, settings):
    """Size PT from this FT training split. History only selects the sampler and cache."""
    if (settings.get("training") or {}).get("multiheads_finetuning") is not True:
        return None
    options = settings.get("replay") or {}
    weights = [options.get("ft_weight", 1.0), options.get("pt_weight", 0.2)]
    if any(type(w) not in (int, float) or not math.isfinite(w) or w <= 0 for w in weights):
        raise ValueError("FT 和 PT 逐帧权重必须为有限正数")
    seed = options.get("seed", 20261202)
    if type(seed) is not int or seed < 0:
        raise ValueError("PT 采样种子必须为非负整数")
    latest = receipt = None
    for job in (state.get("remote_finetune_jobs") or {}).values():
        result = job.get("returned_results") or {}
        if not job.get("activated") and not (
            job.get("status") == "results_received"
            and result.get("status") == "validation_required"
        ):
            continue
        report = job.get("report") or {}
        if not report.get("replay") and not (report.get("external_committee") or {}).get("pt"):
            continue
        epoch = str(report.get("epoch", "")).removeprefix("epoch")
        number = str(report.get("training_round", "")).removeprefix("MLIP-finetune-round-")
        order = (int(epoch) if epoch.isdecimal() else -1, int(number) if number.isdecimal() else -1)
        if latest is None or order > latest:
            latest, receipt = order, result.get("replay")
        elif order == latest:
            # An ambiguous legacy order can disable caching, never change the sampler.
            receipt = None
    ratio = pt_ratio(ft_frames)
    plan = {
        "ft_frames": ft_frames,
        "pt_per_ft": ratio,
        "pt_target": ratio * ft_frames,
        "ft_weight": weights[0],
        "pt_weight": weights[1],
        "seed": seed,
        "method": "kmeans_pp_fps" if latest is not None else "direct",
    }
    if options.get("joint_selection"):
        plan["joint_selection"] = options["joint_selection"]
    elif latest is None and state.get("remote_dft_sampling"):
        from phase_agent.tools.workflows.post_mc_dft_policy import current_sampling

        sampling = current_sampling(state) or {}
        if sampling.get("joint_selection"):
            plan["joint_selection"] = bind_replacements(sampling["joint_selection"], sampling, state)
    if receipt:
        plan["previous"] = {
            key: receipt[key]
            for key in ("path", "sha256", "valid_sha256", "foundation_sha256", "foundation_head")
            if key in receipt
        }
    return plan


def replay_parents(state):
    """Freeze only readable, hash-matched parent geometries from the reviewed hull."""
    from ase.io import read

    diagram = (state.get("phase_diagrams") or {}).get("mlip") or {}
    parents = {}
    if diagram.get("status") != "completed" or (
        state.get("active_model_version")
        and diagram.get("model_version") != state["active_model_version"]
    ):
        return parents
    from phase_agent.tools.workflows.post_mc_dft_policy import SamplingConflict, current_sampling

    try:
        sampling = current_sampling(state) or {}
    except SamplingConflict:
        sampling = {}
    rows = [*(diagram.get("entries") or []), *(sampling.get("selected") or [])]
    for row in rows:
        digest, path = row.get("structure_sha256"), row.get("structure_path")
        if not digest or not path or digest in parents:
            continue
        try:
            raw = Path(path).read_bytes()
            if hashlib.sha256(raw).hexdigest() == digest:
                parents[digest] = read(io.StringIO(raw.decode("utf-8")), format="vasp")
        except (OSError, ValueError, IndexError, RuntimeError):
            continue
    return parents


def configure_replay(settings, plan, foundation):
    training = settings["training"]
    training["foundation_head"] = (
        training.get("foundation_head") or foundation.get("mace_head") or "default"
    )
    if foundation.get("model_sha256"):
        plan["foundation_sha256"] = foundation["model_sha256"]
    training.update(
        pt_train_file="../_shared_data/pt_replay.extxyz",
        pt_valid_file="../_shared_data/pt_valid.extxyz",
        weight_pt_head=1.0,
        real_pt_data_ratio_threshold=0.0,
        force_mh_ft_lr=True,
        E0s="foundation",
        valid_fraction=0.0,
    )
    labels = settings.setdefault("labels", {})
    if not labels.get("include_stress"):
        for member in settings["committee"]:
            member["stress_weight"] = 0


def monitoring_head(parameters):
    """Only the FT validation set selects the checkpoint."""
    parameters["heads"] = repr(
        {
            "target_head": {
                "train_file": parameters["train_file"],
                "valid_file": parameters["valid_file"],
                "E0s": "foundation",
            }
        }
    )
