"""Bind ordinary post-MC DFT proposals to a verified sampling result."""

from phase_agent.science.qbc.remote_dft_sampling import (
    accepted_sampling_method,
    TRAJECTORY_SAMPLING_POLICIES,
)
from phase_agent.tools.remote.integrity import payload_checksum


class SamplingConflict(ValueError):
    """A current DFT scope exists but cannot be reconstructed unambiguously."""


def _sampled_frames(row):
    selected = row.get("selected")
    if not isinstance(selected, list) or row.get("selected_count", len(selected)) != len(selected):
        raise SamplingConflict("invalid_sampled_frame_identity")
    frames = {}
    for frame in selected:
        if not isinstance(frame, dict):
            raise SamplingConflict("invalid_sampled_frame_identity")
        cid = frame.get("candidate_id")
        digest = frame.get("structure_sha256")
        if (
            not isinstance(cid, str)
            or not cid
            or cid in frames
            or not isinstance(digest, str)
            or not digest
        ):
            raise SamplingConflict("invalid_sampled_frame_identity")
        frames[cid] = digest
    return frames


def _sampling_binding(row):
    return {
        "bundle_id": row["bundle_id"],
        "model_version": row["model_version"],
        "hull_version": row["hull_version"],
        "selection_checksum": payload_checksum(
            [
                row["dft_sampling_policy"],
                row.get("sampling_method"),
                row.get("archive_checksum"),
                _sampled_frames(row),
            ]
        ),
    }


def register_sampling(state, row):
    """Publish only after local verification. Re-reading an unchanged archive skips this step."""
    if (
        row.get("status") != "accepted"
        or not isinstance(row.get("bundle_id"), str)
        or not row["bundle_id"]
        or not row.get("model_version")
    ):
        raise SamplingConflict("invalid_post_mc_dft_sampling")
    if row.get("dft_sampling_policy") in TRAJECTORY_SAMPLING_POLICIES and row.get("hull_version"):
        state["active_dft_sampling"] = _sampling_binding(row)
    state.setdefault("remote_dft_sampling", {})[row["bundle_id"]] = row


def current_sampling(state):
    from phase_agent.evidence.model_diagram_scope import selection_diagram

    model_version = state.get("active_model_version")
    results = state.get("remote_dft_sampling") or {}
    binding = state.get("active_dft_sampling")
    if not model_version or (not results and binding is None):
        return None
    if not isinstance(results, dict) or (
        binding is not None
        and (
            not isinstance(binding, dict)
            or not isinstance(binding.get("bundle_id"), str)
            or not binding["bundle_id"]
            or not binding.get("model_version")
            or not binding.get("hull_version")
        )
    ):
        raise SamplingConflict("post_mc_dft_sampling_binding_mismatch")
    binding = binding or {}
    candidates = {
        bid: row
        for bid, row in results.items()
        if isinstance(row, dict)
        and row.get("status") == "accepted"
        and row.get("model_version") == model_version
        and row.get("dft_sampling_policy") in TRAJECTORY_SAMPLING_POLICIES
    }
    if not candidates and binding.get("model_version") != model_version:
        return None
    hull = selection_diagram(state)
    hull_version = hull.get("version")
    if hull.get("status") != "completed" or not hull_version:
        return None
    matches = {
        bid: row for bid, row in candidates.items() if row.get("hull_version") == hull_version
    }
    bid = binding.get("bundle_id")
    if bid in matches or (
        binding.get("model_version") == model_version
        and binding.get("hull_version") == hull_version
    ):
        row = matches.get(bid)
        if not row or not bid or row.get("bundle_id") != bid or _sampling_binding(row) != binding:
            raise SamplingConflict(f"post_mc_dft_sampling_binding_mismatch: {bid}")
        return row
    if len(matches) > 1:
        raise SamplingConflict(
            "ambiguous_post_mc_dft_sampling: 同模型和凸包有多份采样记录，请核对批次 "
            + ", ".join(sorted(matches))
        )
    if matches:
        bid, row = next(iter(matches.items()))
        if row.get("bundle_id", bid) != bid:
            raise SamplingConflict(f"post_mc_dft_sampling_binding_mismatch: {bid}")
        _sampled_frames(row)
        return row
    return None


def advisory_sampling(state):
    """Only standalone, unversioned reports can use a legacy row without an active hull."""
    if state.get("active_model_version") or state.get("active_dft_sampling") is not None:
        return current_sampling(state)
    rows = state.get("remote_dft_sampling")
    if isinstance(rows, dict) and len(rows) == 1:
        row = next(iter(rows.values()))
        if (
            isinstance(row, dict)
            and row.get("status") == "accepted"
            and not row.get("model_version")
            and not row.get("hull_version")
        ):
            return row
    return None


def merge_sampled_candidates(candidates, sampling):
    by_id = {row.get("candidate_id"): row for row in candidates}
    for row in sampling.get("selected") or []:
        cid = row["candidate_id"]
        prior = by_id.get(cid, {})
        if prior.get("structure_sha256") != row["structure_sha256"] or prior.get(
            "model_version"
        ) not in (None, sampling["model_version"]):
            prior = {}
        by_id[cid] = {
            **prior,
            **row,
            "model_version": sampling["model_version"],
            "predicted_Ehull": row.get("ehull"),
            "qbc": (
                {
                    "status": "completed",
                    "energy_per_atom_std": row["energy_per_atom_std"],
                    "f_std_max": row.get("f_std_max"),
                }
                if row.get("energy_per_atom_std") is not None
                else {"status": "not_configured"}
            ),
        }
    return list(by_id.values())


def check_saved_holdouts(state, rows):
    """Recheck archived selections against reservations made after import."""
    from pathlib import Path
    from phase_agent.science.training.cumulative_training_records import reserved_holdouts

    if not rows:
        return
    held = reserved_holdouts(state)[1]
    if not held:
        return
    from ase.io import read
    from phase_agent.science.training.prepare_pt_replay import split_geometry_id
    from phase_agent.tools.remote.transfer_bundle import checksum

    for row in rows:
        path = Path(row.get("structure_path") or "")
        if not path.is_file() or checksum(path) != row.get("structure_sha256"):
            raise SamplingConflict("saved_sampling_structure_not_verified")
        if split_geometry_id(read(path, format="vasp")) in held:
            raise SamplingConflict("remote_dft_sampling_holdout_overlap")


def pending_sampled_frames(state, sampling):
    if not accepted_sampling_method(sampling):
        return []
    covered = {
        row.get("input_structure_sha256")
        for row in [*(state.get("tasks") or []), *(state.get("pending_tasks") or [])]
        if row.get("stage") == "dft_single_point"
        and row.get("status")
        in {"pending", "prepared", "submitted", "running", "unknown", "completed"}
    }
    reused = {
        (row.get("candidate_id"), row.get("structure_sha256"))
        for row in state.get("history_dft_replacements") or []
        if row.get("approval_record_id")
        and row.get("sampling_bundle_id") == sampling.get("bundle_id")
        and row.get("model_version") == sampling.get("model_version")
    }
    pending = [
        row for row in sampling.get("selected") or []
        if row["structure_sha256"] not in covered
        and (row["candidate_id"], row["structure_sha256"]) not in reused
    ]
    check_saved_holdouts(state, pending)
    return pending


def sampling_candidate_scope(state):
    sampling = current_sampling(state)
    if sampling is None:
        return None
    return {row["candidate_id"] for row in pending_sampled_frames(state, sampling)}


def require_sampled_frames(action, state):
    if (action.get("tool") or action.get("action_type")) != "select_dft_candidates":
        return
    parameters = action.get("parameters") or {}
    if parameters.get("repair_profile") == "dft_recalculation" or (
        parameters.get("registered_retry_input_ids")
        and all(
            row.get("action") not in {"DFT_SINGLE_POINT", "DFT_RELAX"}
            for row in parameters.get("decisions") or []
        )
    ):
        return
    if (state.get("extrapolation_recovery_cycle") or {}).get(
        "status"
    ) == "awaiting_reviewed_dft_labels":
        return
    sampling = current_sampling(state)
    if sampling is None:
        return
    if not accepted_sampling_method(sampling):
        raise ValueError("post_mc_dft_sampling_requires_fps: 当前批次需完成加权 FPS 重采样并回收")
    expected = {
        row["candidate_id"]: row["structure_sha256"]
        for row in pending_sampled_frames(state, sampling)
    }
    chosen = [
        row
        for row in parameters.get("decisions") or []
        if row.get("action") in {"DFT_SINGLE_POINT", "DFT_RELAX"}
    ]
    if (
        len(chosen) != len(expected)
        or {row.get("candidate_id") for row in chosen} != expected.keys()
        or any(row["action"] != "DFT_SINGLE_POINT" for row in chosen)
    ):
        raise ValueError(
            "post_mc_dft_selection_must_match_verified_sampling: 沿用当前凸包下经核验的完整采点名单"
        )
    candidates = {
        row.get("candidate_id"): row.get("structure_sha256")
        for row in state.get("qbc_candidates") or []
    }
    if any(candidates.get(cid) != digest for cid, digest in expected.items()):
        raise ValueError("post_mc_dft_sampled_frame_binding_mismatch")
