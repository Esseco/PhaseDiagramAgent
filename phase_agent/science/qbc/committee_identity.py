"""Identity shared by the QBC producer, sampler and result importer."""

import math
import re


def committee_identity(version, model_paths, evidence, *, verify_files=False, mace_head=None):
    """Use the recorded hashes for the exact model paths, independent of member order."""
    if not isinstance(version, str) or not version or not isinstance(model_paths, (list, tuple)):
        return None
    by_path = {
        row["model_path"]: row.get("sha256")
        for row in evidence or []
        if isinstance(row, dict) and isinstance(row.get("model_path"), str)
    }
    hashes = [by_path.get(str(path)) for path in model_paths]
    if any(
        not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest)
        for digest in hashes
    ):
        return None
    if len(hashes) < 2 or len(set(hashes)) != len(hashes):
        return None
    if verify_files:
        from phase_agent.tools.remote.integrity import file_checksum

        if any(file_checksum(path) != digest for path, digest in zip(model_paths, hashes)):
            return None
    return {"model_version": version, "member_sha256": sorted(hashes),
            **({"mace_head": mace_head} if mace_head else {})}


def configured_committee(version, model):
    """Reproduce the effective MC head, including worker defaults for MH-1."""
    from phase_agent.science.mlip.slurm_executor import _resolve_mace_head

    paths = model.get("model_paths")
    if not paths:
        return None
    head = (model.get("mc_parameters") or {}).get("mace_head", _resolve_mace_head(model))
    if not head:
        head = _resolve_mace_head({"version": version, "model_path": [model.get("model_path"), paths]})
    return committee_identity(version, paths, model.get("members"), mace_head=head)


def require_calibration(policy, identity):
    """A version label alone does not identify the calibrated weights and head."""
    if (not identity or policy.get("model_version") != identity["model_version"]
            or policy.get("force_qbc_committee") != identity):
        raise ValueError("Adaptive FT requires calibration for this exact committee and MACE head")


def stamp_force_qbc(row, identity):
    """Record provenance only for an actual committee evaluation of this geometry."""
    energies = row.get("energy_per_model_per_atom")
    force = row.get("force_uncertainty_max")
    if (
        isinstance(energies, list)
        and len(energies) == len(identity["member_sha256"])
        and all(type(value) in (float, int) and math.isfinite(value) for value in energies)
        and type(force) in (float, int)
        and math.isfinite(force)
        and force >= 0
    ):
        row["force_qbc_committee"] = identity
