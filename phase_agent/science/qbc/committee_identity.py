"""Identity shared by the QBC producer, sampler and result importer."""

import math
import re


def committee_identity(version, model_paths, evidence, *, verify_files=False):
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
    return {"model_version": version, "member_sha256": sorted(hashes)}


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
