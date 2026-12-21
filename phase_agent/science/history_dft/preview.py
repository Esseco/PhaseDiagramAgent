"""Explicit preview entry point. Read curated inputs; emit JSON without touching a project."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from phase_agent.science.history_dft.features import FixedFeatures
from phase_agent.science.history_dft.matching import preview_matches, protection_reason
from phase_agent.science.history_dft.offline import offline_batch, training_records
from phase_agent.science.history_dft.pool import build_pool
from phase_agent.science.history_dft.archive import load_archive
from phase_agent.science.training.prepare_pt_replay import sha256
from phase_agent.tools.workflows.branch_review_view import raw_record


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _atoms(row, base):
    from pymatgen.core import Structure
    from pymatgen.io.ase import AseAtomsAdaptor

    if row.get("structure") is not None:
        if row.get("structure_sha256") or row.get("structure_path"):
            raise ValueError("ambiguous structure source")
        atoms = AseAtomsAdaptor.get_atoms(Structure.from_dict(row["structure"]))
    else:
        from ase.io import read

        path = base / row["structure_path"]
        if row.get("structure_sha256") and sha256(path) != row["structure_sha256"]:
            raise ValueError("structure_checksum_mismatch")
        atoms = read(path, index=row.get("structure_index", 0), format=row.get("format"))
    if not atoms.pbc.all() or atoms.cell.rank != 3 or not len(atoms):
        raise ValueError("periodic 3D geometry required")
    return atoms


def selection_queries(selection, annotations, base):
    """Read original Agent decisions or a remote sampling receipt plus a review sidecar."""
    selection = raw_record(selection)
    remote = "selected" in selection
    purposes = defaultdict(list)
    for entry in selection.get("selection_purposes") or []:
        purposes[entry["candidate_id"]].append(entry["purpose"])
    records = selection["selected"] if remote else selection["decisions"]
    queries = []
    for row in records:
        if not remote and row.get("action") not in ("DFT_SINGLE_POINT", "DFT_RELAX"):
            continue
        key = row["candidate_id"]
        review = annotations.get(key, {})
        purpose = purposes.get(key) or [
            row.get("selection_purpose") or row.get("purpose") or review.get("purpose")
        ]
        locked = bool(
            row.get("preselected")
            or row.get("structure_sha256") in (selection.get("preselected_dft_sha256") or [])
        )
        submitted = bool(
            selection.get("actual")
            or row.get("known_DFT_tasks")
            or row.get("submitted")
            or row.get("status") in ("prepared", "submitted", "running", "completed")
            or selection.get("status") not in (None, "awaiting_approval", "proposed")
        )
        q = {
            **review,
            **row,
            "id": key,
            "purpose": purpose[0] if len(purpose) == 1 else "mixed",
            "model_version": selection.get("model_version"),
            "source_path": row.get("structure_path"),
            "submitted": True if submitted else review.get("submitted"),
            "preselected": True if locked else review.get("preselected"),
        }
        if any(
            value and value != q["purpose"]
            for value in (row.get("purpose"), row.get("selection_purpose"), review.get("purpose"))
        ):
            q["training_only"] = False
        if any(
            review.get(k) and review[k] != q.get(k)
            for k in ("phase", "system_id", "protocol_id", "model_version")
        ):
            q["training_only"] = False
        if review.get("training_only") is not True:
            q["training_only"] = False
        if row.get("risk") and review.get("risk", row["risk"]) != row["risk"]:
            q["training_only"] = False
        if row.get("training_membership") not in (None, False, "unknown", "not_trained"):
            q["training_only"] = False
        if row.get("action") == "DFT_RELAX" or any(
            review.get(k)
            for k in (
                "verification",
                "is_ground_state",
                "competing_phase",
                "endpoint",
                "independent_audit",
            )
        ):
            q["training_only"] = False
        if remote and row.get("frame_source") not in (
            "mc_pool",
            "mc_trajectory",
            "relax_trajectory",
        ):
            q["training_only"] = False
        # Do not open structure files for protected tasks or substitute a sidecar geometry.
        if not protection_reason(q):
            try:
                q["structure"] = _atoms(row, base)
            except (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError) as error:
                q["geometry_unavailable"] = str(error) or type(error).__name__
        queries.append(q)
    return queries


def run(config, base, *, calculator=None):
    if config.get("enabled") is not True:
        return {"mode": "disabled"}
    base = Path(base)
    manifest = base / config["manifest"]
    data = load_archive(manifest, system_id=config["system_id"], protocol_id=config["protocol_id"])
    pool = build_pool(
        data["records"],
        system_id=config["system_id"],
        protocol_id=config["protocol_id"],
        seed=config.get("seed", 2026),
    )
    result = {
        "mode": "preview_only",
        "pool_version": pool["fingerprint"],
        "rejected": pool["rejected"],
        "partitions": {s: [r["id"] for r in pool[s]] for s in ("train", "valid", "test")},
    }
    if pool.get("blocked_reason"):
        return {**result, "blocked_reason": pool["blocked_reason"]}
    mode = config["mode"]
    if mode == "inventory":
        from phase_agent.science.history_dft.offline import provenance

        cohort = data.get("staged_cohort")
        if isinstance(cohort, dict) and cohort.get("sampled_per_trajectory"):
            result["sampling_notice"] = {
                "upstream_sampled_per_trajectory": cohort["sampled_per_trajectory"],
                "manifest_records": len(data["records"]),
                "message": "上游已抽帧。完整检索请导入全部合格帧，保留原轨迹分组和留出集。",
            }
        return {
            **result,
            "sources": [provenance(row) for s in ("train", "valid", "test") for row in pool[s]],
        }
    if mode == "training_records":
        batch = _json(base / config["previous"])
        return {**result, "records": training_records(pool, batch)}
    features = dict(config["features"])
    for name in ("model_path", "cache_dir"):
        if features.get(name):
            features[name] = base / features[name]
    encoder = FixedFeatures(**features, calculator=calculator)
    if mode in {"offline", "next_training_batch"}:
        if mode == "next_training_batch":
            from phase_agent.science.history_dft.completion import completed_batch

            state = _json(base / config["state"])
            previous = completed_batch(state, pool_version=pool["fingerprint"],
                                       feature_version=encoder.version)
        else:
            previous = _json(base / config["previous"]) if config.get("previous") else None
        report = offline_batch(
            pool,
            encoder,
            budget=config["budget"],
            previous=previous,
            weights=config.get("weights"),
            distance_power=config.get("distance_power", 2.0),
            targets=config.get("targets", ()),
        )
    elif mode == "online":
        source = base / config["selection"]
        raw = source.read_bytes()
        saved = json.loads(raw.decode("utf-8-sig"))
        queries = selection_queries(saved, config.get("annotations", {}), source.parent)
        report = preview_matches(
            pool,
            encoder,
            queries,
            trained_ids=config["trained_ids"],
            training_structures=[_atoms(row, base) for row in config["training_structures"]],
            limits=config.get("limits"),
            risk_evidence=config.get("risk_evidence"),
            top_k=config.get("top_k", 8),
        )
        report["selection_sha256"] = hashlib.sha256(raw).hexdigest()
        report["hull_version"] = raw_record(saved).get("hull_version")
    else:
        raise ValueError("expected inventory, offline or online")
    return {**result, **report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            run(_json(args.config), args.config.parent),
            ensure_ascii=True,
            allow_nan=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
