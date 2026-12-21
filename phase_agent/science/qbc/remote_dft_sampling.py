"""Remote trajectory-based weighted KMeans++ DFT sampling and local acceptance."""

from __future__ import annotations

from collections import Counter
from functools import partial
import gzip
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from phase_agent.analysis.convergence.independent_evidence import geometry_key

ENERGY_STD_CUTOFF_EV_PER_ATOM = 0.010  # 10 meV/atom
FORCE_STD_CUTOFF_EV_PER_ANG = 0.100  # 100 meV/A
EHULL_CUTOFF_EV_PER_ATOM = 0.050  # 50 meV/atom
DEFAULT_SAMPLE_TARGET = 100
SAMPLING_SCHEMA = "remote-dft-kmeans-v1"
LEGACY_TRAJECTORY_SAMPLING_POLICY = "gs_dft_trajectory_kmeans_pp_v1"
TRAJECTORY_SAMPLING_POLICY = "gs_dft_trajectory_kmeans_pp_fps_v2"
INITIAL_DIRECT_POLICY = "gs_dft_trajectory_direct_v1"
TRAJECTORY_SAMPLING_POLICIES = {
    LEGACY_TRAJECTORY_SAMPLING_POLICY, TRAJECTORY_SAMPLING_POLICY, INITIAL_DIRECT_POLICY,
}
FPS_SAMPLING_METHOD = "weighted_kmeans_pp_fps"


def accepted_sampling_method(row):
    if row.get("dft_sampling_policy") == INITIAL_DIRECT_POLICY:
        return row.get("sampling_method") == "direct"
    return row.get("sampling_method") == FPS_SAMPLING_METHOD


def compute_sampling_weight(
    energy_per_atom_std: float,
    f_std_max: float,
    ehull: float,
    *,
    energy_cutoff: float = ENERGY_STD_CUTOFF_EV_PER_ATOM,
    force_cutoff: float = FORCE_STD_CUTOFF_EV_PER_ANG,
    ehull_cutoff: float = EHULL_CUTOFF_EV_PER_ATOM,
) -> dict[str, float]:
    """Compute f_E, f_F, f_H and combined Weight = f_E * f_F * f_H."""
    vals = (energy_per_atom_std, f_std_max, ehull, energy_cutoff, force_cutoff, ehull_cutoff)
    if any(
        isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in vals
    ):
        raise ValueError("sampling_weight_nonfinite_input")
    if energy_cutoff <= 0 or force_cutoff <= 0 or ehull_cutoff <= 0:
        raise ValueError("sampling_weight_cutoff_must_be_positive")
    e_val = max(0.0, float(energy_per_atom_std))
    f_val = max(0.0, float(f_std_max))
    h_val = max(0.0, float(ehull))
    f_e = 1.0 - math.exp(-e_val / float(energy_cutoff))
    f_f = 1.0 - math.exp(-f_val / float(force_cutoff))
    f_h = math.exp(-h_val / float(ehull_cutoff))
    return {
        "f_E": f_e,
        "f_F": f_f,
        "f_H": f_h,
        "weight": f_e * f_f * f_h,
    }


def _read_json_maybe_gz(path: Path) -> Any:
    gz_path = Path(f"{path}.gz")
    if gz_path.is_file():
        with gzip.open(gz_path, "rt", encoding="utf-8") as stream:
            return json.load(stream)
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atoms_from_frame(frame: dict[str, Any]):
    from ase import Atoms
    from pymatgen.core import Structure
    from pymatgen.io.ase import AseAtomsAdaptor

    if isinstance(frame.get("structure"), dict):
        return AseAtomsAdaptor.get_atoms(Structure.from_dict(frame["structure"]))
    if isinstance(frame.get("atoms"), Atoms):
        return frame["atoms"]
    if frame.get("structure_path") and Path(frame["structure_path"]).is_file():
        from ase.io import read

        return read(frame["structure_path"], index=0)
    return None


def _poscar_bytes(atoms) -> bytes:
    from io import StringIO
    from ase.io import write

    buf = StringIO()
    write(buf, atoms, format="vasp", direct=True)
    return buf.getvalue().encode("utf-8")


def _extract_frame_qbc(frame: dict[str, Any]) -> tuple[float | None, float | None]:
    qbc = frame.get("qbc") or {}
    e_std = frame.get("energy_per_atom_std")
    if e_std is None:
        e_std = frame.get("energy_std_per_atom")
    if e_std is None:
        e_std = qbc.get("energy_per_atom_std")
    if e_std is None and isinstance(frame.get("energy_per_model_per_atom"), (list, tuple)):
        vals = [float(x) for x in frame["energy_per_model_per_atom"]]
        if len(vals) >= 2:
            mean = sum(vals) / len(vals)
            e_std = math.sqrt(sum((v - mean) ** 2 for v in vals) / len(vals))

    f_std = frame.get("f_std_max")
    if f_std is None:
        f_std = frame.get("force_uncertainty_max")
    if f_std is None:
        f_std = qbc.get("f_std_max", qbc.get("force_max_atom_disagreement"))
    return (
        float(e_std) if e_std is not None else None,
        float(f_std) if f_std is not None else None,
    )


def _o1_endpoint(state, snapshot):
    from phase_agent.analysis.phase.phase_boundary import o1_only_endpoint, phase_boundary_rule

    return o1_only_endpoint(phase_boundary_rule(state) or snapshot.get("phase_boundary_rule"))


def _source_phase(state, task):
    branch = (state.get("branches") or {}).get(task.get("branch_id")) or {}
    return (branch.get("P") or task.get("source_phase")
            or (task.get("outputs") or {}).get("source_phase") or task.get("phase"))


def _cleaned_hull_snapshot(
    state: dict[str, Any], snapshot: dict[str, Any]
) -> tuple[dict[str, Any], int]:
    """Return a hull snapshot with extreme outliers excluded for Ehull/GS only.

    Outlier points remain eligible in the trajectory sampling pool.
    """
    entries = list(snapshot.get("entries") or [])
    if _o1_endpoint(state, snapshot):
        endpoints = [r for r in entries if r.get("composition")
                     and not float(r["composition"].get("Na", 0))]
        if not endpoints or any(_source_phase(state, r) != "O1" for r in endpoints):
            raise ValueError("na0_o1_endpoint_requires_hull_rebuild")
    excluded_shas: set[str] = {
        e.get("structure_sha256")
        for e in entries
        if e.get("structure_sha256")
        and (
            e.get("extrapolation_failure") is True
            or e.get("hull_outlier") is True
            or e.get("automatic_exclusion_eligible") is True
        )
    }
    try:
        from phase_agent.analysis.phase.phase_quality_reports import get_phase_quality_report

        if state.get("phase_records") and snapshot.get("status") == "completed":
            report = get_phase_quality_report(state, write=False)
            for row in report.get("structures") or []:
                if row.get("automatic_exclusion_eligible"):
                    excluded_shas.update(s for s in (row.get("structure_sha256") or []) if s)
    except (ImportError, ValueError, KeyError, TypeError, OSError):
        pass

    if not excluded_shas:
        return snapshot, 0
    cleaned_entries = [e for e in entries if e.get("structure_sha256") not in excluded_shas]
    # Recompute is_stable on the cleaned hull so GS selection reflects the cleaned convex hull.
    hull_pts = []
    for entry in cleaned_entries:
        comp = entry.get("composition") or {}
        na = float(comp.get("Na") or 0.0)
        o = float(comp.get("O") or 0.0)
        eform = entry.get("eform_per_O2")
        if o > 0 and na >= 0 and eform is not None and math.isfinite(float(eform)):
            hull_pts.append((2.0 * na / o, float(eform)))
    if hull_pts:
        from phase_agent.analysis.phase.phase_quality import _hull

        hull_line = _hull(hull_pts)
        cleaned = []
        for entry in cleaned_entries:
            comp = entry.get("composition") or {}
            na = float(comp.get("Na") or 0.0)
            o = float(comp.get("O") or 0.0)
            eform = entry.get("eform_per_O2")
            if o > 0 and na >= 0 and eform is not None and math.isfinite(float(eform)):
                x_na = 2.0 * na / o
                # Interpolate hull energy at x_na
                hull_y = hull_line[-1][1]
                for i in range(len(hull_line) - 1):
                    x0, y0 = hull_line[i]
                    x1, y1 = hull_line[i + 1]
                    if x0 - 1e-12 <= x_na <= x1 + 1e-12:
                        t = 0.0 if x1 == x0 else (x_na - x0) / (x1 - x0)
                        hull_y = y0 + t * (y1 - y0)
                        break
                on_hull = float(eform) <= hull_y + 1e-9
                cleaned.append({**entry, "is_stable": on_hull})
            else:
                cleaned.append(entry)
        cleaned_entries = cleaned
    return {**snapshot, "entries": cleaned_entries}, len(excluded_shas)


def _hull_ehull_evaluator(snapshot: dict[str, Any]):
    """Build an Ehull (eV/atom) lookup against the final MLIP hull."""
    entries = snapshot.get("entries") or []
    hull_pts = []
    for entry in entries:
        comp = entry.get("composition") or {}
        na = float(comp.get("Na") or 0.0)
        o = float(comp.get("O") or 0.0)
        eform = entry.get("eform_per_O2")
        if o > 0 and na >= 0 and eform is not None and math.isfinite(float(eform)):
            hull_pts.append((2.0 * na / o, float(eform)))
    if not hull_pts:
        return None
    hull_pts.sort(key=lambda p: p[0])
    # Lower convex hull in (x_Na_per_O2, eform_per_O2)
    lower: list[tuple[float, float]] = []
    for pt in hull_pts:
        while len(lower) >= 2:
            x1, y1 = lower[-2]
            x2, y2 = lower[-1]
            x3, y3 = pt
            if (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1) <= 0:
                lower.pop()
            else:
                break
        lower.append(pt)

    def _ehull_from_eform(
        x_na: float, eform_per_o2: float, o_count: float, atom_count: int
    ) -> float:
        if atom_count <= 0 or o_count <= 0:
            return 0.0
        if x_na <= lower[0][0]:
            hull_y = lower[0][1]
        elif x_na >= lower[-1][0]:
            hull_y = lower[-1][1]
        else:
            hull_y = lower[-1][1]
            for i in range(len(lower) - 1):
                x0, y0 = lower[i]
                x1, y1 = lower[i + 1]
                if x0 <= x_na <= x1:
                    t = 0.0 if x1 == x0 else (x_na - x0) / (x1 - x0)
                    hull_y = y0 + t * (y1 - y0)
                    break
        # Convert eform_per_O2 difference (eV/O2) to eV/atom
        diff_per_o2 = max(0.0, eform_per_o2 - hull_y)
        return diff_per_o2 * (o_count / 2.0) / float(atom_count)

    return _ehull_from_eform


def collect_final_gs_frames(
    snapshot: dict[str, Any],
    existing_dft_hashes: set[str],
    seen_geometries: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Collect all unique ground-state frames from the final MLIP phase diagram."""
    gs_frames: list[dict[str, Any]] = []
    seen = set(existing_dft_hashes)
    for entry in snapshot.get("entries") or []:
        if not entry.get("is_stable"):
            continue
        if entry.get("phase_identification_status") not in (None, "identified"):
            continue
        raw_path = entry.get("structure_path")
        digest = entry.get("structure_sha256")
        if not raw_path or not digest:
            continue
        path = Path(raw_path)
        if not path.is_file():
            continue
        actual = _sha256_bytes(path.read_bytes())
        if actual != digest or digest in seen:
            continue
        if seen_geometries is not None:
            key = geometry_key({"structure": path})
            if key in seen_geometries:
                continue
            if key:
                seen_geometries.add(key)
        seen.add(digest)
        gs_frames.append(
            {
                "candidate_id": entry.get("structure_id") or f"GS-{digest[:12]}",
                "structure_id": entry.get("structure_id"),
                "structure_path": str(path),
                "structure_sha256": digest,
                "composition": entry.get("composition"),
                "phase": entry.get("phase"),
                "ehull": float(entry.get("ehull") or 0.0),
                "selection_mode": "phase_diagram_gs",
            }
        )
    id_counts = Counter(
        sid
        for sid, _ in {
            (row.get("structure_id"), row.get("structure_sha256"))
            for row in snapshot.get("entries") or []
            if row.get("is_stable") and row.get("structure_sha256")
        }
    )
    for row in gs_frames:
        if id_counts[row["candidate_id"]] > 1:
            row["candidate_id"] += ":frame:" + row["structure_sha256"]
    return gs_frames


def collect_trajectory_frames(
    root: Path,
    state: dict[str, Any],
    snapshot: dict[str, Any],
    *,
    existing_hashes: set[str],
    trajectory_sources: set[str] | None = None,
    seen_geometries: set[str] | None = None,
    expected_committee: dict | None = None,
) -> list[dict[str, Any]]:
    """Collect all unique relax-mc trajectory frames with E_std, F_std, and Ehull."""
    frames: list[dict[str, Any]] = []
    seen = set(existing_hashes)
    hull_fn = _hull_ehull_evaluator(snapshot)
    snapshot_ehull_by_sha = {
        e.get("structure_sha256"): float(e["ehull"])
        for e in snapshot.get("entries") or []
        if e.get("structure_sha256") and e.get("ehull") is not None
    }

    o1_only = _o1_endpoint(state, snapshot)
    sources = []
    for task in state.get("tasks") or []:
        if task.get("status") != "completed":
            continue
        if task.get("stage") not in {"relax_and_feature", "deep_search"}:
            continue
        outputs = task.get("outputs") or {}
        result_path = Path(task.get("result_path") or "")
        if not result_path.is_absolute():
            result_path = root / result_path
        task_dir = result_path if result_path.is_dir() else result_path.parent

        # MC exports its best structure separately from the worker trajectories.
        if task["stage"] == "deep_search" and task.get("input_path"):
            worker = (root / task["input_path"]).resolve().parent
            if worker.is_relative_to(root.resolve()) and (
                (worker / "pool").is_dir()
                or (worker / "initial_relax_traj.json").is_file()
                or (worker / "initial_relax_traj.json.gz").is_file()
            ):
                task_dir = worker

        traj_sources = []
        init_traj = _read_json_maybe_gz(task_dir / "initial_relax_traj.json")
        if isinstance(init_traj, list):
            kind = "relax_trajectory" if task["stage"] == "relax_and_feature" else "mc_trajectory"
            traj_sources.append((kind, "initial_relax_traj", init_traj))
        pool_summary = _read_json_maybe_gz(task_dir / "pool" / "pool_summary.json")
        if not isinstance(pool_summary, list):
            pool_summary = outputs.get("pool_summary")
        if not isinstance(pool_summary, list):
            result_doc = _read_json_maybe_gz(task_dir / "result.json")
            if isinstance(result_doc, dict):
                pool_summary = (result_doc.get("outputs") or {}).get("pool_summary")
        pool_summary = pool_summary if isinstance(pool_summary, list) else []
        for row in pool_summary:
            traj_name = row.get("relax_traj_file")
            if traj_name:
                traj = _read_json_maybe_gz(task_dir / "pool" / traj_name)
                if not isinstance(traj, list):
                    traj = _read_json_maybe_gz(task_dir / traj_name)
                if isinstance(traj, list):
                    traj_sources.append(("mc_trajectory", traj_name, traj))
            # Also allow pool_summary row itself as fallback frame
            if row.get("structure_file"):
                spath = next(
                    (
                        cand
                        for cand in (
                            task_dir / "pool" / row["structure_file"],
                            task_dir / row["structure_file"],
                            task_dir / Path(row["structure_file"]).name,
                        )
                        if cand.is_file()
                    ),
                    None,
                )
                if spath is not None:
                    traj_sources.append(
                        (
                            "mc_pool",
                            row["structure_file"],
                            [{**row, "structure_path": str(spath)}],
                        )
                    )

        sources.extend((kind, task, name, raw_frames) for kind, name, raw_frames in traj_sources)

    # Prefer trajectory provenance when a snapshot is also present in an MC pool.
    sources.sort(key=lambda row: row[0] == "mc_pool")
    for kind, task, source_name, raw_frames in sources:
        for idx, frame in enumerate(raw_frames):
            if not isinstance(frame, dict):
                continue
            if expected_committee is not None:
                score = frame.get("force_uncertainty_max")
                if (frame.get("force_qbc_committee") != expected_committee
                        or type(score) not in (int, float) or not math.isfinite(score) or score < 0):
                    continue
            digest = frame.get("structure_sha256")
            if not digest and isinstance(frame.get("structure"), dict):
                digest = _sha256_bytes(
                    json.dumps(frame["structure"], sort_keys=True, separators=(",", ":")).encode(
                        "utf-8"
                    )
                )
            if (
                not digest
                and frame.get("structure_path")
                and Path(frame["structure_path"]).is_file()
            ):
                digest = _sha256_bytes(Path(frame["structure_path"]).read_bytes())
            atoms = _atoms_from_frame(frame)
            if atoms is None:
                continue
            if o1_only and "Na" not in atoms.symbols and _source_phase(state, task) != "O1":
                continue
            if trajectory_sources is not None and kind != "mc_pool":
                trajectory_sources.add(kind)
            poscar_bytes = (
                Path(frame["structure_path"]).read_bytes()
                if kind == "mc_pool"
                else _poscar_bytes(atoms)
            )
            written_digest = _sha256_bytes(poscar_bytes)
            if digest in seen or written_digest in seen:
                continue
            if seen_geometries is not None:
                from pymatgen.io.ase import AseAtomsAdaptor

                key = geometry_key({"structure": AseAtomsAdaptor.get_structure(atoms).as_dict()})
                if key in seen_geometries:
                    continue
                if key:
                    seen_geometries.add(key)
            e_std, f_std = _extract_frame_qbc(frame)
            if expected_committee is not None:
                # Use the score actually associated with the producer's committee.
                f_std = frame["force_uncertainty_max"]
            missing_force_qbc = f_std is None
            e_std, f_std = e_std or 0.0, f_std or 0.0
            ehull = frame.get("ehull")
            if ehull is None:
                ehull = snapshot_ehull_by_sha.get(digest)
            if ehull is None and hull_fn is not None and frame.get("eform_per_O2") is not None:
                syms = atoms.get_chemical_symbols()
                ehull = hull_fn(
                    2.0 * syms.count("Na") / max(1, syms.count("O")),
                    float(frame["eform_per_O2"]),
                    float(syms.count("O")),
                    len(atoms),
                )
            if ehull is None:
                ehull = 0.0
            weight_info = compute_sampling_weight(e_std, f_std, float(ehull))
            seen.add(written_digest)
            if digest:
                seen.add(digest)
            frames.append(
                {
                    "candidate_id": f"TRAJ-{task.get('task_id')}-{source_name}-{idx}",
                    "source_task_id": task.get("task_id"),
                    "structure_id": task.get("structure_id"),
                    "branch_id": task.get("branch_id"),
                    "structure_sha256": written_digest,
                    "atoms": atoms,
                    "poscar_bytes": poscar_bytes,
                    "frame_source": kind,
                    "energy_per_atom_std": e_std,
                    "missing_force_qbc": missing_force_qbc,
                    "force_qbc_committee": (
                        frame.get("force_qbc_committee")
                        if not missing_force_qbc and frame.get("force_uncertainty_max") == f_std else None
                    ),
                    "f_std_max": f_std,
                    "ehull": float(ehull),
                    **weight_info,
                    "selection_mode": "weighted_kmeans_pp",
                }
            )
    return frames


def extract_mace_omat_l1_l2_features(
    atoms_list: list[Any],
    *,
    model_path: str | None = None,
    head: str = "omat_pbe",
    device: str | None = None,
) -> np.ndarray:
    """Extract per-structure MACE-omat L1+L2 descriptors (atom-mean pooled)."""
    if not atoms_list:
        return np.zeros((0, 0), dtype=np.float64)
    import torch
    from mace.calculators import MACECalculator, mace_mp

    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if model_path:
        try:
            calc = MACECalculator(
                model_paths=str(model_path),
                device=resolved_device,
                head=head,
                default_dtype="float64",
            )
        except (KeyError, ValueError):
            calc = MACECalculator(
                model_paths=str(model_path),
                device=resolved_device,
                default_dtype="float64",
            )
    else:
        calc = mace_mp(model="medium-omat-0", device=resolved_device, default_dtype="float64")
    vectors = []
    for atoms in atoms_list:
        desc = calc.get_descriptors(atoms, invariants_only=False)
        arr = np.asarray(desc, dtype=np.float64)
        if arr.ndim == 2:
            vec = arr.mean(axis=0)
        elif arr.ndim == 1:
            vec = arr
        else:
            vec = arr.reshape(-1)
        vectors.append(vec)
    return np.vstack(vectors)


def select_weighted_kmeans_pp(
    candidate_features: np.ndarray,
    candidate_weights: np.ndarray,
    *,
    reference_features: np.ndarray | None = None,
    n_select: int,
    seed: int = 0,
    fps: bool = True,
    distance_power: float = 2.0,
) -> list[int]:
    """Select n_select candidate indices via weighted FPS/kmeans++ preserving reference centers."""
    from mlip_kit.al.samplers.base import validate_distance_power

    power = validate_distance_power(distance_power)
    n_cand = len(candidate_features)
    if n_select <= 0 or n_cand == 0:
        return []
    if n_cand <= n_select:
        return list(range(n_cand))

    weights = np.maximum(np.asarray(candidate_weights, dtype=np.float64), 0.0)
    if not np.any(weights):
        weights = np.ones(n_cand, dtype=np.float64)

    from mlip_kit.al.samplers.base import distance_selection_scores, nearest_distances, update_nearest

    rng = np.random.default_rng(seed)
    feats = np.asarray(candidate_features, dtype=np.float64)
    refs = (np.asarray(reference_features, dtype=np.float64)
            if reference_features is not None else feats[:0])
    nearest = nearest_distances(feats, refs)
    selected = []
    available = np.ones(n_cand, dtype=bool)
    while len(selected) < n_select:
        remaining = np.flatnonzero(available)
        distances = nearest[remaining] if len(refs) or selected else np.ones(n_cand)
        scores = distance_selection_scores(weights[remaining], distances, power)
        # Zero QBC must still spread samples in feature space.
        if not np.any(scores):
            scores = distance_selection_scores(np.ones_like(distances), distances, power)
        if fps:
            nxt = int(remaining[np.argmax(scores)])
        else:
            total = float(scores.sum())
            nxt = int(rng.choice(remaining, p=scores / total if total else None))
        selected.append(nxt)
        available[nxt] = False
        update_nearest(feats, nearest, nxt)
    return selected


def adaptive_ft_indices(features, weights, refs, frames, *, quota, fixed, policy, seed, power):
    """Preserve the first FPS batch, then spend remaining slots only above calibrated QBC."""
    minimum = policy.get("min_count", 100)
    threshold = policy["force_std_max_mev_a"]
    if type(minimum) is not int or minimum < 1 or type(threshold) not in (float, int) or not (
        math.isfinite(threshold) and threshold > 0
    ):
        raise ValueError("Invalid adaptive FT minimum or QBC threshold")
    base = min(quota, max(0, minimum - fixed))
    values = np.array([r["f_std_max"] for r in frames], dtype=float) * 1000
    if any(r.get("missing_force_qbc") for r in frames) or not (
        np.isfinite(values).all() and (values >= 0).all() and values.any()
    ):
        raise ValueError("Adaptive FT requires complete non-degenerate committee QBC")
    chosen = select_weighted_kmeans_pp(
        features, weights, reference_features=refs, n_select=base, seed=seed, distance_power=power
    )
    eligible = values > threshold
    eligible[chosen] = False
    extra = np.flatnonzero(eligible)
    if len(extra) and len(chosen) < quota:
        centers = features[chosen] if refs is None else np.vstack((refs, features[chosen]))
        indices = select_weighted_kmeans_pp(
            features[extra], weights[extra], reference_features=centers,
            n_select=quota - len(chosen), seed=seed, distance_power=power,
        )
        chosen.extend(extra[indices].tolist())
    return chosen


def run_remote_dft_sampling(
    root: Path,
    state: dict[str, Any],
    manifest: dict[str, Any],
    *,
    target: int = DEFAULT_SAMPLE_TARGET,
    seed: int = 0,
    feature_extractor=None,
    sampler=None,
) -> dict[str, Any]:
    """Run GS-first + weighted kmeans++ DFT sampling on remote and export frames."""
    root = Path(root).resolve()
    direct_cfg = (manifest.get("config") or {}).get("direct") or {}
    power = direct_cfg.get("distance_power", 2.0)
    raw_snapshot = (state.get("phase_diagrams") or {}).get("mlip") or {}
    snapshot, excluded_outlier_count = _cleaned_hull_snapshot(state, raw_snapshot)
    policy = manifest.get("dft_sampling_policy")
    if policy is not None and policy not in TRAJECTORY_SAMPLING_POLICIES:
        raise ValueError("remote_dft_sampling_unknown_policy")
    if sampler is not None and policy in {TRAJECTORY_SAMPLING_POLICY, INITIAL_DIRECT_POLICY}:
        raise ValueError("remote_dft_sampling_fps_policy_requires_builtin_sampler")
    adaptive = direct_cfg.get("adaptive_ft") if policy == TRAJECTORY_SAMPLING_POLICY else None
    from phase_agent.science.qbc.committee_identity import configured_committee, require_calibration

    expected_committee = configured_committee(
        manifest.get("model_version"), (manifest.get("config") or {}).get("mlip") or {},
    )
    if adaptive is not None:
        require_calibration(adaptive, expected_committee)
    strict = policy in TRAJECTORY_SAMPLING_POLICIES
    dft_refs = manifest.get("dft_references") or []
    locked_hashes = {row["sha256"] for row in dft_refs if row.get("preselected") is True}
    if strict:
        for row in dft_refs:
            ref_path = root / row["path"]
            if not ref_path.is_file() or _sha256_bytes(ref_path.read_bytes()) != row["sha256"]:
                raise ValueError("remote_dft_sampling_dft_reference_mismatch:" + row["path"])
    existing_dft_hashes = {row["sha256"] for row in dft_refs if row.get("sha256")}

    seen_geometries = (
        {key for row in dft_refs if (key := geometry_key({"structure": root / row["path"]}))}
        if strict
        else None
    )
    held = set(manifest.get("holdout_geometry_ids") or [])
    gs_frames = collect_final_gs_frames(snapshot, existing_dft_hashes, seen_geometries)
    if held:
        from ase.io import read
        from phase_agent.science.training.prepare_pt_replay import split_geometry_id

        gs_frames = [r for r in gs_frames if split_geometry_id(
            read(r["structure_path"], format="vasp")
        ) not in held]
    joint = manifest.get("joint_sampling")
    if joint is not None:
        if policy != INITIAL_DIRECT_POLICY or dft_refs or not direct_cfg.get("fixed_features"):
            raise ValueError("Joint first-round DIRECT requires frozen features and no previous DFT references")
        if "excluded" not in joint:
            raise ValueError("Missing joint training pool")
        target = max(len(gs_frames), target)
    available = max(0, target - len(locked_hashes))
    if strict and (len(locked_hashes) > target or len(gs_frames) > available):
        raise ValueError("remote_dft_sampling_fixed_frames_exceed_target")
    gs_selected = gs_frames[:available]
    seen_hashes = set(existing_dft_hashes) | {row["structure_sha256"] for row in gs_selected}

    trajectory_sources: set[str] = set()
    traj_frames = collect_trajectory_frames(
        root,
        state,
        snapshot,
        existing_hashes=seen_hashes,
        trajectory_sources=trajectory_sources,
        seen_geometries=seen_geometries,
        expected_committee=expected_committee if adaptive is not None else None,
    )
    if held:
        traj_frames = [r for r in traj_frames if split_geometry_id(r["atoms"]) not in held]
    if joint is not None:
        from phase_agent.science.training import joint_sampling

        traj_frames = joint_sampling.prepare_pool(joint, gs_selected, traj_frames)
        if not traj_frames:
            raise ValueError("No disjoint Relax-MC candidates for joint sampling")
    remaining_quota = max(0, available - len(gs_selected))
    if adaptive is not None and remaining_quota and not traj_frames:
        raise ValueError("Adaptive FT found no frames with QBC from the calibrated committee")
    if strict and remaining_quota and not trajectory_sources:
        raise RuntimeError("remote_dft_sampling_missing_saved_relax_trajectory")
    has_completed_mc = any(
        t.get("status") == "completed" and t.get("stage") == "deep_search"
        for t in state.get("tasks") or []
    )
    if remaining_quota > 0 and has_completed_mc and not traj_frames:
        raise RuntimeError(
            "remote_dft_sampling_empty_trajectory_pool: completed deep_search tasks exist "
            "but 0 trajectory frames were collected"
        )

    sampled_traj: list[dict[str, Any]] = []
    feature_dim = 0
    feature_model = "MACE-omat-L1+L2"
    features_archive_rel = None
    features_archive_sha256 = None
    cand_feats = None
    ref_feats = None
    cand_weights = None
    chosen_indices: list[int] = []
    if (remaining_quota > 0 or joint is not None) and traj_frames:
        from ase.io import read as ase_read

        valid_refs = [r for r in dft_refs if (root / r["path"]).is_file()]
        ref_atoms = [ase_read(root / r["path"]) for r in valid_refs]
        gs_atoms = [ase_read(Path(r["structure_path"])) for r in gs_selected]
        cand_atoms = [r["atoms"] for r in traj_frames]
        all_atoms = ref_atoms + gs_atoms + cand_atoms

        extractor = feature_extractor or extract_mace_omat_l1_l2_features
        cfg = manifest.get("config") or {}
        model_cfg = cfg.get("mlip") or {}
        model_path = (
            direct_cfg.get("feature_model_path")
            or model_cfg.get("feature_model_path")
            or model_cfg.get("model_path")
            or model_cfg.get("remote_model_path")
        )
        if feature_extractor is None and (fixed := direct_cfg.get("fixed_features")):
            import torch
            from phase_agent.science.history_dft.features import FixedFeatures, sha256

            if sha256(model_path) != fixed["sha256"]:
                raise ValueError("fixed candidate feature model SHA-256 mismatch")
            encoder = FixedFeatures(
                model_path, family=fixed["family"], head=fixed["head"],
                elements=fixed["elements"], num_layers=fixed["num_layers"],
                device="cuda" if torch.cuda.is_available() else "cpu",
            )
            feats = (
                joint_sampling.cached_features(root / "joint_features.npz", encoder, all_atoms,
                                                previous=joint.get("previous_cache"))
                if joint is not None else [encoder.describe(atoms)["global"] for atoms in all_atoms]
            )
            feature_model = encoder.version
        else:
            feats = extractor(all_atoms, model_path=model_path)
        feats = np.asarray(feats, dtype=np.float64)
        if (
            feats.ndim != 2
            or feats.shape[0] != len(all_atoms)
            or not feats.shape[1]
            or not np.isfinite(feats).all()
        ):
            raise ValueError("remote_dft_sampling_invalid_features")
        feature_dim = int(feats.shape[1])
        n_ref = len(ref_atoms) + len(gs_atoms)
        ref_feats = feats[:n_ref] if n_ref > 0 else None
        cand_feats = feats[n_ref:]
        cand_weights = np.asarray([r["weight"] for r in traj_frames], dtype=np.float64)

        if not remaining_quota:
            chosen_indices = []
        elif policy == INITIAL_DIRECT_POLICY:
            from phase_agent.science.training.prepare_pt_replay import select_ids

            references = {f"ref:{i}": vector for i, vector in enumerate(feats[:n_ref])}
            candidates = {str(i): vector for i, vector in enumerate(cand_feats)}
            chosen_indices = [int(key) for key in select_ids(
                candidates, references, {"method": "direct", "pt_target": remaining_quota, "spread": joint is not None}
            )]
        elif adaptive is not None:
            chosen_indices = adaptive_ft_indices(
                cand_feats, cand_weights, ref_feats, traj_frames, quota=remaining_quota,
                fixed=len(gs_selected) + len(locked_hashes), policy=adaptive, seed=seed, power=power,
            )
        else:
            sample_fn = sampler or partial(select_weighted_kmeans_pp, fps=True, distance_power=power)
            chosen_indices = list(
                sample_fn(
                    cand_feats,
                    cand_weights,
                    reference_features=ref_feats,
                    n_select=remaining_quota,
                    seed=seed,
                )
            )
        sampled_traj = [traj_frames[i] for i in chosen_indices]
        if policy == INITIAL_DIRECT_POLICY:
            sampled_traj = [{**row, "selection_mode": "direct"} for row in sampled_traj]

    out_dir = root / "sampled_dft_frames"
    out_dir.mkdir(parents=True, exist_ok=True)
    if cand_feats is not None:
        features_path = out_dir / "sampled_dft_features.npz"
        selected_feats = (
            cand_feats[chosen_indices]
            if chosen_indices
            else np.empty((0, feature_dim), dtype=np.float32)
        )
        np.savez_compressed(
            features_path,
            reference_features=(
                np.asarray(ref_feats, dtype=np.float32)
                if ref_feats is not None
                else np.empty((0, feature_dim), dtype=np.float32)
            ),
            selected_features=np.asarray(selected_feats, dtype=np.float32),
            candidate_weights=np.asarray(cand_weights, dtype=np.float32),
            chosen_indices=np.asarray(chosen_indices, dtype=np.int64),
            candidate_ids=np.asarray([str(r["candidate_id"]) for r in traj_frames]),
        )
        features_archive_rel = "sampled_dft_frames/sampled_dft_features.npz"
        features_archive_sha256 = _sha256_bytes(features_path.read_bytes())
    exported: list[dict[str, Any]] = []
    for idx, row in enumerate([*gs_selected, *sampled_traj]):
        fname = f"frame_{idx:04d}.vasp"
        fpath = out_dir / fname
        if "poscar_bytes" in row:
            fpath.write_bytes(row["poscar_bytes"])
        elif "atoms" in row:
            fpath.write_bytes(_poscar_bytes(row["atoms"]))
        else:
            fpath.write_bytes(Path(row["structure_path"]).read_bytes())
        sha = _sha256_bytes(fpath.read_bytes())
        verified = expected_committee if row.get("force_qbc_committee") == expected_committee else None
        exported.append(
            {
                "candidate_id": row["candidate_id"],
                "structure_id": row.get("structure_id"),
                "source_task_id": row.get("source_task_id"),
                "branch_id": row.get("branch_id"),
                "structure_path": f"sampled_dft_frames/{fname}",
                "structure_sha256": sha,
                "selection_mode": row["selection_mode"],
                "frame_source": row.get("frame_source", "ground_state"),
                "energy_per_atom_std": row.get("energy_per_atom_std"),
                "f_std_max": row.get("f_std_max"),
                "force_qbc_committee": verified,
                "force_qbc_members": len(verified["member_sha256"]) if verified else 0,
                "ehull": row.get("ehull"),
                "f_E": row.get("f_E"),
                "f_F": row.get("f_F"),
                "f_H": row.get("f_H"),
                "weight": row.get("weight"),
            }
        )

    payload = {
        "schema": SAMPLING_SCHEMA,
        **({"adaptive_ft": adaptive, "force_qbc_committee": expected_committee}
           if adaptive is not None else {}),
        "bundle_id": manifest.get("bundle_id"),
        "model_version": manifest.get("model_version"),
        "target": target,
        "cutoffs": {
            "energy_std_eV_per_atom": ENERGY_STD_CUTOFF_EV_PER_ATOM,
            "force_std_eV_per_A": FORCE_STD_CUTOFF_EV_PER_ANG,
            "ehull_eV_per_atom": EHULL_CUTOFF_EV_PER_ATOM,
        },
        "feature_model": feature_model,
        "feature_dim": feature_dim,
        "distance_power": power if policy != INITIAL_DIRECT_POLICY and sampler is None else None,
        "sampling_method": (
            "direct" if policy == INITIAL_DIRECT_POLICY
            else FPS_SAMPLING_METHOD if sampler is None else "custom"
        ),
        "fps": False if policy == INITIAL_DIRECT_POLICY else True if sampler is None else None,
        **(
            {
                "dft_sampling_policy": policy,
                "preselected_dft_sha256": sorted(locked_hashes),
            }
            if strict
            else {}
        ),
        "candidate_sources": dict(Counter(row["frame_source"] for row in traj_frames)),
        "trajectory_sources": sorted(trajectory_sources),
        "selected_sources": dict(Counter(row["frame_source"] for row in exported)),
        "weight_mode": (
            "not_needed"
            if cand_weights is None
            else "qbc_weighted"
            if np.any(cand_weights)
            else "uniform_feature_distance"
        ),
        **(
            {
                "features_archive": features_archive_rel,
                "features_archive_sha256": features_archive_sha256,
            }
            if features_archive_rel
            else {}
        ),
        "reference_dft_count": len(existing_dft_hashes),
        "excluded_hull_outlier_count": excluded_outlier_count,
        "gs_count": len(gs_selected),
        "kmeans_count": 0 if policy == INITIAL_DIRECT_POLICY else len(sampled_traj),
        "direct_count": len(sampled_traj) if policy == INITIAL_DIRECT_POLICY else 0,
        "candidate_pool_count": len(traj_frames),
        "trajectory_pool_count": (
            sum(row["frame_source"] != "mc_pool" for row in traj_frames)
            if strict
            else len(traj_frames)
        ),
        "selected": exported,
    }
    if cand_feats is not None:
        # Reuse the exact sampler input order. Only the 2-D view travels with the receipt.
        try:
            from phase_agent.science.mlip.parent_first_sampling import project_selection

            reference_count = len(ref_atoms)
            coords = project_selection(
                feats,
                [*range(reference_count, n_ref), *(n_ref + int(i) for i in chosen_indices)],
                reference_count=reference_count,
            )
            coords["preselected_rows"] = [
                i for i, ref in enumerate(valid_refs)
                if ref.get("preselected") is True
            ]
            coords["ground_state_count"] = len(gs_selected)
            payload["pca_coords"] = coords
        except Exception as error:
            if joint is not None:
                raise
            payload["projection_error"] = type(error).__name__
        if joint is not None:
            if len(chosen_indices) != remaining_quota:
                raise ValueError("Insufficient uncovered FT candidates")
            payload["joint_selection"] = joint_sampling.publish(
                root, joint, feats, all_atoms, gs_selected, traj_frames, chosen_indices,
                coords, seed, direct_cfg["fixed_features"],
            )
    (root / "dft_sampling_result.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return payload


def verify_remote_dft_sampling(
    destination: Path,
    state: dict[str, Any],
    *,
    snapshot: dict[str, Any] | None = None,
    expected_power: float | None = None,
    frozen_batch: dict | None = None,
) -> dict[str, Any]:
    """Local acceptance check for remote weighted kmeans++ DFT sampling."""
    destination = Path(destination).resolve()
    result_path = destination / "dft_sampling_result.json"
    if not result_path.is_file():
        return {"status": "not_present"}
    data = json.loads(result_path.read_text(encoding="utf-8"))
    if data.get("schema") != SAMPLING_SCHEMA:
        raise ValueError("remote_dft_sampling_schema_invalid")
    selected = data.get("selected") or []
    target = int(data.get("target") or DEFAULT_SAMPLE_TARGET)
    policy = data.get("dft_sampling_policy")
    if policy is not None and policy not in TRAJECTORY_SAMPLING_POLICIES:
        raise ValueError("remote_dft_sampling_unknown_policy")
    strict = policy in TRAJECTORY_SAMPLING_POLICIES
    method = data.get("sampling_method")
    power = data.get("distance_power", 2.0)
    if policy != INITIAL_DIRECT_POLICY and expected_power is not None and power != expected_power:
        raise ValueError("remote_dft_sampling_distance_power_mismatch")
    if (
        policy == LEGACY_TRAJECTORY_SAMPLING_POLICY
        and method in {"weighted_kmeans_pp", "custom"}
        and data.get("fps") is True
        and data.get("sampling_algorithm") == "weighted_farthest_point_sampling"
    ):
        # The frozen v1 supplemental runner records its sampler override separately.
        method = FPS_SAMPLING_METHOD
    locked = set(data.get("preselected_dft_sha256") or []) if strict else set()
    adaptive = data.get("adaptive_ft")
    if frozen_batch is not None and (adaptive is not None or frozen_batch.get("adaptive_ft") is not None):
        if adaptive != frozen_batch.get("adaptive_ft") or target != frozen_batch.get("dft_sample_target"):
            raise ValueError("remote_dft_sampling_adaptive_policy_mismatch")
    if adaptive is not None:
        if policy != TRAJECTORY_SAMPLING_POLICY or adaptive.get("model_version") != data.get("model_version"):
            raise ValueError("remote_dft_sampling_adaptive_model_mismatch")
        from phase_agent.science.qbc.committee_identity import require_calibration

        expected_committee = data.get("force_qbc_committee")
        if frozen_batch is None or expected_committee != frozen_batch.get("force_qbc_committee"):
            raise ValueError("remote_dft_sampling_committee_mismatch")
        if (not isinstance(expected_committee, dict)
                or expected_committee.get("model_version") != data.get("model_version")
                or len(expected_committee.get("member_sha256") or []) < 2):
            raise ValueError("remote_dft_sampling_invalid_committee")
        require_calibration(adaptive, expected_committee)
        fixed = len(locked) + data["gs_count"]
        minimum = min(target, adaptive.get("min_count", 100))
        base = max(0, minimum - fixed)
        if len(selected) < data["gs_count"] + min(base, data["candidate_pool_count"]):
            raise ValueError("remote_dft_sampling_missing_base")
        for row in selected[data["gs_count"]:]:
            score = row.get("f_std_max")
            if (row.get("force_qbc_committee") != expected_committee
                    or row.get("force_qbc_members") != len(expected_committee["member_sha256"])
                    or type(score) not in (int, float)
                    or not math.isfinite(score) or score < 0):
                raise ValueError("remote_dft_sampling_invalid_committee")
        if any(r["f_std_max"] * 1000 <= adaptive["force_std_max_mev_a"]
               for r in selected[data["gs_count"] + base:]):
            raise ValueError("remote_dft_sampling_below_threshold")
    if len(selected) + len(locked) > target:
        raise ValueError("remote_dft_sampling_exceeds_target")
    if strict:
        sources = Counter(row.get("frame_source") for row in selected)
        modes = Counter(row.get("selection_mode") for row in selected)
        trajectory_mode = "direct" if policy == INITIAL_DIRECT_POLICY else "weighted_kmeans_pp"
        if (
            data.get("gs_count") != modes["phase_diagram_gs"]
            or data.get("kmeans_count") != modes["weighted_kmeans_pp"]
            or data.get("direct_count", 0) != modes["direct"]
            or len(selected) != modes["phase_diagram_gs"] + modes[trajectory_mode]
            or (
                policy == TRAJECTORY_SAMPLING_POLICY
                and (method != FPS_SAMPLING_METHOD or data.get("fps") is not True)
            )
            or (
                policy == INITIAL_DIRECT_POLICY and (method != "direct" or data.get("fps") is not False)
            )
            or (
                policy == LEGACY_TRAJECTORY_SAMPLING_POLICY
                and method not in {"weighted_kmeans_pp", FPS_SAMPLING_METHOD}
            )
            or dict(sources) != data.get("selected_sources")
            or any(
                row.get("frame_source") not in {"mc_pool", "mc_trajectory", "relax_trajectory"}
                for row in selected
                if row.get("selection_mode") == trajectory_mode
            )
            or (
                len(locked) + data.get("gs_count", 0) < target
                and not data.get("trajectory_sources")
            )
        ):
            raise ValueError("remote_dft_sampling_trajectory_policy_invalid")

    existing_dft_hashes = {
        r.get("structure_sha256")
        for r in state.get("dft_dataset_records") or []
        if r.get("status") == "completed"
        and r.get("training_ready") is True
        and r.get("structure_sha256")
    }
    existing_dft_hashes.update(locked)
    seen_hashes: set[str] = set()
    current = snapshot or (state.get("phase_diagrams") or {}).get("mlip") or {}
    check_endpoint = _o1_endpoint(state, current)
    if check_endpoint:
        tasks = {t["task_id"]: t for t in state.get("tasks") or [] if t.get("task_id")}
        entries = {e["structure_sha256"]: e for e in current.get("entries") or []
                   if e.get("structure_sha256")}
    for row in selected:
        rel = row.get("structure_path") or ""
        fpath = (destination / rel).resolve()
        if not fpath.is_relative_to(destination) or not fpath.is_file():
            raise ValueError("remote_dft_sampling_frame_missing:" + str(rel))
        actual = _sha256_bytes(fpath.read_bytes())
        if actual != row.get("structure_sha256"):
            raise ValueError("remote_dft_sampling_frame_checksum_mismatch:" + str(rel))
        if check_endpoint:
            from ase.io import read

            if "Na" not in read(fpath, format="vasp").symbols:
                source = tasks.get(row.get("source_task_id")) or entries.get(actual) or row
                if _source_phase(state, source) != "O1":
                    raise ValueError("remote_dft_sampling_invalid_na0_source")
        if actual in existing_dft_hashes:
            raise ValueError("remote_dft_sampling_reselected_existing_dft:" + actual)
        if actual in seen_hashes:
            raise ValueError("remote_dft_sampling_duplicate_frame:" + actual)
        seen_hashes.add(actual)
        if row.get("selection_mode") in {"weighted_kmeans_pp", "direct"}:
            expected = compute_sampling_weight(
                row["energy_per_atom_std"],
                row["f_std_max"],
                row["ehull"],
            )
            for k in ("f_E", "f_F", "f_H", "weight"):
                if not math.isclose(float(row[k]), expected[k], rel_tol=1e-7, abs_tol=1e-9):
                    raise ValueError(f"remote_dft_sampling_weight_mismatch:{k}")

    from phase_agent.science.training.cumulative_training_records import reserved_holdouts

    held = reserved_holdouts(state)[1]
    if held:
        from ase.io import read
        from phase_agent.science.training.prepare_pt_replay import split_geometry_id

        if any(split_geometry_id(read(destination / r["structure_path"], format="vasp"))
               in held for r in selected):
            raise ValueError("remote_dft_sampling_holdout_overlap")

    if snapshot is not None:
        cleaned_snapshot, _ = _cleaned_hull_snapshot(state, snapshot)
        previous_geometries = set()
        if strict:
            from phase_agent.science.training.cumulative_training_records import sampling_references

            previous_geometries.update(geometry_key(row) for row in sampling_references(state))
            previous_geometries.update(
                key
                for row in state.get("tasks") or []
                if row.get("input_structure_sha256") in locked
                and row.get("structure_path")
                and (key := geometry_key({"structure": row["structure_path"]}))
            )
        required_gs = {
            e.get("structure_sha256")
            for e in cleaned_snapshot.get("entries") or []
            if e.get("is_stable")
            and e.get("structure_sha256")
            and e.get("structure_sha256") not in existing_dft_hashes
            and not (held and e.get("structure_path") and split_geometry_id(
                read(e["structure_path"], format="vasp")
            ) in held)
            and (
                not strict
                or not e.get("structure_path")
                or geometry_key({"structure": e["structure_path"]}) not in previous_geometries
            )
        }
        if strict:
            # A repeated hull geometry can have more than one POSCAR byte representation.
            got_geometries = {
                key
                for row in selected
                if row.get("selection_mode") == "phase_diagram_gs"
                if (key := geometry_key({"structure": destination / row["structure_path"]}))
            }
            required_gs -= {
                e["structure_sha256"]
                for e in cleaned_snapshot.get("entries") or []
                if e.get("structure_sha256") in required_gs
                and e.get("structure_path")
                and geometry_key({"structure": e["structure_path"]}) in got_geometries
            }
        if (strict or len(required_gs) <= target) and not required_gs.issubset(seen_hashes):
            raise ValueError("remote_dft_sampling_missing_final_gs_frames")

    return {
        "status": "accepted",
        "selected_count": len(selected),
        **({"adaptive_ft": data["adaptive_ft"]} if data.get("adaptive_ft") else {}),
        **({"joint_selection": data["joint_selection"]} if data.get("joint_selection") else {}),
        "gs_count": data.get("gs_count", 0),
        "kmeans_count": data.get("kmeans_count", 0),
        "direct_count": data.get("direct_count", 0),
        "reference_dft_count": data.get("reference_dft_count", 0),
        "feature_model": data.get("feature_model"),
        "sampling_method": method,
        "distance_power": power if method == FPS_SAMPLING_METHOD else None,
        "dft_sampling_policy": data.get("dft_sampling_policy"),
        "preselected_dft_sha256": sorted(locked),
        "hull_version": (snapshot or {}).get("version"),
        "candidate_sources": data.get("candidate_sources"),
        "selected_sources": data.get("selected_sources"),
        "weight_mode": data.get("weight_mode"),
        "result_path": str(result_path),
    }
