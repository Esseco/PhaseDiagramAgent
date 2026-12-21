"""Tests for remote trajectory retention, weighted kmeans++ DFT sampling, and local acceptance."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
from pathlib import Path

from ase import Atoms
from ase.io import write as ase_write
import numpy as np
import pytest
from pymatgen.io.ase import AseAtomsAdaptor

from phase_agent.agents.reliability.selection.recommend_post_mc_dft import recommend_post_mc_dft
from phase_agent.science.qbc.remote_dft_sampling import (
    EHULL_CUTOFF_EV_PER_ATOM,
    ENERGY_STD_CUTOFF_EV_PER_ATOM,
    FORCE_STD_CUTOFF_EV_PER_ANG,
    INITIAL_DIRECT_POLICY,
    TRAJECTORY_SAMPLING_POLICY,
    compute_sampling_weight,
    run_remote_dft_sampling,
    select_weighted_kmeans_pp,
    verify_remote_dft_sampling,
)


def _make_atoms(scale: float) -> Atoms:
    return Atoms(
        "NaCoO2",
        positions=[[0.0, 0.0, 0.0], [1.4 * scale, 1.4, 1.4], [0.7, 0.7, 2.1], [2.1, 2.1, 0.7]],
        cell=[3.0 * scale, 3.0, 4.0],
        pbc=True,
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_compute_sampling_weight_formula_and_cutoffs():
    res = compute_sampling_weight(0.010, 0.100, 0.050)
    expected_e = 1.0 - math.exp(-0.010 / ENERGY_STD_CUTOFF_EV_PER_ATOM)
    expected_f = 1.0 - math.exp(-0.100 / FORCE_STD_CUTOFF_EV_PER_ANG)
    expected_h = math.exp(-0.050 / EHULL_CUTOFF_EV_PER_ATOM)
    assert math.isclose(res["f_E"], expected_e, rel_tol=1e-12)
    assert math.isclose(res["f_F"], expected_f, rel_tol=1e-12)
    assert math.isclose(res["f_H"], expected_h, rel_tol=1e-12)
    assert math.isclose(res["weight"], expected_e * expected_f * expected_h, rel_tol=1e-12)

    with pytest.raises(ValueError):
        compute_sampling_weight(float("nan"), 0.1, 0.0)


def test_weighted_kmeans_pp_preserves_reference_dft_centers():
    refs = np.array([[0.0, 0.0]])
    cands = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]])
    weights = np.array([1.0, 1.0, 1.0])
    chosen = select_weighted_kmeans_pp(cands, weights, reference_features=refs, n_select=2, seed=42)
    assert len(chosen) == 2
    assert 0 not in chosen
    assert set(chosen) == {1, 2}


def test_later_model_and_inherited_training():
    from phase_agent.policies.branch_conditions import first_mlip_search_pending
    from phase_agent.science.training.cumulative_training_records import sampling_references

    state = dict(confirmed_config_version="c", active_model_version="new")
    assert first_mlip_search_pending(state)
    state["upload_layout"] = {"model_rounds": {"new": 2}}
    assert not first_mlip_search_pending(state)
    state.pop("upload_layout")
    rec = dict(status="completed", checks_passed=True, converged=True, training_ready=True,
               structure=AseAtomsAdaptor.get_structure(_make_atoms(1)).as_dict(),
               dft_data_role="external_ft_train", source_sha256="verified", external_ft_spin_version=1,
               spin_state_check={"applies": False, "status": "not_applicable"})
    state["dft_training_records"] = [rec, rec, dict(rec, checks_passed=False)]
    assert not first_mlip_search_pending(state)
    assert len(list(sampling_references(state))) == 1
    legacy = dict(rec, final_frame_valid=True)
    del legacy["external_ft_spin_version"]
    failed = dict(rec, spin_state_check={"applies": True, "status": "failed"})
    for source in ("dft_dataset_records", "dft_training_records"):
        assert not list(sampling_references({source: [legacy, failed]}))


@pytest.mark.parametrize("exported", [True, False])
def test_remote_sampling_gs_first_traj_kmeans_and_local_acceptance(tmp_path: Path, exported):
    root = tmp_path / "batch"
    task_dir = root / "jobs" / "task_001"
    pool_dir = task_dir / "pool"
    ref_dir = root / "references" / "dft_refs"
    pool_dir.mkdir(parents=True)
    ref_dir.mkdir(parents=True)

    # 1. Previous verified DFT reference
    ref_atoms = _make_atoms(1.0)
    ref_path = ref_dir / "dft_0000.vasp"
    ase_write(ref_path, ref_atoms, format="vasp", direct=True)
    ref_sha = _sha256(ref_path)

    # 2. Final phase diagram GS frame (not in previous DFT)
    gs_atoms = _make_atoms(1.1)
    gs_path = root / "gs_0.vasp"
    ase_write(gs_path, gs_atoms, format="vasp", direct=True)
    gs_sha = _sha256(gs_path)

    # 3. Trajectory frames saved in initial_relax_traj.json and pool traj gz
    init_traj = [
        {
            "structure": AseAtomsAdaptor.get_structure(_make_atoms(1.2 + 0.05 * i)).as_dict(),
            "energy_per_atom_std": 0.015,
            "f_std_max": 0.12,
            "ehull": 0.01 * i,
        }
        for i in range(4)
    ]
    (task_dir / "initial_relax_traj.json").write_text(json.dumps(init_traj), encoding="utf-8")

    mc_traj = [
        {
            "structure": AseAtomsAdaptor.get_structure(_make_atoms(1.5 + 0.05 * i)).as_dict(),
            "energy_per_atom_std": 0.020,
            "f_std_max": 0.15,
            "ehull": 0.02 * i,
        }
        for i in range(4)
    ]
    with gzip.open(pool_dir / "step_0_traj.json.gz", "wt", encoding="utf-8") as stream:
        json.dump(mc_traj, stream)
    (pool_dir / "pool_summary.json").write_text(
        json.dumps([{"step": 0, "relax_traj_file": "step_0_traj.json"}]),
        encoding="utf-8",
    )

    snapshot = {
        "status": "completed",
        "entries": [
            {
                "structure_id": "GS-0",
                "structure_path": str(gs_path),
                "structure_sha256": gs_sha,
                "is_stable": True,
                "ehull": 0.0,
                "phase_identification_status": "identified",
                "composition": {"Na": 1, "Co": 1, "O": 2},
                "eform_per_O2": -1.0,
            }
        ],
    }
    state = {
        "phase_diagrams": {"mlip": snapshot},
        "dft_dataset_records": [
            {
                "task_id": "DFT-OLD",
                "status": "completed",
                "training_ready": True,
                "structure_sha256": ref_sha,
            }
        ],
        "tasks": [
            {
                "task_id": "MC-1",
                "stage": "deep_search",
                "status": "completed",
                "branch_id": "B1",
                "input_path": "jobs/task_001/input.json" if exported else None,
                "result_path": "export/best.vasp" if exported else str(task_dir / "result.json"),
                "outputs": {},
            }
        ],
    }
    manifest = {
        "config": {"direct": {"distance_power": 1}},
        "bundle_id": "bundle-1",
        "model_version": "mace-test",
        "dft_sampling_policy": TRAJECTORY_SAMPLING_POLICY,
        "dft_references": [
            {
                "task_id": "DFT-OLD",
                "path": "references/dft_refs/dft_0000.vasp",
                "sha256": ref_sha,
            }
        ],
    }

    preselected_path = ref_dir / "selected.vasp"
    ase_write(preselected_path, _make_atoms(1.65), format="vasp", direct=True)
    preselected_sha = _sha256(preselected_path)
    manifest["dft_references"].append(
        {
            "task_id": "DFT-PENDING",
            "path": str(preselected_path.relative_to(root)),
            "sha256": preselected_sha,
            "preselected": True,
        }
    )

    features = []

    def fake_extractor(atoms_list, **_kwargs):
        features.extend([float(a.cell[0, 0]), float(len(a))] for a in atoms_list)
        return np.asarray(features)

    result = run_remote_dft_sampling(
        root,
        state,
        manifest,
        target=6,
        seed=7,
        feature_extractor=fake_extractor,
    )
    from ase.io import read
    from phase_agent.science.training.prepare_pt_replay import split_geometry_id

    held = split_geometry_id(read(root / result["selected"][-1]["structure_path"], format="vasp"))
    held_state = {**state, "remote_finetune_jobs": {"job": {
        "activated": True, "report": {"independent_holdout": {"geometry_ids": [held]}},
    }}}
    with pytest.raises(ValueError, match="holdout_overlap"):
        verify_remote_dft_sampling(root, held_state, snapshot=None)

    # A validated extxyz row and its POSCAR can straddle a rounding boundary.
    other = read(root / result["selected"][-1]["structure_path"], format="vasp")
    frac = other.get_scaled_positions()
    frac[0, 0] += 6e-8
    other.set_scaled_positions(frac)
    alias = split_geometry_id(other)
    assert alias != held
    receipt = {"holdout_geometry_version": 2, "holdout_geometry_ids": [alias, held]}
    prior = {"external_execution": {"training_import": receipt}}
    with pytest.raises(ValueError, match="holdout_overlap"):
        verify_remote_dft_sampling(root, {**state, "relax_mc_batches": {"prior": prior}}, snapshot=None)
    assert result["gs_count"] == 1
    assert result["kmeans_count"] == 4
    assert result["sampling_method"] == "weighted_kmeans_pp_fps"
    assert result["fps"] is True
    assert result["distance_power"] == 1
    with pytest.raises(ValueError, match="distance_power_mismatch"):
        verify_remote_dft_sampling(root, state, expected_power=2)
    with np.load(root / result["features_archive"]) as archive:
        centers = np.asarray(features[:3])
        pool = np.asarray(features[3:])
        weights = archive["candidate_weights"].copy()
        remaining = list(range(len(pool)))
        expected = []
        for _ in range(4):
            distances = ((pool[remaining, None] - centers) ** 2).sum(axis=2).min(axis=1)
            scores = weights[remaining] * np.sqrt(distances)
            chosen = remaining.pop(int(np.argmax(scores)))
            expected.append(chosen)
            centers = np.vstack((centers, pool[chosen]))
        assert archive["chosen_indices"].tolist() == expected
    coords = result["pca_coords"]
    assert coords["selected_rows"] == [2, *(3 + i for i in expected)]
    assert coords["preselected_rows"] == [1]
    assert coords["n_frames"] == len(features)
    assert coords["ground_state_count"] == 1
    assert result["candidate_sources"] == {"mc_trajectory": 7}
    assert result["preselected_dft_sha256"] == [preselected_sha]
    assert result["reference_dft_count"] == 2
    assert preselected_sha not in {row["structure_sha256"] for row in result["selected"]}
    assert len(result["selected"]) == 5
    assert result["selected"][0]["selection_mode"] == "phase_diagram_gs"
    assert result["selected"][0]["structure_sha256"] == gs_sha
    direct = run_remote_dft_sampling(
        root, state, {**manifest, "dft_sampling_policy": INITIAL_DIRECT_POLICY},
        target=6, seed=7,
        feature_extractor=lambda frames, **_: [[float(a.cell[0, 0]), len(a)] for a in frames],
    )
    assert direct["sampling_method"] == "direct"
    assert direct["direct_count"] > 0
    assert direct["selected"][0]["structure_sha256"] == gs_sha
    assert verify_remote_dft_sampling(root, state, snapshot=snapshot)["status"] == "accepted"
    calibrated = {"min_count": 3, "force_std_max_mev_a": 150, "model_version": "mace-test"}
    members = [{"model_path": path, "sha256": path * 64} for path in ("a", "b")]
    config = {
        "direct": {"adaptive_ft": calibrated},
        "mlip": {"model_paths": ["a", "b"], "members": members},
    }
    committee = {"model_version": "mace-test", "member_sha256": ["a" * 64, "b" * 64]}
    with pytest.raises(ValueError, match="exact committee"):
        run_remote_dft_sampling(root, state, {**manifest, "config": config}, target=6)
    calibrated["force_qbc_committee"] = {**committee, "member_sha256": ["a" * 64, "c" * 64]}
    with pytest.raises(ValueError, match="exact committee"):
        run_remote_dft_sampling(root, state, {**manifest, "config": config}, target=6)
    calibrated["force_qbc_committee"] = committee
    with pytest.raises(ValueError, match="no frames with QBC"):
        run_remote_dft_sampling(root, state, {**manifest, "config": config}, target=6)
    from phase_agent.science.qbc.committee_identity import stamp_force_qbc

    for frame in [*init_traj, *mc_traj]:
        frame["energy_per_model_per_atom"] = [-0.52, -0.49]
        frame["force_uncertainty_max"] = frame["f_std_max"]
        stamp_force_qbc(frame, committee)
    # A stale frame with a larger score cannot qualify via the manifest's member count.
    mc_traj[-2]["force_qbc_committee"] = {**committee, "member_sha256": ["c" * 64, "d" * 64]}
    mc_traj[-2]["force_uncertainty_max"] = 1.0
    (task_dir / "initial_relax_traj.json").write_text(json.dumps(init_traj), encoding="utf-8")
    with gzip.open(pool_dir / "step_0_traj.json.gz", "wt", encoding="utf-8") as stream:
        json.dump(mc_traj, stream)
    features.clear()
    from phase_agent.analysis.feedback.qbc_calibration import paired_errors

    regular = run_remote_dft_sampling(
        root, state, {**manifest, "config": {"mlip": config["mlip"]}},
        target=6, seed=7, feature_extractor=fake_extractor,
    )
    verified = [r for r in regular["selected"] if r["force_qbc_members"] == 2]
    assert verified and all(r["force_qbc_committee"] == committee for r in verified)
    candidate = dict(verified[0], model_version="mace-test")
    task = dict(task_id="dft", stage="dft_single_point", model_version="mace-test",
                input_structure_sha256=candidate["structure_sha256"])
    forces = [dict(task_id="dft", comparison_status="completed", model_version="mace-test",
                   force_abs_error_eV_per_A=0.01)]
    assert paired_errors({"tasks": [task], "qbc_candidates": [candidate]}, "mace-test", forces)
    features.clear()
    with pytest.raises(ValueError, match="exact committee"):
        run_remote_dft_sampling(
            root, state, {**manifest, "config": {
                **config, "mlip": {**config["mlip"], "mace_head": "other"},
            }}, target=6,
        )
    adaptive = run_remote_dft_sampling(
        root, state, {**manifest, "config": config}, target=6, seed=7,
        feature_extractor=fake_extractor,
    )
    assert adaptive["kmeans_count"] == 1  # one locked + one GS + one trajectory
    frozen = {"adaptive_ft": calibrated, "dft_sample_target": 6, "force_qbc_committee": committee}
    assert adaptive["candidate_sources"] == {"mc_trajectory": 6}
    assert adaptive["selected"][-1]["force_qbc_committee"] == committee
    for altered in (
        {},
        {**committee, "model_version": "old"},
        {**committee, "mace_head": "different"},
        {**committee, "member_sha256": ["a" * 64, "c" * 64]},
    ):
        mutated = {**adaptive, "selected": [
            *adaptive["selected"][:-1],
            {**adaptive["selected"][-1], "force_qbc_committee": altered},
        ]}
        (root / "dft_sampling_result.json").write_text(json.dumps(mutated), encoding="utf8")
        with pytest.raises(ValueError, match="invalid_committee"):
            verify_remote_dft_sampling(root, state, snapshot=snapshot, frozen_batch=frozen)
    (root / "dft_sampling_result.json").write_text(json.dumps(adaptive), encoding="utf8")
    assert verify_remote_dft_sampling(root, state, snapshot=snapshot, frozen_batch=frozen)["adaptive_ft"] == calibrated
    for changed in ({"dft_sample_target": 8}, {"adaptive_ft": None}):
        with pytest.raises(ValueError, match="adaptive_policy_mismatch"):
            verify_remote_dft_sampling(root, state, snapshot=snapshot, frozen_batch={**frozen, **changed})
    # A fixed reference and a new GS satisfy the base; only > 125 meV/A may be added.
    config["direct"]["adaptive_ft"] = {**calibrated, "min_count": 2, "force_std_max_mev_a": 125}
    features.clear()
    extended = run_remote_dft_sampling(
        root, state, {**manifest, "config": config}, target=6, seed=7,
        feature_extractor=fake_extractor,
    )
    assert extended["kmeans_count"] > 0
    frozen = {**frozen, "adaptive_ft": config["direct"]["adaptive_ft"]}
    assert verify_remote_dft_sampling(
        root, state, snapshot=snapshot, frozen_batch=frozen,
    )["status"] == "accepted"
    extended["selected"][-1]["f_std_max"] = .125
    (root / "dft_sampling_result.json").write_text(json.dumps(extended), encoding="utf8")
    with pytest.raises(ValueError, match="below_threshold"):
        verify_remote_dft_sampling(root, state, snapshot=snapshot, frozen_batch=frozen)
    config["mlip"]["model_paths"] = ["a"]
    with pytest.raises(ValueError, match="committee"):
        run_remote_dft_sampling(root, state, {**manifest, "config": config}, target=6, seed=7)
    # Restore FPS for the legacy assertions and the following receipt checks.
    features.clear()
    run_remote_dft_sampling(root, state, manifest, target=6, seed=7, feature_extractor=fake_extractor)

    acceptance = verify_remote_dft_sampling(root, state, snapshot=snapshot)
    assert acceptance["status"] == "accepted"
    assert acceptance["selected_count"] == 5

    # Local recommendation reuses accepted remote sampling directly
    state["remote_dft_sampling"] = {"bundle-1": {**acceptance, "selected": result["selected"]}}
    rec = recommend_post_mc_dft([], {"dft": {"selection": {"max_tasks_per_round": 100}}}, state)
    assert len(rec["selected_candidates"]) == 5
    assert rec["summary"]["source"] == "remote_dft_sampling"

    tampered = {**result, "sampling_method": "weighted_kmeans_pp", "fps": False}
    (root / "dft_sampling_result.json").write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="remote_dft_sampling_trajectory_policy_invalid"):
        verify_remote_dft_sampling(root, state, snapshot=snapshot)

    legacy = {**tampered, "dft_sampling_policy": "gs_dft_trajectory_kmeans_pp_v1"}
    (root / "dft_sampling_result.json").write_text(json.dumps(legacy), encoding="utf-8")
    assert verify_remote_dft_sampling(root, state)["sampling_method"] == "weighted_kmeans_pp"
    legacy.update(fps=True, sampling_algorithm="weighted_farthest_point_sampling")
    (root / "dft_sampling_result.json").write_text(json.dumps(legacy), encoding="utf-8")
    assert verify_remote_dft_sampling(root, state)["sampling_method"] == "weighted_kmeans_pp_fps"

    from zipfile import ZipFile

    from phase_agent.tools.relax_mc_batch.results import _import_supplemental_dft_sampling

    state["active_model_version"] = "mace-test"
    snapshot["version"] = "h"
    state["relax_mc_batches"] = {"bundle-1": {"preselected_dft_sha256": [preselected_sha]}}
    rerun = root / "dft_sampling_rerun.zip"
    source = root / "results.zip"
    destination = root / "base"
    with ZipFile(rerun, "w") as zf:
        zf.writestr("dft_sampling_result.json", json.dumps(legacy))
        for row in legacy["selected"]:
            rel = row["structure_path"]
            zf.write(root / rel, rel)
    with pytest.raises(ValueError, match="supplemental_dft_sampling_binding_mismatch"):
        _import_supplemental_dft_sampling(source, destination, state, "bundle-1", "other")
    assert _import_supplemental_dft_sampling(source, destination, state, "bundle-1", "mace-test")
    assert state["remote_dft_sampling"]["bundle-1"]["sampling_method"] == "weighted_kmeans_pp_fps"
    assert state["active_dft_sampling"]["bundle_id"] == "bundle-1"
    from phase_agent.tools.workflows.post_mc_dft_policy import register_sampling

    from phase_agent.tools.workflows.post_mc_dft_policy import pending_sampled_frames

    replay_state = {**state, "qbc_candidates": [], "remote_finetune_jobs": held_state["remote_finetune_jobs"]}
    with pytest.raises(ValueError, match="holdout_overlap"):
        _import_supplemental_dft_sampling(source, destination, replay_state, "bundle-1", "mace-test")
    assert not replay_state["qbc_candidates"]
    with pytest.raises(ValueError, match="holdout_overlap"):
        pending_sampled_frames(replay_state, state["remote_dft_sampling"]["bundle-1"])

    later = {**_sample("f"), "model_version": "mace-test"}
    register_sampling(state, later)
    assert not _import_supplemental_dft_sampling(source, destination, state, "bundle-1", "mace-test")
    assert state["active_dft_sampling"]["bundle_id"] == "f"
    # Packaging metadata must not make a historical batch current again.
    before = json.dumps(state, sort_keys=True, default=str)
    with ZipFile(rerun, "a") as zf:
        zf.comment = b"repacked"
    assert not _import_supplemental_dft_sampling(source, destination, state, "bundle-1", "mace-test")
    assert json.dumps(state, sort_keys=True, default=str) == before

    # Tampered weight fails local acceptance
    tampered = json.loads(json.dumps(result))
    tampered["selected"][1]["weight"] = 999.0
    (root / "dft_sampling_result.json").write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="remote_dft_sampling_weight_mismatch"):
        verify_remote_dft_sampling(root, state, snapshot=snapshot)


def test_outlier_hull_point_ignored_for_ehull_and_gs_but_retained_for_sampling(tmp_path: Path):
    root = tmp_path / "outlier_batch"
    task_dir = root / "jobs" / "task_001"
    (task_dir / "pool").mkdir(parents=True)

    # Outlier point on raw hull (e.g. extrapolation failure) + true normal GS point
    from phase_agent.science.qbc.remote_dft_sampling import _poscar_bytes

    outlier_atoms = _make_atoms(1.05)
    outlier_struct = AseAtomsAdaptor.get_structure(outlier_atoms)
    outlier_path = root / "outlier.vasp"
    outlier_path.write_bytes(_poscar_bytes(AseAtomsAdaptor.get_atoms(outlier_struct)))
    outlier_sha = _sha256(outlier_path)

    gs_atoms = _make_atoms(1.15)
    gs_path = root / "true_gs.vasp"
    ase_write(gs_path, gs_atoms, format="vasp", direct=True)
    gs_sha = _sha256(gs_path)

    # Put outlier in trajectory pool so it can still be sampled by kmeans++
    (task_dir / "initial_relax_traj.json").write_text(
        json.dumps(
            [
                {
                    "structure": outlier_struct.as_dict(),
                    "energy_per_atom_std": 0.05,
                    "f_std_max": 0.30,
                    "eform_per_O2": -5.0,
                }
            ]
        ),
        encoding="utf-8",
    )

    snapshot = {
        "status": "completed",
        "entries": [
            {
                "structure_id": "OUTLIER-0",
                "structure_path": str(outlier_path),
                "structure_sha256": outlier_sha,
                "is_stable": True,
                "extrapolation_failure": True,
                "ehull": 0.0,
                "phase_identification_status": "identified",
                "composition": {"Na": 1, "Co": 1, "O": 2},
                "eform_per_O2": -5.0,
            },
            {
                "structure_id": "TRUE-GS",
                "structure_path": str(gs_path),
                "structure_sha256": gs_sha,
                "is_stable": False,
                "ehull": 0.5,
                "phase_identification_status": "identified",
                "composition": {"Na": 1, "Co": 1, "O": 2},
                "eform_per_O2": -1.0,
            },
        ],
    }
    state = {
        "phase_diagrams": {"mlip": snapshot},
        "dft_dataset_records": [],
        "tasks": [
            {
                "task_id": "MC-1",
                "stage": "deep_search",
                "status": "completed",
                "branch_id": "B1",
                "result_path": str(task_dir / "result.json"),
                "outputs": {},
            }
        ],
    }
    manifest = {"bundle_id": "b-out", "model_version": "mace-test", "dft_references": []}

    def fake_extractor(atoms_list, **_kwargs):
        return np.array([[float(a.cell[0, 0])] for a in atoms_list], dtype=float)

    result = run_remote_dft_sampling(
        root, state, manifest, target=5, seed=0, feature_extractor=fake_extractor
    )
    assert result["excluded_hull_outlier_count"] == 1
    assert result["gs_count"] == 1
    assert result["selected"][0]["structure_sha256"] == gs_sha
    assert result["kmeans_count"] == 1
    assert result["selected"][1]["structure_sha256"] == outlier_sha
    assert result["selected"][1]["selection_mode"] == "weighted_kmeans_pp"
    assert verify_remote_dft_sampling(root, state, snapshot=snapshot)["status"] == "accepted"


def test_parent_first_subsequent_extrapolation_uses_kmeans_pp(tmp_path: Path, monkeypatch):
    from phase_agent.science.mlip import layered_perturbations
    from phase_agent.science.mlip.parent_first_sampling import run_parent_first_sampling

    parent_path = tmp_path / "parent.vasp"
    ref_path = tmp_path / "ref.vasp"
    model_path = tmp_path / "model.model"
    model_path.write_bytes(b"fake-model")
    ase_write(parent_path, _make_atoms(1.0), format="vasp", direct=True)
    ase_write(ref_path, _make_atoms(0.95), format="vasp", direct=True)

    def fake_perturb(final, out_dir, *, frames_per_parent, **_kwargs):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        struct_file = out_dir / "perturbed.extxyz"
        frames = [_make_atoms(1.2 + 0.1 * i) for i in range(frames_per_parent)]
        ase_write(struct_file, frames, format="extxyz")
        manifest = {
            "identities": [
                {"parent_record_id": "P1", "perturbation_index": i}
                for i in range(frames_per_parent)
            ]
        }
        mpath = out_dir / "manifest.json"
        mpath.write_text(json.dumps(manifest), encoding="utf-8")
        return {
            "structures": str(struct_file),
            "manifest": str(mpath),
            "n_frames": frames_per_parent,
        }

    monkeypatch.setattr(layered_perturbations, "perturb_layered_oxide_structure", fake_perturb)

    def fake_relax(job):
        out = Path(job["output_directory"])
        out.mkdir(parents=True, exist_ok=True)
        relaxed = out / "initial_relaxed.vasp"
        ase_write(relaxed, _make_atoms(1.0), format="vasp", direct=True)
        return {
            "status": "completed",
            "optimizer_converged": True,
            "structure_path": str(relaxed),
            "structure_checksum": _sha256(relaxed),
            "extrapolation_monitor": {
                "final_feature_difference": 0.1,
                "extrapolation_failure": False,
                "failures": [],
            },
        }

    def fake_extract(atoms_list, **_kwargs):
        return np.array([[float(a.cell[0, 0])] for a in atoms_list], dtype=float)

    res = run_parent_first_sampling(
        [{"record_id": "P1", "path": str(parent_path), "sha256": _sha256(parent_path)}],
        [{"task_id": "DFT-0", "path": str(ref_path), "sha256": _sha256(ref_path)}],
        tmp_path / "out",
        model_path=str(model_path),
        model_sha256=_sha256(model_path),
        target=2,
        frames_per_parent=4,
        sampling_method="kmeans_pp",
        relax_fn=fake_relax,
        extract_fn=fake_extract,
    )
    assert res["status"] == "completed"
    assert res["selected_count"] == 2
    saved = json.loads((tmp_path / "out" / "result.json").read_text(encoding="utf-8"))
    assert saved["direct_report"]["method"] == "weighted_kmeans_pp_fps"
    assert saved["direct_report"]["fps"] is True
    assert saved["direct_report"]["reference_count"] == 1


def test_post_dft_assessment_splits_gs_and_round_sample_errors():
    from phase_agent.evidence.post_dft_assessment import post_dft_assessment
    from phase_agent.runtime.post_dft_presentation import post_dft_lines
    from tests.test_dft_comparison_csv import add_result

    state = {}
    add_result(state, task_id="DFT-GS-1", energy_error=0.04, force_error=0.01)
    add_result(state, task_id="DFT-KM-1", energy_error=0.20, force_error=0.05)
    state["tasks"][0]["selection_mode"] = "phase_diagram_gs"
    state["tasks"][0]["is_ground_state"] = True
    state["tasks"][1]["selection_mode"] = "weighted_kmeans_pp"

    assessment = post_dft_assessment(state, {"mlip": {"version": "m1"}})
    assert assessment is not None
    assert assessment["gs_paired_structures"] == 1
    assert assessment["sample_paired_structures"] == 1
    assert math.isclose(assessment["gs_metrics"]["energy_per_atom"]["mae"], 0.020, rel_tol=1e-9)
    assert math.isclose(assessment["sample_metrics"]["energy_per_atom"]["mae"], 0.100, rel_tol=1e-9)

    text = post_dft_lines(state, assessment=assessment)
    assert "本轮 GS 帧（1 对）" in text
    assert "本轮采样数据（1 对）" in text


def test_collect_trajectory_frames_handles_vasp_result_path_and_result_json_pool_summary(
    tmp_path: Path,
):
    task_dir = tmp_path / "jobs" / "00000-MC-1"
    task_dir.mkdir(parents=True)
    frame_path = task_dir / "mc_relaxation_frame_000000.vasp"
    best_path = task_dir / "rank_000_step_0000.vasp"
    ase_write(frame_path, _make_atoms(1.05), format="vasp", direct=True)
    ase_write(best_path, _make_atoms(1.05), format="vasp", direct=True)
    (task_dir / "result.json").write_text(
        json.dumps(
            {
                "outputs": {
                    "pool_summary": [
                        {
                            "structure_file": "mc_relaxation_frame_000000.vasp",
                            "energy_std_per_atom": 0.015,
                            "force_uncertainty_max": 0.12,
                            "ehull": 0.01,
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    state = {
        "phase_diagrams": {"mlip": {"status": "completed", "entries": []}},
        "tasks": [
            {
                "task_id": "MC-1",
                "stage": "deep_search",
                "status": "completed",
                "branch_id": "B1",
                "result_path": "jobs/00000-MC-1/rank_000_step_0000.vasp",
                "outputs": {},
            }
        ],
    }
    manifest = {"bundle_id": "b-vasp", "model_version": "mace-test", "dft_references": []}
    with pytest.raises(RuntimeError, match="remote_dft_sampling_missing_saved_relax_trajectory"):
        run_remote_dft_sampling(
            tmp_path,
            state,
            {**manifest, "dft_sampling_policy": TRAJECTORY_SAMPLING_POLICY},
            target=5,
        )

    def fake_extractor(atoms_list, **_kwargs):
        return np.array([[float(a.cell[0, 0])] for a in atoms_list], dtype=float)

    result = run_remote_dft_sampling(
        tmp_path, state, manifest, target=5, seed=0, feature_extractor=fake_extractor
    )
    assert result["trajectory_pool_count"] == 1
    assert result["kmeans_count"] == 1
    assert result["selected"][0]["selection_mode"] == "weighted_kmeans_pp"


def test_run_remote_dft_sampling_raises_when_completed_mc_yields_empty_pool(tmp_path: Path):
    task_dir = tmp_path / "jobs" / "00000-MC-empty"
    task_dir.mkdir(parents=True)
    (task_dir / "rank_000_step_0000.vasp").write_text("", encoding="utf-8")
    state = {
        "phase_diagrams": {"mlip": {"status": "completed", "entries": []}},
        "tasks": [
            {
                "task_id": "MC-empty",
                "stage": "deep_search",
                "status": "completed",
                "branch_id": "B1",
                "result_path": "jobs/00000-MC-empty/rank_000_step_0000.vasp",
                "outputs": {},
            }
        ],
    }
    manifest = {"bundle_id": "b-empty", "model_version": "mace-test", "dft_references": []}
    with pytest.raises(RuntimeError, match="remote_dft_sampling_empty_trajectory_pool"):
        run_remote_dft_sampling(tmp_path, state, manifest, target=5, seed=0)


def test_zero_qbc_still_uses_reference_feature_distance():
    features = np.array([[0.0], [1.0], [10.0]])
    refs = np.array([[0.0]])
    assert select_weighted_kmeans_pp(
        features, np.zeros(3), reference_features=refs, n_select=1
    ) == [2]
    assert select_weighted_kmeans_pp(
        features, np.zeros(3), reference_features=refs, n_select=1, seed=0, fps=False
    ) == [2]


def test_current_post_mc_scope_rejects_agent_regrouping_and_keeps_registered_points():
    from phase_agent.tools.workflows.post_mc_dft_policy import require_sampled_frames

    ground = {"candidate_id": "gs", "structure_sha256": "a"}
    trajectory = {"candidate_id": "traj", "structure_sha256": "b"}
    state = {
        "active_model_version": "m",
        "phase_diagrams": {"mlip": {"version": "h", "status": "completed"}},
        "remote_dft_sampling": {
            "batch": {
                "status": "accepted",
                "model_version": "m",
                "hull_version": "h",
                "dft_sampling_policy": TRAJECTORY_SAMPLING_POLICY,
                "sampling_method": "weighted_kmeans_pp_fps",
                "selected": [ground, trajectory],
            }
        },
        "qbc_candidates": [ground, trajectory],
        "tasks": [
            {"stage": "dft_single_point", "status": "pending", "input_structure_sha256": "a"}
        ],
    }
    action = {
        "tool": "select_dft_candidates",
        "parameters": {"decisions": [{"candidate_id": "traj", "action": "DFT_SINGLE_POINT"}]},
    }
    require_sampled_frames(action, state)
    sampling = state["remote_dft_sampling"]["batch"]
    sampling.update(
        dft_sampling_policy="gs_dft_trajectory_kmeans_pp_v1",
        sampling_method="weighted_kmeans_pp",
    )
    with pytest.raises(ValueError, match="post_mc_dft_sampling_requires_fps"):
        require_sampled_frames(action, state)
    sampling["sampling_method"] = "weighted_kmeans_pp_fps"
    action["parameters"]["decisions"][0]["candidate_id"] = "regrouped"
    with pytest.raises(ValueError, match="post_mc_dft_selection_must_match_verified_sampling"):
        require_sampled_frames(action, state)
    state["phase_diagrams"]["mlip"]["version"] = "new-hull"
    require_sampled_frames(action, state)

def test_same_sampling_archive_restores_verified_candidates_after_pool_rebuild(tmp_path):
    from phase_agent.tools.relax_mc_batch.results import _import_supplemental_dft_sampling
    from phase_agent.tools.remote.transfer_bundle import checksum
    from phase_agent.tools.workflows.post_mc_dft_policy import (
        merge_sampled_candidates,
        require_sampled_frames,
    )

    archive = tmp_path / "dft_sampling_rerun.zip"
    archive.write_bytes(b"already verified return")
    frames = [
        {"candidate_id": "gs", "structure_sha256": "g", "ehull": 0.0},
        {"candidate_id": "traj", "structure_sha256": "t", "ehull": None},
    ]
    accepted = {
        "archive_checksum": checksum(archive),
        "status": "accepted",
        "model_version": "m",
        "hull_version": "h",
        "dft_sampling_policy": TRAJECTORY_SAMPLING_POLICY,
        "sampling_method": "weighted_kmeans_pp_fps",
        "selected": frames,
    }
    rebuilt = [
        {**frames[0], "phase": "O3"},
        {"candidate_id": "mc", "structure_sha256": "c"},
    ]
    state = {
        "active_model_version": "m",
        "phase_diagrams": {"mlip": {"status": "completed", "version": "h"}},
        "remote_dft_sampling": {"batch": accepted},
        "qbc_candidates": rebuilt,
    }
    action = {
        "tool": "select_dft_candidates",
        "parameters": {
            "decisions": [
                {"candidate_id": r["candidate_id"], "action": "DFT_SINGLE_POINT"}
                for r in frames
            ]
        },
    }
    base = tmp_path / "results.zip"
    assert _import_supplemental_dft_sampling(base, tmp_path, state, "batch", "m")
    by_id = {r["candidate_id"]: r for r in state["qbc_candidates"]}
    assert list(by_id) == ["gs", "mc", "traj"]
    assert by_id["gs"]["phase"] == "O3"
    assert by_id["traj"]["model_version"] == "m"
    require_sampled_frames(action, state)
    assert not _import_supplemental_dft_sampling(base, tmp_path, state, "batch", "m")
    stale = {**frames[0], "structure_sha256": "wrong", "extrapolation_failure": True}
    assert "extrapolation_failure" not in merge_sampled_candidates([stale], accepted)[0]
    state["phase_diagrams"]["mlip"]["version"] = "new"
    state["qbc_candidates"] = rebuilt
    assert not _import_supplemental_dft_sampling(base, tmp_path, state, "batch", "m")
    assert state["qbc_candidates"] == rebuilt


def _scoped_sampling_state():
    return {
        "active_model_version": "m",
        "phase_diagrams": {"mlip": {"status": "completed", "version": "h", "model_version": "m"}},
    }


def _sample(batch):
    return {
        "status": "accepted",
        "model_version": "m",
        "hull_version": "h",
        "bundle_id": batch,
        "sampling_method": "weighted_kmeans_pp_fps",
        "dft_sampling_policy": TRAJECTORY_SAMPLING_POLICY,
        "selected": [{"candidate_id": batch, "structure_sha256": batch * 64}],
    }


def test_current_sampling_survives_sorted_state_and_rejects_altered_frames(tmp_path):
    from phase_agent.tools.step_runner.file_protocol import read_json, write_json
    from phase_agent.tools.workflows.post_mc_dft_policy import (
        register_sampling,
        sampling_candidate_scope,
    )

    state = _scoped_sampling_state()
    for batch in ("f", "a"):
        register_sampling(state, _sample(batch))
    assert sampling_candidate_scope(state) == {"a"}
    path = tmp_path / "state.json"
    write_json(path, state)
    restored = read_json(path)
    assert list(restored["remote_dft_sampling"]) == ["a", "f"]
    assert sampling_candidate_scope(restored) == {"a"}
    restored["remote_dft_sampling"]["a"]["selected"][0]["structure_sha256"] = "c" * 64
    with pytest.raises(ValueError, match="sampling_binding_mismatch"):
        sampling_candidate_scope(restored)


def test_unbound_legacy_batches_never_choose_by_dictionary_order():
    from phase_agent.tools.workflows.post_mc_dft_policy import current_sampling, require_sampled_frames
    from phase_agent.tools.workflows.preview_dft_inputs import preview_dft_inputs

    state = _scoped_sampling_state()
    state["remote_dft_sampling"] = {"a": _sample("a")}
    assert current_sampling(state)["bundle_id"] == "a"
    state["qbc_candidates"] = _sample("a")["selected"] + _sample("f")["selected"]
    action = {
        "tool": "select_dft_candidates",
        "parameters": {"decisions": [{"candidate_id": "f", "action": "DFT_SINGLE_POINT"}]},
    }
    for order in ("af", "fa"):
        state["remote_dft_sampling"] = {batch: _sample(batch) for batch in order}
        with pytest.raises(ValueError, match="ambiguous_post_mc_dft_sampling"):
            require_sampled_frames(action, state)
        preview, error = preview_dft_inputs(action, state, {})
        assert preview is None and "ambiguous_post_mc_dft_sampling" in error
        assert "a, f" in error


@pytest.mark.parametrize("change", ["hull", "model", "pending"])
def test_historical_sampling_does_not_drive_current_recommendation_or_memory(change):
    from phase_agent.evidence.memory_action_scope import memory_action_scope

    state = _scoped_sampling_state()
    state["remote_dft_sampling"] = {"a": _sample("a")}
    if change == "hull":
        state["phase_diagrams"]["mlip"]["version"] = "new"
    elif change == "model":
        state["remote_dft_sampling"]["a"]["model_version"] = "old"
    else:
        state["phase_diagrams"]["mlip"]["status"] = "pending"
    assert not recommend_post_mc_dft([], {}, state)["selected_candidates"]
    assert memory_action_scope(state)["source"] != "accepted_remote_dft_sampling"


def test_verified_sampling_rejects_duplicate_ids_before_merging():
    from phase_agent.tools.workflows.post_mc_dft_policy import register_sampling

    state = _scoped_sampling_state()
    row = _sample("a")
    row["selected"].append({"candidate_id": "a", "structure_sha256": "f" * 64})
    with pytest.raises(ValueError, match="invalid_sampled_frame_identity"):
        register_sampling(state, row)
    assert "remote_dft_sampling" not in state


@pytest.mark.parametrize("fault", ["bad_record", "missing_row", "wrong_bundle", "bad_key"])
def test_damaged_active_sampling_never_selects_another_batch(fault):
    from phase_agent.tools.workflows.post_mc_dft_policy import (
        SamplingConflict,
        current_sampling,
        register_sampling,
    )

    state = _scoped_sampling_state()
    for batch in ("a", "f"):
        register_sampling(state, _sample(batch))
    if fault == "bad_record":
        state["active_dft_sampling"] = ["bad"]
    elif fault == "missing_row":
        del state["remote_dft_sampling"]["f"]
    elif fault == "wrong_bundle":
        state["remote_dft_sampling"]["f"]["bundle_id"] = "a"
    else:
        state["active_dft_sampling"]["bundle_id"] = []
    with pytest.raises(SamplingConflict, match="sampling_binding_mismatch"):
        current_sampling(state)


@pytest.mark.parametrize("fault", ["duplicate", "bad_frame", "missing_selected"])
def test_single_legacy_sampling_still_requires_unique_frame_identities(fault):
    from phase_agent.tools.workflows.post_mc_dft_policy import SamplingConflict, current_sampling

    state = _scoped_sampling_state()
    row = _sample("a")
    row.pop("bundle_id")
    if fault == "duplicate":
        row["selected"].append(dict(row["selected"][0]))
    elif fault == "bad_frame":
        row["selected"].append("invalid")
    else:
        del row["selected"]
        row["selected_count"] = 1
    state["remote_dft_sampling"] = {"a": row}
    with pytest.raises(SamplingConflict, match="invalid_sampled_frame_identity"):
        current_sampling(state)


def test_resampled_frame_does_not_inherit_another_models_flags():
    from phase_agent.tools.workflows.post_mc_dft_policy import merge_sampled_candidates

    batch = _sample("a")
    stale = {**batch["selected"][0], "model_version": "old", "extrapolation_failure": True}
    candidate, = merge_sampled_candidates([stale], batch)
    assert candidate["model_version"] == "m"
    assert "extrapolation_failure" not in candidate


def test_ambiguous_sampling_is_a_structured_validation_error():
    from phase_agent.tools.workflows.validate_dft_agent_decisions import validate_dft_agent_decisions
    from phase_agent.configuration.defaults.default_dft_decision_config import default_dft_decision_config

    state = _scoped_sampling_state()
    state["remote_dft_sampling"] = {key: _sample(key) for key in "af"}
    decision = {"candidate_id": "a", "action": "DFT_SINGLE_POINT", "reason": "check"}
    result = validate_dft_agent_decisions(
        {"source": "codex", "decisions": [decision]},
        [{"candidate_id": "a", "atom_count": 1}],
        state,
        config=default_dft_decision_config(),
        config_version="c",
        remaining_budget=1000,
    )
    assert not result["valid"] and not result["accepted"]
    assert any("ambiguous_post_mc_dft_sampling" in error for error in result["errors"])


def test_drilldown_uses_same_sampling_as_decision_or_reports_conflict():
    from phase_agent.evidence.drilldown import run_drilldown_queries
    from phase_agent.tools.workflows.post_mc_dft_policy import register_sampling

    state = _scoped_sampling_state()
    for bid, weight in (("f", 0.9), ("a", 0.2)):
        row = _sample(bid)
        row["selected"][0]["weight"] = weight
        register_sampling(state, row)
    restored = json.loads(json.dumps(state, sort_keys=True))

    def query():
        return run_drilldown_queries({"facts": {"state": restored}}, ["sampling_weight_stats"])[
            "sampling_weight_stats"
        ]

    assert query()["weight_max"] == 0.2
    del restored["active_dft_sampling"]
    assert query()["status"] == "unavailable"
    assert "ambiguous_post_mc" in query()["reason"]
    restored["active_model_version"] = "other"
    assert query() == {"status": "unavailable"}


def test_project_fps_distance_power():
    features = np.array([[1.0], [2.0]])
    weights = np.array([3.0, 1.0])
    options = dict(reference_features=np.array([[0.0]]), n_select=1)
    assert select_weighted_kmeans_pp(features, weights, **options) == [1]
    assert select_weighted_kmeans_pp(features, weights, distance_power=1, **options) == [0]
    with pytest.raises(ValueError, match="distance_power"):
        select_weighted_kmeans_pp(features, weights, distance_power=-1, **options)
