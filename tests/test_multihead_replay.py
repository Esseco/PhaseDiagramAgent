"""Replay uses the original teacher and a single frozen set for all seeds."""

import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import pytest
import yaml
from ase import Atoms
from ase.io import read, write

from phase_agent.configuration.defaults.default_mace_committee_config import (
    default_mace_committee_config,
)


def history(count=381):
    return {
        "status": "results_received",
        "returned_results": {"status": "validation_required"},
        "report": {
            "epoch": "epoch5",
            "external_committee": {"pt": {"sha256": "a" * 64, "path": "/remote/pt.xyz"}},
            "dataset_scope": {"cumulative_records": count},
        },
    }


@pytest.mark.parametrize(
    "count,ratio", [(1, 5), (99, 5), (100, 2), (199, 2), (200, 1), (301, 1), (1524, 1)]
)
def test_pt_target_depends_only_on_current_ft_training_frames(count, ratio):
    from phase_agent.science.training.multihead_replay import replay_policy

    settings = default_mace_committee_config()
    for prior in (None, history(8), history(381)):
        jobs = {
            "failed": {**history(20), "status": "results_invalid"},
            "pending": {**history(12), "status": "inputs_prepared"},
        }
        if prior:
            jobs["old"] = prior
        plan = replay_policy({"remote_finetune_jobs": jobs}, count, settings)
        assert plan["ft_frames"] == count and plan["pt_per_ft"] == ratio
        assert plan["pt_target"] == count * ratio
        assert plan["method"] == ("kmeans_pp_fps" if prior else "direct")
        assert (plan["ft_weight"], plan["pt_weight"]) == (1.0, 0.2)


def test_latest_replay_cache_survives_sorted_state_and_ambiguous_history():
    from phase_agent.science.training.multihead_replay import replay_policy

    settings = default_mace_committee_config()
    jobs = {"f68": history(), "00c": history()}
    for index, job in enumerate(jobs.values(), 1):
        job["report"]["training_round"] = f"MLIP-finetune-round-{index:04d}"
        job["returned_results"]["replay"] = {"path": f"/work/{index}/pt_replay.extxyz"}
    state = {"remote_finetune_jobs": jobs}
    before = replay_policy(state, 100, settings)
    assert before["previous"]["path"] == "/work/2/pt_replay.extxyz"
    assert replay_policy(json.loads(json.dumps(state, sort_keys=True)), 100, settings) == before

    for job in jobs.values():
        del job["report"]["training_round"]
    unbound = replay_policy(state, 100, settings)
    assert "previous" not in unbound
    assert unbound["method"] == "kmeans_pp_fps" and unbound["pt_target"] == 200


def test_first_pt_is_direct_and_failed_registration_cannot_advance_it():
    from phase_agent.science.training.multihead_replay import replay_policy

    settings = default_mace_committee_config()
    assert settings["enabled"] is False
    assert settings["training"]["multiheads_finetuning"] is True
    state = {"remote_finetune_jobs": {"x": {**history(), "status": "cancelled"}}}
    plan = replay_policy(state, 42, settings)
    assert plan["ft_frames"] == 42
    assert plan["method"] == "direct" and plan["pt_target"] == 210
    settings["training"]["multiheads_finetuning"] = False
    assert replay_policy(state, 42, settings) is None


def test_portable_multihead_binds_foundation_and_one_replay_before_array(tmp_path):
    from phase_agent.tools.workflows.prepare_remote_finetune import prepare_remote_finetune
    from tests.test_dft_comparison_csv import add_result

    state = {}
    for index in range(10):
        add_result(state, task_id=f"T{index}", cell=5 + index / 50)
    base = {"version": "m1", "model_path": "/remote/base.model", "mace_head": "default"}
    state["confirmed_config"] = {"mlip": base}
    state["active_model"] = {
        "version": "m2",
        "model_path": "/remote/ft.model",
        "mace_head": "target_head",
    }
    settings = default_mace_committee_config()
    settings["labels"]["include_stress"] = False
    config = {
        "mlip_finetune": settings,
        "upload_batches_directory": str(tmp_path),
        "mlip": state["active_model"],
        "python_environments": {"remote_mlip": "mace"},
    }
    result = prepare_remote_finetune(state, config)
    assert result["status"] == "awaiting_remote_training" and not result["submitted"]
    assert (
        "训练 8" in result["reason"]
        and "DIRECT" in result["reason"]
        and "PT 目标 40" in result["reason"]
    )
    job = next(iter(result["state"]["remote_finetune_jobs"].values()))
    inputs = Path(job["directory"]) / "inputs"
    assert job["report"]["split_counts"] == {"train": 8, "valid": 1, "test": 1}
    assert job["report"]["replay"]["pt_target"] == 40
    assert job["handoff"]["job_count"] == 6
    assert job["handoff"]["training_job_count"] == 4
    with zipfile.ZipFile(job["upload_archive"]) as archive:
        submission = json.loads(archive.read("submission_plan.json"))
        assert submission["afterany"] == {
            "inputs/GPU.sh": ["inputs/prepare_pt.sh"],
            "inputs/collect_results.sh": ["inputs/GPU.sh"],
        }
        assert "inputs/prepare_pt_replay.py" in archive.namelist()
        assert "inputs/train_multihead.py" in archive.namelist()
        assert not any("cv_" in p for p in archive.namelist())
        assert not any("pt_replay.extxyz" in p for p in archive.namelist())
    assert not list(inputs.glob("main_cv_*"))
    for name in ("com_1", "com_4"):
        cfg = yaml.safe_load((inputs / name / "mace_train.yaml").read_text(encoding="utf-8"))
        assert (
            cfg["foundation_head"] == "default" and cfg["foundation_model"] == "/remote/base.model"
        )
        assert cfg["pt_train_file"] == "../_shared_data/pt_replay.extxyz"
        assert cfg["pt_valid_file"] == "../_shared_data/pt_valid.extxyz"
        assert cfg["valid_file"] != cfg["train_file"] and "test_file" not in cfg
        assert cfg["default_dtype"] == "float32" and cfg["stress_weight"] == 0
        assert cfg["E0s"] == "foundation" and cfg["lr"] == 1e-4
        assert cfg["plot"] is False
        assert "target_head" in cfg["heads"] and "pt_head" not in cfg["heads"]
        ft = read(inputs / name / cfg["train_file"], ":")
        assert all(a.info["head"] == "target_head" and a.info["config_weight"] == 1 for a in ft)
        held_out = read(inputs / "_shared_data/test.xyz", ":")
        valid = read(inputs / name / cfg["valid_file"], ":")
        assert len({a.info["data_id"] for a in [*ft, *valid, *held_out]}) == 10
    resumed = prepare_remote_finetune(result["state"], config)
    assert list(resumed["state"]["remote_finetune_jobs"]) == list(
        result["state"]["remote_finetune_jobs"]
    )
    assert resumed["handoffs"] == [job["handoff"]]
    assert resumed["reason"] == result["reason"]
    # Receiving this very package must not turn a retry into a second fit.
    job["status"] = "results_received"
    job["returned_results"] = {
        "status": "validation_required",
        "issues": [],
        "test_metrics": {
            "energy_MAE_meV_per_atom": 2,
            "energy_RMSE_meV_per_atom": 3,
            "force_MAE_meV_per_A": 10,
            "force_RMSE_meV_per_A": 12,
        },
        "replay": {"path": "/remote/pt_replay.extxyz", "sha256": "a" * 64},
    }
    completed = prepare_remote_finetune(result["state"], config)
    assert completed["status"] == "training_results_received"
    assert len(completed["state"]["remote_finetune_jobs"]) == 1
    for index in range(10, 20):
        add_result(result["state"], task_id=f"T{index}", cell=5 + index / 50)
    following = prepare_remote_finetune(result["state"], config)
    assert following["status"] == "awaiting_remote_training"
    assert "KMeans++ FPS" in following["reason"] and "PT 目标 80" in following["reason"]
    next_job = list(following["state"]["remote_finetune_jobs"].values())[-1]
    replay = next_job["report"]["replay"]
    assert (replay["method"], replay["ft_frames"]) == ("kmeans_pp_fps", 16)
    assert replay["pt_per_ft"] == 5 and replay["pt_target"] == 80
    assert replay["previous"]["sha256"] == "a" * 64


def test_minimal_training_configuration_uses_the_same_four_multihead_defaults(tmp_path):
    from phase_agent.tools.workflows.prepare_remote_finetune import prepare_remote_finetune
    from tests.test_dft_comparison_csv import add_result

    state = {}
    for i in range(6):
        add_result(state, task_id=f"T{i}", cell=5 + i / 50)
    config = {
        "mlip": {"version": "m1", "model_path": "/hpc/original.model"},
        "upload_batches_directory": str(tmp_path),
        "mlip_finetune": {"labels": {"include_stress": False}},
    }
    result = prepare_remote_finetune(state, config)
    job = next(iter(result["state"]["remote_finetune_jobs"].values()))
    assert job["report"]["replay"]["pt_target"] == 20
    assert job["report"]["config"]["training"]["default_dtype"] == "float32"
    assert [c["parameters"]["seed"] for c in job["report"]["committees"]] == [
        2026,
        2027,
        2028,
        2029,
    ]
    assert "training" not in config["mlip_finetune"]


def test_grouped_split_preserves_duplicates_pins_and_minority_elements():
    from phase_agent.science.training.prepare_main_model import split_for_training

    records = []
    for index in range(10):
        atoms = Atoms(
            "NaCo" if index else "KCo",
            positions=[[0, 0, 0], [2, 2, 2]],
            cell=[5 + index / 10, 5, 6],
            pbc=True,
        )
        records.append(
            dict(
                branch_id=f"B{index}",
                task_id=f"T{index}",
                data_id=f"D{index}",
                structure=atoms,
                status="completed",
                converged=True,
                energy=-10.0,
                forces=np.zeros((2, 3)),
            )
        )
    records.append(
        {
            **records[3],
            "branch_id": "B10",
            "task_id": "extra",
            "data_id": "copy",
            "structure": records[3]["structure"][::-1],
        }
    )

    def sample(rows):
        splits, rejected = split_for_training(rows, {}, protected_tasks={"T8"})
        assert not rejected and all(splits.values())
        return {
            record["data_id"]: key for key, entries in splits.items() for _, _, record in entries
        }

    records[-1]["structure"].translate([0.5, 1.0, 1.5])
    assignment = sample(records)
    assert assignment == sample(records[::-1])
    assert assignment["copy"] == assignment["D3"]
    assert assignment["D0"] == assignment["D8"] == "train"
    with pytest.raises(ValueError, match="独立来源组"):
        sample([records[3], records[4], records[-1]])
    assert set(sample(records[1:4]).values()) == {"train", "valid", "test"}
    with pytest.raises(ValueError, match="重合"):
        split_for_training(records[1:-1], {}, test_records=[records[-1]])


def test_pt_pool_excludes_translated_and_permuted_ft_and_holdout():
    from phase_agent.science.training.prepare_pt_replay import (
        candidate_pool, geometry_id, split_geometry_id,
    )

    ft = Atoms("Na2Co", positions=[[0, 0, 0], [2, 0, 0], [3, 3, 3]], cell=[6, 6, 6], pbc=True)
    test = ft.copy()
    test.positions[1, 0] += 0.25
    copies = [a[::-1] for a in (ft, test)]
    for atoms in copies:
        atoms.translate([5.125, 1.0, 1.5])
        atoms.wrap()
    eligible = ft.copy()
    eligible.positions[2, 2] -= 0.2
    pool = candidate_pool([*copies, eligible], [ft], [test], {}, {"pt_target": 2, "seed": 3})
    assert geometry_id(eligible) in pool
    assert not set(map(geometry_id, copies)).intersection(pool)
    history_policy = {"pt_target": 2, "seed": 3, "history_test_geometry_ids": [split_geometry_id(test)]}
    assert candidate_pool([*copies, eligible], [ft], [], {}, history_policy).keys() == pool.keys()


def test_sampling_uses_uncovered_direct_clusters_and_farthest_first():
    from phase_agent.science.training.prepare_pt_replay import select_ids

    references = {"ft": np.array([0.0, 0.0])}
    candidates = {
        "same": np.array([0.0, 0.0]),
        "near": np.array([0.1, 0.0]),
        "far": np.array([5.0, 5.0]),
        "other": np.array([-4.0, 4.0]),
    }
    assert set(select_ids(candidates, references, {"method": "direct", "pt_target": 2})) == {
        "far",
        "other",
    }
    fps = select_ids(candidates, references, {"method": "kmeans_pp_fps", "pt_target": 2})
    assert fps == ["far", "other"]


def test_actual_replay_reuses_only_verified_original_labels(tmp_path):
    from ase.calculators.calculator import Calculator, all_changes
    from phase_agent.science.training.prepare_pt_replay import geometry_id, prepare, verify_replay

    class Teacher(Calculator):
        head = "default"
        implemented_properties = ["energy", "forces", "stress"]
        calls = 0

        def get_descriptors(self, atoms, **kwargs):
            return np.column_stack((atoms.positions, np.full(len(atoms), atoms.get_volume())))

        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            self.calls += 1
            self.results = {
                "energy": -4.25,
                "forces": np.zeros((len(atoms), 3)),
                "stress": np.zeros(6),
            }

    model = tmp_path / "base.model"
    model.write_bytes(b"synthetic")
    atoms = Atoms("NaCo", positions=[[0, 0, 0], [2.3, 2.3, 2.3]], cell=[5, 5, 5], pbc=True)
    atoms.info.update(head="target_head", config_weight=1.0, REF_energy=-234.5)
    assert geometry_id(atoms) == geometry_id(atoms[::-1])

    def run(name, previous=None, holdout=None):
        root = tmp_path / name
        data = root / "_shared_data"
        data.mkdir(parents=True)
        write(data / "train.xyz", atoms, format="extxyz")
        write(
            data / "test.xyz",
            holdout if holdout is not None else Atoms("Na", cell=[3, 3, 3], pbc=True),
            format="extxyz",
        )
        write(data / "valid.xyz", Atoms("Co", cell=[4, 4, 4], pbc=True), format="extxyz")
        hashes = {
            k: hashlib.sha256((data / f"{k}.xyz").read_bytes()).hexdigest()
            for k in ("valid", "test")
        }
        policy = {
            "ft_frames": 1,
            "ft_sha256": hashlib.sha256((data / "train.xyz").read_bytes()).hexdigest(),
            "pt_target": 5,
            "method": "kmeans_pp_fps" if previous else "direct",
            "ft_weight": 1.0,
            "pt_weight": 0.2,
            "seed": 100,
            "previous": previous,
        }
        settings = default_mace_committee_config(foundation_model=str(model))
        settings["training"]["foundation_head"] = "default"
        write(data / "parents.xyz", atoms, format="extxyz")
        policy["parents_sha256"] = hashlib.sha256((data / "parents.xyz").read_bytes()).hexdigest()
        plan = {"config": settings, "replay": policy, "main_model": {"split_sha256": hashes}}
        teacher = Teacher()
        receipt = prepare(root, plan, teacher)
        assert prepare(root, plan, teacher) == receipt
        frames = read(receipt["path"], ":")
        assert 0 < len(frames) == receipt["pt_frames"] <= 5
        assert all(
            a.info["REF_energy"] == -4.25
            and a.info["head"] == "pt_head"
            and a.info["config_weight"] == 0.2
            for a in frames
        )
        assert all("REF_forces" in a.arrays and "REF_stress" in a.info for a in frames)
        assert geometry_id(atoms) not in set(map(geometry_id, frames))
        assert teacher.calls == (
            len(frames)
            + receipt["valid_frames"]
            - receipt["reused_labels"]
            - receipt["reused_valid_labels"]
        )
        return root, plan, receipt, frames

    _, _, first, frames = run("direct")
    assert first["reused_labels"] == first["reused_valid_labels"] == 0
    root, plan, second, selected = run("fps", first, frames[0])
    assert second["reused_labels"] > 0
    assert geometry_id(frames[0]) not in set(map(geometry_id, selected))
    for change in ({"pt_weight": 0.3}, {"seed": 101}, {"pt_target": 8}):
        modified = {**plan, "replay": {**plan["replay"], **change}}
        with pytest.raises(ValueError, match="PT replay"):
            prepare(root, modified)
    heldout = root / "_shared_data" / "test.xyz"
    original = heldout.read_bytes()
    try:
        write(heldout, selected[0], format="extxyz")
        hashes = {
            **plan["main_model"]["split_sha256"],
            "test": hashlib.sha256(heldout.read_bytes()).hexdigest(),
        }
        with pytest.raises(ValueError, match="PT replay"):
            verify_replay(root, {**plan, "main_model": {"split_sha256": hashes}})
    finally:
        heldout.write_bytes(original)
    assert verify_replay(root, plan) == second
    parents = root / "_shared_data" / "parents.xyz"
    original_parents = parents.read_bytes()
    try:
        parents.write_bytes(b"changed")
        with pytest.raises(ValueError, match="PT replay"):
            prepare(root, plan)
    finally:
        parents.write_bytes(original_parents)
    Path(second["path"]).write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="PT replay"):
        verify_replay(root, plan)
    model.write_bytes(b"changed teacher")
    _, _, third, _ = run("new-model", first)
    assert third["reused_labels"] == 0


def test_weighted_huber_applies_pt_weight_once_and_restores_trainer(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    from phase_agent.tools.remote.train_external_cv_fold import run_weighted

    class UniversalLoss(torch.nn.Module):
        def __init__(self, energy, forces, stress, delta):
            super().__init__()
            self.energy_weight = torch.tensor(energy)
            self.forces_weight = torch.tensor(forces)
            self.stress_weight = torch.tensor(stress)
            self.huber_delta = delta

    def original(args):
        return UniversalLoss(10.0, 10.0, 1.0, 0.01)

    model = tmp_path / "teacher.model"
    torch.save(torch.ones(1, dtype=torch.float64), model)
    checkpoint = model.read_bytes()
    argv = sys.argv

    def train():
        private = Path(sys.argv[-1])
        assert private != model and torch.load(private, weights_only=True).dtype == torch.float32
        loss = trainer.get_loss_fn(None)
        ref = SimpleNamespace(
            ptr=torch.tensor([0, 2]),
            energy=torch.ones(1),
            forces=torch.ones(2, 3),
            stress=torch.ones(1, 3, 3),
            energy_weight=torch.ones(1),
            forces_weight=torch.ones(1),
            stress_weight=torch.ones(1),
        )
        for field in ("energy", "forces", "stress"):
            pred = {k: getattr(ref, k).clone() for k in ("energy", "forces", "stress")}
            pred[field].zero_()
            ref.weight = torch.ones(1)
            ft = loss(ref, pred)
            ref.weight = torch.tensor([0.2])
            assert ft.item() > 0 and loss(ref, pred).item() == pytest.approx(0.2 * ft.item())
        raise RuntimeError("simulated failure")

    trainer = SimpleNamespace(main=train, get_loss_fn=original)
    monkeypatch.setitem(sys.modules, "mace.cli", SimpleNamespace(run_train=trainer))
    monkeypatch.setitem(
        sys.modules, "mace.modules.loss", SimpleNamespace(UniversalLoss=UniversalLoss)
    )
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RuntimeError, match="simulated failure"):
        run_weighted(["mace_run_train"], model, "float32")
    assert trainer.get_loss_fn is original and sys.argv is argv
    assert model.read_bytes() == checkpoint and list(tmp_path.iterdir()) == [model]
