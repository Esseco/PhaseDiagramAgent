from phase_agent.runtime.codex.mcp import _TOOLS


def test_external_committee_is_a_declared_mcp_tool():
    assert "phase_register_external_committee" in {tool["name"] for tool in _TOOLS}


def test_external_bundle_rejects_wrong_fold_or_checkpoint():
    import copy
    from pytest import raises
    from phase_agent.tools.local.recover_remote_training import _verify_external_results

    member = {
        "model_id": "seed",
        "model_path": "/hpc/target.model",
        "sha256": "a" * 64,
        "mace_head": "target_head",
        "mace_default_dtype": "float32",
    }
    model = dict(
        member, remote_model_path=member["model_path"], is_main_model=True, is_committee_member=True
    )
    report = {
        "external_committee": {"members": [member]},
        "main_model": {
            "final_model": "seed",
            "fold_jobs": [{"model_id": "fold_1", "heldout_atoms": {"DFT-a:0": 1}}],
        },
    }
    energy = [{"fold": "fold_1", "data_id": "DFT-a:0"}]
    forces = [dict(energy[0], atom_index=0, component=c) for c in "xyz"]
    _verify_external_results(report, [model], energy, forces)
    with raises(ValueError, match="forces differ"):
        _verify_external_results(report, [model], energy, forces[:-1])
    bad_model = copy.copy(model)
    bad_model["mace_head"] = "pt_head"
    with raises(ValueError, match="checkpoint identity"):
        _verify_external_results(report, [bad_model], energy, forces)


def test_external_paths_and_digests_require_four_distinct_members():
    from pytest import raises
    from phase_agent.runtime.codex.external_committee import _verified_members

    members = [
        {
            "path": f"/hpc/seed{seed}.model",
            "sha256": str(seed) * 64,
            "status": "completed",
            "seed": seed,
            "head": "target_head",
            "dtype": "float32",
            "training_data_version": "dataset",
        }
        for seed in range(4)
    ]
    evidence = {"members": members, "main_seed": 0, "data_version": "dataset"}
    assert len(_verified_members(evidence)) == 4
    members[1]["sha256"] = members[0]["sha256"]
    with raises(ValueError, match="distinct sha256"):
        _verified_members(evidence)


def test_external_register_only_tests_predeclared_main_on_untouched_data(tmp_path, monkeypatch):
    import json
    from pathlib import Path
    from threading import Lock
    from types import SimpleNamespace
    from zipfile import ZipFile

    from ase.io import write
    import pytest
    from phase_agent.configuration.defaults.default_mace_committee_config import (
        default_mace_committee_config,
    )
    from phase_agent.runtime.codex import external_committee as external
    from phase_agent.science.training.prepare_main_model import split_for_training
    from phase_agent.science.training.cumulative_training_records import cumulative_training_records
    from tests.test_dft_comparison_csv import add_result

    settings = default_mace_committee_config()
    settings["labels"]["include_stress"] = False
    base = {"model_path": "/hpc/base.model"}
    state = {
        "active_model_version": "m1",
        "upload_layout": {"model_rounds": {"m1": 6}},
        "confirmed_config": {"mlip_finetune": settings, "mlip": base},
    }
    for i in range(10):
        add_result(state, task_id=f"T{i}", cell=5 + i / 50)
    path = tmp_path / "state" / "state.json"
    path.parent.mkdir()
    path.write_text(json.dumps(state), encoding="utf-8")
    control = SimpleNamespace(state_path=path, chat_handler=SimpleNamespace(lock=Lock()))
    committed = []
    monkeypatch.setattr(
        external, "commit_result_recovery", lambda p, s, *a, **kw: committed.append(s)
    )
    splits, _ = split_for_training(cumulative_training_records(state), settings)
    ft = tmp_path / "ft.xyz"
    write(ft, [a for _, a, _ in splits["train"]], format="extxyz")
    data_version = "dataset:" + "b" * 16
    evidence = {
        "slurm_job_id": "123",
        "ft_sha256": external.checksum(ft),
        "main_seed": 2026,
        "foundation": {"path": base["model_path"], "sha256": "a" * 64},
        "pt": {"path": "/hpc/pt.xyz", "sha256": "b" * 64},
        "data_version": data_version,
        "members": [
            {
                "path": f"/hpc/{i}.model",
                "sha256": str(i) * 64,
                "status": "completed",
                "head": "target_head",
                "dtype": "float32",
                "seed": 2026 + i,
                "training_data_version": data_version,
            }
            for i in range(4)
        ],
    }
    plan_path = tmp_path / "plan.json"
    frozen = {
        "epoch": 5,
        "source_model_version": "m1",
        "full_fit_job": "123",
        "main_seed": 2026,
        "full_fit_members": list(range(2026, 2030)),
        "ft_sha256": evidence["ft_sha256"],
        "dataset_scope": {
            label: [r["data_id"] for _, _, r in splits[name]]
            for name, label in (
                ("train", "data_ids"),
                ("valid", "validation_ids"),
                ("test", "test_ids"),
            )
        },
    }

    def register(plan):
        plan_path.write_text(json.dumps(plan), encoding="utf-8")
        return external.register(control, ft_path=ft, split_plan_path=plan_path, evidence=evidence)

    with pytest.raises(ValueError, match="split"):
        register({**frozen, "dataset_scope": {}, "folds": [{}] * 5})
    with pytest.raises(ValueError, match="split"):
        register({**frozen, "dataset_scope": {**frozen["dataset_scope"], "test_ids": ["T0", "T1"]}})
    with pytest.raises(ValueError, match="seed"):
        register({**frozen, "main_seed": 2027})
    assert not committed and not (tmp_path / "runs").exists()
    result = register(frozen)
    assert result["test_structures"] == 1 and result["submitted"] is False
    job = committed[0]["remote_finetune_jobs"][result["job_key"]]
    assert job["report"]["main_model"]["final_model"] == "mace-seed2026"
    assert job["handoff"]["training_job_count"] == 0
    with ZipFile(Path(job["upload_archive"])) as archive:
        assert "inputs/_shared_data/test.xyz" in archive.namelist()
        assert not any("cv_" in n or n.endswith("train.xyz") for n in archive.namelist())
        script = archive.read("inputs/GPU.sh").decode()
        assert "collect_training_results.py" in script and "--array" not in script
    path.write_text(json.dumps(committed[0]), encoding="utf-8")
    assert register(frozen)["status"] == "already_registered"
    assert len(committed) == 1
