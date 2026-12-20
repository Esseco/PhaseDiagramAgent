"""Synthetic archive and fake remote receipt, never a live project."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from pymatgen.io.ase import AseAtomsAdaptor

from phase_agent.science.history_dft.features import FixedFeatures
from phase_agent.science.history_dft.matching import preview_matches
from phase_agent.science.history_dft.offline import (
    add_to_training_partition,
    history_only_partition,
    offline_batch,
    training_records,
)
from phase_agent.science.history_dft.preview import run
from tests.test_history_dft_pool import pool, record


@pytest.mark.parametrize("sampled", [False, True])
def test_inventory_keeps_all_supplied_trajectory_frames(tmp_path, sampled):
    rows = []
    for i in range(24):
        group, frame = divmod(i, 8)
        row = record(str(i), 0.2 + i * 0.01, trajectory_id=f"traj-{group}", frame=frame)
        row["structure"] = AseAtomsAdaptor.get_structure(row["structure"]).as_dict()
        rows.append(row)
    data = {"records": rows}
    if sampled:
        data["staged_cohort"] = {"sampled_per_trajectory": 8}
    (tmp_path / "history.json").write_text(json.dumps(data), encoding="utf8")
    report = run(dict(enabled=True, mode="inventory", manifest="history.json",
                      system_id="Li-O", protocol_id="protocol"), tmp_path)
    assert ("sampling_notice" in report) == sampled
    assert not report["rejected"]
    assert {frozenset(ids) for ids in report["partitions"].values()} == {
        frozenset(str(i) for i in range(start, start + 8)) for start in (0, 8, 16)
    }


class Calculator:
    def __init__(self):
        self.seen = []

    def get_descriptors(self, atoms, **kwargs):
        self.seen.append(atoms.positions[1, 0])
        return np.column_stack([atoms.numbers, atoms.positions[:, 0]])


@pytest.fixture
def sample(tmp_path):
    model = tmp_path / "model"
    model.write_bytes(b"test")
    settings = dict(family="MACE-OMAT", head=None, elements=["Li", "O"])
    calc = Calculator()
    encoder = FixedFeatures(model, calculator=calc, **settings)
    rows = [record(str(i), 0.21 + i * 0.03, phase="P" if i % 2 else "Q") for i in range(16)]
    return pool(rows), encoder, calc, rows, settings


def query(row, key="A", shift=0.003, **extra):
    atoms = row["structure"].copy()
    atoms.positions[1, 0] += shift
    return (
        dict(
            id=key,
            system_id="Li-O",
            protocol_id="protocol",
            phase=row["phase"],
            structure=atoms,
            purpose="coverage",
            training_only=True,
            risk="ordinary",
            model_version="m1",
            training_version="t1",
            submitted=False,
            preselected=False,
        )
        | extra
    )


def limits(encoder):
    return dict(feature_version=encoder.version, absolute=0.02, local=0.02, relative=0.5)


def test_offline_sampling_reproducible_frozen_and_training_only(sample):
    data, encoder, calc, rows, _ = sample
    first = offline_batch(data, encoder, budget=2, targets=[{"phase": "missing", "formula": "LiO"}])
    assert {r["phase"] for r in first["selected"]} == {"P", "Q"}
    assert first["method"] == "direct" and first["uncovered_targets"]
    assert first == offline_batch(
        pool(reversed(rows)), encoder, budget=2, targets=first["uncovered_targets"]
    )
    weights = {r["id"]: 1 for r in data["train"]}
    high = next(k for k in weights if k not in first["cumulative_ids"])
    weights[high] = 1e9
    later = offline_batch(data, encoder, previous=first, budget=3, weights=weights)
    assert later["selected"][0]["id"] == high
    assert later["offline_round"] == 2 and len(set(later["cumulative_ids"])) == 5
    assert not set(calc.seen) & {
        r["structure"].positions[1, 0] for p in ("test", "valid") for r in data[p]
    }
    for key in ("feature_version", "pool_version"):
        with pytest.raises(ValueError, match="changed"):
            offline_batch(data, encoder, budget=1, previous=first | {key: "stale"})
    with pytest.raises(ValueError, match="training-only"):
        offline_batch(data, encoder, budget=1, previous=first, weights={data["test"][0]["id"]: 100})


def test_startup_ignores_legacy_offline_batch_and_does_not_read_archive(tmp_path):
    from phase_agent.science.history_dft.planning import plan_training_batch

    options = {
        "enabled": True,
        "manifest": str(tmp_path / "missing-archive.json"),
        "initial_batch": str(tmp_path / "legacy-direct.json"),
    }
    state = {"history_dft_initial_batch": {"selected": ["previously-planned"]}}
    assert plan_training_batch(options, state) == (None, None)


def test_uncalibrated_reuse_accepts_exact_training_geometry_only(sample):
    data, encoder, calc, _, _ = sample
    row = data["train"][0]
    report = preview_matches(
        data, encoder,
        [query(row, "exact", 0), query(row, "near"), query(row, "verify", 0, verification=True),
         query(data["test"][0], "holdout", 0)],
        exact_only=True,
    )
    exact, near, verify, holdout = report["results"]
    assert exact["suggestion"]["id"] == row["id"] and exact["match_type"] == "exact_geometry"
    assert not any(r["suggestion"] for r in (near, verify, holdout))
    assert not calc.seen


def test_closest_pair_wins_and_labels_never_leave_pool(sample):
    data, encoder, _, _, _ = sample
    b = data["train"][0]
    queries = [query(b, "far", 0.01), query(b, "near", 0.001)]
    saved = deepcopy(queries)
    report = preview_matches(data, encoder, queries, limits=limits(encoder))
    far, near = report["results"]
    assert near["suggestion"]["id"] == b["id"] and far["reason"] == "conflict"
    assert near["neighbors"][0]["distance"] == pytest.approx(0.001)
    assert all(r["action"] == "keep_original_dft" for r in report["results"])
    assert report["new_feedback"] == report["formal_replacements"] == 0
    assert not any(k in json.dumps(report) for k in ('"energy"', '"forces"', '"stress"'))
    assert queries == saved
    assert preview_matches(data, encoder, queries)["results"][0]["reason"] == "uncalibrated"
    with pytest.raises(ValueError, match="feature_version"):
        preview_matches(data, encoder, queries, limits=limits(encoder) | {"feature_version": "old"})


def test_exhausted_offline_pool_returns_empty_batch(sample):
    data, encoder, _, _, _ = sample
    first = offline_batch(data, encoder, budget=100)
    previous = {**first, "cumulative_ids": [r["id"] for r in data["train"]]}
    result = offline_batch(data, encoder, budget=1, previous=previous)
    assert result["selected"] == []
    assert result["remaining"] == 0


def test_training_records_are_bound_to_pool_and_train_partition(sample):
    from phase_agent.science.training.prepare_mace_finetune import accepted_rows

    data, encoder, _, _, _ = sample
    batch = offline_batch(data, encoder, budget=2)
    rows = training_records(data, batch)
    accepted, rejected = accepted_rows(rows, {"group_keys": ["source_group"]})
    assert len(accepted) == len(rows) and not rejected
    assert [r["history_record_id"] for r in rows] == batch["cumulative_ids"]
    originals = {r["id"]: r for r in data["train"]}
    for row in rows:
        original = originals[row["history_record_id"]]
        assert row["energy"] == original["energy"]
        assert row["forces"] == original["forces"]
        assert row["is_current_round"] is False
        assert row["dft_data_role"] == "historical_training"
    with pytest.raises(ValueError, match="history_pool_changed"):
        training_records(data, {**batch, "pool_version": "changed"})
    with pytest.raises(ValueError, match="history_training_ids"):
        training_records(data, {**batch, "cumulative_ids": [data["test"][0]["id"]]})


def test_history_partition_preserves_holdouts_and_rejects_overlap(sample):
    from phase_agent.science.training.prepare_mace_finetune import accepted_rows

    data, encoder, _, _, _ = sample
    batch = offline_batch(data, encoder, budget=2)
    original = ({"train": [], "valid": [], "test": []}, [])
    merged, _ = add_to_training_partition(data, batch, original, {})
    assert len(merged["train"]) == 2
    assert not merged["valid"] and not merged["test"]
    assert not original[0]["train"]
    holdout = data["test"][0]
    project, bad = accepted_rows([holdout], {"group_keys": ["source_group"]})
    assert not bad
    with pytest.raises(ValueError, match="history_holdout_overlaps_project_data"):
        add_to_training_partition(data, batch, ({"train": project, "valid": [], "test": []}, []), {})
    project, bad = accepted_rows(training_records(data, batch), {"group_keys": ["source_group"]})
    assert not bad
    with pytest.raises(ValueError, match="history_training_overlaps_project_data"):
        add_to_training_partition(data, batch, ({"train": [], "valid": project, "test": []}, []), {})
    unrelated = record("unrelated", 0.17, source_path=data["test"][0]["source_path"])
    project, bad = accepted_rows([unrelated], {"group_keys": ["source_group"]})
    assert not bad
    with pytest.raises(ValueError, match="history_holdout_source_overlaps_project_data"):
        add_to_training_partition(data, batch, ({"train": project, "valid": [], "test": []}, []), {})
    selected_row = next(row for row in data["train"] if row["id"] == batch["cumulative_ids"][0])
    same_archive = record("another-frame", 0.18, source_path=selected_row["source_path"])
    project, bad = accepted_rows([same_archive], {"group_keys": ["source_group"]})
    assert not bad
    with pytest.raises(ValueError, match="history_training_source_overlaps_project_holdout"):
        add_to_training_partition(data, batch, ({"train": [], "valid": project, "test": []}, []), {})


def test_history_only_partition_keeps_final_test_reserved(sample):
    data, encoder, _, _, _ = sample
    batch = offline_batch(data, encoder, budget=2)
    splits, bad = history_only_partition(data, batch, {})
    assert not bad and all(splits[name] for name in ("train", "valid", "test"))
    assert {row["history_record_id"] for _, _, row in splits["train"]} == set(batch["cumulative_ids"])
    monitored = {row["id"] for name in ("valid", "test") for _, _, row in splits[name]}
    assert monitored == {row["id"] for row in data["valid"]}
    assert not monitored.intersection(row["id"] for row in data["test"])


def test_history_batch_is_in_portable_training_input(sample, tmp_path, monkeypatch):
    from ase.io import read
    from phase_agent.configuration.defaults.default_mace_committee_config import default_mace_committee_config
    from phase_agent.tools.workflows.prepare_remote_finetune import prepare_remote_finetune
    from tests.test_dft_comparison_csv import add_result

    data, encoder, _, rows, _ = sample
    def approved_rows(records):
        return [{
            "history_record_id": row["id"], "pool_version": data["fingerprint"],
            "feature_version": encoder.version,
        } for row in records]

    matched = {"history_dft_replacements": approved_rows(data["train"][:2])}
    from phase_agent.science.history_dft import planning
    original = planning.plan_training_batch
    monkeypatch.setattr(planning, "plan_training_batch",
                        lambda opt, state: original(opt, state, encoder_factory=lambda **_: encoder))
    manifest = tmp_path / "history.json"
    manifest.write_text(json.dumps({"records": [
        row | {"structure": AseAtomsAdaptor.get_structure(row["structure"]).as_dict()}
        for row in rows
    ]}), encoding="utf8")
    state = deepcopy(matched)
    for i in range(10):
        add_result(state, task_id=f"P{i}", cell=5 + i / 50)
    settings = default_mace_committee_config()
    settings["training"]["multiheads_finetuning"] = False
    settings["labels"]["include_stress"] = False
    config = {"mlip_finetune": settings, "upload_batches_directory": str(tmp_path),
              "mlip": {"version": "m1", "model_path": "/remote/base.model"},
              "python_environments": {"remote_mlip": "mace"},
              "history_dft": {"enabled": True, "manifest": str(manifest),
                              "system_id": "Li-O", "protocol_id": "protocol", "budget": 2,
                              "features": {"model_path": "test", "elements": ["Li", "O"]}}}
    batch, _ = planning.plan_training_batch(config["history_dft"], state)
    action = planning.freeze_training_action({"tool": "update_mlip", "parameters": {}}, state, config)
    assert action["parameters"]["history_dft_batch"] == batch
    from phase_agent.policies.execution_policy import build_agent_proposal

    proposal_state = {**state, "confirmed_config": config}
    proposal = build_agent_proposal({"tool": "update_mlip", "parameters": {}}, proposal_state,
                                    runtime_state=proposal_state)
    assert proposal["raw_action"]["_history_dft_scope"]["status"] == "planned"
    assert proposal["action_parameters"]["history_dft_batch"] == batch
    saved_manifest = manifest.read_bytes()
    manifest.write_text('{"records": []}', encoding="utf8")
    changed = prepare_remote_finetune(state, config, training_action=action)
    assert changed["status"] == "not_configured" and "批次无法核验" in changed["reason"]
    manifest.write_bytes(saved_manifest)
    result = prepare_remote_finetune(state, config, training_action=action)
    assert result["status"] == "awaiting_remote_training", result
    job = next(iter(result["state"]["remote_finetune_jobs"].values()))
    assert job["report"]["history_dft_batch"] == batch
    frames = read(str(Path(job["directory"]) / "inputs/_shared_data/train.xyz"), index=":")
    historical = [frame for frame in frames if str(frame.info.get("data_id", "")).startswith("history:")]
    assert len(historical) == len(batch["cumulative_ids"])
    assert all(frame.info["REF_energy"] == -2.0 for frame in historical)
    assert result["state"].get("new_dft_records") == state.get("new_dft_records")

    cold = prepare_remote_finetune(matched, config | {"upload_batches_directory": str(tmp_path / "cold")},
                                   training_action=action)
    assert cold["status"] == "awaiting_remote_training", cold
    cold_job = next(iter(cold["state"]["remote_finetune_jobs"].values()))
    scope = cold_job["report"]["history_dft_scope"]
    assert scope["monitoring_only"] is True
    assert set(scope["final_test_reserved"]) == {row["id"] for row in data["test"]}
    cold_dir = Path(cold_job["directory"]) / "inputs/_shared_data"
    paths = [cold_dir / f"{split}.xyz" for split in ("train", "valid", "test")]
    frames = [frame for path in paths for frame in read(str(path), index=":")]
    identifiers = {str(frame.info.get("data_id", "")) for frame in frames}
    assert all(not value.endswith(":" + row["id"]) for value in identifiers for row in data["test"])

    sparse = deepcopy(matched)
    add_result(sparse, task_id="fresh", cell=6.7)
    mixed = prepare_remote_finetune(
        sparse, config | {"upload_batches_directory": str(tmp_path / "mixed")},
        training_action=action,
    )
    assert mixed["status"] == "awaiting_remote_training", mixed
    mixed_job = next(iter(mixed["state"]["remote_finetune_jobs"].values()))
    assert mixed_job["report"]["history_dft_scope"]["monitoring_only"] is True
    mixed_train = read(str(Path(mixed_job["directory"]) / "inputs/_shared_data/train.xyz"), index=":")
    assert len(mixed_train) == len(batch["cumulative_ids"]) + 1

    auto_options = config["history_dft"] | {"budget": 2, "features": {"model_path": "test", "elements": ["Li", "O"]}}
    auto_config = config | {"history_dft": auto_options, "upload_batches_directory": str(tmp_path / "automatic")}
    from phase_agent.tools.workflows.initial_tool_proposal import _deterministic_cold_start_action
    startup_config = auto_config | {"history_dft": auto_options | {"startup_mode": "history"},
                                    "upload_batches_directory": str(tmp_path / "startup")}
    from tests.test_history_dft_startup_mode import recovered_first_search

    returned = recovered_first_search()
    assert _deterministic_cold_start_action(returned, startup_config, ["update_mlip"]) is None
    startup = _deterministic_cold_start_action(returned | matched, startup_config, ["update_mlip"])
    assert startup["decision_source"] == "deterministic_history_start_policy"
    frozen_startup = planning.freeze_training_action(startup, matched, startup_config)
    assert frozen_startup["parameters"]["history_dft_batch"]["method"] == "post_mc_reuse"
    started = prepare_remote_finetune(matched, startup_config, training_action=frozen_startup)
    assert started["status"] == "awaiting_remote_training"
    auto_action = planning.freeze_training_action({"tool": "update_mlip", "parameters": {}}, matched, auto_config)
    automatic = prepare_remote_finetune(matched, auto_config, training_action=auto_action)
    assert automatic["status"] == "awaiting_remote_training", automatic
    job = next(iter(automatic["state"]["remote_finetune_jobs"].values()))
    assert job["report"]["history_dft_batch"]["method"] == "post_mc_reuse"
    job["status"] = "results_received"
    from tests.test_history_dft_completion import synthetic_result

    job["returned_results"] = synthetic_result(job)
    exhausted = planning.freeze_training_action({"tool": "update_mlip", "parameters": {}}, automatic["state"], auto_config)
    blocked = prepare_remote_finetune(automatic["state"], auto_config, training_action=exhausted)
    assert blocked["status"] == "insufficient_new_data"
    automatic["state"]["history_dft_replacements"] = approved_rows(data["train"][:3])
    second, _ = original(auto_options, automatic["state"], encoder_factory=lambda **_: encoder)
    assert second["method"] == "post_mc_reuse"
    assert [row["id"] for row in second["selected"]] == [data["train"][2]["id"]]
    assert second["cumulative_ids"][:2] == job["report"]["history_dft_batch"]["cumulative_ids"]
    next_action = planning.freeze_training_action({"tool": "update_mlip", "parameters": {}}, automatic["state"], auto_config)
    next_job = prepare_remote_finetune(automatic["state"], auto_config, training_action=next_action)
    assert next_job["status"] == "awaiting_remote_training", next_job
    jobs = list(next_job["state"]["remote_finetune_jobs"].values())
    assert len(jobs) == 2
    assert jobs[-1]["report"]["history_dft_batch"] == second

    from phase_agent.configuration.defaults.default_layered_search_config import default_layered_search_config
    from phase_agent.tools.workflows.create_workflow_handlers import _update_mlip

    complete_config = default_layered_search_config()
    complete_config.update(config, history_dft=auto_options,
                           upload_batches_directory=str(tmp_path / "action"))
    complete_config["mlip_finetune"]["enabled"] = True
    frozen = planning.freeze_training_action({"tool": "update_mlip", "parameters": {"action": "RETRAIN_MLIP"}}, matched, complete_config)
    action_result = _update_mlip(action=frozen,
                                 context={"event_state": matched, "effective_config": complete_config})
    assert action_result["status"] == "awaiting_remote_training", action_result

    # A pool becoming available after approval must not expand the approved dataset.
    late_manifest = tmp_path / "late.json"
    late_options = auto_options | {"manifest": str(late_manifest)}
    late_config = config | {"history_dft": late_options, "workflow": {"finetune_min_new_dft": 1},
                            "upload_batches_directory": str(tmp_path / "late")}
    new_only = {key: value for key, value in state.items() if key != "history_dft_replacements"}
    late_action = planning.freeze_training_action({"tool": "update_mlip", "parameters": {}}, new_only, late_config)
    assert late_action["_history_dft_scope"]["status"] == "empty"
    late_manifest.write_bytes(saved_manifest)
    from phase_agent.policies import workflow_policy
    monkeypatch.setattr(workflow_policy, "new_dft_ids", lambda *_: {"one"})
    late = prepare_remote_finetune(new_only, late_config, training_action=late_action)
    assert late["status"] == "awaiting_remote_training", late
    late_job = next(iter(late["state"]["remote_finetune_jobs"].values()))
    assert "history_dft_batch" not in late_job["report"]


def test_training_uses_only_approved_matches_and_reuses_pending_batch(sample, tmp_path):
    from phase_agent.science.history_dft.planning import plan_training_batch

    data, encoder, calc, rows, _ = sample
    manifest = tmp_path / "history.json"
    manifest.write_text(json.dumps({"records": [
        row | {"structure": AseAtomsAdaptor.get_structure(row["structure"]).as_dict()}
        for row in rows
    ]}), encoding="utf8")
    options = {"enabled": True, "manifest": str(manifest), "system_id": "Li-O",
               "protocol_id": "protocol", "budget": 2,
               "features": {"model_path": "model", "elements": ["Li", "O"]}}
    assert plan_training_batch(options, {}, encoder_factory=lambda **_: encoder) == (None, None)
    priority = data["train"][-1]["id"]
    first, _ = plan_training_batch(
        options, {"history_dft_replacements": [{
            "pool_version": data["fingerprint"], "feature_version": encoder.version,
            "history_record_id": priority,
        }]},
        encoder_factory=lambda **_: encoder)
    assert first["cumulative_ids"] == [priority] and not calc.seen
    job = {"status": "inputs_prepared", "report": {"history_dft_batch": first}}
    repeat, _ = plan_training_batch(options, {"remote_finetune_jobs": {"j": job}},
                                    encoder_factory=lambda **_: encoder)
    assert repeat == first
    assert first["method"] == "post_mc_reuse"
    job["report"]["history_dft_batch"] = {**first, "feature_version": "changed"}
    with pytest.raises(ValueError, match="version_changed"):
        plan_training_batch(options, {"remote_finetune_jobs": {"j": job}},
                            encoder_factory=lambda **_: encoder)


def test_online_proposal_requires_explicit_training_purpose_and_calibration(sample, tmp_path, monkeypatch):
    from ase.io import write
    from phase_agent.science.history_dft.online import replacement_preview

    data, encoder, calc, rows, _ = sample
    b = data["train"][0]
    manifest = tmp_path / "history.json"
    manifest.write_text(json.dumps({"records": [
        row | {"structure": AseAtomsAdaptor.get_structure(row["structure"]).as_dict()}
        for row in rows]}), encoding="utf8")
    atoms = b["structure"].copy()
    atoms.positions[1, 0] += 0.001
    path = tmp_path / "candidate.vasp"
    write(path, atoms, format="vasp")
    import hashlib
    candidate = {"candidate_id": "A", "phase": b["phase"], "structure_path": str(path),
                 "structure_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                 "x_Na_per_O2": 0.5}
    state = {"active_model_version": "m1", "qbc_candidates": [candidate], "tasks": [],
             "phase_diagrams": {"mlip": {"status": "completed", "model_version": "m1",
                                         "entries": [{"is_stable": True}]}}}
    from phase_agent.analysis.phase import phase_dft_candidates
    monkeypatch.setattr(phase_dft_candidates, "bind_ground_state_frames", lambda *args: [])
    purpose = {"candidate_id": "A", "purpose": "coverage", "training_only": True, "risk": "ordinary"}
    action = {"parameters": {"decisions": [{"candidate_id": "A", "action": "DFT_SINGLE_POINT"}]},
              "scientific_decision": {"selection_purposes": [purpose]}}
    config = {"history_dft": {"enabled": True, "manifest": str(manifest), "system_id": "Li-O",
                              "protocol_id": "protocol", "features": {}, "limits": limits(encoder) | {"phase": b["phase"], "formula": "LiO"}}}
    plan = replacement_preview(action, state, config, encoder_factory=lambda **_: encoder)
    assert plan["matches"][0]["history_record_id"] == b["id"]
    assert replacement_preview(action, state, {"history_dft": config["history_dft"] | {"limits": None}},
                               encoder_factory=lambda **_: encoder) is None
    unscoped = config["history_dft"] | {"limits": limits(encoder)}
    assert replacement_preview(action, state, {"history_dft": unscoped},
                               encoder_factory=lambda **_: encoder) is None
    purpose["training_only"] = False
    assert replacement_preview(action, state, config, encoder_factory=lambda **_: encoder) is None
    purpose["training_only"] = True
    write(path, b["structure"], format="vasp")
    candidate["structure_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    calc.seen.clear()
    exact = replacement_preview(
        action, state, {"history_dft": config["history_dft"] | {"limits": None}},
        encoder_factory=lambda **_: encoder,
    )
    assert exact["matches"][0]["history_record_id"] == b["id"]
    assert exact["matches"][0]["match_type"] == "exact_geometry"
    assert not calc.seen
    candidate["is_ground_state"] = True
    assert replacement_preview(action, state, config, encoder_factory=lambda **_: encoder) is None
    candidate.pop("is_ground_state")
    candidate["qbc"] = {"energy_per_atom_std": 0.5}
    exact_with_qbc = replacement_preview(action, state, config, encoder_factory=lambda **_: encoder)
    assert exact_with_qbc["matches"][0]["match_type"] == "exact_geometry"
    atoms.positions[1, 0] += 0.002
    write(path, atoms, format="vasp")
    candidate["structure_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    near_with_qbc = replacement_preview(action, state, config, encoder_factory=lambda **_: encoder)
    assert near_with_qbc["matches"][0]["match_type"] == "calibrated_neighbor"
    high_qbc = config | {"qbc": {"extreme_uncertainty": {"energy_per_atom_std": 0.2}}}
    assert replacement_preview(action, state, high_qbc, encoder_factory=lambda **_: encoder) is None
    candidate.pop("qbc")
    monkeypatch.setattr(phase_dft_candidates, "bind_ground_state_frames", lambda *args: [
        {"candidate_id": "A", "ground_state_record_ids": ["gs"]}])
    assert replacement_preview(action, state, config, encoder_factory=lambda **_: encoder) is None


def test_history_replacements_adjust_approved_preview(monkeypatch):
    from phase_agent.tools.workflows.attach_dft_preview import attach_dft_preview
    from phase_agent.tools.workflows.preview_dft_inputs import stale_dft_preview
    from phase_agent.science.history_dft import online
    from phase_agent.tools.workflows import attach_dft_preview as attach_module
    from phase_agent.tools.workflows import dft_selection_plot

    preview = {"schema_version": 2, "task_count": 1, "total_input_task_count": 1,
               "candidate_ids": ["A"], "candidate_costs": {"A": 10}, "relative_cost": 10,
               "selected_structures": [{"candidate_id": "A"}], "single_point_count": 1,
               "relax_count": 0, "workload": [{"stage": "dft_single_point", "tasks": 1, "initial_cost": 10}]}
    def checked_preview(action, *_args):
        assert action["parameters"]["history_replacements"]["matches"]
        return (preview | {"task_count": 0, "total_input_task_count": 0, "candidate_ids": [],
                           "candidate_costs": {}, "relative_cost": 0, "selected_structures": [],
                           "single_point_count": 0, "workload": []}), None
    monkeypatch.setattr(attach_module, "preview_dft_inputs", checked_preview)
    monkeypatch.setattr(dft_selection_plot, "require_dft_selection_plot", lambda *args: None)
    match = {"matches": [{"candidate_id": "A", "history_record_id": "B"}], "binding_sha256": "a" * 64}
    monkeypatch.setattr(online, "replacement_preview", lambda *args: match)
    action = {"tool": "select_dft_candidates", "parameters": {
        "decisions": [{"candidate_id": "A", "action": "DFT_SINGLE_POINT"}],
        "history_replacements": {"forged": True}}}
    revised, error = attach_dft_preview(action, {}, {})
    assert error is None and revised["budget"] == 0
    assert revised["parameters"]["history_replacements"] == match
    assert revised["parameters"]["dft_input_preview"]["task_count"] == 0
    assert not stale_dft_preview({"recommended_action": "select_dft_candidates",
                                  "action_parameters": revised["parameters"]})


def test_online_replacement_rechecks_and_hands_original_b_to_training(sample, tmp_path, monkeypatch):
    from ase.io import write
    from phase_agent.science.history_dft import online
    from phase_agent.science.history_dft.planning import plan_training_batch
    from phase_agent.tools.workflows import attach_dft_preview as attach, create_dft_selection_handler as handler_module
    from phase_agent.tools.workflows import dft_selection_plot, dft_selection_artifacts, post_mc_dft_policy

    data, encoder, _, rows, _ = sample
    b = data["train"][0]
    manifest = tmp_path / "history.json"
    manifest.write_text(json.dumps({"records": [r | {"structure": AseAtomsAdaptor.get_structure(r["structure"]).as_dict()}
                                                  for r in rows]}), encoding="utf8")
    atoms = b["structure"].copy()
    atoms.positions[1, 0] += 0.001
    path = tmp_path / "candidate.vasp"
    write(path, atoms, format="vasp")
    import hashlib
    candidate = {"candidate_id": "A", "structure_id": "A", "phase": b["phase"],
                 "structure_path": str(path), "structure_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                 "x_Na_per_O2": 0.5}
    decision = {"candidate_id": "A", "action": "DFT_SINGLE_POINT", "task_key": "dft-A",
                "config_version": "c1", "relative_cost": 5}
    action = {"tool": "select_dft_candidates", "task_key": "select-1", "parameters": {"decisions": [decision]},
              "scientific_decision": {"selection_purposes": [{"candidate_id": "A", "purpose": "coverage",
                                                              "training_only": True, "risk": "ordinary"}]}}
    state = {"active_model_version": "m1", "confirmed_config_version": "c1", "qbc_candidates": [candidate],
             "phase_diagrams": {"mlip": {"status": "completed", "model_version": "m1",
                                         "entries": [{"is_stable": True}]}}}
    from phase_agent.analysis.phase import phase_dft_candidates
    monkeypatch.setattr(phase_dft_candidates, "bind_ground_state_frames", lambda *args: [])
    options = {"enabled": True, "manifest": str(manifest), "system_id": "Li-O", "protocol_id": "protocol",
               "features": {"model_path": "fake", "elements": ["Li", "O"]},
               "limits": limits(encoder) | {"phase": b["phase"], "formula": "LiO"}, "budget": 2}
    config = {"history_dft": options, "qbc": {}, "dft": {}, "budgets": {}}
    preview = {"schema_version": 2, "task_count": 1, "total_input_task_count": 1,
               "candidate_ids": ["A"], "candidate_costs": {"A": 5}, "relative_cost": 5,
               "selected_structures": [{"candidate_id": "A"}], "single_point_count": 1, "relax_count": 0,
               "workload": [{"stage": "dft_single_point", "tasks": 1, "initial_cost": 5}]}
    monkeypatch.setattr(online, "FixedFeatures", lambda **_: encoder)
    def checked_preview(action, *_args):
        assert action["parameters"]["history_replacements"]["matches"]
        return (preview | {"task_count": 0, "total_input_task_count": 0, "candidate_ids": [],
                           "candidate_costs": {}, "relative_cost": 0, "selected_structures": [],
                           "single_point_count": 0, "workload": []}), None
    monkeypatch.setattr(attach, "preview_dft_inputs", checked_preview)
    monkeypatch.setattr(dft_selection_plot, "require_dft_selection_plot", lambda *args: None)
    monkeypatch.setattr(post_mc_dft_policy, "require_sampled_frames", lambda *args: None)
    monkeypatch.setattr(handler_module, "build_qbc_candidate_metrics", lambda *args, **kwargs: {"metrics": []})
    monkeypatch.setattr(handler_module, "validate_dft_agent_decisions", lambda proposal, *args, **kwargs: {
        "valid": True, "rejected": [], "accepted": [deepcopy(decision)] if proposal["decisions"] else [], "global_action": "CONTINUE_DATA_COLLECTION"})
    monkeypatch.setattr(handler_module, "_remaining_dft_budget", lambda *args: 100)
    monkeypatch.setattr(dft_selection_artifacts, "preparation_artifacts", lambda *args, **kwargs: {})
    approved, error = attach.attach_dft_preview(action, state, config)
    assert error is None and approved["budget"] == 0
    handler = handler_module.create_dft_selection_handler(candidates_provider=lambda *args: [candidate])
    context = {"event_state": state, "config_version": "c1", "approval_record_id": "approval",
               "effective_config": config}
    result = handler(action=approved, context=context)
    assert result["status"] == "completed" and result["tasks"] == []
    assert result["state"]["history_dft_replacements"][0]["history_record_id"] == b["id"]
    batch, pool = plan_training_batch(options, result["state"], encoder_factory=lambda **_: encoder)
    assert batch["selected"][0]["id"] == b["id"]
    training = training_records(pool, batch)
    assert training[0]["energy"] == b["energy"] and training[0]["forces"] == b["forces"]
    path.write_text("changed", encoding="utf8")
    rejected = handler(action=approved, context=context)
    assert rejected["status"] == "rejected" and not rejected["state"].get("history_dft_replacements")


@pytest.mark.parametrize(
    "flags",
    [
        {"purpose": "bias_check"},
        {"purpose": "hull_verification"},
        {"training_only": False},
        {"preselected": True},
        {"submitted": True},
        {"verification": True},
        {"endpoint": True},
        {"competing_phase": True},
        {"is_ground_state": True},
        {"phase": "unknown"},
        {"protocol_id": "mismatch"},
        {"system_id": "other"},
        {"phase": "Z"},
        {"training_version": None},
    ],
)
def test_protected_and_incompatible_queries_do_not_extract_features(sample, flags):
    data, encoder, calc, _, _ = sample
    q = query(data["train"][0], **flags)
    row = preview_matches(data, encoder, [q], limits=limits(encoder))["results"][0]
    assert row["suggestion"] is None and row["reason"] and not calc.seen


def test_distances_holdout_and_risk(sample):
    data, encoder, _, _, _ = sample
    b = data["train"][0]

    def match(q, options=None, **kw):
        return preview_matches(data, encoder, [q], limits=limits(encoder) | (options or {}), **kw)[
            "results"
        ][0]

    assert match(query(b, shift=0))["reason"].startswith("exact_geometry")
    assert match(query(data["valid"][0], shift=0))["reason"] == "held_out_or_already_trained"
    assert match(query(b), {"local": 1e-6})["reason"] == "local_mismatch"
    assert match(query(b), {"absolute": 1e-6})["reason"] == "absolute_distance"
    assert (
        match(query(b), {"relative": 1e-6}, trained_ids=[data["train"][-1]["id"]])["reason"]
        == "insufficient_relative_match"
    )
    assert match(query(b, risk="qbc"))["reason"] == "risk_not_reproduced"
    evidence = {
        b["id"]: dict(confirmed=True, risk="qbc", model_version="m1", geometry_id=b["geometry_id"])
    }
    assert match(query(b, risk="qbc"), risk_evidence=evidence)["suggestion"]
    with pytest.raises(ValueError, match="holdout"):
        match(query(b), training_structures=[data["test"][0]["structure"]])


def test_manifest_and_fake_remote_receipt_are_read_only(sample, tmp_path):
    data, encoder, calc, rows, features = sample
    assert run({"enabled": False}, tmp_path) == {"mode": "disabled"}
    b = data["train"][0]

    def structure(atoms):
        return AseAtomsAdaptor.get_structure(atoms).as_dict()

    manifest = {"records": [r | {"structure": structure(r["structure"])} for r in rows]}
    (tmp_path / "data.json").write_text(json.dumps(manifest))
    q = query(b)
    selected = dict(
        candidate_id="A", frame_source="mc_pool", structure=structure(q.pop("structure"))
    )
    saved = dict(
        model_version="m1",
        selected=[selected, selected | {"candidate_id": "B", "frame_source": "ground_state"}],
    )
    (tmp_path / "selection.json").write_text(json.dumps(saved))
    config = dict(
        enabled=True,
        manifest="data.json",
        system_id="Li-O",
        protocol_id="protocol",
        mode="online",
        features=features | {"model_path": "model"},
        trained_ids=[],
        training_structures=[],
        selection="selection.json",
        annotations={"A": q, "B": q},
        limits=limits(encoder),
    )
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    result = run(config, tmp_path, calculator=calc)
    assert result["results"][0]["suggestion"]["id"] == b["id"]
    assert result["results"][1]["suggestion"] is None
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before
    assert run(config | {"mode": "inventory"}, tmp_path)["partitions"] == result["partitions"]
    json.dumps(result, allow_nan=False)

    batch = offline_batch(data, encoder, budget=2)
    (tmp_path / "batch.json").write_text(json.dumps(batch), encoding="utf8")
    exported = run(config | {"mode": "training_records", "previous": "batch.json"}, tmp_path)
    assert [r["history_record_id"] for r in exported["records"]] == batch["cumulative_ids"]
    json.dumps(exported, allow_nan=False)


def test_existing_holdout_membership_cannot_silently_change(sample):
    data, _, _, rows, _ = sample
    chosen = data["train"][0]["id"]
    changed = pool([r | {"split": "test"} if r["id"] == chosen else r for r in rows])
    assert "declared split" in changed["blocked_reason"]
    assert not changed["train"]


def test_conflict_tries_next_neighbor_and_excludes_same_source(sample):
    data, encoder, _, _, _ = sample
    b = data["train"][0]
    queries = [
        query(b, "second", 0.002),
        query(b, "first", 0.001),
        query(b, "held", source_group=data["test"][0]["original_source_group"]),
    ]
    report = preview_matches(
        data, encoder, queries, limits=limits(encoder) | {"absolute": 10, "local": 10}
    )
    second, first, held = report["results"]
    assert first["suggestion"]["id"] == b["id"]
    assert second["suggestion"]["id"] != b["id"]
    assert second["neighbors"][0]["reason"] == "conflict"
    assert held["suggestion"] is None


def test_native_proposal_locks_mixed_purpose_and_missing_geometry(tmp_path):
    from phase_agent.science.history_dft.matching import protection_reason
    from phase_agent.science.history_dft.preview import selection_queries

    decisions = [
        dict(candidate_id=k, action="DFT_SINGLE_POINT", phase="P", structure_path="missing.vasp")
        for k in ("mixed", "missing", "gs", "verification")
    ]
    decisions[2]["Ehull"] = 0.0
    saved = dict(
        status="awaiting_approval",
        model_version="v",
        decisions=decisions,
        selection_purposes=[
            dict(candidate_id=k, purpose=p)
            for k, p in [
                ("mixed", "coverage"),
                ("mixed", "bias_check"),
                ("gs", "coverage"),
                ("verification", "hull_verification"),
                ("missing", "model_improvement"),
            ]
        ],
    )
    annotations = {
        r["candidate_id"]: dict(
            training_only=True,
            risk="ordinary",
            training_version="v1",
            submitted=False,
            preselected=False,
        )
        for r in decisions
    }
    result = selection_queries(saved, annotations, tmp_path)
    assert [protection_reason(q) for q in result] == [
        "verification_or_unknown_purpose",
        "geometry_unavailable",
        "protected_scientific_target",
        "verification_or_unknown_purpose",
    ]
    saved["status"] = "prepared"
    assert all(
        protection_reason(q) == "locked_or_submission_unknown"
        for q in selection_queries(saved, annotations, tmp_path)
    )


def test_hidden_site_anomaly_rejected_despite_equal_global_descriptor(sample):
    data, encoder, _, _, _ = sample
    b = data["train"][0]
    from ase import Atoms

    from phase_agent.science.training.prepare_pt_replay import split_geometry_id

    atoms = Atoms(
        "Li2O2", cell=[6] * 3, pbc=True, positions=[[1, 0, 0], [3, 0, 0], [1, 1, 0], [3, 1, 0]]
    )
    row = b | {"structure": atoms, "geometry_id": split_geometry_id(atoms)}
    q = query(row, shift=0.25)
    q["structure"].positions[0, 0] -= 0.25
    result = preview_matches(data | {"train": [row]}, encoder, [q], limits=limits(encoder))[
        "results"
    ][0]
    assert result["neighbors"][0]["distance"] == pytest.approx(0)
    assert result["reason"] == "local_mismatch"


def test_cli_offline_replays_cached_descriptors_across_batches(
    sample, tmp_path, capsys, monkeypatch
):
    from phase_agent.science.history_dft.preview import main

    data, _, calc, rows, settings = sample
    config = dict(
        enabled=True,
        mode="offline",
        manifest="history.json",
        budget=2,
        system_id="Li-O",
        protocol_id="protocol",
        features=settings | {"model_path": "model", "cache_dir": "cache"},
    )
    raw = [r | {"structure": AseAtomsAdaptor.get_structure(r["structure"]).as_dict()} for r in rows]
    (tmp_path / "history.json").write_text(json.dumps({"records": raw}))
    expected = run(config, tmp_path, calculator=calc)
    assert len(list((tmp_path / "cache").rglob("*.npz"))) == len(data["train"])
    path = tmp_path / "request.json"
    path.write_text(json.dumps(config))
    monkeypatch.setattr("sys.argv", ["preview", str(path)])
    main()
    first = json.loads(capsys.readouterr().out)
    assert expected == first
    (tmp_path / "previous.json").write_text(json.dumps(first))
    path.write_text(json.dumps(config | {"previous": "previous.json"}))
    main()
    second = json.loads(capsys.readouterr().out)
    assert second["offline_round"] == 2 and len(second["cumulative_ids"]) == 4
    assert second["partitions"] == first["partitions"]
    assert not (tmp_path / "state.json").exists()


def test_remote_poscar_binding_and_preselection(tmp_path, sample):
    from ase.io import write

    from phase_agent.science.history_dft.preview import selection_queries
    from phase_agent.science.training.prepare_pt_replay import sha256

    data, encoder, _, _, _ = sample
    b = data["train"][0]
    q = query(b)
    path = tmp_path / "POSCAR"
    write(path, q.pop("structure"), format="vasp")
    row = dict(
        candidate_id="A",
        frame_source="mc_trajectory",
        structure_path=path.name,
        structure_sha256=sha256(path),
    )
    saved = {"model_version": "m1", "selected": [row]}

    def match(receipt):
        queries = selection_queries(receipt, {"A": q}, tmp_path)
        return preview_matches(data, encoder, queries, limits=limits(encoder))["results"][0]

    assert match(saved)["suggestion"]["id"] == b["id"]
    assert not match(saved | {"preselected_dft_sha256": [sha256(path)]})["suggestion"]
    path.write_bytes(path.read_bytes() + b"\n")
    changed = match(saved)
    assert changed["detail"] == "structure_checksum_mismatch"
    assert changed["suggestion"] is None and changed["action"] == "keep_original_dft"
