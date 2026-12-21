import hashlib
import json
from pathlib import Path

import pytest

from phase_agent.science.history_dft.completion import completed_batch


def synthetic_result(job):
    from phase_agent.tools.local.recover_remote_training import training_result_files

    root = Path(job["directory"]) / "results"
    root.mkdir(exist_ok=True)
    digest = hashlib.sha256()
    for name in training_result_files(job):
        value = ("synthetic:" + name).encode()
        (root / name).write_bytes(value)
        digest.update(name.encode())
        digest.update(value)
    return {"status": "validation_required", "fingerprint": digest.hexdigest(), "issues": []}


def test_only_verified_finished_batches_advance(tmp_path):
    batch = {
        "pool_version": "pool",
        "feature_version": "features",
        "offline_round": 1,
        "cumulative_ids": ["a"],
        "coverage": [],
    }
    inputs = tmp_path / "inputs"
    (inputs / "_shared_data").mkdir(parents=True)
    train = inputs / "_shared_data/train.xyz"
    train.write_bytes(b"training data")
    digest = hashlib.sha256(train.read_bytes()).hexdigest()
    report = {
        "history_dft_batch": batch,
        "dataset_scope": {"data_ids": ["history:pool:a"]},
        "main_model": {"split_sha256": {"train": digest}},
    }
    (inputs / "training_plan.json").write_text(json.dumps(report), encoding="utf8")
    job = {
        "directory": str(tmp_path),
        "report": report,
        "status": "results_received",
        "returned_results": {"status": "metadata_required", "fingerprint": "a" * 64},
    }
    state = {"remote_finetune_jobs": {"job": job}}
    assert completed_batch(state, pool_version="pool", feature_version="features") is None
    job["returned_results"] = synthetic_result(job)
    assert completed_batch(state, pool_version="pool", feature_version="features") == batch
    result_file = tmp_path / "results/models.json"
    saved = result_file.read_bytes()
    result_file.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="result_changed"):
        completed_batch(state, pool_version="pool", feature_version="features")
    result_file.write_bytes(saved)
    with pytest.raises(ValueError, match="version_changed"):
        completed_batch(state, pool_version="pool", feature_version="other")
    train.write_bytes(b"changed")
    with pytest.raises(ValueError, match="input_changed"):
        completed_batch(state, pool_version="pool", feature_version="features")


def test_history_enabled_allows_training_proposal_without_new_dft():
    from phase_agent.configuration.defaults.default_layered_search_config import (
        default_layered_search_config,
    )
    from phase_agent.policies.workflow_policy import action_errors

    config = default_layered_search_config()
    action = {"tool": "update_mlip", "parameters": {"action": "RETRAIN_MLIP"}}
    assert "finetune_min_new_dft_not_reached" in action_errors(action, {}, config)
    config["history_dft"]["enabled"] = True
    assert "finetune_min_new_dft_not_reached" not in action_errors(action, {}, config)


def test_historical_monitor_is_not_presented_as_final_independent_test():
    from phase_agent.tools.local.recover_remote_training import training_result_message

    result = {
        "status": "validation_required",
        "evaluation_role": "historical_monitoring_only",
        "issues": [],
        "test_metrics": {
            "energy_MAE_meV_per_atom": 1,
            "energy_RMSE_meV_per_atom": 2,
            "force_MAE_meV_per_A": 3,
            "force_RMSE_meV_per_A": 4,
        },
    }
    text = training_result_message(result)
    assert "历史监测集" in text and "不作为最终独立测试或相图收敛证据" in text
