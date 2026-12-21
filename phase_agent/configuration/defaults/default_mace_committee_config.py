"""Four independent seeds with the same NaCoO2 multihead objective."""

_MEMBERS = [
    {
        "loss": "universal",
        "energy_weight": 10,
        "forces_weight": 10,
        "stress_weight": 1,
        "lr": 1e-4,
        "seed": seed,
    }
    for seed in range(2026, 2030)
]


def default_mace_committee_config(*, foundation_model=None) -> dict:
    """Return four reproducible members; member zero is always the main model."""
    return {
        "enabled": False,
        "output_directory": "outputs/mace_committee",
        "seed": 2026,
        "group_keys": ["branch_id", "framework_id"],
        "split": {"train": 0.8, "valid": 0.1, "test": 0.1},
        "labels": {
            "energy_key": "REF_energy",
            "forces_key": "REF_forces",
            "config_type": "Default",
            "include_stress": True,
            "stress_key": "REF_stress",
            "stress_unit": "kbar",
        },
        "training": {
            "foundation_model": foundation_model,
            "minimum_new_dft_records": 10,
            "multiheads_finetuning": True,
            "E0s": "foundation",
            "weight_decay": 0.0,
            "ema": True,
            "ema_decay": 0.99999,
            "amsgrad": True,
            "scaling": "rms_forces_scaling",
            "clip_grad": 1.0,
            "batch_size": 4,
            # Test_Error is generated once from the main model's held-out predictions.
            "plot": False,
            "max_num_epochs": 200,
            "patience": 20,
            "default_dtype": "float32",
            "device": "cuda",
        },
        "replay": {"ft_weight": 1.0, "pt_weight": 0.2, "seed": 20261202},
        "committee": [dict(member) for member in _MEMBERS],
        "main_model_index": 0,
        "qbc_member_count": 4,
        "activation": {
            "requires_separate_approval": True,
            "pause_on_refresh_anomaly": True,
            # Legacy-safe default.  A reviewed training action may explicitly
            # opt into automatic activation followed by a separate refresh gate.
            "post_training_transition": "manual_activation",
        },
        "validation": {
            "max_energy_mae": None,
            "max_force_rmse": None,
            "max_energy_mae_increase": None,
            "max_force_rmse_increase": None,
            "minimum_distinguishable_energy_mae_gain": 0.0,
            "max_critical_failure_fraction": None,
            "max_near_hull_ranking_reversals": None,
        },
        "refresh_validation": {
            "max_failure_fraction": None,
            "max_near_hull_ranking_reversals": None,
            "max_energy_mae_ev_per_atom": None,
        },
    }
