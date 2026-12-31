"""Default user-editable layered-oxide platform configuration."""

from phase_agent.science.mc.continuation_policy import shared_hb_policy
from phase_agent.configuration.defaults.default_budget_rules import default_budget_rules
from phase_agent.configuration.defaults.layered_oxide_system_config import (
    layered_oxide_system_config,
)
from phase_agent.configuration.defaults.default_dft_decision_config import (
    default_dft_decision_config,
)
from phase_agent.science.bohb.default_bohb_config import default_bohb_config
from phase_agent.agents.strategic.strategy.default_round_strategy_config import (
    default_round_strategy_config,
)
from phase_agent.configuration.defaults.default_mace_committee_config import (
    default_mace_committee_config,
)
from phase_agent.configuration.defaults.default_supercomputer_config import (
    default_supercomputer_config,
)


def default_layered_search_config(*, boundary=None, phase_references=None) -> dict:
    return {
        "history_dft": {
            "enabled": False, "startup_mode": "standard", "manifest": "", "system_id": "", "protocol_id": "",
            "budget": 100, "seed": 2026, "initial_batch": "",
            "limits": None,
            "features": {"model_path": "", "family": "MACE-OMAT", "head": None,
                         "elements": [], "num_layers": -1, "device": "cpu", "cache_dir": ""},
        },
        "python_environments": {
            "local_python": "py1",
            "local_mlip": "py-mace",
            "remote_python": None,
            "remote_mlip": None,
        },
        "system": layered_oxide_system_config(boundary=boundary, phase_references=phase_references),
        "frozen_parameters": [
            "system.constraints",
            "system.branch_schema",
            "budgets.total_relative_cost",
            "dft.parameters",
            "convergence.final_energy_mae_tolerance",
            "convergence.hull_change_tolerance",
        ],
        "branch_partition_suggestions": {"group_by": ["P", "H", "x"], "status": "suggestion"},
        "generation_actions": {
            "enabled": [
                "coverage",
                "composition",
                "competing_phase",
                "tm_ordering",
                "periodic_extension",
            ],
            "quotas": {},
        },
        "calculation": {
            "enabled_stages": [
                "simple_check",
                "relax_and_feature",
                "deep_search",
                "dft_single_point",
                "dft_relax",
            ],
            "mc_allocator": "agent_tools",
            "bohb_optional": True,
            "mlip_version": "mace-mh-1",
        },
        "budgets": default_budget_rules(),
        "mlip": {
            "framework": "mace",
            "model_name": "mace-mh1",
            "local_repo_path": None,
            "name": "mace-mh-1",
            "mace_head": "omat_pbe",
            "model_path": "/data/home/lichaoyue/Py-lzy/MLIP_Model/mace-mh-1.model",
            "model_sha256": None,
            "model_paths": [],
            "device": "cuda",
            "main_model_index": 0,
            "relax_parameters": {
                "fmax": 0.05,
                "relax_steps": 500,
                "optimizer": "LBFGS",
                "relax_cell": True,
                "mace_default_dtype": "float64",
            },
            "mc_parameters": {"save_relax_traj": False},
            "collapse_monitor": {
                "backend": "mace_element_mean_l1_l2",
                "feature_difference_threshold": 1000.0,
            },
        },
        "mlip_finetune": default_mace_committee_config(),
        "direct": {"feature_model_path": None, "feature_model_sha256": None},
        "initial_mlip_health_check": {
            "required_phase_roles": ["endpoint", "intermediate"],
            "max_failure_fraction": 0.5,
            "max_energy_error_ev_per_atom": None,
            "required_before_large_scale_search": True,
        },
        "dft": {
            "backend": "atomate",
            "parameter_source": "atomate_defaults",
            "parameters": {},
            "independent_audit_fraction": 0.05,
            "selection": {
                "near_hull_ev_per_atom": 0.10,
                "single_point_first": True,
                "max_relax_fraction": 0.10,
                "max_tasks_per_round": 100,
                "single_point_max_per_round": 100,
                "single_point_cost_per_round": None,
                "agent_threshold_adjustment": {"minimum": 0.05, "maximum": 0.20},
            },
        },
        "mc_policy": {
            **shared_hb_policy(),
            "max_duplicate_trials": 100,
            "initial_ehull_bands": [
                {"max_ehull_ev_per_atom": 0.010, "max_mc_steps": 100, "patience_steps": None},
                {"max_ehull_ev_per_atom": 0.020, "max_mc_steps": 80, "patience_steps": None},
                {"max_ehull_ev_per_atom": 0.040, "max_mc_steps": 60, "patience_steps": None},
            ],
            "exploration_max_mc_steps": 40,
            "exploration_patience_steps": None,
            "second_segment_enabled": True,
            "tiers": [
                {
                    "name": "initial",
                    "max_mc_steps": 100,
                    "patience_steps": None,
                    "min_improvement": 0.001,
                },
                {
                    "name": "first_addition",
                    "max_mc_steps": 200,
                    "patience_steps": None,
                    "min_improvement": 0.001,
                },
                {
                    "name": "second_addition",
                    "max_mc_steps": 200,
                    "patience_steps": None,
                    "min_improvement": 0.001,
                },
            ],
            "max_segments_per_branch": 3,
            "minimum_continuation_tasks": 10,
            "max_cumulative_cost_per_branch": None,
            "random_exploration_fraction": 0.10,
            "high_ehull_defer_threshold": 0.040,
            "near_hull_retry_threshold": 0.10,
            "agent_adjustable": {
                "random_exploration_fraction": [0.10, 0.30],
                "dft_near_hull_ev_per_atom": [0.05, 0.20],
            },
        },
        "convergence": {
            "hull_change_tolerance": 0.001,
            "stable_model_update_epochs": 1,
            "stable_feedback_cycles": 1,
            "minimum_ground_state_dft_fraction": 1.0,
            "final_energy_mae_tolerance": 0.005,
            "final_energy_rmse_tolerance": None,
            "final_force_mae_tolerance": None,
            "final_force_rmse_tolerance": 0.10,
            "ground_state_energy_mae_tolerance": 0.003,
            "ground_state_force_rmse_tolerance": 0.05,
            "phase_competition_gap_ev_per_atom": 0.003,
            "minimum_recent_dft_checks": 1,
            "coverage_is_hard_condition": False,
            "gs_only_convergence_mode": False,
        },
        "shared_dft": {"enabled": False, "source_projects": []},
        "mp_competing_phases": {
            "enabled": True,
            "max_arity": 2,
            "e_above_hull_max": 0.0,
            "shared_repo_path": None,
            "reference_manifest": None,
            "protocol_id": None,
            "dft_parameters": None,
        },
        "energy_conventions": {
            "oxygen_reference_unit": "eV/O2",
            "model_error_unit": "eV/atom",
            "voltage_references": {
                "Na": {
                    "value": -1.288,
                    "unit": "eV/atom",
                    "source": "program_default:Na=-1.288 eV/atom",
                }
            },
        },
        "reliability": {"require_dft_validation": True, "model_update_requires_validation": True},
        "agent": {
            "enabled": True,
            "rule_fallback": True,
            "allowed_tools": [
                "generate_branches",
                "select_candidates",
                "prepare_dedup_batch",
                "prepare_local_batch_files",
                "run_calculation_stage",
                "allocate_mc_bohb",
                "select_dft_candidates",
                "update_mlip",
                "reevaluate_candidates",
                "check_convergence",
                "pause_search",
                "restart_failed_task",
                "adjust_strategy",
            ],
        },
        "dedup": {
            "budget_limit": 10.0,
            "resource_limit": {"max_tasks": 100, "max_concurrency": 4},
            "debug_requires_approval": True,
        },
        "workflow": {
            "auto_approved_operations": [],
            "auto_retry_limit": 1,
            "human_review_relative_cost": None,
            "branch_batch_size": 900,
            "finetune_min_new_dft": 50,
            "finetune_max_new_dft": None,
        },
        "run": {"total_quota": 900, "batch_size": 288, "initial_states_per_branch": 4, "seed": 42},
        "qbc": default_dft_decision_config(),
        "bohb": default_bohb_config(),
        "round_strategy": default_round_strategy_config(),
        "supercomputer": default_supercomputer_config(),
    }
