"""Isolate generated output paths; shared immutable scientific inputs stay unchanged."""

from copy import deepcopy
from phase_agent.configuration.session.resolve_workspace_paths import (
    default_workspace_storage,
    resolve_workspace_paths,
)


def isolate_runtime_outputs(runtime_config, run_directory):
    storage = default_workspace_storage(run_directory)
    storage["paths"].update(state="state.json", ledger="phase_data.json")
    paths = resolve_workspace_paths({"storage": storage}, base_directory=run_directory)
    config = deepcopy(runtime_config)
    mapping = {
        "state_path": "state",
        "ledger_path": "ledger",
        "structure_directory": "structures",
        "phase_diagram_directory": "phase_diagrams",
        "work_directory": "work",
        "branch_energy_pool_ledger_path": "branch_energy_pool_ledger",
        "approval_directory": "approvals",
        "local_action_directory": "approved_batches",
        "upload_batches_directory": "upload_batches",
        "new_runs_directory": "new_runs",
    }
    config.update({key: str(paths[value]) for key, value in mapping.items()})
    config.setdefault("qbc", {})["output_path"] = str(paths["qbc_results"])
    if (config.get("manual_upload") or {}).get("batches_directory"):
        config["manual_upload"]["batches_directory"] = str(paths["upload_batches"])
    return config, paths


def validate_run_paths(settings, root):
    """Bind generated data to this run without editing its frozen source configuration."""
    storage = settings.get("runtime_storage_override")
    paths = resolve_workspace_paths({"storage": storage}, base_directory=root)
    if paths["workspace_root"] != root:
        raise ValueError("isolated_run_workspace_mismatch")
    for key in ("state", "ledger"):
        if (root / settings[key + "_path"]).resolve() != paths[key]:
            raise ValueError(f"isolated_run_{key}_mismatch")
    for key in ("config_session_path", "editable_config_draft_path"):
        if settings.get(key) and not (root / settings[key]).resolve().is_relative_to(root):
            raise ValueError(f"isolated_run_{key}_mismatch")
    return paths


def publish_run_descriptor(settings, session, run_directory, *, source_config):
    """Persist execution-path binding without changing the confirmed scientific snapshot."""
    from phase_agent.tools.step_runner.file_protocol import write_json
    from phase_agent.configuration.session.resolve_workspace_paths import DEFAULT_WORKSPACE_PATHS

    descriptor, paths = isolate_runtime_outputs(settings, run_directory)
    root = paths["workspace_root"]
    storage = {
        "workspace_root": str(root),
        "paths": {key: paths[key].relative_to(root).as_posix() for key in DEFAULT_WORKSPACE_PATHS},
    }
    from phase_agent.runtime.runtime_config_io import _resolve_path, runtime_base_directory

    base = runtime_base_directory(source_config, settings)
    source = settings.get("source_runtime_config") or source_config
    for key in ("phase_references_path", "knowledge_library_root"):
        if descriptor.get(key):
            descriptor[key] = str(_resolve_path(descriptor[key], base))
    descriptor.update(
        config_session_path=str(root / "parameters/config_session.json"),
        editable_config_draft_path="parameters/search_config.project.json",
        runtime_storage_override=storage,
        source_runtime_config=str(_resolve_path(source, base)),
    )
    local_session = deepcopy(session)
    local_session["editable_config_json_path"] = str(root / "parameters/search_config.project.json")
    write_json(root / "parameters/config_session.json", local_session)
    write_json(root / "agent_runtime.json", descriptor)
    return root / "agent_runtime.json"
