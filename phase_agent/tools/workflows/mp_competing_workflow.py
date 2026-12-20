"""Freeze and execute an optional competing-phase DFT handoff."""

from copy import deepcopy
import json
from math import isfinite
from pathlib import Path

from phase_agent.analysis.phase.mp_global_ehull import (
    CompetingPhaseRepo,
    fetch_mp_stable_binaries,
    reference_protocol,
)
from phase_agent.persistence.shared_dft import digest, geometry
from phase_agent.tools.budget.check_budget import history_only_dft
from phase_agent.tools.budget.estimate_stage_cost import estimate_stage_cost
from phase_agent.tools.budget.reserve_budget import reserve_owned_budget


MODE = "mp_competing_dft_inputs"


def _archived_input_key(value):
    """Match MP and POSCAR site ordering without relaxing the geometry gate."""
    data = geometry(value)
    props = data.pop("properties")
    data["sites"] = sorted(
        (
            [species, coords, {name: values[i] for name, values in props.items()}]
            for i, (species, coords) in enumerate(
                zip(data.pop("species"), data.pop("fractional"), strict=True)
            )
        ),
        key=digest,
    )
    return digest(data)


def settings(config):
    options = config.get("mp_competing_phases") or {}
    if options.get("enabled") is not True or not options.get("shared_repo_path"):
        raise ValueError("请先设置 MP 竞争相库路径")
    protocol = reference_protocol(config)
    if protocol is None:
        raise ValueError("请先确认 MP 竞争相 DFT 协议标识")
    ratio = ((config.get("system") or {}).get("boundary") or {}).get("TM_ratio") or {}
    elements = sorted({"Na", "O", *ratio})
    if not ratio:
        raise ValueError("请先确认目标体系")
    arity = options.get("max_arity", len(elements))
    if type(arity) is not int or not 1 <= arity <= len(elements):
        raise ValueError("invalid_mp_competing_arity")
    return options, protocol, elements, arity


def preview(action, state, config, *, fetch=None):
    options, protocol, elements, arity = settings(config)
    prior = state.get("mp_competing_reference_scope") or {}
    candidates = []
    if (prior.get("elements"), prior.get("max_arity"), prior.get("protocol")) == (
        elements,
        arity,
        protocol,
    ):
        candidates = prior.get("mp_candidates") or []
    if not candidates:
        candidates = (fetch or fetch_mp_stable_binaries)(elements, max_arity=arity)
    if not candidates:
        raise ValueError("MP 未返回可核验的竞争相")
    repo = CompetingPhaseRepo(options["shared_repo_path"])
    archive = {}
    if options.get("reference_manifest"):
        with Path(options["reference_manifest"]).open(encoding="utf-8-sig") as stream:
            rows = json.load(stream)["records"]
        for row in rows:
            if (
                row.get("protocol_id") != protocol["protocol_id"]
                or row.get("dft_parameters") != protocol["dft_parameters"]
                or row.get("converged") is not True
                or row.get("checks_passed") is not True
                or row.get("geometry_relaxed") is not True
                or row.get("energy_unit") != "eV"
            ):
                continue
            key = _archived_input_key(row["input_structure"])
            energy = row.get("energy")
            if type(energy) not in (float, int) or not isfinite(energy) or not row.get("source"):
                raise ValueError("invalid_mp_archive_reference")
            if key in archive and archive[key] != row:
                raise ValueError("conflicting_mp_archive_references")
            archive[key] = row
    from pymatgen.core import Structure
    from phase_agent.agents.reliability.selection.dft_round_policy import dft_task_limit

    existing_tasks = {
        t.get("mp_reference_id")
        for t in state.get("tasks") or []
        if t.get("mp_reference_protocol") == protocol
    }
    cached = {row["geometry_sha256"] for row in repo.lookup(elements, protocol, max_arity=arity)}
    reused, missing, pending, required = [], [], [], set()
    for row in sorted(candidates, key=lambda row: row["geometry_sha256"]):
        identity = row["geometry_sha256"]
        if identity in required:
            continue
        required.add(identity)
        if identity in cached:
            continue
        if identity in existing_tasks:
            pending.append(identity)
            continue
        item = archive.get(_archived_input_key(row["structure"])) if archive else None
        if item is not None:
            final = Structure.from_dict(item["structure"])
            if final.composition.as_dict() != row["composition"]:
                raise ValueError("mp_archive_composition_mismatch")
            reused.append(
                {
                    **row,
                    "structure": item["structure"],
                    "dft_energy_eV": item["energy"],
                    "source": item["source"],
                }
            )
            continue
        atom_count = len(Structure.from_dict(row["structure"]))
        cost = estimate_stage_cost(
            "dft_relax", atom_count=atom_count, budgets=config.get("budgets")
        )["value"]
        missing.append({**row, "atom_count": atom_count, "cost": cost})
    selected = [] if history_only_dft(config) else missing[: dft_task_limit(config)]
    plan = {
        "config_version": state.get("confirmed_config_version"),
        "elements": elements,
        "max_arity": arity,
        "protocol": protocol,
        "repo_path": str(Path(options["shared_repo_path"]).resolve()),
        "required_ids": sorted(required),
        "mp_candidates": candidates,
        "pending_ids": pending,
        "reuse": reused,
        "missing": selected,
        "remaining_count": len(missing) - len(selected),
    }
    result = deepcopy(action)
    result["operation"] = "prepare_mp_competing_dft"
    result["parameters"] = {"mode": MODE, "mp_competing_plan": plan, "plan_sha256": digest(plan)}
    result["target_ids"] = [row["material_id"] for row in selected]
    result["budget"] = sum(row["cost"] for row in selected)
    result["expected_cost"] = result["budget"]
    result["reasoning"] = (
        f"MP 竞争相 {len(required)} 个，复用本批历史结果 {len(reused)} 个，"
        f"本批补算 {len(selected)} 个，剩余缺项 {len(missing) - len(selected)} 个。"
    )
    result["reason"] = result["reasoning"]
    return result


def prepare(*, action, context):
    original = context["event_state"]
    state = deepcopy(original)
    config = context["effective_config"]
    params = action.get("parameters") or {}
    plan = params.get("mp_competing_plan") or {}
    approval = context.get("approval_record_id")
    options, protocol, elements, arity = settings(config)
    if (
        not approval
        or params.get("plan_sha256") != digest(plan)
        or plan.get("config_version") != state.get("confirmed_config_version")
        or plan.get("repo_path") != str(Path(options["shared_repo_path"]).resolve())
        or (plan.get("protocol"), plan.get("elements"), plan.get("max_arity"))
        != (protocol, elements, arity)
    ):
        raise ValueError("mp_competing_approval_binding_mismatch")
    repo = CompetingPhaseRepo(plan["repo_path"])
    cached = {row["geometry_sha256"] for row in repo.lookup(elements, protocol, max_arity=arity)}
    known = {
        t.get("mp_reference_id")
        for t in state.get("tasks") or []
        if t.get("mp_reference_protocol") == protocol
    }
    entries = [row for row in plan["missing"] if row["geometry_sha256"] not in cached | known]
    if entries and history_only_dft(config):
        raise ValueError("history_only_dft_disallows_new_competing_phase_tasks")
    task_ids = []
    version = state.get("active_model_version")
    if not version:
        model = config.get("mlip") or {}
        version = model.get("version") or model.get("name")
    if entries:
        from pymatgen.core import Structure
        from phase_agent.tools.local.prepare_dft_upload_batches import prepare_dft_upload_batches

        folder = (
            Path(config["upload_batches_directory"]) / "mp_references" / params["plan_sha256"][:16]
        )
        for row in entries:
            key = "mp-reference:" + digest([protocol, row["geometry_sha256"]])
            reserved = reserve_owned_budget(
                state,
                task_key=key,
                stage="dft_relax",
                amount=row["cost"],
                limits=config["budgets"],
                config_version=plan["config_version"],
                model_version=version,
            )
            if reserved["status"] != "reserved":
                return {
                    "status": "rejected",
                    "state": original,
                    "reason": "mp_competing_budget_unavailable",
                }
            task_id = "MPREF-" + key[-20:]
            task_ids.append(task_id)
            path = folder / f"{task_id}.vasp"
            task = {
                "task_id": task_id,
                "task_key": key,
                "stage": "dft_relax",
                "status": "pending",
                "structure_id": task_id,
                "structure_path": str(path),
                "model_version": version,
                "config_version": plan["config_version"],
                "parameters": protocol["dft_parameters"],
                "parent_decision_id": approval,
                "planned_relative_cost": row["cost"],
                "atom_count": row["atom_count"],
                "mp_reference_id": row["geometry_sha256"],
                "mp_material_id": row["material_id"],
                "mp_reference_protocol": protocol,
                "mp_reference_repo": plan["repo_path"],
                "mp_reference_composition": row["composition"],
            }
            state.setdefault("tasks", []).append(task)
        folder.mkdir(parents=True, exist_ok=True)
        from phase_agent.tools.remote.integrity import file_checksum

        for task, row in zip(state["tasks"][-len(entries) :], entries):
            Structure.from_dict(row["structure"]).to(filename=task["structure_path"], fmt="poscar")
            task["input_structure_sha256"] = file_checksum(task["structure_path"])
        delivery = prepare_dft_upload_batches(
            action={"target_ids": task_ids}, context={**context, "event_state": state}, _owned=True
        )
        if delivery.get("status") not in {"prepared", "already_prepared"}:
            return {**delivery, "state": original}
        state = delivery["state"]
    else:
        delivery = {"status": "completed", "submitted": False}
    reused = [row for row in plan["reuse"] if row["geometry_sha256"] not in cached]
    if reused:
        repo.register(reused, protocol)
    state["mp_competing_reference_scope"] = {
        key: plan[key]
        for key in (
            "repo_path",
            "protocol",
            "required_ids",
            "max_arity",
            "elements",
            "mp_candidates",
        )
    }
    return {
        **delivery,
        "state": state,
        "module_preparation": True,
        "mp_competing_reused_count": len(reused),
        "task_ids": task_ids,
    }


def recover(task):
    """Store a bound and converged reference result outside science training feedback."""
    from pymatgen.core import Structure

    output = task.get("outputs") or {}
    if (
        task.get("status") != "completed"
        or task.get("converged") is not True
        or task.get("checks_passed") is False
        or output.get("ionic_converged") is not True
        or output.get("energy_unit") != "eV"
    ):
        raise ValueError("mp_competing_reference_not_converged")
    raw = output.get("structure")
    if isinstance(raw, dict):
        structure = Structure.from_dict(raw)
    else:
        from phase_agent.tools.remote.integrity import file_checksum

        path = output.get("structure_path")
        if not path or file_checksum(path) != output.get("structure_checksum"):
            raise ValueError("mp_competing_reference_final_geometry_unverified")
        structure = Structure.from_file(path)
    comp = structure.composition.as_dict()
    if comp != task["mp_reference_composition"]:
        raise ValueError("mp_competing_reference_composition_mismatch")
    CompetingPhaseRepo(task["mp_reference_repo"]).register(
        [
            {
                "geometry_sha256": task["mp_reference_id"],
                "dft_energy_eV": output.get("energy"),
                "composition": comp,
                "structure": structure.as_dict(),
                "source": task["task_id"],
                "material_id": task.get("mp_material_id"),
            }
        ],
        task["mp_reference_protocol"],
    )
