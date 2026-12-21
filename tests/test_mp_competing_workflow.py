"""Synthetic MP structures and a fake approved DFT handoff."""

import json

import pytest

from pymatgen.core import Lattice, Structure

from phase_agent.analysis.phase.mp_global_ehull import (
    compute_gs_global_dft_ehull,
    reference_entries,
)
from phase_agent.configuration.defaults.default_layered_search_config import (
    default_layered_search_config,
)
from phase_agent.persistence.shared_dft import digest
from phase_agent.tools.local.prepare_local_batch_files import prepare_local_batch_files
from phase_agent.tools.workflows.mp_competing_workflow import preview, recover


@pytest.mark.parametrize("history_only", [False, True])
def test_mp_preparation_reuses_archived_results_and_completes_from_bound_receipts(
    tmp_path, monkeypatch, history_only
):
    import phase_agent.tools.local.prepare_dft_upload_batches as dft_upload

    config = default_layered_search_config()
    if history_only:
        config["history_dft"]["enabled"] = True
        for stage in ("dft_single_point", "dft_relax"):
            config["budgets"]["stage_limits"][stage]["max_tasks"] = 0
    config["system"]["boundary"] = {"TM_ratio": {"Mn": 1}}
    config["upload_batches_directory"] = str(tmp_path / "upload")
    config["mp_competing_phases"].update(
        shared_repo_path=str(tmp_path / "repo.json"),
        protocol_id="verified-v1",
        reference_manifest=str(tmp_path / "archive.json"),
        max_arity=3,
    )
    dft_parameters = config["dft"]["parameters"]
    config["mp_competing_phases"]["dft_parameters"] = dft_parameters
    config["dft"]["parameters"] = {"incar_settings": {"static": {"EDIFF_PER_ATOM": 5e-5}}}
    entries = []
    for species in (["Na"], ["Mn"], ["O"], ["Na", "Mn", "O", "O"]):
        structure = Structure(Lattice.cubic(5), species, [[i / 4] * 3 for i in range(len(species))])
        geom = structure.as_dict()
        entries.append(
            {
                "material_id": f"mp-{len(entries)}",
                "structure": geom,
                "composition": structure.composition.as_dict(),
                "geometry_sha256": digest(geom),
            }
        )
    reused = entries[-1]["structure"]
    archive_input = Structure.from_sites(list(reversed(Structure.from_dict(reused).sites)))
    archive = [
        {
            "input_structure": archive_input.as_dict(),
            "structure": reused,
            "source": "synthetic-reference",
            "protocol_id": "verified-v1",
            "dft_parameters": dft_parameters,
            "converged": True,
            "checks_passed": True,
            "geometry_relaxed": True,
            "energy_unit": "eV",
            "energy": -1.0,
        }
    ]
    (tmp_path / "archive.json").write_text(json.dumps({"records": archive}), encoding="utf-8")
    state = {"confirmed_config_version": "c1", "active_model_version": "m1"}

    def fetch(elements, *, max_arity):
        assert elements == ["Mn", "Na", "O"] and max_arity == 3
        return entries

    action = preview({"tool": "prepare_local_batch_files"}, state, config, fetch=fetch)
    plan = action["parameters"]["mp_competing_plan"]
    assert len(plan["reuse"]) == 1 and len(plan["missing"]) == (0 if history_only else 3)
    assert plan["remaining_count"] == (3 if history_only else 0)
    assert not (tmp_path / "repo.json").exists()

    def fake_prepare(*, action, context, _owned):
        assert not history_only
        current = context["event_state"]
        assert len(action["target_ids"]) == len(current["tasks"]) == 3
        return {"status": "prepared", "state": current, "submitted": False}

    monkeypatch.setattr(dft_upload, "prepare_dft_upload_batches", fake_prepare)
    result = prepare_local_batch_files(
        action=action,
        context={
            "event_state": state,
            "effective_config": config,
            "approval_record_id": "approved",
        },
    )
    assert result["status"] == ("completed" if history_only else "prepared")
    assert result["mp_competing_reused_count"] == 1
    state = result["state"]
    from phase_agent.policies.branch_conditions import first_mlip_search_pending
    from phase_agent.tools.workflows.manual_training_coexistence import blocking_tasks
    from phase_agent.evidence.dft_round_status import dft_recovery_rounds

    assert first_mlip_search_pending(state)
    assert blocking_tasks(state, None) == []
    assert dft_recovery_rounds(state) == []
    assert reference_entries(state, config, ["Mn", "Na", "O"])[1]["missing_count"] == 3
    if history_only:
        assert not state.get("tasks") and not state.get("budget_reservations")
        return
    for task in state["tasks"]:
        row = next(row for row in entries if row["geometry_sha256"] == task["mp_reference_id"])
        recover(
            {
                **task,
                "status": "completed",
                "converged": True,
                "outputs": {
                    "energy": -4.0,
                    "energy_unit": "eV",
                    "structure": row["structure"],
                    "ionic_converged": True,
                },
            }
        )
    references, status = reference_entries(state, config, ["Mn", "Na", "O"])
    assert status["status"] == "ready" and len(references) == 4
    assert {row["material_id"] for row in references} == {row["material_id"] for row in entries}
    hull = compute_gs_global_dft_ehull(
        [{"composition": {"Na": 1, "Mn": 1, "O": 2}, "energy": -10.0}], references
    )
    assert hull["status"] == "evaluated" and hull["entries"][0]["dft_global_ehull_eV_per_atom"] > 0

    def unexpected_fetch(*args, **kwargs):
        raise AssertionError("approved MP inventory should be reused")

    second = preview(action, state, config, fetch=unexpected_fetch)
    assert second["parameters"]["mp_competing_plan"]["missing"] == []
    assert state.get("dft_dataset_records") is None
    config["mp_competing_phases"]["protocol_id"] = "changed"
    assert (
        reference_entries(state, config, ["Mn", "Na", "O"])[1]["status"]
        == "reference_scope_changed"
    )
