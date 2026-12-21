"""DFT failure review facts and read-only Simulation diagnosis."""

from collections import Counter
import hashlib
import json

from phase_agent.evidence.dft_round_status import dft_recovery_rounds


def needs_failure_review(failed, denominator):
    return denominator > 0 and failed * 5 >= denominator


def failure_kind(task):
    """Classify the terminal failure. Never infer SCF from a retry limit alone."""
    outputs = task.get("outputs") or {}
    error = str(task.get("error") or task.get("failure_reason") or "").lower()
    spin = outputs.get("spin_state_check") or {}
    magnetic = outputs.get("magnetic_check") or {}
    attempts = task.get("atomate_attempts") or []
    if (any((a.get("spin") or {}).get("status") not in (None, "passed", "not_applicable")
            for a in attempts)
            or spin.get("status") not in (None, "passed", "not_applicable")
            or magnetic.get("status") in {"failed", "rejected", "warning", "abnormal"}
            or magnetic.get("passed") is False
            or any(k in error for k in ("magnet", "magmom", "spin", "磁矩"))):
        return "magnetic"
    if task.get("is_ground_state") or task.get("selection_mode") == "phase_diagram_gs" or (
        task.get("selection_purpose") == "hull_verification"
    ):
        return "ground_state"
    if task.get("status") == "timeout" or "due to time limit" in error:
        return "timeout"
    if "out_of_memory" in error or "oom-kill" in error or "out of memory" in error:
        return "out_of_memory"
    signals = (outputs.get("failure_logs") or {}).get("outcar_signals") or []
    if signals == ["OUT OF MEMORY"]:
        return "out_of_memory"
    if signals:
        return "vasp_error_review"
    electronic = outputs.get("electronic_converged")
    if outputs.get("xml_complete") is True and outputs.get("ionic_converged") is True:
        if electronic is False:
            return "electronic_nonconvergence"
        # Earlier static results recorded the NELM rejection only in frame metadata.
        if (electronic is None and task.get("stage") == "dft_single_point"
                and outputs.get("converged") is False and outputs.get("ionic_steps") == 1
                and outputs.get("electronic_steps") and outputs.get("final_frame_index") == 0
                and "maxcorrectionsperjoberror" in error
                and any(r.get("frame_index") == 0 and r.get("reason") ==
                        "electronic convergence not demonstrated (NELM)"
                        for r in outputs.get("rejected_training_frames") or [])):
            return "electronic_limit_unverified"
    if (electronic is not True and outputs.get("xml_complete") is not False
            and outputs.get("converged") is False and outputs.get("ionic_converged") is True
            and outputs.get("electronic_steps") and "unconvergederrorhandler" in error):
        return "electronic_nonconvergence"
    if "maxcorrectionsperjoberror" in error:
        return "corrections_exhausted_unknown"
    return "unknown"


TECHNICAL_FAILURES = {"timeout", "out_of_memory", "electronic_nonconvergence",
                      "electronic_limit_unverified"}


def completed_failure_batches(state, reconciled):
    """Bound a DFT batch's failure rate; unknown work never counts as failure.

    A finished batch uses returned calculations as denominator. While work is
    outstanding, trigger only when the threshold is already unavoidable even
    if every outstanding calculation succeeds. This never cancels running work.
    """
    tasks = {t.get("task_id"): t for t in state.get("tasks") or []}
    active = state.get("active_model_version")
    result = []
    for group in dft_recovery_rounds(state, by_upload=True):
        scope = group["scope"]
        if active and scope.get("model_version") and scope["model_version"] != active:
            continue
        # Keep persisted diagnosis keys stable across search groups.
        batch = {k: scope.get(k) for k in
                 ("model_version", "upload_operation_id", "parent_relax_round", "retry_index")}
        if not batch["upload_operation_id"]:
            batch["batch_id"] = scope.get("batch_id")
        key = json.dumps(batch, sort_keys=True)
        failures = [tasks[tid] for tid in group["failed_task_ids"]]
        returned = group["successful_tasks"] + group["failed_tasks"]
        denominator = group["expected_tasks"] - group["cancelled_tasks"]
        # Include unknown/waived tasks as potential future successes until resolved.
        kinds = {t["task_id"]: failure_kind(t) for t in failures}
        reasons = set(kinds.values())
        # Technical classification never clears the independent round-level
        # coverage/attrition gate in post_dft_assessment.
        if reasons <= TECHNICAL_FAILURES:
            continue
        critical = reasons.intersection({"magnetic", "ground_state"})
        if not critical and not needs_failure_review(len(failures), denominator):
            continue
        evidence = [{"task_id": t["task_id"], "stage": t.get("stage"),
                     "error": t.get("error") or t.get("failure_reason"),
                     "result_path": t.get("result_path"), "kind": kinds[t["task_id"]],
                     "attempts": t.get("atomate_attempts") or [],
                     "logs": (t.get("outputs") or {}).get("failure_logs"),
                     "spin": (t.get("outputs") or {}).get("spin_state_check")} for t in sorted(failures, key=lambda x: x["task_id"])]
        identity = {"batch_key": key, "failed_task_ids": [r["task_id"] for r in evidence],
                    "failure_evidence": evidence}
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        result.append({"batch_key": key, "scope": batch, "returned_count": returned,
                       "failed_count": len(failures), "expected_count": group["expected_tasks"],
                       "eligible_count": denominator, "pending_count": max(0, denominator - returned),
                       "waived_count": len(group["waived_task_ids"]), "threshold": 0.2,
                       "threshold_basis": "critical_failure" if critical else (
                           "completed_batch" if returned == denominator else "guaranteed_lower_bound"),
                       "failure_evidence_digest": digest, "failure_evidence": evidence})
    return result

def valid_failure_diagnosis(report):
    from phase_agent.agents.simulation.contracts import SimulationDiagnosis
    try:
        parsed = SimulationDiagnosis.model_validate(report.get("diagnosis"))
        return "execution.operation_outcome" in parsed.evidence
    except (ValueError, TypeError, AttributeError):
        return False


def unreviewed_failure_batches(state):
    """Fail closed even when an action bypasses the ordinary lifecycle wait gate."""
    reviews = state.get("dft_failure_reviews") or []
    checked = {row.get("batch", {}).get("failure_evidence_digest") for row in reviews
               if isinstance(row, dict) and valid_failure_diagnosis(row)}
    return [row for row in completed_failure_batches(state, [])
            if row["failure_evidence_digest"] not in checked]


def failure_guard_facts(state):
    """Read-only current failure threshold and diagnostic status."""
    batches = completed_failure_batches(state, [])
    if not batches:
        return {"status": "clear", "threshold": 0.2, "batches": []}
    batch_digests = {b["failure_evidence_digest"] for b in batches}
    reports = [r for r in (state.get("dft_failure_reviews") or [])
               if isinstance(r, dict) and valid_failure_diagnosis(r)
               and r.get("batch", {}).get("failure_evidence_digest") in batch_digests]
    reviewed = {r["batch"]["failure_evidence_digest"] for r in reports}
    pending = batch_digests - reviewed
    return {"status": "awaiting_analysis" if pending else "analyzed", "threshold": 0.2,
            "batches": batches, "reports": reports,
            "instruction": "DFT 批量失败或关键结构异常，先核查实际原因和风险；保留成功结果，未回收不算失败，不自动重试。"}



def diagnose_failure_batch(batch, client, *, extra_instruction=""):
    """Use the existing Simulation contract; never execute or retry a task."""
    from phase_agent.agents.simulation.agent import client_for
    from phase_agent.agents.simulation.contracts import SimulationDiagnosis
    from phase_agent.agents.contracts import model_content

    rows = batch.get("failure_evidence") or []
    unresolved = [r for r in rows if r.get("kind") not in TECHNICAL_FAILURES]
    outcome = {**batch, "failure_evidence": unresolved,
               "classified_counts": dict(Counter(r["kind"] for r in rows
                                                if r.get("kind") in TECHNICAL_FAILURES))}
    observations = {
        "execution.status": "failed",
        "execution.error": "Selected DFT tasks failed; see recorded batch evidence",
        "execution.result.status": "failed",
        "execution.operation_outcome": outcome,
    }
    request = {
        "mode": "simulation_diagnosis",
        "agent_role": "simulation",
        "allowed_tools": [],
        "observations": observations,
        "instruction": (
            "Diagnose only unresolved failures. classified_counts are already diagnosed; cite exact observation keys. "
            "Distinguish infrastructure, input and computational failures when evidence permits; "
            "describe uncertainty and whether perturbation sampling merits Strategic review. "
            "Do not execute or retry. Return JSON in the requested schema." + extra_instruction
        ),
        "output_contracts": {"simulation_diagnosis": SimulationDiagnosis.model_json_schema()},
    }
    result = {"diagnosis_request": request}
    diagnostician = client_for(client)
    if diagnostician is None:
        result["diagnosis_unavailable"] = "simulation_client_unavailable"
        return result
    try:
        response = diagnostician(request)
        if isinstance(response, dict) and response.get("_llm_usage"):
            result["llm_usage"] = response["_llm_usage"]
        diagnosis = SimulationDiagnosis.model_validate(model_content(response)).model_dump()
        if "execution.operation_outcome" not in diagnosis["evidence"]:
            raise ValueError("dft_failure_analysis_missing_batch_evidence")
        result["diagnosis"] = diagnosis
    except Exception as error:
        result["diagnosis_unavailable"] = type(error).__name__
        if getattr(error, "llm_usage", None):
            result["llm_usage"] = error.llm_usage
    return result
