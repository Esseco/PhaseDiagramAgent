"""Prepare approved refresh tasks through the existing manual-upload protocol."""

from copy import deepcopy
import hashlib
from pathlib import Path
from time import perf_counter

from phase_agent.interface_compatibility import call_with_optimizations
from phase_agent.runtime.turn_process import timed_call, record_timing, process_event

from phase_agent.configuration.defaults.default_slurm_cluster_config import (
    default_slurm_cluster_config,
)
from phase_agent.tools.budget.check_budget import check_budget
from phase_agent.tools.budget.reserve_budget import reserve_owned_budget
from phase_agent.tools.remote.manual_upload_runner import ManualUploadBatchRunner
from phase_agent.tools.remote.batch_runner import _upload_eligible
from phase_agent.tools.workflows.model_refresh_state import refresh_preview, fingerprint
from phase_agent.science.mlip.slurm_executor import create_mlip_task_preparer


class RefreshUploadRunner(ManualUploadBatchRunner):
    def __init__(self, *args, refresh_id, wave, **kwargs):
        super().__init__(*args, **kwargs)
        self.refresh_id, self.wave = refresh_id, wave

    def _upload_eligible(self, state, task):
        # The frozen refresh targets already have exact frame and ledger checks.
        frozen = (
            self.task_ids is not None
            and task.get("task_id") in self.task_ids
            and task.get("model_refresh_id") == self.refresh_id
            and task.get("model_refresh_wave") == self.wave
            and task.get("stage") == "relax_and_feature"
        )
        return _upload_eligible(state, task, frozen_refresh=frozen)

    def _scope_tasks(self, tasks):
        return [
            t
            for t in super()._scope_tasks(tasks)
            if t.get("model_refresh_id") == self.refresh_id
            and t.get("model_refresh_wave") == self.wave
        ]


def _refresh_working_state(source):
    """Isolate fields this preparation mutates without copying scientific history."""
    current = dict(source)
    for key in (
        "tasks",
        "pending_tasks",
        "budget_reservations",
        "slurm_batches",
        "upload_layout",
        "model_refresh",
        "pending_execution_policies",
        "invocations",
        "action_records",
    ):
        if key in source:
            current[key] = deepcopy(source[key])
    return current


def prepare_model_refresh(*, action, context):
    state = timed_call(
        "刷新：建立本批独立状态",
        _refresh_working_state,
        context["event_state"],
        category="processing",
    )
    config = deepcopy(context["effective_config"])
    refresh = state["model_refresh"]
    wave = int(refresh.get("wave", 0))
    if wave == 0:
        frozen = (action.get("parameters") or {}).get("refresh_preview")
        plan = deepcopy(frozen) if frozen else refresh_preview(state, context["manager"], config)
        if frozen:
            body = {k: v for k, v in plan.items() if k != "checksum"}
            if fingerprint(body) != plan.get("checksum"):
                return {
                    "status": "rejected",
                    "state": state,
                    "reason": "已批准刷新方案校验码不一致",
                }
            if (
                plan.get("model") != state.get("active_model")
                or plan.get("new_model_version") != state.get("active_model_version")
                or plan.get("relax_parameters")
                != ((config.get("mlip") or {}).get("relax_parameters") or {})
            ):
                return {
                    "status": "rejected",
                    "state": state,
                    "reason": "当前模型或弛豫设置与已批准方案不一致",
                }
        if (action.get("parameters") or {}).get("preview_checksum") != plan["checksum"]:
            return {
                "status": "rejected",
                "state": state,
                "reason": "刷新结构或设置已改变，请重新确认方案",
            }
        reuse = plan.get("reused_results") or {}
        if "reopened_from_plan" in plan:
            from phase_agent.tools.workflows.model_refresh_reuse import (
                archived_refresh,
                matching_refresh_results,
            )

            prior = archived_refresh(state, plan["reopened_from_plan"])
            if prior is None or matching_refresh_results(state, plan, prior) != reuse:
                return {
                    "status": "rejected",
                    "state": state,
                    "reason": "旧刷新结果的复用证据已改变，请重新审阅",
                }
        rows = [r for r in plan["candidates"] if r["structure_sha256"] not in reuse]
        requested_cost = plan["maximum_total_cost"]
        requested_count = len(rows) + plan["maximum_supplemental_count"]
    else:
        plan = deepcopy(refresh["plan"])
        reviewed_settings = (action.get("parameters") or {}).get("supplemental_relax_parameters")
        if (
            reviewed_settings != ((config.get("mlip") or {}).get("relax_parameters") or {})
            or plan.get("model") != state.get("active_model")
            or plan.get("new_model_version") != state.get("active_model_version")
        ):
            return {
                "status": "rejected",
                "state": state,
                "reason": "追加弛豫的当前模型或设置与待审方案不一致，需重新审阅；未创建任务或输入文件。",
            }
        authorization = refresh.get("supplemental_input_authorization") or {}
        if not (
            authorization.get("approved_by")
            and authorization.get("approved_by") == context.get("approval_record_id")
            and authorization.get("config_version") == context.get("config_version")
            and authorization.get("checksum")
            == fingerprint(refresh.get("supplemental_candidates") or [])
            and authorization.get("relax_parameters_checksum") == fingerprint(reviewed_settings)
        ):
            return {
                "status": "awaiting_approval",
                "state": state,
                "reason": "追加弛豫需单独批准本批具体目标；未创建任务或输入文件。",
            }
        if not refresh.get("approved_by") or not refresh.get("supplemental_reservation_key"):
            return {
                "status": "rejected",
                "state": state,
                "reason": "缺少首批刷新批准或补充预算预留，不能自动追加",
            }
        rows = refresh.get("supplemental_candidates") or []
        requested_cost = sum(r["relative_cost"] for r in rows)
        requested_count = len(rows)
        if (
            wave != 1
            or len(rows) > plan["maximum_supplemental_count"]
            or requested_cost > plan["maximum_supplemental_cost"] + 1e-9
        ):
            return {
                "status": "rejected",
                "state": state,
                "reason": "补充刷新超出首批批准上限，需要单独审批",
            }
    root = config.get("upload_batches_directory")
    command = ((config.get("supercomputer") or {}).get("worker") or {}).get("command") or []
    if not root or not command or any("YOUR_" in str(value) for value in command):
        return {
            "status": "not_configured",
            "state": state,
            "reason": "刷新上传目录或远端worker未配置",
        }
    if (state.get("dedup_gate") or {}).get("status") != "ready":
        return {"status": "not_configured", "state": state, "reason": "structure_dedup_not_ready"}
    if wave:
        hold = (state.get("budget_reservations") or {}).get(refresh["supplemental_reservation_key"])
        if hold:
            hold["status"] = "released"
            hold["released_cost"] = hold["reserved_cost"]
    checked = check_budget(
        state,
        {"stage": "relax_and_feature", "tasks": requested_count, "relative_cost": requested_cost},
        config["budgets"],
    )
    if not checked["allowed"]:
        return {
            "status": "budget_exhausted",
            "state": context["event_state"],
            "reason": "刷新全方案预算不足，未截断；需修订分层方案或预算："
            + ",".join(checked["reasons"]),
        }
    refresh_id = plan["checksum"]
    relax_parameters = reviewed_settings if wave else plan["relax_parameters"]
    config["mlip"] = deepcopy(plan["model"])
    config["mlip"]["relax_parameters"] = deepcopy(relax_parameters)
    tasks = []
    process_event(
        "刷新输入准备", {"task_count": len(rows), "wave": wave, "reuse_approved_plan": True}
    )
    reservation_started = perf_counter()
    for row in rows:
        path = Path(row["structure_path"])
        if row["structure_id"] not in context["manager"].data["structures"]:
            raise ValueError(f"刷新输入结构未登记：{row['structure_id']}")
        if (
            not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest() != row["structure_sha256"]
        ):
            raise ValueError(f"刷新输入内容已改变：{row['structure_id']}")
        key = f"model-refresh:{refresh_id}:{wave}:{row['structure_sha256']}:{row['operation']}"
        prior = next((t for t in state.get("tasks") or [] if t.get("task_key") == key), None)
        if prior:
            tasks.append(prior)
            continue
        reserved = reserve_owned_budget(
            state,
            task_key=key,
            stage="relax_and_feature",
            amount=row["relative_cost"],
            limits=config["budgets"],
            config_version=context["config_version"],
            model_version=plan["new_model_version"],
        )
        if reserved["status"] != "reserved":
            return {
                "status": "budget_exhausted",
                "state": context["event_state"],
                "reason": reserved.get("reasons"),
            }
        state = reserved["state"]
        task = {
            "task_id": "REFRESH-" + hashlib.sha256(key.encode()).hexdigest()[:12],
            "task_key": key,
            "structure_id": row["structure_id"],
            "object_id": row["structure_id"],
            "branch_id": row["branch_id"],
            "structure_path": row["structure_path"],
            "input_structure_sha256": row["structure_sha256"],
            "stage": "relax_and_feature",
            "status": "pending",
            "model_version": plan["new_model_version"],
            "config_version": context["config_version"],
            "planned_relative_cost": row["relative_cost"],
            "model_refresh_id": refresh_id,
            "model_refresh_wave": wave,
            "model_refresh_round": 1,
            "upload_operation_id": refresh_id,
            "parent_decision_id": context.get("approval_record_id"),
            "parameters": {
                **relax_parameters,
                "model_refresh_operation": row["operation"],
                **({"refresh_feature_mode": "record_only"}
                   if plan.get("refresh_feature_mode") == "record_only" else {}),
                "model_refresh_wave": wave,
                **(
                    {"feature_difference_threshold": plan["feature_difference_threshold"]}
                    if "feature_difference_threshold" in plan
                    else {}
                ),
                **(
                    {
                        "refresh_force_threshold": 0.1
                        if row.get("ehull") is None or row["ehull"] <= 0.010
                        else 0.2
                    }
                    if not wave
                    and row["operation"] == "predict"
                    and (plan.get("policy") or {}).get("force_followup_version") == 2
                    else {}
                ),
            },
        }
        if row.get("history_replacement_ids"):
            task["history_replacement_ids"] = list(row["history_replacement_ids"])
        state.setdefault("tasks", []).append(task)
        state.setdefault("pending_tasks", []).append(task)
        tasks.append(task)
    if not wave and plan["maximum_supplemental_cost"]:
        hold_key = f"model-refresh:{refresh_id}:supplement-envelope"
        reserved = reserve_owned_budget(
            state,
            task_key=hold_key,
            stage="relax_and_feature",
            amount=plan["maximum_supplemental_cost"],
            limits=config["budgets"],
            config_version=context["config_version"],
            model_version=plan["new_model_version"],
        )
        if reserved["status"] != "reserved":
            return {
                "status": "budget_exhausted",
                "state": context["event_state"],
                "reason": reserved.get("reasons"),
            }
        state = reserved["state"]
        state["model_refresh"]["supplemental_reservation_key"] = hold_key
    record_timing(
        "刷新：校验结构、登记任务和预留预算",
        perf_counter() - reservation_started,
        category="processing",
    )
    base_preparer = create_mlip_task_preparer(
        context["manager"], context.get("phase_references") or {}, config
    )

    def portable_preparer(task):
        prepared = base_preparer(task)
        prepared.pop("structure_path", None)  # worker_job carries the staged remote path.
        return prepared

    runner = RefreshUploadRunner(
        root,
        refresh_id=refresh_id,
        wave=wave,
        worker_command=command,
        stage_batch_sizes=((config.get("supercomputer") or {}).get("batch_sizes") or {}),
        stage_profiles=default_slurm_cluster_config(),
        task_preparer=portable_preparer,
        task_ids={task["task_id"] for task in tasks},
    )
    batches = []
    while True:
        result = timed_call(
            "刷新：生成子批次输入",
            call_with_optimizations,
            runner.prepare,
            state,
            _optimizations={"_owned": True, "_defer_archive": True, "_defer_index": True},
            category="processing",
        )
        state = result["state"]
        if result["status"] == "no_tasks":
            break
        batches.append(result["batch"])
    prepared_ids = {t["task_id"] for t in tasks}
    if any(t["task_id"] in prepared_ids and not t.get("input_path") for t in state["tasks"]):
        raise ValueError("刷新任务未全部生成输入；请检查去重有效ID与结构登记")
    waiting_ids = {t["task_id"] for t in tasks if t.get("status") in {"pending", "running"}}
    batch_ids = {task_id for batch in batches for task_id in batch.get("task_ids") or []}
    if batches and waiting_ids == batch_ids:
        from phase_agent.tools.remote.prepare_phase_analysis import prepare_phase_analysis

        prepare_phase_analysis(
            state,
            batches,
            context["manager"],
            context.get("phase_references"),
            default_slurm_cluster_config(),
        )
        state["model_refresh"]["phase_analysis_status"] = "remote_cpu_planned"
    elif batches:
        # Previously issued packages must retain their original submission/receipt contract.
        state["model_refresh"]["phase_analysis_status"] = "legacy_mixed_wave_local_fallback"
    state["model_refresh"].update(
        status="waiting_results",
        plan=plan,
        wave=wave,
        task_ids=[t["task_id"] for t in tasks],
        approved_by=context.get("approval_record_id"),
    )
    if not wave and "reused_results" in plan:
        state["model_refresh"]["reused_task_ids"] = sorted(reuse.values())
    return {
        "status": "prepared",
        "state": state,
        "task_count": len(tasks),
        "reused_count": len(reuse) if not wave else 0,
        "batch_count": len(batches),
        "submitted": False,
        "reason": f"已准备刷新第{wave + 1}批 {len(tasks)} 个输入；上传并提交各批次GPU.sh，回传results后继续。",
    }
