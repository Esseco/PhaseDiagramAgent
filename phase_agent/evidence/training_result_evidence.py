"""Read lightweight training reports; never activate or certify model files."""

import csv
import hashlib
import json
import math
from pathlib import Path


def training_result_evidence(state):
    reports = []
    for job_id, job in (state.get("remote_finetune_jobs") or {}).items():
        if job.get("status") == "abandoned" or not job.get("directory"):
            continue
        directory = Path(job["directory"]) / "results"
        marker = directory / "training.finished.json"
        if not marker.is_file():
            continue
        report = {
            "job_id": job_id,
            "source_model_version": job.get("original_model_version"),
            "workflow_status": job.get("status"),
            "activated": job.get("activated") is True,
            "source": str(directory),
            "status": "invalid_report",
        }
        try:
            holdout = ((job.get("report") or {}).get("main_model") or {}).get(
                "evaluation_type"
            ) == "grouped_holdout"
            metrics_file = "test_metrics.csv" if holdout else "kfold_metrics.csv"
            paths = [marker, directory / metrics_file, directory / "models.json"]
            raw = []
            for path in paths:
                if path.stat().st_size > 2_000_000:
                    raise ValueError("training report exceeds size limit")
                raw.append(path.read_bytes())
            finished = json.loads(raw[0])
            rows = list(csv.DictReader(raw[1].decode("utf-8-sig").splitlines()))
            models = json.loads(raw[2])
            if finished.get("status") != "completed":
                raise ValueError("training completion not reported")
            if finished.get("original_model_version") != job.get("original_model_version"):
                raise ValueError("source model version mismatch")
            totals = (
                [row for row in rows if row.get("split") == "test"]
                if holdout
                else [row for row in rows if row.get("fold") == "all_out_of_fold"]
            )
            if len(totals) != 1 or not isinstance(models, list):
                raise ValueError("missing unique evaluation metrics or model manifest")
            total = totals[0]
            count = int(total["structures"])
            if count <= 0 or count != finished.get(
                "test_structures" if holdout else "out_of_fold_structures"
            ):
                raise ValueError("evaluation count mismatch")
            if holdout and (
                total.get("evaluation_type") != "grouped_holdout"
                or total.get("model_id") != job["report"]["main_model"]["final_model"]
                or finished.get("test_sha256")
                != job["report"]["main_model"]["split_sha256"]["test"]
            ):
                raise ValueError("test set or main model mismatch")
            if len(models) != finished.get("committee_count"):
                raise ValueError("committee manifest count mismatch")
            metrics = {
                key: float(total[key])
                for key in (
                    "energy_MAE_meV_per_atom",
                    "energy_RMSE_meV_per_atom",
                    "force_MAE_meV_per_A",
                    "force_RMSE_meV_per_A",
                )
            }
            if any(not math.isfinite(value) or value < 0 for value in metrics.values()):
                raise ValueError("invalid training metrics")
            report.update(
                status="completed_report_not_model_validation",
                structures=count,
                metrics=metrics,
                evaluation_type=total.get("evaluation_type"),
                committee_count=len(models),
                model_files_verified=False,
                report_id="training-report:" + hashlib.sha256(b"".join(raw)).hexdigest()[:16],
                limitation=(
                    "Only the main model was evaluated on the held-out test set. This does not certify QBC or authorize activation."
                    if holdout
                    else "Fold validation can select checkpoints; final full-data members and QBC need independent checks. No automatic activation."
                ),
            )
            if ((job.get("report") or {}).get("history_dft_scope") or {}).get("monitoring_only"):
                report["evaluation_role"] = "historical_monitoring_only"
                report["limitation"] = "Historical monitoring data are reused across rounds and are not independent convergence evidence or the reserved final test."
        except (OSError, ValueError, KeyError, TypeError) as error:
            report["error"] = str(error)
        reports.append(report)
    return reports
