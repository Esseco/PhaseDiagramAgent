"""Portable single-model Slurm array worker; uses the already activated environment."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def train(root, index):
    root = Path(root).resolve()
    plan = json.loads((root / "training_plan.json").read_text(encoding="utf-8"))
    names = plan["execution"]["training_models"]
    if type(index) is not int or not 0 <= index < len(names):
        raise ValueError("Invalid SLURM_ARRAY_TASK_ID")
    name = names[index]
    directory = (root / name).resolve()
    external_cv = bool(plan.get("external_committee"))
    required_file = "train.xyz" if external_cv else "mace_train.yaml"
    if directory.parent != root or not (directory / required_file).is_file():
        raise ValueError("Invalid training model directory")
    marker = directory / "training_task_status.json"
    record = {
        "model_id": name,
        "array_task_id": index,
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "status": "running",
        "exit_code": None,
    }

    def save():
        temporary = marker.with_suffix(".tmp")
        temporary.write_text(json.dumps(record), encoding="utf-8")
        os.replace(temporary, marker)

    save()
    try:
        hashes = (plan.get("main_model") or {}).get("split_sha256")
        if hashes:
            for split in ("train", "valid"):
                content = (root / "_shared_data" / f"{split}.xyz").read_bytes()
                if hashlib.sha256(content).hexdigest() != hashes[split]:
                    raise ValueError(f"Changed {split} partition")
        command = (
            [
                sys.executable,
                str(root / ("train_external_cv_fold.py" if external_cv else "train_multihead.py")),
            ]
            if external_cv or plan.get("replay")
            else [sys.executable, "-m", "mace.cli.run_train", "--config", "mace_train.yaml"]
        )
        completed = subprocess.run(
            command,
            cwd=directory,
        )
        record.update(
            status="completed" if completed.returncode == 0 else "failed",
            exit_code=completed.returncode,
        )
    except Exception as error:
        record.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        save()
    return completed.returncode


if __name__ == "__main__":
    sys.exit(train(Path(__file__).resolve().parent, int(os.environ["SLURM_ARRAY_TASK_ID"])))
