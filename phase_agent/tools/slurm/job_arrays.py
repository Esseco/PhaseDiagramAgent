"""Portable array planning, embedded verbatim in the standalone dispatcher."""

import hashlib
import os
import re
from pathlib import Path
import shlex

if "inspect_job" not in globals():
    from phase_agent.tools.slurm.hpc_policy import inspect_job


def array_groups(entries):
    """Group only identical resource requests within one stage and dependency set."""
    # One-based indices. Sites can lower this to MaxArraySize - 1 or a QOS cap.
    limit = int(os.environ.get("PHASE_SLURM_ARRAY_MAX_TASKS", "999"))
    if limit < 1:
        raise ValueError("PHASE_SLURM_ARRAY_MAX_TASKS must be positive")
    groups = {}
    for key, path, scope in entries:
        data = Path(path).read_bytes()
        options = inspect_job(data)["options"].copy()
        options.pop("job-name", None)
        # Existing arrays and non-Bash workers keep their own entry semantics.
        if {"array", "chdir", "dependency"} & options.keys() or data.splitlines()[0] not in (b"#!/bin/bash", b"#!/usr/bin/env bash"):
            groups[("single", key)] = [key]
            continue
        group = (scope, tuple(sorted(options.items())))
        groups.setdefault(group, []).append(key)
    return [members[i:i + limit] for members in groups.values()
            for i in range(0, len(members), limit)]


def array_script(root, paths, label, expected=None):
    """Submit one Bash entry while retaining each worker's cwd and checked bytes."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", label):
        raise ValueError("invalid array label")
    root = Path(root).resolve()
    cases = []
    for index, path in enumerate(paths, 1):
        path = Path(path).resolve()
        path.relative_to(root)
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if expected and digest != expected[index - 1]:
            raise ValueError("child script changed after preflight")
        options = inspect_job(data)["options"].copy()
        options.pop("job-name", None)
        if index == 1:
            common = options
        if options != common or "array" in options:
            raise ValueError("incompatible array resources")
        cases.append(f"  {index}) cd -- {shlex.quote(str(path.parent))} || exit 66; "
                     f"worker={shlex.quote(path.name)} && digest={digest} ;;")
    tag = hashlib.sha256("\n".join(cases).encode()).hexdigest()[:12]
    name = f"{label}-{tag}"
    lines = ["#!/bin/bash", f"#SBATCH --job-name={name}", f"#SBATCH --array=1-{len(paths)}"]
    redirect = ""
    for key, value in common.items():
        if key in ("output", "error"):
            if "%" not in value:
                redirect += (" >" if key == "output" else " 2>") + shlex.quote(value)
            continue
        lines.append(f"#SBATCH --{key}" + ("" if value is True else "=" + shlex.quote(value)))
    lines += ["#SBATCH --output=%A_%a.out", "#SBATCH --error=%A_%a.err",
              "set -eu", 'case "${SLURM_ARRAY_TASK_ID:?}" in', *cases,
              "  *) exit 64 ;;", "esac", 'export SLURM_SUBMIT_DIR="$PWD"',
              'actual=$(sha256sum < "$worker")', 'test "${actual%% *}" = "$digest"',
              'exec bash -- "$worker"' + redirect]
    payload = ("\n".join(lines) + "\n").encode()
    inspect_job(payload)
    target = root / (name + ".sh")
    try:
        with target.open("xb") as stream:
            stream.write(payload)
    except FileExistsError:
        if target.is_symlink() or target.read_bytes() != payload:
            raise ValueError("array entry changed")
    return target
