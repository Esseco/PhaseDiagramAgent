"""Fingerprint a complete DFT upload and verify it before calling the configured submit wrapper."""

import inspect
import shlex

from phase_agent.tools.remote.transfer_bundle import input_files


def tree_digest(root, files=None, *, require_snapshot=True):
    # Keep this function self-contained. The login node runs it before loading
    # any code from the uploaded batch, with only the Python standard library.
    import hashlib
    import json
    from pathlib import Path

    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("DFT package must be a real directory")
    if files is None:
        files = list(root.rglob("*"))
    rows = []
    for path in files:
        relative = path.relative_to(root)
        if path.is_symlink() or any((root / parent).is_symlink() for parent in relative.parents):
            raise ValueError("DFT package cannot contain symlinks")
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError("DFT package contains an unreadable or non-regular file")
        content = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                content.update(chunk)
        rows.append((relative.as_posix(), content.hexdigest()))
    required = {"manifest.json", "submit.sbatch"}
    if require_snapshot:
        required.add("batch.snapshot.json")
    if not required <= {name for name, _ in rows}:
        raise ValueError("DFT package is missing required input files")
    return hashlib.sha256(json.dumps(sorted(rows)).encode("ascii")).hexdigest()


def upload_digest(root):
    return tree_digest(root, input_files(root))


def checked_submit_command(script_path, submit_wrapper, expected_digest):
    # Run the check and the existing wrapper in one login-node invocation.
    # The wrapper still owns the scheduler call and its configured policy.
    verification = inspect.getsource(tree_digest) + """
import subprocess
import sys
from pathlib import Path

script, wrapper, expected = sys.argv[1:]
try:
    matches = tree_digest(Path(script).parent) == expected
except (OSError, ValueError):
    matches = False
if not matches:
    sys.exit(79)
try:
    subprocess.run([wrapper, script], check=True)
except (OSError, subprocess.CalledProcessError):
    sys.exit(1)
"""
    return shlex.join(("python3", "-c", verification, str(script_path), str(submit_wrapper), expected_digest))
