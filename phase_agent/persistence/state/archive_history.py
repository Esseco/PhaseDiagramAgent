"""Safely archive settled historical records from bloated state.json files."""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import gzip
import hashlib
import shutil
import json
from pathlib import Path
from typing import Any

from phase_agent.persistence.state.read_versions import read_identity
from phase_agent.tools.step_runner.file_protocol import (
    read_json,
    write_json,
    write_json_if_version,
)

_ARCHIVE_FIELDS: tuple[tuple[str, str], ...] = (
    ("event_history", "keep_recent_events"),
    ("decisions", "keep_recent_decisions"),
    ("invocations", "keep_recent_invocations"),
    ("action_records", "keep_recent_actions"),
    ("cost_history", "keep_recent_costs"),
)

_ACTIVE_STATUSES = frozenset(
    {
        "pending",
        "awaiting_approval",
        "awaiting_human_input",
        "running",
        "submitted",
        "queued",
        "in_progress",
        "approved",
        "active",
    }
)

_ID_KEYS = ("decision_id", "action_id", "invocation_id", "policy_id", "proposal_id", "id")


def _collect_protected_ids(state: dict[str, Any]) -> set[str]:
    """Collect identifiers referenced by pending or active workflow objects."""
    protected: set[str] = set()

    def _scan(value: Any) -> None:
        if isinstance(value, dict):
            for key in _ID_KEYS:
                item = value.get(key)
                if isinstance(item, str) and item:
                    protected.add(item)
            for child in value.values():
                if isinstance(child, (dict, list)):
                    _scan(child)
        elif isinstance(value, list):
            for child in value:
                if isinstance(child, (dict, list)):
                    _scan(child)

    for field in (
        "pending_execution_policies",
        "execution_reconciliations",
        "pending_proposal",
        "active_proposal",
        "last_decision",
        "latest_action",
    ):
        _scan(state.get(field))
    return protected


def _is_protected_record(record: Any, protected_ids: set[str]) -> bool:
    """Return True when a record is non-terminal or referenced by active state."""
    if not isinstance(record, dict):
        return False
    status = record.get("status")
    if isinstance(status, str) and status.lower() in _ACTIVE_STATUSES:
        return True
    for key in _ID_KEYS:
        identifier = record.get(key)
        if isinstance(identifier, str) and identifier in protected_ids:
            return True
    return False


def _partition_records(
    records: Any,
    keep_recent: int,
    protected_ids: set[str],
) -> tuple[Any, Any]:
    """Split list or dict records into (archived, kept) while preserving container type."""
    if isinstance(records, dict):
        if not records:
            return {}, {}
        items = list(records.items())
        protected_flags = [
            (isinstance(key, str) and key in protected_ids)
            or _is_protected_record(val, protected_ids)
            for key, val in items
        ]
        settled_indices = [idx for idx, flag in enumerate(protected_flags) if not flag]
        if keep_recent >= len(settled_indices):
            return {}, dict(records)
        keep_settled = set(settled_indices[-keep_recent:]) if keep_recent > 0 else set()
        archived_dict: dict[Any, Any] = {}
        kept_dict: dict[Any, Any] = {}
        for idx, (key, val) in enumerate(items):
            if protected_flags[idx] or idx in keep_settled:
                kept_dict[key] = val
            else:
                archived_dict[key] = val
        return archived_dict, kept_dict

    if not isinstance(records, list) or not records:
        return [], list(records) if isinstance(records, list) else []

    protected_flags = [_is_protected_record(row, protected_ids) for row in records]
    settled_indices = [idx for idx, flag in enumerate(protected_flags) if not flag]
    if keep_recent >= len(settled_indices):
        return [], list(records)

    keep_settled = set(settled_indices[-keep_recent:]) if keep_recent > 0 else set()
    archived: list[Any] = []
    kept: list[Any] = []
    for idx, row in enumerate(records):
        if protected_flags[idx] or idx in keep_settled:
            kept.append(row)
        else:
            archived.append(row)
    return archived, kept


def _require_settled_lifecycle(database, source):
    """An unfinished request still relies on the exact pre-compaction state."""
    if not database.exists():
        return
    import re
    from contextlib import closing
    import sqlite3
    from threading import RLock

    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

    from phase_agent.persistence.checkpoint_blobs import CheckpointBlobSerde
    from phase_agent.persistence.compact_checkpoints import CompressedSerde
    from phase_agent.persistence.sqlite_paths import readonly_uri
    from phase_agent.tools.state.workflow_control import current_revision

    with closing(sqlite3.connect(readonly_uri(database), uri=True)) as conn:
        codec = CheckpointBlobSerde(CompressedSerde(JsonPlusSerializer()), conn, RLock())
        revision = current_revision(source)
        # Ignore a superseded control revision only when its replacement
        # exists. Unknown threads and current fresh orphans still count.
        threads = {r[0] for r in conn.execute(
            "SELECT DISTINCT thread_id FROM checkpoints WHERE checkpoint_ns=''"
        )}
        bases = {re.sub(r":fresh:[0-9a-f]{16}$", "", thread) for thread in threads}
        roots = conn.execute("""
            SELECT c.thread_id, c.type, c.checkpoint FROM checkpoints c
            JOIN (SELECT thread_id, max(checkpoint_id) AS latest FROM checkpoints
                  WHERE checkpoint_ns='' GROUP BY thread_id) heads
            ON c.thread_id=heads.thread_id AND c.checkpoint_id=heads.latest
            WHERE c.checkpoint_ns=''
        """)
        with codec.routing_only():
            for thread, kind, payload in roots:
                base = re.sub(r":fresh:[0-9a-f]{16}$", "", thread)
                project = base.rsplit(":control:", 1)[0]
                current = f"{project}:control:{revision}"
                if revision and base != current and current in bases:
                    continue
                values = codec.loads_typed((kind, payload)).get("channel_values") or {}
                response = values.get("completed_response") or values.get("response")
                if (
                    not response
                    or values.get("node_status") != "completed"
                    or any(key.startswith("branch:to:") for key in values)
                ):
                    raise ValueError("activation_compaction_pending_checkpoint")


def _compact_activations(source, state, identity, destination, dry_run):
    """Offline repair of legacy activation receipts, independent of retention limits."""
    def strip(row):
        if not isinstance(row, dict):
            return 0
        activation = row.get("activation")
        snapshot = activation.get("state") if isinstance(activation, dict) else None
        count = 0
        if isinstance(snapshot, dict) and "active_model_version" in snapshot and "tasks" in snapshot:
            del activation["state"]
            count = 1
        return count + sum(strip(row.get(k)) for k in ("result", "execution", "execution_result"))

    count = 0
    for key in ("action_records", "event_history", "decisions", "invocations"):
        rows = state.get(key) or []
        count += sum(strip(row) for row in (rows.values() if isinstance(rows, dict) else rows))
    report = dict(state_path=str(source), bytes_before=source.stat().st_size, snapshots=count)
    if not count or dry_run:
        return dict(report, status="dry_run" if count else "noop")

    from filelock import FileLock

    database = source.resolve().parent / "langgraph_lifecycle.sqlite"
    with FileLock(str(database) + ".lock", timeout=10):
        _require_settled_lifecycle(database, source)
        return _save_activations(source, state, identity, destination, report)


def _save_activations(source, state, identity, destination, report):
    folder = Path(destination) if destination else source.parent / "history"
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    backup = folder / f"before_activation_compaction_{stamp}.json.gz"
    with source.open("rb") as src, gzip.open(backup, "xb", compresslevel=1) as stream:
        shutil.copyfileobj(src, stream, 1024 * 1024)
    with gzip.open(backup, "rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != identity[2][0]:
            raise ValueError("activation_backup_verification_failed")
    write_json_if_version(source, state, identity)
    return dict(report, status="compacted", backup_path=str(backup),
                bytes_after=source.stat().st_size)


def archive_state_history(
    state_path: str | Path,
    *,
    keep_recent_events: int = 200,
    keep_recent_decisions: int = 100,
    keep_recent_invocations: int = 100,
    keep_recent_actions: int = 200,
    keep_recent_costs: int = 200,
    destination_dir: str | Path | None = None,
    dry_run: bool = False,
    activations_only: bool = False,
) -> dict[str, Any]:
    """Archive settled historical lists from state.json with SHA256 verification."""
    limits = {
        "keep_recent_events": keep_recent_events,
        "keep_recent_decisions": keep_recent_decisions,
        "keep_recent_invocations": keep_recent_invocations,
        "keep_recent_actions": keep_recent_actions,
        "keep_recent_costs": keep_recent_costs,
    }
    for name, value in limits.items():
        if not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")

    source = Path(state_path)
    if not source.is_file():
        raise FileNotFoundError(f"state file not found: {source}")

    bytes_before = source.stat().st_size
    identity = read_identity(source, strong=True)
    state = read_json(source)
    if not isinstance(state, dict):
        raise ValueError("invalid_state_payload")

    if activations_only:
        return _compact_activations(source, state, identity, destination_dir, dry_run)

    protected_ids = _collect_protected_ids(state)
    archived_records: dict[str, list[Any]] = {}
    kept_records: dict[str, list[Any]] = {}
    archived_counts: dict[str, int] = {}
    kept_counts: dict[str, int] = {}

    for field, limit_key in _ARCHIVE_FIELDS:
        archived, kept = _partition_records(state.get(field), limits[limit_key], protected_ids)
        if archived:
            archived_records[field] = archived
        kept_records[field] = kept
        archived_counts[field] = len(archived)
        kept_counts[field] = len(kept)

    total_archived = sum(archived_counts.values())
    if total_archived == 0:
        return {
            "status": "noop",
            "state_path": str(source),
            "archive_path": None,
            "archived_counts": archived_counts,
            "kept_counts": kept_counts,
            "bytes_before": bytes_before,
            "bytes_after": bytes_before,
        }

    if dry_run:
        return {
            "status": "dry_run",
            "state_path": str(source),
            "archive_path": None,
            "archived_counts": archived_counts,
            "kept_counts": kept_counts,
            "bytes_before": bytes_before,
            "bytes_after": bytes_before,
        }

    now = datetime.now(timezone.utc)
    timestamp = now.strftime("%Y%m%dT%H%M%S%fZ")
    archive_dir = (
        Path(destination_dir) if destination_dir is not None else source.parent / "history"
    )
    archive_dir.mkdir(parents=True, exist_ok=True)
    archive_path = archive_dir / f"state_history_{timestamp}.json"

    archive_payload = {
        "schema_version": 1,
        "archived_at": now.isoformat(),
        "source_state_path": str(source),
        "source_identity": list(identity) if isinstance(identity, tuple) else identity,
        "archived_counts": archived_counts,
        "records": archived_records,
    }
    write_json(archive_path, archive_payload)

    raw_archive = archive_path.read_bytes()
    archive_sha256 = hashlib.sha256(raw_archive).hexdigest()
    verified_payload = json.loads(raw_archive.decode("utf-8"))
    for field, count in archived_counts.items():
        actual = len((verified_payload.get("records") or {}).get(field) or [])
        if actual != count:
            raise ValueError(f"archive_verification_failed:{field}:{actual}!={count}")

    from phase_agent.tools.workflows.compact_action_history import compact_state_history_once

    slimmed_state = deepcopy(state)
    for field, _ in _ARCHIVE_FIELDS:
        if field in slimmed_state or kept_records[field]:
            slimmed_state[field] = kept_records[field]
    compact_state_history_once(slimmed_state)
    slimmed_state.setdefault("history_archives", []).append(
        {
            "archive_path": str(archive_path),
            "sha256": archive_sha256,
            "archived_at": now.isoformat(),
            "archived_counts": archived_counts,
        }
    )

    write_json_if_version(source, slimmed_state, identity)
    bytes_after = source.stat().st_size

    return {
        "status": "archived",
        "state_path": str(source),
        "archive_path": str(archive_path),
        "archive_sha256": archive_sha256,
        "archived_counts": archived_counts,
        "kept_counts": kept_counts,
        "bytes_before": bytes_before,
        "bytes_after": bytes_after,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Archive old settled history from state.json.")
    parser.add_argument("--state", required=True, help="Path to workflow_state/state.json")
    parser.add_argument("--destination", default=None, help="Optional archive output directory")
    parser.add_argument("--keep-events", type=int, default=200)
    parser.add_argument("--keep-decisions", type=int, default=100)
    parser.add_argument("--keep-invocations", type=int, default=100)
    parser.add_argument("--keep-actions", type=int, default=200)
    parser.add_argument("--keep-costs", type=int, default=200)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--activations-only", action="store_true",
                        help="Offline only, after lifecycle requests settle. Remove embedded activation snapshots")
    args = parser.parse_args(argv)
    result = archive_state_history(
        args.state,
        keep_recent_events=args.keep_events,
        keep_recent_decisions=args.keep_decisions,
        keep_recent_invocations=args.keep_invocations,
        keep_recent_actions=args.keep_actions,
        keep_recent_costs=args.keep_costs,
        destination_dir=args.destination,
        dry_run=args.dry_run,
        activations_only=args.activations_only,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
