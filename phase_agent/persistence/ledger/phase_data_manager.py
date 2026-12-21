"""Branch、具体结构与计算历史台账；结构算法拆分在其他四个文件。"""

from __future__ import annotations

import hashlib
import json
import math
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
from typing import Any, ClassVar

from phase_agent.science.structures.boundary_utils import (
    compact_json,
    det_H,
    json_safe,
    normalize_H,
    normalize_fraction,
    validate_boundary,
)


class PhaseDataManager:
    """只负责稳定编号、台账、计算结果和保存加载。"""

    SCHEMA_VERSION: ClassVar[int] = 2
    STAGES: ClassVar[tuple[str, ...]] = (
        "simple_check",
        "relax_and_feature",
        "deep_search",
        "dft_single_point",
        "dft_relax",
    )
    STAGE_LABELS: ClassVar[dict[str, str]] = {
        "simple_check": "简单检查",
        "relax_and_feature": "弛豫+特征识别",
        "deep_search": "深度搜索",
        "dft_single_point": "DFT 单点能",
        "dft_relax": "DFT 弛豫",
    }

    def __init__(
        self, boundary: dict[str, Any], system_config: dict[str, Any] | None = None
    ) -> None:
        system_config = deepcopy(system_config) if system_config is not None else None
        space = (system_config or {}).get("configuration_space") or {}
        if (space.get("roles") or {}).get("T") == "fixed":
            schema = (system_config.get("branch_schema") or {}).get("fields")
            if schema == ["P", "H", "x", "T"]:
                system_config["branch_schema"]["fields"] = ["P", "H", "x"]
        workflow = (system_config or {}).get("calculation_workflow", {})
        stage_specs = workflow.get("stages") or [
            {"name": name, "label": self.STAGE_LABELS[name]} for name in self.STAGES
        ]
        self.stages = tuple(item["name"] for item in stage_specs)
        self.stage_labels = {item["name"]: item.get("label", item["name"]) for item in stage_specs}
        self.data: dict[str, Any] = {
            "schema_version": self.SCHEMA_VERSION,
            "boundary": validate_boundary(boundary),
            "system_config": json_safe(system_config),
            "branches": {},
            "structures": {},
        }

    @property
    def boundary(self) -> dict[str, Any]:
        return self.data["boundary"]

    def add_branch(
        self,
        *,
        P: str,
        H: Any,
        x: int | float | str | Fraction,
        T: Any,
        composition: Any = None,
    ) -> str:
        key = {
            "P": str(P).upper(),
            "H": normalize_H(H),
            "x": normalize_fraction(x),
            "T": json_safe(T),
        }
        return self.add_branch_record(key, composition=composition)

    def add_branch_record(self, parameters: dict[str, Any], *, composition: Any = None) -> str:
        """按体系配置中的 branch 字段登记；默认仍为 P/H/x/T。"""
        schema = ((self.data.get("system_config") or {}).get("branch_schema") or {}).get(
            "fields", ["P", "H", "x", "T"]
        )
        missing = set(schema) - parameters.keys()
        if missing:
            raise ValueError(f"branch 参数缺少字段：{sorted(missing)}")
        key = {name: json_safe(parameters[name]) for name in schema}
        branch_id = _stable_id("B", key)
        branches = self.data["branches"]
        if branch_id not in branches:
            branches[branch_id] = {
                "branch_id": branch_id,
                **key,
                **(
                    {"T": json_safe(parameters["T"])}
                    if "T" in parameters and "T" not in key
                    else {}
                ),
                "det_H": det_H(key["H"]) if "H" in key else None,
                "composition": json_safe(composition),
                "structure_ids": [],
            }
        else:
            existing = {name: branches[branch_id][name] for name in schema}
            if existing != key:
                raise RuntimeError(f"branch 编号冲突：{branch_id}")
            if "T" in parameters and "T" not in schema:
                old_T = branches[branch_id].get("T")
                new_T = json_safe(parameters["T"])
                if old_T is not None and old_T != new_T:
                    raise ValueError("固定 T 与已有 branch 的母结构占位不一致")
                branches[branch_id].setdefault("T", new_T)
            _fill_if_missing(branches[branch_id], "composition", composition)
        return branch_id

    def identify_branch(
        self,
        structure: Any,
        *,
        phase_references: dict[str, Any],
        register: bool = True,
        **options: Any,
    ) -> dict[str, Any]:
        """兼容入口；核心识别逻辑在 branch_identifier.py。"""
        from phase_agent.science.structures.identify_branch import identify_branch_parameters

        result = identify_branch_parameters(
            structure, self.boundary, phase_references=phase_references, **options
        )
        result["branch_id"] = (
            self.add_branch(
                P=result["P"],
                H=result["H"],
                x=result["x"],
                T=result["T"],
                composition=result["composition"],
            )
            if register
            else None
        )
        return result

    def generate_branch_structure(self, **parameters: Any) -> Any:
        """兼容入口；核心生成逻辑在 structure_generator.py。"""
        from phase_agent.science.structures.generate_branch_structure import (
            generate_branch_structure,
        )

        return generate_branch_structure(self.boundary, **parameters)

    def add_structure(
        self,
        *,
        branch_id: str,
        arrangement: Any,
        composition: Any = None,
        source_path: str | Path | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        branch = self._get_branch(branch_id)
        arrangement = json_safe(arrangement)
        structure_id = _stable_id("S", {"branch_id": branch_id, "arrangement": arrangement})
        structures = self.data["structures"]
        if structure_id not in structures:
            structures[structure_id] = {
                "structure_id": structure_id,
                "branch_id": branch_id,
                "arrangement": arrangement,
                "composition": json_safe(composition)
                if composition is not None
                else branch["composition"],
                "source_path": str(source_path) if source_path is not None else None,
                "metadata": json_safe(metadata),
                "config_features": None,
                "stage_history": {stage: [] for stage in self.stages},
            }
            branch["structure_ids"].append(structure_id)
            branch["structure_ids"].sort()
        else:
            structure = structures[structure_id]
            _fill_if_missing(structure, "composition", composition)
            _fill_if_missing(structure, "source_path", source_path)
            _fill_if_missing(structure, "metadata", metadata)
        # A human review can remove active branch membership while preserving
        # history. A subsequently rediscovered structure may register again.
        if structure_id not in branch["structure_ids"]:
            branch["structure_ids"].append(structure_id)
            branch["structure_ids"].sort()
        return structure_id

    def record_result(
        self,
        *,
        structure_id: str,
        stage: str,
        converged: bool | None = None,
        convergence_info: dict[str, Any] | None = None,
        mlip_name: str | None = None,
        mlip_version: str | None = None,
        mlip_relax_version: str | None = None,
        mlip_energy: float | None = None,
        dft_code: str | None = None,
        dft_version: str | None = None,
        dft_settings: dict[str, Any] | None = None,
        dft_energy: float | None = None,
        energy_unit: str | None = None,
        ehull: float | None = None,
        ehull_unit: str | None = None,
        hull_reference_version: str | None = None,
        result_path: str | Path | None = None,
        recorded_at: str | None = None,
        notes: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        structure = self._get_structure(structure_id)
        stage = self._normalize_stage(stage)
        result = {
            "stage": stage,
            "stage_label": self.stage_labels[stage],
            "converged": converged,
            "convergence_info": json_safe(convergence_info),
            "mlip_name": mlip_name,
            "mlip_version": mlip_version,
            "mlip_relax_version": mlip_relax_version,
            "mlip_energy": _finite(mlip_energy, "mlip_energy"),
            "dft_code": dft_code,
            "dft_version": dft_version,
            "dft_settings": json_safe(dft_settings),
            "dft_energy": _finite(dft_energy, "dft_energy"),
            "energy_unit": energy_unit,
            "ehull": _finite(ehull, "ehull"),
            "ehull_unit": ehull_unit,
            "hull_reference_version": hull_reference_version,
            "result_path": str(result_path) if result_path is not None else None,
            "recorded_at": recorded_at,
            "notes": notes,
            "metadata": json_safe(metadata),
        }
        result_id = _stable_id("R", {"structure_id": structure_id, **result})
        result["result_id"] = result_id
        history = structure["stage_history"][stage]
        if not any(item["result_id"] == result_id for item in history):
            history.append(result)
        return result_id

    def branch_table(self) -> list[dict[str, Any]]:
        from phase_agent.persistence.ledger.coverage_report import branch_table

        return branch_table(self.data)

    def structure_table(self) -> list[dict[str, Any]]:
        from phase_agent.persistence.ledger.coverage_report import structure_table

        return structure_table(self.data, self.stages, self.stage_labels)

    def coverage(self) -> list[dict[str, Any]]:
        from phase_agent.persistence.ledger.coverage_report import coverage

        return coverage(self.data, self.stages, self.stage_labels)

    def save_coverage_csv(self, path: str | Path) -> Path:
        from phase_agent.persistence.ledger.coverage_report import save_coverage_csv

        return save_coverage_csv(self.coverage(), path)

    def save(self, path: str | Path, *, _lock_held: bool = False) -> Path:
        from contextlib import nullcontext
        from filelock import FileLock
        from uuid import uuid4

        output = Path(path).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        lock = nullcontext() if _lock_held else FileLock(str(output) + ".lock", timeout=30)
        with lock:
            bound_path = getattr(self, "_ledger_path", None)
            try:
                current = _ledger_identity(output)
            except FileNotFoundError:
                current = None
            if bound_path != str(output) and current is not None:
                raise ValueError("ledger_existing_target_requires_load")
            # Compute the baseline before committing. A digest failure must leave
            # the previous file and the manager's saved identity intact.
            data_digest = _data_digest(self.data)
            if bound_path == str(output):
                if current != getattr(self, "_ledger_identity", None):
                    # A long-lived handler may have adopted an externally
                    # refreshed ``manager.data`` (for example after a child
                    # process restart) without updating the private identity
                    # fields.  Accept that state only when it is byte-for-byte
                    # equivalent in content to the current ledger; otherwise
                    # preserve the stale-writer guard.
                    try:
                        disk_data = json.loads(output.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        disk_data = None
                    if disk_data is None or _data_digest(disk_data) != data_digest:
                        raise ValueError("ledger_changed_since_load")
            temporary = output.with_name(f"{output.name}.{uuid4().hex}.tmp")
            try:
                with temporary.open("w", encoding="utf-8") as stream:
                    json.dump(self.data, stream, ensure_ascii=False, indent=2, sort_keys=True)
                    stream.write("\n")
                try:
                    before_replace = _ledger_identity(output)
                except FileNotFoundError:
                    before_replace = None
                if before_replace != current:
                    raise ValueError("ledger_changed_during_save")
                temporary.replace(output)
            finally:
                temporary.unlink(missing_ok=True)
            self._ledger_path = str(output)
            self._ledger_identity = _ledger_identity(output)
            self._ledger_data_digest = data_digest
        return output

    @classmethod
    def load(cls, path: str | Path) -> PhaseDataManager:
        before = _ledger_identity(path)
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if _ledger_identity(path) != before:
            raise ValueError("ledger_changed_during_load")
        if data.get("schema_version") != cls.SCHEMA_VERSION:
            raise ValueError(f"不支持的 schema_version：{data.get('schema_version')!r}")
        manager = cls(data["boundary"], system_config=data.get("system_config"))
        manager.data = data
        manager._validate_loaded_data()
        manager._ledger_path = str(Path(path).resolve())
        manager._ledger_identity = before
        manager._ledger_data_digest = _data_digest(manager.data)
        return manager

    def extract_config_features(self, structure_id: str) -> dict[str, Any]:
        self._get_structure(structure_id)
        raise NotImplementedError("自动构型特征尚未实现")

    def find_duplicates(self) -> list[list[str]]:
        raise NotImplementedError("结构去重尚未实现")

    def _get_branch(self, branch_id: str) -> dict[str, Any]:
        try:
            return self.data["branches"][branch_id]
        except KeyError as error:
            raise KeyError(f"未知 branch：{branch_id}") from error

    def _get_structure(self, structure_id: str) -> dict[str, Any]:
        try:
            return self.data["structures"][structure_id]
        except KeyError as error:
            raise KeyError(f"未知结构：{structure_id}") from error

    def _normalize_stage(self, stage: str) -> str:
        aliases = {
            **{item: item for item in self.stages},
            **{label: key for key, label in self.stage_labels.items()},
        }
        if stage not in aliases:
            raise ValueError(f"未知阶段 {stage!r}")
        return aliases[stage]

    def _validate_loaded_data(self) -> None:
        for branch in self.data["branches"].values():
            branch.setdefault("det_H", det_H(branch["H"]) if "H" in branch else None)
        for structure in self.data["structures"].values():
            self._get_branch(structure["branch_id"])
            structure.setdefault("config_features", None)
            for stage in self.stages:
                structure["stage_history"].setdefault(stage, [])


def _stable_id(prefix: str, payload: Any) -> str:
    digest = hashlib.sha256(compact_json(payload).encode("utf-8")).hexdigest()[:12]
    return f"{prefix}-{digest}"


def _finite(value: float | None, name: str) -> float | None:
    if value is None:
        return None
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} 必须是有限数值")
    return number


def _fill_if_missing(record: dict[str, Any], field: str, value: Any) -> None:
    if record.get(field) is None and value is not None:
        record[field] = json_safe(value)


def _ledger_identity(path):
    source = Path(path)
    before = source.stat()
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    after = source.stat()

    def metadata(stat):
        return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)

    if metadata(before) != metadata(after):
        raise ValueError("ledger_changed_during_identity")
    from phase_agent.runtime.turn_process import record_read_metric

    record_read_metric("ledger_file_validation", bytes_read=after.st_size)
    return (*metadata(after), digest.hexdigest())


def _data_digest(data):
    from time import perf_counter
    from phase_agent.runtime.turn_process import record_read_metric, record_timing

    started = perf_counter()
    encoded_bytes = 0
    digest = hashlib.sha256()
    encoder = json.JSONEncoder(ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    def chunks(value, depth=0):
        # Stream the root and its tables. Use the fast encoder for one record at
        # a time, preserving the same canonical bytes as JSONEncoder.iterencode.
        if depth == 2:
            yield encoder.encode(value)
        elif isinstance(value, dict) and all(isinstance(key, str) for key in value):
            yield "{"
            for index, key in enumerate(sorted(value)):
                if index:
                    yield ","
                yield encoder.encode(key)
                yield ":"
                yield from chunks(value[key], depth + 1)
            yield "}"
        elif isinstance(value, (list, tuple)):
            yield "["
            for index, item in enumerate(value):
                if index:
                    yield ","
                yield from chunks(item, depth + 1)
            yield "]"
        else:
            yield from encoder.iterencode(value)

    for chunk in chunks(data):
        encoded = chunk.encode("utf-8")
        encoded_bytes += len(encoded)
        digest.update(encoded)
    record_read_metric("ledger_object_digest", bytes_read=encoded_bytes)
    record_timing("ledger_object_digest", perf_counter() - started, category="processing")
    return digest.hexdigest()


def refresh_if_changed(manager, path):
    """Refresh an externally replaced ledger only if local data still match its baseline.

    Caller holds the project lifecycle lock. A conflict must be resolved by the caller.
    """
    identity = _ledger_identity(path)
    baseline = getattr(manager, "_ledger_identity", None)
    if baseline == identity:
        return False
    previous_digest = getattr(manager, "_ledger_data_digest", None)
    if previous_digest is None or _data_digest(manager.data) != previous_digest:
        raise ValueError("ledger_memory_changed_requires_reconciliation")
    fresh = PhaseDataManager.load(path)
    if manager.boundary != fresh.boundary:
        raise ValueError("ledger_boundary_changed_requires_reconciliation")
    if _ledger_identity(path) != fresh._ledger_identity:
        raise ValueError("ledger_changed_during_refresh")
    manager.data = fresh.data
    manager._ledger_path = fresh._ledger_path
    manager._ledger_identity = fresh._ledger_identity
    manager._ledger_data_digest = fresh._ledger_data_digest
    return True
