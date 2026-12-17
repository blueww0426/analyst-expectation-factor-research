"""SQLite partition and lineage utilities for the local research panel."""

from collections.abc import Iterable
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

from .file_fingerprint import file_sha256
from .panel import FORMAL_FIELDS, PARTITION_ROLES, validate_partition


def open_readonly(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def partition_columns(partition: str) -> tuple[str, ...]:
    return tuple(field.name for field in FORMAL_FIELDS if field.role in PARTITION_ROLES[partition])


def create_partition(path: Path, partition: str) -> sqlite3.Connection:
    columns = []
    for field in FORMAL_FIELDS:
        if field.name not in partition_columns(partition):
            continue
        kind = {"浮点": "REAL", "布尔": "INTEGER", "整数": "INTEGER"}.get(field.type_unit.split("，")[0], "TEXT")
        if field.name == "listing_age":
            kind = "INTEGER"
        columns.append(f"{field.name} {kind}" + (" NOT NULL" if field.role == "主键" else ""))
    conn = sqlite3.connect(path)
    conn.execute(f"CREATE TABLE rows ({', '.join(columns)}, PRIMARY KEY (stock_code, research_month)) WITHOUT ROWID")
    return conn


def insert_partition(conn: sqlite3.Connection, partition: str, rows: Iterable[dict]) -> None:
    """Validate key/columns before bulk insert; SQLite also enforces global uniqueness."""
    rows = list(rows)
    validate_partition(rows, partition, FORMAL_FIELDS)
    columns = partition_columns(partition)
    conn.executemany(f"INSERT INTO rows ({', '.join(columns)}) VALUES ({','.join('?' for _ in columns)})",
                     (tuple(row[col] for col in columns) for row in rows))


def write_json(path: Path, value: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def file_manifest(directory: Path, names: Iterable[str]) -> dict:
    """Collect byte counts and hashes for artifacts actually written."""
    return {name: {"bytes": (directory / name).stat().st_size, "sha256": file_sha256(directory / name)} for name in names}


def assure_files(directory: Path, manifest: dict, names: Iterable[str]) -> None:
    for name in names:
        item = manifest["files"][name]
        path = directory / name
        if path.stat().st_size != item["bytes"] or file_sha256(path) != item["sha256"]:
            raise ValueError(f"生产文件指纹不匹配：{name}")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def current_build(root: Path) -> tuple[Path, dict]:
    identifier = json.loads((root / "current.json").read_text(encoding="utf-8"))["build_id"]
    directory = (root / identifier).resolve()
    if directory.parent != root.resolve():
        raise ValueError("当前构建指针不在输出根目录内")
    manifest = json.loads((directory / "panel_manifest.json").read_text(encoding="utf-8"))
    if manifest["build_id"] != identifier:
        raise ValueError("当前构建指针与面板清单不一致")
    return directory, manifest
