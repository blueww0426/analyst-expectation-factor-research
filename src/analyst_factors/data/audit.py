"""Stream CSV cells and retain exact row identities in a disposable local database."""

from collections import Counter
import csv
import json
import math
from pathlib import Path
import re
import sqlite3

from .file_fingerprint import file_sha256, row_fingerprint
from .file_scanner import valid_date


SECURITY_CODE = re.compile(r"[0-9]{6}\Z")


def number(value: str) -> float | None:
    """Parse a finite numeric diagnostic, leaving blank and invalid cells missing."""
    try:
        parsed = float(value)
        return parsed if math.isfinite(parsed) else None
    except (ValueError, OverflowError):
        return None


def manifest_rows(project: Path) -> list[dict]:
    """Read validated asset metadata and resolve verified moves from the local journal."""
    from .file_organizer import checked_path

    with (project / "docs/data_inventory.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    journal = project / "data/organization/moves.jsonl"
    history = {}
    if journal.is_file():
        for line in journal.read_text(encoding="utf-8").splitlines():
            move = json.loads(line)
            if move["status"] == "verified":
                history[(f'{move["source_root"]}/{move["source"]}', move["sha256"])] = move
    plan = json.loads((project / "data/organization/plan.json").read_text(encoding="utf-8"))
    roots = {label: Path(path) for label, path in plan["roots"].items()}
    for row in rows:
        original = row["original_relative_path"]
        current = row["current_relative_path"]
        move = history.get((original, row["sha256"]))
        if move:
            current = move["target"]
        if current.startswith("data/quarantine/"):
            row["eligible"] = False
            continue
        label = next((key for key in sorted(roots, key=len, reverse=True) if current.startswith(key + "/")), None)
        if label is None:
            raise ValueError(f"盘点路径不属于已授权来源：{current}")
        path = checked_path(roots[label], current[len(label) + 1:])
        row["resolved"] = path
        row["eligible"] = row["completeness_status"] == "read_ok" and row["file_format"] == "csv" and row["dataset_category"] != "unknown" and not row["exact_copy_of"]
    return rows


def create_table(connection: sqlite3.Connection) -> None:
    """Use a disk-backed ordered index for distinct full rows and candidate keys."""
    connection.execute("DROP TABLE IF EXISTS observations")
    connection.execute("""CREATE TABLE observations (
        code TEXT, suffix TEXT, digest BLOB, n INTEGER, mask INTEGER, valid INTEGER,
        payload TEXT, market TEXT, status TEXT, ret REAL, cap REAL, close REAL, adj REAL,
        PRIMARY KEY (code, suffix, digest)) WITHOUT ROWID""")


def audit_table(connection: sqlite3.Connection, files: list[dict], schema: dict,
                rule: dict, batch_rows: int, daily: bool = False) -> tuple[dict, dict]:
    """Read each active CSV once and index full-row SHA-256 fingerprints on disk."""
    if len(files) >= 63:
        raise ValueError("单表实际 CSV 数量过多，超出当前批次交集位图容量")
    create_table(connection)
    summary = {"rows": 0, "columns": {}, "files": [], "malformed": 0, "quality": Counter()}
    present_fields = {}
    missing = Counter()
    invalid_dates = Counter()
    invalid_numbers = Counter()
    write = """INSERT INTO observations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(code,suffix,digest) DO UPDATE SET n=n+1,mask=mask|excluded.mask"""
    for file_index, entry in enumerate(files):
        path = entry["resolved"]
        start_stat = path.stat()
        if start_stat.st_size != int(entry["file_size_bytes"]) or file_sha256(path) != entry["sha256"]:
            raise ValueError(f"盘点后文件指纹发生变化：{path.name}")
        encoding = "utf-8-sig"
        try:
            with path.open(encoding=encoding) as prefix:
                prefix.read(65536)
        except UnicodeDecodeError:
            encoding = "gb18030"
        with path.open(encoding=encoding, newline="") as stream:
            reader = csv.reader(stream, strict=True)
            fields = next(reader)
            if fields != json.loads(entry["field_names"]):
                raise ValueError(f"盘点后表头发生变化：{path.name}")
            indexes = {field: index for index, field in enumerate(fields)}
            key_names = [field for field in schema["key"] if field != schema["code"]]
            code_index = indexes[schema["code"]]
            key_index = [indexes[field] for field in key_names]
            order = sorted(range(len(fields)), key=fields.__getitem__)
            signature = tuple(sorted(fields))
            present_fields.setdefault(signature, len(present_fields))
            date_indexes = [(field, indexes[field]) for field in rule["dates"] if field in indexes]
            numeric_indexes = [(field, indexes[field]) for field in schema.get("numeric", []) if field in indexes]
            batches = []
            row_count = malformed = 0
            mask = 1 << file_index
            for values in reader:
                if not values:
                    continue
                row_count += 1
                if len(values) != len(fields):
                    malformed += 1
                    continue
                for field, value in zip(fields, values):
                    if not value.strip():
                        missing[field] += 1
                for field, position in date_indexes:
                    value = values[position]
                    if value.strip() and not valid_date(value):
                        invalid_dates[field] += 1
                parsed = {}
                for field, position in numeric_indexes:
                    value = values[position]
                    parsed[field] = number(value)
                    if value.strip() and parsed[field] is None:
                        invalid_numbers[field] += 1
                code = values[code_index]
                suffix = values[key_index[0]] if len(key_index) == 1 else json.dumps([values[index] for index in key_index], ensure_ascii=False, separators=(",", ":"))
                valid = bool(SECURITY_CODE.fullmatch(code)) and all(
                    (valid_date(values[position]) if field in rule["dates"] else values[position].strip())
                    for field, position in zip(key_names, key_index))
                digest = row_fingerprint(signature + tuple(values[index] for index in order))
                if daily:
                    market, status = (values[indexes[field]] for field in ("Markettype", "Trdsta"))
                    opening, high, low, close = (parsed[field] for field in ("Opnprc", "Hiprc", "Loprc", "Clsprc"))
                    if any(value is not None and value <= 0 for value in (opening, high, low, close)):
                        summary["quality"]["nonpositive_ohlc"] += 1
                    if None not in (opening, high, low, close) and (low > min(opening, close) or high < max(opening, close)):
                        summary["quality"]["ohlc_order"] += 1
                    if any(parsed[field] is not None and parsed[field] < 0 for field in ("Dnshrtrd", "Dnvaltrd", "Dsmvtll", "Dsmvosd")):
                        summary["quality"]["negative_turnover_or_cap"] += 1
                    batches.append((code, suffix, digest, 1, mask, valid, None, market, status,
                                    parsed["Dretwd"], parsed["Dsmvtll"], close, parsed["Adjprcwd"]))
                else:
                    batches.append((code, suffix, digest, 1, mask, valid,
                                    json.dumps(dict(zip(fields, values)), ensure_ascii=False, separators=(",", ":")),
                                    None, None, None, None, None, None))
                if len(batches) >= batch_rows:
                    connection.executemany(write, batches)
                    batches.clear()
            connection.executemany(write, batches)
        end_stat = path.stat()
        if (start_stat.st_mtime_ns, start_stat.st_size) != (end_stat.st_mtime_ns, end_stat.st_size) or row_count != int(entry["row_count"]):
            raise ValueError(f"盘点后文件发生变化：{path.name}")
        summary["files"].append({"original": entry["original_relative_path"], "file": path.name, "rows": row_count,
                                 "bytes": start_stat.st_size, "sha256": entry["sha256"], "malformed": malformed,
                                 "ranges": json.loads(entry["date_ranges"])})
        summary["rows"] += row_count
        summary["malformed"] += malformed
        for field in fields:
            column = summary["columns"].setdefault(field, {"rows_with_field": 0})
            column["rows_with_field"] += row_count - malformed
        connection.commit()
        print(f"Audited {entry['source_table']} batch {file_index + 1}/{len(files)} ({row_count:,} rows)", flush=True)

    for field, column in summary["columns"].items():
        column.update(missing=missing[field], invalid_dates=invalid_dates[field], invalid_numeric=invalid_numbers[field])
    summary["field_versions"] = [list(signature) for signature in present_fields]
    summary["distinct_rows"], summary["invalid_key_rows"] = connection.execute(
        "SELECT count(*), coalesce(sum(CASE WHEN valid=0 THEN n ELSE 0 END),0) FROM observations").fetchone()
    patterns = dict(connection.execute("SELECT mask,count(*) FROM observations GROUP BY mask"))
    summary["shared_distinct_rows"] = sum(count for mask, count in patterns.items() if mask.bit_count() > 1)
    summary["relationships"] = [
        {"left": left, "right": right, "shared_distinct": sum(count for mask, count in patterns.items() if mask & (1<<left) and mask & (1<<right)),
         "left_distinct": sum(count for mask, count in patterns.items() if mask & (1<<left)),
         "right_distinct": sum(count for mask, count in patterns.items() if mask & (1<<right))}
        for left in range(len(files)) for right in range(left + 1, len(files))]
    return summary, patterns
