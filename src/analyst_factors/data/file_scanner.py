"""Read local assets and compute metadata without writing source files."""

from collections import Counter
import csv
from datetime import date, datetime, timezone
from functools import lru_cache
from pathlib import Path
import re
from zipfile import ZipFile

from .file_classifier import matching_dictionary, read_dictionary, table_code
from .file_fingerprint import file_sha256, row_fingerprint


@lru_cache(maxsize=65536)
def valid_date(value: str) -> str:
    """Return a complete ISO date, excluding partial or invalid dates."""
    text = value.strip()
    if len(text) == 8 and text.isascii() and text.isdigit():
        text = f"{text[:4]}-{text[4:6]}-{text[6:]}"
    if len(text) != 10 or text[4] != "-" or text[7] != "-":
        return ""
    try:
        return date.fromisoformat(text).isoformat()
    except ValueError:
        return ""


def column_profile(value: str) -> str:
    """Describe the lexical form of a CSV value without changing identifiers."""
    if not value:
        return "blank"
    if re.fullmatch(r"[+-]?[0-9]+", value):
        return "integer_text"
    if re.fullmatch(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", value):
        return "numeric_text"
    return "other_text"


def analyze_rows(rows, rule: dict, compare: bool) -> dict:
    """Stream a single rectangular table and summarize coverage and row shapes."""
    fields = list(next(rows, ()))
    if not fields or any(not field for field in fields) or len(set(fields)) != len(fields):
        raise ValueError("表头为空或字段重复")
    date_fields = {field: fields.index(field) for field in rule.get("dates", []) if field in fields}
    observed = {field: set() for field in date_fields}
    invalid = Counter()
    blank = Counter()
    security = rule.get("security")
    security_index = fields.index(security) if security in fields else None
    stocks = set()
    profiles = {field: Counter() for field in ("Stkcd", "ReportID", "AnanmID", "Feps") if compare and field in fields}
    profile_indexes = [(fields.index(field), counts) for field, counts in profiles.items()]
    order = sorted(range(len(fields)), key=fields.__getitem__)
    fingerprints = Counter()
    count = malformed = 0
    for row in rows:
        if not row:
            continue
        count += 1
        if len(row) != len(fields):
            malformed += 1
            continue
        if security_index is not None and row[security_index].strip():
            stocks.add(row[security_index])
        for field, index in date_fields.items():
            raw = row[index].strip()
            parsed = valid_date(raw)
            if parsed:
                observed[field].add(parsed)
            elif raw:
                invalid[field] += 1
            else:
                blank[field] += 1
        for index, counts in profile_indexes:
            counts[column_profile(row[index])] += 1
        if compare:
            fingerprints[row_fingerprint(tuple(row[index] for index in order))] += 1
    dates = {}
    for field, values in observed.items():
        dates[field] = {"start": min(values, default=""), "end": max(values, default=""),
                        "invalid": invalid[field], "blank": blank[field],
                        "months": sorted({value[:7] for value in values})}
    return {"fields": fields, "rows": count, "columns": len(fields), "malformed": malformed,
            "dates": dates, "stocks": stocks, "stock_count": len(stocks) if security_index is not None else None,
            "profiles": profiles, "fingerprints": fingerprints}


def read_csv(path: Path, rule: dict, compare: bool) -> dict:
    """Parse exported CSV cells as exact strings, including codes and long IDs."""
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            with path.open(encoding=encoding, newline="") as stream:
                return analyze_rows(csv.reader(stream, strict=True), rule, compare)
        except UnicodeDecodeError:
            continue
    raise ValueError("无法解码 CSV")


def read_excel(path: Path, rule: dict) -> dict:
    """Read all worksheets using an optional installed Excel reader."""
    def cell_text(value):
        if value is None:
            return ""
        if isinstance(value, datetime) and value.time() == datetime.min.time():
            return value.date().isoformat()
        return str(value)

    def read_sheets(sheets):
        result = []
        for name, max_rows, rows in sheets:
            stats = analyze_rows((tuple(map(cell_text, row)) for row in rows), rule, True)
            stats["name"] = name
            stats["at_sheet_limit"] = stats["rows"] + 1 >= max_rows
            result.append(stats)
        if not result:
            raise ValueError("没有可读取的工作表")
        primary = {**result[0]}
        primary["sheets"] = [{key: item[key] for key in ("name", "rows", "columns", "fields", "dates", "stock_count", "at_sheet_limit")} for item in result]
        return primary

    if path.suffix.lower() == ".xls":
        import xlrd

        workbook = xlrd.open_workbook(str(path), on_demand=True)
        try:
            return read_sheets((sheet.name, 65536, (sheet.row_values(index) for index in range(sheet.nrows)))
                               for sheet in workbook.sheets())
        finally:
            workbook.release_resources()

    from openpyxl import load_workbook

    workbook = load_workbook(path, read_only=True, data_only=False, keep_links=False)
    try:
        return read_sheets((sheet.title, 1048576, sheet.values) for sheet in workbook.worksheets)
    finally:
        workbook.close()


def discover(sources: dict[str, Path], ignores: list[str]) -> list[dict]:
    """Enumerate regular files under authorized roots without following reparse points."""
    result = []
    for source, root in sources.items():
        if not root.is_dir():
            continue
        for folder, directories, filenames in root.walk(follow_symlinks=False):
            directories[:] = sorted(name for name in directories if not (folder / name).is_symlink()
                                    and not (folder / name).is_junction())
            for name in sorted(filenames):
                path = folder / name
                if path.is_symlink() or not path.is_file():
                    continue
                stat = path.stat()
                result.append({"source": source, "relative": path.relative_to(root).as_posix(),
                               "path": path, "format": path.suffix.lower().lstrip("."),
                               "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
                               "modified": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
                               "status": "temporary" if path.suffix.lower() in ignores or name.startswith("~$") else "pending",
                               "sha256": "", "code": "", "category": "unknown", "fields": [], "notes": []})
    return result


def scan(sources: dict[str, Path], config: dict) -> list[dict]:
    """Fingerprint stable files, then match data headers to official descriptions."""
    rules = config["rules"]
    records = discover(sources, config["ignore_suffixes"])
    dictionaries = []
    excel_codes = {table_code(item["path"].name, rules) for item in records if item["format"] in {"xlsx", "xls"}}
    for item in records:
        if item["status"] == "temporary":
            continue
        path = item["path"]
        item["code"] = table_code(path.name, rules)
        try:
            item["sha256"] = file_sha256(path)
            if item["source"] == config["quarantine_directory"]:
                item["status"] = "quarantined"
                continue
            if not item["bytes"]:
                item["status"] = "empty"
            elif item["format"] == "txt" and item["code"] and ("[des]" in path.name.lower() or "_dictionary" in path.name):
                item["labels"] = read_dictionary(path)
                item["fields"] = list(item["labels"])
                if not set(rules[item["code"]]["required"]).issubset(item["fields"]):
                    raise ValueError("字段说明与已知表签名不匹配")
                item["category"] = rules[item["code"]]["category"]
                item["status"] = "dictionary"
                dictionaries.append(item)
        except (OSError, ValueError) as error:
            item["status"] = "read_error"
            item["notes"].append(type(error).__name__)

    for item in records:
        if item["status"] != "pending":
            continue
        path, code, kind = item["path"], item["code"], item["format"]
        rule = rules.get(code, {})
        try:
            if kind in {"csv", "xlsx", "xls"}:
                compare = code in config["row_comparison_tables"] or code in excel_codes
                stats = read_csv(path, rule, compare) if kind == "csv" else read_excel(path, rule)
                item.update(stats)
                dictionary = matching_dictionary(item["fields"], [entry for entry in dictionaries if entry["code"] == code],
                                                 item["source"], item["relative"])
                if rule and set(rule["required"]).issubset(item["fields"]) and dictionary:
                    item["category"] = rule["category"]
                    item["dictionary"] = f'{dictionary["source"]}/{dictionary["relative"]}'
                    item["labels"] = dictionary["labels"]
                item["status"] = "malformed" if item["malformed"] else "read_ok" if item["rows"] else "no_rows"
                if item["rows"] == config["download_row_threshold"]:
                    item["notes"].append("记录数恰达设定阈值，需核对下载上限与订单筛选条件")
                if item.get("sheets") and any(sheet["at_sheet_limit"] for sheet in item["sheets"]):
                    item["notes"].append("达到 Excel 工作表容量，可能被截断")
                if not dictionary:
                    item["notes"].append("缺少可明确配对的官方字段说明")
            elif kind == "zip":
                with ZipFile(path) as archive:
                    item["archive_members"] = [{"name": entry.filename, "bytes": entry.file_size, "crc32": f"{entry.CRC:08x}"}
                                               for entry in archive.infolist() if not entry.is_dir()]
                    item["status"] = "archive_crc_failed" if archive.testzip() else "archive_crc_ok"
                    item["notes"].append("保留 ZIP，成员尚未与外部副本逐个核验")
            else:
                item["status"] = "supporting_pdf" if kind == "pdf" else "unknown_format"
        except (OSError, ValueError, csv.Error, ImportError, RuntimeError) as error:
            item["status"] = "read_error"
            item["notes"].append(type(error).__name__)
        except Exception as error:
            if kind not in {"xlsx", "xls", "zip"}:
                raise
            item["status"] = "read_error"
            item["notes"].append(type(error).__name__)

    for item in records:
        try:
            stat = item["path"].stat()
            stable = (item["bytes"], item["mtime_ns"]) == (stat.st_size, stat.st_mtime_ns)
        except OSError:
            stable = False
        if not stable:
            item["sha256"] = ""
            item["status"] = "changed_during_scan"
            item["notes"].append("扫描期间文件发生变化，需重扫")
    return records
