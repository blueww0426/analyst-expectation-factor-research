"""Separate exact duplicates, row relationships and unconfirmed overlap."""

from collections import defaultdict
from itertools import combinations


def asset_id(item: dict) -> str:
    """Identify one physical copy within the scan scope."""
    return f'{item["source"]}/{item["relative"]}'


def compare_assets(items: list[dict], rules: dict) -> list[dict]:
    """Compare source bytes and, when available, multiset row fingerprints."""
    hashes = defaultdict(list)
    tables = defaultdict(list)
    for item in items:
        item["duplicates"] = []
        if item["sha256"] and item["status"] not in {"empty", "read_error", "malformed", "no_rows", "archive_crc_failed", "quarantined"}:
            hashes[item["sha256"]].append(item)
        if item["code"] and item["status"] == "read_ok":
            tables[item["code"]].append(item)
    for group in hashes.values():
        if len(group) < 2:
            continue
        primary = min(group, key=lambda item: (item["source"] != "data/raw", item["source"] == "data/quarantine", item["relative"]))
        for item in group:
            if item is not primary:
                item["exact_copy_of"] = asset_id(primary)
                item["duplicates"].append("F：字段说明字节一致" if item["status"] == "dictionary" else "A：字节一致")

    relationships = []
    for code, group in tables.items():
        for left, right in combinations(group, 2):
            if left["sha256"] == right["sha256"]:
                continue
            relationship = {"code": code, "left": asset_id(left), "right": asset_id(right),
                            "shared_stocks": len(left["stocks"] & right["stocks"]),
                            "left_only_stocks": len(left["stocks"] - right["stocks"]),
                            "right_only_stocks": len(right["stocks"] - left["stocks"])}
            left_dates, right_dates = (item["dates"].get(rules[code].get("naming_date"), {}) for item in (left, right))
            overlap = bool(left_dates.get("start") and right_dates.get("start") and
                           max(left_dates["start"], right_dates["start"]) <= min(left_dates["end"], right_dates["end"]))
            if set(left["fields"]) != set(right["fields"]):
                status = "E：字段版本不同，均保留"
            elif left["fingerprints"] and right["fingerprints"]:
                shared = sum((left["fingerprints"] & right["fingerprints"]).values())
                relationship.update(shared_rows=shared, left_only_rows=left["rows"] - shared, right_only_rows=right["rows"] - shared)
                if shared == left["rows"] == right["rows"]:
                    excel = left.get("sheets") or right.get("sheets") or []
                    if left["format"] != right["format"] and excel:
                        status = ("B：单表逐行等价，保留 Excel 待核验工作簿元数据"
                                  if len(excel) == 1 and not excel[0]["at_sheet_limit"] else "主工作表等价，其他工作表或截断风险待核验")
                    else:
                        status = "逐行等价，保留不同文件来源"
                elif shared == min(left["rows"], right["rows"]):
                    status = "C：较小批次逐行被包含，均保留"
                elif shared:
                    status = "C：部分记录重叠，均保留"
                else:
                    status = "D：逐行无重叠，均保留"
            elif overlap and relationship["shared_stocks"]:
                status = "疑似重叠：日期范围及证券交集存在，未逐条比较"
            else:
                status = "D：日期区间或证券范围分批，均保留"
            relationship["status"] = status
            relationships.append(relationship)
            if status.startswith(("疑似", "C：", "B：", "逐行")):
                for item in (left, right):
                    if status not in item["duplicates"]:
                        item["duplicates"].append(status)
    return relationships
