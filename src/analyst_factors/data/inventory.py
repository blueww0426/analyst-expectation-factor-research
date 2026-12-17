"""Produce local inventory and review documents from the same scan."""

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path


def json_text(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def cell(value) -> str:
    return str(value if value is not None else "").replace("|", "\\|").replace("\n", " ")


def table(headers, rows) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(map(cell, row)) + " |" for row in rows)
    return "\n".join(lines)


def calendar_gaps(months: set[str]) -> list[str]:
    """List entirely unobserved calendar months inside the observed window."""
    if not months:
        return []
    year, month = map(int, min(months).split("-"))
    result = []
    current = min(months)
    end = max(months)
    while current <= end:
        if current not in months:
            result.append(current)
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
        current = f"{year:04d}-{month:02d}"
    return result


def csv_row(item: dict, config: dict) -> dict:
    rule = config["rules"].get(item["code"], {})
    date_field = rule.get("naming_date") or next(iter(rule.get("dates", ())), "")
    dates = item.get("dates", {})
    primary = dates.get(date_field, {})
    notes = list(item["notes"])
    if item.get("malformed"):
        notes.append(f'字段数异常 {item["malformed"]} 行')
    return {
        "dataset_category": item["category"], "dataset_name_cn": rule.get("name", ""),
        "source_table": item["code"], "original_filename": item.get("original_filename", item["path"].name),
        "original_relative_path": item.get("original_relative", item["current"]),
        "standardized_filename": item.get("standardized_filename", Path(item["target"]).name),
        "current_relative_path": item["current"], "planned_relative_path": item["target"],
        "file_format": item["format"], "file_size_bytes": item["bytes"], "modified_time_utc": item["modified"],
        "sha256": item["sha256"], "row_count": item.get("rows"), "column_count": item.get("columns"),
        "date_field": date_field if dates else "", "start_date": primary.get("start", ""), "end_date": primary.get("end", ""),
        "stock_count": item.get("stock_count"), "field_names": json_text(item["fields"]),
        "dictionary_file": item.get("dictionary", ""), "duplicate_status": "；".join(item["duplicates"]),
        "exact_copy_of": item.get("exact_copy_of", ""), "completeness_status": item["status"],
        "planned_action": item["action"], "actual_action": item.get("actual_action", "unchanged_in_scan"), "notes": "；".join(notes),
        "date_ranges": json_text(dates), "text_type_profile": json_text(item.get("profiles", {})),
        "worksheets": json_text(item.get("sheets", [])), "zip_members": json_text(item.get("archive_members", [])),
    }


def date_summary(dates: dict) -> str:
    parts = []
    for field, detail in dates.items():
        start, end = detail.get("start"), detail.get("end")
        period = f"{start} 至 {end}" if start and end else "无完整日期"
        issues = ""
        if detail.get("blank") or detail.get("invalid"):
            issues = f'（空白 {detail.get("blank", 0):,}，无效或日期不完整 {detail.get("invalid", 0):,}）'
        parts.append(f"{field} {period}{issues}")
    return "；".join(parts) or "—"


def aggregate(items: list[dict], config: dict) -> list[dict]:
    groups = defaultdict(list)
    for item in items:
        if item["category"] != "unknown" and item["status"] == "read_ok" and not item.get("exact_copy_of"):
            groups[item["code"]].append(item)
    output = []
    for code, group in sorted(groups.items()):
        rule = config["rules"][code]
        dates = {}
        for field in rule["dates"]:
            observed = [item["dates"][field] for item in group if field in item["dates"]]
            if not observed:
                continue
            dates[field] = {"start": min((value["start"] for value in observed if value["start"]), default=""),
                            "end": max((value["end"] for value in observed if value["end"]), default=""),
                            "blank": sum(value["blank"] for value in observed), "invalid": sum(value["invalid"] for value in observed),
                            "months": set().union(*(set(value["months"]) for value in observed))}
        output.append({"code": code, "rule": rule, "items": group, "dates": dates,
                       "row_count": sum(item["rows"] for item in group),
                       "stock_count": len(set().union(*(item["stocks"] for item in group))),
                       "fields": list(dict.fromkeys(field for item in group for field in item["fields"]))})
    return output


def write_reports(items: list[dict], plan: dict, output: Path, config: dict) -> None:
    """Write a machine-readable manifest and two Chinese review documents."""
    output.mkdir(parents=True, exist_ok=True)
    csv_rows = [csv_row(item, config) for item in items]
    fields = list(csv_rows[0]) if csv_rows else list(csv_row({"code": "", "duplicates": [], "notes": [], "fields": [],
        "path": Path(""), "current": "", "target": "", "format": "", "bytes": 0, "modified": "", "sha256": "",
        "status": "", "action": "", "category": ""}, config))
    with (output / "data_inventory.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(csv_rows)

    overview = aggregate(items, config)
    counts = Counter(item["format"] for item in items)
    exact = [item for item in items if item.get("exact_copy_of")]
    possible = sum(any(reason.startswith("疑似") for reason in item["duplicates"]) for item in items)
    anomalies = sum(item["status"] not in {"read_ok", "dictionary", "supporting_pdf", "archive_crc_ok", "quarantined"} for item in items)
    quarantined = [item for item in items if item["action"] == "quarantine_exact_copy"]
    thresholds = [item for item in items if item.get("rows") == config["download_row_threshold"]]
    total = sum(item["bytes"] for item in items)
    scopes = "、".join(key for key, value in plan["roots"].items() if Path(value).is_dir()) or "当前来源目录无文件"
    summary = (f"本次只读扫描范围为 `{scopes}`。发现 **{len(items)} 个文件，{total:,} 字节**，其中 CSV {counts['csv']} 个、"
               f"Excel {counts['xlsx'] + counts['xls']} 个、TXT {counts['txt']} 个（匹配字段说明 {sum(item['status'] == 'dictionary' for item in items)} 个）、PDF {counts['pdf']} 个、ZIP {counts['zip']} 个。"
               f"确认 {len(overview)} 个数据类别、{len(exact)} 份字节级副本、{possible} 个涉及疑似重叠的文件、{anomalies} 个读取或格式待确认文件。"
               f"有 {len(thresholds)} 个表格文件恰达设定的 {config['download_row_threshold']:,} 行核对阈值。")
    categories = table(["类别", "表代码", "保存目录", "文件数", "记录数合计", "证券数（并集）", "日期覆盖", "字段", "用途与状态"], (
        (group["rule"]["name"], group["code"], "；".join(sorted({str(Path(item["current"]).parent) for item in group["items"]})),
         len(group["items"]), f'{group["row_count"]:,}', group["stock_count"], date_summary(group["dates"]),
         ", ".join(group["fields"]), group["rule"]["purpose"] + "。已获得，初步登记；完整性待审计。") for group in overview))
    missing = table(["数据", "本地状态", "后续核验"], [
        (group["rule"]["name"], "已获得，但候选起始年覆盖不足" if candidate_gap(group) else "已获得，待审计",
         candidate_gap(group) or group["rule"]["purpose"]) for group in overview] + [
        (rule["name"], "尚未发现对应文件", rule["purpose"]) for code, rule in config["rules"].items() if code not in {group["code"] for group in overview}] + [
        (name, "尚未发现独立对应文件", note) for name, note in config["requirements"].items()])
    details = table(["原始路径", "拟保存位置", "字节", "行 × 列", "证券数", "日期", "类型／状态", "处理", "备注"], (
        (item.get("original_relative", item["current"]), item["target"] or (item["current"] if "original_relative" in item else ""), f'{item["bytes"]:,}', f'{item["rows"]:,} × {item["columns"]}' if "rows" in item else "—",
         item.get("stock_count"), date_summary(item.get("dates", {})), f'{item["category"]} / {item["status"]}',
         item["action"], "；".join(item["duplicates"] + item["notes"])) for item in items))
    plan_summary = (f"拟整理 {sum(move['action'] == 'organize' for move in plan['operations'])} 个文件，拟隔离 {len(quarantined)} 份已确认副本"
                    f"（{sum(item['bytes'] for item in quarantined):,} 字节）。移动和隔离预计释放 0 字节。"
                    "版权声明与原订单一同保留；疑似重叠和非字节级等价的批次全部保留。")
    methodology = ("记录数为可读主表各批次行数相加，剔除字节级副本，尚未对跨批次记录去重。证券数为已读取代码的并集。"
                   "日期范围仅统计完整、有效的日期。日期连续并不能确认全市场和订单完整性。")
    (output / "data_inventory.md").write_text("\n\n".join(("# CSMAR 数据资产清单", "## 扫描摘要", summary, methodology,
        "## 数据类别", categories, "## 逐文件与目录预览", details, plan_summary, "## 研究数据需求", missing,
        "机器清单包含修改时间、SHA-256、全部日期字段范围、字典关联、原路径及目标路径。实际操作以移动日志为准。")) + "\n", encoding="utf-8")

    sections = ["# CSMAR 数据获取情况报告", "本地研究交流版。仅包含文件元数据、汇总和本地官方字段中文标签。分享前请确认数据授权。",
                "## 当前已取得的数据", summary, methodology]
    for group in overview:
        rule = group["rule"]
        labels = {field: meaning for item in group["items"] for field, meaning in item.get("labels", {}).items()}
        sections += [f'### {rule["name"]}（`{group["code"]}`）',
                    f'{group["row_count"]:,} 行，涉及 {group["stock_count"]:,} 个证券代码。{date_summary(group["dates"])}。',
                    table(["实际文件", "记录数", "证券数", "日期范围", "问题"], ((item["current"], f'{item["rows"]:,}', item["stock_count"],
                    date_summary(item["dates"]), "；".join(item["notes"])) for item in group["items"])),
                    table(["字段", "本地官方说明中的中文含义"], ((field, labels.get(field, "待确认")) for field in group["fields"]))]
        naming_date = rule.get("naming_date")
        if naming_date in group["dates"]:
            gaps = calendar_gaps(group["dates"][naming_date]["months"])
            sections.append(f'{naming_date} 观测端点之间整月无记录 {len(gaps)} 个。' + ("前 24 个为 " + "、".join(gaps[:24]) + "。" if gaps else ""))
        if group["code"] == "AF_Forecast":
            sections.append(table(["预测文件", "Feps 空白行", "AnanmID 空白行", "AnanmID 非整数字符串行"], (
                (item["path"].name, item["profiles"].get("Feps", {}).get("blank", 0),
                 item["profiles"].get("AnanmID", {}).get("blank", 0), item["profiles"].get("AnanmID", {}).get("other_text", 0))
                for item in group["items"])))
            earlier = {"AF_Forecast.csv", "AF_Forecast(1).csv", "AF_Forecast(2).csv", "AF_Forecast1.csv", "AF_Forecast1(1).csv"}
            available = {item.get("original_filename", item["path"].name) for item in group["items"]}
            sections.append("指定历史文件名中，已发现 " + ("、".join(sorted(earlier & available)) or "无") +
                            "；本地未见 " + ("、".join(sorted(earlier - available)) or "无") + "。约 137,814 行旧批次需以实际下载订单核对。"
                            " 分析师 ID 保留为字符串；其中非整数形式的业务含义待查。")
    sections += ["## 重复、批次及完整性", plan_summary,
                 table(["副本", "主副本", "处置"], ((item["current"], item["exact_copy_of"], item["action"]) for item in exact)) if exact else "未见字节级副本。",
                 table(["批次一", "批次二", "结论", "共同行 / 各自独有行", "共同证券 / 各自独有证券"], (
                    (pair["left"], pair["right"], pair["status"],
                     f'{pair["shared_rows"]:,} / {pair["left_only_rows"]:,} / {pair["right_only_rows"]:,}' if "shared_rows" in pair else "未逐条核对",
                     f'{pair["shared_stocks"]:,} / {pair["left_only_stocks"]:,} / {pair["right_only_stocks"]:,}')
                    for pair in plan["relationships"])),
                 "分析师明细的重叠采用全字段文本行多重集合比较，保留前导零、长 ID 与重复记录数。预测目标期、撰写日和平台发布日期分别统计。尚须核对 CSMAR 订单筛选、导出阈值、按年月和证券拆分的覆盖范围，以及时点可用性。",
                 "## 待补充和可开展的工作", missing,
                 "可以开始数据字典、日期与证券对齐、下载批次和样本覆盖审计。确认收益口径、历史股票范围、可用时间以及交易与财务数据后，再评估因子研究和可执行回测的前置条件。"]
    (output / "data_status_report.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")


def candidate_gap(group: dict) -> str:
    """Compare essential time series against the explicitly provisional 2015 start."""
    if group["code"] not in {"AF_Forecast", "TRD_Dalyr"}:
        return ""
    field = group["rule"]["naming_date"]
    start = group["dates"].get(field, {}).get("start", "")
    if start and start[:4] > "2015":
        return f"{field} 最早为 {start}，候选研究期从 2015 年开始，需核对前段下载。"
    return ""
