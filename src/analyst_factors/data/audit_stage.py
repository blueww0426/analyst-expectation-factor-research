"""Dispatch Stage 02-D from an inventory snapshot, then save aggregate evidence."""

from collections import defaultdict
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from .audit import audit_table, manifest_rows
from .coverage import cross_table, summarize_quotes, summarize_small


def run(project: Path) -> None:
    """Run the configured audit, including exact duplicates and the temporal join diagnostics."""
    config = json.loads((project / "configs/data_organization.yaml").read_text(encoding="utf-8"))
    schema = json.loads((project / "configs/data_schema.yaml").read_text(encoding="utf-8"))
    data = manifest_rows(project)
    grouped = defaultdict(list)
    for asset in data:
        if asset["eligible"]:
            grouped[asset["source_table"]].append(asset)
    if not grouped:
        raise ValueError("未找到经过盘点且符合审计条件的 CSV")
    context = {"codes": {}, "dates": {}, "forecast_publish_year": defaultdict(set),
               "industry": defaultdict(lambda: defaultdict(lambda: defaultdict(set))), "terminations": defaultdict(set)}
    diagnostics = schema["diagnostics"]
    output = project / "data/audit"
    output.mkdir(parents=True, exist_ok=True)
    snapshot = project / "data/organization/pre_apply_inventory.csv"
    threshold_assets = {item["original_relative_path"]: item for item in data}
    if snapshot.is_file():
        with snapshot.open(encoding="utf-8-sig", newline="") as stream:
            for item in csv.DictReader(stream):
                current = threshold_assets.get(item["original_relative_path"])
                if current and current["sha256"] == item["sha256"] and not current["row_count"]:
                    threshold_assets[item["original_relative_path"]] = item
    results = {"time_utc": datetime.now(timezone.utc).isoformat(), "tables": {},
               "asset_count": len(data), "asset_bytes": sum(int(item["file_size_bytes"]) for item in data),
               "supporting_orders": sorted({item["original_relative_path"].split("/")[1] for item in data
                                            if len(item["original_relative_path"].split("/")) > 2 and item["original_relative_path"].startswith("desktop/")}),
               "threshold_files": [{"original": item["original_relative_path"], "table": item["source_table"],
                                    "exact_copy_of": item["exact_copy_of"]} for item in threshold_assets.values()
                                   if item["row_count"] == str(config["download_row_threshold"])],
               "diagnostics": diagnostics}
    with TemporaryDirectory(prefix="scratch-", dir=output) as directory:
        connection = sqlite3.connect(Path(directory) / "observations.sqlite3")
        try:
            connection.execute("PRAGMA journal_mode=OFF")
            connection.execute("PRAGMA synchronous=OFF")
            connection.execute("PRAGMA temp_store=FILE")
            connection.execute("PRAGMA cache_size=-98304")
            for code, definition in schema["tables"].items():
                if code not in grouped:
                    continue
                daily = code == "TRD_Dalyr"
                summary, _ = audit_table(connection, grouped[code], definition, config["rules"][code],
                                         diagnostics["batch_rows"], daily)
                if daily:
                    summarize_quotes(connection, diagnostics, summary, context)
                else:
                    summarize_small(connection, code, definition, diagnostics, summary, context)
                results["tables"][code] = summary
                print(f"Summarized {code}: {summary['distinct_rows']:,} distinct records", flush=True)
        finally:
            connection.close()
    results["cross_table"] = cross_table(context)
    result_path = output / "results.json"
    temporary = output / "results.json.tmp"
    temporary.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(result_path)

    from .audit_report import write_validation_documents

    write_validation_documents(project, results, data, config, schema)
    print(f"Data audit reports: {project / 'docs/final_data_validation_report.md'}", flush=True)
