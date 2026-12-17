"""Coordinate local Stage 02-C operations for the root CLI."""

from datetime import datetime, timezone
import csv
import json
from pathlib import Path

from .file_fingerprint import file_sha256
from .file_organizer import apply_plan, build_plan, checked_path, sources_for
from .file_scanner import scan
from .inventory import write_reports


def run(project: Path, arguments) -> None:
    """Inspect files or execute the approved plan; research stages are independent."""
    # JSON is a YAML 1.2 subset, so this one configuration needs no YAML dependency.
    config = json.loads((project / "configs/data_organization.yaml").read_text(encoding="utf-8"))
    if config["safety"] != {"apply_requires_reviewed_plan_hash": True, "exact_copies_only_for_quarantine": True}:
        raise ValueError("整理安全配置不符合当前工具支持的规则")
    roots = sources_for(project, config, arguments.source)
    if arguments.source is not None and not roots["desktop"].is_dir():
        raise ValueError("指定来源目录不存在")
    if not any(path.is_dir() for path in roots.values()):
        raise ValueError("指定桌面目录及项目数据来源均不存在")
    audit_directory = checked_path(project, config["audit_directory"])
    plan_path = audit_directory / "plan.json"
    if arguments.apply:
        moved = apply_plan(project, roots, config, plan_path, arguments.plan_sha256)
        print(f"Verified moves: {moved}. Run --stage data-inventory to refresh the manifest.")
        return

    print("Scanning files without modifying source data...", flush=True)
    items = scan(roots, config)
    plan = build_plan(items, roots, project, config)
    journal = audit_directory / "moves.jsonl"
    if journal.is_file():
        history = {}
        previous = {}
        snapshot = audit_directory / "pre_apply_inventory.csv"
        if snapshot.is_file():
            with snapshot.open(encoding="utf-8-sig", newline="") as stream:
                previous = {row["original_relative_path"]: row for row in csv.DictReader(stream)}
        for line in journal.read_text(encoding="utf-8").splitlines():
            move = json.loads(line)
            if move["status"] == "verified":
                history[(move["target"], move["sha256"])] = move
        for item in items:
            move = history.get((item["current"], item["sha256"]))
            if move:
                item.update(original_filename=Path(move["source"]).name,
                            original_relative=f'{move["source_root"]}/{move["source"]}',
                            standardized_filename=item["path"].name, actual_action=move["action"])
                if item["status"] == "quarantined":
                    prior = previous.get(item["original_relative"], {})
                    item["code"] = prior.get("source_table", item["code"])
                    item["category"] = prior.get("dataset_category", item["category"])
                    item["exact_copy_of"] = move["exact_copy_of"]
                    item["duplicates"].append("已核验字节级副本，隔离区不参与研究数据审计")
                    if prior:
                        item["fields"] = json.loads(prior["field_names"])
                        item["dates"] = json.loads(prior["date_ranges"])
                        item["dictionary"] = prior["dictionary_file"]
                        for key, column in (("rows", "row_count"), ("columns", "column_count"), ("stock_count", "stock_count")):
                            if prior[column]:
                                item[key] = int(prior[column])
    if arguments.stage == "data-organize":
        audit_directory.mkdir(parents=True, exist_ok=True)
        plan["scanned_at_utc"] = datetime.now(timezone.utc).isoformat()
        temporary = plan_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(plan_path)
        print(f"Proposals: {len(plan['operations'])}. Reviewed plan SHA-256: {file_sha256(plan_path)}")
    write_reports(items, plan, checked_path(project, config["report_directory"]), config)
    print(f"Inventory written for {len(items)} files. Source files were not moved.")
