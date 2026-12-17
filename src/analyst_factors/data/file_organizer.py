"""Build reviewable file plans and apply reviewed moves without overwriting."""

from collections import Counter
from datetime import date, datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re

from .duplicate_detector import asset_id, compare_assets
from .file_fingerprint import file_sha256, row_fingerprint


def sources_for(project: Path, config: dict, source: Path | None = None) -> dict[str, Path]:
    """Resolve the configured desktop inbox and authorized project data roots."""
    desktop = source or Path.home() / "Desktop" / config["input_desktop_folder"]
    roots = {"desktop": desktop.resolve()}
    roots.update((name, checked_path(project, name)) for name in config["project_sources"])
    for left, root in roots.items():
        for right, other in roots.items():
            if left != right and root.is_relative_to(other):
                raise ValueError("来源目录重叠，无法确保只登记一次")
    return roots


def checked_path(root: Path, relative: str) -> Path:
    """Resolve a relative path without crossing the authorized root or following links."""
    part = Path(relative)
    if not part.parts or part.anchor or ".." in part.parts or any(":" in value for value in part.parts):
        raise ValueError("发现越界或无效的相对路径")
    path = root
    for name in part.parts:
        path = path / name
        if path.is_symlink() or path.is_junction():
            raise ValueError("计划路径包含链接或目录联接")
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("计划路径超出授权目录")
    return path


def proposed_name(item: dict, rule: dict, naming: dict) -> str:
    """Use the configured semantic name and actual values of the chosen date field."""
    stem = rule["stem"]
    if item["status"] == "dictionary":
        stem += "_dictionary"
    else:
        dates = item["dates"].get(rule.get("naming_date"), {})
        if dates.get("start"):
            pattern = naming["date_format"]
            stem += "_" + "_".join(date.fromisoformat(dates[key]).strftime(pattern) for key in ("start", "end"))
    return f'{stem}.{item["format"]}'


def raw_filename(item: dict, config: dict, field_versions: dict) -> str:
    """Distinguish different field sets from splits of the same export schema."""
    filename = Path(proposed_name(item, config["rules"][item["code"]], config["naming"]))
    if len(field_versions.get(item["code"], set())) > 1 and item["status"] != "dictionary":
        version = row_fingerprint(tuple(sorted(item["fields"]))).hex()[:10]
        return f"{filename.stem}_fields_{version}{filename.suffix}"
    return filename.name


def build_plan(items: list[dict], roots: dict[str, Path], project: Path, config: dict) -> dict:
    """Produce deterministic proposals; retain uncertain rows and supporting documents."""
    relationships = compare_assets(items, config["rules"])
    field_versions = {}
    for item in items:
        if item["status"] == "read_ok" and item["code"]:
            field_versions.setdefault(item["code"], set()).add(tuple(sorted(item["fields"])))
    splits = Counter((item["category"], raw_filename(item, config, field_versions)) for item in items
                     if item["category"] != "unknown" and item["status"] == "read_ok" and not item.get("exact_copy_of"))
    used = set()
    operations = []
    for item in items:
        item["current"] = asset_id(item)
        item["target"] = ""
        item["action"] = "retain"
        kind = item["status"]
        if item["source"] in (config["raw_directory"], config["quarantine_directory"]):
            item["action"] = "already_organized"
            continue
        if item.get("exact_copy_of") and kind in {"dictionary", "read_ok"}:
            directory = Path(config["quarantine_directory"]) / "exact_duplicates"
            stem = re.sub(r"[^a-z0-9]+", "_", item["path"].stem.lower()).strip("_") or "asset"
            filename = f'{stem}_{item["sha256"][:12]}.{item["format"]}'.rstrip(".")
            item["action"] = "quarantine_exact_copy"
        elif item["category"] != "unknown" and kind in {"read_ok", "dictionary"}:
            directory = Path(config["raw_directory"]) / item["category"]
            filename = raw_filename(item, config, field_versions)
            item["action"] = "organize"
        else:
            continue
        target = directory / filename
        part = 1
        name = Path(filename)
        needs_part = splits[item["category"], filename] > 1
        while needs_part or target.as_posix().casefold() in used or checked_path(project, target.as_posix()).exists():
            target = directory / f'{name.stem}_part{part:0{config["naming"]["part_width"]}d}{name.suffix}'
            part += 1
            needs_part = False
        item["target"] = target.as_posix()
        used.add(item["target"].casefold())
        operations.append({"source_root": item["source"], "source": item["relative"], "target": item["target"],
                           "action": item["action"], "sha256": item["sha256"], "bytes": item["bytes"],
                           "exact_copy_of": item.get("exact_copy_of", "")})
    return {"version": 1, "roots": {key: str(path) for key, path in roots.items()},
            "operations": operations, "relationships": relationships}


def apply_plan(project: Path, roots: dict[str, Path], config: dict, plan_path: Path, reviewed_hash: str) -> int:
    """Apply the reviewed plan by same-volume moves, with a durable recovery journal."""
    plan_bytes = plan_path.read_bytes()
    if hashlib.sha256(plan_bytes).hexdigest() != reviewed_hash.lower():
        raise ValueError("计划 SHA-256 与已审核版本不一致")
    plan = json.loads(plan_bytes)
    if plan["version"] != 1 or plan["roots"] != {key: str(path) for key, path in roots.items()}:
        raise ValueError("计划版本或来源目录与本次运行不一致")
    operations = plan["operations"]
    by_origin = {f'{move["source_root"]}/{move["source"]}': move for move in operations}
    prepared = []
    targets = set()
    for move in operations:
        origin = move["source_root"]
        if origin not in {"desktop", "data/incoming"}:
            raise ValueError("只允许整理桌面来源或项目 incoming 中的文件")
        source = checked_path(roots[origin], move["source"])
        action = move["action"]
        if action not in {"organize", "quarantine_exact_copy"}:
            raise ValueError("计划含未知操作")
        prefix = config["raw_directory"] if action == "organize" else config["quarantine_directory"]
        target = checked_path(project, move["target"])
        if not target.is_relative_to(checked_path(project, prefix)) or str(target).casefold() in targets:
            raise ValueError("计划目标无效或冲突")
        targets.add(str(target).casefold())
        if target.exists():
            if source.exists() or file_sha256(target) != move["sha256"]:
                raise FileExistsError(f'目标已存在，拒绝覆盖：{move["target"]}')
            continue
        if not source.is_file() or file_sha256(source) != move["sha256"]:
            raise ValueError(f'来源文件缺失或已变化：{move["source"]}')
        if action == "quarantine_exact_copy":
            copy_id = move["exact_copy_of"]
            primary_move = by_origin.get(copy_id)
            if primary_move:
                primary = checked_path(roots[primary_move["source_root"]], primary_move["source"])
                if not primary.exists():
                    primary = checked_path(project, primary_move["target"])
            else:
                root_key = next((key for key in sorted(roots, key=len, reverse=True) if copy_id.startswith(key + "/")), None)
                if root_key is None:
                    raise ValueError("无法核验隔离文件对应的主副本")
                primary = checked_path(roots[root_key], copy_id[len(root_key) + 1:])
            if primary == source or not primary.is_file() or file_sha256(primary) != move["sha256"]:
                raise ValueError("隔离前主副本指纹核验失败")
        prepared.append((source, target, move))

    journal = plan_path.with_name("moves.jsonl")
    for source, target, move in prepared:
        target.parent.mkdir(parents=True, exist_ok=True)
        with journal.open("a", encoding="utf-8") as stream:
            def record(status):
                entry = {**move, "source_absolute": str(source), "target_absolute": str(target),
                         "time_utc": datetime.now(timezone.utc).isoformat(), "status": status}
                stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())

            if file_sha256(source) != move["sha256"]:
                raise ValueError("执行前来源指纹已变更")
            record("started")
            if os.name == "nt":
                source.rename(target)  # Windows rename fails if the target exists.
            else:
                os.link(source, target)  # Atomic destination creation on the same filesystem.
                source.unlink()
            if file_sha256(target) != move["sha256"]:
                record("verification_failed")
                raise ValueError("移动后 SHA-256 核验失败，请检查恢复日志")
            record("verified")
    return len(prepared)
