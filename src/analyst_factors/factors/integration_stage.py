"""Versioned Stage 04-E factor library from completed signal-only builds."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from analyst_factors.analyst.attention_stage import current_attention
from analyst_factors.analyst.consensus_stage import current_consensus
from analyst_factors.analyst.dispersion_stage import current_dispersion
from analyst_factors.analyst.revision_stage import current_revision
from analyst_factors.data.file_fingerprint import file_sha256
from analyst_factors.data.market_projection import contract_hash
from analyst_factors.data.panel_storage import assure_files, current_build, file_manifest, utc_now, write_json
from analyst_factors.research_config import load_research_config

from .factor_diagnostics import summarize
from .factor_integration import attach_sources, build_library
from .registry import ALL, load_registry


def _sources(project: Path, config: dict) -> tuple[dict[str, str], dict[str, Path], dict[str, tuple[Path, dict]]]:
    locations = {
        "stage_03b": current_build(project / config["panel_build"]["output_root"]),
        "stage_04a": current_consensus(project / config["analyst_consensus"]["output_root"]),
        "stage_04b": current_revision(project / config["analyst_revision"]["output_root"]),
        "stage_04c": current_dispersion(project / config["analyst_dispersion"]["output_root"]),
        "stage_04d": current_attention(project / config["analyst_attention"]["output_root"]),
    }
    ids = {stage: manifest["build_id"] for stage, (_, manifest) in locations.items()}
    if ids != config["factor_integration"]["required_builds"]:
        raise ValueError("Stage 04-E 绑定的上游正式构建 ID 已变化")
    p, a, b, c, d = (locations[s][0] for s in locations)
    paths = {"base": p / "features.sqlite3", "bf": p / "baseline_factors.sqlite3",
             "a": a / "consensus.sqlite3", "b": b / "analyst_factors.sqlite3",
             "c": c / "analyst_dispersion.sqlite3", "d": d / "analyst_attention.sqlite3"}
    control = json.loads((p / "baseline_manifest.json").read_text(encoding="utf-8"))
    if control["panel_build_id"] != ids["stage_03b"]:
        raise ValueError("量价控制版本与基础面板不一致")
    for key, path in paths.items():
        manifest = control if key == "bf" else locations[{"base":"stage_03b","a":"stage_04a","b":"stage_04b","c":"stage_04c","d":"stage_04d"}[key]][1]
        assure_files(path.parent, manifest, (path.name,))
    return ids, paths, locations


def _reconcile(conn: sqlite3.Connection, atol: float) -> dict:
    """Compare every key and every source value, including NULL and exact zero."""
    mappings = {"bf": ALL[18:], "b": ALL[1:10], "c": ALL[10:14], "d": ALL[14:18]}
    differences = {}
    for source, factors in mappings.items():
        for factor in factors:
            count = conn.execute(f"""SELECT count(*) FROM feature_library u JOIN {source}.{'controls' if source=='bf' else 'factors'} s
                USING(stock_code,research_month) WHERE (u.{factor} IS NULL)!=(s.{factor} IS NULL)
                OR (u.{factor} IS NOT NULL AND s.{factor} IS NOT NULL AND abs(u.{factor}-s.{factor})>?)""", (atol,)).fetchone()[0]
            differences[factor] = count
    differences["AF01"] = conn.execute("""SELECT count(*) FROM feature_library u LEFT JOIN a.consensus s
      ON s.stock_code=u.stock_code AND s.research_month=u.research_month AND s.relative_fiscal_year='FY1'
      AND s.consensus_method='broker_latest' AND s.window_days=90
      WHERE (u.AF01 IS NULL)!=(s.consensus_eps IS NULL)
        OR (u.AF01 IS NOT NULL AND s.consensus_eps IS NOT NULL AND abs(u.AF01-s.consensus_eps)>?)
        OR u.AF01_broker_count IS NOT s.valid_broker_count""", (atol,)).fetchone()[0]
    if any(differences.values()):
        raise ValueError(f"逐键因子值或缺失不一致：{differences}")
    cases = conn.execute("""SELECT u.stock_code,u.research_month,u.AF01,u.AF02,u.AF09,u.AF12,u.AF15,u.AF18,
       s.consensus_eps,b.AF02,b.AF09,c.AF12,d.AF15,d.AF18 FROM feature_library u
       LEFT JOIN a.consensus s ON s.stock_code=u.stock_code AND s.research_month=u.research_month
        AND s.relative_fiscal_year='FY1' AND s.consensus_method='broker_latest' AND s.window_days=90
       JOIN b.factors b USING(stock_code,research_month) JOIN c.factors c USING(stock_code,research_month)
       JOIN d.factors d USING(stock_code,research_month)
       WHERE u.universe_eligible=1 AND u.research_month<='2026-09'
       ORDER BY u.research_month,u.stock_code LIMIT 12""").fetchall()
    max_error = 0.0
    for row in cases:
        for lhs, rhs in zip(row[2:8], row[8:14]):
            if lhs is None or rhs is None:
                if lhs is not rhs:
                    raise ValueError("真实案例缺失状态不一致")
            else:
                max_error = max(max_error, abs(lhs-rhs))
    return {"all_factor_key_mismatches": differences, "verified_real_cases": len(cases),
            "case_max_absolute_error": max_error, "floating_tolerance": atol}


def run(project: Path) -> Path:
    """Create or verify a deterministic integration build without recomputing factors."""
    project, config = load_research_config(project)
    rules = config["factor_integration"]
    ids, paths, _ = _sources(project, config)
    registry = load_registry(project, ids)
    code_root = Path(__file__).parents[1]
    files = ("factors/registry.py", "factors/sample_definition.py", "factors/factor_integration.py",
             "factors/factor_diagnostics.py", "factors/integration_stage.py")
    code = {name: file_sha256(code_root / name) for name in files}
    registry_hash = file_sha256(project / "configs/factor_registry.yaml")
    inputs = {alias: {"path": str(path.relative_to(project)), "sha256": file_sha256(path)} for alias, path in paths.items()}
    build_id = contract_hash({"rules": rules, "source_ids": ids, "registry": registry_hash,
                              "source_files": inputs, "implementation": code})[:16]
    root = project / rules["output_root"]
    root.mkdir(parents=True, exist_ok=True)
    destination = root / build_id
    if destination.is_dir():
        manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
        if manifest["build_id"] != build_id:
            raise ValueError("现有 Stage 04-E 构建清单 ID 不匹配")
        assure_files(destination, manifest, manifest["files"])
        write_json(root / "current.json", {"build_id": build_id})
        print("04-E：复核并复用同一正式构建。", flush=True)
        return destination
    with TemporaryDirectory(prefix="integration-", dir=root) as temporary:
        folder = Path(temporary) / build_id
        folder.mkdir()
        with closing(sqlite3.connect(folder / "factor_library.sqlite3", uri=True)) as conn:
            attach_sources(conn, paths)
            build_library(conn, last_study_month=rules["last_main_signal_month"],
                          samples=rules["samples"], core=rules["core_analyst"],
                          controls=rules["controls"], default_s7=rules["default_s7_analyst"])
            print("04-E：逐键核验全部24项正式因子。", flush=True)
            reconciliation = _reconcile(conn, rules["float_reconciliation_atol"])
            print("04-E：计算特征覆盖、样本与同期诊断。", flush=True)
            summary = summarize(conn, rules)
            summary["reconciliation"] = reconciliation
            tables = {table: {"rows": conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0],
                              "columns": len(conn.execute(f"PRAGMA table_info({table})").fetchall())}
                      for table in ("feature_library", "factor_quality", "sample_flags")}
            for alias in paths:
                conn.execute(f"DETACH DATABASE {alias}")
        write_json(folder / "summary.json", summary)
        write_json(folder / "registry.json", {"version": rules["version"], "factors": registry})
        output_files = ("factor_library.sqlite3", "summary.json", "registry.json")
        write_json(folder / "manifest.json", {"stage": "04-E factor-integration", "build_id": build_id,
             "config_version": rules["version"], "source_builds": ids, "source_files": inputs,
             "registry_sha256": registry_hash, "implementation": code, "parameters": rules,
             "tables": tables, "executed_at_utc": utc_now(), "files": file_manifest(folder, output_files)})
        folder.rename(destination)
    write_json(root / "current.json", {"build_id": build_id})
    return destination
