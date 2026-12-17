"""Read-only access to the completed feature library; outcome labels are separate."""

from pathlib import Path
import json
import sqlite3
from typing import Iterator

from analyst_factors.data.panel_storage import open_readonly
from .registry import ALL
from .sample_definition import sample_sql


def alternative_versions(project: Path) -> dict[str, dict]:
    """Load the declared production/partial status of controlled RQ4 variants."""
    value = json.loads((project / "configs/alternative_registry.yaml").read_text(encoding="utf-8"))
    if value["version"] != "04-E.1":
        raise ValueError("未知替代因子登记版本")
    return value["variants"]


def read_alternative(project: Path, variant_id: str, *, start: str = "2018-01", end: str = "2026-09",
                     target: str = "FY1", window: int = 90, method: str = "broker_latest") -> Iterator[dict]:
    """Stream a registered full-production alternative on the unified study keys.

    Partial diagnostics do not masquerade as full security-month factor values.
    """
    versions = alternative_versions(project)
    if variant_id not in versions:
        raise ValueError("未登记的替代定义")
    spec = versions[variant_id]
    if not spec["status"].startswith("full_production"):
        raise ValueError("该替代定义仅有部分真实案例，没有全量证券月结果")
    if start > end:
        raise ValueError("月份范围错误")
    from analyst_factors.research_config import load_research_config
    root, config = load_research_config(project)
    stage = spec["source_stage"]
    folder = root / config[{"stage_04a":"analyst_consensus", "stage_04b":"analyst_revision",
        "stage_04c":"analyst_dispersion", "stage_04d":"analyst_attention"}[stage]]["output_root"]
    build_id = json.loads((folder / "current.json").read_text(encoding="utf-8"))["build_id"]
    if build_id != config["factor_integration"]["required_builds"][stage]:
        raise ValueError("替代定义对应的正式上游版本已变化")
    source = folder / build_id / spec["source_file"]
    integrated = root / config["factor_integration"]["output_root"]
    integrated_id = json.loads((integrated / "current.json").read_text(encoding="utf-8"))["build_id"]
    library = integrated / integrated_id / "factor_library.sqlite3"
    with sqlite3.connect(":memory:", uri=True) as conn:
        conn.execute("ATTACH DATABASE ? AS src", (source.resolve().as_uri()+"?mode=ro",))
        conn.execute("ATTACH DATABASE ? AS lib", (library.resolve().as_uri()+"?mode=ro",))
        field = spec["value_field"]
        table = spec["table"]
        if table not in {"consensus", "alternatives", "levels", "details"} or not field or field not in {
            row[1] for row in conn.execute(f"PRAGMA src.table_info({table})")}:
            raise ValueError("替代定义字段与正式表不匹配")
        conditions = ["u.universe_eligible=1", "u.research_date_eligible=1", "u.research_month BETWEEN ? AND ?"]
        args: list = [start, end]
        if table == "consensus":
            if target not in spec["forecast_target"] or window not in spec["validity_window"] or method not in spec["weighting_unit"]:
                raise ValueError("一致预期目标、窗口或单位不在已生产范围")
            conditions += ["s.relative_fiscal_year=?", "s.window_days=?", "s.consensus_method=?"]
            args += [target, window, method]
        elif table == "levels":
            if target not in {"FY0", "FY1"}:
                raise ValueError("分歧替代目标超出正式产物")
            conditions += ["s.fiscal_offset=?"]
            args += [0 if target == "FY0" else 1]
        query = (f"SELECT s.stock_code,s.research_month,s.{field} AS value FROM src.{table} s "
                 "JOIN lib.feature_library u USING(stock_code,research_month) WHERE " +
                 " AND ".join(conditions) + " ORDER BY s.research_month,s.stock_code")
        conn.row_factory = sqlite3.Row
        for row in conn.execute(query, args):
            yield dict(row)


def read_features(database: Path, factors: list[str], *, start: str = "2018-01",
                  end: str = "2026-09", representation: str = "raw") -> Iterator[dict]:
    """Stream S7-compatible common-feature rows in stable key order.

    This API checks signal-side qualification only. Stage 06 must join its
    separately validated label partition after fixing the desired horizon.
    """
    if representation not in {"raw", "log1p_counts"}:
        raise ValueError("未知因子表示")
    if start > end:
        raise ValueError("起止月份顺序错误")
    predicate, args = sample_sql(factors, date_limit=end)
    output = []
    for factor in factors:
        name = f"{factor}_log" if representation == "log1p_counts" and factor in {"AF15", "AF17"} else factor
        if factor not in ALL:
            raise ValueError("未登记因子")
        output.append(f"{name} AS {factor}")
    query = ("SELECT stock_code,research_month,signal_date," + ",".join(output) +
             " FROM feature_library WHERE research_date_eligible=1 AND " + predicate +
             " AND research_month>=? ORDER BY research_month,stock_code")
    with open_readonly(database) as conn:
        conn.row_factory = sqlite3.Row
        for row in conn.execute(query, (*args, start)):
            yield dict(row)
