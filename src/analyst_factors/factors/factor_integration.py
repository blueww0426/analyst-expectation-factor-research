"""Join completed, immutable signal partitions on exact security-month keys."""

import sqlite3
from pathlib import Path

from .registry import ALL, ANALYST, CONTROLS


UPSTREAM = {"base": ("features.sqlite3", "rows"), "bf": ("baseline_factors.sqlite3", "controls"),
            "a": ("consensus.sqlite3", "consensus"), "b": ("analyst_factors.sqlite3", "factors"),
            "c": ("analyst_dispersion.sqlite3", "factors"), "d": ("analyst_attention.sqlite3", "factors")}


def attach_sources(conn: sqlite3.Connection, paths: dict[str, Path]) -> None:
    """Attach only same-date features and completed factor tables, never labels/execution."""
    if set(paths) != set(UPSTREAM):
        raise ValueError("上游分区清单不完整")
    for alias, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        conn.execute(f"ATTACH DATABASE ? AS {alias}", (path.resolve().as_uri() + "?mode=ro",))


def build_library(conn: sqlite3.Connection, *, last_study_month: str, samples: dict[str, list[str]],
                  core: list[str], controls: list[str], default_s7: list[str]) -> None:
    """Materialize one row per original panel key, preserving original values and NULLs."""
    if not last_study_month or set(controls) != set(CONTROLS) or any(f not in ALL for f in core + default_s7):
        raise ValueError("研究边界或因子配置无效")
    for key, table in (("base", "rows"), ("bf", "controls"), ("b", "factors"),
                       ("c", "factors"), ("d", "factors")):
        duplicate = conn.execute(f"SELECT 1 FROM {key}.{table} GROUP BY stock_code,research_month HAVING count(*)>1 LIMIT 1").fetchone()
        if duplicate:
            raise ValueError(f"上游键重复：{key}.{table}")
    consensus_dup = conn.execute("""SELECT 1 FROM a.consensus WHERE relative_fiscal_year='FY1'
        AND consensus_method='broker_latest' AND window_days=90
        GROUP BY stock_code,research_month HAVING count(*)>1 LIMIT 1""").fetchone()
    if consensus_dup:
        raise ValueError("AF01主定义具有重复键")
    factors = ["a.consensus_eps AS AF01"] + [f"b.{f}" for f in ANALYST[1:10]] + [f"c.{f}" for f in ANALYST[10:14]] + [f"d.{f}" for f in ANALYST[14:]] + [f"bf.{f}" for f in CONTROLS]
    conn.execute(f"""CREATE TABLE feature_library AS SELECT x.stock_code,x.research_month,x.signal_date,
        x.universe_eligible,x.industry_code,x.industry_name,x.listing_date,x.listing_age,
        x.total_market_cap,x.float_market_cap,x.sample_split_main,x.sample_split_extended,
        CAST(x.research_month<='{last_study_month}' AS INTEGER) AS research_date_eligible,
        a.valid_broker_count AS AF01_broker_count,{','.join(factors)},d.AF15_log,d.AF17_log
        FROM base.rows x LEFT JOIN bf.controls bf USING(stock_code,research_month)
        LEFT JOIN (SELECT stock_code,research_month,consensus_eps,valid_broker_count FROM a.consensus
          WHERE relative_fiscal_year='FY1' AND consensus_method='broker_latest' AND window_days=90) a
          USING(stock_code,research_month)
        LEFT JOIN b.factors b USING(stock_code,research_month)
        LEFT JOIN c.factors c USING(stock_code,research_month)
        LEFT JOIN d.factors d USING(stock_code,research_month)""")
    conn.execute("CREATE UNIQUE INDEX feature_library_key ON feature_library(stock_code,research_month)")
    conn.execute("CREATE INDEX feature_library_month ON feature_library(research_month)")
    for source, table in (("bf", "controls"), ("b", "factors"), ("c", "factors"), ("d", "factors")):
        if conn.execute(f"SELECT count(*) FROM {source}.{table}").fetchone()[0] != conn.execute("SELECT count(*) FROM feature_library").fetchone()[0]:
            raise ValueError(f"上游 {source} 行数不是一对一")
        if conn.execute(f"""SELECT 1 FROM {source}.{table} s LEFT JOIN feature_library u USING(stock_code,research_month)
            WHERE u.stock_code IS NULL LIMIT 1""").fetchone():
            raise ValueError(f"上游 {source} 有基础面板外的键")
    if conn.execute("SELECT count(*) FROM feature_library").fetchone()[0] != conn.execute("SELECT count(*) FROM base.rows").fetchone()[0]:
        raise ValueError("整合改变基础证券月数量")
    if conn.execute("""SELECT 1 FROM base.rows x JOIN feature_library u USING(stock_code,research_month)
       WHERE x.universe_eligible!=u.universe_eligible OR x.signal_date!=u.signal_date
       OR x.industry_code IS NOT u.industry_code LIMIT 1""").fetchone():
        raise ValueError("基础股票池、行业或信号日期被改变")
    conn.execute("""CREATE TABLE factor_quality AS SELECT u.stock_code,u.research_month,
        b.AF02_reason,b.AF03_reason,b.AF04_reason,b.AF05_reason,b.AF06_reason,b.AF10_reason,
        c.AF11_reason,c.AF12_reason,c.AF13_reason,c.AF14_reason,
        d.AF15_reason,d.AF16_reason,d.AF17_reason,d.AF18_reason,
        b.eps_basis_unverified,c.eps_unit_risk_flag,d2.left_censored_flag,d2.right_censored_flag,
        d2.export_completeness_unverified,d2.identity_quality_flag,
        d2.observed_zero_brokers,d2.observed_zero_reports
        FROM feature_library u JOIN b.factors b USING(stock_code,research_month)
        JOIN c.factors c USING(stock_code,research_month)
        JOIN d.factors d USING(stock_code,research_month)
        LEFT JOIN d.details d2 USING(stock_code,research_month)""")
    conn.execute("CREATE UNIQUE INDEX factor_quality_key ON factor_quality(stock_code,research_month)")
    predicates = {"S0": "u.universe_eligible=1", "S6": " AND ".join(f"u.{f} IS NOT NULL" for f in core),
                  "S7_default": " AND ".join(f"u.{f} IS NOT NULL" for f in [*default_s7, *controls]),
                  "S8": " AND ".join(f"u.{f} IS NOT NULL" for f in ALL)}
    predicates.update({name: " AND ".join(f"u.{f} IS NOT NULL" for f in ids) for name, ids in samples.items()})
    expressions = ["CAST(u.universe_eligible=1 AS INTEGER) AS S0",
                   "CAST(u.universe_eligible=1 AND u.research_date_eligible=1 AS INTEGER) AS S0_study"]
    for name, predicate in predicates.items():
        if name == "S0":
            continue
        expressions.append(f"CAST(u.universe_eligible=1 AND u.research_date_eligible=1 AND {predicate} AS INTEGER) AS {name}")
    conn.execute(f"""CREATE TABLE sample_flags AS SELECT u.stock_code,u.research_month,
        u.sample_split_main,u.sample_split_extended,u.research_date_eligible,{','.join(expressions)}
        FROM feature_library u""")
    conn.execute("CREATE UNIQUE INDEX sample_flags_key ON sample_flags(stock_code,research_month)")
    conn.commit()


def factor_status(value: float | int | None, reason: str | None, *, right_censored: bool = False,
                  eps_unit_risk: bool = False, export_unverified: bool = False) -> dict:
    """Keep numerical validity, missing cause, and concurrent measurement risks separate."""
    status = "right_censored" if right_censored and value is None else (
        "valid_zero" if value == 0 else "valid_nonzero" if value is not None else
        reason or "other_unresolved")
    return {"status": status, "valid": value is not None, "missing_reason": reason if value is None else None,
            "quality_flags": [name for name, flag in (("eps_unit_unverified", eps_unit_risk),
              ("export_completeness_unverified", export_unverified), ("right_censored", right_censored)) if flag]}
