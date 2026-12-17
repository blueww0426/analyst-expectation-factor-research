"""Signal-only coverage diagnostics. The input contract excludes returns labels."""

from itertools import combinations
from pathlib import Path
import sqlite3


def query(conn: sqlite3.Connection, sql: str, args: tuple = ()) -> list[dict]:
    cursor = conn.execute(sql, args)
    columns = [item[0] for item in cursor.description]
    return [dict(zip(columns, row)) for row in cursor]


def diagnostics(conn: sqlite3.Connection, forecast: sqlite3.Connection, previous: Path, quality: dict,
                windows: tuple[int, ...], main_window: int, rules: dict) -> dict:
    """Compare common keys, coverage groups and time periods against the frozen base pool."""
    for schema, filename in (("f", "features.sqlite3"), ("b", "baseline_factors.sqlite3")):
        conn.execute(f"ATTACH DATABASE ? AS {schema}", ((previous / filename).resolve().as_uri() + "?mode=ro",))
    conn.execute("""CREATE TEMP TABLE eligible AS
        SELECT x.stock_code,x.research_month,x.signal_date,x.listing_age,x.industry_code,x.total_market_cap,
        x.sample_split_main,x.sample_split_extended,x.analyst_coverage_flag,c.BF11
        FROM f.rows x JOIN b.controls c USING(stock_code,research_month) WHERE x.universe_eligible=1""")
    conn.execute("CREATE UNIQUE INDEX eligible_key ON eligible(stock_code,research_month)")
    denominator = conn.execute("SELECT count(*) FROM eligible").fetchone()[0]
    if denominator != conn.execute("SELECT count(*) FROM f.rows WHERE universe_eligible=1").fetchone()[0]:
        raise ValueError("基础面板与量价控制表的合格键不一致")
    if conn.execute("""SELECT 1 FROM consensus c LEFT JOIN f.rows x USING(stock_code,research_month)
                    WHERE x.stock_code IS NULL OR x.signal_date!=c.signal_date LIMIT 1""").fetchone():
        raise ValueError("一致预期出现不属于基础面板的键")
    by_release = dict(forecast.execute("""SELECT publication_date,count(*) FROM forecast
        WHERE date_status='valid' AND eps_status='valid' GROUP BY publication_date"""))
    quality["signals_with_same_day_release_not_yet_usable"] = [
        {"month": month, "reports_rows": by_release[day]}
        for month, day in conn.execute("SELECT DISTINCT research_month,signal_date FROM f.rows ORDER BY 1")
        if day in by_release]
    forecast_codes = {r[0] for r in forecast.execute("SELECT DISTINCT stock_code FROM forecast WHERE stock_code IS NOT NULL")}
    panel_codes = {r[0] for r in conn.execute("SELECT DISTINCT stock_code FROM f.rows")}
    quality["security_codes_matching_panel"] = len(forecast_codes & panel_codes)
    quality["security_codes_not_matching_panel"] = len(forecast_codes - panel_codes)
    broker_set = 0
    analyst_ids = set()
    for broker, ids in forecast.execute("""SELECT DISTINCT broker_name,analyst_ids FROM forecast
        WHERE date_status='valid' AND eps_status='valid' AND report_id IS NOT NULL AND stock_code IS NOT NULL
        AND standard_year_end=1 AND publication_date<=target_date"""):
        analyst_ids.update(ids.split("|") if ids else ())
    broker_set = conn.execute("SELECT count(DISTINCT broker_name) FROM broker_snapshot").fetchone()[0]
    quality.update(contributing_broker_names=broker_set, identifiable_analyst_ids_in_valid_inputs=len(analyst_ids))
    quality["broker_names_with_unverified_alias_relationships"] = "identity limited to white-space normalized text"

    cells = query(conn, """SELECT c.window_days,c.relative_fiscal_year,c.consensus_method,count(*) covered,
        avg(c.consensus_eps) mean_eps,min(c.consensus_eps) min_eps,max(c.consensus_eps) max_eps,
        avg(c.contributing_unit_count) mean_units,min(c.contributing_unit_count) min_units,
        max(c.contributing_unit_count) max_units,avg(c.mean_forecast_age) mean_age,
        avg(c.median_forecast_age) mean_of_median_ages,
        min(c.min_forecast_age) min_age,max(c.max_forecast_age) max_age,
        sum(c.consensus_eps<0) negative_eps,sum(c.consensus_eps=0) zero_eps,
        sum(c.mean_forecast_age<15) age_0_14,
        sum(c.mean_forecast_age>=15 AND c.mean_forecast_age<30) age_15_29,
        sum(c.mean_forecast_age>=30 AND c.mean_forecast_age<60) age_30_59,
        sum(c.mean_forecast_age>=60 AND c.mean_forecast_age<90) age_60_89,
        sum(c.mean_forecast_age>=90) age_90_plus
        FROM consensus c JOIN eligible e USING(stock_code,research_month) GROUP BY 1,2,3 ORDER BY 1,2,3""")
    for row in cells:
        row["eligible"] = denominator
        row["coverage_rate"] = row["covered"] / denominator
    conn.execute("""CREATE TEMP TABLE primary_cov AS SELECT e.*,
        coalesce(fy0.valid_broker_count,0) brokers,coalesce(a.any_brokers,0) any_brokers
        FROM eligible e LEFT JOIN main_consensus fy0 ON e.stock_code=fy0.stock_code
        AND e.research_month=fy0.research_month AND fy0.relative_fiscal_year='FY0'
        LEFT JOIN (SELECT stock_code,research_month,max(valid_broker_count) any_brokers
          FROM main_consensus GROUP BY 1,2) a USING(stock_code,research_month)""")
    if conn.execute("SELECT count(*) FROM primary_cov").fetchone()[0] != denominator:
        raise ValueError("覆盖关联扩张了合格证券月")
    common_metrics = """count(*) AS eligible,sum(brokers>0) covered_fy0,sum(any_brokers>0) covered_any,
        sum(brokers=0) uncovered,sum(brokers=1) one_broker,sum(brokers=2) two_brokers,
        sum(brokers>=3) three_plus,sum(analyst_coverage_flag) stage03b_covered"""
    monthly = query(conn, f"SELECT research_month period,{common_metrics} FROM primary_cov GROUP BY 1 ORDER BY 1")
    annual = query(conn, f"SELECT substr(research_month,1,4) period,{common_metrics} FROM primary_cov GROUP BY 1 ORDER BY 1")
    periods = {}
    for scheme in ("main", "extended"):
        periods[scheme] = query(conn, f"SELECT sample_split_{scheme} period,{common_metrics} FROM primary_cov GROUP BY 1 ORDER BY 1")
    distribution = query(conn, """SELECT brokers,count(*) securities_months FROM primary_cov GROUP BY 1 ORDER BY 1""")
    monthly_targets = query(conn, """SELECT c.research_month AS period,c.relative_fiscal_year,c.window_days,count(*) covered
        FROM consensus c JOIN eligible USING(stock_code,research_month)
        WHERE c.consensus_method='broker_latest' GROUP BY 1,2,3 ORDER BY 1,2,3""")
    group_metrics = """count(*) eligible,sum(brokers>0) covered_fy0,sum(brokers=1) one_broker,
        sum(brokers=2) two_brokers,sum(brokers>=3) three_plus,avg(total_market_cap) mean_market_cap,
        avg(BF11) mean_illiquidity,avg(listing_age) mean_listing_age"""
    cohorts = query(conn, f"""SELECT CASE WHEN brokers<=2 THEN cast(brokers AS TEXT) ELSE '3+' END cohort,
        {group_metrics} FROM primary_cov GROUP BY 1 ORDER BY 1""")
    industry = query(conn, f"""SELECT coalesce(industry_code,'UNKNOWN') industry,{group_metrics}
        FROM primary_cov GROUP BY 1 ORDER BY 1""")
    by_group = {}
    for key, field in (("size", "total_market_cap"), ("illiquidity", "BF11")):
        by_group[key] = query(conn, f"""WITH ranked AS (
            SELECT *, ntile(5) OVER (PARTITION BY research_month ORDER BY {field},stock_code) cohort
            FROM primary_cov WHERE {field} IS NOT NULL)
            SELECT cast(cohort AS TEXT) cohort,{group_metrics} FROM ranked GROUP BY 1
            UNION ALL SELECT 'UNKNOWN',{group_metrics} FROM primary_cov WHERE {field} IS NULL""")
    listing_age = query(conn, f"""SELECT CASE WHEN listing_age<250 THEN '120–249'
        WHEN listing_age<750 THEN '250–749' WHEN listing_age<1500 THEN '750–1499' ELSE '1500+' END cohort,
        {group_metrics} FROM primary_cov GROUP BY 1 ORDER BY 1""")
    conn.execute("""CREATE TEMP TABLE matched_methods AS SELECT c.stock_code,c.research_month,c.forecast_target_date,
        c.relative_fiscal_year,c.window_days,
        max(CASE WHEN c.consensus_method='broker_latest' THEN c.consensus_eps END) broker_latest,
        max(CASE WHEN c.consensus_method='report_equal' THEN c.consensus_eps END) report_equal,
        max(CASE WHEN c.consensus_method='analyst_latest' THEN c.consensus_eps END) analyst_latest,
        max(CASE WHEN c.consensus_method='broker_exclude_ties' THEN c.consensus_eps END) broker_exclude_ties
        FROM consensus c JOIN eligible USING(stock_code,research_month)
        GROUP BY c.stock_code,c.research_month,c.forecast_target_date,c.window_days""")
    comparison = []
    for a, b in [*combinations(rules["methods"], 2), (rules["main_method"], rules["tie_sensitivity_method"])]:
        condition = "WHERE window_days=?" if b == rules["tie_sensitivity_method"] else ""
        shared = f"{a} IS NOT NULL AND {b} IS NOT NULL"
        matched = query(conn, f"""SELECT relative_fiscal_year,window_days,SUM({shared}) common,
            sum({a} IS NOT NULL AND {b} IS NULL) only_left,
            sum({a} IS NULL AND {b} IS NOT NULL) only_right,
            avg({a}-{b}) mean_left_minus_right,avg(abs({a}-{b})) mean_absolute_difference,
            sum(CASE WHEN {shared} AND abs({a}-{b})>1e-12 THEN 1 ELSE 0 END) different
            FROM matched_methods {condition} GROUP BY 1,2 ORDER BY 1,2""", (main_window,) if condition else ())
        comparison.extend({"left": a, "right": b, **row} for row in matched)
    method_overlap = query(conn, """SELECT relative_fiscal_year,window_days,
        sum(broker_latest IS NOT NULL AND report_equal IS NOT NULL AND analyst_latest IS NOT NULL) common_all,
        sum(broker_latest IS NOT NULL AND report_equal IS NULL AND analyst_latest IS NULL) broker_only,
        sum(report_equal IS NOT NULL AND broker_latest IS NULL AND analyst_latest IS NULL) report_only,
        sum(analyst_latest IS NOT NULL AND broker_latest IS NULL AND report_equal IS NULL) analyst_only
        FROM matched_methods GROUP BY 1,2 ORDER BY 1,2""")
    same_day = query(conn, """SELECT relative_fiscal_year,count(*) rows,
        sum(same_day_multi_broker_count>0) same_day_multi_observations,
        sum(same_day_conflicting_broker_count>0) same_day_different_observations,
        sum(conflict_flag) report_conflict_observations
        FROM main_consensus GROUP BY 1 ORDER BY 1""")
    return {"eligible_security_months": denominator, "quality": quality, "main_window": main_window,
            "windows": windows, "method_window_target": cells, "monthly": monthly, "annual": annual,
            "splits": periods, "monthly_targets": monthly_targets, "cohorts": cohorts, "industry": industry,
            "quintiles": by_group, "listing_age": listing_age, "broker_distribution": distribution,
            "comparisons": comparison, "all_method_overlap": method_overlap, "same_day": same_day}

