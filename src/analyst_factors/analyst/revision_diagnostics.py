"""Stage 04-B signal-only coverage, decomposition and contemporaneous comparisons."""

from collections import defaultdict
from itertools import combinations
from pathlib import Path
import sqlite3

import numpy as np

from analyst_factors.factors.baseline_stage import distribution, paired_correlation
from .coverage_diagnostics import query
from .revision_engine import FACTOR_IDS


def compare(conn: sqlite3.Connection, alternative: str, primary: str, *, lag: int | None = None,
            pairs: bool = False) -> dict:
    """Summarize only contemporaneously matched primary and alternative observations."""
    if pairs:
        domain = "LEFT JOIN pairing a ON f.stock_code=a.stock_code AND f.research_month=a.research_month AND a.fiscal_offset=1 AND a.lag_months=?"
        params = (lag,)
    else:
        domain = "LEFT JOIN alternatives a USING(stock_code,research_month)"
        params = ()
    b, a = "f."+primary, "a."+alternative
    row = query(conn, f"""SELECT count(*) eligible,
        sum({b} IS NOT NULL AND {a} IS NOT NULL) AS common,
        sum({b} IS NOT NULL AND {a} IS NULL) main_only,
        sum({b} IS NULL AND {a} IS NOT NULL) alternate_only,
        avg(CASE WHEN {a} IS NOT NULL AND {b} IS NOT NULL THEN {b} END) common_mean_main,
        avg(CASE WHEN {a} IS NOT NULL AND {b} IS NOT NULL THEN {a} END) common_mean_alternate,
        avg(abs({b}-{a})) mean_absolute_difference
        FROM eligible f {domain}""", params)[0]
    return {"main":primary,"alternate":alternative,"lag":lag,**row}


def revision_summary(conn: sqlite3.Connection, panel: Path, rules: dict) -> dict:
    """Use eligibility from Stage 03-B and never attach labels or execution data."""
    for alias, file in (("panel", "features.sqlite3"), ("controls", "baseline_factors.sqlite3")):
        conn.execute(f"ATTACH DATABASE ? AS {alias}", ((panel/file).resolve().as_uri()+"?mode=ro",))
    conn.execute("""CREATE TEMP TABLE eligible AS
        SELECT f.*,x.industry_code,x.total_market_cap,x.listing_age,x.sample_split_main,
        x.sample_split_extended,c.BF11
        FROM factors f JOIN panel.rows x USING(stock_code,research_month)
        JOIN controls.controls c USING(stock_code,research_month)
        WHERE x.universe_eligible=1""")
    n = conn.execute("SELECT count(*) FROM eligible").fetchone()[0]
    all_rows = conn.execute("SELECT count(*) FROM panel.rows").fetchone()[0]
    counts = conn.execute("SELECT count(*),sum(universe_eligible) FROM factors").fetchone()
    if counts != (all_rows,n) or n != conn.execute("SELECT sum(universe_eligible) FROM panel.rows").fetchone()[0]:
        raise ValueError("因子表与历史合格样本不一致")
    conn.execute("CREATE UNIQUE INDEX eligible_key ON eligible(stock_code,research_month)")
    metrics = "count(*) eligible," + ",".join(f"count({f}) AS {f}" for f in FACTOR_IDS)
    metrics += (",sum(fy1_brokers>=1) fy1_at_least_1,sum(fy1_brokers>=2) fy1_at_least_2,"
                "sum(fy1_brokers>=3) fy1_at_least_3,sum(fy0_brokers>=1) fy0_at_least_1,"
                "sum(fy0_brokers>=2) fy0_at_least_2,sum(fy0_brokers>=3) fy0_at_least_3")
    by_group = {name:query(conn,f"""SELECT {expr} period,{metrics} FROM eligible GROUP BY 1 ORDER BY 1""")
                for name,expr in {
                    "monthly":"research_month","annual":"substr(research_month,1,4)",
                    "industry":"coalesce(industry_code,'UNKNOWN')","split_main":"sample_split_main",
                    "split_extended":"sample_split_extended",
                    "listing_age":"""CASE WHEN listing_age<250 THEN '120–249' WHEN listing_age<750 THEN '250–749'
                         WHEN listing_age<1500 THEN '750–1499' ELSE '1500+' END""",
                }.items()}
    for category, field in (("market_cap","total_market_cap"),("illiquidity","BF11")):
        by_group[category] = query(conn,f"""WITH rank AS (SELECT *,
            ntile(5) OVER(PARTITION BY research_month ORDER BY {field},stock_code) period
            FROM eligible WHERE {field} IS NOT NULL)
            SELECT cast(period AS TEXT) period,{metrics} FROM rank GROUP BY 1
            UNION ALL SELECT 'UNKNOWN',{metrics} FROM eligible WHERE {field} IS NULL""")
    bins, thresholds = {}, {}
    for key in ("fy1_brokers","fy0_brokers","growth_common","common_1m","common_3m","common_6m","common_three"):
        bins[key] = query(conn,f"SELECT {key} brokers,count(*) rows FROM eligible GROUP BY 1 ORDER BY 1")
        thresholds[key] = {str(t): sum(x["rows"] for x in bins[key] if x["brokers"]>=t)
                           for t in sorted([rules["primary_minimum_brokers"],*rules["sensitivity_minimum_brokers"]])}
    reasons = {f: query(conn,f"SELECT {f}_reason reason,count(*) rows FROM eligible GROUP BY 1 ORDER BY 1")
               for f in ("AF02","AF03","AF04","AF05","AF06","AF10")}
    for f in ("AF07","AF08","AF09"):
        reasons[f] = [{**row} for row in reasons["AF04"]]
    # Direction only requires counts, irrespective of price.
    for f in ("AF07","AF08","AF09"):
        reasons[f] = query(conn,f"""SELECT CASE WHEN {f} IS NOT NULL THEN 'valid' ELSE AF04_reason END reason,
                          count(*) rows FROM eligible GROUP BY 1 ORDER BY 1""")
    data = conn.execute(f"SELECT research_month,{','.join(FACTOR_IDS)} FROM eligible ORDER BY research_month,stock_code").fetchall()
    factor_values = np.asarray([r[1:] for r in data],dtype=float)
    groups = defaultdict(list)
    for i,r in enumerate(data):
        groups[r[0]].append(i)
    correlations = []
    for i,j in combinations(range(len(FACTOR_IDS)),2):
        paired,r = paired_correlation(factor_values[:,i],factor_values[:,j])
        monthly = [s for g in groups.values()
                   if (s:=paired_correlation(factor_values[g,i],factor_values[g,j])[1]) is not None]
        correlations.append(dict(left=FACTOR_IDS[i],right=FACTOR_IDS[j],paired=paired,pooled=r,
                                 monthly_mean=float(np.mean(monthly)) if monthly else None,months=len(monthly)))
    distributions = {f:distribution(factor_values[:,i],extended=True) for i,f in enumerate(FACTOR_IDS)}
    pair_stats,diffs = [],[]
    for offset in (rules["primary_fiscal_offset"],rules["alternate_fiscal_offset"]):
        for lag, f in zip(rules["revision_months"],("AF04","AF05","AF06"),strict=True):
            pair_stats += query(conn,"""SELECT fiscal_offset,lag_months,count(*) stored,
                sum(common_count>=2) common_at_least_two,sum(entrants) entrant_observations,
                sum(exits) exits,sum(expired_exits) expired_exits,sum(confirmed_updates) updates,
                sum(continued) carried_forward,sum(unconfirmed_source_changes) unconfirmed_source_changes,
                sum(updated_up) updated_up,sum(updated_down) updated_down,sum(updated_unchanged) updated_unchanged,
                sum(up) up,sum(down) down,sum(unchanged) unchanged,
                sum(disputed_tie_brokers>0) disputed_tie_observations,
                sum(lag_fiscal_offset>fiscal_offset AND common_count>=2) rollover_pairs
                FROM pairing WHERE fiscal_offset=? AND lag_months=? GROUP BY 1,2""",(offset,lag))
            components=("all_delta_eps","matched_delta_eps","current_composition","historical_composition")
            rows=conn.execute(f"""SELECT {','.join(components)} FROM pairing
                WHERE fiscal_offset=? AND lag_months=? AND common_count>=?""",
                              (offset,lag,rules["primary_minimum_brokers"])).fetchall()
            array=np.asarray(rows,dtype=float).reshape(-1,len(components))
            diffs.append({"offset":offset,"lag":lag,"components":{k: distribution(array[:,j],extended=True) |
                         {"mean_abs": float(np.abs(array[:,j]).mean()) if rows else None}
                         for j,k in enumerate(components)}})
    comparisons = [compare(conn,a,b) for a,b in [("AF02_FY0","AF02"),("AF03_FY2_minus_FY1","AF03"),
                    ("AF03_all_brokers","AF03"),("AF03_positive_base_pct","AF03"),
                    *((f+"_FY0",f) for f in FACTOR_IDS[2:])]]
    for lag,f in zip(rules["revision_months"],("AF04","AF05","AF06"),strict=True):
        comparisons.extend(compare(conn,a,f,lag=lag,pairs=True) for a in (
            "all_price_scaled","historical_price_scaled","percentage_revision","updated_only_price_scaled"))
    comparisons.extend(compare(conn,a,f,lag=rules["direction_months"],pairs=True)
                       for a,f in zip(("up_updated","down_updated","net_updated"),("AF07","AF08","AF09"),strict=True))
    for item in comparisons:
        if item["alternate"] in {"AF03_positive_base_pct","percentage_revision"}:
            item["mean_absolute_difference"] = None
    quality = query(conn,"""SELECT sum(fy1_consensus_eps<0 AND AF02 IS NOT NULL) af02_negative_eps,
        sum(fy1_consensus_eps=0 AND AF02 IS NOT NULL) af02_zero_eps,
        sum(growth_base_eps<=0) af03_nonpositive_base,
        sum(growth_base_eps>0 AND growth_base_eps<=?) af03_near_zero_positive_base,
        sum(price_gap_risk=1) price_gap_flags, sum(price_gap_risk IS NULL) price_gap_unassessable,
        sum(extreme_revision_risk=1) extreme_revision_flags, sum(extreme_revision_risk IS NULL) extreme_revision_unassessable,
        sum(AF02 IS NOT NULL AND AF03 IS NOT NULL AND AF04 IS NOT NULL AND AF05 IS NOT NULL
            AND AF06 IS NOT NULL AND AF09 IS NOT NULL AND AF10 IS NOT NULL) complete_candidate_set
        FROM eligible""",(rules["positive_eps_denominator_exclusive"],))[0]
    identities = query(conn,"""SELECT sum(AF09 IS NOT NULL) net_rows,
        sum(CASE WHEN AF09 IS NOT NULL AND (AF07 NOT BETWEEN 0 AND 1 OR AF08 NOT BETWEEN 0 AND 1
            OR AF09 NOT BETWEEN -1 AND 1 OR abs(AF09-(AF07-AF08))>1e-12) THEN 1 ELSE 0 END) violations,
        max(abs(AF09-(AF07-AF08))) max_abs_error FROM eligible""")[0]
    if identities["violations"]:
        raise ValueError("修正方向恒等式或范围不成立")
    return {"rows":all_rows,"eligible":n,"groups":by_group,"counts_by_brokers":bins,"thresholds":thresholds,
            "reasons":reasons,"distributions":distributions,"corr":correlations,"pairs":pair_stats,
            "decomposition":diffs,"alternatives":comparisons,"quality":quality,"direction_identity":identities}
