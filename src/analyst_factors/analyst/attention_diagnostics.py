"""Coverage, seasonality, window and contemporaneous correlations for attention counts."""

from collections import defaultdict
from itertools import combinations
from pathlib import Path
import sqlite3

import numpy as np

from analyst_factors.factors.baseline import CONTROL_IDS
from analyst_factors.factors.baseline_stage import distribution
from .attention_engine import ATTENTION_IDS
from .coverage_diagnostics import query
from .dispersion_diagnostics import correlations
from .dispersion_engine import IDS
from .revision_engine import FACTOR_IDS


def correlate(conn: sqlite3.Connection) -> list[dict]:
    """Pair values from the same signal month, including ties in count ranks."""
    ids=(*ATTENTION_IDS,"AF15_log","AF17_log",*FACTOR_IDS,*IDS,*CONTROL_IDS)
    rows=conn.execute(f"""SELECT e.research_month,{','.join('e.'+k for k in ids[:6])},
            {','.join('v.'+k for k in FACTOR_IDS)},{','.join('d.'+k for k in IDS)},
            {','.join('b.'+k for k in CONTROL_IDS)}
            FROM eligible e JOIN revised.factors v USING(stock_code,research_month)
            JOIN dispersion.factors d USING(stock_code,research_month)
            JOIN controls.controls b USING(stock_code,research_month)
            ORDER BY e.research_month,e.stock_code""").fetchall()
    if len(rows)!=conn.execute("SELECT count(*) FROM eligible").fetchone()[0]:
        raise ValueError("同期相关性关联改变了基础合格池")
    matrix=np.asarray([r[1:] for r in rows],dtype=float)
    groups=defaultdict(list)
    for i,rec in enumerate(rows):
        groups[rec[0]].append(i)
    output=[]
    for i,j in combinations(range(len(ids)),2):
        if i>=len(ATTENTION_IDS):
            break
        if j in (4,5) and (i,j) not in ((0,4),(2,5)):
            continue
        x,y=matrix[:,i],matrix[:,j]
        n,p,r=correlations(x,y)
        by_month=[correlations(x[g],y[g]) for g in groups.values()]
        valid=[rec for rec in by_month if rec[1] is not None]
        pearson=[a[1] for a in valid]
        spearman=[a[2] for a in valid]
        insufficient=sum(a[0]<2 for a in by_month)
        output.append(dict(left=ids[i],right=ids[j],common=n,pearson=p,spearman=r,
            valid_months=len(valid),insufficient_months=insufficient,
            constant_months=len(by_month)-insufficient-len(valid),
            monthly_pearson=distribution(np.asarray(pearson),extended=True) |
                {"mean":float(np.mean(pearson)) if pearson else None},
            monthly_spearman=distribution(np.asarray(spearman),extended=True) |
                {"mean":float(np.mean(spearman)) if spearman else None},
            months=[dict(month=m,common=rec[0],pearson=rec[1],spearman=rec[2])
                    for m,rec in zip(groups,by_month,strict=True)]))
    return output


def summarize(conn: sqlite3.Connection, sources: dict[str,Path]) -> dict:
    """Verify unchanged keys and describe data coverage using signal-side inputs only."""
    for alias,path in sources.items():
        conn.execute(f"ATTACH DATABASE ? AS {alias}",(path.resolve().as_uri()+"?mode=ro",))
    for upstream in ("panel.rows","revised.factors","dispersion.factors"):
        for left,right in ((upstream,"factors"),("factors",upstream)):
            if conn.execute(f"SELECT stock_code,research_month FROM {left} EXCEPT SELECT stock_code,research_month FROM {right} LIMIT 1").fetchone():
                raise ValueError("基础证券月主键不一致")
        if conn.execute(f"""SELECT 1 FROM factors f JOIN {upstream} u USING(stock_code,research_month)
             WHERE f.universe_eligible!=u.universe_eligible LIMIT 1""").fetchone():
            raise ValueError("原股票池资格发生变化")
    conn.execute("""CREATE TEMP TABLE eligible AS SELECT f.*,x.industry_code,x.listing_age,x.total_market_cap,
        x.sample_split_main,x.sample_split_extended,b.BF11,CASE WHEN v.AF02 IS NOT NULL THEN 'eps_available'
        ELSE 'eps_unavailable' END eps_status
        FROM factors f JOIN panel.rows x USING(stock_code,research_month)
        JOIN controls.controls b USING(stock_code,research_month)
        JOIN revised.factors v USING(stock_code,research_month) WHERE f.universe_eligible=1""")
    conn.execute("CREATE UNIQUE INDEX eligible_keys ON eligible(stock_code,research_month)")
    n=conn.execute("SELECT count(*) FROM eligible").fetchone()[0]
    actual=conn.execute("SELECT count(*),sum(universe_eligible) FROM factors").fetchone()
    if actual[1]!=n or n!=conn.execute("SELECT count(*) FROM details").fetchone()[0]:
        raise ValueError("诊断表覆盖未对齐历史合格池")
    base="count(*) eligible,"+",".join(f"count({k}) {k},sum({k}=0) {k}_zero,avg({k}) {k}_mean" for k in ATTENTION_IDS)
    dimensions={"monthly":"research_month","annual":"substr(research_month,1,4)",
                "industry":"coalesce(industry_code,'UNKNOWN')","main_split":"sample_split_main",
                "extended_split":"sample_split_extended","eps_status":"eps_status",
                "listing_age":"CASE WHEN listing_age<250 THEN '120–249' WHEN listing_age<750 THEN '250–749' WHEN listing_age<1500 THEN '750–1499' ELSE '1500+' END"}
    groups={name:query(conn,f"SELECT {expr} period,{base} FROM eligible GROUP BY 1 ORDER BY 1")
            for name,expr in dimensions.items()}
    for name,col in (("size","total_market_cap"),("illiquidity","BF11")):
        groups[name]=query(conn,f"""WITH ranked AS (SELECT *,ntile(5) OVER(PARTITION BY research_month ORDER BY {col},stock_code) period
            FROM eligible WHERE {col} IS NOT NULL) SELECT cast(period AS TEXT) period,{base} FROM ranked GROUP BY 1
            UNION ALL SELECT 'UNKNOWN',{base} FROM eligible WHERE {col} IS NULL""")
    fields=(*ATTENTION_IDS,"AF15_log","AF17_log","AF16_count_change","valid_analyst_count","activity_analyst_count",
            "activity_broker_count","report_count_previous_60","reports_including_blank_30")
    matrix=np.asarray(conn.execute(f"""SELECT {','.join(fields)} FROM eligible JOIN details
        USING(stock_code,research_month)""").fetchall(),dtype=float)
    distributions={name:distribution(matrix[:,i],extended=True) |
        {"zero":int((matrix[:,i]==0).sum())} for i,name in enumerate(fields)}
    freq={name:query(conn,f"SELECT {name} value,count(*) securities_months FROM eligible JOIN details USING(stock_code,research_month) GROUP BY 1 ORDER BY 1")
          for name in ("AF15","AF17","AF16_count_change","valid_analyst_count","report_count_previous_60")}
    by_month=defaultdict(list)
    for month,count in conn.execute("SELECT substr(research_month,6,2),AF17 FROM eligible WHERE AF17 IS NOT NULL"):
        by_month[month].append(count)
    seasonal=[dict(month=k,mean=float(np.mean(v)),median=float(np.median(v)),
                   observations=len(v),positive=int(np.count_nonzero(v))) for k,v in sorted(by_month.items())]
    reasons={f:query(conn,f"SELECT {f}_reason reason,count(*) rows FROM eligible GROUP BY 1 ORDER BY 1") for f in ATTENTION_IDS}
    last={f:conn.execute(f"SELECT max(research_month) FROM eligible WHERE {f} IS NOT NULL").fetchone()[0] for f in ATTENTION_IDS}
    edge=query(conn,"""SELECT e.research_month,count(*) eligible,sum(right_censored_flag) censored,
         sum(valid_broker_count>0) raw_positive_brokers,sum(distinct_report_count>0) raw_positive_reports,
         sum(valid_broker_count) raw_broker_instances,sum(distinct_report_count) raw_report_instances
         FROM eligible e JOIN details d USING(stock_code,research_month)
         WHERE right_censored_flag=1 GROUP BY 1 ORDER BY 1""")
    movement=query(conn,"""SELECT cross_year,count(*) observed,sum(broker_entry_count) entries,
        sum(broker_exit_count) exits,sum(broker_overlap_count) overlap,sum(exit_expired) expired,
        sum(exit_target_rolloff) target_rolloff,sum(exit_other) other,
        sum(abs(relative_minus_fixed)>1e-12) changes_affected_by_fiscal_scope,
        avg(abs(relative_minus_fixed)) mean_absolute_effect,sum(current_brokers-previous_brokers) net
        FROM movement WHERE missing_reason='observed_change' GROUP BY 1 ORDER BY 1""")
    if conn.execute("""SELECT 1 FROM movement m JOIN factors f USING(stock_code,research_month)
        WHERE f.AF16_count_change!=broker_entry_count-broker_exit_count OR broker_exit_count!=exit_expired+exit_target_rolloff+exit_other LIMIT 1""").fetchone():
        raise ValueError("券商变化诊断未通过")
    altdefs=[("AF15",k) for k in ("broker_30","broker_60","broker_180","brokers_FY0","brokers_FY1","brokers_FY2")]
    altdefs += [("AF17",k) for k in ("reports_60","reports_90","reports_FY0","reports_FY1","reports_FY2","reports_including_blank_30")]
    altdefs += [("AF18",k) for k in ("AF18_monthly_difference","AF18_two_30_log","AF18_raw_intensity")]
    altdefs += [("AF16",k) for k in ("AF16_3M","AF16_6M","fixed_target_change")]
    alternatives=[]
    for main,alt in altdefs:
        rows=np.asarray(conn.execute(f"""SELECT {main},{alt} FROM eligible JOIN details USING(stock_code,research_month)
             JOIN movement USING(stock_code,research_month)""").fetchall(),dtype=float)
        x,y=rows.T
        both=np.isfinite(x)&np.isfinite(y)
        count,p,r=correlations(x,y)
        alternatives.append(dict(primary=main,alternate=alt,common=count,
            valid_alternate=int(np.isfinite(y).sum()),positive_alternate=int((y>0).sum()),
            only_primary=int((np.isfinite(x)&~np.isfinite(y)).sum()),
            only_alternate=int((~np.isfinite(x)&np.isfinite(y)).sum()),
            mean_main=float(np.mean(x[both])) if count else None,
            mean_alt=float(np.mean(y[both])) if count else None,pearson=p,spearman=r))
    joint=query(conn,"""SELECT CASE WHEN e.AF15 IS NULL THEN 'unavailable'
        WHEN e.AF15=0 THEN 'zero' WHEN e.AF15=1 THEN 'one'
        WHEN e.AF15<4 THEN 'two_or_three' ELSE 'four_plus' END coverage,count(*) rows,
        count(v.AF02) eps,count(v.AF04) revision,count(d.AF11) deviation,count(d.AF14) iqr,
        sum(v.AF04=0) zero_revision,sum(d.AF11=0) zero_deviation
        FROM eligible e JOIN revised.factors v USING(stock_code,research_month)
        JOIN dispersion.factors d USING(stock_code,research_month) GROUP BY 1 ORDER BY 1""")
    quality=query(conn,"""SELECT sum(blank_only_30) blank_events_30,
      sum(blank_only_90) blank_events_90,sum(conflicting_report_identity_count>0) with_report_conflicts,
      sum(invalid_report_identity_count>0) with_invalid_report_id,sum(unknown_broker_count>0) with_unknown_broker
      FROM details""")[0]
    return dict(rows=actual[0],eligible=n,groups=groups,distributions=distributions,freq=freq,seasonal=seasonal,
                reasons=reasons,last_available=last,edge=edge,movement=movement,alternatives=alternatives,
                joint_coverage=joint,quality=quality,correlations=correlate(conn))
