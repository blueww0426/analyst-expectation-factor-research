"""Signal-only distributions, contemporaneous correlations and RQ4 diagnostics."""

from collections import defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import sqlite3

import numpy as np

from analyst_factors.factors.analyst_dispersion import sample_sd
from analyst_factors.factors.baseline import CONTROL_IDS
from analyst_factors.factors.baseline_stage import distribution, paired_correlation
from .consensus import METHODS, Report, snapshots
from .coverage_diagnostics import query
from .dispersion_engine import IDS
from .revision_engine import FACTOR_IDS


def ranks(values: np.ndarray) -> np.ndarray:
    """Assign average one-based ranks to exact ties."""
    _, inverse, counts=np.unique(values,return_inverse=True,return_counts=True)
    return (np.cumsum(counts)-(counts-1)/2)[inverse]


def correlations(x: np.ndarray, y: np.ndarray) -> tuple[int,float | None,float | None]:
    """Pairwise-complete Pearson and Spearman, undefined if a vector is constant."""
    valid=np.isfinite(x)&np.isfinite(y)
    first,second=x[valid],y[valid]
    n,pearson=paired_correlation(first,second)
    spearman=paired_correlation(ranks(first),ranks(second))[1] if pearson is not None else None
    return n,pearson,spearman


def factor_correlations(conn: sqlite3.Connection) -> list[dict]:
    """Use pairwise ranks computed within each contemporaneous month."""
    additions=("AF12_CV","valid_broker_count","raw_iqr")
    fields=(*IDS,*additions,*FACTOR_IDS,*CONTROL_IDS)
    records=conn.execute(f"""SELECT e.research_month,
        {','.join('e.'+k for k in IDS)}, l.relative_dispersion,e.valid_broker_count,l.raw_iqr,
        {','.join('v.'+k for k in FACTOR_IDS)},{','.join('b.'+k for k in CONTROL_IDS)}
        FROM eligible e JOIN revised.factors v USING(stock_code,research_month)
        JOIN controls.controls b USING(stock_code,research_month)
        LEFT JOIN levels l ON l.stock_code=e.stock_code AND l.research_month=e.research_month AND l.fiscal_offset=1
        ORDER BY e.research_month,e.stock_code""").fetchall()
    if len(records)!=conn.execute("SELECT count(*) FROM eligible").fetchone()[0]:
        raise ValueError("同期因素的左关联改变了合格样本")
    data=np.asarray([r[1:] for r in records],dtype=float)
    months=defaultdict(list)
    for i,row in enumerate(records):
        months[row[0]].append(i)
    groups=[np.asarray(indices,dtype=np.intp) for indices in months.values()]
    output=[]
    for i,j in combinations(range(len(fields)),2):
        if i>=len(IDS)+len(additions) or i>=len(IDS) and j>=len(IDS)+len(additions):
            continue
        n,pearson,spearman=correlations(data[:,i],data[:,j])
        per_month=[correlations(data[g,i],data[g,j]) for g in groups]
        p=[row[1] for row in per_month if row[1] is not None]
        r=[row[2] for row in per_month if row[2] is not None]
        output.append(dict(left=fields[i],right=fields[j],common=n,pearson=pearson,spearman=spearman,
                           monthly_pearson=float(np.mean(p)) if p else None,
                           monthly_spearman=float(np.mean(r)) if r else None,
                           pearson_months=len(p),spearman_months=len(r),
                           monthly_counts=[{"month":month,"common": item[0],"pearson":item[1],"spearman":item[2]}
                                           for month,item in zip(months,per_month,strict=True)]))
    return output


def rq4(conn: sqlite3.Connection, forecasts: sqlite3.Connection, rules: dict) -> dict:
    """Rebuild contribution sets on a deterministic stratified sample using Stage 04-A selection."""
    conn.create_function("stable_order",2,lambda code,month:sha256(f"{code}|{month}".encode()).hexdigest(),deterministic=True)
    records=conn.execute("""WITH ranked AS (
        SELECT stock_code,research_month,l.forecast_target_date,f.signal_date,l.raw_standard_deviation,l.valid_broker_count,
        row_number() OVER (PARTITION BY substr(research_month,1,4),
          CASE WHEN l.valid_broker_count<=3 THEN 1 WHEN l.valid_broker_count<=7 THEN 2 ELSE 3 END
          ORDER BY stable_order(stock_code,research_month),stock_code,research_month) rank
        FROM levels l JOIN panel.rows f USING(stock_code,research_month)
        WHERE l.fiscal_offset=? AND l.raw_standard_deviation IS NOT NULL)
        SELECT stock_code,research_month,forecast_target_date,signal_date,raw_standard_deviation,valid_broker_count
        FROM ranked WHERE rank<=? ORDER BY research_month,stock_code""",
        (rules["primary_fiscal_offset"],rules["rq4_samples_per_year_and_coverage_group"])).fetchall()
    vectors = defaultdict(list)
    unit_counts = defaultdict(list)
    window_sizes=tuple(rules["rq4_windows"])
    main_window=rules["window_days"]
    for stock,_,target,day,reference,reference_count in records:
        data=forecasts.execute("""SELECT report_id,report_date,publication_date,availability_date,
            broker_name,forecast_eps,analyst_ids FROM forecast
            WHERE stock_code=? AND target_date=? AND date_status='valid' AND eps_status='valid'
              AND report_id IS NOT NULL AND availability_date<=? AND publication_date<=target_date""",
              (stock,target,day)).fetchall()
        rows=[Report(*r[:6],tuple(r[6].split("|")) if r[6] else ()) for r in data]
        snap=snapshots(rows,day,window_sizes,main_window)
        for window in window_sizes:
            for method in METHODS:
                units=snap[window][3][method]
                sd=sample_sd(u.eps for u in units)
                if window==main_window and method=="broker_latest" and (
                        len(units)!=reference_count or sd is None or not np.isclose(sd,reference,rtol=1e-12,atol=1e-12)):
                    raise ValueError("RQ4 重建的主窗券商分歧与正式快照不一致")
                vectors[window,method].append(sd)
                unit_counts[window,method].append(len(units))
    rows=[]
    for (window,method),values in vectors.items():
        numeric=np.asarray(values,dtype=float)
        ref=np.asarray(vectors[main_window,"broker_latest"],dtype=float)
        valid=np.isfinite(numeric)&np.isfinite(ref)
        paired,p,s=correlations(numeric,ref)
        rows.append({"window":window,"unit":method,"covered":int(np.isfinite(numeric).sum()),
                     "mean_units":float(np.mean(unit_counts[window,method])),
                     "common_with_main":paired,"common_pearson":p,"common_spearman":s,
                     "mean_absolute_difference":float(np.abs(numeric[valid]-ref[valid]).mean()) if paired else None,
                     "distribution":distribution(numeric,extended=True)})
    within_window=[]
    for window in window_sizes:
        for first,second in combinations(METHODS,2):
            x=np.asarray(vectors[window,first],dtype=float)
            y=np.asarray(vectors[window,second],dtype=float)
            common,p,r=correlations(x,y)
            valid=np.isfinite(x)&np.isfinite(y)
            within_window.append(dict(window=window,left=first,right=second,common=common,pearson=p,
                spearman=r,mean_absolute_difference=float(np.abs(x[valid]-y[valid]).mean()) if common else None))
    return {"sample":len(records),"years":sorted({r[1][:4] for r in records}),
            "sample_rule":"same FY1 keys stratified by year and 2–3 / 4–7 / 8+ main-window brokers",
            "versus_main":rows,"within_window_methods":within_window}


def summary(conn: sqlite3.Connection, features: Path, controls: Path, revised: Path, rules: dict) -> dict:
    """Build aggregates with an invariant Stage 03-B eligible denominator."""
    for alias,path in (("panel",features),("controls",controls),("revised",revised)):
        conn.execute(f"ATTACH DATABASE ? AS {alias}",(path.resolve().as_uri()+"?mode=ro",))
    for left,right in (("factors","panel.rows"),("panel.rows","factors"),("factors","revised.factors"),("revised.factors","factors")):
        if conn.execute(f"SELECT stock_code,research_month FROM {left} EXCEPT SELECT stock_code,research_month FROM {right} LIMIT 1").fetchone():
            raise ValueError("因子表未保留正式证券月主键")
    if conn.execute("""SELECT 1 FROM factors f JOIN panel.rows p USING(stock_code,research_month)
         JOIN revised.factors r USING(stock_code,research_month)
         WHERE f.universe_eligible!=p.universe_eligible OR f.universe_eligible!=r.universe_eligible LIMIT 1""").fetchone():
        raise ValueError("历史股票池资格发生变化")
    conn.execute("""CREATE TEMP TABLE eligible AS SELECT f.*,p.industry_code,p.total_market_cap,p.listing_age,
          p.sample_split_main,p.sample_split_extended,b.BF11 FROM factors f JOIN panel.rows p USING(stock_code,research_month)
          JOIN controls.controls b USING(stock_code,research_month) WHERE p.universe_eligible=1""")
    conn.execute("CREATE UNIQUE INDEX eligible_key ON eligible(stock_code,research_month)")
    n=conn.execute("SELECT count(*) FROM eligible").fetchone()[0]
    n_rows=conn.execute("SELECT count(*) FROM factors").fetchone()[0]
    if n!=conn.execute("SELECT sum(universe_eligible) FROM panel.rows").fetchone()[0]:
        raise ValueError("量价控制关联丢失合格键")
    counts="count(*) eligible,"+",".join(f"count({k}) {k}" for k in IDS)
    counts+=","+",".join(f"sum(valid_broker_count>={k}) fy1_ge_{k},sum(alternative_broker_count>={k}) fy0_ge_{k}"
                         for k in rules["broker_thresholds"])
    groups={k:query(conn,f"SELECT {expr} period,{counts} FROM eligible GROUP BY 1 ORDER BY 1")
            for k,expr in (("monthly","research_month"),("annual","substr(research_month,1,4)"),
                           ("industry","coalesce(industry_code,'UNKNOWN')"),("main_split","sample_split_main"),
                           ("extended_split","sample_split_extended"),
                           ("listing_age","CASE WHEN listing_age<250 THEN '120–249' WHEN listing_age<750 THEN '250–749' WHEN listing_age<1500 THEN '750–1499' ELSE '1500+' END"))}
    for key, field in (("size","total_market_cap"),("illiquidity","BF11")):
        groups[key]=query(conn,f"""WITH ranked AS (SELECT *,ntile(5) OVER (PARTITION BY research_month
            ORDER BY {field},stock_code) period FROM eligible WHERE {field} IS NOT NULL)
            SELECT cast(period AS TEXT) period,{counts} FROM ranked GROUP BY 1
            UNION ALL SELECT 'UNKNOWN',{counts} FROM eligible WHERE {field} IS NULL""")
    reasons={k: query(conn,f"SELECT {k}_reason reason,count(*) rows FROM eligible GROUP BY 1 ORDER BY 1")
             for k in IDS}
    counts_by_brokers = {k:query(conn,f"SELECT {k} brokers,count(*) rows FROM eligible GROUP BY 1 ORDER BY 1")
                         for k in ("valid_broker_count","alternative_broker_count","matched_broker_count")}
    thresholds={k:{str(t):sum(x["rows"] for x in rows if x["brokers"]>=t) for t in rules["broker_thresholds"]}
                for k,rows in counts_by_brokers.items()}
    value_fields=(*IDS,"AF12_CV","raw_iqr","AF11_FY0","AF12_FY0","AF13_FY0","AF14_FY0",
                  "AF13_3M","AF13_all","AF13_past_price")
    data=np.asarray(conn.execute("""SELECT e.AF11,e.AF12,e.AF13,e.AF14,l.relative_dispersion,l.raw_iqr,
        a.raw_standard_deviation,a.price_scaled_dispersion,p0.price_scaled_change,a.price_scaled_iqr,
        pl.price_scaled_change,p.all_price_scaled,p.past_price_scaled FROM eligible e
        LEFT JOIN levels l ON l.stock_code=e.stock_code AND l.research_month=e.research_month AND l.fiscal_offset=1
        LEFT JOIN levels a ON a.stock_code=e.stock_code AND a.research_month=e.research_month AND a.fiscal_offset=0
        LEFT JOIN pairing p ON p.stock_code=e.stock_code AND p.research_month=e.research_month AND p.fiscal_offset=1 AND p.lag_months=1
        LEFT JOIN pairing p0 ON p0.stock_code=e.stock_code AND p0.research_month=e.research_month AND p0.fiscal_offset=0 AND p0.lag_months=1
        LEFT JOIN pairing pl ON pl.stock_code=e.stock_code AND pl.research_month=e.research_month AND pl.fiscal_offset=1 AND pl.lag_months=3""").fetchall(),dtype=float)
    if len(data)!=n:
        raise ValueError("替代定义关联扩张了样本")
    stats={k: distribution(data[:,i],extended=True) | {"zero":int((data[:,i]==0).sum())}
           for i,k in enumerate(value_fields)}
    alternatives=[]
    for a,b in (("AF11","AF12"),("AF12","AF12_CV"),("AF11","raw_iqr"),("AF12","AF14"),
                ("AF11","AF11_FY0"),("AF12","AF12_FY0"),("AF13","AF13_FY0"),("AF14","AF14_FY0"),
                ("AF13","AF13_3M"),("AF13","AF13_all"),("AF13","AF13_past_price")):
        x,y=data[:,value_fields.index(a)],data[:,value_fields.index(b)]
        valid=np.isfinite(x)&np.isfinite(y)
        c,p,r=correlations(x,y)
        alternatives.append(dict(main=a,alternate=b,common=c,main_only=int((np.isfinite(x)&~np.isfinite(y)).sum()),
            alternative_only=int((~np.isfinite(x)&np.isfinite(y)).sum()),pearson=p,spearman=r,
            main_distribution=distribution(x[valid],extended=True),alternate_distribution=distribution(y[valid],extended=True),
            mean_absolute_difference=(float(np.abs(x[valid]-y[valid]).mean()) if c and
                (a,b) not in {("AF11","AF12"),("AF12","AF12_CV")} else None)))
    pairing=query(conn,"""SELECT fiscal_offset,lag_months,count(*) row_count,sum(matched_broker_count>=2) matched,
        sum(lag_fiscal_offset>fiscal_offset AND matched_broker_count>=2) rollover,sum(entrants) entrants,
        sum(exits) exits,sum(expired_exits) expired_exits,sum(confirmed_updates) confirmed_updates,
        sum(disputed_source_brokers>0) same_day_tie_rows FROM pairing GROUP BY 1,2 ORDER BY 1,2""")
    components=("all_delta","matched_delta","current_composition","historical_composition")
    for row in pairing:
        vals=np.asarray(conn.execute(f"""SELECT {','.join(components)} FROM pairing WHERE fiscal_offset=? AND lag_months=?
            AND current_composition IS NOT NULL""",(row["fiscal_offset"],row["lag_months"])).fetchall(),dtype=float).reshape(-1,4)
        row["components"]={name:distribution(vals[:,i],extended=True) |
                           {"mean_abs":float(np.abs(vals[:,i]).mean()) if len(vals) else None} for i,name in enumerate(components)}
    by_count=query(conn,"""SELECT valid_broker_count brokers,count(*) rows,count(raw_standard_deviation) valid_sd,
        avg(raw_standard_deviation) mean_sd,avg(price_scaled_dispersion) mean_price_sd,
        avg(raw_iqr) mean_iqr,avg(price_scaled_iqr) mean_price_iqr
        FROM levels WHERE fiscal_offset=1 GROUP BY 1 ORDER BY 1""")
    for row in by_count:
        values=np.array(conn.execute("""SELECT raw_standard_deviation FROM levels
              WHERE fiscal_offset=1 AND valid_broker_count=? AND raw_standard_deviation IS NOT NULL""",(row["brokers"],)).fetchall(),
              dtype=float).ravel()
        row["sd_distribution"]=distribution(values,extended=True)
    risk=query(conn,"""SELECT count(*) covered, sum(negative_count>0) with_negative_eps,sum(zero_count>0) with_zero_eps,
        sum(relative_dispersion IS NULL AND raw_standard_deviation IS NOT NULL) near_zero_excluded,
        sum(consensus_eps<0 AND relative_dispersion IS NOT NULL) negative_mean_valid,
        sum(f.price_gap_risk=1 AND f.AF12 IS NOT NULL) flagged_af12,
        sum(f.extreme_revision_risk=1 AND f.AF13 IS NOT NULL) flagged_af13
        FROM levels l JOIN factors f USING(stock_code,research_month) WHERE l.fiscal_offset=1""")[0]
    probe=query(conn,"""SELECT count(*) common,
        avg(abs(raw_standard_deviation-sd_without_farthest)) mean_abs_sd_delta,
        avg(abs(raw_iqr-iqr_without_farthest)) mean_abs_iqr_delta,
        avg(CASE WHEN raw_standard_deviation>0 AND raw_iqr>0 THEN
            abs(raw_standard_deviation-sd_without_farthest)/raw_standard_deviation END) mean_relative_sd_delta,
        avg(CASE WHEN raw_standard_deviation>0 AND raw_iqr>0 THEN
            abs(raw_iqr-iqr_without_farthest)/raw_iqr END) mean_relative_iqr_delta,
        sum(raw_standard_deviation>0 AND raw_iqr>0) positive_both
        FROM levels WHERE fiscal_offset=1 AND sd_without_farthest IS NOT NULL AND iqr_without_farthest IS NOT NULL""")[0]
    violations=conn.execute("""SELECT count(*) FROM pairing WHERE current_composition IS NOT NULL AND
          abs(all_delta-matched_delta-current_composition-historical_composition)>1e-10""").fetchone()[0]
    if violations:
        raise ValueError("正式分歧变化构成恒等式出现差异")
    return {"rows":n_rows,"eligible":n,"groups":groups,"reasons":reasons,"counts_by_brokers":counts_by_brokers,
            "thresholds":thresholds,"distributions":stats,"alternatives":alternatives,"pairing":pairing,
            "by_count":by_count,"risk":risk,"outlier_probe":probe,"correlations":factor_correlations(conn)}
