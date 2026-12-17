"""Independently recalculate real dispersion cases from official upstream snapshots."""

from math import isclose
import sqlite3
from statistics import mean, quantiles, stdev


def verify_cases(result: sqlite3.Connection, snapshots: sqlite3.Connection,
                 features: sqlite3.Connection, rules: dict) -> dict:
    """Check the main and alternate statistics with standard-library reference formulas."""
    cases={
        "two_brokers": ("f.valid_broker_count=2",""),
        "four_brokers": ("f.valid_broker_count=4 AND f.AF14 IS NOT NULL",""),
        "many_brokers": ("f.valid_broker_count>=10 AND f.AF14 IS NOT NULL",""),
        "zero_dispersion": ("f.AF11=0",""),
        "negative_forecast": ("l.negative_count>0 AND f.AF11 IS NOT NULL","l"),
        "zero_forecast": ("l.zero_count>0 AND f.AF11 IS NOT NULL","l"),
        "near_zero_mean": ("l.cv_reason='near_zero_consensus'","l"),
        "negative_mean_cv": ("l.consensus_eps<0 AND l.relative_dispersion IS NOT NULL","l"),
        "extreme_forecast": ("f.AF11>=10",""),
        "cross_year_prior_fy2": ("p.lag_fiscal_offset=2 AND f.AF13 IS NOT NULL","p"),
        "entry_and_exit": ("p.entrants>0 AND p.exits>0 AND f.AF13 IS NOT NULL","p"),
        "same_day_heterogeneous_reports": ("p.disputed_source_brokers>0 AND f.AF13 IS NOT NULL","p"),
        "left_censored": ("f.AF13_reason='left_censored' AND f.AF11 IS NOT NULL",""),
        "three_month_pair": ("q.price_scaled_change IS NOT NULL","q"),
    }
    joins={"":"", "l":"""JOIN levels l ON l.stock_code=f.stock_code AND l.research_month=f.research_month
                         AND l.fiscal_offset=1""",
           "p":"""JOIN pairing p ON p.stock_code=f.stock_code AND p.research_month=f.research_month
                         AND p.fiscal_offset=1 AND p.lag_months=1""",
           "q":"""JOIN pairing q ON q.stock_code=f.stock_code AND q.research_month=f.research_month
                         AND q.fiscal_offset=1 AND q.lag_months=3"""}
    tested,skipped,seen=[],[],set()

    def quotes(stock: str, month: str, target: str) -> dict:
        return dict(snapshots.execute("""SELECT broker_name,forecast_eps FROM broker_snapshot
            WHERE stock_code=? AND research_month=? AND forecast_target_date=?""",(stock,month,target)))

    def previous(month: str, lag: int) -> str:
        year, m=map(int,month.split("-"))
        y,j=divmod(year*12+m-1-lag,12)
        return f"{y:04d}-{j+1:02d}"

    def verify(actual: float | None, expected: float | None, name: str) -> float:
        if actual is None or expected is None:
            if actual is not None or expected is not None:
                raise ValueError(f"独立复算缺失判定不一致：{name}")
            return 0.
        if not isclose(actual,expected,rel_tol=1e-11,abs_tol=1e-12):
            raise ValueError(f"独立复算数值不一致：{name}")
        return abs(actual-expected)

    for label,(predicate,join) in cases.items():
        candidates=result.execute(f"""SELECT f.stock_code,f.research_month,f.forecast_target_date,
             f.AF11,f.AF12,f.AF13,f.AF14 FROM factors f {joins[join]}
             WHERE {predicate} ORDER BY f.stock_code,f.research_month LIMIT 30""").fetchall()
        row=next((r for r in candidates if r[:2] not in seen),None)
        if not row:
            skipped.append(label)
            continue
        stock,month,primary_target,*actual=row
        seen.add(row[:2])
        price=features.execute("SELECT close_price FROM rows WHERE stock_code=? AND research_month=?",(stock,month)).fetchone()[0]
        errors=[]
        counts={}
        for offset in (1,0):
            target=primary_target if offset else f"{month[:4]}-12-31"
            now=quotes(stock,month,target)
            d=stdev(now.values()) if len(now)>=rules["minimum_sd_brokers"] else None
            q=quantiles(now.values(),n=4,method="inclusive") if len(now)>=rules["minimum_iqr_brokers"] else None
            iqr=q[2]-q[0] if q else None
            denom=abs(mean(now.values())) if now else 0
            cv=d/denom if d is not None and denom>rules["relative_eps_floor"] else None
            levels=result.execute("""SELECT raw_standard_deviation,price_scaled_dispersion,relative_dispersion,
               raw_iqr,price_scaled_iqr FROM levels WHERE stock_code=? AND research_month=? AND fiscal_offset=?""",
               (stock,month,offset)).fetchone()
            for observed,expected in zip(levels or (None,)*5,
                    (d,d/price if d is not None else None,cv,iqr,iqr/price if iqr is not None else None),strict=True):
                errors.append(verify(observed,expected,label))
            for lag in ((1,3) if offset else (1,)):
                old_month=previous(month,lag)
                old=quotes(stock,old_month,target) if old_month>=rules["snapshot_start"] else {}
                common=now.keys()&old.keys()
                if offset:
                    counts[str(lag)]=len(common)
                diff=None
                if len(common)>=rules["minimum_matched_brokers"]:
                    current=stdev(now[k] for k in common)
                    past=stdev(old[k] for k in common)
                    diff=current-past
                    all_now,all_old=stdev(now.values()),stdev(old.values())
                    expected=(current,past,all_now,all_old,diff,all_now-all_old,all_now-current,past-all_old)
                    stored=result.execute("""SELECT current_matched,previous_matched,current_all,previous_all,
                        matched_delta,all_delta,current_composition,historical_composition FROM pairing
                        WHERE stock_code=? AND research_month=? AND fiscal_offset=? AND lag_months=?""",
                        (stock,month,offset,lag)).fetchone()
                    errors.extend(verify(x,y,label) for x,y in zip(stored,expected,strict=True))
                if offset and lag==1:
                    errors.extend(verify(a,b,label) for a,b in zip(actual,
                        (d,d/price if d is not None else None,diff/price if diff is not None else None,
                         iqr/price if iqr is not None else None),strict=True))
            if offset:
                primary_count=len(now)
        tested.append({"case":label,"month":month,"target_year":int(primary_target[:4]),"brokers":primary_count,
                       "matched_counts":counts,"values_checked":len(errors),"max_error":max(errors,default=0.)})
    if len(tested)<10:
        raise ValueError("正式分歧因子独立复算不足 10 个证券月")
    return {"passed":len(tested),"failed":0,"cases":tested,"missing_types":skipped}
