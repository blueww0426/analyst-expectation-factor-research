"""Independently recalculate representative production rows from upstream snapshots."""

from math import isclose
from statistics import mean
import sqlite3


def verify_cases(result: sqlite3.Connection, snapshots: sqlite3.Connection,
                 features: sqlite3.Connection, rules: dict) -> dict:
    """Cross-check exact target and calendar, update membership and all nine formulas."""
    predicates = {
        "negative_eps": "f.AF02 IS NOT NULL AND f.fy1_consensus_eps<0",
        "zero_eps": "f.AF02=0",
        "growth_sign_crossing": "f.AF03 IS NOT NULL AND f.growth_base_eps<0 AND f.fy1_consensus_eps>0",
        "one_month": "p.lag_months=1 AND p.factor IS NOT NULL",
        "three_month": "p.lag_months=3 AND p.factor IS NOT NULL",
        "six_month": "p.lag_months=6 AND p.factor IS NOT NULL",
        "rollover_prior_fy2": "p.lag_months=1 AND p.lag_fiscal_offset=2 AND p.factor IS NOT NULL",
        "entrants_and_exits": "p.lag_months=1 AND p.entrants>0 AND p.exits>0 AND p.factor IS NOT NULL",
        "expiration": "p.lag_months=3 AND p.expired_exits>0 AND p.factor IS NOT NULL",
        "zero_revision": "p.lag_months=1 AND p.factor=0",
        "same_day_disagreement": "p.lag_months=1 AND p.disputed_tie_brokers>0 AND p.factor IS NOT NULL",
        "new_unchanged": "p.lag_months=1 AND p.updated_unchanged>0 AND p.factor IS NOT NULL",
        "second_difference": "f.AF10 IS NOT NULL AND f.AF10<>0",
        "left_censored": "f.research_month='2018-01' AND f.AF06_reason='left_censored' AND f.AF02 IS NOT NULL",
    }
    cases, missing, seen = [], [], set()
    threshold = rules["primary_minimum_brokers"]
    tolerance = rules["unchanged_eps_tolerance"]
    first = rules["snapshot_start"]

    def brokers(stock: str, month: str, target: str) -> dict:
        rows = snapshots.execute("""SELECT broker_name,forecast_eps FROM broker_snapshot
            WHERE stock_code=? AND research_month=? AND forecast_target_date=?""",(stock,month,target))
        return dict(rows)

    def prev(month: str, lag: int) -> str:
        y,m=map(int,month.split("-"))
        quotient,remainder=divmod(y*12+m-1-lag,12)
        return f"{quotient:04d}-{remainder+1:02d}"

    for label, predicate in predicates.items():
        joined = "JOIN pairing p ON p.stock_code=f.stock_code AND p.research_month=f.research_month AND p.fiscal_offset=1" if "p." in predicate else ""
        candidates = result.execute(f"""SELECT f.stock_code,f.research_month,f.target_date_FY1,
            f.target_date_FY0,f.AF02,f.AF03,f.AF04,f.AF05,f.AF06,f.AF07,f.AF08,f.AF09,f.AF10
            FROM factors f {joined} WHERE {predicate} LIMIT 24""").fetchall()
        picked = next((c for c in candidates if c[:2] not in seen), None)
        if not picked:
            missing.append(label)
            continue
        stock,month,target,base,*stored = picked
        seen.add(picked[:2])
        price = features.execute("SELECT close_price FROM rows WHERE stock_code=? AND research_month=?",(stock,month)).fetchone()[0]
        now=brokers(stock,month,target)
        old_fy=brokers(stock,month,base)
        overlap=list(now.keys() & old_fy.keys())
        eps=mean(now.values())/price if len(now)>=threshold else None
        g=mean([now[k]-old_fy[k] for k in overlap])/price if len(overlap)>=threshold else None
        benchmark=[eps,g]
        revisions={}
        count_by_lag={}
        decomp_errors=[]
        for lag in (1,3,6):
            historical=prev(month,lag)
            old=brokers(stock,historical,target) if historical>=first else {}
            common=now.keys()&old.keys()
            delta=[now[k]-old[k] for k in common]
            benchmark.append(mean(delta)/price if len(delta)>=threshold else None)
            revisions[lag]=delta
            count_by_lag[str(lag)]=len(common)
            p=result.execute("""SELECT common_count,entrants,exits,all_delta_eps,matched_delta_eps,
                current_composition,historical_composition FROM pairing WHERE stock_code=? AND research_month=?
                AND fiscal_offset=1 AND lag_months=?""",(stock,month,lag)).fetchone()
            if p:
                observed = historical >= first and features.execute(
                    "SELECT 1 FROM rows WHERE stock_code=? AND research_month=?",(stock,historical)).fetchone()
                entries = len(now.keys()-old.keys()) if observed else None
                exits = len(old.keys()-now.keys()) if observed else None
                assert p[:3]==(len(common),entries,exits),label
                if common:
                    ca,pa=mean(now.values()),mean(old.values())
                    cm,pm=mean([now[k] for k in common]),mean([old[k] for k in common])
                    errors=[abs(a-b) for a,b in zip(p[3:],(ca-pa,cm-pm,ca-cm,pm-pa),strict=True)]
                    assert max(errors)<1e-10,label
                    decomp_errors+=errors
        dx=revisions[1]
        if len(dx)>=threshold:
            u=sum(d>tolerance for d in dx)
            d=sum(d<-tolerance for d in dx)
            benchmark.extend((u/len(dx),d/len(dx),(u-d)/len(dx)))
        else:
            benchmark.extend((None,None,None))
        p1,p2=(brokers(stock,prev(month,lag),target) if prev(month,lag)>=first else {} for lag in (1,2))
        common=[k for k in now if k in p1 and k in p2]
        benchmark.append(mean([(now[k]-p1[k])-(p1[k]-p2[k]) for k in common])/price
                         if len(common)>=threshold else None)
        errors=[]
        for a,b in zip(stored,benchmark,strict=True):
            if a is None or b is None:
                assert a is None and b is None,label
            else:
                assert isclose(a,b,rel_tol=1e-12,abs_tol=1e-12),label
                errors.append(abs(a-b))
        cases.append({"case":label,"month":month,"target_year":int(target[:4]),
                      "matched_counts":count_by_lag,"three_way":len(common),
                      "factors_compared":len(errors),"max_error":max(errors,default=0),
                      "max_decomposition_error":max(decomp_errors,default=0)})
    if len(cases)<10:
        raise ValueError("正式样本独立复算不足十例")
    return {"passed":len(cases),"failed":0,"missing_cases":missing,"cases":cases}
