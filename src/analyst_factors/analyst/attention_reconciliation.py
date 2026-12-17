"""Independent real-data reconciliation using original text in the frozen normalized archive."""

from collections import defaultdict
from datetime import date,timedelta
from math import isclose,isfinite,log1p
import re
import sqlite3

from analyst_factors.data.calendar import TradingCalendar


def validate(result: sqlite3.Connection, forecast: sqlite3.Connection, calendar: TradingCalendar, rules: dict) -> dict:
    """Select contrasting real securities-months and count original text independently."""
    choices={
        "zero_broker":"f.AF15=0",
        "high_broker":"f.AF15>=20",
        "zero_recent_reports":"f.AF17=0 AND f.AF15>0",
        "high_report_activity":"f.AF17>=10",
        "multiple_broker_entry_exit":"m.broker_entry_count>=2 AND m.broker_exit_count>=2",
        "cross_year_target_rollover":"m.cross_year=1 AND abs(m.relative_minus_fixed)>1e-12",
        "attention_rises":"f.AF18>1",
        "attention_falls":"f.AF18 < -1",
        "fy_report_dedup":"d.reports_FY0+d.reports_FY1+d.reports_FY2>f.AF17",
        "joint_signature":"d.valid_analyst_count>=12 AND f.AF17>=3",
        "blank_eps_alternative":"d.blank_only_30>0 AND f.AF17 IS NOT NULL",
        "october_right_censor":"f.research_month='2026-10' AND d.valid_broker_count>0",
        "november_right_censor":"f.research_month='2026-11' AND d.valid_broker_count>0",
        "calendar_age_boundary":"f.AF17>=3",
    }
    w,r,total=(rules[k] for k in ("broker_window_days","report_window_days","attention_total_window_days"))
    lo=date.fromisoformat(rules["first_observed_publication"])
    hi=date.fromisoformat(rules["last_observed_publication"])
    checked,missing,used=[],[],set()

    def raw(stock: str):
        return forecast.execute("""SELECT raw_report_date,raw_target,raw_report_id,raw_published,
            raw_signature,raw_broker,raw_eps FROM forecast WHERE stock_code=?""",(stock,)).fetchall()

    def independent(rows, day, targets):
        cutoff=date.fromisoformat(day)
        id_rows=defaultdict(list)
        for written, target, rid,pub,authors,broker,eps in rows:
            if not rid.strip():
                continue
            try:
                event=date.fromisoformat(pub.strip())
                made=date.fromisoformat(written.strip())
                deadline=date.fromisoformat(target.strip())
            except ValueError:
                continue
            if event<made or event>deadline:
                continue
            available=calendar.next(event.isoformat())
            if not available or available>day:
                continue
            try:
                numeric=float(eps)
                status="valid" if isfinite(numeric) else "invalid"
            except ValueError:
                numeric=None
                status="blank" if not eps.strip() else "invalid"
            id_rows[rid.strip()].append((made,target.strip(),event,authors," ".join(broker.split()) or None,numeric,status))
        bids,aids=set(),set()
        recent,prior,empty=set(),set(),set()
        target_brokers=defaultdict(set)
        boundaries=set()
        multi_report=False
        joint=False
        for rid,lines in id_rows.items():
            dates={(a,c) for a,b,c,d,e,f,g in lines}
            institutions={x[4] for x in lines if x[4]}
            if len(dates)!=1 or len(institutions)>1:
                continue
            age=(cutoff-lines[0][2]).days
            if not 0<=age<max(w,total):
                continue
            if not any(x[1] in targets for x in lines):
                continue
            if age<r and all(x[6]=="blank" for x in lines):
                empty.add(rid)
            good=[]
            for target in targets:
                these=[x for x in lines if x[1]==target and x[6] in ("valid","blank")]
                states={(x[4],x[5]) for x in these}
                if len(states)==1 and these[0][6]=="valid":
                    good.extend(these)
            if not good:
                continue
            multi_report |= len({x[1] for x in good})>1
            if age in {r-1,r,total-1}:
                boundaries.add(age)
            for _,target,_,author,broker,_,_ in good:
                if age<w and broker:
                    bids.add(broker)
                    target_brokers[target].add(broker)
                tokens=[x.strip() for x in re.split(rules["analyst_id_delimiters"],author.strip())]
                if tokens and all(x.isascii() and x.isdigit() for x in tokens):
                    if age<w:
                        aids.update(tokens)
                    joint |= len(set(tokens))>1
            if age<r:
                recent.add(rid)
            elif age<total:
                prior.add(rid)
        return dict(brokers=bids,analysts=aids,recent=len(recent),prior=len(prior),blank=len(empty),bounds=boundaries,
                    joint=joint,multi=multi_report,targets=target_brokers)

    def observed(day,listing,length):
        last=date.fromisoformat(day)
        first=last-timedelta(days=length-1)
        return lo<=first and last<=hi and bool(listing) and date.fromisoformat(listing)<=first

    for label,predicate in choices.items():
        records=result.execute(f"""SELECT f.stock_code,f.research_month,d.signal_date,d.listing_date,d.target_scope,
            f.AF15,f.AF16,f.AF17,f.AF18,d.valid_broker_count,d.valid_analyst_count,d.report_count_recent_30,
            d.report_count_previous_60,d.blank_only_30,m.broker_entry_count,m.broker_exit_count,m.broker_overlap_count
            FROM factors f JOIN details d USING(stock_code,research_month)
            JOIN movement m USING(stock_code,research_month) WHERE {predicate} LIMIT 45""").fetchall()
        for record in records:
            stock,month,day,listing,scope,*stored=record
            if (stock,month) in used:
                continue
            source=raw(stock)
            now=independent(source,day,scope.split("|"))
            if label=="calendar_age_boundary" and not now["bounds"]:
                continue
            if label=="joint_signature" and not now["joint"] or label=="fy_report_dedup" and not now["multi"]:
                continue
            y,m=map(int,month.split("-"))
            prev=f"{y-1:04d}-12" if m==1 else f"{y:04d}-{m-1:02d}"
            earlier=result.execute("SELECT signal_date,listing_date,target_scope FROM details WHERE stock_code=? AND research_month=?",(stock,prev)).fetchone()
            # Details are only saved for eligible rows. The same input panel allows
            # an observable prior stock-month even when its portfolio eligibility was false.
            if not earlier:
                previous_feature=result.execute("""SELECT signal_date,listing_date FROM panel.rows
                    WHERE stock_code=? AND research_month=?""",(stock,prev)).fetchone()
                if previous_feature:
                    earlier=(*previous_feature,"|".join(f"{int(prev[:4])+k}-12-31" for k in rules["fiscal_offsets"]))
            expected=[len(now["brokers"]) if observed(day,listing,w) else None,None,
                      now["recent"] if observed(day,listing,r) else None,
                      log1p(now["recent"])-log1p(now["prior"]*r/(total-r)) if observed(day,listing,total) else None,
                      len(now["brokers"]),len(now["analysts"]),now["recent"],now["prior"],now["blank"],None,None,None]
            if earlier and observed(day,listing,w) and observed(earlier[0],earlier[1],w):
                old=independent(source,earlier[0],earlier[2].split("|"))["brokers"]
                current=now["brokers"]
                expected[1]=log1p(len(current))-log1p(len(old))
                expected[-3:]=[len(current-old),len(old-current),len(current&old)]
            errors=[]
            for actual,value in zip(stored,expected,strict=True):
                if actual is None or value is None:
                    if actual is not None or value is not None:
                        raise ValueError(f"真实复算缺失判定不同：{label}")
                elif not isclose(actual,value,abs_tol=1e-12,rel_tol=1e-12):
                    raise ValueError(f"真实复算数值不同：{label}")
                else:
                    errors.append(abs(actual-value))
            used.add((stock,month))
            checked.append(dict(case=label,month=month,raw_brokers=len(now["brokers"]),recent=now["recent"],
                                  prior=now["prior"],boundary_ages=sorted(now["bounds"]),max_error=max(errors,default=0.)))
            break
        else:
            missing.append(label)
    if len(checked)<10:
        raise ValueError("真实独立复算不足 10 个证券月")
    return {"passed":len(checked),"failed":0,"cases":checked,"missing_types":missing}
