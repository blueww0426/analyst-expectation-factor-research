"""Labelled synthetic tests for Stage 04-D count identities and observable windows."""

from contextlib import closing
from datetime import date,timedelta
from pathlib import Path
import sqlite3,unittest
from math import log1p

from analyst_factors.analyst.attention_engine import Signal,row,snapshot
from analyst_factors.analyst.attention_stage import SIGNAL_INPUTS,write_factors
from analyst_factors.analyst.consensus import Report
from analyst_factors.data.calendar import TradingCalendar
from analyst_factors.analyst.forecast_loader import normalize
from analyst_factors.factors.analyst_attention import (ActivityHistory,ForecastLine,attention_change,count_window,
    coverage_change,log_count,targets_for,window_state)
from analyst_factors.research_config import load_research_config


def item(rid,day,target="2026-12-31",broker="A",eps=1.,authors=("001",),available=None):
    available=available or (date.fromisoformat(day)+timedelta(days=1)).isoformat()
    return ForecastLine(target,Report(rid,day,day,available,broker,eps,authors),"blank" if eps is None else "valid")


def age(day,n):
    return (date.fromisoformat(day)-timedelta(days=n)).isoformat()


class AttentionTests(unittest.TestCase):
    _,cfg=load_research_config(Path(__file__).resolve().parents[1])
    settings=cfg["analyst_attention"]|{"target_month_day":"12-31"}
    day="2026-07-31"
    targets=targets_for("2026-07",settings)

    def counts(self,rows,days=90,start=0):
        return count_window(ActivityHistory(rows).asof(self.day,self.targets,180)[0],self.day,self.targets,start,days)

    def test_broker_and_report_unions_and_multi_authors(self):
        rows=[item("01",age(self.day,10),authors=("001","002")),
              item("01",age(self.day,10),target="2027-12-31",authors=("001","002")),
              item("02",age(self.day,20),authors=("002","003"))]
        c=self.counts(rows+[rows[0]])
        self.assertEqual((c.brokers,c.reports,c.analysts),(frozenset({"A"}),2,3))
        self.assertEqual(c.by_target_reports,(2,1,0))
        self.assertEqual(c.by_target_brokers,(1,1,0))

    def test_unnamed_broker_zero_eps_and_blank_only_scope(self):
        rows=[item("001",age(self.day,6),broker=None,eps=0.),
              item("002",age(self.day,7),broker="B",eps=None,authors=("010",)),
              item("003",age(self.day,8),broker="C",eps=None,authors=("012",)),
              item("003",age(self.day,8),broker="C",target="2027-12-31",eps=2.,authors=("013",))]
        c=self.counts(rows)
        self.assertEqual((c.brokers,c.reports,c.blank_only_reports,c.activity_brokers),(frozenset({"C"}),2,1,2))
        self.assertEqual((c.analysts,c.activity_analysts),(2,4))

    def test_identity_conflict_only_from_visible_versions(self):
        original=item("9",age(self.day,10))
        future=item("9","2026-08-03",target="2027-12-31",eps=5.)
        self.assertEqual(self.counts([original,future]).reports,1)
        conflicting=item("9",age(self.day,11),target="2027-12-31")
        self.assertEqual(self.counts([original,conflicting]).reports,0)
        self.assertEqual(ActivityHistory([original,conflicting]).asof(self.day,self.targets,90)[2],1)
        self.assertEqual(ActivityHistory([item("",age(self.day,2))]).asof(self.day,self.targets,90)[1],1)

    def test_30_and_90_day_half_open_nonoverlapping(self):
        rows=[item(str(x),age(self.day,x)) for x in (1,29,30,59,60,89,90)]
        self.assertEqual(self.counts(rows,30).reports,2)
        self.assertEqual(self.counts(rows,90,30).reports,4)
        self.assertEqual(self.counts(rows,90).reports,6)

    def test_weekend_holiday_month_end_and_string_identity(self):
        calendar=TradingCalendar(["2024-04-29","2024-04-30","2024-05-06","2024-05-07"])
        cfg=self.cfg["analyst_consensus"]
        rid="00092411202600001234567"
        for pub in ("2024-04-30","2024-05-01","2024-05-04"):
            raw=("000001","2024-04-29","2024-12-31",rid,pub,"00012,00018","A","0.0000")
            normalized=normalize(raw,calendar,cfg)
            self.assertEqual((normalized[8],normalized[11],normalized[16]),("000001",rid,"2024-05-06"))
            row=ForecastLine("2024-12-31",Report(rid,"2024-04-29",pub,normalized[16],"A",0.,("00012","00018")),"valid")
            history=ActivityHistory([row])
            self.assertFalse(history.asof("2024-04-30",("2024-12-31",),30)[0])
            self.assertEqual(len(history.asof("2024-05-06",("2024-12-31",),30)[0]),1)

    def test_zero_coverage_and_missing_are_distinct(self):
        self.assertEqual(log_count(0),0)
        self.assertIsNone(log_count(None))
        self.assertEqual(attention_change(0,0,30,60),0)
        self.assertIsNone(attention_change(0,None,30,60))
        self.assertAlmostEqual(attention_change(3,2,30,60),log1p(3)-log1p(1))

    def test_frozen_left_right_and_listing_exposure(self):
        self.assertEqual(window_state("000001","2017-02-01","2010-01-01",90,self.settings).reason,"left_censored_window")
        self.assertEqual(window_state("000001","2026-10-30","2010-01-01",90,self.settings).reason,"right_censored_window")
        self.assertTrue(window_state("000001","2026-10-19","2010-01-01",90,self.settings).complete)
        self.assertEqual(window_state("000001","2026-09-30","2026-09-26",30,self.settings).exposure_days,5)
        self.assertEqual(window_state("000001","2026-09-30","2026-09-26",30,self.settings).reason,"incomplete_observation_window")
        self.assertEqual(window_state("000001","2026-09-30",None,30,self.settings).reason,"unknown_security_identity")

    def test_entry_exit_decomposition_and_cross_year_targets(self):
        prevday="2025-12-31"
        currday="2026-01-30"
        p=targets_for("2025-12",self.settings)
        t=targets_for("2026-01",self.settings)
        a=[item("a","2025-11-20",target="2025-12-31",broker="out_target"),
           item("b","2025-10-20",target="2026-12-31",broker="out_age"),
           item("c","2025-12-20",target="2026-12-31",broker="common")]
        b=[item("d","2026-01-05",target="2026-12-31",broker="enter")]
        h=ActivityHistory(a+b)
        prev=count_window(h.asof(prevday,p,90)[0],prevday,p,0,90)
        curr=count_window(h.asof(currday,t,90)[0],currday,t,0,90)
        result=coverage_change(curr,prev,t,p,currday,90)
        self.assertEqual((result["overlap"],result["entry"],result["exit"]),(1,1,2))
        self.assertEqual((result["exit_expired"],result["exit_target_rolloff"]),(1,1))
        self.assertEqual(result["count_change"],result["entry"]-result["exit"])
        self.assertNotEqual(result["change"],result["fixed_target_change"])

    def test_a_missing_previous_calendar_month_does_not_become_zero(self):
        stock="000001"
        signals={"2026-05":Signal("2026-05-29","2015-01-01",150,True),
                 "2026-07":Signal(self.day,"2015-01-01",200,True)}
        h=ActivityHistory([item("a",age(self.day,4))])
        snap={m:snapshot(stock,m,signal,h,self.settings) for m,signal in signals.items()}
        out,_,move=row(stock,"2026-07",signals,snap,self.settings)
        self.assertIsNone(out["AF16"])
        self.assertEqual(out["AF16_reason"],"unavailable_history")
        self.assertEqual(move["previous_month"],"2026-06")

    def test_af18_scaling_and_2026_right_boundary_preserve_raw_counts(self):
        stock="000001"
        signals={"2026-09":Signal("2026-09-30","2010-01-01",200,True),
                 "2026-10":Signal("2026-10-30","2010-01-01",220,True)}
        h=ActivityHistory([item(str(i),age("2026-09-30",i)) for i in (1,3,40,59)])
        snapshots={m:snapshot(stock,m,s,h,self.settings) for m,s in signals.items()}
        a,d,_=row(stock,"2026-09",signals,snapshots,self.settings)
        self.assertAlmostEqual(a["AF18"],log1p(2)-log1p(1))
        self.assertEqual((d["report_count_recent_30"],d["report_count_previous_60"]),(2,2))
        a,d,_=row(stock,"2026-10",signals,snapshots,self.settings)
        self.assertEqual([a[k] for k in ("AF15","AF16","AF17","AF18")],[None]*4)
        self.assertTrue(d["right_censored_flag"])
        self.assertGreater(d["valid_broker_count"],0)

    def test_future_forecast_perturbation_and_truncation_with_frozen_bounds(self):
        signals={"2026-06":Signal("2026-06-30","2010-01-01",200,True),
                 "2026-07":Signal(self.day,"2010-01-01",220,True)}
        past=[item("a","2026-06-10"),item("b","2026-07-10",broker="B")]
        future=[item("a","2026-08-13",target="2027-12-31",eps=-9.)]
        def evaluate(records):
            h=ActivityHistory(records)
            snap={m:snapshot("000001",m,s,h,self.settings) for m,s in signals.items()}
            return row("000001","2026-07",signals,snap,self.settings)
        expected=evaluate(past+future)
        self.assertEqual(expected,evaluate(past))
        self.assertEqual(expected,evaluate(past+[item("a","2026-08-13",eps=999.),item("z","2026-09-14")]))

    def test_sqlite_key_equality_eligibility_and_run_repeat(self):
        self.assertNotIn("labels.sqlite3",SIGNAL_INPUTS)
        self.assertNotIn("execution.sqlite3",SIGNAL_INPUTS)
        with closing(sqlite3.connect(":memory:")) as feature,closing(sqlite3.connect(":memory:")) as forecast:
            feature.execute("""CREATE TABLE rows(stock_code,research_month,signal_date,listing_date,listing_age,universe_eligible)""")
            feature.executemany("INSERT INTO rows VALUES (?,?,?,?,?,?)",[
                ("000001","2026-07",self.day,"2010-01-01",200,1),("000002","2026-07",self.day,"2010-01-01",200,0)])
            forecast.execute("""CREATE TABLE forecast(stock_code,target_date,report_id,report_date,publication_date,
                availability_date,broker_name,forecast_eps,analyst_ids,eps_status,date_status,standard_year_end)""")
            out=[]
            for _ in range(2):
                with closing(sqlite3.connect(":memory:")) as db:
                    write_factors(db,feature,forecast,self.settings)
                    rows=db.execute("SELECT * FROM factors ORDER BY 1,2").fetchall()
                    out.append(rows)
                    self.assertEqual([x[:2] for x in rows],[("000001","2026-07"),("000002","2026-07")])
                    self.assertEqual(rows[0][2:6],(0,None,0,0.))
                    self.assertEqual(rows[1][2:6],(None,)*4)
                    with self.assertRaises(sqlite3.IntegrityError):
                        db.execute(f"INSERT INTO factors VALUES ({','.join('?' for _ in rows[0])})",rows[0])
            self.assertEqual(*out)


if __name__=="__main__":
    unittest.main()

