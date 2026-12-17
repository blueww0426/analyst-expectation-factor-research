"""Labelled synthetic fixtures for Stage 04-B timing and financial formulas."""

from contextlib import closing
from pathlib import Path
import sqlite3
import unittest

from analyst_factors.analyst.forecast_pairing import Forecast, get_forecasts, lag_months, pair, target_date
from analyst_factors.analyst.revision_engine import FACTOR_IDS, SignalInput, build_row
from analyst_factors.analyst.revision_stage import FEATURE_FILES, write_factors
from analyst_factors.factors.analyst_level import forward_yield, growth, price_basis_risk
from analyst_factors.factors.analyst_revision import acceleration, direction, magnitude
from analyst_factors.research_config import load_research_config


def f(eps, rid, day="2025-12-15", available="2025-12-16", disputed=False):
    return Forecast(eps,day,available,frozenset({rid}),disputed)


class RevisionTests(unittest.TestCase):
    _, cfg=load_research_config(Path(__file__).resolve().parents[1])
    parameters=cfg["analyst_revision"] | {"snapshot_start":"2018-01","window_days":90,"target_month_day":"12-31"}
    now="2026-01-30"
    old="2025-12-31"
    eps_min=parameters["positive_eps_denominator_exclusive"]
    tol=parameters["unchanged_eps_tolerance"]

    def test_af02_positive_negative_zero_and_insufficient(self):
        for value in (2,-2,0):
            self.assertAlmostEqual(forward_yield({"a":f(value,"a"),"b":f(value,"b")},20,2),value/20)
        self.assertIsNone(forward_yield({},20,2))
        self.assertIsNone(forward_yield({"a":f(0,"a")},20,2))

    def test_prices_must_be_positive_finite_and_present(self):
        for price in (-20,0,None,float("nan"),float("inf")):
            self.assertIsNone(forward_yield({"a":f(0,"a"),"b":f(0,"b")},price,2))

    def test_growth_uses_common_brokers(self):
        a={"A":f(-2,"a"),"B":f(0,"b"),"C":f(20,"c")}
        b={"A":f(-1,"d"),"B":f(3,"e"),"D":f(-10,"d")}
        result=growth(a,b,10,2,self.eps_min)
        self.assertEqual(result["common"],2)
        self.assertAlmostEqual(result["price_scaled"],.2)
        self.assertNotEqual(result["unmatched"],result["price_scaled"])
        self.assertIsNone(result["percentage"])

    def test_near_zero_and_nonpositive_eps_guard(self):
        for low in (-1,0,.0001,.01):
            a={"A":f(low,"a"),"B":f(low,"b")}
            b={"A":f(1,"c"),"B":f(1,"d")}
            self.assertIsNone(growth(a,b,10,2,self.eps_min)["percentage"])
            self.assertIsNotNone(growth(a,b,10,2,self.eps_min)["price_scaled"])
            o=pair(b,a,self.now,self.old,90)
            self.assertIsNone(magnitude(o,10,9,2,self.eps_min)["percentage"])

    def test_cross_year_true_target_and_lags(self):
        self.assertEqual(target_date("2026-01",1,"12-31"),target_date("2025-12",2,"12-31"))
        self.assertNotEqual(target_date("2026-01",1,"12-31"),target_date("2025-12",1,"12-31"))
        self.assertEqual(lag_months("2026-01",(1,3,6)),("2025-12","2025-10","2025-07"))
        self.assertEqual(get_forecasts({("2025-12","2026-12-31"):{"a":f(6,"a")}},"2025-12","2027-12-31"),{})

    def test_entrants_and_exits_excluded_from_directions(self):
        a={"x":f(9,"old"),"b":f(1,"b"),"c":f(1,"c")}
        b={"y":f(-9,"new"),"b":f(1,"b"),"c":f(1,"c")}
        p=pair(b,a,self.now,self.old,90)
        self.assertEqual((p.entrants,p.exits,len(p.common)),(1,1,2))
        self.assertEqual(direction(p,self.tol,2),(0,0,0))
        self.assertEqual(p.sources,("continued","continued"))

    def test_expiration_continuation_and_new_unchanged(self):
        a={"x":f(9,"old","2025-09-30","2025-10-01"),"b":f(1,"b"),"c":f(1,"c")}
        b={"b":f(1,"b2","2026-01-15","2026-01-16"),"c":f(1,"c")}
        p=pair(b,a,self.now,self.old,90)
        self.assertEqual(p.expired,1)
        self.assertEqual(p.sources,("new_report","continued"))
        self.assertEqual(p.signs(self.tol),(0,0,2))
        self.assertEqual(direction(p,self.tol,1,updated_only=True),(0,0,0))
        self.assertEqual(direction(p,self.tol,2,updated_only=True),(None,None,None))

    def test_tolerance_sign_and_net_identity(self):
        a={"a":f(-.2,"1"),"b":f(1,"2"),"c":f(.2,"3")}
        b={"a":f(.2,"4"),"b":f(1+1e-12,"5"),"c":f(-.1,"6")}
        p=pair(b,a,self.now,self.old,90)
        up,down,flat=p.signs(self.tol)
        self.assertEqual((up,down,flat),(1,1,1))
        self.assertEqual(up+down+flat,len(p.common))
        u,d,n=direction(p,self.tol,2)
        self.assertEqual(n,u-d)
        self.assertTrue(0<=u<=1 and 0<=d<=1 and -1<=n<=1)

    def test_three_way_acceleration_same_set(self):
        first={"a":f(1,"a"),"b":f(2,"b"),"d":f(100,"d")}
        second={"a":f(2,"c"),"b":f(3,"d"),"e":f(-100,"e")}
        later={"a":f(4,"e"),"b":f(6,"f"),"d":f(-10,"g"),"e":f(-10,"h")}
        self.assertEqual(acceleration(later,second,first,10,2),(2,1.5,.15))
        self.assertEqual(acceleration(later,second,first,10,3),(2,None,None))

    def test_composition_algebra_and_old_price_alternative(self):
        prior={"a":f(1,"a"),"b":f(2,"b"),"exit":f(-4,"c")}
        now={"a":f(2,"d"),"b":f(3,"e"),"enter":f(10,"f")}
        p=pair(now,prior,self.now,self.old,90)
        total,paired,current,history=p.decomposition()
        self.assertAlmostEqual(total,paired+current+history)
        self.assertEqual(paired,1)
        result=magnitude(p,20,10,2,self.eps_min)
        self.assertAlmostEqual(result["value"],.05)
        self.assertAlmostEqual(result["past_price"],.1)
        self.assertNotAlmostEqual(result["all"],result["value"])

    def test_risk_proxy_uses_historical_nominal_and_total_return(self):
        self.assertTrue(price_basis_risk(5,10,0,.2))
        self.assertFalse(price_basis_risk(8,10,-.18,.2))
        self.assertIsNone(price_basis_risk(5,None,0,.2))

    def test_exact_month_missing_and_left_censor(self):
        days={"2025-11":"2025-11-28","2025-12":self.old,"2026-01":self.now,"2018-01":"2018-01-31"}
        signals={m:SignalInput(d,15,.02,True) for m,d in days.items() if m!="2025-12"}
        history={("2026-01","2027-12-31"):{"A":f(4,"a"),"B":f(4,"b")},
                 ("2025-11","2027-12-31"):{"A":f(2,"c"),"B":f(2,"d")}}
        w,_,pairs=build_row("000001","2026-01",signals,days,history,self.parameters)
        self.assertIsNone(w["AF04"])
        self.assertEqual(w["AF04_reason"],"missing_stock_month")
        lag_missing=next(r for r in pairs if r["lag_months"]==1 and r["fiscal_offset"]==1)
        self.assertIsNone(lag_missing["entrants"])
        self.assertIsNone(lag_missing["previous_count"])
        w,_,_=build_row("000001","2018-01",signals,days,history,self.parameters)
        self.assertEqual(w["AF06_reason"],"left_censored")

    def test_future_forecast_and_price_perturbation_and_truncation(self):
        days={"2025-12":self.old,"2026-01":self.now,"2026-02":"2026-02-27"}
        signals={m:SignalInput(d,20,.01,True) for m,d in days.items()}
        target="2027-12-31"
        history={("2025-12",target):{"a":f(1,"1"),"b":f(2,"2")},
                 ("2026-01",target):{"a":f(3,"3"),"b":f(4,"4")},
                 ("2026-02",target):{"a":f(500,"5"),"b":f(100,"6")}}
        actual=build_row("000001","2026-01",signals,days,history,self.parameters)
        perturbed=history | {("2026-02",target):{"c":f(-999,"7")}}
        changed=signals | {"2026-02":SignalInput(days["2026-02"],1e8,1e8,True)}
        self.assertEqual(actual,build_row("000001","2026-01",changed,days,perturbed,self.parameters))
        self.assertEqual(actual,build_row("000001","2026-01",{k:v for k,v in signals.items() if k<="2026-01"},
                         {k:v for k,v in days.items() if k<="2026-01"},
                         {k:v for k,v in history.items() if k[0]<="2026-01"},self.parameters))
        self.assertAlmostEqual(actual[0]["AF04"],.1)
        self.assertEqual(actual[2][0]["lag_fiscal_offset"],2)
        self.assertNotIn("labels.sqlite3",FEATURE_FILES)
        self.assertNotIn("execution.sqlite3",FEATURE_FILES)

    def test_sqlite_keys_unchanged_and_repeat_without_labels_or_execution(self):
        with closing(sqlite3.connect(":memory:")) as fdb, closing(sqlite3.connect(":memory:")) as bdb:
            fdb.execute("""CREATE TABLE rows(stock_code,research_month,signal_date,close_price,monthly_return,
                universe_eligible,PRIMARY KEY(stock_code,research_month))""")
            fdb.executemany("INSERT INTO rows VALUES (?,?,?,?,?,?)",
                            [("000001","2025-12",self.old,10,None,1),("000001","2026-01",self.now,20,.02,1),
                             ("000002","2026-01",self.now,20,.02,1)])
            bdb.execute("""CREATE TABLE broker_snapshot(stock_code,research_month,signal_date,forecast_target_date,
                broker_name,forecast_eps,publication_date,availability_date,report_ids_json,same_day_eps_conflict)""")
            for m,d in (("2025-12",self.old),("2026-01",self.now)):
                bdb.executemany("INSERT INTO broker_snapshot VALUES (?,?,?,?,?,?,?,?,?,?)",
                    [("000001",m,d,"2027-12-31",b,e,"2025-12-15","2025-12-16",'["a"]',0)
                     for b,e in (("a",1),("b",3))])
            output=[]
            for _ in range(2):
                with closing(sqlite3.connect(":memory:")) as result:
                    write_factors(result,fdb,bdb,{"2025-12":self.old,"2026-01":self.now},self.parameters)
                    rows=result.execute("SELECT * FROM factors ORDER BY 1,2").fetchall()
                    output.append(rows)
                    self.assertEqual([r[:2] for r in rows],fdb.execute("SELECT stock_code,research_month FROM rows ORDER BY 1,2").fetchall())
                    self.assertEqual(rows[1][4],.1)
                    self.assertEqual(rows[2][4:13],(None,)*len(FACTOR_IDS))
                    with self.assertRaises(sqlite3.IntegrityError):
                        result.execute(f"INSERT INTO factors VALUES ({','.join('?' for _ in rows[0])})",rows[0])
            self.assertEqual(output[0],output[1])


if __name__=="__main__":
    unittest.main()
