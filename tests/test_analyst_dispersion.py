"""Labelled teaching cases for analyst dispersion statistics and time alignment."""

from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from analyst_factors.analyst.dispersion_diagnostics import correlations,ranks
from analyst_factors.analyst.dispersion_engine import build_row
from analyst_factors.analyst.dispersion_stage import PANEL_INPUTS,write_factors
from analyst_factors.analyst.forecast_pairing import Forecast,pair
from analyst_factors.analyst.revision_engine import SignalInput
from analyst_factors.factors.analyst_dispersion import changes,describe,extreme_observation_probe,forecast_iqr,sample_sd
from analyst_factors.research_config import load_research_config


def fc(eps,name,day="2025-12-15",available="2025-12-16",dispute=False):
    return Forecast(eps,day,available,frozenset({name}),dispute)


class DispersionTests(unittest.TestCase):
    _,cfg=load_research_config(Path(__file__).resolve().parents[1])
    rules=cfg["analyst_dispersion"] | {"snapshot_start":"2018-01","window_days":90,
          "forecast_method":"broker_latest","relative_eps_floor":.01,"target_month_day":"12-31",
          "primary_fiscal_offset":1,"alternate_fiscal_offset":0}
    anchor={"2018-01":"2018-01-31","2025-10":"2025-10-31","2025-11":"2025-11-28",
            "2025-12":"2025-12-31","2026-01":"2026-01-30","2026-02":"2026-02-27"}

    def test_sample_standard_deviation_ddof_one(self):
        self.assertAlmostEqual(sample_sd([1.,3.]),2**.5)
        self.assertEqual(sample_sd([1.,3.],ddof=0),1)
        self.assertEqual(sample_sd([1.,2.,3.]),1)
        decimal_eps=[0.0101,-8.78,100.01,0.,-0.4129]
        self.assertEqual(sample_sd(decimal_eps),sample_sd(reversed(decimal_eps)))

    def test_one_forecast_missing_and_equal_forecasts_zero(self):
        self.assertIsNone(sample_sd([5]))
        self.assertIsNone(sample_sd([0,None,np.nan,np.inf]))
        self.assertEqual(sample_sd([.1,.1,.1]),0)

    def test_negative_zero_and_missing_forecasts_are_distinct(self):
        d=describe([-1.,0.,1.,None,float('nan')],10,self.rules)
        self.assertEqual((d.count,d.negative_count,d.zero_count,d.mean,d.sd,d.scaled_sd),(3,1,1,0,1,.1))
        self.assertIsNone(d.relative_sd)

    def test_positive_finite_price_and_zero_value(self):
        for p in (0,-1,None,np.nan,np.inf):
            d=describe([0.,0.,0.,0.],p,self.rules)
            self.assertEqual((d.sd,d.iqr),(0,0))
            self.assertEqual((d.scaled_sd,d.scaled_iqr),(None,None))
        self.assertEqual(describe([0.,0.,0.,0.],20,self.rules).scaled_iqr,0)

    def test_cv_near_zero_absolute_denominator_and_scale(self):
        for data in ([-.02,.02],[-.01,.03],[.001,.002],[-.01,-.01]):
            self.assertIsNone(describe(data,10,self.rules).relative_sd)
        low=describe([-2.,-4.,-6.],10,self.rules)
        high=describe([-20.,-40.,-60.],10,self.rules)
        self.assertAlmostEqual(low.relative_sd,.5)
        self.assertEqual(low.relative_sd,high.relative_sd)
        self.assertNotEqual(low.scaled_sd,high.scaled_sd)

    def test_iqr_linear_hand_calculation_order_and_minimum(self):
        opt=dict(minimum=4,method="linear",probabilities=(.25,.75))
        self.assertAlmostEqual(forecast_iqr([-1.,0.,2.,4.],**opt),2.75)
        self.assertEqual(forecast_iqr([2.,-1.,4.,0.],**opt),forecast_iqr([-1.,0.,2.,4.],**opt))
        self.assertIsNone(forecast_iqr([-1.,0.,1.,None],**opt))
        self.assertNotEqual(forecast_iqr([-1.,0.,2.,4.],**opt),
                            forecast_iqr([-1.,0.,2.,4.],**(opt|{"method":"nearest"})))

    def test_same_type_decomposition_and_entrants_exits(self):
        past={"a":fc(1,"a"),"b":fc(3,"b"),"exit":fc(-5,"c","2025-10-03","2025-10-06")}
        now={"a":fc(1,"a"),"b":fc(3,"b"),"enter":fc(20,"d")}
        p=pair(now,past,"2026-01-30","2025-12-31",90)
        d=changes(p,self.rules)
        self.assertEqual((p.entrants,p.exits,p.expired),(1,1,1))
        self.assertEqual(d.matched_delta,0)
        self.assertNotEqual(d.all_delta,0)
        self.assertAlmostEqual(d.all_delta,d.matched_delta+d.current_composition+d.historical_composition)

    def test_no_common_variance_and_all_alternative_defined(self):
        p=pair({"a":fc(1,"a"),"new":fc(6,"b")},{"a":fc(0,"c"),"old":fc(3,"d")},
               "2026-01-30","2025-12-31",90)
        d=changes(p,self.rules)
        self.assertIsNone(d.matched_delta)
        self.assertIsNone(d.current_composition)
        self.assertIsNotNone(d.all_delta)

    def test_outlier_probe_preserves_main_statistics(self):
        x=[1.,2.,3.,4.,100.]
        main=describe(x,10,self.rules)
        sd,iqr=extreme_observation_probe(x,self.rules)
        self.assertGreater(main.sd-sd,main.iqr-iqr)
        self.assertEqual(x[-1],100.)
        self.assertEqual(extreme_observation_probe(x[:4],self.rules),(None,None))

    def fixture(self):
        a=self.anchor
        signals={m:SignalInput(a[m],p,None,True) for m,p in (
            ("2018-01",8),("2025-10",10),("2025-12",15),("2026-01",20),("2026-02",100))}
        target="2027-12-31"
        h={("2025-12",target):{"A":fc(1,"a"),"B":fc(3,"b")},
           ("2025-12","2026-12-31"):{"A":fc(100,"a"),"B":fc(120,"b")},
           ("2025-10",target):{"A":fc(0,"g","2025-10-10","2025-10-13"),"B":fc(4,"h","2025-10-10","2025-10-13")},
           ("2026-01",target):{"A":fc(1,"x","2026-01-01","2026-01-02"),"B":fc(5,"y","2026-01-01","2026-01-02")},
           ("2026-02",target):{"A":fc(900,"future","2026-02-13","2026-02-16")}}
        return signals,h,target

    def test_exact_calendar_and_true_target_cross_year(self):
        s,h,target=self.fixture()
        w,_,p=build_row("000001","2026-01",s,self.anchor,h,(0,1),self.rules)
        one=next(r for r in p if r["fiscal_offset"]==1 and r["lag_months"]==1)
        three=next(r for r in p if r["fiscal_offset"]==1 and r["lag_months"]==3)
        self.assertEqual(w["forecast_target_date"],target)
        self.assertEqual((one["lag_month"],one["lag_fiscal_offset"]),("2025-12",2))
        self.assertAlmostEqual(w["AF13"],2**.5/20)
        self.assertAlmostEqual(one["past_price_scaled"],2**.5/15)
        self.assertEqual((three["lag_month"],three["price_scaled_change"]),("2025-10",0.))
        del s["2025-12"]
        w,_,p=build_row("000001","2026-01",s,self.anchor,h,(0,1),self.rules)
        self.assertEqual(w["AF13_reason"],"missing_stock_month")
        self.assertIsNone(w["AF13"])
        self.assertIsNone(p[0]["entrants"])

    def test_left_censor_separate_from_uncovered_and_ineligible(self):
        s,h,_=self.fixture()
        w,_,_=build_row("000001","2018-01",s,self.anchor,h,(None,None),self.rules)
        self.assertEqual(w["AF13_reason"],"left_censored")
        s["2018-01"]=SignalInput(self.anchor["2018-01"],20,None,False)
        w,l,p=build_row("000001","2018-01",s,self.anchor,h,(None,None),self.rules)
        self.assertFalse(w["universe_eligible"])
        self.assertEqual(w["AF13_reason"],"outside_base_eligible")
        self.assertEqual((l,p),([],[]))

    def test_future_price_forecast_perturbation_and_truncation(self):
        s,h,target=self.fixture()
        ref=build_row("000001","2026-01",s,self.anchor,h,(0,0),self.rules)
        changed=s|{"2026-02":SignalInput("2026-02-27",1e7,None,False),
                   "2026-03":SignalInput("2026-03-31",1e9,None,True)}
        changed_h=h|{("2026-02",target):{"A":fc(-1e5,"future")},
                       ("2026-03",target):{"B":fc(1e5,"future2")}}
        self.assertEqual(ref,build_row("000001","2026-01",changed,self.anchor,changed_h,(0,0),self.rules))
        self.assertEqual(ref,build_row("000001","2026-01",{k:v for k,v in s.items() if k<="2026-01"},
                         {k:v for k,v in self.anchor.items() if k<="2026-01"},
                         {k:v for k,v in h.items() if k[0]<="2026-01"},(0,0),self.rules))

    def test_spearman_uses_paired_observations_and_average_ranks(self):
        np.testing.assert_equal(ranks(np.array([8.,1.,1.,2.])),[4.,1.5,1.5,3.])
        n,p,s=correlations(np.array([1.,2.,4.,np.nan]),np.array([1.,4.,9.,-100.]))
        self.assertEqual(n,3)
        self.assertLess(p,1.)
        self.assertAlmostEqual(s,1.)
        self.assertEqual(correlations(np.array([1.,1.]),np.array([1.,2.])),(2,None,None))

    def test_real_entrypoint_contract_unique_keys_and_repeat(self):
        self.assertNotIn("execution.sqlite3",PANEL_INPUTS)
        self.assertNotIn("labels.sqlite3",PANEL_INPUTS)
        with TemporaryDirectory() as d, closing(sqlite3.connect(":memory:",uri=True)) as features, closing(
                sqlite3.connect(":memory:")) as forecast:
            rpath=Path(d)/"upstream.sqlite3"
            with closing(sqlite3.connect(rpath)) as r:
                r.execute("CREATE TABLE factors(stock_code,research_month,price_gap_risk,extreme_revision_risk,universe_eligible)")
                r.executemany("INSERT INTO factors VALUES (?,?,?,?,?)",[
                    ("000001","2026-01",0,0,1),("000002","2026-01",None,None,0)])
                r.commit()
            features.execute("CREATE TABLE rows(stock_code,research_month,signal_date,close_price,universe_eligible)")
            features.executemany("INSERT INTO rows VALUES (?,?,?,?,?)",[
                ("000001","2026-01",self.anchor["2026-01"],20,1),("000002","2026-01",self.anchor["2026-01"],50,0)])
            features.commit()
            forecast.execute("""CREATE TABLE broker_snapshot(stock_code,research_month,signal_date,forecast_target_date,
                 broker_name,forecast_eps,publication_date,availability_date,report_ids_json,same_day_eps_conflict)""")
            forecast.executemany("INSERT INTO broker_snapshot VALUES (?,?,?,?,?,?,?,?,?,?)",[
                ("000001","2026-01",self.anchor["2026-01"],"2027-12-31",name,val,"2026-01-19","2026-01-20",'["a"]',0)
                for name,val in (("a",1),("b",3),("c",2),("d",4))])
            results=[]
            for _ in range(2):
                if results:
                    features.execute("DETACH DATABASE revised")
                with closing(sqlite3.connect(":memory:")) as out:
                    write_factors(out,features,forecast,rpath,self.anchor,self.rules)
                    rows=out.execute("SELECT * FROM factors ORDER BY 1,2").fetchall()
                    results.append(rows)
                    self.assertEqual([r[:2] for r in rows],[("000001","2026-01"),("000002","2026-01")])
                    self.assertAlmostEqual(rows[0][3],(5/3)**.5/20)
                    self.assertEqual(rows[1][2:6],(None,None,None,None))
                    with self.assertRaises(sqlite3.IntegrityError):
                        out.execute(f"INSERT INTO factors VALUES ({','.join('?' for _ in rows[0])})",rows[0])
            self.assertEqual(*results)


if __name__=="__main__":
    unittest.main()
