"""Hand-checkable integration contracts on labelled synthetic signal inputs."""

import sqlite3

import pytest

from analyst_factors.factors.factor_diagnostics import _rank
from analyst_factors.factors.factor_integration import attach_sources, build_library, factor_status
from analyst_factors.factors.factor_store import alternative_versions, read_alternative, read_features
from analyst_factors.factors.registry import ALL, load_registry
from analyst_factors.factors.sample_definition import common_feature_sample, jaccard, sample_sql


def _mini() -> sqlite3.Connection:
    db = sqlite3.connect(":memory:")
    for alias in ("base", "bf", "a", "b", "c", "d"):
        db.execute(f"ATTACH DATABASE ':memory:' AS {alias}")
    db.execute("""CREATE TABLE base.rows(stock_code TEXT,research_month TEXT,signal_date TEXT,
        universe_eligible INTEGER,industry_code TEXT,industry_name TEXT,listing_date TEXT,listing_age INTEGER,
        total_market_cap REAL,float_market_cap REAL,sample_split_main TEXT,sample_split_extended TEXT)""")
    db.executemany("INSERT INTO base.rows VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", [
        ("000001", "2026-09", "2026-09-30", 1, "A", "行业A", "2000-01-01", 300, 10, 8, "extended_test", "extended_test"),
        ("000002", "2026-09", "2026-09-30", 1, "B", "行业B", "2020-01-01", 120, 20, 15, "extended_test", "extended_test"),
        ("000001", "2026-10", "2026-10-30", 1, "A", "行业A", "2000-01-01", 301, 11, 9, "extended_test", "extended_test"),
        ("000003", "2026-09", "2026-09-30", 0, "C", "行业C", "2025-01-01", 20, 3, 2, "extended_test", "extended_test")])
    db.execute("CREATE TABLE bf.controls(stock_code TEXT,research_month TEXT," + ",".join(f"{x} REAL" for x in ALL[18:]) + ")")
    db.execute("CREATE TABLE a.consensus(stock_code TEXT,research_month TEXT,relative_fiscal_year TEXT,consensus_method TEXT,window_days INTEGER,consensus_eps REAL,valid_broker_count INTEGER)")
    for alias, ids in (("b", ALL[1:10]), ("c", ALL[10:14]), ("d", ALL[14:18])):
        reasons = {"b": ("AF02","AF03","AF04","AF05","AF06","AF10"),
                   "c": ("AF11","AF12","AF13","AF14"),
                   "d": ("AF15","AF16","AF17","AF18")}[alias]
        extra = ",".join(f"{x}_reason TEXT" for x in reasons)
        extra += "," + ({"b":"eps_basis_unverified INTEGER", "c":"eps_unit_risk_flag INTEGER",
                         "d":"AF15_log REAL,AF17_log REAL"}[alias])
        db.execute(f"CREATE TABLE {alias}.factors(stock_code TEXT,research_month TEXT," + ",".join(f"{x} REAL" for x in ids) + "," + extra + ")")
    db.execute("CREATE TABLE d.details(stock_code TEXT,research_month TEXT,left_censored_flag INTEGER,right_censored_flag INTEGER,export_completeness_unverified INTEGER,identity_quality_flag TEXT,observed_zero_brokers INTEGER,observed_zero_reports INTEGER)")
    for stock, month in (("000001","2026-09"),("000002","2026-09"),("000001","2026-10"),("000003","2026-09")):
        db.execute("INSERT INTO bf.controls VALUES(?,?,?,?,?,?,?,?)", (stock,month,1,2,3,4,5,6))
        db.execute("INSERT INTO b.factors(stock_code,research_month,AF02,AF07,AF08,AF09,eps_basis_unverified) VALUES(?,?,?,?,?,?,?)",
                   (stock,month,0 if stock=="000001" else None,.5,.2,.3,1))
        db.execute("INSERT INTO c.factors(stock_code,research_month,AF12,eps_unit_risk_flag) VALUES(?,?,?,?)",(stock,month,0,1))
        db.execute("INSERT INTO d.factors(stock_code,research_month,AF15,AF17,AF18,AF15_log,AF17_log) VALUES(?,?,?,?,?,?,?)",
                   (stock,month,None if month=="2026-10" else 0,0 if month!="2026-10" else None,0 if month!="2026-10" else None,0 if month!="2026-10" else None,0 if month!="2026-10" else None))
        db.execute("INSERT INTO d.details VALUES(?,?,?,?,?,?,?,?)",(stock,month,0,int(month=="2026-10"),1,"valid",1,1))
    db.execute("INSERT INTO a.consensus VALUES('000001','2026-09','FY1','broker_latest',90,0,1)")
    db.execute("INSERT INTO a.consensus VALUES('000001','2026-09','FY0','broker_latest',90,10,1)")
    return db


def test_join_preserves_keys_values_zero_and_right_censor():
    db = _mini()
    build_library(db,last_study_month="2026-09",samples={"S2":["AF02","AF03"],"S3":["AF04","AF09"],
        "S4":["AF12","AF13"],"S5":["AF15","AF18"]},core=["AF02","AF03"],
        controls=list(ALL[18:]),default_s7=["AF15"])
    assert db.execute("SELECT count(*),sum(universe_eligible) FROM feature_library").fetchone() == (4,4-1)
    assert db.execute("SELECT AF01,AF01_broker_count,AF02,AF15 FROM feature_library WHERE stock_code='000001' AND research_month='2026-09'").fetchone() == (0,1,0,0)
    assert db.execute("SELECT research_date_eligible,AF15 FROM feature_library WHERE stock_code='000001' AND research_month='2026-10'").fetchone() == (0,None)
    assert db.execute("SELECT S0,S0_study,S5 FROM sample_flags WHERE stock_code='000001' AND research_month='2026-10'").fetchone() == (1,0,0)
    assert db.execute("SELECT S5 FROM sample_flags WHERE stock_code='000001' AND research_month='2026-09'").fetchone()[0] == 1


def test_status_keeps_zero_missing_and_parallel_risks():
    assert factor_status(0,None,eps_unit_risk=True)["status"] == "valid_zero"
    status=factor_status(None,"no_forecast_coverage",eps_unit_risk=True,export_unverified=True)
    assert status["status"] == "no_forecast_coverage" and len(status["quality_flags"]) == 2
    assert factor_status(None,None,right_censored=True)["status"] == "right_censored"


def test_pair_overlap_and_rank_ties():
    assert jaccard(2,3,4) == pytest.approx(.4)
    assert _rank(__import__("numpy").array([2,0,2,5])).tolist() == [1.5,0,1.5,3]
    with pytest.raises(ValueError): jaccard(3,2,4)


def test_feature_only_common_sample_and_sql_validation():
    row={"universe_eligible":1,"research_date_eligible":1,"AF02":0,"AF03":None,"future_return":None}
    assert common_feature_sample(row,["AF02"])
    assert not common_feature_sample(row,["AF02","AF03"])
    assert "future_return" not in sample_sql(["AF02"])[0]
    with pytest.raises(ValueError): sample_sql(["future_return"])
    with pytest.raises(ValueError): common_feature_sample(row,["AF02","AF02"])


def test_registry_has_all_implemented_factors_and_roles():
    from pathlib import Path
    project=Path(__file__).resolve().parents[1]
    registered=load_registry(project,{x: x for x in ("stage_03b","stage_04a","stage_04b","stage_04c","stage_04d")})
    assert set(registered)==set(ALL)
    assert registered["AF01"]["minimum_broker_count"]==1
    assert registered["AF12"]["candidate_role"]=="core"
    assert registered["AF15"]["default_representation"]=="raw_rank_log1p_regression"
    assert all(registered[k].get("economic_interpretation") for k in ALL)
    assert registered["AF14"]["minimum_broker_count"]==4


def test_duplicate_upstream_key_cannot_expand_join():
    db=_mini()
    db.execute("INSERT INTO b.factors(stock_code,research_month) VALUES('000001','2026-09')")
    with pytest.raises(ValueError,match="重复"):
        build_library(db,last_study_month="2026-09",samples={},core=["AF02"],controls=list(ALL[18:]),default_s7=["AF15"])


def test_duplicate_af01_main_version_is_rejected():
    db=_mini()
    db.execute("INSERT INTO a.consensus VALUES('000001','2026-09','FY1','broker_latest',90,10,2)")
    with pytest.raises(ValueError,match="AF01"):
        build_library(db,last_study_month="2026-09",samples={},core=["AF02"],controls=list(ALL[18:]),default_s7=["AF15"])


def test_only_whitelisted_signal_partitions_can_be_attached():
    with pytest.raises(ValueError,match="清单"):
        attach_sources(sqlite3.connect(":memory:"),{"labels":__import__("pathlib").Path("labels.sqlite3")})


def test_feature_reader_keeps_outcome_partition_separate(tmp_path):
    path=tmp_path/"signals.sqlite3"
    db=sqlite3.connect(path)
    db.execute("CREATE TABLE feature_library(stock_code TEXT,research_month TEXT,signal_date TEXT,universe_eligible INTEGER,research_date_eligible INTEGER,AF15 REAL,AF15_log REAL)")
    db.execute("INSERT INTO feature_library VALUES('000001','2025-01','2025-01-31',1,1,3,1.3862943611198906)")
    db.execute("INSERT INTO feature_library VALUES('000001','2026-10','2026-10-30',1,0,3,1.3862943611198906)")
    db.execute("CREATE TABLE unrelated_labels(stock_code TEXT,future_return REAL)")
    db.execute("INSERT INTO unrelated_labels VALUES('000001',999)")
    db.commit();db.close()
    rows=list(read_features(path,["AF15"],start="2025-01",end="2026-11",representation="log1p_counts"))
    assert rows == [{"stock_code":"000001","research_month":"2025-01","signal_date":"2025-01-31","AF15":pytest.approx(1.3862943611198906)}]
    assert all("future_return" not in row for row in rows)


def test_rq4_registry_distinguishes_full_production_from_case_diagnostics():
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    variants=alternative_versions(root)
    assert variants["consensus_grid"]["status"]=="full_production_long_table"
    assert variants["dispersion_unit_window_270_cases"]["status"]=="partial_real_case_diagnostic_only"
    with pytest.raises(ValueError,match="仅有部分"):
        list(read_alternative(root,"dispersion_unit_window_270_cases"))
