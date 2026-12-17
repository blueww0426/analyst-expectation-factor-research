"""Stage 04-D signal-only construction from the verified forecast archive and panel."""

from collections import defaultdict
from contextlib import closing
from itertools import groupby
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from analyst_factors.data.calendar import TradingCalendar
from analyst_factors.data.file_fingerprint import file_sha256
from analyst_factors.data.market_projection import contract_hash
from analyst_factors.data.panel_storage import assure_files,current_build,file_manifest,open_readonly,utc_now,write_json
from analyst_factors.factors.analyst_attention import ActivityHistory, ForecastLine
from analyst_factors.research_config import load_research_config
from .attention_diagnostics import summarize
from .attention_engine import CHANGE, DETAIL, WIDE, Signal, row, snapshot
from .attention_reconciliation import validate
from .consensus import Report
from .consensus_stage import current_consensus,table_stats
from .dispersion_stage import current_dispersion
from .revision_stage import current_revision

KEY=("stock_code","research_month")
LAYOUT={"factors":WIDE,"details":DETAIL,"movement":CHANGE}
SIGNAL_INPUTS=("features.sqlite3","projection.json","baseline_factors.sqlite3")


def tables(conn: sqlite3.Connection) -> None:
    texts={"stock_code","research_month","signal_date","listing_date","target_scope","previous_month","identity_quality_flag"}
    real={"AF16","AF18","AF15_log","AF17_log","AF18_two_30_log","AF18_raw_intensity","AF16_3M","AF16_6M",
          "fixed_target_change","relative_minus_fixed"}
    for name,fields in LAYOUT.items():
        definitions=[]
        for field in fields:
            dtype="TEXT" if field in texts or field.endswith("_reason") else "REAL" if field in real else "INTEGER"
            definitions.append(f"{field} {dtype}"+(" NOT NULL" if field in KEY else ""))
        conn.execute(f"CREATE TABLE {name} ({','.join(definitions)},PRIMARY KEY(stock_code,research_month)) WITHOUT ROWID")


def write_factors(result: sqlite3.Connection, features: sqlite3.Connection, forecast: sqlite3.Connection, rules: dict) -> None:
    """Stream upstream forecasts by security without loading outcome partitions."""
    tables(result)
    queries={name:f"INSERT INTO {name} VALUES ({','.join('?' for _ in fields)})" for name,fields in LAYOUT.items()}
    pending=defaultdict(list)
    panel=features.execute("""SELECT stock_code,research_month,signal_date,listing_date,listing_age,universe_eligible
        FROM rows ORDER BY stock_code,research_month""")
    upstream=forecast.execute("""SELECT stock_code,target_date,report_id,report_date,publication_date,
        availability_date,broker_name,forecast_eps,analyst_ids,eps_status FROM forecast
        WHERE stock_code IS NOT NULL AND date_status='valid' AND standard_year_end=1 AND publication_date<=target_date
        ORDER BY stock_code,target_date,report_id,availability_date""")
    groups=iter(groupby(upstream,key=lambda r:r[0]))
    active=next(groups,None)
    for i,(stock,security_rows) in enumerate(groupby(panel,key=lambda r:r[0]),1):
        signals={month:Signal(day,listing,age,bool(eligible)) for _,month,day,listing,age,eligible in security_rows}
        while active and active[0]<stock:
            active=next(groups,None)
        lines=[]
        if active and active[0]==stock:
            for _,target,rid,written,published,available,broker,eps,authors,status in active[1]:
                lines.append(ForecastLine(target,Report(rid or "",written,published,available,broker,eps,
                    tuple(authors.split("|")) if authors else ()),status))
            active=next(groups,None)
        history=ActivityHistory(lines)
        from analyst_factors.data.panel_clock import shift_month
        lags=[rules["coverage_change_months"],*rules["coverage_sensitivity_months"]]
        needed={m for m,s in signals.items() if s.eligible}
        needed.update(shift_month(m,-lag) for m in tuple(needed) for lag in lags)
        snapshots={m:snapshot(stock,m,signals[m],history,rules) for m in sorted(needed&signals.keys())}
        for month in signals:
            items=row(stock,month,signals,snapshots,rules)
            for (name,fields),item in zip(LAYOUT.items(),items,strict=True):
                if item:
                    pending[name].append(tuple(item[f] for f in fields))
        if len(pending["factors"])>=16000:
            for name,items in pending.items():
                result.executemany(queries[name],items)
                items.clear()
        if i%1000==0:
            print(f"04-D：已处理 {i:,} 只历史证券。",flush=True)
    for name,items in pending.items():
        result.executemany(queries[name],items)
    result.commit()


def run(project: Path) -> Path:
    """Check the registered frozen builds and publish exactly one new attention build."""
    project,cfg=load_research_config(project)
    config=cfg["analyst_attention"]
    p,panel=current_build(project/cfg["panel_build"]["output_root"])
    a,fore=current_consensus(project/cfg["analyst_consensus"]["output_root"])
    b,rev=current_revision(project/cfg["analyst_revision"]["output_root"])
    c,disp=current_dispersion(project/cfg["analyst_dispersion"]["output_root"])
    ids=dict(zip(("stage_03b","stage_04a","stage_04b","stage_04c"),
                 (x["build_id"] for x in (panel,fore,rev,disp)),strict=True))
    if (config["required_builds"]!=ids or fore["stage_03b_build_id"]!=ids["stage_03b"] or
        any(rev["inputs"][k]!=ids[k] for k in ("stage_03b","stage_04a")) or
        any(disp["inputs"][k]!=ids[k] for k in ("stage_03b","stage_04a","stage_04b"))):
        raise ValueError("上游正式构建链不一致")
    control=json.loads((p/"baseline_manifest.json").read_text(encoding="utf-8"))
    if control["panel_build_id"]!=ids["stage_03b"]:
        raise ValueError("量价控制面板构建不一致")
    evidence=((p,panel,SIGNAL_INPUTS[:2]),(p,control,SIGNAL_INPUTS[2:]),(a,fore,("forecasts.sqlite3","summary.json")),
              (b,rev,("analyst_factors.sqlite3",)),(c,disp,("analyst_dispersion.sqlite3",)))
    for folder,manifest,names in evidence:
        assure_files(folder,manifest,names)
    fore_summary=json.loads((a/"summary.json").read_text(encoding="utf-8"))
    if ([config["first_observed_publication"],config["last_observed_publication"]]!=fore_summary["quality"]["publication_range"]
        or config["date_bounds_policy"]!="freeze_first_and_last_platform_publications"
        or config["listing_policy"]!="full_calendar_exposure_from_observable_listing_date"
        or config["report_identity_policy"]!="visible_stage04a_target_identity_then_security_report"
        or config["broker_window_days"]!=90 or config["broker_sensitivity_windows"]!=[30,60,180]
        or config["report_window_days"]!=30 or config["report_sensitivity_windows"]!=[60,90]
        or config["attention_total_window_days"]!=90 or config["coverage_change_months"]!=1
        or config["coverage_sensitivity_months"]!=[3,6] or config["fiscal_offsets"]!=[0,1,2]):
        raise ValueError("注意力口径或冻结日期边界与正式登记不一致")
    prior=fore["parameters"]
    date_rule=prior["availability_and_windows"]
    if date_rule["availability"]!="strict_next_reference_session" or not date_rule["exclude_publication_before_report"]:
        raise ValueError("上游历史信息可用时点不符合合同")
    rules=config | {"target_month_day":prior["target_calendar_month_day"],
        "analyst_id_delimiters":prior["analyst_id_delimiters"],"availability":date_rule["availability"]}
    inputs=ids | {"files":{f"{folder.name}/{name}":manifest["files"][name]
                            for folder,manifest,names in evidence for name in names}}
    code_root=Path(__file__).parents[1]
    code_files=("analyst/attention_stage.py","analyst/attention_engine.py","analyst/attention_diagnostics.py",
                "analyst/attention_reconciliation.py","factors/analyst_attention.py","analyst/dispersion_diagnostics.py",
                "analyst/consensus.py","analyst/forecast_loader.py","analyst/forecast_pairing.py","data/panel_clock.py")
    code={file:file_sha256(code_root/file) for file in code_files}
    build_id=contract_hash({"rules":rules,"inputs":inputs,"implementation":code})[:16]
    root=project/config["output_root"]
    root.mkdir(parents=True,exist_ok=True)
    final=root/build_id
    if final.is_dir():
        manifest=json.loads((final/"manifest.json").read_text(encoding="utf-8"))
        if manifest["build_id"]!=build_id:
            raise ValueError("已构建版本不一致")
        assure_files(final,manifest,manifest["files"])
        write_json(root/"current.json",{"build_id":build_id})
        print("04-D：复核并复用同一正式构建。",flush=True)
        return final
    projection=json.loads((p/"projection.json").read_text(encoding="utf-8"))
    with TemporaryDirectory(prefix="attention-",dir=root) as staging:
        folder=Path(staging)/build_id
        folder.mkdir()
        with closing(open_readonly(p/"features.sqlite3")) as features, closing(open_readonly(
                a/"forecasts.sqlite3")) as forecasts, closing(sqlite3.connect(
                folder/"analyst_attention.sqlite3",uri=True)) as result:
            print("04-D：从标准化预测流式构建观测计数和正式因子。",flush=True)
            write_factors(result,features,forecasts,rules)
            print("04-D：检查时点数据、截尾、同期关系及实际复算。",flush=True)
            stats=summarize(result,{"panel":p/"features.sqlite3","controls":p/"baseline_factors.sqlite3",
                "revised":b/"analyst_factors.sqlite3","dispersion":c/"analyst_dispersion.sqlite3"})
            if stats["rows"]!=panel["rows_per_partition"]:
                raise ValueError("因子表证券月数与正式面板不一致")
            stats["reconciliation"]=validate(result,forecasts,TradingCalendar(projection["sessions"]),rules)
            stats["source"]={"publication_range":fore_summary["quality"]["publication_range"],
                "date_status":fore_summary["quality"]["date_status"],"metadata_conflict_keys":fore_summary["quality"]["metadata_conflict_keys"],
                "reports_with_multiple_targets":fore_summary["quality"]["reports_with_multiple_targets"]}
            counts={name:table_stats(result,name,"research_month",KEY) for name in LAYOUT}
        write_json(folder/"summary.json",stats)
        write_json(folder/"manifest.json",{"stage":"04-D analyst-attention","config_version":config["version"],
            "build_id":build_id,"inputs":inputs,"implementation":code,"executed_at_utc":utc_now(),
            "parameters":rules,"tables":counts,"files":file_manifest(folder,("analyst_attention.sqlite3","summary.json"))})
        folder.rename(final)
    write_json(root/"current.json",{"build_id":build_id})
    return final


def current_attention(root: Path) -> tuple[Path,dict]:
    identifier=json.loads((root/"current.json").read_text(encoding="utf-8"))["build_id"]
    folder=(root/identifier).resolve()
    if folder.parent!=root.resolve():
        raise ValueError("Stage 04-D 目录越界")
    manifest=json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
    if manifest["build_id"]!=identifier:
        raise ValueError("Stage 04-D 当前指针与清单不符")
    return folder,manifest
