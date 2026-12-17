"""Stage 04-C immutable local build using three verified upstream versions."""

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
from analyst_factors.data.panel_clock import monthly_signals
from analyst_factors.data.panel_storage import assure_files, current_build, file_manifest, open_readonly, utc_now, write_json
from analyst_factors.research_config import load_research_config
from .consensus_stage import current_consensus, table_stats
from .dispersion_diagnostics import rq4, summary
from .dispersion_engine import LEVEL, PAIRS, WIDE, build_row
from .dispersion_reconciliation import verify_cases
from .forecast_pairing import Forecast
from .revision_engine import SignalInput
from .revision_stage import current_revision

KEY=("stock_code","research_month")
LAYOUT={"factors":(WIDE,KEY),"levels":(LEVEL,(*KEY,"forecast_target_date")),
        "pairing":(PAIRS,(*KEY,"forecast_target_date","lag_months"))}
PANEL_INPUTS=("features.sqlite3","projection.json","baseline_factors.sqlite3")
ANALYST_INPUTS=("consensus.sqlite3","forecasts.sqlite3")
REVISION_INPUTS=("analyst_factors.sqlite3",)


def create(conn: sqlite3.Connection, name: str, fields: tuple[str,...], key: tuple[str,...]) -> None:
    """Use SQLite primary keys for global uniqueness and typed signal partitions."""
    integers={"universe_eligible","fiscal_offset","window_days","lag_months","lag_fiscal_offset",
              "entrants","exits","expired_exits","confirmed_updates","continued","disputed_source_brokers",
              "eps_unit_risk_flag","price_gap_risk","extreme_revision_risk"}
    texts={"stock_code","research_month","lag_month","forecast_method"}
    def field(k: str) -> str:
        dtype=("TEXT" if k in texts or k.endswith(("date","reason")) else
               "INTEGER" if k in integers or k.endswith("_count") else "REAL")
        return f"{k} {dtype}"+(" NOT NULL" if k in key else "")
    conn.execute(f"CREATE TABLE {name} ({','.join(map(field,fields))},PRIMARY KEY ({','.join(key)})) WITHOUT ROWID")


def write_factors(conn: sqlite3.Connection, features: sqlite3.Connection, snapshots: sqlite3.Connection,
                  revision_path: Path, anchors: dict, rules: dict) -> None:
    """Stream security snapshots once; the price contract selects only features.close_price."""
    features.execute("ATTACH DATABASE ? AS revised",(revision_path.resolve().as_uri()+"?mode=ro",))
    sql,batches={},defaultdict(list)
    for name,(fields,key) in LAYOUT.items():
        create(conn,name,fields,key)
        sql[name]=f"INSERT INTO {name} VALUES ({','.join('?' for _ in fields)})"
    feature_rows=features.execute("""SELECT x.stock_code,x.research_month,x.signal_date,x.close_price,x.universe_eligible,
        r.price_gap_risk,r.extreme_revision_risk,r.universe_eligible FROM rows x
        JOIN revised.factors r USING(stock_code,research_month) ORDER BY x.stock_code,x.research_month""")
    forecast_rows=snapshots.execute("""SELECT stock_code,research_month,signal_date,forecast_target_date,broker_name,
        forecast_eps,publication_date,availability_date,report_ids_json,same_day_eps_conflict FROM broker_snapshot
        ORDER BY stock_code,research_month,forecast_target_date,broker_name""")
    upstream=iter(groupby(forecast_rows,key=lambda r:r[0]))
    active=next(upstream,None)
    for i,(stock,rows) in enumerate(groupby(feature_rows,key=lambda r:r[0]),1):
        signals,risks={},{}
        for _,month,day,close,eligible,gap,extreme,verified in rows:
            if eligible!=verified or anchors.get(month)!=day:
                raise ValueError("上游信号时点或资格不一致")
            signals[month]=SignalInput(day,close,None,bool(eligible))
            risks[month]=(gap,extreme)
        history=defaultdict(dict)
        if active and active[0]<stock:
            raise ValueError("券商快照证券缺少正式证券月")
        if active and active[0]==stock:
            for _,month,day,target,broker,eps,published,available,ids,tie in active[1]:
                if month not in signals or day!=signals[month].day or not published<available<=day<=target:
                    raise ValueError("上游券商快照时点或证券月无效")
                history[month,target][broker]=Forecast(eps,published,available,frozenset(json.loads(ids)),bool(tie))
            active=next(upstream,None)
        for month in signals:
            wide,levels,pairs=build_row(stock,month,signals,anchors,history,risks[month],rules)
            batches["factors"].append(tuple(wide[k] for k in WIDE))
            batches["levels"].extend(tuple(row[k] for k in LEVEL) for row in levels)
            batches["pairing"].extend(tuple(row[k] for k in PAIRS) for row in pairs)
        if len(batches["factors"])>=15000:
            for name,batch in batches.items():
                conn.executemany(sql[name],batch)
                batch.clear()
        if i%1000==0:
            print(f"04-C：已处理 {i:,} 只历史证券。",flush=True)
    if active:
        raise ValueError("剩余券商快照缺少正式证券月")
    for name,batch in batches.items():
        conn.executemany(sql[name],batch)
    conn.commit()


def run(project: Path) -> Path:
    """Verify the existing artifacts and produce an idempotent dispersion-only build."""
    project,cfg=load_research_config(project)
    config=cfg["analyst_dispersion"]
    panel_path,panel=current_build(project/cfg["panel_build"]["output_root"])
    consensus_path,consensus=current_consensus(project/cfg["analyst_consensus"]["output_root"])
    revision_path,revision=current_revision(project/cfg["analyst_revision"]["output_root"])
    ids={"stage_03b":panel["build_id"],"stage_04a":consensus["build_id"],"stage_04b":revision["build_id"]}
    if config["required_builds"]!=ids or consensus["stage_03b_build_id"]!=ids["stage_03b"] or any(
            revision["inputs"][key]!=ids[key] for key in ("stage_03b","stage_04a")):
        raise ValueError("Stage 04-C 上游构建与正式登记不一致")
    control=json.loads((panel_path/"baseline_manifest.json").read_text(encoding="utf-8"))
    if control["panel_build_id"]!=ids["stage_03b"]:
        raise ValueError("量价控制与正式面板版本不同")
    assure_files(panel_path,panel,PANEL_INPUTS[:2])
    assure_files(panel_path,control,PANEL_INPUTS[2:])
    assure_files(consensus_path,consensus,ANALYST_INPUTS)
    assure_files(revision_path,revision,REVISION_INPUTS)
    inherit=revision["parameters"]
    date_rule=consensus["parameters"]["availability_and_windows"]
    if (inherit["primary_fiscal_offset"],inherit["alternate_fiscal_offset"],inherit["window_days"])!=(1,0,90) or (
        inherit["consensus_method"]!="broker_latest" or inherit["signal_availability"]!="strict_next_reference_session"):
        raise ValueError("预测期限、窗口或统计单位不符合 04-C 快照合同")
    if (config["standard_deviation_ddof"]!=1 or config["iqr_method"]!="linear" or config["iqr_probabilities"]!=[.25,.75]
        or config["minimum_sd_brokers"]!=2 or config["minimum_matched_brokers"]!=2 or config["minimum_iqr_brokers"]!=4
        or config["primary_lag_months"]!=1 or config["alternate_lag_months"]!=3):
        raise ValueError("分歧研究参数不符合正式版本")
    rules=config | {k:inherit[k] for k in ("primary_fiscal_offset","alternate_fiscal_offset","window_days",
        "signal_availability","target_month_day","snapshot_start","eps_basis","price_field")} | {
        "forecast_method":inherit["consensus_method"],"relative_eps_floor":inherit["positive_eps_denominator_exclusive"],
        "rq4_windows":sorted([date_rule["window_days"],*date_rule["window_sensitivity_days"]])}
    inputs=ids | {"files":{**{n:panel["files"][n] for n in PANEL_INPUTS[:2]},
        **{n:control["files"][n] for n in PANEL_INPUTS[2:]},
        **{n:consensus["files"][n] for n in ANALYST_INPUTS},**{n:revision["files"][n] for n in REVISION_INPUTS}}}
    src=Path(__file__).parents[1]
    names=("analyst/dispersion_stage.py","analyst/dispersion_engine.py","analyst/dispersion_diagnostics.py",
           "analyst/dispersion_reconciliation.py","analyst/forecast_pairing.py","analyst/consensus.py",
           "analyst/forecast_loader.py","data/panel_clock.py","factors/analyst_dispersion.py",
           "factors/analyst_level.py","factors/baseline_stage.py")
    code={name:file_sha256(src/name) for name in names}
    build_id=contract_hash({"rules":rules,"inputs":inputs,"implementation":code})[:16]
    root=project/config["output_root"]
    root.mkdir(parents=True,exist_ok=True)
    dst=root/build_id
    if dst.is_dir():
        manifest=json.loads((dst/"manifest.json").read_text(encoding="utf-8"))
        if manifest["build_id"]!=build_id:
            raise ValueError("Stage 04-C 产物版本标识不符")
        assure_files(dst,manifest,manifest["files"])
        write_json(root/"current.json",{"build_id":build_id})
        print("04-C：复核并复用正式构建。",flush=True)
        return dst
    projection=json.loads((panel_path/"projection.json").read_text(encoding="utf-8"))
    anchors={k:v.date for k,v in monthly_signals(TradingCalendar(projection["sessions"])).items()}
    feature_file=panel_path/"features.sqlite3"
    revision_file=revision_path/REVISION_INPUTS[0]
    with TemporaryDirectory(prefix="dispersion-",dir=root) as temporary:
        folder=Path(temporary)/build_id
        folder.mkdir()
        with closing(open_readonly(feature_file)) as features, closing(open_readonly(
                consensus_path/ANALYST_INPUTS[0])) as broker, closing(open_readonly(
                consensus_path/ANALYST_INPUTS[1])) as forecast, closing(sqlite3.connect(
                folder/"analyst_dispersion.sqlite3",uri=True)) as result:
            print("04-C：使用阶段 04-A 快照构建分歧与同财年配对。",flush=True)
            write_factors(result,features,broker,revision_file,anchors,rules)
            print("04-C：核对联合主键、覆盖与同期 Pearson/Spearman。",flush=True)
            stats=summary(result,feature_file,panel_path/PANEL_INPUTS[2],revision_file,rules)
            if stats["rows"]!=panel["rows_per_partition"]:
                raise ValueError("宽表行数和正式面板不一致")
            print("04-C：执行 RQ4 同键诊断与真实案例复算。",flush=True)
            stats["rq4"]=rq4(result,forecast,rules)
            stats["reconciliation"]=verify_cases(result,broker,features,rules)
            tables={name:table_stats(result,name,"research_month",k) for name,(_,k) in LAYOUT.items()}
        write_json(folder/"summary.json",stats)
        write_json(folder/"manifest.json",{"stage":"04-C analyst-dispersion","build_id":build_id,"inputs":inputs,
            "parameters":rules,"implementation":code,"executed_at_utc":utc_now(),"config_version":config["version"],
            "tables":tables,"files":file_manifest(folder,("analyst_dispersion.sqlite3","summary.json"))})
        folder.rename(dst)
    write_json(root/"current.json",{"build_id":build_id})
    return dst


def current_dispersion(root: Path) -> tuple[Path,dict]:
    identifier=json.loads((root/"current.json").read_text(encoding="utf-8"))["build_id"]
    folder=(root/identifier).resolve()
    if folder.parent!=root.resolve():
        raise ValueError("Stage 04-C 版本目录越界")
    manifest=json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
    if manifest["build_id"]!=identifier:
        raise ValueError("Stage 04-C 指针与清单不一致")
    return folder,manifest
