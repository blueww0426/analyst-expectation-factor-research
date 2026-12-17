"""Build the Stage 04-B immutable, signal-only analyst factor database."""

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
from .forecast_pairing import Forecast
from .revision_diagnostics import revision_summary
from .revision_engine import ALT_FIELDS, PAIR_FIELDS, WIDE_FIELDS, SignalInput, build_row
from .revision_reconciliation import verify_cases

FEATURE_FILES = ("features.sqlite3","baseline_factors.sqlite3","projection.json")
FORECAST_FILE = "consensus.sqlite3"
FACTOR_KEY = ("stock_code","research_month")
PAIR_KEY = (*FACTOR_KEY,"forecast_target_date","lag_months")


def create(conn: sqlite3.Connection, name: str, fields: tuple[str,...], key: tuple[str,...]) -> None:
    """Create a typed local SQLite partition."""
    exact_integer = {"universe_eligible","fy1_brokers","fy0_brokers","growth_common",
        "fiscal_offset","lag_months","lag_fiscal_offset","price_gap_risk","extreme_revision_risk","eps_basis_unverified",
        "entrants","exits","expired_exits","confirmed_updates","continued","unconfirmed_source_changes",
        "updated_up","updated_down","updated_unchanged","up","down","unchanged","disputed_tie_brokers"}
    exact_text = {"stock_code","research_month","lag_month","forecast_target_date","reason"}
    def column(name: str) -> str:
        dtype = ("TEXT" if name in exact_text or "date" in name or name.endswith("_reason") else
                 "INTEGER" if name in exact_integer or "common_" in name or name.endswith("_count") else "REAL")
        return f"{name} {dtype}" + (" NOT NULL" if name in key else "")
    conn.execute(f"CREATE TABLE {name} ({','.join(map(column,fields))}, PRIMARY KEY({','.join(key)})) WITHOUT ROWID")


def write_factors(conn: sqlite3.Connection, features: sqlite3.Connection, snapshots: sqlite3.Connection,
                  anchors: dict, rules: dict) -> None:
    """Stream one security at a time without loading or copying the full upstream broker table."""
    layout = {"factors":(WIDE_FIELDS,FACTOR_KEY), "alternatives":(ALT_FIELDS,FACTOR_KEY),
              "pairing":(PAIR_FIELDS,PAIR_KEY)}
    sql = {}
    batches = defaultdict(list)
    for name,(fields,key) in layout.items():
        create(conn,name,fields,key)
        sql[name] = f"INSERT INTO {name} VALUES ({','.join('?' for _ in fields)})"
    feature_cursor=features.execute("""SELECT stock_code,research_month,signal_date,close_price,monthly_return,
        universe_eligible FROM rows ORDER BY stock_code,research_month""")
    broker_cursor=snapshots.execute("""SELECT stock_code,research_month,signal_date,forecast_target_date,broker_name,
        forecast_eps,publication_date,availability_date,report_ids_json,same_day_eps_conflict
        FROM broker_snapshot ORDER BY stock_code,research_month,forecast_target_date,broker_name""")
    upstream_groups=iter(groupby(broker_cursor,key=lambda r:r[0]))
    next_group=next(upstream_groups,None)
    for i,(stock,rows) in enumerate(groupby(feature_cursor,key=lambda r:r[0]),1):
        signals={month:SignalInput(day,price,total,bool(eligible)) for _,month,day,price,total,eligible in rows}
        if any(anchors.get(m)!=s.day for m,s in signals.items()):
            raise ValueError("面板日期与参考月末不一致")
        history=defaultdict(dict)
        if next_group and next_group[0]<stock:
            raise ValueError("券商快照存在未匹配的证券")
        if next_group and next_group[0]==stock:
            for _,month,day,target,broker,eps,pub,avail,ids,tie in next_group[1]:
                if (month not in signals or signals[month].day!=day or not pub<avail<=day<=target):
                    raise ValueError("券商快照的主键或时点无效")
                history[month,target][broker]=Forecast(eps,pub,avail,frozenset(json.loads(ids)),bool(tie))
            next_group=next(upstream_groups,None)
        for month in signals:
            wide, alt, pairs=build_row(stock,month,signals,anchors,history,rules)
            batches["factors"].append(tuple(wide[k] for k in WIDE_FIELDS))
            if alt:
                batches["alternatives"].append(tuple(alt[k] for k in ALT_FIELDS))
            batches["pairing"].extend(tuple(p[k] for k in PAIR_FIELDS) for p in pairs)
        if len(batches["factors"])>=15_000:
            for name,data in batches.items():
                conn.executemany(sql[name],data)
                data.clear()
        if i%1000==0:
            print(f"04-B：已处理 {i:,} 只历史证券。",flush=True)
    if next_group:
        raise ValueError("收尾时发现未匹配的券商快照")
    for name,data in batches.items():
        conn.executemany(sql[name],data)
    conn.commit()


def run(project: Path) -> Path:
    """Check input commitments and build idempotent local outputs."""
    project,cfg=load_research_config(project)
    rules=cfg["analyst_revision"]
    panel_path,panel=current_build(project/cfg["panel_build"]["output_root"])
    forecast_path,forecast=current_consensus(project/cfg["analyst_consensus"]["output_root"])
    if forecast["build_id"]!=rules["required_consensus_build"] or forecast["stage_03b_build_id"]!=panel["build_id"]:
        raise ValueError("Stage 04-A 或 Stage 03-B 上游版本与登记不一致")
    control=json.loads((panel_path/"baseline_manifest.json").read_text(encoding="utf-8"))
    if control["panel_build_id"]!=panel["build_id"]:
        raise ValueError("基准控制表对应的面板构建不一致")
    assure_files(panel_path,panel,("features.sqlite3","projection.json"))
    assure_files(panel_path,control,("baseline_factors.sqlite3",))
    assure_files(forecast_path,forecast,(FORECAST_FILE,))
    source=forecast["parameters"]
    date_rule=source["availability_and_windows"]
    if (rules["primary_fiscal_offset"]!=1 or rules["alternate_fiscal_offset"]!=0 or rules["revision_months"]!=[1,3,6]
        or rules["direction_months"]!=1 or rules["acceleration_months"]!=[1,2] or date_rule["window_days"]!=90
        or source["main_method"]!="broker_latest" or rules["growth_offsets"]!=[0,1] or rules["alternate_growth_offsets"]!=[1,2]
        or rules["primary_minimum_brokers"]!=2 or rules["positive_eps_denominator_exclusive"]<=0
        or rules["unchanged_eps_tolerance"]<=0 or rules["history_start_policy"]!="flag_left_censor_at_snapshot_start"):
        raise ValueError("Stage 04-B 参数与正式输入合同不一致")
    parameters=rules | {"window_days":date_rule["window_days"],"consensus_method":source["main_method"],
                          "target_month_day":source["target_calendar_month_day"],
                          "snapshot_start":panel["month_range"][0],"signal_availability":date_rule["availability"]}
    inputs={"stage_03b":panel["build_id"],"stage_04a":forecast["build_id"],
            "files":{name:panel["files"][name] for name in ("features.sqlite3","projection.json")} |
            {"baseline_factors.sqlite3":control["files"]["baseline_factors.sqlite3"],
             "consensus.sqlite3":forecast["files"][FORECAST_FILE]}}
    src=Path(__file__).parents[1]
    files=("analyst/forecast_pairing.py","analyst/revision_engine.py","analyst/revision_stage.py",
           "analyst/revision_diagnostics.py","analyst/revision_reconciliation.py","factors/analyst_level.py",
           "factors/analyst_revision.py","data/panel_clock.py","factors/baseline_stage.py",
           "analyst/forecast_loader.py")
    implementation={name:file_sha256(src/name) for name in files}
    build_id=contract_hash({"parameters":parameters,"inputs":inputs,"implementation":implementation})[:16]
    root=project/rules["output_root"]
    root.mkdir(parents=True,exist_ok=True)
    destination=root/build_id
    if destination.is_dir():
        manifest=json.loads((destination/"manifest.json").read_text(encoding="utf-8"))
        if manifest["build_id"]!=build_id:
            raise ValueError("Stage 04-B 产物清单版本不一致")
        assure_files(destination,manifest,manifest["files"])
        write_json(root/"current.json",{"build_id":build_id})
        print("04-B：复核并复用同配置、同输入、同实现构建。",flush=True)
        return destination
    projection=json.loads((panel_path/"projection.json").read_text(encoding="utf-8"))
    anchors={k:v.date for k,v in monthly_signals(TradingCalendar(projection["sessions"])).items()}
    with TemporaryDirectory(prefix="revision-",dir=root) as temp:
        folder=Path(temp)/build_id
        folder.mkdir()
        with closing(open_readonly(panel_path/"features.sqlite3")) as features, closing(
                open_readonly(forecast_path/FORECAST_FILE)) as snapshots, closing(
                sqlite3.connect(folder/"analyst_factors.sqlite3",uri=True)) as result:
            print("04-B：流式读取正式券商快照，按真实目标日及自然月配对。",flush=True)
            write_factors(result,features,snapshots,anchors,parameters)
            expected=panel["rows_per_partition"]
            if result.execute("SELECT count(*) FROM factors").fetchone()[0]!=expected:
                raise ValueError("因子表行数与 Stage 03-B 不一致")
            print("04-B：汇总覆盖与构成分解，独立复算实际样本。",flush=True)
            stats=revision_summary(result,panel_path,parameters)
            stats["reconciliation"]=verify_cases(result,snapshots,features,parameters)
            tables={n:table_stats(result,n,"research_month",k) for n,k in (
                ("factors",FACTOR_KEY),("alternatives",FACTOR_KEY),("pairing",PAIR_KEY))}
        write_json(folder/"summary.json",stats)
        write_json(folder/"manifest.json",{"stage":"04-B analyst-revision","build_id":build_id,
            "config_version":rules["version"],"executed_at_utc":utc_now(),"parameters":parameters,
            "inputs":inputs,"implementation":implementation,"tables":tables,
            "files":file_manifest(folder,("analyst_factors.sqlite3","summary.json"))})
        folder.rename(destination)
    write_json(root/"current.json",{"build_id":build_id})
    return destination


def current_revision(root: Path) -> tuple[Path,dict]:
    identifier=json.loads((root/"current.json").read_text(encoding="utf-8"))["build_id"]
    folder=(root/identifier).resolve()
    if folder.parent!=root.resolve():
        raise ValueError("Stage 04-B 版本目录越界")
    manifest=json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
    if manifest["build_id"]!=identifier:
        raise ValueError("Stage 04-B 指针与清单不匹配")
    return folder,manifest
