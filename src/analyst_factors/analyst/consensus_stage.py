"""Historical consensus database build and immutable local lineage."""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from contextlib import closing
from itertools import groupby
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from analyst_factors.data.calendar import TradingCalendar
from analyst_factors.data.file_fingerprint import file_sha256
from analyst_factors.data.market_projection import assert_fingerprints, contract_hash, input_fingerprints
from analyst_factors.data.panel_diagnostics import load_stage_inputs
from analyst_factors.data.panel_storage import assure_files, current_build, file_manifest, open_readonly, utc_now, write_json
from analyst_factors.research_config import load_research_config
from .consensus import BROKER_FIELDS, CONSENSUS_FIELDS, METHODS, TIE_METHOD, Report, snapshots, summarize
from .coverage_diagnostics import diagnostics
from .forecast_loader import fiscal_offset, ingest, ordinal, structure
from .reconciliation import reconcile

CONSENSUS_KEY = ("stock_code", "research_month", "forecast_target_date", "consensus_method", "window_days")
BROKER_KEY = ("stock_code", "research_month", "forecast_target_date", "broker_name")
MAIN_INPUTS = ("features.sqlite3", "projection.json")


def make_table(conn: sqlite3.Connection, table: str, fields: tuple[str, ...], key: tuple[str, ...]) -> None:
    integers = {"forecast_target_year", "window_days", "conflict_flag", "same_day_eps_conflict",
                "min_forecast_age", "max_forecast_age"}
    real = {"consensus_eps", "forecast_eps", "mean_forecast_age", "median_forecast_age"}
    def field_definition(name: str) -> str:
        dtype = "INTEGER" if name in integers or name.endswith("_count") else "REAL" if name in real else "TEXT"
        return f"{name} {dtype} NOT NULL"
    conn.execute(f"CREATE TABLE {table} ({', '.join(map(field_definition, fields))}, "
                 f"PRIMARY KEY ({', '.join(key)})) WITHOUT ROWID")


def produce(source: sqlite3.Connection, conn: sqlite3.Connection, feature_path: Path,
            config: dict, windows: tuple[int, ...], main_window: int) -> None:
    """Join at the signal key before calculating one stock and actual target at a time."""
    make_table(conn, "consensus", CONSENSUS_FIELDS, CONSENSUS_KEY)
    make_table(conn, "broker_snapshot", BROKER_FIELDS, BROKER_KEY)
    conn.execute("""CREATE TABLE conflict_observations (
        stock_code TEXT, research_month TEXT, forecast_target_date TEXT, window_days INTEGER,
        PRIMARY KEY(stock_code,research_month,forecast_target_date,window_days)) WITHOUT ROWID""")
    cquery = f"INSERT INTO consensus VALUES ({','.join('?' for _ in CONSENSUS_FIELDS)})"
    bquery = f"INSERT INTO broker_snapshot VALUES ({','.join('?' for _ in BROKER_FIELDS)})"
    time_rows = defaultdict(list)
    with closing(open_readonly(feature_path)) as feature:
        for stock, month, signal in feature.execute("SELECT stock_code,research_month,signal_date FROM rows ORDER BY stock_code,research_month"):
            time_rows[stock].append((month, signal, ordinal(signal)))
    rows = source.execute("""SELECT stock_code,target_date,report_id,report_date,publication_date,
        availability_date,broker_name,forecast_eps,analyst_ids FROM forecast
        WHERE stock_code IS NOT NULL AND report_id IS NOT NULL AND date_status='valid'
        AND standard_year_end=1 AND eps_status='valid' AND publication_date<=target_date
        ORDER BY stock_code,target_date,report_id,availability_date""")
    crows, brows, xrows = [], [], []
    for (stock, target), group in groupby(rows, key=lambda r: r[:2]):
        if stock not in time_rows:
            continue
        observations = sorted((Report(*r[2:8], tuple(r[8].split("|")) if r[8] else ()) for r in group),
                              key=lambda report: report.published)
        published_days = [ordinal(r.published) for r in observations]
        counts = Counter(r.report_id for r in observations)
        repeated = [r for r in observations if counts[r.report_id] > 1]
        earliest = min(r.available for r in observations)
        last = max(ordinal(r.published) for r in observations) + max(windows) - 1
        for month, signal, day in time_rows[stock]:
            if signal < earliest:
                continue
            if signal > target or day > last:
                break
            offset = fiscal_offset(signal, target, config["target_calendar_month_day"])
            if offset not in config["fiscal_offsets"]:
                continue
            start = bisect_left(published_days, day - max(windows) + 1)
            stop = bisect_right(published_days, day)
            recent = observations[start:stop]
            if not recent:
                continue
            if repeated and start:
                observed_ids = {r.report_id for r in recent}
                recent = recent + [r for r in repeated if r.report_id in observed_ids and ordinal(r.published) < published_days[start]]
            by_window = snapshots(recent, signal, windows, main_window)
            for window, data in by_window.items():
                crows.extend(summarize(stock, month, signal, target, offset, window, data))
                if data[-1]:
                    xrows.append((stock, month, target, window))
                if window == main_window:
                    for broker, unit in data[1].items():
                        brows.append((stock, month, signal, target, broker, unit.eps, unit.published,
                                      max(r.available for r in unit.reports), json.dumps([r.report_id for r in unit.reports]),
                                      len(unit.reports), unit.disagreement))
        if len(crows) >= 25_000:
            conn.executemany(cquery, crows)
            conn.executemany(bquery, brows)
            conn.executemany("INSERT INTO conflict_observations VALUES (?,?,?,?)", xrows)
            crows.clear()
            brows.clear()
            xrows.clear()
    conn.executemany(cquery, crows)
    conn.executemany(bquery, brows)
    conn.executemany("INSERT INTO conflict_observations VALUES (?,?,?,?)", xrows)
    conn.execute(f"""CREATE VIEW main_consensus AS SELECT * FROM consensus
        WHERE consensus_method='broker_latest' AND window_days={int(main_window)}""")
    conn.commit()


def table_stats(conn: sqlite3.Connection, table: str, clock: str, key: tuple[str, ...]) -> dict:
    rows, start, end = conn.execute(f"SELECT count(*),min({clock}),max({clock}) FROM {table}").fetchone()
    return {"rows": rows, "columns": len(conn.execute(f"PRAGMA table_info({table})").fetchall()),
            "key": key, "time_field": clock, "time_range": [start, end]}


def run(project: Path) -> Path:
    """Verify sources, publish Stage 04-A databases and use validated artifacts on reruns."""
    project, cfg = load_research_config(project)
    rules = cfg["analyst_consensus"]
    upstream = cfg["panel_build"]
    analyst = upstream["analyst"]
    if (tuple(rules["methods"]) != METHODS or rules["main_method"] != METHODS[0] or
            rules["tie_sensitivity_method"] != TIE_METHOD or analyst["date_field"] != "DeclareDate" or
            analyst["availability"] != "strict_next_reference_session" or not analyst["exclude_publication_before_report"] or
            rules["age_boundary"] != "publication_age_less_than_window" or
            rules["report_conflict_policy"] != "exclude_conflicting_as_of_report" or
            rules["latest_date_tie_policy"] != "mean_distinct_reports" or rules["broker_name_policy"] != "whitespace_only" or
            rules["near_zero_absolute_eps"] <= 0):
        raise ValueError("当前实现不支持此一致预期规则")
    main_window = analyst["window_days"]
    windows = tuple(sorted({main_window, *analyst["window_sensitivity_days"]}))
    if min(windows) <= 0 or any(n < 0 for n in rules["fiscal_offsets"]):
        raise ValueError("一致预期配置窗口或财年偏移无效")
    root = project / rules["output_root"]
    root.mkdir(parents=True, exist_ok=True)
    paths, audited = load_stage_inputs(project, cfg["data_scope"])
    source = {"AF_Forecast": input_fingerprints(paths, audited, project)["AF_Forecast"]}
    assert_fingerprints(source, project)
    previous, panel = current_build(project / upstream["output_root"])
    assure_files(previous, panel, MAIN_INPUTS)
    control = json.loads((previous / "baseline_manifest.json").read_text(encoding="utf-8"))
    if control["panel_build_id"] != panel["build_id"]:
        raise ValueError("控制表与正式面板构建版本不同")
    assure_files(previous, control, ("baseline_factors.sqlite3",))
    lineage = {name: panel["files"][name] for name in MAIN_INPUTS} | {
        "baseline_factors.sqlite3": control["files"]["baseline_factors.sqlite3"]}
    code = {p.name: file_sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    code.update({name: file_sha256(Path(__file__).parents[1] / "data" / name)
                 for name in ("calendar.py", "point_in_time.py", "file_scanner.py", "panel_diagnostics.py")})
    parameters = rules | {"availability_and_windows": analyst}
    build_id = contract_hash({"parameters": parameters, "source": source, "upstream": lineage, "code": code})[:16]
    destination = root / build_id
    if destination.is_dir():
        manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
        if manifest["build_id"] != build_id:
            raise ValueError("一致预期产物版本标识不一致")
        assure_files(destination, manifest, manifest["files"])
        write_json(root / "current.json", {"build_id": build_id})
        print("04-A：指纹通过，复用现有一致预期产物。")
        return destination
    projection = json.loads((previous / "projection.json").read_text(encoding="utf-8"))
    calendar = TradingCalendar(projection["sessions"])
    with TemporaryDirectory(prefix="consensus-", dir=root.resolve()) as staging:
        directory = Path(staging) / build_id
        directory.mkdir()
        with closing(sqlite3.connect(directory / "forecasts.sqlite3")) as forecast, closing(
                sqlite3.connect(directory / "consensus.sqlite3", uri=True)) as result:
            print("04-A：标准化冻结预测并核对 EPS 与研报粒度。", flush=True)
            physical_rows = ingest(forecast, paths["AF_Forecast"], calendar, rules)
            quality = structure(forecast, physical_rows)
            if quality["distinct_rows"] != cfg["data_scope"]["allowed_tables"]["AF_Forecast"]:
                raise ValueError("实际精确去重后的预测行数与冻结记录数不一致")
            print("04-A：按真实目标日生成滚动一致预期与券商快照。", flush=True)
            produce(forecast, result, previous / "features.sqlite3", rules, windows, main_window)
            metadata = {"forecast": table_stats(forecast, "forecast", "publication_date",
                                               ("全八列原始文本",))}
            metadata.update({name: table_stats(result, name, clock, key) for name, clock, key in (
                ("consensus", "signal_date", CONSENSUS_KEY), ("broker_snapshot", "signal_date", BROKER_KEY),
                ("conflict_observations", "research_month", CONSENSUS_KEY[:3] + ("window_days",)))})
            print("04-A：比较覆盖选择、统计单位、窗口并独立复算。", flush=True)
            summary = diagnostics(result, forecast, previous, quality, windows, main_window, rules)
            summary["reconciliation"] = reconcile(result, paths["AF_Forecast"], calendar, main_window, rules)
            summary["metadata"] = metadata
        write_json(directory / "summary.json", summary)
        manifest = {"stage": "04-A analyst-consensus", "build_id": build_id,
                    "stage_03b_build_id": panel["build_id"], "executed_at_utc": utc_now(),
                    "config_version": rules["version"], "parameters": parameters, "raw_inputs": source,
                    "stage_03b_inputs": lineage, "implementation": code, "tables": metadata,
                    "files": file_manifest(directory, ("forecasts.sqlite3", "consensus.sqlite3", "summary.json"))}
        write_json(directory / "manifest.json", manifest)
        directory.rename(destination)
    write_json(root / "current.json", {"build_id": build_id})
    return destination


def current_consensus(root: Path) -> tuple[Path, dict]:
    identifier = json.loads((root / "current.json").read_text(encoding="utf-8"))["build_id"]
    directory = (root / identifier).resolve()
    if directory.parent != root.resolve():
        raise ValueError("一致预期构建指针越界")
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest["build_id"] != identifier:
        raise ValueError("一致预期构建指针及清单不一致")
    return directory, manifest
