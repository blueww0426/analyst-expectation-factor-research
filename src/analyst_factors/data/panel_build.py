"""Build isolated monthly feature, label and execution partitions from the frozen snapshot."""

from collections import Counter
from contextlib import ExitStack, closing
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from analyst_factors.research_config import load_research_config
from .calendar import TradingCalendar
from .file_fingerprint import file_sha256
from .formal_panel import analyst_flags, execution_row, feature_rows, forward_rows, reference_histories
from .market_projection import assert_fingerprints, build_projection, contract_hash, input_fingerprints
from .panel_clock import monthly_signals, shift_month
from .panel_diagnostics import load_stage_inputs
from .panel_storage import assure_files, create_partition, file_manifest, insert_partition, open_readonly, partition_columns, utc_now, write_json

PARTITIONS = ("features", "labels", "execution")


def query_dicts(connection, sql: str) -> list[dict]:
    cursor = connection.execute(sql)
    return [dict(zip((col[0] for col in cursor.description), row)) for row in cursor]


def panel_summary(directory: Path, rules: dict, signals: dict, sessions: tuple[str, ...], catalog: list[dict]) -> dict:
    """Summarize both sample designs and ex-post missingness, preserving denominators."""
    with closing(open_readonly(directory / "features.sqlite3")) as conn:
        base = "COUNT(*) AS rows, COUNT(DISTINCT stock_code) AS securities, SUM(universe_eligible) AS eligible, COUNT(DISTINCT CASE WHEN universe_eligible THEN stock_code END) AS eligible_securities, SUM(historical_universe_flag) AS historical_verified, SUM(analyst_coverage_flag AND universe_eligible) AS analyst_covered_eligible, SUM(industry_match_flag='matched' AND universe_eligible) AS industry_eligible, SUM(NOT state_known_flag) AS listing_unknown, SUM(NOT st_known_flag) AS st_unknown"
        monthly = query_dicts(conn, f"SELECT research_month AS period, min(signal_date) signal_date, {base} FROM rows GROUP BY research_month ORDER BY 1")
        annual = query_dicts(conn, f"SELECT substr(research_month,1,4) AS period, {base} FROM rows GROUP BY 1 ORDER BY 1")
        funnel = query_dicts(conn, "SELECT substr(research_month,1,4) AS year, eligibility_reason AS reason, COUNT(*) AS rows FROM rows GROUP BY 1,2 ORDER BY 1,2")
        splits = {name: query_dicts(conn, f"SELECT sample_split_{name} AS split, COUNT(*) AS rows, SUM(universe_eligible) AS eligible, COUNT(DISTINCT research_month) AS months FROM rows GROUP BY 1 ORDER BY 1")
                  for name in ("main", "extended")}
        layers = query_dicts(conn, "SELECT research_month AS period, SUM(universe_eligible AND analyst_coverage_flag) AS analyst_covered, SUM(universe_eligible AND NOT analyst_coverage_flag) AS analyst_uncovered FROM rows GROUP BY 1 ORDER BY 1")
        feature_count = conn.execute("SELECT count(*) FROM rows").fetchone()[0]
    labels, reasons, labels_by_split, label_monthly, boundaries = [], [], [], [], {}
    with closing(open_readonly(directory / "labels.sqlite3")) as conn:
        conn.execute("ATTACH DATABASE ? AS features", ((directory / "features.sqlite3").resolve().as_uri() + "?mode=ro",))
        for horizon in rules["label_horizons_months"]:
            suffix = f"_{horizon}m"
            joins = "FROM rows l JOIN features.rows f USING(stock_code,research_month)"
            metrics = f"COUNT(*) AS rows, SUM(f.universe_eligible) AS eligible, SUM(l.return_available_flag{suffix}) AS available, SUM(l.return_available_flag{suffix} AND f.universe_eligible) AS available_eligible, SUM(l.return_cross_main{suffix}=1) AS cross_main, SUM(l.return_cross_extended{suffix}=1) AS cross_extended, SUM(l.return_cross_main{suffix}=1 AND l.return_available_flag{suffix}) AS cross_main_observed, SUM(l.return_usable_main{suffix} AND f.universe_eligible) AS usable_main_eligible, SUM(l.return_usable_extended{suffix} AND f.universe_eligible) AS usable_extended_eligible"
            labels.extend({"horizon": horizon, **item} for item in query_dicts(conn, f"SELECT substr(l.research_month,1,4) AS year,{metrics} {joins} GROUP BY 1 ORDER BY 1"))
            label_monthly.extend({"horizon": horizon, **item} for item in query_dicts(conn, f"SELECT l.research_month AS month,{metrics} {joins} GROUP BY 1 ORDER BY 1"))
            for scheme in ("main", "extended"):
                labels_by_split.extend({"horizon": horizon, "scheme": scheme, **item} for item in query_dicts(
                    conn, f"SELECT f.sample_split_{scheme} AS split,{metrics} {joins} GROUP BY 1 ORDER BY 1"))
            reasons.extend({"horizon": horizon, **item} for item in query_dicts(conn, f"SELECT l.return_missing_reason{suffix} AS reason,COUNT(*) AS rows,SUM(f.universe_eligible) AS eligible {joins} GROUP BY 1 ORDER BY 1"))
            last = conn.execute(f"SELECT max(research_month) FROM rows WHERE return_end_date{suffix} IS NOT NULL").fetchone()[0]
            last_actual = conn.execute(f"SELECT max(research_month) FROM rows WHERE return_available_flag{suffix}=1").fetchone()[0]
            boundaries[str(horizon)] = {"latest_calendar_signal_month": last, "latest_with_any_complete_stock": last_actual,
                                        "endpoint": sessions[signals[shift_month(last, horizon)].execution] if last else None}
        label_count = conn.execute("SELECT count(*) FROM rows").fetchone()[0]
    with closing(open_readonly(directory / "execution.sqlite3")) as conn:
        execution = query_dicts(conn, "SELECT tradability_status, count(*) AS rows FROM rows GROUP BY 1 ORDER BY 1")
        execution_count = conn.execute("SELECT count(*) FROM rows").fetchone()[0]
    if feature_count != label_count or feature_count != execution_count:
        raise ValueError("特征、标签、执行主键数量不一致")
    return {"rows": feature_count, "columns": {name: len(partition_columns(name)) for name in PARTITIONS},
            "primary_key": ["stock_code", "research_month"], "monthly": monthly, "annual": annual,
            "eligibility_waterfall": funnel, "splits": splits, "coverage_layer": layers, "label_coverage": labels,
            "label_monthly": label_monthly, "labels_by_split": labels_by_split, "label_reasons": reasons, "label_boundaries": boundaries,
            "execution_status": execution, "industry_catalog": catalog}


def run(project: Path) -> Path:
    """Build deterministic partitions in a versioned directory with a published pointer."""
    project, config = load_research_config(project)
    rules = config["panel_build"]
    root = project / rules["output_root"]
    root.mkdir(parents=True, exist_ok=True)
    paths, audited = load_stage_inputs(project, config["data_scope"])
    identity = input_fingerprints(paths, audited, project)
    assert_fingerprints(identity, project)
    modules = ("calendar", "universe", "point_in_time", "industry", "returns", "panel", "panel_diagnostics",
               "formal_panel", "market_projection", "panel_clock", "panel_storage", "panel_build")
    implementation = {name: file_sha256(Path(__file__).with_name(name + ".py")) for name in modules}
    build_id = contract_hash({"rules": rules, "inputs": identity, "implementation": implementation})[:16]
    destination = root / build_id
    if destination.is_dir():
        manifest = json.loads((destination / "panel_manifest.json").read_text(encoding="utf-8"))
        assure_files(destination, manifest, manifest["files"])
        write_json(root / "current.json", {"build_id": build_id})
        print("03-B：复用并复核同配置、同实现、同输入的既有产物。")
        return destination

    # The unique staging directory is inside the authorized output root.
    with TemporaryDirectory(prefix="stage-", dir=root.resolve()) as staging:
        directory = Path(staging) / build_id
        directory.mkdir()
        projection = build_projection(directory, paths, audited, identity, rules)
        sessions = tuple(projection["sessions"])
        calendar = TradingCalendar(sessions)
        signals = monthly_signals(calendar)
        materialized = [signal for month, signal in signals.items() if month >= rules["first_signal_month"]]
        profiles, names, listings, industries, catalog = reference_histories(paths, rules["industry_system"])
        coverage, anomalies = analyst_flags(paths["AF_Forecast"], calendar, materialized, rules["analyst"], rules["first_analyst_year"])
        with (directory / "analyst_date_exceptions.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("stock_code", "report_id", "report_date", "publication_date", "forecast_end", "reason"))
            writer.writerows(sorted(anomalies))
        print("03-B：构建三份独立 SQLite 分区。", flush=True)
        grid = np.load(directory / "quotes.npy", mmap_mode="r")
        st_codes = set(audited["diagnostics"]["st_trade_status_codes"])
        with ExitStack() as stack:
            db = {name: stack.enter_context(closing(create_partition(directory / f"{name}.sqlite3", name))) for name in PARTITIONS}
            for i, code in enumerate(projection["codes"]):
                quotes = grid[i]
                name_events, listing_events = names.get(code, []), listings.get(code, [])
                events = name_events + listing_events
                features = list(feature_rows(code, quotes, sessions, materialized, signals, profiles.get(code, []),
                                             name_events, listing_events, industries, coverage.get(code, 0), st_codes, rules))
                keys = [{"stock_code": code, "research_month": row["research_month"]} for row in features]
                insert_partition(db["features"], "features", features)
                insert_partition(db["labels"], "labels", (forward_rows(key, signals[key["research_month"]], signals, quotes, sessions, events, rules) for key in keys))
                insert_partition(db["execution"], "execution", (execution_row(key, signals[key["research_month"]], quotes, sessions, name_events, listing_events, st_codes) for key in keys))
                if (i + 1) % 1000 == 0:
                    for conn in db.values():
                        conn.commit()
                    print(f"03-B：已构建 {i + 1:,} 只历史 A 股。", flush=True)
            for conn in db.values():
                conn.commit()
        del quotes, grid
        summary = panel_summary(directory, rules, signals, sessions, catalog)
        summary.update(analyst_date_exception_count=len(anomalies), benchmark=projection["benchmark"],
                       calendar_first=sessions[0], calendar_last=sessions[-1], parameters=rules)
        write_json(directory / "panel_summary.json", summary)
        files = [f"{name}.sqlite3" for name in PARTITIONS] + ["quotes.npy", "market.npy", "projection.json", "panel_summary.json", "analyst_date_exceptions.csv"]
        manifest = {"stage": "03-B panel-build", "config_version": rules["version"], "config_sha256": contract_hash(rules),
                    "build_id": build_id, "executed_at_utc": utc_now(), "inputs": identity, "implementation": implementation,
                    "rows_per_partition": summary["rows"], "columns": summary["columns"], "primary_key": summary["primary_key"],
                    "month_range": [summary["monthly"][0]["period"], summary["monthly"][-1]["period"]],
                    "files": file_manifest(directory, files)}
        write_json(directory / "panel_manifest.json", manifest)
        directory.rename(destination)
    write_json(root / "current.json", {"build_id": build_id})
    return destination
