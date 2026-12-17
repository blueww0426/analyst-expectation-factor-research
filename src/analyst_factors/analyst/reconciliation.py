"""Independently recompute selected real cases directly from frozen CSV text."""

from collections import defaultdict
from datetime import date
from math import isclose, isfinite
from pathlib import Path
import sqlite3
import json
from statistics import mean

from analyst_factors.data.calendar import TradingCalendar
from analyst_factors.data.panel_diagnostics import projected_rows

from .forecast_loader import RAW_FIELDS


def reconcile(conn: sqlite3.Connection, paths: list[Path], calendar: TradingCalendar,
              window: int, rules: dict) -> dict:
    """Compute broker averages with an independent loop and check stored source membership."""
    selections = {
        "first_research_month": "research_month='2018-01'",
        "december_fy0": "research_month='2024-12' AND relative_fiscal_year='FY0'",
        "january_same_calendar_target": "research_month='2025-01' AND relative_fiscal_year='FY0'",
        "negative_consensus": "consensus_eps<0",
        "same_day_distinct_eps": "same_day_conflicting_broker_count>0",
        "same_day_several_reports": "same_day_multi_broker_count>0",
        "many_brokers": "valid_broker_count>=10",
        "last_signal_year": "research_month='2026-11'",
    }
    cases = {}
    for name, predicate in selections.items():
        row = conn.execute(f"""SELECT stock_code,research_month,signal_date,forecast_target_date,consensus_eps
            FROM main_consensus WHERE {predicate} LIMIT 1""").fetchone()
        if row:
            cases[name] = row
    cross = conn.execute("""SELECT x.stock_code,x.research_month,x.signal_date,x.forecast_target_date,x.consensus_eps,
                y.research_month,y.signal_date,y.consensus_eps
        FROM main_consensus x JOIN main_consensus y ON x.stock_code=y.stock_code
        AND x.forecast_target_date=y.forecast_target_date
        WHERE x.research_month='2024-12' AND x.relative_fiscal_year='FY1' AND y.research_month='2025-01'
        LIMIT 1""").fetchone()
    if cross:
        stock, first, day, target, eps, second, day2, eps2 = cross
        cases["rollover_same_target_december"] = (stock, first, day, target, eps)
        cases["rollover_same_target_january"] = (stock, second, day2, target, eps2)
    kept = {(r[0], r[3]): set() for r in cases.values()}
    for raw in projected_rows(paths, RAW_FIELDS):
        key = raw[0].strip(), raw[2].strip()
        if key in kept:
            kept[key].add(raw)
    results = []
    for name, (stock, month, signal, target, published_result) in cases.items():
        per_report = defaultdict(set)
        same_day_raw_rows = joint_raw_rows = 0
        for _, report_date, _, report_id, publication, authors, broker, eps in kept[stock, target]:
            try:
                written, released, value = date.fromisoformat(report_date.strip()), date.fromisoformat(publication.strip()), float(eps)
            except ValueError:
                continue
            if not (isfinite(value) and report_id.strip() and written <= released):
                continue
            event = calendar.next(released.isoformat())
            same_day_raw_rows += released.isoformat() == signal
            if event is None or event > signal:
                continue
            if len(authors.split(",")) > 1:
                joint_raw_rows += 1
            per_report[report_id.strip()].add((written, released, " ".join(broker.split()), value))
        per_broker = defaultdict(list)
        for rid, variants in per_report.items():
            if len(variants) != 1:
                continue
            _, released, broker, eps = next(iter(variants))
            if broker and 0 <= (date.fromisoformat(signal) - released).days < window:
                per_broker[broker].append((released, eps, rid))
        stored = {broker: (actual, set(json.loads(ids))) for broker, actual, ids in conn.execute(
            """SELECT broker_name,forecast_eps,report_ids_json FROM broker_snapshot
            WHERE stock_code=? AND research_month=? AND forecast_target_date=?""", (stock, month, target))}
        assert per_broker.keys() == stored.keys(), f"{name}: broker sets differ"
        values = []
        for broker, reports in per_broker.items():
            last = max(day for day, _, _ in reports)
            eps = mean(value for day, value, _ in reports if day == last)
            ids = {rid for day, _, rid in reports if day == last}
            assert isclose(eps, stored[broker][0], rel_tol=1e-12, abs_tol=1e-12) and ids == stored[broker][1], name
            values.append(eps)
        calculated = mean(values)
        assert isclose(published_result, calculated, rel_tol=1e-12, abs_tol=1e-12), name
        results.append({"case": name, "research_month": month, "target_year": int(target[:4]),
                        "broker_count": len(values), "absolute_error": abs(published_result-calculated),
                        "same_day_source_rows": same_day_raw_rows, "joint_source_rows": joint_raw_rows})
    if len(results) < 5:
        raise ValueError("真实样本独立复算覆盖不足")
    return {"cases": results, "missing_case_types": sorted(set(selections) - set(cases)),
            "passed": len(results), "failed": 0}

