"""Normalize the frozen eight-column forecast export while retaining source text."""

from collections import Counter
from collections.abc import Iterable
from datetime import date
from functools import lru_cache
from math import isfinite
from pathlib import Path
import re
import sqlite3

from analyst_factors.data.audit import SECURITY_CODE
from analyst_factors.data.calendar import TradingCalendar
from analyst_factors.data.file_scanner import valid_date
from analyst_factors.data.panel_diagnostics import projected_rows
from analyst_factors.data.point_in_time import forecast_availability

RAW_FIELDS = ("Stkcd", "Rptdt", "Fenddt", "ReportID", "DeclareDate", "AnanmID", "Brokern", "Feps")
RAW_COLUMNS = ("raw_stock", "raw_report_date", "raw_target", "raw_report_id", "raw_published",
               "raw_signature", "raw_broker", "raw_eps")
NORMAL_COLUMNS = ("stock_code", "report_date", "target_date", "report_id", "publication_date",
                  "analyst_ids", "broker_name", "forecast_eps", "availability_date", "date_status",
                  "eps_status", "signature_status", "standard_year_end", "near_zero_eps")
COLUMNS = (*RAW_COLUMNS, *NORMAL_COLUMNS)


@lru_cache(maxsize=8192)
def parse_date(value: str) -> str | None:
    return valid_date(value.strip())


@lru_cache(maxsize=16384)
def parse_signature(value: str, delimiters: str) -> tuple[str, str]:
    """Retain digit IDs as text; decline to split unfamiliar formats."""
    if not value.strip():
        return "", "blank"
    tokens = [part.strip() for part in re.split(delimiters, value.strip())]
    if not all(token.isascii() and token.isdigit() for token in tokens):
        return "", "unresolved"
    ids = sorted(set(tokens))
    return "|".join(ids), "joint" if len(ids) > 1 else "single"


def parse_eps(raw: str) -> tuple[float | None, str]:
    if not raw.strip():
        return None, "blank"
    try:
        value = float(raw)
    except ValueError:
        return None, "unparseable"
    return (value, "valid") if isfinite(value) else (None, "nonfinite")


def normalize(raw: tuple[str, ...], calendar: TradingCalendar, rules: dict) -> tuple:
    """Return original text and the clean observation with reliability flags."""
    code, raw_written, raw_target, report, raw_published, signature, broker, raw_eps = raw
    written, published, target = map(parse_date, (raw_written, raw_published, raw_target))
    ids, signature_status = parse_signature(signature, rules["analyst_id_delimiters"])
    eps, eps_status = parse_eps(raw_eps)
    available = None
    if not raw_published.strip():
        status = "missing_publication"
    elif not (written and published and target):
        status = "invalid_date"
    elif published < written:
        status = "publication_before_report"
    elif not (available := forecast_availability(calendar, written, published)):
        status = "no_next_session"
    else:
        status = "valid"
    return (*raw, code.strip() if SECURITY_CODE.fullmatch(code.strip()) else None,
            written, target, report.strip() or None, published, ids,
            " ".join(broker.split()) or None, eps, available, status, eps_status, signature_status,
            bool(target and target[5:] == rules["target_calendar_month_day"]),
            eps is not None and 0 < abs(eps) < rules["near_zero_absolute_eps"])


def create_forecast_table(conn: sqlite3.Connection) -> None:
    numeric = {"forecast_eps": "REAL", "standard_year_end": "INTEGER", "near_zero_eps": "INTEGER"}
    columns = ", ".join(name + " " + numeric.get(name, "TEXT") for name in COLUMNS)
    conn.execute(f"CREATE TABLE forecast ({columns}, UNIQUE ({', '.join(RAW_COLUMNS)}))")


def ingest(conn: sqlite3.Connection, paths: Iterable[Path], calendar: TradingCalendar, rules: dict) -> int:
    """Load exact-unique raw records in batches and index the signal-time lookup."""
    create_forecast_table(conn)
    query = f"INSERT OR IGNORE INTO forecast VALUES ({','.join('?' for _ in COLUMNS)})"
    rows = []
    seen = 0
    for raw in projected_rows(paths, RAW_FIELDS):
        rows.append(normalize(raw, calendar, rules))
        seen += 1
        if len(rows) == 20_000:
            conn.executemany(query, rows)
            rows.clear()
    conn.executemany(query, rows)
    conn.execute("CREATE INDEX forecast_identity ON forecast(stock_code, target_date, report_id, availability_date)")
    conn.commit()
    return seen


def structure(conn: sqlite3.Connection, seen: int) -> dict:
    """Summarize raw-vs-report grains and deduplicated forecast quality."""
    groups = {name: dict(conn.execute(f"SELECT {name},count(*) FROM forecast GROUP BY {name}"))
              for name in ("date_status", "eps_status", "signature_status")}
    counts = conn.execute("""SELECT count(*), sum(forecast_eps<0), sum(forecast_eps=0),
        sum(near_zero_eps), sum(NOT standard_year_end AND target_date IS NOT NULL),
        sum(target_date<publication_date), count(DISTINCT raw_broker), count(DISTINCT broker_name),
        count(DISTINCT stock_code), sum(broker_name IS NULL), min(publication_date), max(publication_date),
        min(target_date),max(target_date) FROM forecast""").fetchone()
    ids, delimiters = set(), Counter()
    for signature, raw_signature in conn.execute("SELECT analyst_ids,raw_signature FROM forecast WHERE analyst_ids<>''"):
        ids.update(signature.split("|"))
        delimiters.update({character for character in raw_signature if not character.isdigit() and not character.isspace()})
    identity = conn.execute("""SELECT count(*), sum(n>1), sum(eps_values>1), sum(n-1), sum(metadata_conflict)
        FROM (SELECT count(*) n, count(DISTINCT forecast_eps) eps_values,
            (count(DISTINCT publication_date)>1 OR count(DISTINCT broker_name)>1 OR count(DISTINCT report_date)>1) metadata_conflict
        FROM forecast WHERE stock_code IS NOT NULL AND report_id IS NOT NULL AND target_date IS NOT NULL
        GROUP BY stock_code,target_date,report_id)""").fetchone()
    reports = conn.execute("""SELECT count(*),sum(fiscal_dates>1),sum(author_variants>1)
        FROM (SELECT count(DISTINCT target_date) fiscal_dates,
        count(DISTINCT nullif(analyst_ids,'')) author_variants FROM forecast
        WHERE stock_code IS NOT NULL AND report_id IS NOT NULL GROUP BY stock_code,report_id)""").fetchone()
    target_suffix = dict(conn.execute("SELECT substr(target_date,6),count(*) FROM forecast WHERE target_date IS NOT NULL GROUP BY 1 ORDER BY 2 DESC,1"))
    return {"physical_rows": seen, "distinct_rows": counts[0], "exact_duplicates": seen-counts[0],
            "negative_eps": counts[1], "zero_eps": counts[2], "near_zero_eps": counts[3],
            "non_year_end": counts[4], "target_before_publication": counts[5],
            "raw_broker_spellings": counts[6], "normalized_broker_names": counts[7],
            "security_codes": counts[8], "missing_broker": counts[9],
            "publication_range": counts[10:12], "target_range": counts[12:14],
            "recognized_analyst_ids": len(ids), "recognized_join_delimiters": dict(delimiters),
            "report_target_keys": identity[0], "duplicate_report_target_keys": identity[1],
            "eps_conflict_keys": identity[2], "extra_report_target_rows": identity[3],
            "metadata_conflict_keys": identity[4], "independent_security_reports": reports[0],
            "reports_with_multiple_targets": reports[1], "reports_with_signature_variants": reports[2],
            "target_month_days": target_suffix, **groups}


def fiscal_offset(signal: str, target: str, year_end: str = "12-31") -> int | None:
    """Return the project fiscal-year offset for an actual, unexpired year end."""
    if target < signal or target[5:] != year_end:
        return None
    return int(target[:4]) - int(signal[:4])


@lru_cache(maxsize=8192)
def ordinal(day: str) -> int:
    return date.fromisoformat(day).toordinal()

