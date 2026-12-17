"""Stage 03-A: targeted coverage, calendar and candidate eligibility summaries."""

from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
import csv
from datetime import date, timedelta
import json
from pathlib import Path

from analyst_factors.research_config import load_research_config
from .audit import SECURITY_CODE, manifest_rows, number
from .calendar import TradingCalendar
from .coverage import match_rate
from .file_scanner import valid_date
from .industry import industry_asof, industry_history
from .point_in_time import backward_match, forecast_availability
from .universe import historical_state, listing_event, state_event


def projected_rows(paths: Iterable[Path], fields: tuple[str, ...]) -> Iterator[tuple[str, ...]]:
    """Stream requested columns of the already audited CSVs without coercing identifiers."""
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            header = next(reader)
            positions = tuple(header.index(field) for field in fields)
            for row in reader:
                if row:
                    yield tuple(row[position] for position in positions)


def load_stage_inputs(project: Path, scope: dict) -> tuple[dict, dict]:
    """Use the existing asset registry and archived audit evidence to bind frozen CSVs."""
    audited = json.loads((project / scope["audit_summary"]).read_text(encoding="utf-8"))
    registered = defaultdict(dict)
    frozen = (project / scope["input_root"]).resolve()
    for item in manifest_rows(project):
        if item["eligible"] and item["source_table"] in scope["allowed_tables"]:
            path = item["resolved"].resolve()
            if not path.is_relative_to(frozen):
                raise ValueError("正式诊断来源超出冻结归档目录")
            if path.name in registered[item["source_table"]]:
                raise ValueError("同一表存在重名的归档资产")
            registered[item["source_table"]][path.name] = (path, item["sha256"])
    paths = {}
    for table_code, distinct_count in scope["allowed_tables"].items():
        table = audited["tables"][table_code]
        expected = {file["file"]: (file["bytes"], file["sha256"]) for file in table["files"]}
        current = {name: (path.stat().st_size, digest) for name, (path, digest) in registered[table_code].items()}
        if current != expected or table["distinct_rows"] != distinct_count:
            raise ValueError(f"{table_code} 归档元数据与冻结的验收汇总不一致")
        paths[table_code] = [registered[table_code][name][0] for name in expected]
    return paths, audited


def reference_calendar(paths: list[Path], reference: str) -> tuple[TradingCalendar, dict]:
    dates = defaultdict(set)
    for code, day in projected_rows(paths, ("Indexcd", "Idxtrd01")):
        if parsed := valid_date(day):
            dates[code].add(parsed)
    calendar = TradingCalendar(dates[reference])
    stats = {code: coverage_comparison(dates[reference], days) for code, days in sorted(dates.items())}
    return calendar, stats


def coverage_comparison(reference: set[str], days: set[str]) -> dict:
    if not days:
        return {"sessions": 0, "first": None, "last": None, "reference_missing_in_span": None, "extra": 0}
    first, last = min(days), max(days)
    return {"sessions": len(days), "first": first, "last": last,
            "reference_missing_in_span": sum(first <= day <= last for day in reference - days),
            "extra": len(days - reference)}


def quote_projection(paths: list[Path], snapshot_dates: set[str], a_codes: set[str]) -> tuple:
    """Retain day/market coverage, annual code sets and only requested cross sections."""
    markets = defaultdict(set)
    by_year = defaultdict(lambda: defaultdict(set))
    annual_a = defaultdict(set)
    first_a = {}
    snapshots = defaultdict(dict)
    fields = ("Stkcd", "Trddt", "Markettype", "Trdsta", "Clsprc", "Dsmvtll", "Dsmvosd", "Dnvaltrd")
    for code, day, market, status, close, cap, float_cap, turnover in projected_rows(paths, fields):
        if not SECURITY_CODE.fullmatch(code) or not valid_date(day):
            continue
        markets[market].add(day)
        by_year[day[:4]][code].add(market)
        if market in a_codes:
            annual_a[day[:4]].add(code)
            if code not in first_a or day < first_a[code]:
                first_a[code] = day
        if day in snapshot_dates and market in a_codes:
            quote = (status, number(close), number(cap), number(float_cap), number(turnover))
            if code in snapshots[day] and snapshots[day][code] != quote:
                raise ValueError("诊断截面存在冲突行情键")
            snapshots[day][code] = quote
    return markets, by_year, annual_a, first_a, snapshots


def company_listings(paths: list[Path]) -> dict[str, str]:
    dates = defaultdict(set)
    for security, listed in projected_rows(paths, ("Stkcd", "Listdt")):
        if parsed := valid_date(listed):
            dates[security].add(parsed)
    return {security: next(iter(values)) for security, values in dates.items() if len(values) == 1}


def state_sources(paths: dict) -> tuple[dict, dict, list[dict]]:
    names, listings = defaultdict(list), defaultdict(list)
    events_by_year = defaultdict(Counter)
    for security, transition, announced, effective in projected_rows(paths["SPT_Trdchg"], ("Stkcd", "Chgtype", "Annoudt", "Execudt")):
        if event := state_event(transition, announced, effective):
            names[security].append(event)
            events_by_year[event.effective[:4]][f"name:{event.value}"] += 1
    for security, status, announced, effective in projected_rows(paths["SPT_LTDSTACHG"], ("Stkcd", "Stkstatac", "Annoudt", "Execudt")):
        if event := listing_event(status, announced, effective):
            listings[security].append(event)
            events_by_year[event.effective[:4]][f"listing:{event.value}"] += 1
    return names, listings, [{"year": year, **counts} for year, counts in sorted(events_by_year.items())]


def forecast_projection(paths: list[Path], years: set[str], calendar: TradingCalendar,
                        anchors: list[str], window_days: int) -> tuple[dict, dict, dict]:
    early = defaultdict(dict)
    invalid_codes = defaultdict(set)
    coverage = defaultdict(set)
    for code, written, published, target, eps in projected_rows(paths, ("Stkcd", "Rptdt", "DeclareDate", "Fenddt", "Feps")):
        published_day = valid_date(published)
        if not published_day:
            continue
        year = published_day[:4]
        if not SECURITY_CODE.fullmatch(code):
            if year in years:
                invalid_codes[year].add(code)
            continue
        if year in years:
            first, last = early[year].get(code, (published_day, published_day))
            early[year][code] = min(first, published_day), max(last, published_day)
        target_day = valid_date(target)
        if not target_day or number(eps) is None:
            continue
        available = forecast_availability(calendar, written, published_day)
        if not available:
            continue
        start = bisect_left(anchors, available)
        if start == len(anchors):
            continue
        expires = min(target_day, (date.fromisoformat(published_day) + timedelta(days=window_days - 1)).isoformat())
        for day in anchors[start:]:
            if day > expires:
                break
            coverage[day].add(code)
    return early, invalid_codes, coverage


def early_diagnosis(early, invalid, quotes, listings, names, events, industries, a_codes, system) -> tuple[list[dict], list[dict]]:
    """Explain same-year misses with documented evidence and an explicit residual."""
    all_markets = defaultdict(set)
    for by_code in quotes.values():
        for code, markets in by_code.items():
            all_markets[code].update(markets)
    annual, breakdown = [], []
    for year, by_code in sorted(early.items()):
        current = quotes[year]
        all_match = match_rate(set(by_code), set(current))
        a_match = match_rate(set(by_code), {code for code, markets in current.items() if markets & a_codes})
        reasons = Counter()
        segments = Counter()
        for code, (first, last) in by_code.items():
            matched = code in current
            evidence = current.get(code) or all_markets.get(code, set())
            market = ("有A股历史观测" if evidence & a_codes else
                      "仅观测到非A股" if evidence else "未知市场")
            listing, _ = historical_state(names.get(code, ()), first, None, set(), events.get(code, ()))
            industry = industry_asof(industries, code, system, last)
            sector = industry.value[1] if industry.status == "matched" else "行业未知或冲突"
            for dimension, bucket in (("市场证据", market), ("首次发布日上市状态", listing), ("末次发布日历史行业", sector)):
                segments[(dimension, bucket, matched)] += 1
            if matched:
                continue
            if market == "仅观测到非A股":
                reason = "仅观测到非A股报价（其他年份）"
            elif listings.get(code, "") > last:
                reason = "资料首次上市晚于当年末次发布"
            elif listing == "terminated":
                reason = "当年首次发布前已知终止上市"
            elif code in all_markets:
                reason = "其他年份有报价，当年无报价"
            elif code in listings and listings[code] <= last:
                reason = "已记载上市日期，所有归档行情均无报价"
            else:
                reason = "未知（身份或行情证据不足）"
            reasons[reason] += 1
        annual.append({"year": year, "all_quotes": all_match, "a_quotes": a_match,
                       "invalid_distinct_codes_outside_denominator": len(invalid.get(year, set())),
                       "reasons": [{"reason": label, "count": count, "share": count / all_match["unmatched"]}
                                   for label, count in reasons.most_common()]})
        for dimension, bucket in sorted({(key[0], key[1]) for key in segments}):
            matched, missing = segments[dimension, bucket, True], segments[dimension, bucket, False]
            breakdown.append({"year": year, "dimension": dimension, "bucket": bucket, "matched": matched, "missing": missing,
                              "rate": missing / (matched + missing)})
    return annual, breakdown


def universe_snapshots(anchors, calendar, first_a, snapshots, names, events, coverage, st_codes, min_age) -> list[dict]:
    output = []
    for day in anchors:
        analysis = Counter()
        listing_states, st_states = Counter(), Counter()
        for code, first in first_a.items():
            if first > day:
                continue
            analysis["observed_a_by_cutoff"] += 1
            quote = snapshots[day].get(code)
            listing, st = historical_state(names.get(code, ()), day, quote[0] if quote else None, st_codes, events.get(code, ()))
            listing_states[listing] += 1
            if listing in {"terminated", "conflict"}:
                continue
            analysis["historical_candidate"] += 1
            st_states[st] += 1
            if listing in {"suspended_listing", "delisting_period", "pt"} or not quote or st != "non_st":
                continue
            if (date.fromisoformat(day) - date.fromisoformat(first)).days < min_age:
                continue
            if any(value is None or value <= 0 for value in quote[1:]):
                continue
            analysis["base_candidate"] += 1
            if code not in coverage[day]:
                continue
            analysis["analyst_candidate"] += 1
            execution = calendar.next(day)
            if execution:
                execution_quote = snapshots[execution].get(code)
                analysis["execution_observed_ex_post"] += execution_quote is not None
                known_names = [event for event in names.get(code, ()) if event.available and event.available < execution]
                known_listing = [event for event in events.get(code, ()) if event.available and event.available < execution]
                execution_state, _ = historical_state(known_names, execution,
                                                      execution_quote[0] if execution_quote else None,
                                                      st_codes, known_listing)
                analysis["execution_known_block"] += execution_state in {"terminated", "suspended_listing"}
        output.append({"anchor": day, "next_session": calendar.next(day), "counts": dict(analysis),
                       "listing_states_before_layer1": dict(listing_states), "layer1_st_states": dict(st_states),
                       "verified_execution": 0,
                       "unknown_execution": analysis["analyst_candidate"] - analysis["execution_known_block"]})
    return output


def run(project: Path) -> Path:
    """Produce only aggregate Stage 03-A evidence using the frozen local archive."""
    project, config = load_research_config(project)
    options = config["panel_design_diagnostics"]
    paths, audited = load_stage_inputs(project, config["data_scope"])
    calendar, index_stats = reference_calendar(paths["IDX_Idxtrd"], options["reference_index_code"])
    months = calendar.periods()
    yearly = {row["period"][:4]: row["last"] for row in months if not row["right_edge"]}
    anchors = list(yearly.values())
    snapshot_dates = set(anchors) | {next_day for anchor in anchors if (next_day := calendar.next(anchor))}
    a_codes = set(audited["diagnostics"]["a_share_market_codes"])
    st_codes = set(audited["diagnostics"]["st_trade_status_codes"])
    print("03-A：读取日历、证券年度覆盖及少量候选截面。", flush=True)
    markets, quotes, annual_a, first_a, snapshots = quote_projection(paths["TRD_Dalyr"], snapshot_dates, a_codes)
    print("03-A：检查已冻结预测日期、行业生效日期和状态事件。", flush=True)
    companies = company_listings(paths["AF_Co"])
    names, events, changes = state_sources(paths)
    industry_fields = ("Symbol", "IndustryClassificationID", "IndustryClassificationName", "ImplementDate", "IndustryCode", "IndustryName")
    industries, catalog = industry_history(projected_rows(paths["STK_INDUSTRYCLASS"], industry_fields))
    early, invalid, coverage = forecast_projection(paths["AF_Forecast"], set(map(str, options["early_publication_years"])),
                                                  calendar, anchors, options["illustrative_forecast_validity_days"])
    early_rows, segments = early_diagnosis(early, invalid, quotes, companies, names, events, industries, a_codes,
                                          options["comparison_industry_system"])
    reference = set(calendar.sessions)
    latest_complete = next(row["period"] for row in reversed(months) if not row["right_edge"])
    horizons = config["candidate_design"]["candidate_forward_return_months"]
    month_labels = [{"signal_month": month["period"], "signal_date": month["last"], "ends": calendar.label_endpoints(month["period"], horizons)}
                    for month in months if not month["right_edge"]]
    first_forecast = audited["tables"]["AF_Forecast"]["first"]
    sector_coverage = [{key: row[key] for key in ("system", "year", "stocks", "matched", "conflicted", "coverage")}
                       for row in audited["cross_table"]["annual_industry"]]
    result = {"parameters": options, "source": "Stage 02-D frozen archive, targeted projections", "annual_matching_baseline": audited["cross_table"]["forecast_publication_year_matches"],
              "early_diagnosis": early_rows, "early_segments": segments,
              "calendar": {"session_count": len(reference), "years": calendar.periods(False), "months": months, "index_coverage": index_stats,
                           "market_coverage": {code: coverage_comparison(reference, days) for code, days in sorted(markets.items())}},
              "annual_observed_a": {year: len(securities) for year, securities in sorted(annual_a.items())},
              "event_counts_by_effective_year": changes,
              "universe_snapshots": universe_snapshots(anchors, calendar, first_a, snapshots, names, events, coverage, st_codes,
                                                        options["illustrative_minimum_observed_age_days"]),
              "industry_catalog": catalog, "annual_industry_audit": sector_coverage,
              "time_boundaries": {"last_complete_candidate_month": latest_complete, "first_observed_forecast_publication": first_forecast,
                                  "calendar_window_first_full_dates": {days: (date.fromisoformat(first_forecast) + timedelta(days=days-1)).isoformat()
                                                                       for days in options["illustrative_forecast_windows_days"]},
                                  "last_calendar_signal_by_horizon": {h: next((row["signal_month"] for row in reversed(month_labels) if row["ends"][h]), None)
                                                                     for h in horizons},
                                  "example_label_endpoints": [row for row in month_labels if row["signal_month"] in {"2018-01", "2025-12", latest_complete}]}}
    output = project / options["output"]
    output.parent.mkdir(parents=True, exist_ok=True)
    buffer = output.with_suffix(".tmp")
    buffer.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    buffer.replace(output)
    return output
