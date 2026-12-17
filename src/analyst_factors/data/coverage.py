"""Summarize keyed observations, historical coverage and read-only cross-table diagnostics."""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from datetime import date
from functools import lru_cache
import json
import re

from .audit import number, SECURITY_CODE
from .file_scanner import valid_date


@lru_cache(maxsize=65536)
def day_number(value: str) -> int | None:
    """Convert a complete date to an ordinal without guessing incomplete dates."""
    cleaned = valid_date(value)
    return date.fromisoformat(cleaned).toordinal() if cleaned else None


def histogram(buckets: Counter, edges: list, value: int | float | None) -> None:
    if value is not None:
        buckets[bisect_left(edges, value)] += 1


def bins(counts: Counter, edges: list) -> list[dict]:
    return [{"upper_inclusive": limit, "count": counts[index]} for index, limit in enumerate([*edges, None])]


def match_rate(left: set, right: set) -> dict:
    """Use the number of distinct valid left-side codes as the denominator."""
    matched = len(left & right)
    return {"base": len(left), "matched": matched, "unmatched": len(left) - matched,
            "rate": matched / len(left) if left else None}


def period_table(records: Counter, coverage: dict, raw: Counter | None = None) -> list[dict]:
    return [{"period": period, "records": records[period], "raw_rows": raw[period] if raw is not None else None,
             "codes": len(coverage[period]) if isinstance(coverage[period], set) else coverage[period]}
            for period in sorted(records)]


def summarize_small(connection, code: str, schema: dict, diagnostics: dict, summary: dict, context: dict) -> None:
    """Measure all distinct variants; isolate candidate-key multiplicities from full duplicates."""
    for label, query in {
        "duplicate_keys": "SELECT count(*) FROM (SELECT 1 FROM observations WHERE valid=1 GROUP BY code,suffix HAVING sum(n)>1)",
        "conflicting_keys": "SELECT count(*) FROM (SELECT 1 FROM observations WHERE valid=1 GROUP BY code,suffix HAVING count(*)>1)",
    }.items():
        summary[label] = connection.execute(query).fetchone()[0]
    coverage = defaultdict(set)
    periods, raw, annual = Counter(), Counter(), Counter()
    annual_codes = defaultdict(set)
    report_year, report_month = defaultdict(set), defaultdict(set)
    report_stocks_year, report_stocks_month = defaultdict(set), defaultdict(set)
    forecasts_per_report = defaultdict(set)
    broker_coverage, analyst_coverage = Counter(), Counter()
    lag, eps, target_year, lead = Counter(), Counter(), Counter(), Counter()
    forecast_checks = Counter()
    index_data = defaultdict(lambda: {"names": set(), "dates": set(), "rows": 0})
    stock_dates = defaultdict(set)
    industry_names = defaultdict(set)
    event_types, event_year = Counter(), defaultdict(Counter)
    fields = schema["date"], schema["code"]
    distinct_codes = set()
    dates = set()

    for payload, count in connection.execute("SELECT payload,n FROM observations"):
        row = json.loads(payload)
        day, security = valid_date(row[fields[0]]), row[fields[1]]
        valid_security = bool(SECURITY_CODE.fullmatch(security))
        if valid_security:
            distinct_codes.add(security)
        else:
            summary["quality"]["invalid_code_rows"] += count
        if day:
            dates.add(day)
            periods[day[:7]] += 1
            raw[day[:7]] += count
            annual[day[:4]] += 1
            if valid_security:
                coverage[day[:7]].add(security)
                annual_codes[day[:4]].add(security)

        if code == "AF_Forecast":
            report, report_day, terminal = row["ReportID"], valid_date(row["Rptdt"]), valid_date(row["Fenddt"])
            if report_day:
                if report:
                    report_year[report_day[:4]].add(report)
                    report_month[report_day[:7]].add(report)
                if valid_security:
                    report_stocks_year[report_day[:4]].add(security)
                    report_stocks_month[report_day[:7]].add(security)
            if valid_security and day:
                context["forecast_publish_year"][day[:4]].add(security)
            if report and terminal:
                forecasts_per_report[report].add(terminal[:4])
            if terminal:
                target_year[terminal[:4]] += 1
            if day and report_day:
                days = day_number(day) - day_number(report_day)
                histogram(lag, diagnostics["forecast_lag_days"], days)
                forecast_checks["publication_before_report"] += days < 0
            if day and terminal:
                days = day_number(terminal) - day_number(day)
                lead["target_before_publication"] += days < 0
                lead["beyond_diagnostic_horizon"] += days > diagnostics["forecast_far_days"]
            value = number(row["Feps"])
            histogram(eps, diagnostics["forecast_eps_bins"], value)
            if value is not None:
                forecast_checks["negative_eps"] += value < 0
                forecast_checks["absolute_eps_over_100"] += abs(value) > 100
            if row["Brokern"].strip():
                broker_coverage[row["Brokern"]] += 1
            signature = row["AnanmID"].strip()
            components = re.split(r"\s*[,，;；|、]+\s*", signature) if signature else []
            if components and all(component.isascii() and component.isdigit() for component in components):
                forecast_checks["parseable_signature"] += 1
                forecast_checks["multi_analyst_signature"] += len(set(components)) > 1
                analyst_coverage.update(set(components))
            elif signature:
                forecast_checks["unresolved_signature"] += 1
            else:
                forecast_checks["blank_signature"] += 1
        elif code == "AF_Co" and valid_security:
            listing = valid_date(row["Listdt"])
            if listing:
                stock_dates[security].add(listing)
        elif code == "IDX_Idxtrd" and valid_security:
            item = index_data[security]
            item["rows"] += 1
            if row["Idxtrd09"]:
                item["names"].add(row["Idxtrd09"])
            if day:
                item["dates"].add(day)
        elif code == "STK_INDUSTRYCLASS" and valid_security and day:
            system = row["IndustryClassificationID"]
            industry_names[system].add(row["IndustryClassificationName"])
            if row["IndustryCode"]:
                context["industry"][system][security][day].add(row["IndustryCode"])
        elif code in {"SPT_LTDSTACHG", "SPT_Trdchg"}:
            event = row["Chgtype"]
            event_types[event] += 1
            announced = valid_date(row["Annoudt"])
            if day and announced:
                summary["quality"]["execution_before_announcement"] += day < announced
            if day and valid_security:
                event_year[day[:4]][event] += 1
            # The export uses two-letter transitions such as AX, SX and TX.
            # The local dictionary explicitly labels the terminal state X.
            if code == "SPT_Trdchg" and valid_security and day and event in {"X", "AX", "SX", "TX"}:
                context["terminations"][security].add(day)

    context["codes"][code] = distinct_codes
    context["dates"][code] = dates
    summary.update(code_count=len(distinct_codes), first=min(dates, default=""), last=max(dates, default=""),
                   monthly=period_table(periods, coverage, raw), annual=period_table(annual, annual_codes))
    if code == "AF_Forecast":
        summary["analyst"] = {"checks": dict(forecast_checks), "target_year": dict(sorted(target_year.items())), "lead": dict(lead),
                              "lag": bins(lag, diagnostics["forecast_lag_days"]), "eps": bins(eps, diagnostics["forecast_eps_bins"]),
                              "distinct_reports": len(forecasts_per_report),
                              "multiple_target_year_reports": sum(len(years) > 1 for years in forecasts_per_report.values()),
                              "report_annual": [{"period": period, "reports": len(report_year[period]), "stocks": len(report_stocks_year[period])}
                                                for period in sorted(report_year)],
                              "report_monthly": [{"period": period, "reports": len(report_month[period]), "stocks": len(report_stocks_month[period])}
                                                 for period in sorted(report_month)],
                              "broker_count": len(broker_coverage), "analyst_token_count": len(analyst_coverage),
                              "broker_distribution": dict(Counter(broker_coverage.values())),
                              "analyst_distribution": dict(Counter(analyst_coverage.values()))}
    elif code == "AF_Co":
        context["listings"] = {security: next(iter(values)) for security, values in stock_dates.items() if len(values) == 1}
        summary["listing_date_conflict_codes"] = sum(len(values) > 1 for values in stock_dates.values())
        summary["listing_annual"] = dict(Counter(day[:4] for day in context["listings"].values()))
    elif code == "IDX_Idxtrd":
        context["index_dates"] = {code: item["dates"] for code, item in index_data.items()}
        summary["indexes"] = {code: {"names": sorted(item["names"]), "records": item["rows"],
                                      "start": min(item["dates"], default=""), "end": max(item["dates"], default=""),
                                      "days": len(item["dates"])} for code, item in sorted(index_data.items())}
    elif code == "STK_INDUSTRYCLASS":
        summary["industry_systems"] = {system: sorted(names) for system, names in sorted(industry_names.items())}
    elif event_types:
        summary["event_types"] = dict(event_types)
        summary["event_annual"] = dict(event_year)
        if code == "SPT_Trdchg":
            terminal_by_year = defaultdict(set)
            for security, events in context["terminations"].items():
                for day in events:
                    terminal_by_year[day[:4]].add(security)
            summary["terminal_annual"] = {year: len(codes) for year, codes in sorted(terminal_by_year.items())}
            summary["terminal_codes"] = len(context["terminations"])


def summarize_quotes(connection, diagnostics: dict, summary: dict, context: dict) -> None:
    """Audit one security-day at a time and exclude conflicted keys from price diagnostics."""
    daily_counts, daily_raw, daily_codes = Counter(), Counter(), Counter()
    month_counts, year_counts = Counter(), Counter()
    month_codes, year_codes = defaultdict(set), defaultdict(set)
    markets, statuses, returns, caps = Counter(), Counter(), Counter(), Counter()
    year_status, year_quality = defaultdict(Counter), defaultdict(Counter)
    annual_latest = defaultdict(dict)
    market_codes = defaultdict(set)
    quality = summary["quality"]
    listings = context.get("listings", {})
    terminations = {security: max(dates) for security, dates in context["terminations"].items()}
    reference_days = sorted(context.get("index_dates", {}).get("000001", ()))
    prior_index_day = dict(zip(reference_days[1:], reference_days))
    prev_code = prev_day = None
    prev_adj = prev_close = None
    a_share_markets = set(diagnostics["a_share_market_codes"])
    prelisting_codes, termination_codes, st_codes = set(), set(), set()

    query = """SELECT code,suffix,count(*),sum(n),max(valid),min(market),min(status),min(ret),min(cap),min(close),min(adj)
               FROM observations GROUP BY code,suffix"""
    for security, raw_day, variants, multiplicity, valid, market, status, ret, cap, close, adj in connection.execute(query):
        if not valid:
            continue
        day = valid_date(raw_day)
        year, month = day[:4], day[:7]
        daily_counts[day] += variants
        daily_raw[day] += multiplicity
        daily_codes[day] += 1
        month_counts[month] += variants
        year_counts[year] += variants
        month_codes[month].add(security)
        year_codes[year].add(security)
        quality["duplicate_keys"] += multiplicity > 1
        quality["conflicting_keys"] += variants > 1
        year_quality[year]["conflicting_keys"] += variants > 1
        if variants > 1:
            prev_code = prev_day = None
            continue
        markets[market] += 1
        market_codes[market].add(security)
        statuses[status] += 1
        year_status[year][status] += 1
        if status in diagnostics["st_trade_status_codes"]:
            st_codes.add(security)
        listing = listings.get(security)
        if listing and day < listing:
            quality["before_first_listing_keys"] += 1
            prelisting_codes.add(security)
        termination = terminations.get(security)
        if termination and day > termination:
            quality["after_latest_termination_keys"] += 1
            termination_codes.add(security)
        if market in a_share_markets:
            annual_latest[year][security] = (day, cap)
            histogram(returns, diagnostics["stock_return_bins"], ret)
            histogram(caps, diagnostics["stock_cap_bins_thousands"], cap)
        if prev_code == security and prev_day == prior_index_day.get(day):
            if prev_adj and prev_adj > 0 and adj is not None and ret is not None:
                quality["comparable_return_checked"] += 1
                discrepancy = abs(adj / prev_adj - 1 - ret) > diagnostics["adjusted_return_tolerance"]
                quality["comparable_return_disagreement"] += discrepancy
                year_quality[year]["comparable_return_disagreement"] += discrepancy
            if prev_close and prev_close > 0 and close is not None:
                quality["absolute_close_jumps_over_30pct"] += abs(close / prev_close - 1) > 0.30
        year_quality[year]["missing_close_keys"] += close is None
        year_quality[year]["missing_return_keys"] += ret is None
        prev_code, prev_day, prev_adj, prev_close = security, day, adj, close

    dates = set(daily_counts)
    all_codes = set().union(*year_codes.values())
    context["codes"]["TRD_Dalyr"] = all_codes
    context["dates"]["TRD_Dalyr"] = dates
    context["quote_year"] = year_codes
    context["annual_a_share_latest"] = annual_latest
    context["a_share_quote_codes"] = set().union(*(market_codes[market] for market in a_share_markets))
    first, last = min(dates, default=""), max(dates, default="")
    reference_window = {day for day in reference_days if first <= day <= last}
    index_first, index_last = min(reference_window, default=""), max(reference_window, default="")
    summary.update(code_count=len(all_codes), first=first, last=last,
                   duplicate_keys=quality["duplicate_keys"], conflicting_keys=quality["conflicting_keys"],
                   daily=period_table(daily_counts, daily_codes, daily_raw), monthly=period_table(month_counts, month_codes),
                   annual=period_table(year_counts, year_codes), market_types=dict(markets), trade_status=dict(statuses),
                   annual_status=dict(year_status), annual_quality=dict(year_quality),
                   a_share_return_bins=bins(returns, diagnostics["stock_return_bins"]),
                   a_share_cap_bins=bins(caps, diagnostics["stock_cap_bins_thousands"]),
                   calendar={"index_reference": "000001", "reference_days": len(reference_window),
                             "reference_days_without_quotes": sorted(reference_window - dates),
                             "quote_days_without_reference": sorted(day for day in dates - reference_window if index_first <= day <= index_last)},
                   prelisting_codes=len(prelisting_codes), after_termination_codes=len(termination_codes),
                   marked_st_codes=len(st_codes), terminated_codes_with_quotes=len(set(terminations) & all_codes))


def cross_table(context: dict) -> dict:
    """Compute code intersections and backward effective-date industry snapshot coverage."""
    codes = context["codes"]
    quotes = codes.get("TRD_Dalyr", set())
    forecast = codes.get("AF_Forecast", set())
    matches = {"AF_Forecast → TRD_Dalyr": match_rate(forecast, quotes)}
    if "a_share_quote_codes" in context:
        matches["AF_Forecast → TRD_Dalyr A-share"] = match_rate(forecast, context["a_share_quote_codes"])
    for table in ("AF_Co", "SPT_LTDSTACHG", "SPT_Trdchg", "STK_INDUSTRYCLASS"):
        matches[f"TRD_Dalyr → {table}"] = match_rate(quotes, codes.get(table, set()))
        matches[f"{table} → TRD_Dalyr"] = match_rate(codes.get(table, set()), quotes)
    by_year = {year: match_rate(covered, context.get("quote_year", {}).get(year, set()))
               for year, covered in sorted(context["forecast_publish_year"].items())}
    industry = []
    cap_coverage = []
    for year, latest in sorted(context.get("annual_a_share_latest", {}).items()):
        covered = context["forecast_publish_year"].get(year, set())
        for system, members in context["industry"].items():
            matched, conflicted = 0, 0
            by_industry = defaultdict(lambda: [0, 0])
            for security, (day, _) in latest.items():
                history = members.get(security, {})
                effective = sorted(history)
                position = bisect_right(effective, day)
                if not position:
                    continue
                choices = history[effective[position - 1]]
                if len(choices) != 1:
                    conflicted += 1
                    continue
                matched += 1
                counts = by_industry[next(iter(choices))]
                counts[0] += 1
                counts[1] += security in covered
            industry.append({"year": year, "system": system, "stocks": len(latest), "matched": matched,
                             "conflicted": conflicted, "coverage": matched / len(latest) if latest else None,
                             "industry_analyst_coverage": {key: values for key, values in sorted(by_industry.items())}})
        cap_sample = sorted((cap, security) for security, (_, cap) in latest.items() if cap and cap > 0)
        groups = [[0, 0] for _ in range(5)]
        for index, (_, security) in enumerate(cap_sample):
            group = groups[index * 5 // len(cap_sample)]
            group[0] += 1
            group[1] += security in covered
        cap_coverage.append({"year": year, "low_to_high_quintiles": groups})
    return {"code_matches": matches, "forecast_publication_year_matches": by_year,
            "annual_industry": industry, "annual_cap_coverage": cap_coverage}
