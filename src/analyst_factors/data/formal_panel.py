"""Stage 03-B financial rules: signal-only eligibility and isolated forward windows."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from .audit import SECURITY_CODE, number
from .industry import industry_asof, industry_history
from .panel_clock import Signal, crosses_boundary, sample_split, shift_month
from .panel_diagnostics import projected_rows, state_sources
from .point_in_time import DatedObservation, backward_match, forecast_availability
from .file_scanner import valid_date
from .returns import compound_return
from .universe import NON_ST_QUOTE_STATES, historical_state


def positive(value: float) -> float | None:
    return float(value) if np.isfinite(value) and value > 0 else None


def bounded_return(quotes: np.ndarray, start: int, end: int) -> float | None:
    """Close-to-close compounding over exactly (start, end] with valid endpoints."""
    if not (0 <= start < end < len(quotes)) or not (positive(quotes[start]["close"]) and positive(quotes[end]["close"])):
        return None
    values = quotes["total"][start + 1:end + 1]
    if not np.isfinite(values).all() or np.any(values < -1):
        return None
    return compound_return(values)


def analyst_flags(paths: list[Path], calendar, signals: list[Signal], rule: dict, first_year: int) -> tuple[dict, set]:
    """Mark coverage existence only. Preserve distinct anomaly keys for local inspection."""
    days = [item.date for item in signals]
    masks = defaultdict(int)
    anomalies = set()
    fields = ("Stkcd", "ReportID", "Rptdt", rule["date_field"], "Fenddt", "Brokern", "Feps")
    for code, report, written, published, target, broker, eps in projected_rows(paths, fields):
        written, published, target = valid_date(written), valid_date(published), valid_date(target)
        if not published or int(published[:4]) < first_year:
            continue
        if written and published < written:
            anomalies.add((code, report, written, published, target, "publication_before_report"))
            if rule["exclude_publication_before_report"]:
                continue
        if not SECURITY_CODE.fullmatch(code) or not target or not broker.strip() or number(eps) is None:
            continue
        available = forecast_availability(calendar, written, published)
        if not available:
            continue
        start = bisect_left(days, available)
        expires = min(target, (date.fromisoformat(published) + timedelta(days=rule["window_days"] - 1)).isoformat())
        end = bisect_right(days, expires)
        if end > start:
            masks[code] |= ((1 << (end - start)) - 1) << start
    return masks, anomalies


def reference_histories(paths: dict, industry_system: str) -> tuple[dict, dict, dict, dict, list[dict]]:
    """Load small histories and use the documents' own effective and update columns."""
    profiles = defaultdict(list)
    for code, updated, listed in projected_rows(paths["AF_Co"], ("Stkcd", "Updt", "Listdt")):
        updated, listed = valid_date(updated), valid_date(listed)
        if updated and listed and listed <= updated:
            profiles[code].append(DatedObservation(updated, listed, updated))
    names, listings, _ = state_sources(paths)
    fields = ("Symbol", "IndustryClassificationID", "IndustryClassificationName", "ImplementDate", "IndustryCode", "IndustryName")
    industries, catalog = industry_history(row for row in projected_rows(paths["STK_INDUSTRYCLASS"], fields) if row[1] == industry_system)
    if not catalog:
        raise ValueError("登记的行业标准在冻结快照中不存在")
    return profiles, names, listings, industries, catalog


def feature_context(day: str, quote_state: str | None, names: list, listings: list, st_codes: set[str]) -> tuple[str, str]:
    """Use events known before the session, supplemented only by the session's actual quote."""
    known_names = [item for item in names if item.available and item.available < day]
    known_listings = [item for item in listings if item.available and item.available < day]
    listing, st = historical_state(known_names, day, quote_state, st_codes, known_listings)
    if listing == "unknown" and quote_state in (NON_ST_QUOTE_STATES | st_codes):
        listing = "active_observed"
    return listing, st


def listing_age(sessions: tuple[str, ...], index: int, first_quote: int, profiles: list) -> tuple[str, int, str]:
    """Count inclusive market sessions using a known date or an observed lower bound."""
    match = backward_match((item for item in profiles if item.effective < sessions[index]), sessions[index])
    if match.status == "matched" and match.value <= sessions[first_quote]:
        return str(match.value), index - bisect_left(sessions, str(match.value)) + 1, "dated_company_profile"
    return sessions[first_quote], index - first_quote + 1, "first_observed_a_quote_lower_bound"


def eligibility(listing: str, st: str, age: int, valid_quote: bool, rules: dict) -> str:
    """Return the earliest failing point of the registered waterfall."""
    if listing in {"terminated", "suspended_listing", "delisting_period", "pt"}:
        return "listing_restricted"
    if listing not in {"active", "active_observed"}:
        return "listing_unknown_or_conflict"
    if age < rules["minimum_listing_sessions"]:
        return "listing_age_below_minimum"
    if rules["exclude_st_and_unknown_status"] and st != "non_st":
        return "confirmed_st" if st == "st" else "st_unknown_or_conflict"
    return "eligible" if valid_quote else "invalid_necessary_quotes"


def feature_rows(code: str, quotes: np.ndarray, sessions: tuple[str, ...], signals: list[Signal], signal_map: dict,
                 profile: list, names: list, listings: list, industries: dict, mask: int, st_codes: set[str], rules: dict):
    """Yield monthly signal features using only prefix data, never label or execution quotes."""
    seen = np.flatnonzero(quotes["market"])
    if not len(seen):
        return
    first = int(seen[0])
    for position, signal in enumerate(signals):
        index = signal.index
        if index < first:
            continue
        quote = quotes[index]
        market = quotes["market"][seen[np.searchsorted(seen, index, side="right") - 1]]
        state = str(quote["state"]) if quote["market"] and quote["state"] else None
        listing, st = feature_context(signal.date, state, names, listings, st_codes)
        registered, age, age_source = listing_age(sessions, index, first, profile)
        close, cap, floating, amount = (positive(quote[name]) for name in ("close", "cap", "float_cap", "amount"))
        valid_quote = all(x is not None for x in (close, cap, floating, amount))
        industry = industry_asof(industries, code, rules["industry_system"], signal.date)
        industry_code, industry_name = industry.value if industry.status == "matched" else (None, None)
        previous = signal_map.get(shift_month(signal.month, -1))
        history = bounded_return(quotes[:index+1], previous.index, index) if previous else None
        reason = eligibility(listing, st, age, valid_quote, rules)
        flags = [flag for flag, matches in (("no_signal_quote", not quote["market"]), ("listing_" + listing, listing in {"unknown", "conflict"}),
                                            ("st_" + st, st in {"unknown", "conflict"}), ("industry_" + industry.status, industry.status != "matched")) if matches]
        yield {"stock_code": code, "research_month": signal.month, "signal_date": signal.date,
               "market_type": str(market), "listing_date": registered, "listing_date_source": age_source, "listing_age": age,
               "listing_status": listing, "st_status": st, "trading_status": state,
               "historical_universe_flag": listing in {"active", "active_observed", "delisting_period", "suspended_listing", "pt"},
               "universe_eligible": reason == "eligible", "eligibility_reason": reason,
               "industry_code": industry_code, "industry_name": industry_name, "industry_match_flag": industry.status,
               "close_price": close, "total_market_cap": cap, "float_market_cap": floating, "monthly_return": history,
               "analyst_coverage_flag": bool(mask & (1 << position)), "data_quality_flags": "|".join(flags),
               "state_known_flag": listing not in {"unknown", "conflict"}, "st_known_flag": st in {"non_st", "st"},
               "quote_valid_flag": valid_quote,
               "sample_split_main": sample_split(signal.date, rules["main"]),
               "sample_split_extended": sample_split(signal.date, rules["extended"])}


def window_label(quotes: np.ndarray, sessions: tuple[str, ...], start: int | None, end: int | None, events: list) -> tuple[float | None, str]:
    """Build one ex-post window. Observed delisting never implies a liquidation price."""
    if start is None or end is None:
        return None, "right_censored"
    if any(item.value == "terminated" and sessions[start] <= item.effective <= sessions[end] and
           item.available and item.available <= sessions[end] for item in events):
        return None, "delisting_final_return_unknown"
    absent = np.flatnonzero(quotes["market"][start:end + 1] == 0) + start
    known_gaps = sum(backward_match(events, sessions[j]).value == "suspended_listing" for j in absent) if events else 0
    if known_gaps:
        return None, "known_listing_suspension_gap" if known_gaps == len(absent) else "mixed_listing_suspension_and_unexplained_gap"
    if positive(quotes[start]["close"]) is None and positive(quotes[end]["close"]) is None:
        return None, "missing_both_prices"
    if positive(quotes[start]["close"]) is None:
        return None, "missing_start_price"
    if positive(quotes[end]["close"]) is None:
        return None, "missing_end_price"
    if len(absent):
        return None, "unexplained_quote_gap"
    value = bounded_return(quotes, start, end)
    return (value, "complete") if value is not None else (None, "invalid_or_missing_daily_return")


def forward_rows(key: dict, signal: Signal, signal_map: dict, quotes: np.ndarray, sessions: tuple[str, ...],
                 events: list, rules: dict) -> dict:
    """Return forward-only fields and enforce current-split use for each horizon."""
    data = {**key, "return_start_date": sessions[signal.execution] if signal.execution is not None else None}
    for horizon in rules["label_horizons_months"]:
        target = signal_map.get(shift_month(signal.month, horizon))
        end = target.execution if target else None
        end_date = sessions[end] if end is not None else None
        value, reason = window_label(quotes, sessions, signal.execution, end, events)
        suffix = f"_{horizon}m"
        data.update({"return_end_date" + suffix: end_date, "forward_return" + suffix: value,
                     "return_available_flag" + suffix: reason == "complete", "return_missing_reason" + suffix: reason})
        for name in ("main", "extended"):
            cross = crosses_boundary(signal.date, end_date, rules[name])
            data["return_cross_" + name + suffix] = cross
            data["return_usable_" + name + suffix] = value is not None and cross is False and sample_split(signal.date, rules[name]) != "warmup"
    return data


def execution_row(key: dict, signal: Signal, quotes: np.ndarray, sessions: tuple[str, ...], names: list,
                  listings: list, st_codes: set[str]) -> dict:
    """Record the later execution observation without making a fill assumption."""
    index = signal.execution
    if index is None:
        return {**key, "execution_date": None, "execution_close": None, "execution_trade_status": None,
                "tradability_status": "right_censored"}
    quote = quotes[index]
    state = str(quote["state"]) if quote["market"] and quote["state"] else None
    close = positive(quote["close"])
    listing, _ = feature_context(sessions[index], state, names, listings, st_codes)
    status = ("known_listing_restriction" if listing in {"terminated", "suspended_listing"} else
              "price_observed_fill_unknown" if close is not None else "unknown_no_execution_price")
    return {**key, "execution_date": sessions[index], "execution_close": close,
            "execution_trade_status": state, "tradability_status": status}
