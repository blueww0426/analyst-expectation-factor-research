"""One securities-month computation, with diagnostics separate from factor values."""

from dataclasses import dataclass
from collections.abc import Mapping

from analyst_factors.data.panel_clock import shift_month
from analyst_factors.factors.analyst_level import forward_yield, growth, price_basis_risk, ratio
from analyst_factors.factors.analyst_revision import acceleration, direction, magnitude
from .forecast_pairing import History, get_forecasts, lag_months, mean, pair, target_date

FACTOR_IDS = ("AF02","AF03","AF04","AF05","AF06","AF07","AF08","AF09","AF10")
PAIR_FIELDS = (
    "stock_code", "research_month", "forecast_target_date", "fiscal_offset", "lag_months",
    "lag_month", "lag_signal_date", "lag_fiscal_offset", "current_count", "previous_count",
    "common_count", "entrants", "exits", "expired_exits", "confirmed_updates", "continued",
    "unconfirmed_source_changes", "updated_up", "updated_down", "updated_unchanged", "up",
    "down", "unchanged", "disputed_tie_brokers", "matched_delta_eps", "factor", "all_price_scaled",
    "historical_price_scaled", "percentage_revision", "updated_only_price_scaled", "up_updated",
    "down_updated", "net_updated", "all_delta_eps", "current_composition", "historical_composition", "reason",
)
ALT_FIELDS = (
    "stock_code", "research_month", "AF02_FY0", "AF03_FY2_minus_FY1", "AF03_all_brokers",
    "AF03_positive_base_pct", "AF04_FY0", "AF05_FY0", "AF06_FY0", "AF07_FY0", "AF08_FY0",
    "AF09_FY0", "AF10_FY0", "FY0_common_1m", "FY0_common_3m", "FY0_common_6m", "FY0_common_three",
)
WIDE_FIELDS = (
    "stock_code", "research_month", "target_date_FY1", "target_date_FY0", *FACTOR_IDS,
    "universe_eligible", "fy1_brokers", "fy0_brokers", "growth_common", "common_1m", "common_3m",
    "common_6m", "common_three", "acc_current_count", "acc_previous_count", "acc_earlier_count",
    "AF02_reason", "AF03_reason", "AF04_reason", "AF05_reason", "AF06_reason", "AF10_reason",
    "fy1_consensus_eps", "fy0_consensus_eps", "growth_base_eps", "price_gap_risk",
    "extreme_revision_risk", "eps_basis_unverified",
)


@dataclass(frozen=True, slots=True)
class SignalInput:
    day: str
    price: float | None
    total_return: float | None
    eligible: bool


def available_reason(count: int, minimum: int, price: float | None) -> str:
    if count < minimum:
        return "insufficient_common_or_effective_brokers"
    return "valid" if ratio(1, price) is not None else "invalid_signal_price"


def build_row(stock: str, month: str, signals: Mapping[str, SignalInput], anchors: Mapping[str, str],
              history: History, rules: dict) -> tuple[dict, dict | None, list[dict]]:
    """Evaluate only signal and exact historic inputs, returning wide, alternatives and pair detail."""
    current = signals[month]
    cutoff = rules["snapshot_start"]
    window, minimum = rules["window_days"], rules["primary_minimum_brokers"]
    epsilon, tolerance = rules["positive_eps_denominator_exclusive"], rules["unchanged_eps_tolerance"]
    fy1, fy0 = rules["primary_fiscal_offset"], rules["alternate_fiscal_offset"]
    year_end = rules["target_month_day"]
    offsets = {fy0,fy1,*rules["growth_offsets"],*rules["alternate_growth_offsets"]}
    targets = {offset: target_date(month, offset, year_end) for offset in offsets}
    key = {"stock_code": stock, "research_month": month}
    wide = {name: None for name in WIDE_FIELDS}
    wide.update(key, target_date_FY1=targets[fy1], target_date_FY0=targets[fy0],
                universe_eligible=int(current.eligible), eps_basis_unverified=1)
    primary_magnitude = ("AF04","AF05","AF06")
    reasons = [f"{x}_reason" for x in ("AF02","AF03",*primary_magnitude,"AF10")]
    if not current.eligible:
        wide.update(dict.fromkeys(reasons, "outside_base_eligible"))
        return wide, None, []
    groups = {offset: get_forecasts(history,month,target) for offset,target in targets.items()}
    growth_main = growth(*(groups[n] for n in rules["growth_offsets"]),current.price,minimum,epsilon)
    growth_alternate = growth(*(groups[n] for n in rules["alternate_growth_offsets"]),current.price,minimum,epsilon)
    fy1_count, fy0_count = len(groups[fy1]), len(groups[fy0])
    previous_signal = signals.get(shift_month(month,-1))
    risk = price_basis_risk(current.price, previous_signal.price if previous_signal else None, current.total_return,
                            rules["historical_raw_vs_total_return_gap_absolute"])
    wide.update(AF02=forward_yield(groups[fy1],current.price,minimum), AF03=growth_main["price_scaled"],
                fy1_brokers=fy1_count, fy0_brokers=fy0_count, growth_common=growth_main["common"],
                fy1_consensus_eps=mean(r.eps for r in groups[fy1].values()) if fy1_count else None,
                fy0_consensus_eps=mean(r.eps for r in groups[fy0].values()) if fy0_count else None,
                growth_base_eps=growth_main["base_eps"], price_gap_risk=risk,
                AF02_reason="no_current_target_snapshot" if not fy1_count else available_reason(fy1_count,minimum,current.price),
                AF03_reason="missing_current_fiscal_target" if not all(groups[n] for n in rules["growth_offsets"])
                else available_reason(growth_main["common"],minimum,current.price))
    alt = {**key,"AF02_FY0":forward_yield(groups[fy0],current.price,minimum),
           "AF03_FY2_minus_FY1":growth_alternate["price_scaled"],"AF03_all_brokers":growth_main["unmatched"],
           "AF03_positive_base_pct":growth_main["percentage"]}
    diagnostics = []
    for offset in (fy1,fy0):
        target, latest = targets[offset], groups[offset]
        for field, lag in zip(primary_magnitude,rules["revision_months"],strict=True):
            old_month = shift_month(month,-lag)
            old_signal = signals.get(old_month)
            old_day = anchors.get(old_month)
            past = get_forecasts(history,old_month,target) if old_month >= cutoff and old_signal else {}
            comparison_observed = old_month >= cutoff and old_signal is not None
            p = pair(latest,past,current.day,old_day or "",window)
            count = len(p.common)
            if old_month < cutoff:
                reason = "left_censored"
            elif not latest:
                reason = "no_current_target_snapshot"
            elif not old_signal:
                reason = "missing_stock_month"
            elif not past:
                reason = "no_historical_same_target_snapshot"
            else:
                reason = available_reason(count,minimum,current.price)
            calculated = magnitude(p,current.price,old_signal.price if old_signal else None,minimum,epsilon)
            if offset == fy1:
                wide.update({field:calculated["value"], f"common_{lag}m":count, f"{field}_reason":reason})
            else:
                alt.update({f"{field}_FY0":calculated["value"],f"FY0_common_{lag}m":count})
            if lag == rules["direction_months"]:
                for identifier,value in zip(("AF07","AF08","AF09"),direction(p,tolerance,minimum),strict=True):
                    if offset == fy1:
                        wide[identifier] = value
                    else:
                        alt[f"{identifier}_FY0"] = value
            if not (latest or past):
                continue
            decomposition = p.decomposition()
            total, delta, comp_c, comp_h = decomposition if decomposition else (None,)*4
            if total is not None and abs(total-(delta+comp_c+comp_h)) > 1e-10:
                raise ValueError("EPS 构成恒等式未通过")
            up, down, unchanged = p.signs(tolerance)
            updated = tuple(d for d,flag in zip(p.changes,p.updates) if flag)
            upd_up,upd_down,upd_flat = p.signs(tolerance,updated)
            alt_direction = direction(p,tolerance,minimum,updated_only=True)
            diagnostics.append(dict(zip(PAIR_FIELDS,(
                stock,month,target,offset,lag,old_month,old_day,int(target[:4])-int(old_month[:4]),
                len(latest),len(past) if comparison_observed else None,count,
                p.entrants if comparison_observed else None,p.exits if comparison_observed else None,
                p.expired if comparison_observed else None,len(updated),p.sources.count("continued"),
                p.sources.count("unconfirmed_change"),upd_up,upd_down,upd_flat,up,down,unchanged,
                sum(latest[k].disputed_tie or past[k].disputed_tie for k in p.common),
                delta,calculated["value"],calculated["all"],calculated["past_price"],
                calculated["percentage"],calculated["new_only"],*alt_direction,total,comp_c,comp_h,reason),strict=True)))
        months = lag_months(month,rules["acceleration_months"])
        last, earlier = (get_forecasts(history,k,target) if k >= cutoff and k in signals else {} for k in months)
        count, _, value = acceleration(latest,last,earlier,current.price,minimum)
        if offset == fy1:
            reason = ("left_censored" if min(months)<cutoff else "no_current_target_snapshot" if not latest
                      else "missing_stock_month" if any(p not in signals for p in months)
                      else "no_historical_same_target_snapshot" if not last or not earlier
                      else available_reason(count,minimum,current.price))
            wide.update(AF10=value,common_three=count,acc_current_count=len(latest),
                        acc_previous_count=len(last),acc_earlier_count=len(earlier),AF10_reason=reason)
        else:
            alt.update(AF10_FY0=value,FY0_common_three=count)
    values = [wide[name] for name in primary_magnitude if wide[name] is not None]
    wide["extreme_revision_risk"] = (max(map(abs,values)) >= rules["extreme_price_scaled_revision_absolute"]
                                     if values else None)
    return wide, alt if any(groups.values()) else None, diagnostics
