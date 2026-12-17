"""Calculate one Stage 04-C security-month using existing snapshot pairing rules."""

from dataclasses import asdict
from math import isclose
from collections.abc import Mapping

from analyst_factors.data.panel_clock import shift_month
from analyst_factors.factors.analyst_dispersion import changes, describe, extreme_observation_probe
from analyst_factors.factors.analyst_level import ratio
from .forecast_pairing import History, get_forecasts, pair, target_date
from .revision_engine import SignalInput

IDS = ("AF11","AF12","AF13","AF14")
WIDE = ("stock_code","research_month",*IDS,"universe_eligible","valid_broker_count","matched_broker_count",
        "alternative_broker_count","AF11_reason","AF12_reason","AF13_reason","AF14_reason",
        "forecast_target_date","eps_unit_risk_flag","price_gap_risk","extreme_revision_risk")
LEVEL = ("stock_code","research_month","forecast_target_date","fiscal_offset","valid_broker_count",
         "consensus_eps","raw_standard_deviation","price_scaled_dispersion","relative_dispersion","raw_iqr",
         "price_scaled_iqr","negative_count","zero_count","cv_reason","sd_reason","iqr_reason",
         "eps_unit_risk_flag","forecast_method","window_days","minimum_sd_count","minimum_iqr_count",
         "sd_without_farthest","iqr_without_farthest")
PAIRS = ("stock_code","research_month","forecast_target_date","fiscal_offset","lag_months","lag_month",
         "lag_signal_date","lag_fiscal_offset","current_count","previous_count","matched_broker_count",
         "entrants","exits","expired_exits","confirmed_updates","continued","disputed_source_brokers",
         "current_matched","previous_matched","current_all","previous_all","matched_delta","all_delta",
         "current_composition","historical_composition","price_scaled_change","all_price_scaled",
         "past_price_scaled","missing_reason")


def build_row(stock: str, month: str, signals: Mapping[str,SignalInput], anchors: Mapping[str,str],
              history: History, risks: tuple, rules: dict) -> tuple[dict,list[dict],list[dict]]:
    """Return the main wide row, FY alternatives and the observed pair history."""
    signal = signals[month]
    primary, alternate = rules["primary_fiscal_offset"],rules["alternate_fiscal_offset"]
    current_target = target_date(month,primary,rules["target_month_day"])
    key = {"stock_code":stock,"research_month":month}
    wide = dict.fromkeys(WIDE)
    wide.update(key,universe_eligible=int(signal.eligible),forecast_target_date=current_target,
                eps_unit_risk_flag=1,price_gap_risk=risks[0],extreme_revision_risk=risks[1])
    if not signal.eligible:
        wide.update({f+"_reason":"outside_base_eligible" for f in IDS})
        return wide,[],[]
    levels,pairs = [],[]
    price_valid = ratio(1,signal.price) is not None
    for offset in (primary,alternate):
        target = target_date(month,offset,rules["target_month_day"])
        forecasts = get_forecasts(history,month,target)
        values = [f.eps for f in forecasts.values()]
        d = describe(values,signal.price,rules)
        sd_reason = "valid" if d.sd is not None else "insufficient_brokers" if d.count else "no_current_target_snapshot"
        px_reason = sd_reason if d.sd is None or price_valid else "invalid_signal_price"
        iqr_reason = ("valid" if d.scaled_iqr is not None else "invalid_signal_price" if d.iqr is not None
                      else "insufficient_iqr_brokers" if d.count else "no_current_target_snapshot")
        cv_reason = "valid" if d.relative_sd is not None else sd_reason if d.sd is None else "near_zero_consensus"
        if offset==primary:
            wide.update(AF11=d.sd,AF12=d.scaled_sd,AF14=d.scaled_iqr,AF11_reason=sd_reason,
                        AF12_reason=px_reason,AF14_reason=iqr_reason,valid_broker_count=d.count)
        else:
            wide["alternative_broker_count"]=d.count
        if d.count:
            probe = extreme_observation_probe(values,rules) if offset==primary else (None,None)
            levels.append(dict(zip(LEVEL,(
                stock,month,target,offset,d.count,d.mean,d.sd,d.scaled_sd,d.relative_sd,d.iqr,d.scaled_iqr,
                d.negative_count,d.zero_count,cv_reason,sd_reason,iqr_reason,1,rules["forecast_method"],
                rules["window_days"],rules["minimum_sd_brokers"],rules["minimum_iqr_brokers"],*probe),strict=True)))
        for lag in (rules["primary_lag_months"],rules["alternate_lag_months"]):
            previous_month = shift_month(month,-lag)
            if offset==alternate and lag!=rules["primary_lag_months"]:
                continue
            left = previous_month<rules["snapshot_start"]
            observed = not left and previous_month in signals
            previous = get_forecasts(history,previous_month,target) if observed else {}
            lag_day = anchors.get(previous_month)
            p = pair(forecasts,previous,signal.day,lag_day or "",rules["window_days"])
            delta = changes(p,rules)
            scaled = ratio(delta.matched_delta,signal.price)
            reason = ("left_censored" if left else "no_current_target_snapshot" if not forecasts
                      else "missing_stock_month" if not observed else "no_historical_same_target_snapshot" if not previous
                      else "insufficient_matched_brokers" if delta.matched_delta is None else
                      "invalid_signal_price" if not price_valid else "valid")
            if offset==primary and lag==rules["primary_lag_months"]:
                wide.update(AF13=scaled,AF13_reason=reason,matched_broker_count=len(p.common))
            if not (forecasts or previous):
                continue
            if delta.matched_delta is not None and not isclose(
                    delta.all_delta,delta.matched_delta+delta.current_composition+delta.historical_composition,
                    rel_tol=1e-12,abs_tol=1e-12):
                raise ValueError("分歧构成恒等式未通过")
            pairs.append(dict(zip(PAIRS,(
                stock,month,target,offset,lag,previous_month,lag_day,int(target[:4])-int(previous_month[:4]),
                len(forecasts),len(previous) if observed else None,len(p.common),
                p.entrants if observed else None,p.exits if observed else None,p.expired if observed else None,
                sum(p.updates),p.sources.count("continued"),
                sum(forecasts[k].disputed_tie or previous[k].disputed_tie for k in p.common),
                *asdict(delta).values(),scaled,ratio(delta.all_delta,signal.price),
                ratio(delta.matched_delta,signals[previous_month].price) if observed else None,reason),strict=True)))
    return wide,levels,pairs
