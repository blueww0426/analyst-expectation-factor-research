"""Cross-broker forecasting dispersion using point-in-time EPS snapshots."""

from collections.abc import Iterable
from dataclasses import dataclass
from math import fsum, isfinite, sqrt

import numpy as np

from analyst_factors.analyst.forecast_pairing import Pair
from .analyst_level import ratio


def finite_eps(values: Iterable[float | None]) -> tuple[float, ...]:
    """Keep finite signed forecasts, including genuine zero."""
    return tuple(value for value in values if value is not None and isfinite(value))


def sample_sd(values: Iterable[float | None], *, minimum: int = 2, ddof: int = 1) -> float | None:
    """Calculate a centered sample standard deviation without filling missing EPS."""
    valid = finite_eps(values)
    if len(valid) < max(minimum,ddof+1):
        return None
    anchor = min(valid)
    shifted = tuple(x - anchor for x in valid)
    average = fsum(shifted)/len(valid)
    return sqrt(fsum((x-average)**2 for x in shifted)/(len(valid)-ddof))


def forecast_iqr(values: Iterable[float | None], *, minimum: int, method: str,
                 probabilities: tuple[float,float]) -> float | None:
    """Subtract the lower empirical quantile from the upper one."""
    valid = finite_eps(values)
    if len(valid)<minimum:
        return None
    low, high = np.quantile(valid,probabilities,method=method)
    return float(high-low)


@dataclass(frozen=True, slots=True)
class Dispersion:
    count: int
    mean: float | None
    sd: float | None
    scaled_sd: float | None
    relative_sd: float | None
    iqr: float | None
    scaled_iqr: float | None
    negative_count: int
    zero_count: int


def describe(values: Iterable[float | None], price: float | None, rules: dict) -> Dispersion:
    """Return raw, price-scaled and safeguarded relative dispersion for one forecast set."""
    valid = finite_eps(values)
    center = fsum(valid)/len(valid) if valid else None
    sd = sample_sd(valid,minimum=rules["minimum_sd_brokers"],ddof=rules["standard_deviation_ddof"])
    iqr = forecast_iqr(valid,minimum=rules["minimum_iqr_brokers"],method=rules["iqr_method"],
                       probabilities=tuple(rules["iqr_probabilities"]))
    relative = ratio(sd,abs(center)) if center is not None and abs(center)>rules["relative_eps_floor"] else None
    return Dispersion(len(valid),center,sd,ratio(sd,price),relative,iqr,ratio(iqr,price),
                      sum(x<0 for x in valid),sum(x==0 for x in valid))


@dataclass(frozen=True, slots=True)
class DispersionChange:
    current_matched: float | None
    previous_matched: float | None
    current_all: float | None
    previous_all: float | None
    matched_delta: float | None
    all_delta: float | None
    current_composition: float | None
    historical_composition: float | None


def changes(paired: Pair, rules: dict) -> DispersionChange:
    """Use exactly the same common brokers on both dates and expose composition terms."""
    ddof = rules["standard_deviation_ddof"]
    minimum = rules["minimum_matched_brokers"]
    current = sample_sd((paired.current[k].eps for k in paired.common),minimum=minimum,ddof=ddof)
    previous = sample_sd((paired.past[k].eps for k in paired.common),minimum=minimum,ddof=ddof)
    all_current = sample_sd((x.eps for x in paired.current.values()),minimum=rules["minimum_sd_brokers"],ddof=ddof)
    all_previous = sample_sd((x.eps for x in paired.past.values()),minimum=rules["minimum_sd_brokers"],ddof=ddof)
    matched = current-previous if current is not None and previous is not None else None
    total = all_current-all_previous if all_current is not None and all_previous is not None else None
    current_mix = all_current-current if matched is not None else None
    previous_mix = previous-all_previous if matched is not None else None
    return DispersionChange(current,previous,all_current,all_previous,matched,total,current_mix,previous_mix)


def extreme_observation_probe(values: Iterable[float], rules: dict) -> tuple[float | None,float | None]:
    """For diagnosis, remove one farthest EPS from the median and recompute both dispersions."""
    order = sorted(values)
    if len(order)<rules["outlier_diagnostic_minimum_brokers"]:
        return None,None
    center = float(np.median(order))
    outlier = max(range(len(order)),key=lambda i:(abs(order[i]-center),order[i]))
    retained = order[:outlier]+order[outlier+1:]
    return (sample_sd(retained,ddof=rules["standard_deviation_ddof"]),
            forecast_iqr(retained,minimum=rules["minimum_iqr_brokers"],method=rules["iqr_method"],
                         probabilities=tuple(rules["iqr_probabilities"])))
