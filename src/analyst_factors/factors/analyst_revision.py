"""AF04–AF10 and sensitivity definitions from exact-date matched broker sets."""

from analyst_factors.analyst.forecast_pairing import BrokerSet, Pair, common_brokers, mean
from .analyst_level import ratio


def magnitude(observation: Pair, price: float | None, past_price: float | None, minimum: int,
              epsilon: float) -> dict:
    """Calculate matched revisions and alternatives without inferring new reports from EPS."""
    p = observation
    total_change = (mean(r.eps for r in p.current.values())-mean(r.eps for r in p.past.values())
                    if min(len(p.current), len(p.past)) >= minimum else None)
    updated = tuple(value for value, new in zip(p.changes, p.updates) if new)
    values = {"delta_eps": None, "value": None, "all": ratio(total_change, price),
              "past_price": None, "percentage": None,
              "new_only": ratio(mean(updated), price) if len(updated) >= minimum else None}
    if len(p.common) >= minimum:
        delta = mean(p.changes)
        base = mean(p.past[k].eps for k in p.common)
        values.update(delta_eps=delta, value=ratio(delta, price), past_price=ratio(delta, past_price),
                      percentage=ratio(delta, base) if base > epsilon else None)
    return values


def direction(observation: Pair, tolerance: float, minimum: int, *, updated_only: bool = False) -> tuple:
    """Up, down and net shares on all common brokers or the confirmed-updates subset."""
    changes = tuple(d for d, new in zip(observation.changes, observation.updates) if new or not updated_only)
    if len(changes) < minimum:
        return None, None, None
    up, down, _ = observation.signs(tolerance, changes)
    return up/len(changes), down/len(changes), (up-down)/len(changes)


def acceleration(current: BrokerSet, last: BrokerSet, earlier: BrokerSet, price: float | None,
                 minimum: int) -> tuple[int, float | None, float | None]:
    """Compute a second difference on one joint broker set shared by all three dates."""
    names = common_brokers(current, last, earlier)
    delta = (mean(current[k].eps-2*last[k].eps+earlier[k].eps for k in names)
             if len(names) >= minimum else None)
    return len(names), delta, ratio(delta, price)
