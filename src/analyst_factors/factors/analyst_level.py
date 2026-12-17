"""AF02 and AF03 using signal-date nominal closes and published EPS snapshots."""

from math import isfinite

from analyst_factors.analyst.forecast_pairing import BrokerSet, common_brokers, mean


def ratio(numerator: float | None, price: float | None) -> float | None:
    """Divide by a finite positive denominator; preserve signed or zero numerators."""
    if numerator is None or price is None or not (isfinite(numerator) and isfinite(price) and price > 0):
        return None
    result = numerator / price
    return result if isfinite(result) else None


def forward_yield(group: BrokerSet, price: float | None, minimum: int) -> float | None:
    """Average the currently valid broker EPS before dividing by signal close."""
    return ratio(mean(r.eps for r in group.values()), price) if len(group) >= minimum else None


def growth(early: BrokerSet, late: BrokerSet, price: float | None, minimum: int, epsilon: float) -> dict:
    """Match broker names across fiscal targets at one signal, then compare EPS."""
    common = common_brokers(early, late)
    result = {"common": len(common), "price_scaled": None, "unmatched": None, "percentage": None,
              "delta_eps": None, "base_eps": None}
    if len(early) >= minimum and len(late) >= minimum:
        result["unmatched"] = ratio(mean(r.eps for r in late.values()) - mean(r.eps for r in early.values()), price)
    if len(common) < minimum:
        return result
    delta = mean(late[name].eps-early[name].eps for name in common)
    base = mean(early[name].eps for name in common)
    result.update(price_scaled=ratio(delta, price), delta_eps=delta, base_eps=base,
                  percentage=ratio(delta, base) if base > epsilon else None)
    return result


def price_basis_risk(price: float | None, previous: float | None, total_return: float | None,
                     threshold: float) -> bool | None:
    """Flag large historical gaps between nominal price change and total-return series."""
    if price is None or price <= 0 or total_return is None or not isfinite(total_return):
        return None
    raw_ratio = ratio(price, previous)
    return abs(raw_ratio-1-total_return) >= threshold if raw_ratio is not None else None
