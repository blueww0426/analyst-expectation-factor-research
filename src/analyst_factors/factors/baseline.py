"""Six registered price/volume controls, evaluated only up to a signal cutoff."""

from math import log

import numpy as np

from analyst_factors.data.formal_panel import bounded_return, positive


CONTROL_IDS = ("BF01", "BF03", "BF06", "BF08", "BF11", "BF12")


def log_cap(value: float, scale_to_cny: int) -> float | None:
    """Natural logarithm of market capitalization in CNY, requiring a positive value."""
    cap = positive(value)
    return log(cap * scale_to_cny) if cap is not None else None


def sample_volatility(values: np.ndarray, minimum: int, ddof: int, annualized: bool = False) -> float | None:
    """Sample standard deviation across valid returns in a fixed market-session window."""
    valid = values[np.isfinite(values) & (values >= -1)]
    if len(valid) < minimum or len(valid) <= ddof:
        return None
    return float(valid.std(ddof=ddof) * (np.sqrt(252) if annualized else 1))


def amihud(returns: np.ndarray, amounts: np.ndarray, minimum: int, scale_cny: int) -> float | None:
    """Average absolute return per chosen CNY amount on paired, positive-turnover days."""
    valid = np.isfinite(returns) & (returns >= -1) & np.isfinite(amounts) & (amounts > 0)
    if int(np.count_nonzero(valid)) < minimum:
        return None
    value = np.mean(np.abs(returns[valid]) / amounts[valid]) * scale_cny
    return float(value) if np.isfinite(value) else None


def market_beta(stock: np.ndarray, market: np.ndarray, minimum: int, variance_floor: float) -> float | None:
    """With-intercept market slope on same-day pairs, skipping unavailable observations."""
    valid = np.isfinite(stock) & (stock >= -1) & np.isfinite(market) & (market >= -1)
    if int(np.count_nonzero(valid)) < max(2, minimum):
        return None
    xi, xm = stock[valid], market[valid]
    xm_centered = xm - xm.mean()
    denominator = float(xm_centered @ xm_centered)
    if denominator <= variance_floor * (len(xm) - 1):
        return None
    return float((xi - xi.mean()) @ xm_centered / denominator)


def controls_at_signal(quotes: np.ndarray, market_returns: np.ndarray, signal_index: int,
                       previous_month: int | None, momentum_start: int | None,
                       momentum_end: int | None, controls: dict) -> dict[str, float | None]:
    """Calculate controls from prefix history, excluding any execution or future session."""
    if not 0 <= signal_index < len(quotes):
        raise ValueError("量价信号截点超出投影范围")
    past = quotes[:signal_index + 1]
    reference = market_returns[:signal_index + 1]
    reversal = bounded_return(past, previous_month, signal_index) if previous_month is not None else None
    momentum = None
    if momentum_start is not None and momentum_end is not None and momentum_end < signal_index:
        momentum = bounded_return(past, momentum_start, momentum_end)
    vol, liquid, risk = (controls[key] for key in ("BF08", "BF11", "BF12"))
    vol_window = past[-vol["market_sessions"]:]
    liquidity_window = past[-liquid["market_sessions"]:]
    beta_window = past[-risk["market_sessions"]:]
    return {
        "BF01": log_cap(past[-1]["cap"], controls["BF01"]["cap_scale_to_cny"]),
        "BF03": reversal * controls["BF03"]["direction"] if reversal is not None else None,
        "BF06": momentum,
        "BF08": sample_volatility(vol_window["total"], vol["minimum_pairs"], vol["ddof"], vol["annualized"])
        if len(vol_window) == vol["market_sessions"] else None,
        "BF11": amihud(liquidity_window["total"], liquidity_window["amount"], liquid["minimum_pairs"], liquid["scale_cny"])
        if len(liquidity_window) == liquid["market_sessions"] else None,
        "BF12": market_beta(beta_window["price"], reference[-risk["market_sessions"]:], risk["minimum_pairs"], risk["variance_floor"])
        if len(beta_window) == risk["market_sessions"] else None,
    }
