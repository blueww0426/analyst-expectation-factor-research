"""Return arithmetic independent of eligibility and production window rules."""

from collections.abc import Iterable
import numpy as np


def compound_return(daily_returns: Iterable[float | None]) -> float | None:
    """Compound decimal simple returns. Empty or incomplete coverage yields None."""
    values = np.asarray(daily_returns, dtype=np.float64) if isinstance(daily_returns, np.ndarray) else np.fromiter(daily_returns, dtype=np.float64)
    if not values.size or not np.isfinite(values).all():
        return None
    if np.any(values < -1):
        raise ValueError("简单收益率不能小于 -100%")
    with np.errstate(over="ignore", invalid="ignore"):
        cumulative = np.prod(1.0 + values) - 1.0
    return float(cumulative) if np.isfinite(cumulative) else None
