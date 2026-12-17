"""Exact natural-month pairing of Stage 04-A broker snapshots."""

from dataclasses import dataclass
from math import fsum
from collections.abc import Iterable, Mapping

from analyst_factors.data.panel_clock import shift_month
from .forecast_loader import ordinal


@dataclass(frozen=True, slots=True)
class Forecast:
    eps: float
    publication_date: str
    available_date: str
    reports: frozenset[str]
    disputed_tie: bool = False


BrokerSet = Mapping[str, Forecast]
History = Mapping[tuple[str, str], BrokerSet]


def mean(values: Iterable[float]) -> float:
    """Arithmetic mean with stable summation."""
    values = tuple(values)
    return fsum(values) / len(values)


def target_date(month: str, offset: int, year_end: str) -> str:
    return f"{int(month[:4]) + offset:04d}-{year_end}"


def lag_months(month: str, distances: Iterable[int]) -> tuple[str, ...]:
    """Find exact calendar anchors; stock rows never determine the offsets."""
    return tuple(shift_month(month, -lag) for lag in distances)


def common_brokers(*groups: BrokerSet) -> tuple[str, ...]:
    return tuple(sorted(set.intersection(*(set(group) for group in groups))))


def get_forecasts(history: History, month: str, target: str) -> BrokerSet:
    """Select a single real target date, irrespective of that month's FY label."""
    return history.get((month, target), {})


@dataclass(frozen=True, slots=True)
class Pair:
    current: BrokerSet
    past: BrokerSet
    common: tuple[str, ...]
    changes: tuple[float, ...]
    updates: tuple[bool, ...]
    sources: tuple[str, ...]
    entrants: int
    exits: int
    expired: int

    def signs(self, tolerance: float, changes: Iterable[float] | None = None) -> tuple[int, int, int]:
        values = self.changes if changes is None else tuple(changes)
        up = sum(change > tolerance for change in values)
        down = sum(change < -tolerance for change in values)
        return up, down, len(values) - up - down

    def decomposition(self) -> tuple[float, float, float, float] | None:
        """All-broker change, matched change, current and old composition terms."""
        if not self.common:
            return None
        current_all = mean(f.eps for f in self.current.values())
        past_all = mean(f.eps for f in self.past.values())
        current_matched = mean(self.current[k].eps for k in self.common)
        past_matched = mean(self.past[k].eps for k in self.common)
        return current_all-past_all, mean(self.changes), current_all-current_matched, past_matched-past_all


def pair(current: BrokerSet, past: BrokerSet, now: str, lag_day: str, window: int) -> Pair:
    """Track underlying report sources separately from numeric forecast changes."""
    common = common_brokers(current, past)
    changes, updates, sources = [], [], []
    for name in common:
        recent, prior = current[name], past[name]
        changes.append(recent.eps - prior.eps)
        is_new = bool(recent.reports - prior.reports) and lag_day < recent.available_date <= now
        updates.append(is_new)
        if is_new:
            sources.append("new_report")
        elif recent.reports == prior.reports and recent.eps == prior.eps:
            sources.append("continued")
        else:
            sources.append("unconfirmed_change")
    exits = set(past) - current.keys()
    expired = sum(ordinal(now) - ordinal(past[name].publication_date) >= window for name in exits)
    return Pair(current, past, common, tuple(changes), tuple(updates), tuple(sources),
                len(current.keys() - past.keys()), len(exits), expired)
