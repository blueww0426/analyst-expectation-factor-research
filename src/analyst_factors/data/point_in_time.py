"""Backward matching with separate effective and knowable dates."""

from collections.abc import Hashable, Iterable
from dataclasses import dataclass

from .calendar import TradingCalendar
from .file_scanner import valid_date


@dataclass(frozen=True)
class DatedObservation:
    effective: str
    value: Hashable
    available: str | None = None


@dataclass(frozen=True)
class AsOfMatch:
    status: str
    value: Hashable | None = None
    effective: str | None = None


def backward_match(events: Iterable[DatedObservation], cutoff: str, *, require_availability: bool = True) -> AsOfMatch:
    """Match the newest effective observable group, preserving conflicts and unknown dates."""
    eligible = [event for event in events if event.effective <= cutoff and (
        not require_availability or event.available is not None and event.available <= cutoff)]
    if not eligible:
        return AsOfMatch("unknown")
    latest = max(event.effective for event in eligible)
    values = {event.value for event in eligible if event.effective == latest}
    if len(values) != 1:
        return AsOfMatch("conflict", effective=latest)
    return AsOfMatch("matched", next(iter(values)), latest)


def forecast_availability(calendar: TradingCalendar, written: str, published: str) -> str | None:
    """Candidate: first observed session strictly after a coherent publication date."""
    written, published = valid_date(written), valid_date(published)
    if not written or not published or published < written:
        return None
    return calendar.next(published)
