"""Registered sample segments and non-overlapping monthly execution clocks."""

from dataclasses import dataclass

from .calendar import TradingCalendar


@dataclass(frozen=True)
class Signal:
    month: str
    date: str
    index: int
    execution: int | None


def monthly_signals(calendar: TradingCalendar) -> dict[str, Signal]:
    """Create completed-month anchors with the strictly next reference session."""
    positions = {day: i for i, day in enumerate(calendar.sessions)}
    return {row["period"]: Signal(row["period"], row["last"], positions[row["last"]], positions.get(calendar.next(row["last"])))
            for row in calendar.periods() if not row["right_edge"]}


def shift_month(month: str, delta: int) -> str:
    year, number = map(int, month.split("-"))
    end_year, end_month = divmod(year * 12 + number - 1 + delta, 12)
    return f"{end_year:04d}-{end_month + 1:02d}"


def sample_split(day: str, definitions: dict) -> str:
    """Fixed year partitions; observations before training are warmup."""
    year = int(day[:4])
    return next((name for name, (start, end) in definitions.items() if start <= year <= end), "warmup")


def crosses_boundary(signal_date: str, end_date: str | None, definitions: dict) -> bool | None:
    """Identify labels using a later partition. An unknown endpoint is not a clean window."""
    return sample_split(signal_date, definitions) != sample_split(end_date, definitions) if end_date else None
