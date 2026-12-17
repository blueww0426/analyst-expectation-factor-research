"""Candidate observed trading calendar, without inferring unobserved sessions."""

from bisect import bisect_left, bisect_right
from collections.abc import Iterable
from datetime import date
from itertools import groupby


class TradingCalendar:
    """Sorted, unique observed sessions with strict previous/next searches."""

    def __init__(self, sessions: Iterable[str]):
        self.sessions = tuple(sorted(set(sessions)))
        if not self.sessions or any(date.fromisoformat(day).isoformat() != day for day in self.sessions):
            raise ValueError("日历必须包含规范 ISO 格式的交易日")

    def previous(self, day: str) -> str | None:
        """Latest observed session strictly before day, otherwise None."""
        position = bisect_left(self.sessions, day)
        return self.sessions[position - 1] if position else None

    def next(self, day: str) -> str | None:
        """First observed session strictly after day, otherwise None."""
        position = bisect_right(self.sessions, day)
        return self.sessions[position] if position < len(self.sessions) else None

    def periods(self, monthly: bool = True) -> list[dict]:
        """Return first/last observed days, counts, and right-edge censoring by period."""
        width = 7 if monthly else 4
        final_period = self.sessions[-1][:width]
        rows = []
        for period, values in groupby(self.sessions, key=lambda day: day[:width]):
            days = tuple(values)
            rows.append({"period": period, "first": days[0], "last": days[-1], "sessions": len(days),
                         "right_edge": period == final_period})
        return rows

    def label_endpoints(self, month: str, horizons: Iterable[int]) -> dict[int, str | None]:
        """Identify exact future month-ends, omitting the last observed calendar month."""
        if len(month) != 7 or date.fromisoformat(month + "-01").isoformat()[:7] != month:
            raise ValueError("月份须为 YYYY-MM")
        months = {row["period"]: row["last"] for row in self.periods() if not row["right_edge"]}
        year, number = map(int, month.split("-"))
        position = 12 * year + number - 1
        result = {}
        for horizon in horizons:
            if not isinstance(horizon, int) or horizon <= 0:
                raise ValueError("未来期限必须为正整数月")
            end_year, end_month = divmod(position + horizon, 12)
            result[horizon] = months.get(f"{end_year:04d}-{end_month + 1:02d}")
        return result
