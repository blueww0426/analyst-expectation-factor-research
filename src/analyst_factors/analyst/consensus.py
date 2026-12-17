"""Select point-in-time report vintages and aggregate one or several units."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from math import fsum
from statistics import median

from .forecast_loader import ordinal

METHODS = ("broker_latest", "report_equal", "analyst_latest")
TIE_METHOD = "broker_exclude_ties"
CONSENSUS_FIELDS = (
    "stock_code", "research_month", "signal_date", "forecast_target_date", "forecast_target_year",
    "relative_fiscal_year", "consensus_method", "window_days", "consensus_eps",
    "valid_report_count", "valid_broker_count", "valid_analyst_count", "contributing_unit_count",
    "first_valid_publication_date", "last_valid_publication_date", "mean_forecast_age", "median_forecast_age",
    "max_forecast_age", "min_forecast_age", "negative_eps_count", "zero_eps_count", "conflict_flag",
    "coverage_quality_flag", "same_day_multi_broker_count", "same_day_conflicting_broker_count",
)
BROKER_FIELDS = ("stock_code", "research_month", "signal_date", "forecast_target_date", "broker_name",
                 "forecast_eps", "publication_date", "availability_date", "report_ids_json",
                 "source_report_count", "same_day_eps_conflict")


@dataclass(frozen=True)
class Report:
    report_id: str
    written: str
    published: str
    available: str
    broker: str | None
    eps: float
    analyst_ids: tuple[str, ...]


@dataclass(frozen=True)
class Contribution:
    eps: float
    published: str
    reports: tuple[Report, ...]
    disagreement: bool


def mean(values: Iterable[float]) -> float:
    numbers = list(values)
    return fsum(value / len(numbers) for value in numbers)


def known_reports(rows: Iterable[Report], signal: str) -> tuple[list[Report], list[Report]]:
    """Collapse authors of independent reports and exclude only conflicts knowable by signal."""
    versions = defaultdict(list)
    for row in rows:
        if row.available <= signal:
            versions[row.report_id].append(row)
    valid, conflicts = [], []
    for group in versions.values():
        candidates = {(r.written, r.published, r.available, r.broker, r.eps) for r in group}
        if len(candidates) != 1:
            conflicts.extend(group)
            continue
        r = group[0]
        analysts = tuple(sorted({author for item in group for author in item.analyst_ids}))
        valid.append(Report(r.report_id, r.written, r.published, r.available, r.broker, r.eps, analysts))
    return valid, conflicts


def contributor(group: Iterable[Report]) -> Contribution:
    """Average the independent reports sharing the latest publication day."""
    last = max(r.published for r in group)
    tied = tuple(sorted((r for r in group if r.published == last), key=lambda r: r.report_id))
    return Contribution(mean(r.eps for r in tied), last, tied, len({r.eps for r in tied}) > 1)


def snapshots(rows: list[Report], signal: str, windows: Iterable[int], main_window: int) -> dict:
    """Return candidate counts and actual unit contributions by one shared age rule."""
    valid, conflicts = known_reports(rows, signal)
    now = ordinal(signal)
    result = {}
    for window in windows:
        candidates = [r for r in valid if 0 <= now - ordinal(r.published) < window]
        candidate_brokers, candidate_analysts = defaultdict(list), defaultdict(list)
        for r in candidates:
            if r.broker:
                candidate_brokers[r.broker].append(r)
            for author in r.analyst_ids:
                candidate_analysts[author].append(r)
        brokers = {key: contributor(v) for key, v in sorted(candidate_brokers.items())}
        analysts = {key: contributor(v) for key, v in sorted(candidate_analysts.items())}
        methods = {
            "broker_latest": list(brokers.values()),
            "report_equal": [Contribution(r.eps, r.published, (r,), False)
                             for r in sorted(candidates, key=lambda r: r.report_id)],
            "analyst_latest": list(analysts.values()),
        }
        if window == main_window:
            methods[TIE_METHOD] = [value for value in brokers.values() if not value.disagreement]
        conflicting = any(0 <= now - ordinal(r.published) < window for r in conflicts)
        result[window] = (candidates, brokers, analysts, methods, conflicting)
    return result


def summarize(stock: str, month: str, signal: str, target: str, offset: int,
              window: int, data: tuple) -> Iterable[tuple]:
    """Counts of candidates differ from counts of units entering a method's average."""
    candidates, brokers, analysts, methods, conflict = data
    ties = sum(len(b.reports) > 1 for b in brokers.values())
    disagreements = sum(b.disagreement for b in brokers.values())
    now = ordinal(signal)
    for method, units in methods.items():
        if not units:
            continue
        dates = [unit.published for unit in units]
        ages = [now - ordinal(day) for day in dates]
        quality = "single_unit" if len(units) == 1 else "multiple_units"
        if conflict:
            quality += "|report_conflict_excluded"
        if disagreements:
            quality += "|broker_same_day_eps_disagreement"
        eps = [unit.eps for unit in units]
        yield (stock, month, signal, target, int(target[:4]), f"FY{offset}", method, window, mean(eps),
               len(candidates), len(brokers), len(analysts), len(units), min(dates), max(dates),
               mean(ages), median(ages), max(ages), min(ages), sum(v < 0 for v in eps), sum(v == 0 for v in eps),
               int(conflict), quality, ties, disagreements)
