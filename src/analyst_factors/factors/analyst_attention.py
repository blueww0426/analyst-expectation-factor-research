"""Point-in-time coverage and research-report activity from AF_Forecast."""

from bisect import bisect_left,bisect_right
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from math import log1p

from analyst_factors.data.audit import SECURITY_CODE
from analyst_factors.analyst.consensus import Report, known_reports
from analyst_factors.analyst.forecast_loader import ordinal
from analyst_factors.analyst.forecast_pairing import target_date


@dataclass(frozen=True, slots=True)
class ForecastLine:
    target: str
    report: Report
    eps_status: str


@dataclass(frozen=True, slots=True)
class Activity:
    report_id: str
    published: int
    broker: str | None
    analysts: frozenset[str]
    activity_analysts: frozenset[str]
    broker_targets: frozenset[str]
    valid_targets: frozenset[str]
    blank_only: bool


@dataclass(frozen=True, slots=True)
class WindowState:
    reason: str
    exposure_days: int
    left: bool
    right: bool

    @property
    def complete(self) -> bool:
        return self.reason=="complete"


def window_state(stock: str, day: str, listing_date: str | None, days: int, rules: dict) -> WindowState:
    """Check frozen source dates and signal-known calendar exposure independently of forecasts."""
    end=ordinal(day)
    start=end-days+1
    first=ordinal(rules["first_observed_publication"])
    last=ordinal(rules["last_observed_publication"])
    left,right=start<first,end>last
    identified=bool(SECURITY_CODE.fullmatch(stock)) and bool(listing_date) and listing_date<=day
    exposure=(max(0,end-max(start,ordinal(listing_date))+1) if identified else 0)
    reason=("unknown_security_identity" if not identified else "right_censored_window" if right else
            "left_censored_window" if left else "incomplete_observation_window" if exposure<days else "complete")
    return WindowState(reason,exposure,left,right)


def targets_for(month: str, rules: dict) -> tuple[str,...]:
    """Return the requested FY0/FY1/FY2 actual target dates in relative order."""
    return tuple(target_date(month,offset,rules["target_month_day"]) for offset in rules["fiscal_offsets"])


class ActivityHistory:
    """Per-security publication index for observed report identities and as-of selection."""

    def __init__(self, lines: Iterable[ForecastLine]):
        self.lines=sorted(lines,key=lambda x: x.report.published)
        self.days=[ordinal(x.report.published) for x in self.lines]
        self.by_report=defaultdict(list)
        for line in self.lines:
            self.by_report[line.report.report_id].append(line)

    def asof(self, day: str, targets: tuple[str,...], max_days: int) -> tuple[list[Activity],int,int,int]:
        """Resolve report-target identities as of the signal, then collapse fiscal targets."""
        end=ordinal(day)
        lower=end-max_days+1
        left,right=bisect_left(self.days,lower),bisect_right(self.days,end)
        scope=set(targets)
        recent=[item for item in self.lines[left:right] if item.target in scope and item.report.available<=day]
        bad_id=sum(not item.report.report_id for item in recent)
        ids=sorted({item.report.report_id for item in recent if item.report.report_id})
        activities=[]
        broker_missing=0
        conflicts=0
        for rid in ids:
            by_target=defaultdict(list)
            for line in self.by_report[rid]:
                if line.report.available<=day:
                    by_target[line.target].append(line)
            metadata={(item.report.written,item.report.published) for variants in by_target.values() for item in variants}
            brokers={item.report.broker for variants in by_target.values() for item in variants if item.report.broker}
            if len(metadata)!=1 or len(brokers)>1:
                conflicts+=1
                continue
            broker=next(iter(brokers),None)
            valid_targets=set()
            authors=set()
            valid_authors=set()
            broker_targets=set()
            visible_statuses=[]
            for target,variants in by_target.items():
                visible_statuses.extend(v.eps_status for v in variants)
                if target not in scope:
                    continue
                valid,clashes=known_reports((v.report for v in variants if v.eps_status in {"valid","blank"}),day)
                if clashes:
                    conflicts+=1
                for record in valid:
                    if record.eps is not None:
                        valid_targets.add(target)
                        valid_authors.update(record.analyst_ids)
                        if record.broker is not None:
                            broker_targets.add(target)
                    authors.update(record.analyst_ids)
            blank_only=bool(visible_statuses) and all(x=="blank" for x in visible_statuses)
            if not valid_targets and not blank_only:
                continue
            broker_missing+=broker is None
            _,publication=next(iter(metadata))
            activities.append(Activity(rid,ordinal(publication),broker,frozenset(valid_authors),
                                       frozenset(authors),frozenset(broker_targets),frozenset(valid_targets),blank_only))
        return activities,bad_id,conflicts,broker_missing


@dataclass(frozen=True, slots=True)
class Counts:
    brokers: frozenset[str]
    broker_target_dates: dict[str,dict[str,int]]
    by_target_brokers: tuple[int,...]
    by_target_reports: tuple[int,...]
    reports: int
    blank_only_reports: int
    activity_brokers: int
    analysts: int
    activity_analysts: int


def count_window(activity: Iterable[Activity], day: str, targets: tuple[str,...], start_age: int, end_age: int) -> Counts:
    """Count security-level report IDs and institutions within one half-open age interval."""
    now=ordinal(day)
    reports,blanks=set(),set()
    brokers=defaultdict(dict)
    by_target=defaultdict(set)
    analysts=set()
    activity_brokers,activity_analysts=set(),set()
    for report in activity:
        age=now-report.published
        if not (start_age<=age<end_age):
            continue
        if report.blank_only:
            blanks.add(report.report_id)
        if report.broker:
            activity_brokers.add(report.broker)
        activity_analysts.update(report.activity_analysts)
        if not report.valid_targets:
            continue
        reports.add(report.report_id)
        analysts.update(report.analysts)
        for target in report.valid_targets:
            by_target[target].add(report.report_id)
            if target in report.broker_targets:
                dates=brokers[report.broker]
                dates[target]=max(dates.get(target,0),report.published)
    return Counts(frozenset(brokers),dict(brokers),
                  tuple(sum(t in dates for dates in brokers.values()) for t in targets),
                  tuple(len(by_target[t]) for t in targets),len(reports),len(blanks),
                  len(activity_brokers),len(analysts),len(activity_analysts))


def log_count(value: int | None) -> float | None:
    """Keep a database-observed zero and leave unavailable counts unset."""
    return log1p(value) if value is not None else None


def attention_change(recent: int | None, prior: int | None, recent_days: int, prior_days: int) -> float | None:
    """Compare two non-overlapping equal-length intensity equivalents."""
    return log1p(recent)-log1p(prior*recent_days/prior_days) if recent is not None and prior is not None else None


def coverage_change(current: Counts, previous: Counts, current_targets: tuple[str,...],
                    previous_targets: tuple[str,...], day: str, window: int) -> dict:
    """Measure entry and exit and compare against the intersection of actual fiscal targets."""
    entered=current.brokers-previous.brokers
    exited=previous.brokers-current.brokers
    overlap=current.brokers&previous.brokers
    subset=set(current_targets)&set(previous_targets)
    now=ordinal(day)
    expired=only_target=0
    for broker in exited:
        dates=previous.broker_target_dates[broker]
        common=[d for y,d in dates.items() if y in current_targets]
        if not common:
            only_target+=1
        elif all(now-d>=window for d in common):
            expired+=1
    delta=len(current.brokers)-len(previous.brokers)
    if delta!=len(entered)-len(exited):
        raise ValueError("券商覆盖变化与进出数不一致")
    relative=log1p(len(current.brokers))-log1p(len(previous.brokers))
    same_target_change=None
    if subset:
        c=sum(bool(subset.intersection(y)) for y in current.broker_target_dates.values())
        p=sum(bool(subset.intersection(y)) for y in previous.broker_target_dates.values())
        same_target_change=log1p(c)-log1p(p)
    return {"change":relative,"count_change":delta,"entry":len(entered),"exit":len(exited),"overlap":len(overlap),
            "exit_expired":expired,"exit_target_rolloff":only_target,"exit_other":len(exited)-expired-only_target,
            "fixed_target_change":same_target_change,
            "relative_minus_fixed":relative-same_target_change if same_target_change is not None else None}
