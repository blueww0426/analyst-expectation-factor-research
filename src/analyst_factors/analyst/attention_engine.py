"""Map rolling activity and exposure to a stable securities-month factor key."""

from dataclasses import dataclass
from collections.abc import Mapping
from math import log1p

from analyst_factors.data.panel_clock import shift_month
from analyst_factors.factors.analyst_attention import (ActivityHistory, Counts, WindowState, attention_change,
    count_window, coverage_change, log_count, targets_for, window_state)

ATTENTION_IDS=("AF15","AF16","AF17","AF18")
WIDE=("stock_code","research_month",*ATTENTION_IDS,"AF15_log","AF17_log","AF16_count_change",
      "universe_eligible","AF15_reason","AF16_reason","AF17_reason","AF18_reason")
DETAIL=("stock_code","research_month","signal_date","listing_date","listing_age","target_scope",
        "valid_broker_count","valid_analyst_count","distinct_report_count","activity_analyst_count",
        "activity_broker_count","report_count_recent_30","report_count_previous_60",
        "blank_only_30","blank_only_90","reports_including_blank_30","right_censored_flag","left_censored_flag",
        "observed_zero_brokers","observed_zero_reports","observation_window_complete","window_days","exposure_days",
        "report_window_complete","report_exposure_days","history_window_complete","identity_quality_flag",
        "invalid_report_identity_count","conflicting_report_identity_count","unknown_broker_count",
        "export_completeness_unverified","broker_30","broker_60","broker_180","reports_60","reports_90",
        "brokers_FY0","brokers_FY1","brokers_FY2","reports_FY0","reports_FY1","reports_FY2",
        "AF18_monthly_difference","AF18_two_30_log","AF18_raw_intensity","AF16_3M","AF16_6M",
        "raw_broker_180","observed_reports_90","observed_reports_previous_30")
CHANGE=("stock_code","research_month","previous_month","current_brokers","previous_brokers","obs_previous_count",
        "broker_entry_count","broker_exit_count","broker_overlap_count","exit_expired","exit_target_rolloff","exit_other",
        "fixed_target_change","relative_minus_fixed","cross_year","missing_reason")


@dataclass(frozen=True, slots=True)
class Signal:
    day: str
    listing_date: str | None
    listing_age: int
    eligible: bool


@dataclass(frozen=True, slots=True)
class Snapshot:
    targets: tuple[str,...]
    counts: dict[int,Counts]
    states: dict[int,WindowState]
    bad_identity: int
    conflicts: int
    missing_broker: int


def snapshot(stock: str, month: str, signal: Signal, history: ActivityHistory, rules: dict) -> Snapshot:
    """Build comparable observations from common age windows measured at the same signal."""
    windows=sorted({rules["broker_window_days"],rules["report_window_days"],rules["attention_total_window_days"],
                    *rules["broker_sensitivity_windows"],*rules["report_sensitivity_windows"]})
    targets=targets_for(month,rules)
    activities,bad,conflict,unknown=history.asof(signal.day,targets,max(windows))
    counts={d:count_window(activities,signal.day,targets,0,d) for d in windows}
    states={d:window_state(stock,signal.day,signal.listing_date,d,rules) for d in windows}
    return Snapshot(targets,counts,states,bad,conflict,unknown)


def row(stock: str, month: str, signals: Mapping[str,Signal], snapshots: Mapping[str,Snapshot],
        rules: dict) -> tuple[dict,dict|None,dict|None]:
    """Return formal factors and diagnostics, preserving observed zeros and unknown windows."""
    key={"stock_code":stock,"research_month":month}
    signal=signals[month]
    wide=dict.fromkeys(WIDE)
    wide.update(key,universe_eligible=int(signal.eligible))
    if not signal.eligible:
        wide.update({name+"_reason":"outside_base_eligible" for name in ATTENTION_IDS})
        return wide,None,None
    state=snapshots[month]
    w,r,total=(rules[k] for k in ("broker_window_days","report_window_days","attention_total_window_days"))
    lag=rules["coverage_change_months"]
    past_month=shift_month(month,-lag)
    past=snapshots.get(past_month)
    b=state.counts[w]
    near=state.counts[r]
    prior=state.counts[total].reports-near.reports
    two_recent=state.counts[2*r].reports-near.reports
    if prior<0 or two_recent<0:
        raise ValueError("研报计数在嵌套窗口中逆序")
    broker_status=state.states[w]
    recent_status=state.states[r]
    intensity_status=state.states[total]
    af15=len(b.brokers) if broker_status.complete else None
    af17=near.reports if recent_status.complete else None
    af18=attention_change(near.reports,prior,r,total-r) if intensity_status.complete else None
    def count_reason(value, status):
        if value is None:
            return status.reason
        return "observed_positive_count" if value else "observed_zero_count"
    af16_reason=(broker_status.reason if not broker_status.complete else "unavailable_history" if past is None else
                 "history_"+past.states[w].reason if not past.states[w].complete else "observed_change")
    effect=(coverage_change(b,past.counts[w],state.targets,past.targets,signal.day,w)
            if af16_reason=="observed_change" else {})
    wide.update(AF15=af15,AF16=effect.get("change"),AF17=af17,AF18=af18,AF15_log=log_count(af15),
                AF17_log=log_count(af17),AF16_count_change=effect.get("count_change"),
                AF15_reason=count_reason(af15,broker_status),AF16_reason=af16_reason,
                AF17_reason=count_reason(af17,recent_status),
                AF18_reason="observed_change" if intensity_status.complete else intensity_status.reason)
    def prior_change(months):
        comparison=snapshots.get(shift_month(month,-months))
        if comparison and broker_status.complete and comparison.states[w].complete:
            return log1p(len(b.brokers))-log1p(len(comparison.counts[w].brokers))
        return None
    def alternative_count(days,field):
        return getattr(state.counts[days],field) if state.states[days].complete else None
    broker_alts=[len(state.counts[d].brokers) if state.states[d].complete else None
                 for d in rules["broker_sensitivity_windows"]]
    report_alts=[alternative_count(d,"reports") for d in rules["report_sensitivity_windows"]]
    prior_30=past.counts[r].reports if past and past.states[r].complete else None
    qualifiers=[]
    if state.bad_identity:
        qualifiers.append("invalid_report_identity")
    if state.conflicts:
        qualifiers.append("conflicting_report_identity")
    if state.missing_broker:
        qualifiers.append("unknown_broker_identity")
    detail=dict(zip(DETAIL,(
        stock,month,signal.day,signal.listing_date,signal.listing_age,"|".join(state.targets),
        len(b.brokers),b.analysts,near.reports,b.activity_analysts,b.activity_brokers,
        near.reports,prior,near.blank_only_reports,b.blank_only_reports,
        near.reports+near.blank_only_reports if recent_status.complete else None,
        broker_status.right,broker_status.left,
        af15==0,af17==0,broker_status.complete,w,broker_status.exposure_days,
        recent_status.complete,recent_status.exposure_days,bool(past and past.states[w].complete),
        "|".join(qualifiers) or "identified",state.bad_identity,state.conflicts,state.missing_broker,
        rules["export_completeness_unverified"],*broker_alts,*report_alts,
        *(b.by_target_brokers if broker_status.complete else (None,)*len(state.targets)),
        *(near.by_target_reports if recent_status.complete else (None,)*len(state.targets)),
        af17-prior_30 if af17 is not None and prior_30 is not None else None,
        attention_change(near.reports,two_recent,r,r) if state.states[2*r].complete else None,
        near.reports-prior*r/(total-r) if intensity_status.complete else None,
        *(prior_change(k) for k in rules["coverage_sensitivity_months"]),
        len(state.counts[max(rules["broker_sensitivity_windows"])].brokers),
        state.counts[total].reports,two_recent),strict=True))
    movement=dict(zip(CHANGE,(
        stock,month,past_month,len(b.brokers) if broker_status.complete else None,
        len(past.counts[w].brokers) if past and past.states[w].complete else None,
        len(past.counts[w].brokers) if past else None,
        *(effect.get(k) for k in ("entry","exit","overlap","exit_expired","exit_target_rolloff","exit_other",
                                  "fixed_target_change","relative_minus_fixed")),
        month[:4]!=past_month[:4],af16_reason),strict=True))
    return wide,detail,movement
