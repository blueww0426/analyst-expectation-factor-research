"""Candidate historical state resolution, retaining both evidence and uncertainty."""

from collections.abc import Iterable

from .file_scanner import valid_date
from .point_in_time import DatedObservation, backward_match


EVENT_STATES = {"A": "active", "B": "st", "D": "st", "C": "pt", "S": "suspended_listing",
                "T": "delisting_period", "X": "terminated"}
LISTING_STATES = {"正常上市": "active", "暂停上市": "suspended_listing", "退市整理期": "delisting_period", "终止上市": "terminated"}
NON_ST_QUOTE_STATES = frozenset({"1", "4", "7", "10", "13"})


def state_event(transition: str, announced: str, effective: str) -> DatedObservation | None:
    """Decode a documented SPT_Trdchg state. Unknown dates never qualify as PIT evidence."""
    effective, announced = valid_date(effective), valid_date(announced)
    if not effective or len(transition) not in {1, 2} or any(state not in EVENT_STATES for state in transition):
        return None
    return DatedObservation(effective, EVENT_STATES[transition[-1]], announced or None)


def listing_event(status: str, announced: str, effective: str) -> DatedObservation | None:
    """Use the literal post-event state in SPT_LTDSTACHG, without guessing an enum."""
    effective, announced = valid_date(effective), valid_date(announced)
    if effective and status in LISTING_STATES:
        return DatedObservation(effective, LISTING_STATES[status], announced or None)
    return None


def historical_state(events: Iterable[DatedObservation], cutoff: str, quote_status: str | None,
                     st_quote_states: set[str], listing_events: Iterable[DatedObservation] = ()) -> tuple[str, str]:
    """Summarize listing/ST evidence at cutoff. A quote status must be from cutoff itself."""
    name_events = tuple(events)
    result = backward_match(name_events, cutoff)
    event = result.value
    state_updates = (*listing_events, *(DatedObservation(item.effective, "active" if item.value == "st" else item.value, item.available)
                                         for item in name_events))
    state = backward_match(state_updates, cutoff)
    listing = "conflict" if state.status == "conflict" else str(state.value or "unknown")
    event_st = "st" if event == "st" else "non_st" if event == "active" else "unknown"
    quote_st = "st" if quote_status in st_quote_states else "non_st" if quote_status in NON_ST_QUOTE_STATES else "unknown"
    if quote_status is not None and listing in {"terminated", "suspended_listing"}:
        listing = "conflict"
    st = quote_st if quote_st != "unknown" else event_st
    if result.status == "conflict":
        st = "conflict"
    if quote_st != "unknown" and event_st != "unknown" and quote_st != event_st:
        st = "conflict"
    return listing, st
