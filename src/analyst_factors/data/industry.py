"""Historical industry lookup and targeted classification catalog diagnostics."""

from collections import defaultdict
from collections.abc import Iterable

from .file_scanner import valid_date
from .point_in_time import AsOfMatch, DatedObservation, backward_match


def industry_asof(history: dict, security: str, system: str, cutoff: str) -> AsOfMatch:
    """Match by effective date only, as the export has no publication date."""
    return backward_match(history.get((security, system), ()), cutoff, require_availability=False)


def industry_history(rows: Iterable[tuple[str, ...]]) -> tuple[dict, list[dict]]:
    """Index symbol/system/effective observations and count same-key repetitions/conflicts."""
    observations = defaultdict(lambda: defaultdict(list))
    names = defaultdict(set)
    for symbol, system, system_name, date_text, code, name in rows:
        day = valid_date(date_text)
        if symbol and system and day and code:
            observations[(symbol, system)][day].append((code, name))
            names[system].add(system_name)
    history = {}
    catalog = defaultdict(lambda: {"securities": 0, "first": "9999-12-31", "last": "0001-01-01",
                                   "duplicate_keys": 0, "extra_exact_rows": 0, "conflicting_keys": 0, "code_lengths": set()})
    for (symbol, system), changes in observations.items():
        item = catalog[system]
        item["securities"] += 1
        history[(symbol, system)] = []
        for day, entries in changes.items():
            distinct = set(entries)
            item["first"] = min(item["first"], day)
            item["last"] = max(item["last"], day)
            item["duplicate_keys"] += len(entries) > 1
            item["extra_exact_rows"] += len(entries) - len(distinct)
            item["conflicting_keys"] += len(distinct) > 1
            item["code_lengths"].update(len(code) for code, _ in distinct)
            history[(symbol, system)].extend(DatedObservation(day, value) for value in distinct)
    return history, [{**item, "system": system, "names": sorted(names[system]), "code_lengths": sorted(item["code_lengths"])}
                     for system, item in sorted(catalog.items())]
