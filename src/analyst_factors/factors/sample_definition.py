"""Feature-only study cohort definitions; outcome labels stay in another partition."""

from collections.abc import Sequence

from .registry import ALL


def common_feature_sample(row: dict, factors: Sequence[str], *, require_study_date: bool = True) -> bool:
    """Check a configurable common sample without reading or inferring returns."""
    if not factors or len(set(factors)) != len(factors) or any(f not in ALL for f in factors):
        raise ValueError("共同样本需要非空、唯一且已登记的因子集合")
    if not row.get("universe_eligible") or (require_study_date and not row.get("research_date_eligible")):
        return False
    return all(row.get(f) is not None for f in factors)


def sample_sql(factors: Sequence[str], *, date_limit: str = "2026-09") -> tuple[str, tuple]:
    """Build a parameterized SQL predicate for S1/S7; factor names are whitelisted."""
    if not factors or len(set(factors)) != len(factors) or any(f not in ALL for f in factors):
        raise ValueError("样本因子列表无效")
    return ("universe_eligible=1 AND research_month<=? AND " +
            " AND ".join(f"{f} IS NOT NULL" for f in factors), (date_limit,))


def jaccard(intersection: int, left: int, right: int) -> float | None:
    """Overlap divided by union; return None if both supports are empty."""
    union = left + right - intersection
    if intersection < 0 or left < intersection or right < intersection:
        raise ValueError("交集不能超过任一集合")
    return intersection / union if union else None
