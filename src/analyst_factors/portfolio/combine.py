"""Pre-registered group-equal analyst scores and transparent comparison scores."""

from collections.abc import Mapping
from math import isfinite


def training_directions(fixed: dict[str,int], training_rank_ic: Mapping[str,float | None],
                        factors: list[str]) -> dict[str,int]:
    """Lock unknown signs from training only; missing/zero training evidence stays unusable."""
    result={}
    for factor in factors:
        if factor in fixed:
            if fixed[factor] not in (-1,1):raise ValueError('固定方向必须是±1')
            result[factor]=fixed[factor]
        else:
            value=training_rank_ic.get(factor)
            result[factor]=1 if value is not None and value>0 else -1 if value is not None and value<0 else 0
    return result


def group_equal_score(scores: Mapping[str,float | None], groups: dict[str,list[str]],
                      directions: Mapping[str,int], *, partial: bool=False,
                      min_factors: int=0,min_groups: int=0) -> dict:
    """Average available factor scores within dimensions, then dimensions equally."""
    total=sum(len(factors) for factors in groups.values())
    selected={};used=0
    for name,factors in groups.items():
        vals=[]
        for factor in factors:
            score=scores.get(factor);direction=directions.get(factor,0)
            if score is not None and isfinite(score) and direction in (-1,1):vals.append(score*direction)
        if vals:selected[name]=sum(vals)/len(vals);used+=len(vals)
    complete=(used==total and len(selected)==len(groups))
    permitted=(used>=min_factors and len(selected)>=min_groups) if partial else complete
    return {'score':sum(selected.values())/len(selected) if permitted else None,
            'valid_factors':used,'valid_groups':len(selected),'complete':complete,
            'group_scores':selected}


def equal_score(scores: Mapping[str,float | None], factors: list[str],
                directions: Mapping[str,int]) -> float | None:
    """Complete-case equal-weight comparison score with no zero filling."""
    vals=[]
    for factor in factors:
        value=scores.get(factor);direction=directions.get(factor,0)
        if value is None or not isfinite(value) or direction not in (-1,1):return None
        vals.append(value*direction)
    return sum(vals)/len(vals) if vals else None
