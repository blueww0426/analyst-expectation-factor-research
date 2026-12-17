"""Conservative research execution at the next reference close, not trade matching."""

from math import ceil,isfinite
from typing import Mapping


OBSERVED_PRICE='price_observed_fill_unknown'


def top_fraction(scores: Mapping[str,float | None], fraction: float) -> list[str]:
    """Select by signal-side scores only; ties break deterministically by stock code."""
    if not 0<fraction<=1:raise ValueError('选股比例必须在(0,1]')
    valid=[(code,float(score)) for code,score in scores.items() if score is not None and isfinite(score)]
    valid.sort(key=lambda item:(-item[1],item[0]))
    return [code for code,_ in valid[:ceil(len(valid)*fraction)]]


def rebalance_month(scores: Mapping[str,float | None], previous: Mapping[str,float],
                    execution: Mapping[str,str | None], forward_returns: Mapping[str,float | None],
                    *, fraction: float, one_way_bps: float) -> dict:
    """Apply fills only where a next-close price exists, without replacing rejected picks.

    An observed close is an explicit research fill assumption; actual order execution
    remains unverified. A missing holding return receives the observed holdings'
    weighted mean solely for theoretical portfolio accounting.
    """
    if one_way_bps<0:raise ValueError('成本不可为负')
    selected=top_fraction(scores,fraction)
    if not selected:return {'status':'no_valid_scores','selected':[], 'weights':{},'gross_return':None,'net_return':None}
    target_each=1/len(selected)
    locked={code:weight for code,weight in previous.items() if weight>0 and execution.get(code)!=OBSERVED_PRICE}
    if sum(locked.values())>1+1e-12:raise ValueError('锁定持仓权重超过1')
    tradeable=[code for code in selected if execution.get(code)==OBSERVED_PRICE and code not in locked]
    desired=sum(target_each for _ in tradeable)
    scale=min(1,(1-sum(locked.values()))/desired) if desired>0 else 0
    weights=dict(locked)
    weights.update({code:target_each*scale for code in tradeable})
    weights={code:w for code,w in weights.items() if w>0}
    codes=set(previous)|set(weights)
    bought=sum(max(weights.get(code,0)-previous.get(code,0),0) for code in codes)
    sold=sum(max(previous.get(code,0)-weights.get(code,0),0) for code in codes)
    cost=one_way_bps/10000*(bought+sold)
    missing=[code for code in weights if forward_returns.get(code) is None or not isfinite(forward_returns[code])]
    blocked_buy=[code for code in selected if execution.get(code)!=OBSERVED_PRICE and code not in previous]
    blocked_sell=[code for code in previous if previous[code]>0 and code not in selected and execution.get(code)!=OBSERVED_PRICE]
    risk={'selected_count':len(selected),'holding_count':len(weights),'assumed_fill_count':len(tradeable),
          'blocked_buy_count':len(blocked_buy),'blocked_sell_count':len(blocked_sell),
          'unknown_execution_count':sum(execution.get(x) is None or execution.get(x)=='unknown_no_execution_price' for x in set(selected)|set(previous)),
          'missing_held_return_count':len(missing)}
    missing_weight=sum(weights[code] for code in missing)
    observed_weight=sum(weights.values())-missing_weight
    risk.update(missing_weight=missing_weight,return_coverage=(observed_weight/sum(weights.values())
                if weights else None))
    if not weights or observed_weight<=0:
        return {'status':'unestimable_month','selected':selected,'weights':weights,
                'gross_return':None,'net_return':None,'risk':risk}
    observed_mean=sum(weight*forward_returns[code] for code,weight in weights.items()
                      if code not in missing)/observed_weight
    completed={code:(observed_mean if code in missing else forward_returns[code]) for code in weights}
    gross=sum(weight*completed[code] for code,weight in weights.items())
    if gross<=-1:return {'status':'invalid_portfolio_return','selected':selected,'weights':weights,
                        'gross_return':None,'net_return':None,'risk':risk}
    net=(1-cost)*(1+gross)-1
    next_weights={code:weight*(1+completed[code])/(1+gross) for code,weight in weights.items()}
    return {'status':'estimated_missing_holdings' if missing else 'complete_with_research_fill_assumption','selected':selected,'weights':weights,
            'gross_return':gross,'net_return':net,'buy_fraction':bought,'sell_fraction':sold,
            'half_total_turnover':(bought+sold)/2,'cost_fraction':cost,'next_weights':next_weights,'risk':risk}
