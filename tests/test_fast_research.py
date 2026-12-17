"""Small, hand-checkable synthetic checks for the user-run research chain."""

import numpy as np
import pytest

from analyst_factors.backtest.monthly import rebalance_month,top_fraction
from analyst_factors.data.index_benchmark import index_execution_return
from analyst_factors.evaluation.single_factor import group_returns,hac_mean,monthly_ic
from analyst_factors.performance.metrics import nav,performance
from analyst_factors.portfolio.combine import equal_score,group_equal_score,training_directions
from analyst_factors.preprocessing.monthly import average_percentile_ranks,neutralize,transform_month,winsorize


def test_tied_ranks_and_true_zero_preserved():
    assert average_percentile_ranks(np.array([0.,0.,2.,4.])).tolist()==pytest.approx([1/6,1/6,2/3,1])
    rows=transform_month([0,0,1,2],['A']*4,[1,2,3,4],lower=.01,upper=.99,
        min_count=2,min_industry=2,zero_heavy=True,log_count=True)
    assert rows[0]['raw']==0 and rows[0]['represented']==0
    assert rows[0]['rank_pct']==rows[1]['rank_pct']


def test_equal_quantile_edges_and_no_global_fill():
    x,clipped=winsorize(np.array([0.,0.,0.,1.]),.01,.5)
    assert not clipped and x.tolist()==[0,0,0,1]
    rows=transform_month([None,0,1],['A']*3,[1,2,3],lower=.01,upper=.99,
        min_count=2,min_industry=2,zero_heavy=False,log_count=False)
    assert rows[0]['status']=='missing' and rows[0]['raw'] is None


def test_missing_industry_keeps_neutralized_value_missing():
    result=neutralize(np.array([1.,2.,3.,4.]),['A','A','A',None],np.array([1.,2.,3.,4.]),min_industry=2)
    assert np.isnan(result[3])


def test_ic_and_grouping_never_split_exact_ties():
    raw=np.array([0.,0.,0.,1.,2.,3.]);future=np.array([0.,0.,0.,.1,.2,.3])
    ic=monthly_ic(raw,raw,future,3)
    assert ic['ic']>0 and ic['rank_ic']>0
    grouped=group_returns(raw,future,5)
    assert sum(grouped['counts'])==6
    assert grouped['actual_groups']<5


def test_hac_month_gap_is_calendar_spaced():
    result=hac_mean({'2020-01':.1,'2020-03':.2,'2020-04':-.1},lag=1)
    assert result['n']==3 and result['mean']==pytest.approx((.1+.2-.1)/3)
    assert result['p_two_sided_normal'] is not None


def test_training_directions_never_use_validation():
    assert training_directions({'A':1},{'A':-.9,'B':-.2},['A','B'])=={'A':1,'B':-1}
    assert training_directions({}, {'B':None}, ['B'])=={'B':0}


def test_group_equal_and_partial_requirements():
    groups={'level':['A','B'],'revision':['C'],'attention':['D']}
    directions={x:1 for x in 'ABCD'}
    out=group_equal_score({'A':1,'B':3,'C':2,'D':4},groups,directions)
    assert out['score']==pytest.approx((2+2+4)/3)
    assert group_equal_score({'A':1,'C':2},groups,directions)['score'] is None
    assert group_equal_score({'A':1,'C':2},groups,directions,partial=True,min_factors=2,min_groups=2)['score']==1.5
    assert equal_score({'A':0,'B':None},['A','B'],directions) is None


def test_top_selection_independent_of_future_return_and_deterministic_tie():
    assert top_fraction({'000002':1,'000001':1,'000003':0},.34)==['000001','000002']


def test_one_way_cost_and_unfilled_pick_not_replaced():
    result=rebalance_month({'A':2,'B':1,'C':0},{},{'A':'price_observed_fill_unknown','B':'known_listing_restriction'},
                           {'A':.1,'B':.8,'C':.9},fraction=.67,one_way_bps=10)
    assert result['selected']==['A','B','C'][:3]  # ceil(3*0.67)=3
    assert result['weights']=={'A':pytest.approx(1/3),'C':pytest.approx(0)} or result['weights']=={'A':pytest.approx(1/3)}
    assert result['risk']['blocked_buy_count']==2
    assert result['cost_fraction']==pytest.approx(1/3*.001)


def test_whole_month_unestimable_without_zero_imputation():
    result=rebalance_month({'A':1},{},{'A':'price_observed_fill_unknown'},
                           {'A':None},fraction=1,one_way_bps=10)
    assert result['status']=='unestimable_month' and result['net_return'] is None
    assert nav([.1,None,.2])==[pytest.approx(1.1),None,None]


def test_sparse_missing_held_return_uses_observed_mean_without_reselection():
    result=rebalance_month({'A':2,'B':1},{},
        {'A':'price_observed_fill_unknown','B':'price_observed_fill_unknown'},
        {'A':.1,'B':None},fraction=1,one_way_bps=10)
    assert result['selected']==['A','B']
    assert result['status']=='estimated_missing_holdings'
    assert result['gross_return']==pytest.approx(.1)
    assert result['risk']['missing_weight']==pytest.approx(.5)
    assert result['risk']['return_coverage']==pytest.approx(.5)


def test_index_clock_and_monthly_metrics():
    assert index_execution_return({'2020-01-02':.1,'2020-01-03':-.1},
        ['2020-01-01','2020-01-02','2020-01-03'],'2020-01-01','2020-01-03')==pytest.approx(-.01)
    assert index_execution_return({'2020-01-02':.1},
        ['2020-01-01','2020-01-02','2020-01-03'],'2020-01-01','2020-01-03') is None
    stats=performance([.1,.1],risk_free_annual=0)
    assert stats['cumulative_return']==pytest.approx(.21) and stats['months']==2
