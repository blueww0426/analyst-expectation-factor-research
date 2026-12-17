"""Synthetic checks for composite coverage and split-boundary treatment."""

import pytest

from analyst_factors.evaluation.composite_stage import evaluate_rows


def test_composite_sparse_missing_does_not_change_score_membership():
    rows=[('2020-01',float(i),i/100 if i!=1 else None,i!=1,False,'train')
          for i in range(1,21)]
    result,audit=evaluate_rows(rows,5,5)
    assert audit['signal_count']==20
    assert audit['paired_count']==19
    assert audit['coverage']==pytest.approx(.95)
    assert audit['missing_count']==1
    assert sum(result['groups']['counts'])==20
    assert sum(result['groups']['missing_counts'])==1


def test_cross_split_is_exclusion_not_missing_return():
    rows=[('2022-12',float(i),None,False,True,'train') for i in range(1,21)]
    result,audit=evaluate_rows(rows,5,5)
    assert audit['cross_split_excluded']
    assert audit['missing_count']==0
    assert all(x is None for x in result['groups']['returns'])
