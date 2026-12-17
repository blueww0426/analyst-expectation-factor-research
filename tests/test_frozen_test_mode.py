"""Synthetic guard for independent-period direction reuse."""

import json
import sqlite3
from types import SimpleNamespace

import pytest

import analyst_factors.portfolio.stage as stage


def test_test_mode_reads_development_lock_without_estimating(monkeypatch,tmp_path):
    config=tmp_path/'configs';config.mkdir()
    (config/'frozen_model.json').write_text(json.dumps({
        'development_run_id':'locked','factor_library_build':'frozen',
        'strategy':{'top_fraction':.2,'one_way_cost_bps':10},
        'missing_return_policy':'observed_holding_mean_v1',
        'directions':{'AF02':1,'AF15':-1}}),encoding='utf8')
    source=tmp_path/'combination.sqlite3'
    with sqlite3.connect(source) as db:
        db.execute('CREATE TABLE direction_lock(factor_id TEXT,direction INTEGER,source TEXT,training_rank_ic REAL)')
        db.executemany('INSERT INTO direction_lock VALUES(?,?,?,?)',[
            ('AF02',1,'pre_registered_economic',.1),('AF15',-1,'training_only_rank_ic',-.2)])
    class FrozenSource:
        run_id='locked'
        def __init__(self,*args):pass
        def cache_valid(self,name):return name=='factor-combination'
        def output(self,name):return source
    monkeypatch.setattr(stage,'ResearchContext',FrozenSource)
    ctx=SimpleNamespace(project=tmp_path,scheme='main',debug=False,
        rules={'factor_library_build':'frozen','backtest':{'top_fraction':.2,'one_way_cost_bps':10},
               'combination':{'fixed_directions':{'AF02':1}}})
    directions,_=stage._frozen_directions(ctx,['AF02','AF15'])
    assert directions=={'AF02':1,'AF15':-1}
    ctx.rules['backtest']['top_fraction']=.3
    with pytest.raises(ValueError,match='冻结'):stage._frozen_directions(ctx,['AF02','AF15'])
