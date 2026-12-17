"""End-to-end stage wiring on a tiny explicitly synthetic market."""

import csv,json,sqlite3
from pathlib import Path

from analyst_factors.factors.registry import ALL
from analyst_factors.preprocessing.stage import run as preprocess
from analyst_factors.evaluation.stage import run as evaluate
from analyst_factors.portfolio.stage import run as combine
from analyst_factors.evaluation.composite_stage import run as composite_evaluate
from analyst_factors.backtest.stage import run as backtest
from analyst_factors.performance.stage import run as summarize


class FakeContext:
    def __init__(self,root:Path):
        self.project=root;self.folder=root/'output';self.folder.mkdir()
        self.period='development';self.scheme='main';self.debug=False;self.run_id='synthetic'
        self.library=root/'features.sqlite3';self.labels=root/'labels.sqlite3';self.execution=root/'execution.sqlite3';self.projection=root/'projection.json'
        self.rules={
            'preprocessing':{'winsor_lower':.01,'winsor_upper':.99,'min_cross_section':5,'small_industry_min':2,
                'zero_heavy':['AF09','AF15','AF17'],'log_count':['AF15','AF17']},
            'evaluation':{'horizons':[1],'primary_horizon':1,'groups':5,'minimum_cross_section':5,'hac_min_lag':1},
            'combination':{'core_groups':{'level':['AF02','AF03'],'revision':['AF04','AF05','AF09'],
                'dispersion':['AF12','AF13'],'attention':['AF15','AF18']},
                'eps_light':['AF09','AF15','AF18'],'controls':list(ALL[18:]),
                'fixed_directions':{x:1 for x in ALL},'partial_min_factors':5,'partial_min_groups':3},
            'backtest':{'top_fraction':.2,'one_way_cost_bps':10,'cost_sensitivity_bps':[0,10,20,30]},
            'indices':{'source_glob':'index/*.csv','codes':['000985'],'scale_to_decimal':.01},
            'debug':{'max_months':2,'max_stocks_per_month':60}}
        self.config={'panel_build':{'main':{'train':[2020,2020]},'extended':{'train':[2020,2020]}}}
    def output(self,stage):return self.folder/({'factor-preprocessing':'preprocessing.sqlite3','factor-evaluation':'evaluation.sqlite3',
        'factor-combination':'combination.sqlite3','backtest':'backtest.sqlite3','performance':'performance.json',
        'composite-evaluation':'composite_evaluation.sqlite3'}[stage])
    def cache_valid(self,stage):return self.output(stage).exists()
    def prepare_output(self,stage):return self.output(stage)
    def publish(self,stage,extra):return self.output(stage)
    def month_filter(self):return 'sample_split_main=? AND research_month<=?',('train','2020-03')


def test_tiny_synthetic_pipeline_wiring(tmp_path):
    ctx=FakeContext(tmp_path)
    months=['2020-01','2020-02','2020-03','2020-04']
    days=['2020-01-31','2020-02-28','2020-03-31','2020-04-30']
    ctx.projection.write_text(json.dumps({'sessions':days}),encoding='utf8')
    folder=tmp_path/'index';folder.mkdir()
    with (folder/'index.csv').open('w',encoding='utf8',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=['Indexcd','Idxtrd01','Idxtrd08','Idxtrd09']);writer.writeheader()
        for day in days:writer.writerow({'Indexcd':'000985','Idxtrd01':day,'Idxtrd08':'1','Idxtrd09':'教学模拟指数'})
    with sqlite3.connect(ctx.library) as db:
        db.execute('''CREATE TABLE feature_library(stock_code TEXT,research_month TEXT,signal_date TEXT,
            industry_code TEXT,universe_eligible INTEGER,research_date_eligible INTEGER,
            sample_split_main TEXT,sample_split_extended TEXT,'''+','.join(f'{x} REAL' for x in ALL)+')')
        db.execute('CREATE TABLE sample_flags(stock_code TEXT,research_month TEXT,S6 INTEGER)')
        for month in months[:3]:
            for i in range(1,21):
                values=[float(i)+.01*j for j in range(len(ALL))]
                db.execute('INSERT INTO feature_library VALUES('+','.join('?' for _ in range(8+len(ALL)))+')',
                    (f'{i:06d}',month,month+'-27','A' if i<=10 else 'B',1,1,'train','train',*values))
                db.execute('INSERT INTO sample_flags VALUES(?,?,1)',(f'{i:06d}',month))
    with sqlite3.connect(ctx.labels) as db:
        db.execute('CREATE TABLE rows(stock_code TEXT,research_month TEXT,forward_return_1m REAL,return_usable_main_1m INTEGER,return_missing_reason_1m TEXT,return_cross_main_1m INTEGER)')
        for month in months[:3]:
            for i in range(1,21):
                db.execute('INSERT INTO rows VALUES(?,?,?,?,?,?)',
                    (f'{i:06d}',month,None if i==1 else i/100,0 if i==1 else 1,
                     'invalid_or_missing_daily_return' if i==1 else 'complete',0))
    with sqlite3.connect(ctx.execution) as db:
        db.execute('CREATE TABLE rows(stock_code TEXT,research_month TEXT,execution_date TEXT,tradability_status TEXT)')
        for month,day in zip(months,days):
            for i in range(1,21):db.execute('INSERT INTO rows VALUES(?,?,?,?)',(f'{i:06d}',month,day,'price_observed_fill_unknown'))
    preprocess(ctx);evaluate(ctx);combine(ctx);composite_evaluate(ctx);backtest(ctx);summarize(ctx)
    with sqlite3.connect(ctx.output('composite-evaluation')) as db:
        assert db.execute('SELECT count(*) FROM monthly WHERE kind="joint" AND horizon=1').fetchone()[0]==3
    report=json.loads(ctx.output('performance').read_text(encoding='utf8'))
    assert report['metrics']['analyst_core:10:train']['net']['months']==3
    assert report['metrics']['analyst_core:10:train']['net']['cumulative_return'] is not None
    with sqlite3.connect(ctx.output('factor-combination')) as db:
        assert db.execute("SELECT count(*) FROM scores WHERE kind='analyst_core' AND score IS NOT NULL").fetchone()[0]==60
    with sqlite3.connect(ctx.output('factor-evaluation')) as db:
        assert db.execute("SELECT min(n_pair),max(n_pair) FROM monthly WHERE factor_id='AF02'").fetchone()==(19,19)
