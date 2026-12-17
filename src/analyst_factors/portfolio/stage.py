"""Training-locked, group-equal analyst and baseline composite scores."""

from contextlib import closing
import json,sqlite3

from analyst_factors.factors.registry import ALL
from analyst_factors.research_pipeline.storage import BACKTEST_POLICY,ResearchContext,attach
from .combine import equal_score,group_equal_score,training_directions


def _training_source(context:ResearchContext):
    if context.period in ('development','train'):
        return context.output('factor-evaluation')
    source=ResearchContext(context.project,'development',context.debug,context.scheme)
    if not source.cache_valid('factor-evaluation'):
        raise ValueError('先运行 development 的 factor-evaluation，锁定训练期因子方向')
    return source.output('factor-evaluation')


def _frozen_directions(context:ResearchContext, factors:list[str]) -> tuple[dict,dict]:
    """Read the development score build's direction lock for independent periods."""
    if context.scheme!='main':
        raise ValueError('当前冻结文件仅授权 main 训练方案的独立测试')
    freeze=json.loads((context.project/'configs'/'frozen_model.json').read_text(encoding='utf8'))
    source=ResearchContext(context.project,'development',False,context.scheme)
    if source.run_id!=freeze['development_run_id']:
        raise ValueError('开发期构建 ID 与冻结文件不一致')
    strategy=freeze['strategy']
    if (context.rules['factor_library_build']!=freeze['factor_library_build'] or
        context.rules['backtest']['top_fraction']!=strategy['top_fraction'] or
        context.rules['backtest']['one_way_cost_bps']!=strategy['one_way_cost_bps'] or
        BACKTEST_POLICY!=freeze['missing_return_policy'] or
        set(freeze['directions'])!=set(factors)):
        raise ValueError('测试期研究规则与冻结文件不一致')
    if not source.cache_valid('factor-combination'):
        raise ValueError('缺少开发期已冻结的 factor-combination 缓存，禁止在测试期重新估计方向')
    with closing(sqlite3.connect(source.output('factor-combination').resolve().as_uri()+'?mode=ro',uri=True)) as db:
        rows=db.execute('SELECT factor_id,direction,source,training_rank_ic FROM direction_lock').fetchall()
    by_factor={factor:(direction,origin,estimate) for factor,direction,origin,estimate in rows}
    if set(by_factor)!=set(factors) or any(by_factor[f][0] not in (-1,1) for f in factors):
        raise ValueError('开发期方向锁与当前组合因子清单不一致')
    if any(by_factor[f][0]!=freeze['directions'][f] for f in factors):
        raise ValueError('开发期方向锁与冻结文件不一致')
    expected=context.rules['combination']['fixed_directions']
    if any(by_factor[f][0]!=direction or by_factor[f][1]!='pre_registered_economic'
           for f,direction in expected.items()):
        raise ValueError('开发期方向锁与已登记的经济方向不一致')
    return ({f:by_factor[f][0] for f in factors},
            {f:by_factor[f][2] for f in factors})


def run(context:ResearchContext):
    """Score rows without labels; training-only evaluation determines uncertain signs."""
    stage='factor-combination'
    if context.cache_valid(stage):return context.output(stage)
    if not context.cache_valid('factor-preprocessing'):
        raise ValueError('先完成当前时段预处理')
    if context.period in ('development','train') and not context.cache_valid('factor-evaluation'):
        raise ValueError('先完成开发期单因子检验')
    output=context.prepare_output(stage)
    rules=context.rules['combination']
    factors=list(dict.fromkeys([x for group in rules['core_groups'].values() for x in group]+rules['controls']+rules['eps_light']))
    if context.period in ('development','train'):
        source=_training_source(context)
        with closing(sqlite3.connect(source.resolve().as_uri()+'?mode=ro',uri=True)) as trained:
            estimates={}
            for factor in factors:
                row=trained.execute('SELECT value_json FROM summary WHERE name=?',(f'{factor}:1:train',)).fetchone()
                if row is None:raise ValueError(f'缺少训练期方向证据：{factor}')
                estimates[factor]=json.loads(row[0])['rank_ic']['mean']
        directions=training_directions(rules['fixed_directions'],estimates,factors)
    else:
        directions,estimates=_frozen_directions(context,factors)
    if any(v==0 for v in directions.values()):raise ValueError('训练期方向证据不足，组合不得猜测方向')
    with closing(sqlite3.connect(':memory:',uri=True)) as src,closing(sqlite3.connect(output)) as dest:
        attach(src,'prep',context.output('factor-preprocessing'))
        dest.execute('''CREATE TABLE scores(stock_code TEXT,research_month TEXT,kind TEXT,score REAL,
            valid_factors INTEGER,valid_groups INTEGER,PRIMARY KEY(stock_code,research_month,kind)) WITHOUT ROWID''')
        dest.execute('CREATE TABLE direction_lock(factor_id TEXT PRIMARY KEY,direction INTEGER,source TEXT,training_rank_ic REAL)')
        dest.executemany('INSERT INTO direction_lock VALUES(?,?,?,?)',[(f,d,'pre_registered_economic' if f in rules['fixed_directions'] else 'training_only_rank_ic',estimates[f]) for f,d in directions.items()])
        current=None;stock_scores={};batch=[];seen=0
        def flush(key,values):
            if key is None:return
            analyst=group_equal_score(values,rules['core_groups'],directions)
            partial=group_equal_score(values,rules['core_groups'],directions,partial=True,
                min_factors=rules['partial_min_factors'],min_groups=rules['partial_min_groups'])
            baseline=equal_score(values,rules['controls'],directions)
            eps_light=equal_score(values,rules['eps_light'],directions)
            joint=(analyst['score']+baseline)/2 if analyst['score'] is not None and baseline is not None else None
            code,month=key
            batch.extend([(code,month,'analyst_core',analyst['score'],analyst['valid_factors'],analyst['valid_groups']),
                          (code,month,'analyst_partial',partial['score'],partial['valid_factors'],partial['valid_groups']),
                          (code,month,'baseline',baseline,sum(f in values for f in rules['controls']),1 if baseline is not None else 0),
                          (code,month,'baseline_on_joint',baseline if joint is not None else None,
                           sum(f in values for f in rules['controls']),1 if joint is not None else 0),
                          (code,month,'eps_light',eps_light,sum(f in values for f in rules['eps_light']),1 if eps_light is not None else 0),
                          (code,month,'joint',joint,analyst['valid_factors']+sum(f in values for f in rules['controls']),
                           analyst['valid_groups']+(1 if baseline is not None else 0))])
            for group_name,factors in rules['core_groups'].items():
                value=equal_score(values,factors,directions)
                batch.append((code,month,'group_'+group_name,value,sum(f in values for f in factors),int(value is not None)))
        for code,month,factor,score in src.execute('''SELECT stock_code,research_month,factor_id,primary_score
            FROM prep.signals ORDER BY research_month,stock_code,factor_id'''):
            key=(code,month)
            if current is not None and key!=current:
                flush(current,stock_scores);stock_scores={};seen+=1
                if len(batch)>=20000:dest.executemany('INSERT INTO scores VALUES(?,?,?,?,?,?)',batch);batch=[]
            if score is not None:stock_scores[factor]=score
            current=key
        flush(current,stock_scores)
        if batch:dest.executemany('INSERT INTO scores VALUES(?,?,?,?,?,?)',batch)
        dest.commit()
    context.publish(stage,{'security_months':seen+int(current is not None),'direction_source':'training_only',
        'directions':directions,'kinds':['analyst_core','analyst_partial','baseline','baseline_on_joint','eps_light','joint',
            *['group_'+x for x in rules['core_groups']]]})
    return output
