"""Cached monthly long-only research backtest, retaining unresolved fills/returns."""

from contextlib import closing
import json,sqlite3
from math import isfinite
import numpy as np

from analyst_factors.research_pipeline.storage import ResearchContext,attach
from analyst_factors.evaluation.single_factor import group_returns_with_missing
from .monthly import rebalance_month


def run(context:ResearchContext):
    """Rank on signals, then inspect execution and outcome; never replace failed picks."""
    stage='backtest'
    if context.cache_valid(stage):return context.output(stage)
    if not context.cache_valid('factor-combination'):raise ValueError('先运行 factor-combination')
    if not context.cache_valid('factor-preprocessing'):raise ValueError('先运行 factor-preprocessing')
    output=context.prepare_output(stage)
    rules=context.rules['backtest'];usable='main' if context.scheme=='main' else 'extended'
    base_cost=rules['one_way_cost_bps'];costs=rules['cost_sensitivity_bps']
    if base_cost not in costs:raise ValueError('基准成本必须在敏感性列表中')
    with closing(sqlite3.connect(':memory:',uri=True)) as src,closing(sqlite3.connect(output)) as dest:
        attach(src,'combo',context.output('factor-combination'))
        attach(src,'prep',context.output('factor-preprocessing'))
        attach(src,'lib',context.library)
        attach(src,'label',context.labels)
        attach(src,'execution',context.execution)
        dest.execute('''CREATE TABLE monthly(research_month TEXT,split TEXT,kind TEXT,cost_bps REAL,
            status TEXT,selected_count INTEGER,holding_count INTEGER,assumed_fill_count INTEGER,
            blocked_buy_count INTEGER,blocked_sell_count INTEGER,unknown_execution_count INTEGER,
            missing_return_count INTEGER,buy_fraction REAL,sell_fraction REAL,half_total_turnover REAL,
            cost_fraction REAL,gross_return REAL,net_return REAL,observed_case_return REAL,
            observed_case_count INTEGER,PRIMARY KEY(research_month,kind,cost_bps)) WITHOUT ROWID''')
        dest.execute('''CREATE TABLE decisions(research_month TEXT,kind TEXT,stock_code TEXT,
            selected INTEGER,executed_weight REAL,execution_status TEXT,label_available INTEGER,
            return_missing_reason TEXT,PRIMARY KEY(research_month,kind,stock_code)) WITHOUT ROWID''')
        dest.execute('ALTER TABLE monthly ADD COLUMN missing_weight REAL')
        dest.execute('ALTER TABLE monthly ADD COLUMN return_coverage REAL')
        dest.execute('''CREATE TABLE factor_groups(factor_id TEXT,research_month TEXT,split TEXT,
            groups_json TEXT,PRIMARY KEY(factor_id,research_month)) WITHOUT ROWID''')
        kinds=['analyst_core','analyst_partial','baseline','baseline_on_joint','eps_light','joint',
               *['group_'+x for x in context.rules['combination']['core_groups']]]
        prev={(kind,cost):{} for kind in kinds for cost in costs}
        month_split=src.execute('''SELECT s.research_month,min(u.sample_split_'''+usable+'''),max(u.sample_split_'''+usable+''')
            FROM combo.scores s JOIN lib.feature_library u USING(stock_code,research_month)
            GROUP BY s.research_month ORDER BY s.research_month''').fetchall()
        last_split=None;rows=0
        for month_number,(month,low,high) in enumerate(month_split,1):
            print(f'回测进度：{month_number}/{len(month_split)} {month}',flush=True)
            if low!=high:raise ValueError('同一信号月出现多个样本分段')
            if low!=last_split:
                prev={(kind,cost):{} for kind in kinds for cost in costs}
            last_split=low
            per_kind={kind:{} for kind in kinds}
            for code,kind,score in src.execute('SELECT stock_code,kind,score FROM combo.scores WHERE research_month=?',(month,)):
                per_kind[kind][code]=score
            execution={code:status for code,status in src.execute('''SELECT stock_code,tradability_status
                FROM execution.rows WHERE research_month=?''',(month,))}
            label_rows={code:(value,bool(usable_flag),reason,bool(cross)) for code,value,usable_flag,reason,cross in src.execute(f'''
                SELECT stock_code,forward_return_1m,return_usable_{usable}_1m,return_missing_reason_1m,
                    return_cross_{usable}_1m
                FROM label.rows WHERE research_month=?''',(month,))}
            # The formal label already compounds the frozen daily returns over the
            # exact execution window. Reuse a complete numeric label only when its
            # reason and split boundary independently agree; never infer delisting
            # or suspended-session returns from endpoint prices.
            recovered={code for code,(value,available,reason,cross) in label_rows.items()
                       if not available and not cross and reason=='complete'
                       and value is not None and isfinite(value)}
            returns={code:value if available or code in recovered else None
                     for code,(value,available,_,_) in label_rows.items()}
            if recovered:print(f'收益标签复核：{month} 恢复 {len(recovered)} 条完整日收益窗口',flush=True)
            for kind in kinds:
                for cost in costs:
                    key=(kind,cost)
                    result=rebalance_month(per_kind[kind],prev[key],execution,returns,
                        fraction=rules['top_fraction'],one_way_bps=cost)
                    if any(label_rows.get(code,(None,False,None,False))[3] for code in result['weights']):
                        result.update(status='cross_split_label_excluded',gross_return=None,
                                      net_return=None,next_weights=None)
                        result.setdefault('risk',{}).update(missing_held_return_count=0,
                            missing_weight=None,return_coverage=None)
                    risk=result.get('risk',{})
                    if result.get('next_weights') is not None:prev[key]=result['next_weights']
                    else:prev[key]={}  # Undefined full-month return cannot seed later weights.
                    dest.execute('INSERT INTO monthly(research_month,split,kind,cost_bps,status,selected_count,holding_count,assumed_fill_count,blocked_buy_count,blocked_sell_count,unknown_execution_count,missing_return_count,buy_fraction,sell_fraction,half_total_turnover,cost_fraction,gross_return,net_return,observed_case_return,observed_case_count) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                        (month,low,kind,cost,result['status'],len(result['selected']),len(result['weights']),
                         risk.get('assumed_fill_count',0),risk.get('blocked_buy_count',0),risk.get('blocked_sell_count',0),
                         risk.get('unknown_execution_count',0),risk.get('missing_held_return_count',0),
                         result.get('buy_fraction'),result.get('sell_fraction'),result.get('half_total_turnover'),
                         result.get('cost_fraction'),result.get('gross_return'),result.get('net_return'),None,None))
                    dest.execute('UPDATE monthly SET missing_weight=?,return_coverage=? WHERE research_month=? AND kind=? AND cost_bps=?',
                                 (risk.get('missing_weight'),risk.get('return_coverage'),month,kind,cost))
                    if cost==base_cost:
                        decisions=[(month,kind,code,int(code in result['selected']),result['weights'].get(code,0),
                            execution.get(code),int(label_rows.get(code,(None,False,None))[1]),
                            label_rows.get(code,(None,False,'no_label_row'))[2])
                            for code in set(result['selected'])|set(result['weights'])]
                        dest.executemany('INSERT INTO decisions VALUES(?,?,?,?,?,?,?,?)',decisions)
                    rows+=1
            dest.commit()
        # Fixed-universe equal-weight benchmarks. Unavailable labels remain explicit;
        # observed-case means are separate diagnostics, never presented as executable NAV.
        for month,split,_ in month_split:
            for name,condition in [('s0_equal','u.universe_eligible=1'),('s6_equal','f.S6=1')]:
                query=f'''SELECT l.forward_return_1m,l.return_usable_{usable}_1m,
                    l.return_cross_{usable}_1m FROM lib.feature_library u
                    JOIN label.rows l USING(stock_code,research_month)
                    JOIN lib.sample_flags f USING(stock_code,research_month)
                    WHERE u.research_month=? AND {condition}'''
                values=src.execute(query,(month,)).fetchall()
                total=len(values);valid=[x for x,ok,_ in values if ok and x is not None]
                missing=total-len(valid)
                cross=any(bool(item[2]) for item in values)
                observed=sum(valid)/len(valid) if valid else None
                estimate=observed if not cross else None
                dest.execute('INSERT INTO monthly(research_month,split,kind,cost_bps,status,selected_count,holding_count,assumed_fill_count,blocked_buy_count,blocked_sell_count,unknown_execution_count,missing_return_count,buy_fraction,sell_fraction,half_total_turnover,cost_fraction,gross_return,net_return,observed_case_return,observed_case_count) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                    (month,split,name,0,'cross_split_label_excluded' if cross else
                     ('estimated_missing_holdings' if missing and valid else 'complete' if valid else 'unestimable_month'),
                     total,total,0,0,0,0,0 if cross else missing,0,0,0,0,estimate,estimate,observed,len(valid)))
                dest.execute('UPDATE monthly SET missing_weight=?,return_coverage=? WHERE research_month=? AND kind=? AND cost_bps=0',
                             (None if cross else missing/total if total else None,
                              None if cross else len(valid)/total if total else None,month,name))
                rows+=1
        dest.commit()
        print('分组收益进度：使用既有预处理缓存，仅重算分组月收益；不重算 IC',flush=True)
        group_rows=0
        for factor,month,split in src.execute('''SELECT p.factor_id,p.research_month,
                min(u.sample_split_'''+usable+''') FROM prep.signals p
                JOIN lib.feature_library u USING(stock_code,research_month)
                GROUP BY p.factor_id,p.research_month ORDER BY p.factor_id,p.research_month'''):
            observations=src.execute(f'''SELECT p.raw,l.forward_return_1m,
                l.return_usable_{usable}_1m,l.return_cross_{usable}_1m
                FROM prep.signals p LEFT JOIN label.rows l USING(stock_code,research_month)
                WHERE p.factor_id=? AND p.research_month=? ORDER BY p.stock_code''',(factor,month)).fetchall()
            if any(bool(r[3]) for r in observations):
                future=np.full(len(observations),np.nan)
            else:
                future=np.array([r[1] if r[2] and r[1] is not None else np.nan
                                 for r in observations],dtype=float)
            values=np.array([r[0] if r[0] is not None else np.nan for r in observations],dtype=float)
            result=group_returns_with_missing(values,future,context.rules['evaluation']['groups'])
            dest.execute('INSERT INTO factor_groups VALUES(?,?,?,?)',
                         (factor,month,split,json.dumps(result,ensure_ascii=False)))
            group_rows+=1
            if group_rows%250==0:print(f'分组收益进度：{group_rows} 个因子月',flush=True)
        dest.commit()
    context.publish(stage,{'rows':rows,'factor_group_months':group_rows,'base_cost_bps':base_cost,'cost_sensitivity_bps':costs,
        'benchmark_policy':'fixed signal-side equal-weight membership; observed-member mean estimates sparse missing returns',
        'fill_assumption':'observed next-reference close; actual fill unconfirmed',
        'missing_policy':'observed-holding weighted mean for small gaps; undefined whole months remain null'})
    return output
