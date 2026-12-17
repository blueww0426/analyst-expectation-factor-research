"""Cache single-factor monthly IC, rank IC and theoretical group returns."""

from collections import defaultdict
from contextlib import closing
import json
import sqlite3
import numpy as np

from analyst_factors.factors.registry import ALL
from analyst_factors.data.panel_storage import write_json
from analyst_factors.research_pipeline.storage import ResearchContext,attach
from .single_factor import group_returns,monthly_ic,summarize_ic


def _finish(dest,records,minimum,groups,eligible):
    if not records:return None
    factor,month,horizon,split=records[0][:4]
    raw=np.array([r[4] if r[4] is not None else np.nan for r in records],dtype=float)
    score=np.array([r[5] if r[5] is not None else np.nan for r in records],dtype=float)
    future=np.array([r[6] if r[7] and r[6] is not None else np.nan for r in records],dtype=float)
    ic=monthly_ic(raw,score,future,minimum)
    grouping=group_returns(raw,future,groups)
    dest.execute('INSERT INTO monthly VALUES(?,?,?,?,?,?,?,?,?,?,?)',
        (factor,month,horizon,split,ic['n'],ic['ic'],ic['rank_ic'],grouping['actual_groups'],
         json.dumps(grouping,ensure_ascii=False),len(records),eligible.get(month)))
    return {'research_month':month,'ic':ic['ic'],'rank_ic':ic['rank_ic'],
            'n_pair':ic['n'],'factor_available':len(records),'base_eligible':eligible.get(month,0)}


def run(context:ResearchContext):
    """Use isolated label values only here; honor official split-usable flags."""
    stage='factor-evaluation'
    if context.cache_valid(stage):return context.output(stage)
    if not context.cache_valid('factor-preprocessing'):raise ValueError('请先运行 factor-preprocessing')
    output=context.prepare_output(stage)
    rules=context.rules['evaluation'];usable='main' if context.scheme=='main' else 'extended'
    where,args=context.month_filter()
    with closing(sqlite3.connect(':memory:',uri=True)) as src,closing(sqlite3.connect(output)) as dest:
        attach(src,'prep',context.output('factor-preprocessing'))
        attach(src,'lib',context.library)
        attach(src,'label',context.labels)
        dest.execute('''CREATE TABLE monthly(factor_id TEXT,research_month TEXT,horizon INTEGER,split TEXT,
            n_pair INTEGER,ic REAL,rank_ic REAL,actual_groups INTEGER,groups_json TEXT,
            factor_available INTEGER,base_eligible INTEGER,
            PRIMARY KEY(factor_id,research_month,horizon)) WITHOUT ROWID''')
        dest.execute('CREATE TABLE summary(name TEXT PRIMARY KEY,value_json TEXT)')
        eligible=dict(src.execute(f'''SELECT research_month,count(*) FROM lib.feature_library
            WHERE {where} AND universe_eligible=1 AND research_date_eligible=1 GROUP BY 1''',args))
        series=defaultdict(list);count=0
        for horizon in rules['horizons']:
            if horizon not in (1,3,6):raise ValueError('仅支持已验收的1/3/6月标签')
            query=f'''SELECT p.factor_id,p.research_month,?,u.sample_split_{usable},p.raw,p.primary_score,
                l.forward_return_{horizon}m,l.return_usable_{usable}_{horizon}m
                FROM prep.signals p JOIN lib.feature_library u USING(stock_code,research_month)
                LEFT JOIN label.rows l USING(stock_code,research_month)
                ORDER BY p.factor_id,p.research_month,p.stock_code'''
            current=[];key=None
            for row in src.execute(query,(horizon,)):
                new=row[:2]
                if key is not None and new!=key:
                    item=_finish(dest,current,rules['minimum_cross_section'],rules['groups'],eligible)
                    if item:series[(current[0][0],horizon,current[0][3])].append(item);count+=1
                    current=[]
                current.append(row);key=new
            if current:
                item=_finish(dest,current,rules['minimum_cross_section'],rules['groups'],eligible)
                if item:series[(current[0][0],horizon,current[0][3])].append(item);count+=1
            dest.commit()
        summary_output={}
        for (factor,horizon,split),items in series.items():
            result=summarize_ic(items,lag=max(rules['hac_min_lag'],horizon-1))
            base=sum(x['base_eligible'] for x in items)
            paired=sum(x['n_pair'] for x in items)
            result['coverage']={'paired_rows':paired,'factor_available_rows':sum(x['factor_available'] for x in items),
                                'base_eligible_rows':base,'paired_fraction':paired/base if base else None}
            key=f'{factor}:{horizon}:{split}'
            summary_output[key]=result
            dest.execute('INSERT INTO summary VALUES(?,?)',(key,json.dumps(result,ensure_ascii=False)))
        dest.commit()
    write_json(context.folder/'evaluation_summary.json',summary_output)
    context.publish(stage,{'monthly_factor_horizon_rows':count,'horizons':rules['horizons'],
        'icir':'monthly mean / monthly sample SD, not annualized',
        'overlapping_horizons':'3m/6m for predictive horizon only; no investable compounding'})
    return output
