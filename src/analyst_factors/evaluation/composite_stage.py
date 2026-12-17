"""Evaluate cached composite scores without recalculating single-factor IC or backtests."""

from collections import defaultdict
from contextlib import closing
import json
import sqlite3

import numpy as np

from analyst_factors.research_pipeline.storage import ResearchContext, attach
from .single_factor import correlation, group_returns_with_missing, monthly_ic, summarize_ic


KINDS=('group_level','group_revision','group_dispersion','group_attention',
       'analyst_core','baseline','baseline_on_joint','joint')


def evaluate_rows(rows:list[tuple], minimum:int, groups:int) -> tuple[dict,dict]:
    """Return predictive statistics and fixed-membership group returns for one month."""
    scores=np.array([r[1] if r[1] is not None else np.nan for r in rows],dtype=float)
    returns=np.array([r[2] if r[3] and r[2] is not None else np.nan for r in rows],dtype=float)
    cross=any(bool(r[4]) for r in rows)
    ic=monthly_ic(scores,scores,returns,minimum)
    grouping=group_returns_with_missing(scores,
        np.full(len(rows),np.nan) if cross else returns,groups)
    n_signal=int(np.isfinite(scores).sum())
    n_return=int(np.count_nonzero(np.isfinite(scores)&np.isfinite(returns)))
    audit={'signal_count':n_signal,'paired_count':n_return,
           'coverage':n_return/n_signal if n_signal else None,
           'cross_split_excluded':cross,
           'missing_count':n_signal-n_return if not cross else 0}
    return {'ic':ic,'groups':grouping},audit


def run(context:ResearchContext):
    """Build 1/3/6 month composite diagnostics from existing score and label partitions."""
    stage='composite-evaluation'
    if context.cache_valid(stage):return context.output(stage)
    if not context.cache_valid('factor-combination'):raise ValueError('先运行 factor-combination')
    output=context.prepare_output(stage)
    rules=context.rules['evaluation'];scheme=context.scheme
    with closing(sqlite3.connect(':memory:',uri=True)) as src,closing(sqlite3.connect(output)) as dest:
        attach(src,'combo',context.output('factor-combination'))
        attach(src,'label',context.labels)
        attach(src,'lib',context.library)
        dest.execute('''CREATE TABLE monthly(kind TEXT,research_month TEXT,horizon INTEGER,split TEXT,
            n_signal INTEGER,n_pair INTEGER,coverage REAL,cross_split_excluded INTEGER,
            missing_count INTEGER,ic REAL,rank_ic REAL,groups_json TEXT,
            PRIMARY KEY(kind,research_month,horizon)) WITHOUT ROWID''')
        dest.execute('CREATE TABLE summary(name TEXT PRIMARY KEY,value_json TEXT)')
        dest.execute('''CREATE TABLE group_correlation(research_month TEXT,split TEXT,
            left_kind TEXT,right_kind TEXT,n_pair INTEGER,pearson REAL,rank_ic REAL,
            PRIMARY KEY(research_month,left_kind,right_kind)) WITHOUT ROWID''')
        series=defaultdict(list);months=0
        for horizon in rules['horizons']:
            if horizon not in (1,3,6):raise ValueError('仅支持已有的1/3/6个月标签')
            for kind in KINDS:
                query=f'''SELECT s.research_month,s.score,l.forward_return_{horizon}m,
                    l.return_usable_{scheme}_{horizon}m,l.return_cross_{scheme}_{horizon}m,
                    u.sample_split_{scheme}
                    FROM combo.scores s JOIN lib.feature_library u USING(stock_code,research_month)
                    LEFT JOIN label.rows l USING(stock_code,research_month)
                    WHERE s.kind=? AND s.score IS NOT NULL
                    ORDER BY s.research_month,s.stock_code'''
                current=[];current_month=None
                def flush():
                    nonlocal months
                    if not current:return
                    month=current_month;split=current[0][5]
                    if any(r[5]!=split for r in current):raise ValueError('合成得分月内样本分段不一致')
                    result,audit=evaluate_rows(current,rules['minimum_cross_section'],rules['groups'])
                    ic=result['ic']
                    dest.execute('INSERT INTO monthly VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',
                        (kind,month,horizon,split,audit['signal_count'],audit['paired_count'],
                         audit['coverage'],int(audit['cross_split_excluded']),audit['missing_count'],
                         ic['ic'],ic['rank_ic'],json.dumps(result['groups'],ensure_ascii=False)))
                    series[(kind,horizon,split)].append({'research_month':month,'ic':ic['ic'],
                        'rank_ic':ic['rank_ic'],'n_pair':ic['n'],'signal_count':audit['signal_count']})
                    months+=1
                    if months%250==0:print(f'综合因子评价进度：{months} 个组合月窗口',flush=True)
                for row in src.execute(query,(kind,)):
                    if current_month is not None and row[0]!=current_month:
                        flush();current=[]
                    current.append(row);current_month=row[0]
                flush()
                dest.commit()
                print(f'综合因子评价：{kind}，未来{horizon}个月完成',flush=True)
        for (kind,horizon,split),items in series.items():
            summary=summarize_ic(items,lag=max(rules['hac_min_lag'],horizon-1))
            signal=sum(item['signal_count'] for item in items)
            paired=sum(item['n_pair'] for item in items)
            summary['coverage']={'signal_rows':signal,'paired_rows':paired,
                                 'paired_fraction':paired/signal if signal else None}
            dest.execute('INSERT INTO summary VALUES(?,?)',
                (f'{kind}:{horizon}:{split}',json.dumps(summary,ensure_ascii=False)))
        # Same-month common-pool comparison is checked before plotting or interpretation.
        mismatch=src.execute('''SELECT count(*) FROM
          (SELECT stock_code,research_month FROM combo.scores WHERE kind='joint' AND score IS NOT NULL
           EXCEPT SELECT stock_code,research_month FROM combo.scores
           WHERE kind='baseline_on_joint' AND score IS NOT NULL)''').fetchone()[0]
        reverse=src.execute('''SELECT count(*) FROM
          (SELECT stock_code,research_month FROM combo.scores WHERE kind='baseline_on_joint' AND score IS NOT NULL
           EXCEPT SELECT stock_code,research_month FROM combo.scores
           WHERE kind='joint' AND score IS NOT NULL)''').fetchone()[0]
        if mismatch or reverse:raise ValueError('Joint 与 BF on Joint 的共同股票池不一致')
        groups=KINDS[:4]
        from analyst_factors.preprocessing.monthly import average_percentile_ranks
        for left_pos,left in enumerate(groups):
            for right in groups[left_pos+1:]:
                query=f'''SELECT a.research_month,u.sample_split_{scheme},a.score,b.score
                    FROM combo.scores a JOIN combo.scores b USING(stock_code,research_month)
                    JOIN lib.feature_library u USING(stock_code,research_month)
                    WHERE a.kind=? AND b.kind=? AND a.score IS NOT NULL AND b.score IS NOT NULL
                    ORDER BY a.research_month'''
                by_month=defaultdict(list)
                for month,split,x,y in src.execute(query,(left,right)):
                    by_month[(month,split)].append((x,y))
                for (month,split),pairs in by_month.items():
                    x=np.array([p[0] for p in pairs]);y=np.array([p[1] for p in pairs])
                    dest.execute('INSERT INTO group_correlation VALUES(?,?,?,?,?,?,?)',
                        (month,split,left,right,len(pairs),correlation(x,y),
                         correlation(average_percentile_ranks(x),average_percentile_ranks(y))))
        dest.commit()
    context.publish(stage,{'kinds':KINDS,'horizons':rules['horizons'],
        'monthly_rows':months,'comparison':'joint and baseline_on_joint exact shared score universe',
        'missing_policy':'observed-member group mean; cross-split labels excluded'})
    return output
