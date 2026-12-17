"""Summarize cached research backtests and frozen index price benchmarks."""

from collections import defaultdict
from contextlib import closing
import json,sqlite3
from math import prod

from analyst_factors.data.index_benchmark import index_execution_return,index_names,load_index_returns
from analyst_factors.data.panel_clock import sample_split,shift_month
from analyst_factors.data.panel_storage import write_json
from analyst_factors.research_pipeline.storage import ResearchContext,attach
from .metrics import performance


def run(context:ResearchContext):
    """Use matched next-close months and disclose index versus dividend-return basis."""
    stage='performance'
    if context.cache_valid(stage):return context.output(stage)
    if not context.cache_valid('backtest'):raise ValueError('先运行 backtest')
    output=context.prepare_output(stage)
    config=context.rules['indices'];scheme=context.scheme
    projection=json.loads(context.projection.read_text(encoding='utf8'))
    sessions=projection['sessions']
    daily=load_index_returns(context.project,config['source_glob'],config['codes'],config['scale_to_decimal'])
    names=index_names(context.project,config['source_glob'],config['codes'])
    with closing(sqlite3.connect(':memory:',uri=True)) as src:
        attach(src,'bt',context.output('backtest'))
        attach(src,'ex',context.execution)
        attach(src,'lib',context.library)
        exec_dates={}
        for month,lo,hi in src.execute('''SELECT research_month,min(execution_date),max(execution_date)
            FROM ex.rows GROUP BY research_month'''):
            if lo!=hi:raise ValueError(f'执行日同月不一致：{month}')
            exec_dates[month]=lo
        signals={month:day for month,day in src.execute('''SELECT research_month,min(signal_date)
            FROM lib.feature_library GROUP BY research_month''')}
        month_rows=[dict(zip(('research_month','split','kind','cost_bps','status','selected_count','holding_count',
            'assumed_fill_count','blocked_buy_count','blocked_sell_count','unknown_execution_count',
            'missing_return_count','buy_fraction','sell_fraction','half_total_turnover','cost_fraction',
            'gross_return','net_return','observed_case_return','observed_case_count',
            'missing_weight','return_coverage'),row))
            for row in src.execute('SELECT * FROM bt.monthly ORDER BY research_month,kind,cost_bps')]
    splits=context.config['panel_build'][scheme]
    periods=sorted({(r['research_month'],r['split']) for r in month_rows})
    index_monthly=[]
    for month,split in periods:
        start=exec_dates.get(month);end=exec_dates.get(shift_month(month,1))
        same_split=bool(end and sample_split(signals[month],splits)==sample_split(end,splits))
        for code in config['codes']:
            value=index_execution_return(daily[code],sessions,start,end) if start and end and same_split else None
            index_monthly.append({'research_month':month,'split':split,'index_code':code,
                'index_name':names.get(code,'name_unverified'),'price_return':value,
                'clock':'next_reference_session_close_to_next_execution_close'})
    by_index={(r['research_month'],r['index_code']):r['price_return'] for r in index_monthly}
    grouped=defaultdict(list)
    for row in month_rows:grouped[(row['kind'],row['cost_bps'],row['split'])].append(row)
    metrics={}
    for (kind,cost,split),rows in grouped.items():
        rows.sort(key=lambda x:x['research_month'])
        net=[x['net_return'] for x in rows];gross=[x['gross_return'] for x in rows]
        market=[by_index.get((x['research_month'],'000985')) for x in rows]
        key=f'{kind}:{cost:g}:{split}'
        years=defaultdict(list)
        for row in rows:years[row['research_month'][:4]].append(row['net_return'])
        yearly={year:(None if any(x is None for x in values) else
                      prod(1+x for x in values)-1) for year,values in years.items()}
        observed_turnover=[x['half_total_turnover'] for x in rows if x['half_total_turnover'] is not None]
        metrics[key]={'net':performance(net,market,risk_free_annual=0),
            'gross':performance(gross,market,risk_free_annual=0),
            'calendar_year_net_returns':yearly,
            'mean_half_total_turnover':sum(observed_turnover)/len(observed_turnover) if observed_turnover else None,
            'turnover_unavailable_months':len(rows)-len(observed_turnover),
            'mean_holdings':sum(x['holding_count'] for x in rows)/len(rows),
            'incomplete_signal_months':sum(x['net_return'] is None for x in rows),
            'blocked_buy_sum':sum(x['blocked_buy_count'] for x in rows),
            'blocked_sell_sum':sum(x['blocked_sell_count'] for x in rows),
            'unknown_execution_sum':sum(x['unknown_execution_count'] for x in rows),
            'missing_return_sum':sum(x['missing_return_count'] for x in rows)}
        metrics[key]['estimated_missing_months']=sum(x['status']=='estimated_missing_holdings' for x in rows)
        metrics[key]['missing_weight_sum']=sum(x['missing_weight'] or 0 for x in rows)
        metrics[key]['mean_return_coverage']=(sum(x['return_coverage'] for x in rows if x['return_coverage'] is not None)/
            sum(x['return_coverage'] is not None for x in rows) if any(x['return_coverage'] is not None for x in rows) else None)
    for code in config['codes']:
        for split in sorted({r['split'] for r in index_monthly}):
            rows=[r for r in index_monthly if r['index_code']==code and r['split']==split]
            metrics[f'index_{code}:{split}']=performance([r['price_return'] for r in rows],risk_free_annual=0)
    result={'run_id':context.run_id,'period':context.period,'training_scheme':scheme,
        'return_basis':{'stocks':'TRD_Dalyr Dretwd dividend-reinvestment total return',
            'indices':'IDX_Idxtrd Idxtrd08 price return converted from percent to decimal',
            'clock':'next reference session close to next monthly execution close',
            'risk_free_annual':0,'annualization_months':12,
            'missing_holding_return':'observed holding weighted mean; theoretical research estimate with selection bias risk',
            'strict_equal_weight':'requires all selected forward returns; observed_case_return is diagnostic only',
            'trade_cost':'one-way bps times buy fraction plus sell fraction'},
        'monthly':month_rows,'index_monthly':index_monthly,'metrics':metrics}
    write_json(output,result)
    context.publish(stage,{'metrics_count':len(metrics),'index_codes':config['codes'],
        'index_names_from_frozen_export':names})
    return output
