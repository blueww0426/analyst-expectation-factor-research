"""Read frozen monthly features and cache same-month transforms."""

from contextlib import closing
import sqlite3

from analyst_factors.factors.registry import ALL
from analyst_factors.research_pipeline.storage import ResearchContext,attach
from .monthly import transform_month


def run(context:ResearchContext):
    """Produce signal-side raw, standardized, ranked and neutralized values."""
    stage='factor-preprocessing'
    if context.cache_valid(stage):return context.output(stage)
    output=context.prepare_output(stage)
    rules=context.rules['preprocessing'];where,args=context.month_filter()
    with closing(sqlite3.connect(output,uri=True)) as dest,closing(sqlite3.connect(':memory:',uri=True)) as src:
        attach(src,'lib',context.library)
        dest.execute('''CREATE TABLE signals(stock_code TEXT NOT NULL,research_month TEXT NOT NULL,
            factor_id TEXT NOT NULL,raw REAL,represented REAL,winsor_z REAL,rank_pct REAL,
            rank_z REAL,neutral_z REAL,primary_score REAL,primary_method TEXT,status TEXT,
            PRIMARY KEY(stock_code,research_month,factor_id)) WITHOUT ROWID''')
        months=[x[0] for x in src.execute(f'''SELECT DISTINCT research_month FROM lib.feature_library
            WHERE {where} AND universe_eligible=1 AND research_date_eligible=1 ORDER BY 1''',args)]
        if context.debug:months=months[:context.rules['debug']['max_months']]
        inserted=0
        for month in months:
            query='''SELECT stock_code,industry_code,BF01,'''+','.join(ALL)+''' FROM lib.feature_library
                     WHERE research_month=? AND universe_eligible=1 AND research_date_eligible=1
                     ORDER BY stock_code'''
            if context.debug:query+=f" LIMIT {int(context.rules['debug']['max_stocks_per_month'])}"
            rows=src.execute(query,(month,)).fetchall()
            if not rows:continue
            codes=[r[0] for r in rows];industries=[r[1] for r in rows];caps=[r[2] for r in rows]
            for column,factor in enumerate(ALL,start=3):
                output_rows=transform_month([r[column] for r in rows],industries,caps,
                    lower=rules['winsor_lower'],upper=rules['winsor_upper'],
                    min_count=rules['min_cross_section'],min_industry=rules['small_industry_min'],
                    zero_heavy=factor in rules['zero_heavy'],log_count=factor in rules['log_count'])
                method='rank_z' if factor in rules['zero_heavy'] else 'winsor_z'
                batch=[]
                for code,record in zip(codes,output_rows,strict=True):
                    if record['raw'] is None:continue
                    batch.append((code,month,factor,*[record[k] for k in ('raw','represented','winsor_z','rank_pct','rank_z','neutral_z')],
                                  record[method],method,record['status']))
                dest.executemany('INSERT INTO signals VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',batch)
                inserted+=len(batch)
            dest.commit()
        dest.execute('CREATE INDEX signals_factor_month ON signals(factor_id,research_month)')
        dest.commit()
    context.publish(stage,{'rows':inserted,'months':len(months),'factors':list(ALL),
        'note':'仅信号侧；缺失保留在原始因子库，未全局填零'})
    return output
