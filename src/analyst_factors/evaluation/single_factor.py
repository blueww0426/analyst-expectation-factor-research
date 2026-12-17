"""Monthly cross-sectional IC and theoretical equal-weight factor groups."""

from math import erfc,sqrt
import numpy as np

from analyst_factors.preprocessing.monthly import average_percentile_ranks


def correlation(x: np.ndarray, y: np.ndarray) -> float | None:
    """Pearson correlation on already paired finite rows."""
    if len(x)<3 or np.std(x)==0 or np.std(y)==0:return None
    return float(np.corrcoef(x,y)[0,1])


def monthly_ic(raw: np.ndarray, score: np.ndarray, future: np.ndarray, minimum: int) -> dict:
    """Compute Pearson on configured score and Spearman on raw tied values."""
    valid=np.isfinite(raw)&np.isfinite(score)&np.isfinite(future)
    n=int(valid.sum())
    if n<minimum:return {'n':n,'ic':None,'rank_ic':None}
    x,y,z=raw[valid],score[valid],future[valid]
    return {'n':n,'ic':correlation(y,z),
            'rank_ic':correlation(average_percentile_ranks(x),average_percentile_ranks(z))}


def group_returns(values: np.ndarray, future: np.ndarray, groups: int=5) -> dict:
    """Use distinct quantile boundaries so identical factor values never split."""
    if groups<2:raise ValueError('至少需要两个分组')
    valid=np.isfinite(values)&np.isfinite(future)
    x,y=values[valid],future[valid]
    if len(x)<groups:return {'actual_groups':0,'returns':[],'counts':[],'long_short':None}
    edges=np.unique(np.quantile(x,np.arange(1,groups)/groups))
    label=np.searchsorted(edges,x,side='left')
    count=len(edges)+1
    returns=[float(y[label==g].mean()) if np.any(label==g) else None for g in range(count)]
    sizes=[int(np.count_nonzero(label==g)) for g in range(count)]
    active=[i for i,v in enumerate(returns) if v is not None]
    spread=returns[active[-1]]-returns[active[0]] if len(active)>=2 else None
    return {'actual_groups':len(active),'returns':returns,'counts':sizes,'long_short':spread}


def group_returns_with_missing(values: np.ndarray, future: np.ndarray, groups: int=5) -> dict:
    """Fix group membership on signals, then estimate sparse missing labels in each group."""
    valid=np.isfinite(values)
    x,y=values[valid],future[valid]
    if len(x)<groups:return {'actual_groups':0,'returns':[],'counts':[],'missing_counts':[],
                               'coverages':[],'long_short':None}
    edges=np.unique(np.quantile(x,np.arange(1,groups)/groups))
    label=np.searchsorted(edges,x,side='left')
    count=len(edges)+1
    returns=[];sizes=[];missing=[];coverages=[]
    for group in range(count):
        subset=y[label==group];n=len(subset);observed=subset[np.isfinite(subset)]
        sizes.append(n);missing.append(n-len(observed))
        coverages.append(len(observed)/n if n else None)
        returns.append(float(np.mean(observed)) if len(observed) else None)
    active=[i for i,v in enumerate(returns) if v is not None]
    spread=returns[active[-1]]-returns[active[0]] if len(active)>=2 else None
    return {'actual_groups':sum(n>0 for n in sizes),'returns':returns,'counts':sizes,
            'missing_counts':missing,'coverages':coverages,'long_short':spread}


def hac_mean(month_values: dict[str,float | None], *, lag: int) -> dict:
    """Newey–West mean SE on calendar-spaced monthly observations, normal p-value."""
    if lag<0:raise ValueError('HAC滞后不能为负')
    if not month_values:return {'n':0,'mean':None,'se':None,'z':None,'p_two_sided_normal':None}
    months=sorted(month_values)
    first=int(months[0][:4])*12+int(months[0][5:])
    last=int(months[-1][:4])*12+int(months[-1][5:])
    series=np.full(last-first+1,np.nan)
    for month,value in month_values.items():
        if value is not None and np.isfinite(value):series[int(month[:4])*12+int(month[5:])-first]=value
    valid=np.isfinite(series);n=int(valid.sum())
    if n<3:return {'n':n,'mean':float(np.nanmean(series)) if n else None,'se':None,'z':None,'p_two_sided_normal':None}
    center=float(np.nanmean(series));demeaned=series-center
    long_var=float(np.nansum(demeaned[valid]**2)/n)
    for k in range(1,min(lag,len(series)-1)+1):
        mask=valid[k:]&valid[:-k]
        if np.any(mask):long_var+=2*(1-k/(lag+1))*float(np.sum(demeaned[k:][mask]*demeaned[:-k][mask])/n)
    se=sqrt(max(long_var,0)/n)
    z=center/se if se>0 else None
    return {'n':n,'mean':center,'se':se,'z':z,
            'p_two_sided_normal':erfc(abs(z)/sqrt(2)) if z is not None else None,
            'hac_lag':lag}


def summarize_ic(monthly: list[dict], *, lag: int) -> dict:
    """Report unannualized ICIR and HAC uncertainty on monthly equal-weight ICs."""
    result={}
    for metric in ('ic','rank_ic'):
        values=[r[metric] for r in monthly if r.get(metric) is not None]
        n=len(values);sd=float(np.std(values,ddof=1)) if n>1 else None
        result[metric]={'n_months':n,'mean':float(np.mean(values)) if n else None,'sd':sd,
                        'icir_unannualized':float(np.mean(values)/sd) if sd and sd>0 else None,
                        'positive_fraction':sum(x>0 for x in values)/n if n else None,
                        'hac':hac_mean({r['research_month']:r.get(metric) for r in monthly},lag=lag)}
    return result
