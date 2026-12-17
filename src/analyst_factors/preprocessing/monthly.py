"""Deterministic within-month factor transforms, including average tied ranks."""

from collections import Counter
import math
import numpy as np


def average_percentile_ranks(values: np.ndarray) -> np.ndarray:
    """Return average percentile ranks in [0,1], preserving exact ties."""
    n=len(values)
    if n==0: return np.empty(0)
    unique,inverse,counts=np.unique(values,return_inverse=True,return_counts=True)
    starts=np.cumsum(counts)-counts
    average=(2*starts+counts-1)/2
    return (average[inverse]/(n-1)) if n>1 else np.full(1,.5)


def standardize(values: np.ndarray) -> np.ndarray | None:
    """Population cross-sectional z-score; return None for degenerate data."""
    if len(values)<2 or not np.isfinite(values).all(): return None
    sd=float(np.std(values,ddof=0))
    return (values-float(np.mean(values)))/sd if sd>0 and np.isfinite(sd) else None


def winsorize(values: np.ndarray, lower: float, upper: float) -> tuple[np.ndarray,bool]:
    """Clip within the current month; equal quantile edges leave values intact."""
    if not 0<=lower<upper<=1: raise ValueError('缩尾分位数无效')
    lo,hi=np.quantile(values,[lower,upper])
    return (np.clip(values,lo,hi),True) if lo<hi else (values.copy(),False)


def neutralize(values: np.ndarray, industries: list[str | None], log_caps: np.ndarray,
               *, min_industry: int=10, use_industry: bool=True, use_cap: bool=True) -> np.ndarray:
    """Residualize on same-month industry dummies and log size; missing rows stay NaN."""
    n=len(values)
    if len(industries)!=n or len(log_caps)!=n: raise ValueError('中性化输入长度不一致')
    valid=np.isfinite(values)
    if use_industry: valid &= np.array([bool(x) for x in industries],dtype=bool)
    if use_cap: valid &= np.isfinite(log_caps)
    result=np.full(n,np.nan)
    if valid.sum()<max(3,min_industry): return result
    names=[str(industries[i]) for i in np.flatnonzero(valid)]
    counts=Counter(names)
    groups=[name if counts[name]>=min_industry else 'OTHER' for name in names]
    categories=sorted(set(groups)) if use_industry else []
    columns=[np.ones(valid.sum())]
    if use_cap:
        cap=log_caps[valid];cap_sd=np.std(cap)
        if cap_sd>0:columns.append((cap-cap.mean())/cap_sd)
    # Omit one category to keep the dummy design full rank with an intercept.
    columns.extend(np.array([group==category for group in groups],dtype=float) for category in categories[1:])
    matrix=np.column_stack(columns)
    if matrix.shape[0]<=matrix.shape[1] or np.linalg.matrix_rank(matrix)<matrix.shape[1]:return result
    fit=np.linalg.lstsq(matrix,values[valid],rcond=None)[0]
    residual=values[valid]-matrix@fit
    scaled=standardize(residual)
    if scaled is not None: result[valid]=scaled
    return result


def transform_month(values: list[float | None], industries: list[str | None], log_caps: list[float | None],
                    *, lower: float, upper: float, min_count: int, min_industry: int,
                    zero_heavy: bool, log_count: bool) -> list[dict]:
    """Build raw, represented, winsor-z, rank and neutralized forms without filling NULLs."""
    if not (len(values)==len(industries)==len(log_caps)):raise ValueError('因子截面长度不一致')
    output=[{'raw':v,'represented':None,'winsor_z':None,'rank_pct':None,'rank_z':None,
             'neutral_z':None,'status':'missing' if v is None else 'valid'} for v in values]
    indices=[i for i,v in enumerate(values) if v is not None and math.isfinite(float(v)) and (not log_count or v>=0)]
    if len(indices)<min_count:
        for i in indices:output[i]['status']='insufficient_cross_section'
        return output
    raw=np.array([float(values[i]) for i in indices],dtype=float)
    represented=np.log1p(raw) if log_count else raw
    clipped,clipped_flag=winsorize(represented,lower,upper)
    z=standardize(clipped)
    pct=average_percentile_ranks(raw)
    ranked=standardize(pct)
    primary=ranked if zero_heavy else z
    cap=np.array([float(log_caps[i]) if log_caps[i] is not None else np.nan for i in indices])
    residual=neutralize(primary if primary is not None else np.full(len(indices),np.nan),
                        [industries[i] for i in indices],cap,min_industry=min_industry) if primary is not None else np.full(len(indices),np.nan)
    for j,i in enumerate(indices):
        output[i].update(represented=float(represented[j]),winsor_z=float(z[j]) if z is not None else None,
            rank_pct=float(pct[j]),rank_z=float(ranked[j]) if ranked is not None else None,
            neutral_z=float(residual[j]) if np.isfinite(residual[j]) else None,
            status='valid_quantile_edges_equal' if not clipped_flag else 'valid')
    return output
