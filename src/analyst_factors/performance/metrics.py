"""Monthly research performance with explicit incompleteness and zero risk-free rate."""

from math import prod,sqrt
import numpy as np


def nav(returns: list[float | None]) -> list[float | None]:
    """Compound only a contiguous complete prefix; do not bridge missing months."""
    level=1.0;halted=False;output=[]
    for value in returns:
        if halted or value is None or not np.isfinite(value) or value<-1:
            halted=True;output.append(None)
        else:
            level*=1+value;output.append(level)
    return output


def performance(returns: list[float | None], benchmark: list[float | None] | None=None,
                *, risk_free_annual: float=0.0) -> dict:
    """Annualize monthly decimals; use only the complete prefix for investable metrics."""
    path=nav(returns)
    used=[r for r,p in zip(returns,path) if p is not None]
    n=len(used)
    if n==0:return {'months':0,'incomplete_months':len(returns),'risk_free_annual':risk_free_annual}
    arr=np.array(used,dtype=float);last=path[n-1]
    years=n/12
    annual=last**(1/years)-1 if last>0 else -1.0
    vol=float(np.std(arr,ddof=1)*sqrt(12)) if n>1 else None
    rf_month=(1+risk_free_annual)**(1/12)-1
    sharpe=float((np.mean(arr)-rf_month)*sqrt(12)/np.std(arr,ddof=1)) if n>1 and np.std(arr,ddof=1)>0 else None
    levels=np.r_[1,np.array(path[:n],dtype=float)]
    drawdowns=levels/np.maximum.accumulate(levels)-1
    max_drawdown=float(-np.min(drawdowns))
    out={'months':n,'incomplete_months':len(returns)-n,'cumulative_return':last-1,
         'annualized_return':annual,'annualized_volatility':vol,'sharpe_zero_rf' if risk_free_annual==0 else 'sharpe':sharpe,
         'max_drawdown':max_drawdown,'calmar':annual/max_drawdown if max_drawdown>0 else None,
         'monthly_win_fraction':float(np.mean(arr>0)),'risk_free_annual':risk_free_annual}
    if benchmark is not None:
        paired=[(a,b) for a,b in zip(returns[:n],benchmark[:n]) if a is not None and b is not None and np.isfinite(b)]
        if paired:
            excess=np.array([a-b for a,b in paired]);tracking=float(np.std(excess,ddof=1)*sqrt(12)) if len(excess)>1 else None
            out.update(excess_months=len(paired),mean_monthly_excess=float(excess.mean()),
                       annualized_arithmetic_excess=float(excess.mean()*12),tracking_error=tracking,
                       information_ratio=float(excess.mean()*sqrt(12)/np.std(excess,ddof=1)) if len(excess)>1 and np.std(excess,ddof=1)>0 else None)
    return out
