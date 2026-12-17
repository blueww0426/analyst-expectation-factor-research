"""Reusable Notebook charts for cached factor and research-backtest outputs."""

from contextlib import contextmanager
import json
import numpy as np
from matplotlib import pyplot as plt

from analyst_factors.performance.metrics import nav
from .notebook import chinese_font


@contextmanager
def research_style():
    with plt.rc_context({'font.family':chinese_font(),'axes.unicode_minus':False,
                         'figure.dpi':115,'axes.grid':True,'grid.alpha':.25}):
        yield


def lines(title:str,x:list[str],series:dict[str,list[float | None]],ylabel:str):
    """Draw aligned named series with clear units and missing gaps."""
    with research_style():
        fig,ax=plt.subplots(figsize=(10,4))
        for name,values in series.items():
            y=[np.nan if v is None else v for v in values]
            ax.plot(x,y,label=name,linewidth=1.5)
        ax.set(title=title,xlabel='信号月份',ylabel=ylabel)
        ticks=np.linspace(0,max(len(x)-1,0),min(len(x),12),dtype=int) if x else []
        ax.set_xticks(ticks,[x[i] for i in ticks],rotation=35,ha='right')
        ax.legend(loc='best',fontsize=8)
        fig.tight_layout();plt.show();plt.close(fig)


def heatmap(title:str,labels:list[str],matrix:list[list[float | None]],unit:str):
    """Show same-month correlation or overlap without imputing undefined cells."""
    data=np.array([[np.nan if x is None else x for x in row] for row in matrix],dtype=float)
    with research_style():
        fig,ax=plt.subplots(figsize=(max(7,len(labels)*.45),max(6,len(labels)*.4)))
        image=ax.imshow(data,cmap='RdBu_r',vmin=-1 if unit=='相关系数' else 0,
                        vmax=1,aspect='auto')
        ax.set(xticks=range(len(labels)),yticks=range(len(labels)),title=title)
        ax.set_xticklabels(labels,rotation=60,ha='right');ax.set_yticklabels(labels)
        fig.colorbar(image,ax=ax,label=unit);fig.tight_layout();plt.show();plt.close(fig)


def cumulative_ic_rows(rows:list[tuple],factor:str):
    """Rows: month, IC, rank IC. Plot cumulative sums, skipping undefined months."""
    months=[r[0] for r in rows];ic=[];rank=[];a=b=0.0
    for _,x,y in rows:
        if x is not None:a+=x
        if y is not None:b+=y
        ic.append(a if x is not None else None);rank.append(b if y is not None else None)
    lines(f'{factor}：累计 IC 与 Rank IC',months,{'累计 Pearson IC':ic,'累计 Spearman Rank IC':rank},'累计相关系数之和')


def factor_group_nav(rows:list[tuple],factor:str):
    """Use only one-month group returns; long-short is theoretical and cost-free."""
    months=[r[0] for r in rows]
    groups=[json.loads(r[1]) for r in rows]
    maximum=max((len(g['returns']) for g in groups),default=0)
    series={f'组{j+1}':nav([g['returns'][j] if j<len(g['returns']) else None for g in groups])
            for j in range(maximum)}
    series['理论最高组减最低组']=nav([g['long_short'] for g in groups])
    lines(f'{factor}：一月分组研究净值',months,series,'累计净值（起点1）')


def monthly_return_heatmap(title:str,month_returns:dict[str,float | None]):
    """Display observed monthly strategy returns; missing months remain blank."""
    years=sorted({int(m[:4]) for m in month_returns})
    matrix=np.full((len(years),12),np.nan)
    for month,value in month_returns.items():
        if value is not None:matrix[years.index(int(month[:4])),int(month[5:])-1]=value*100
    with research_style():
        fig,ax=plt.subplots(figsize=(11,max(2.5,len(years)*.48)))
        image=ax.imshow(matrix,cmap='RdYlGn',aspect='auto')
        ax.set(title=title,xlabel='自然月份',ylabel='年份',xticks=range(12),yticks=range(len(years)))
        ax.set_xticklabels(range(1,13));ax.set_yticklabels(years)
        fig.colorbar(image,ax=ax,label='月收益（%）');fig.tight_layout();plt.show();plt.close(fig)
