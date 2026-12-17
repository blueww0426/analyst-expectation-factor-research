"""Thin stage dispatcher for the user-run fast research chain."""

from pathlib import Path

from .storage import ResearchContext


FAST=('factor-preprocessing','factor-evaluation','factor-combination','backtest','performance','composite-evaluation')


def run(project:Path,stage:str,period:str='development',debug:bool=False,scheme:str='main') -> list[Path]:
    """Execute one cached stage or the full ordered chain; test access is CLI gated."""
    if stage not in (*FAST,'research-full'):raise ValueError('未知快速研究阶段')
    context=ResearchContext(project,period=period,debug=debug,scheme=scheme)
    selected=FAST if stage=='research-full' else (stage,)
    outputs=[]
    for name in selected:
        if name=='factor-preprocessing':
            from analyst_factors.preprocessing.stage import run as execute
        elif name=='factor-evaluation':
            from analyst_factors.evaluation.stage import run as execute
        elif name=='factor-combination':
            from analyst_factors.portfolio.stage import run as execute
        elif name=='backtest':
            from analyst_factors.backtest.stage import run as execute
        elif name=='composite-evaluation':
            from analyst_factors.evaluation.composite_stage import run as execute
        else:
            from analyst_factors.performance.stage import run as execute
        outputs.append(execute(context))
    return outputs
