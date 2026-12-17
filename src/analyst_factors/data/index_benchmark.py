"""Frozen index price-return series aligned to the panel's execution clock."""

import csv
from pathlib import Path
from math import isfinite,prod


def load_index_returns(project: Path, pattern: str, codes: list[str], scale: float) -> dict[str,dict[str,float]]:
    """Read only frozen IDX_Idxtrd exports; keep the source's price-return label."""
    paths=sorted(project.glob(pattern))
    if not paths:raise FileNotFoundError(f'没有冻结指数文件：{pattern}')
    result={code:{} for code in codes}
    for path in paths:
        with path.open(encoding='utf-8-sig',newline='') as stream:
            for row in csv.DictReader(stream):
                code=row['Indexcd']
                if code not in result:continue
                day=row['Idxtrd01']
                value=float(row['Idxtrd08'])*scale if row['Idxtrd08'].strip() else None
                if value is None or not isfinite(value) or value < -1:continue
                old=result[code].get(day)
                if old is not None and abs(old-value)>1e-12:raise ValueError(f'指数重复日期冲突：{code} {day}')
                result[code][day]=value
    return result


def index_names(project:Path,pattern:str,codes:list[str])->dict[str,str]:
    """Take actual frozen IDX_Idxtrd names instead of assuming code mappings."""
    result={}
    for path in sorted(project.glob(pattern)):
        with path.open(encoding='utf-8-sig',newline='') as stream:
            for row in csv.DictReader(stream):
                code=row['Indexcd'];name=row.get('Idxtrd09','').strip()
                if code in codes and name:
                    if code in result and result[code]!=name:raise ValueError(f'指数历史名称冲突：{code}')
                    result[code]=name
    return result


def index_execution_return(daily: dict[str,float], sessions: list[str], start: str, end: str) -> float | None:
    """Compound (start, end] on every reference session; any missing day yields None."""
    if not start or not end or end<=start:return None
    required=[day for day in sessions if start<day<=end]
    if not required or any(day not in daily for day in required):return None
    return prod(1+daily[day] for day in required)-1
