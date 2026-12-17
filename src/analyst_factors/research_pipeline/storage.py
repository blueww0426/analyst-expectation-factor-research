"""Local versioned outputs and cached stage dependencies for fast research."""

import hashlib,json
from pathlib import Path
import sqlite3
from datetime import datetime
from uuid import uuid4

from analyst_factors.data.file_fingerprint import file_sha256
from analyst_factors.data.panel_storage import write_json
from analyst_factors.research_config import load_research_config


STAGES=('factor-preprocessing','factor-evaluation','factor-combination','backtest','performance','composite-evaluation')
OUTPUTS={'factor-preprocessing':'preprocessing.sqlite3','factor-evaluation':'evaluation.sqlite3',
         'factor-combination':'combination.sqlite3','backtest':'backtest.sqlite3','performance':'performance.json',
         'composite-evaluation':'composite_evaluation.sqlite3'}
REPAIR_PATHS={'research_pipeline/storage.py','backtest/monthly.py','backtest/stage.py',
              'performance/stage.py','performance/metrics.py','evaluation/single_factor.py',
              'research_pipeline/stages.py','portfolio/stage.py'}
BACKTEST_POLICY='observed_holding_mean_v1'


class ResearchContext:
    """Resolve frozen inputs and a code/config fingerprint without reading full data."""

    def __init__(self,project:Path,period:str='development',debug:bool=False,scheme:str='main'):
        self.project,self.config=load_research_config(project)
        self.rules=self.config['fast_research']
        if period not in self.rules['periods'] or scheme not in ('main','extended'):
            raise ValueError('研究时段或训练方案无效')
        self.period=period;self.debug=debug;self.scheme=scheme
        library_root=self.project/self.config['factor_integration']['output_root']
        current=json.loads((library_root/'current.json').read_text(encoding='utf8'))['build_id']
        if current!=self.rules['factor_library_build']:
            raise ValueError('因子库正式版本与快速研究配置不一致')
        self.library=library_root/current/'factor_library.sqlite3'
        panel_root=self.project/self.config['panel_build']['output_root']
        panel_id=json.loads((panel_root/'current.json').read_text(encoding='utf8'))['build_id']
        if panel_id!=self.config['factor_integration']['required_builds']['stage_03b']:
            raise ValueError('标签/执行观察版本与因子库不一致')
        self.panel=panel_root/panel_id
        self.labels=self.panel/'labels.sqlite3';self.execution=self.panel/'execution.sqlite3'
        self.projection=self.panel/'projection.json'
        code_root=Path(__file__).parents[1]
        code_paths=('preprocessing/monthly.py','evaluation/single_factor.py','portfolio/combine.py',
            'backtest/monthly.py','performance/metrics.py','data/index_benchmark.py',
            'preprocessing/stage.py','evaluation/stage.py','portfolio/stage.py',
            'backtest/stage.py','performance/stage.py',
            'research_pipeline/storage.py','research_pipeline/stages.py')
        implementation={p:file_sha256(code_root/p) for p in code_paths}
        evidence={'version':self.rules['version'],'config':self.rules,'library':current,'panel':panel_id,
                  'period':period,'debug':debug,'scheme':scheme,'implementation':implementation}
        digest=hashlib.sha256(json.dumps(evidence,ensure_ascii=False,sort_keys=True).encode()).hexdigest()[:16]
        # Preserve an existing run when only this cache-format repair changed code.
        root=self.project/self.rules['output_root']
        suffix=period+'_'+scheme+('_debug' if debug else '')
        for contract in root.glob(f'*/{suffix}/run_contract.json'):
            old=json.loads(contract.read_text(encoding='utf8'))
            old_code=old.get('implementation',{})
            unchanged=all(old_code.get(p)==sha for p,sha in implementation.items()
                          if p not in REPAIR_PATHS)
            same_scope=all(old.get(k)==evidence[k] for k in
                           ('version','config','library','panel','period','debug','scheme'))
            if unchanged and same_scope:
                digest=contract.parent.parent.name
                break
        self.run_id=digest
        self.folder=root/digest/suffix
        self.folder.mkdir(parents=True,exist_ok=True)
        if not (self.folder/'run_contract.json').exists():
            write_json(self.folder/'run_contract.json',evidence)

    def output(self,stage:str)->Path:return self.folder/OUTPUTS[stage]

    def manifest(self,stage:str)->Path:
        return self.folder/('performance_manifest.json' if stage=='performance' else stage+'.json')

    def cache_valid(self,stage:str)->bool:
        output=self.output(stage);manifest=self.manifest(stage)
        if not output.is_file() or not manifest.is_file():return False
        value=json.loads(manifest.read_text(encoding='utf8'))
        if stage=='backtest' and value.get('missing_policy_version')!=BACKTEST_POLICY:return False
        if stage=='performance' and value.get('missing_policy_version')!=BACKTEST_POLICY:return False
        return value.get('run_id')==self.run_id and value.get('sha256')==file_sha256(output)

    def prepare_output(self,stage:str)->Path:
        """Preserve an interrupted, unpublished output before a fresh stage run."""
        output=self.output(stage)
        if output.exists():
            manifest=self.manifest(stage)
            if manifest.exists() and stage not in {'backtest','performance'}:
                raise ValueError(f'{stage} 缓存校验失败；已有正式清单，保留原文件供检查：{output}')
            stamp=datetime.now().strftime('%Y%m%dT%H%M%S')
            archived=output.with_name(f'{output.name}.interrupted.{stamp}.{uuid4().hex[:8]}')
            output.rename(archived)
            print(f'保留上次中断的未发布产物：{archived}')
            if manifest.exists():
                archived_manifest=manifest.with_name(manifest.name+'.superseded.'+stamp+'.'+uuid4().hex[:8])
                manifest.rename(archived_manifest)
        return output

    def publish(self,stage:str,extra:dict)->Path:
        output=self.output(stage)
        policy={'missing_policy_version':BACKTEST_POLICY} if stage in {'backtest','performance'} else {}
        write_json(self.manifest(stage),{'stage':stage,'run_id':self.run_id,**policy,
            'output':output.name,'bytes':output.stat().st_size,'sha256':file_sha256(output),**extra})
        return output

    def month_filter(self)->tuple[str,tuple]:
        splits=self.rules['periods'][self.period]
        field='sample_split_main' if self.scheme=='main' else 'sample_split_extended'
        sql=f"{field} IN ({','.join('?' for _ in splits)}) AND research_month<=?"
        return sql,(*splits,self.rules['max_signal_month'])


def attach(conn:sqlite3.Connection,alias:str,path:Path)->None:
    if not path.is_file():raise FileNotFoundError(path)
    conn.execute(f'ATTACH DATABASE ? AS {alias}',(path.resolve().as_uri()+'?mode=ro',))
