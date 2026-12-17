"""Small regression test for distinct result and manifest filenames."""

import json

from analyst_factors.research_pipeline.storage import ResearchContext


def test_performance_result_survives_publish_and_old_collision_is_archived(tmp_path):
    ctx=object.__new__(ResearchContext)
    ctx.folder=tmp_path
    ctx.run_id='synthetic'
    result=ctx.output('performance')
    old={'stage':'performance','run_id':'synthetic','output':'performance.json'}
    result.write_text(json.dumps(old),encoding='utf8')

    assert ctx.prepare_output('performance')==result
    archived=list(tmp_path.glob('performance.json.interrupted.*'))
    assert len(archived)==1
    assert json.loads(archived[0].read_text(encoding='utf8'))==old

    payload={'metrics':[{'annual_return':0.1}]}
    result.write_text(json.dumps(payload),encoding='utf8')
    ctx.publish('performance',{'metrics_count':1})

    assert ctx.manifest('performance').name=='performance_manifest.json'
    assert json.loads(result.read_text(encoding='utf8'))==payload
    assert ctx.cache_valid('performance')
