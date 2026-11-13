from harness_helpers import UnboundToolEndpoint
from speech_agent.execution.operations import OperationLog
from speech_agent.execution import TurnContext
from pathlib import Path
import json
import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from speech_agent.audio import Project
from speech_agent.execution.tools import ToolExecutor
from speech_agent.interfaces.http import create_app


class Engines:
    def cancel(self): pass
    def close(self): pass
    def __init__(self):
        self.calls=[]
    def separate(self,source_path,description,output_dir,seed=0):
        self.calls.append(('separate',source_path))
        data,sr=sf.read(source_path,always_2d=True)
        a,b=Path(output_dir)/'target.wav',Path(output_dir)/'residual.wav'
        sf.write(a,data*.6,sr,subtype='FLOAT'); sf.write(b,data*.4,sr,subtype='FLOAT')
        scores={'Overall':3.}
        trace=Path(output_dir)/'sam-trace.json'
        trace.write_text(json.dumps({'selected_candidate':0,'scores':scores}))
        return {'target_path':str(a),'residual_path':str(b),'metadata':{},'scores':scores,'trace_path':str(trace)}
    def edit(self,source_path,instruction,output_dir,seed=0,transcript=None,**kwargs):
        self.calls.append(('edit',source_path))
        data,sr=sf.read(source_path,always_2d=True)
        path=Path(output_dir)/'edited.wav'; sf.write(path,data,sr,subtype='FLOAT')
        return {'edited_path':str(path),'metadata':{}}


class Perception:
    def cancel(self): pass
    def close(self): pass
    def __init__(self): self.status='pass'
    def transcribe(self,path): return 'hello'
    def listen(self,path,question): return {'answer':'one speaker','windows':[],'coverage_seconds':.1}
    def review(self,*args,**kwargs):
        return {'status':self.status,'evidence':['heard comparison'],'suggested_correction':'retry' if self.status=='fail' else None}


@pytest.fixture
def service(tmp_path):
    src=tmp_path/'input.wav'; sf.write(src,np.ones(2400)*.1,24000,subtype='FLOAT')
    project=Project.create(tmp_path/'project',src)
    project.add_clip(project.original_sample_id)
    return ToolExecutor(project,{'limits':{'max_tool_calls':50}},engines=Engines(),perception=Perception(), context=TurnContext.create(project.root, 'Replace hello with goodbye'))


def call(s,name,**args): return s.call(name,args)


def test_separation_only_creates_assets_and_playing_replaces(service):
    before=service.project.snapshot()['playlist']['clips']
    result=call(service,'sam-separation-tool',sample_id=service.project.original_sample_id,description='speaker')
    assert service.project.state['playlist']['clips']==before
    assert len(service.project.state['assets'])==3
    call(service,'playing_replace',clip_id=next(iter(before)),source_ids=[result['target_id'],result['residual_id']])
    render=call(service,'mixing_render')
    out,sr=sf.read(render['path'])
    np.testing.assert_allclose(out,.1,atol=1e-7)


def test_sam_judge_scores_belong_only_to_target(service):
    result=call(service,'sam-separation-tool',sample_id=service.project.original_sample_id,description='speech')
    operation=OperationLog(service.project.root).for_sample(result['target_id'])
    trace=json.loads((service.project.root/operation['details_path']).read_text())
    assert trace['scores'] == result['scores']
    assert operation['outputs']['target'] == result['scored_sample_id']
    assert result['scored_sample_id'] == result['target_id']










def test_acoustic_edit_rejected_and_readonly_duration(service):
    with pytest.raises(ValueError):
        call(service,'AuK-edit-tool',sample_id=service.project.original_sample_id,instruction='louder',edit_kind='gain')
    with pytest.raises(ValueError):
        call(service,'playing_update',clip_id=service.project.clips()[0].clip_id,properties={'duration':3})


def test_completion_is_independent_of_optional_review_but_requires_current_render(service):
    render=call(service,'mixing_render')
    report=call(service,'workflow_finish',render_id=render['render_id'])
    assert report['status']=='completed' and report['review'] is None
    call(service,'omni_review',render_id=render['render_id'],criteria='Fulfill the requested change and preserve protected content')
    reviewed=call(service,'workflow_finish',render_id=render['render_id'])
    assert reviewed['status']=='completed' and reviewed['review']['status']=='pass'
    call(service,'playing_update',clip_id=service.project.clips()[0].clip_id,properties={'gain':2})
    with pytest.raises(ValueError,match='stale'):
        call(service,'workflow_finish',render_id=render['render_id'])


def test_http_auth_catalog_and_schema(service):
    client=TestClient(create_app(UnboundToolEndpoint(service),'secret'))
    assert client.get('/tools').status_code==401
    headers={'Authorization':'Bearer secret'}
    response=client.get('/tools',headers=headers)
    assert response.status_code==200
    assert {t['plugin'] for t in response.json()}=={'separation','playing','editing','generation','dsp','omni-lens','workflow'}
    response=client.post('/tools/playing_inspect',headers=headers,json={'arguments':{}})
    assert response.status_code==200
    response=client.post('/tools/sam-separation-tool',headers=headers,json={'arguments':{'sample_id':'no','description':'hi','file_path':'/etc/passwd'}})
    assert response.status_code==400








def test_invalid_final_render_still_produces_honest_error_report(service):
    import json
    clip=service.project.clips()[0].clip_id
    call(service,'playing_update',clip_id=clip,properties={'position':1e12})
    report=service.finalize_after_agent('agent stopped')
    assert report['status']=='agent_error'
    assert report['output_path'] is None
    saved=json.loads((service.output_directory/'report.json').read_text())
    assert saved==report






def test_workflow_stop_is_terminal_and_finalizer_does_not_export(service):
    import json
    report=call(service,'workflow_stop',reason='The requested word cannot be identified reliably.')
    assert report['status']=='uncertain' and report['output_path'] is None
    for name,args in [('mixing_render',{}),('playing_update',{'clip_id':service.project.clips()[0].clip_id,'properties':{'gain':2}}),
                      ('sam-separation-tool',{'sample_id':service.project.original_sample_id,'description':'speech'})]:
        with pytest.raises(ValueError,match='stopped'):
            call(service,name,**args)
    assert service.finalize_after_agent()==report
    assert not (service.output_directory/'output.wav').exists()
    assert not service.context.state['renders']
    assert json.loads((service.output_directory/'report.json').read_text())==report




def finished_events(service):
    import json
    return [p for p in (service.context.directory/'events').glob('*.json')
            if json.loads(p.read_text())['action']=='finished']


def test_agent_finalizer_reuses_finished_report_without_rewriting_audio(service):
    render=call(service,'mixing_render')
    call(service,'omni_review',render_id=render['render_id'],criteria='Fulfill the requested change and preserve protected content')
    report=call(service,'workflow_finish',render_id=render['render_id'])
    output=service.output_directory/'output.wav'
    before=output.stat().st_mtime_ns
    assert service.finalize_after_agent()==report
    assert call(service,'workflow_finish',render_id=render['render_id'])==report
    assert output.stat().st_mtime_ns==before
    assert len(finished_events(service))==1


def test_agent_finalizer_does_not_refresh_finished_export_after_review_or_edit(service):
    render=call(service,'mixing_render')
    call(service,'workflow_finish',render_id=render['render_id'])
    call(service,'omni_review',render_id=render['render_id'],criteria='Fulfill the requested change and preserve protected content')
    report=service.finalize_after_agent()
    assert report['status']=='completed' and report['review'] is None
    assert len(finished_events(service))==1
    clip=service.project.clips()[0].clip_id
    call(service,'playing_update',clip_id=clip,properties={'gain':.5})
    report=service.finalize_after_agent()
    assert report['status']=='incomplete' and report['output_path'] is None
    assert len(service.context.state['renders'])==1
    assert len(finished_events(service))==1


def test_error_after_finish_preserves_error_without_finishing_twice(service):
    render=call(service,'mixing_render')
    call(service,'workflow_finish',render_id=render['render_id'])
    report=service.finalize_after_agent('agent exited unexpectedly')
    assert report['status']=='agent_error'
    assert report['error']=='agent exited unexpectedly'
    assert len(finished_events(service))==1


def test_repeated_error_finalization_preserves_report_and_audio(service):
    render=call(service,'mixing_render')
    call(service,'omni_review',render_id=render['render_id'],criteria='Fulfill the requested change and preserve protected content')
    call(service,'workflow_finish',render_id=render['render_id'])
    report=service.finalize_after_agent('agent failed')
    output=service.output_directory/'output.wav'
    before=output.stat().st_mtime_ns
    events=len(list((service.context.directory/'events').glob('*.json')))
    assert service.finalize_after_agent()==report
    assert output.stat().st_mtime_ns==before
    assert len(finished_events(service))==1
    assert len(list((service.context.directory/'events').glob('*.json')))==events
    updated=service.finalize_after_agent('second error')
    assert updated['error']=='second error'
    assert output.stat().st_mtime_ns==before
    assert len(finished_events(service))==1
    call(service,'playing_update',clip_id=service.project.clips()[0].clip_id,properties={'gain':.5})
    changed=service.finalize_after_agent()
    assert changed['status']=='agent_error'
    assert changed['error']=='second error'
    assert changed['output_path'] is None
    assert len(service.context.state['renders'])==1
