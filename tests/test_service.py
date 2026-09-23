from pathlib import Path
import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from speech_agent.project import Project
from speech_agent.service import AgentService, create_app


class Engines:
    def __init__(self):
        self.calls=[]
    def separate(self,source_path,description,output_dir,seed=0):
        self.calls.append(('separate',source_path))
        data,sr=sf.read(source_path,always_2d=True)
        a,b=Path(output_dir)/'target.wav',Path(output_dir)/'residual.wav'
        sf.write(a,data*.6,sr,subtype='FLOAT'); sf.write(b,data*.4,sr,subtype='FLOAT')
        return {'target_path':str(a),'residual_path':str(b),'metadata':{},'scores':{'Overall':3.}}
    def edit(self,source_path,instruction,output_dir,seed=0,transcript=None,**kwargs):
        self.calls.append(('edit',source_path))
        data,sr=sf.read(source_path,always_2d=True)
        path=Path(output_dir)/'edited.wav'; sf.write(path,data,sr,subtype='FLOAT')
        return {'edited_path':str(path),'metadata':{}}


class Perception:
    def __init__(self): self.status='pass'
    def describe(self,path,instruction=''): return {'status':'ok','description':'one speaker'}
    def transcribe(self,path): return 'hello'
    def judge(self,*args,**kwargs):
        return {'status':self.status,'evidence':['heard comparison'],'suggested_correction':'retry' if self.status=='fail' else None}


@pytest.fixture
def service(tmp_path):
    src=tmp_path/'input.wav'; sf.write(src,np.ones(2400)*.1,24000,subtype='FLOAT')
    project=Project.create(tmp_path/'project',src,'Replace hello with goodbye')
    return AgentService(project,{'limits':{'max_tool_calls':50}},engines=Engines(),perception=Perception())


def call(s,name,**args): return s.call(name,args)


def test_separation_only_creates_assets_and_planning_replaces(service):
    before=service.project.snapshot()['clips']
    result=call(service,'sam-separation-tool',sample_id=service.project.original_sample_id,description='speaker')
    assert service.project.state['clips']==before
    assert len(service.project.state['assets'])==3
    call(service,'planning_replace',clip_id=next(iter(before)),source_ids=[result['target_id'],result['residual_id']])
    render=call(service,'mixing_render')
    out,sr=sf.read(render['path'])
    np.testing.assert_allclose(out,.1,atol=1e-7)


def test_sam_judge_scores_belong_only_to_target(service):
    result=call(service,'sam-separation-tool',sample_id=service.project.original_sample_id,description='speech')
    assets=service.project.state['assets']
    assert assets[result['target_id']]['provenance']['scores'] == result['scores']
    assert 'scores' not in assets[result['residual_id']]['provenance']
    assert result['scored_sample_id'] == result['target_id']


def test_one_global_correction_and_original_source_retry(service):
    source=service.project.original_sample_id
    first=call(service,'AuK-tool',sample_id=source,instruction='Say goodbye')
    service.perception.status='fail'
    call(service,'review_result',sample_id=first['sample_id'])
    second=call(service,'AuK-tool',sample_id=source,instruction='Say goodbye clearly',correction=True)
    assert first['sample_id']!=second['sample_id']
    with pytest.raises(ValueError,match='correction'):
        call(service,'AuK-tool',sample_id=source,instruction='Say goodbye',correction=True)
    assert len(service.engines.calls)==2
    assert service.engines.calls[0][1]==service.engines.calls[1][1]


def test_repeat_engine_cannot_bypass_correction_budget(service):
    args=dict(sample_id=service.project.original_sample_id,instruction='Say goodbye')
    call(service,'AuK-tool',**args)
    with pytest.raises(ValueError,match='correction'):
        call(service,'AuK-tool',**args)


def test_failed_candidate_cannot_be_reedited(service):
    result=call(service,'AuK-tool',sample_id=service.project.original_sample_id,instruction='Say goodbye')
    with pytest.raises(ValueError,match='source'):
        call(service,'AuK-tool',sample_id=result['sample_id'],instruction='again',correction=True)


def test_judge_error_does_not_authorize_regeneration(service):
    result=call(service,'AuK-tool',sample_id=service.project.original_sample_id,instruction='Say goodbye')
    service.perception.status='judge_error'
    call(service,'review_result',sample_id=result['sample_id'])
    with pytest.raises(ValueError,match='failed review'):
        call(service,'AuK-tool',sample_id=service.project.original_sample_id,instruction='Say goodbye',correction=True)
    assert len(service.engines.calls)==1


def test_acoustic_edit_rejected_and_readonly_duration(service):
    with pytest.raises(ValueError):
        call(service,'AuK-tool',sample_id=service.project.original_sample_id,instruction='louder',edit_kind='gain')
    with pytest.raises(ValueError):
        call(service,'planning_update',clip_id=service.project.clips()[0].clip_id,properties={'duration':3})


def test_final_status_requires_current_render_review(service):
    render=call(service,'mixing_render')
    report=call(service,'workflow_finish',render_id=render['render_id'])
    assert report['status']=='unverified'
    call(service,'review_result',render_id=render['render_id'])
    assert call(service,'workflow_finish',render_id=render['render_id'])['status']=='pass'
    call(service,'planning_update',clip_id=service.project.clips()[0].clip_id,properties={'gain':2})
    with pytest.raises(ValueError,match='stale'):
        call(service,'workflow_finish',render_id=render['render_id'])


def test_http_auth_catalog_and_schema(service):
    client=TestClient(create_app(service,'secret'))
    assert client.get('/tools').status_code==401
    headers={'Authorization':'Bearer secret'}
    response=client.get('/tools',headers=headers)
    assert response.status_code==200
    assert {t['plugin'] for t in response.json()}=={'planning','editing','mixing'}
    response=client.post('/tools/planning_inspect',headers=headers,json={'arguments':{}})
    assert response.status_code==200
    response=client.post('/tools/sam-separation-tool',headers=headers,json={'arguments':{'sample_id':'no','description':'hi','file_path':'/etc/passwd'}})
    assert response.status_code==400


def test_stale_review_cannot_clear_failure_and_bypass_dsp_budget(service):
    original=call(service,'mixing_render')
    call(service,'review_result',render_id=original['render_id'])
    clip=service.project.clips()[0].clip_id
    call(service,'planning_update',clip_id=clip,properties={'gain':2})
    service.perception.status='fail'
    failed=call(service,'mixing_render')
    call(service,'review_result',render_id=failed['render_id'])
    call(service,'planning_update',clip_id=clip,properties={'gain':3},correction=True)
    failed_again=call(service,'mixing_render')
    call(service,'review_result',render_id=failed_again['render_id'])
    service.perception.status='pass'
    with pytest.raises(ValueError,match='stale'):
        call(service,'review_result',render_id=original['render_id'])
    with pytest.raises(ValueError,match='correction'):
        call(service,'planning_update',clip_id=clip,properties={'gain':4})
    assert service.project.clips()[0].gain==3


def test_same_artifact_review_is_cached(service):
    render=call(service,'mixing_render')
    service.perception.status='fail'
    first=call(service,'review_result',render_id=render['render_id'])
    service.perception.status='pass'
    second=call(service,'review_result',render_id=render['render_id'])
    assert first==second
    assert service.project.state['run']['pending_failure'] is True


def test_invalid_dsp_parameters_do_not_consume_correction(service):
    render=call(service,'mixing_render')
    service.perception.status='fail'
    call(service,'review_result',render_id=render['render_id'])
    clip=service.project.clips()[0].clip_id
    with pytest.raises(ValueError,match='source_offset'):
        call(service,'planning_update',clip_id=clip,properties={'source_offset':100},correction=True)
    assert service.project.state['run']['corrections_used']==0
    assert service.project.state['run']['pending_failure'] is True
    call(service,'planning_update',clip_id=clip,properties={'gain':.5},correction=True)
    assert service.project.state['run']['corrections_used']==1


def test_invalid_final_render_still_produces_honest_error_report(service):
    import json
    clip=service.project.clips()[0].clip_id
    call(service,'planning_update',clip_id=clip,properties={'position':1e12})
    report=service.finalize_after_agent('agent stopped')
    assert report['status']=='agent_error'
    assert report['output_path'] is None
    saved=json.loads((service.project.root/'report.json').read_text())
    assert saved==report


def test_identical_arrangement_reuses_render_and_review(service):
    first=call(service,'mixing_render')
    service.perception.status='fail'
    review=call(service,'review_result',render_id=first['render_id'])
    second=call(service,'mixing_render')
    assert first['render_id']==second['render_id']
    service.perception.status='pass'
    assert call(service,'review_result',render_id=second['render_id'])==review


def test_initial_description_is_prepared_once_and_tool_only_reads_cache(service, monkeypatch):
    requests=[]
    def describe(path,instruction=''):
        requests.append((path,instruction))
        return {'status':'ok','description':'One speaker','windows':[],'model':'test'}
    monkeypatch.setattr(service.perception,'describe',describe)
    source=service.project.original_sample_id
    with pytest.raises(ValueError,match='initial'):
        call(service,'perception_describe',sample_id=source)
    profile=service.prepare_initial_profile()
    assert service.prepare_initial_profile()==profile
    assert call(service,'perception_describe',sample_id=source)==profile
    assert len(requests)==1 and requests[0][1]==service.project.state['instruction']
    separated=call(service,'sam-separation-tool',sample_id=source,description='speech')
    with pytest.raises(ValueError,match='original'):
        call(service,'perception_describe',sample_id=separated['target_id'])
    assert len(requests)==1


def test_workflow_stop_is_terminal_and_finalizer_does_not_export(service):
    import json
    report=call(service,'workflow_stop',reason='The requested word cannot be identified reliably.')
    assert report['status']=='uncertain' and report['output_path'] is None
    assert service.project.state['run']['corrections_used']==0
    for name,args in [('mixing_render',{}),('planning_update',{'clip_id':service.project.clips()[0].clip_id,'properties':{'gain':2}}),
                      ('sam-separation-tool',{'sample_id':service.project.original_sample_id,'description':'speech'})]:
        with pytest.raises(ValueError,match='stopped'):
            call(service,name,**args)
    assert service.finalize_after_agent()==report
    assert not (service.project.root/'output.wav').exists()
    assert not service.project.state['run']['renders']
    assert json.loads((service.project.root/'report.json').read_text())==report


def test_initial_profile_does_not_replace_edit_input_transcription(service, monkeypatch):
    service.prepare_initial_profile()
    transcribed=[]
    monkeypatch.setattr(service.perception,'transcribe',lambda path:transcribed.append(path) or 'hello')
    call(service,'AuK-tool',sample_id=service.project.original_sample_id,instruction='Say goodbye')
    assert len(transcribed)==1


def finished_events(service):
    import json
    return [p for p in (service.project.root/'events').glob('*.json')
            if json.loads(p.read_text())['action']=='finished']


def test_agent_finalizer_reuses_finished_report_without_rewriting_audio(service):
    render=call(service,'mixing_render')
    call(service,'review_result',render_id=render['render_id'])
    report=call(service,'workflow_finish',render_id=render['render_id'])
    output=service.project.root/'output.wav'
    before=output.stat().st_mtime_ns
    assert service.finalize_after_agent()==report
    assert call(service,'workflow_finish',render_id=render['render_id'])==report
    assert output.stat().st_mtime_ns==before
    assert len(finished_events(service))==1


def test_agent_finalizer_refreshes_new_review_and_changed_audio(service):
    render=call(service,'mixing_render')
    call(service,'workflow_finish',render_id=render['render_id'])
    call(service,'review_result',render_id=render['render_id'])
    assert service.finalize_after_agent()['status']=='pass'
    assert len(finished_events(service))==2
    clip=service.project.clips()[0].clip_id
    call(service,'planning_update',clip_id=clip,properties={'gain':.5})
    report=service.finalize_after_agent()
    assert report['status']=='unverified'
    assert report['render_id']!=render['render_id']
    assert len(finished_events(service))==3


def test_error_after_finish_preserves_error_without_finishing_twice(service):
    render=call(service,'mixing_render')
    call(service,'workflow_finish',render_id=render['render_id'])
    report=service.finalize_after_agent('agent exited unexpectedly')
    assert report['status']=='agent_error'
    assert report['error']=='agent exited unexpectedly'
    assert len(finished_events(service))==1


def test_repeated_error_finalization_preserves_report_and_audio(service):
    render=call(service,'mixing_render')
    call(service,'review_result',render_id=render['render_id'])
    call(service,'workflow_finish',render_id=render['render_id'])
    report=service.finalize_after_agent('agent failed')
    output=service.project.root/'output.wav'
    before=output.stat().st_mtime_ns
    events=len(list((service.project.root/'events').glob('*.json')))
    assert service.finalize_after_agent()==report
    assert output.stat().st_mtime_ns==before
    assert len(finished_events(service))==1
    assert len(list((service.project.root/'events').glob('*.json')))==events
    updated=service.finalize_after_agent('second error')
    assert updated['error']=='second error'
    assert output.stat().st_mtime_ns==before
    assert len(finished_events(service))==1
    call(service,'planning_update',clip_id=service.project.clips()[0].clip_id,properties={'gain':.5})
    changed=service.finalize_after_agent()
    assert changed['status']=='agent_error'
    assert changed['error']=='second error'
    assert changed['render_id']!=report['render_id']
