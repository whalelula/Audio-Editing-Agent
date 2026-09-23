"""Generation is a distinct input role, not an edit of fake silence."""
from pathlib import Path
import numpy as np
import pytest
import soundfile as sf
from speech_agent.project import Project
from speech_agent.service import AgentService, TOOLS
from speech_agent.engines.runtime import validate_edit_task


class Engines:
    def __init__(self): self.requests=[]
    def edit(self, source, instruction, output_dir, **kwargs):
        self.requests.append(dict(source=source,instruction=instruction,**kwargs))
        path=Path(output_dir)/'generated.wav'
        sf.write(path,np.ones(2400)*.1,24000,subtype='FLOAT')
        operation=kwargs['operation']
        return {'edited_path':str(path),'metadata':{'operation':operation,'pe':{
            'task_type':operation,'prepared_params':{'text':'Hello world','style_desc':'calm'}}}}


class Perception:
    def __init__(self): self.status='pass'; self.reviews=[]; self.transcriptions=[]
    def transcribe(self,path): self.transcriptions.append(path); return 'Different reference words'
    def judge_generation(self,*args,**kwargs):
        self.reviews.append((args,kwargs)); return {'status':self.status}
    def judge(self,*args,**kwargs): raise AssertionError('Generation must not use preservation judge')


@pytest.fixture
def tts(tmp_path):
    p=Project.create(tmp_path/'project',None,'Say Hello world in a calm voice')
    return AgentService(p,{},engines=Engines(),perception=Perception())


def test_only_new_editing_tools_are_exposed():
    assert {t['name'] for t in TOOLS if t['plugin']=='editing'}=={'sam-separation-tool','AuK-tool'}
    assert 'separation' not in {t['plugin'] for t in TOOLS}


def test_empty_project_has_no_fake_audio(tts):
    assert tts.project.original_sample_id is None
    assert not tts.project.state['assets'] and not tts.project.state['clips']
    assert tts.project.state['sample_rate'] is None
    assert tts.prepare_initial_profile() is None
    with pytest.raises(ValueError,match='playback|empty'):
        tts.project.export()


def test_instruct_tts_places_only_through_planning_and_reviews_generation(tts):
    result=tts.call('AuK-tool',{'instruction':'Say Hello world in a calm voice'})
    assert not tts.project.state['clips'] and not tts.perception.transcriptions
    assert tts.project.state['sample_rate']==24000 and tts.project.state['channels']==1
    assert tts.engines.requests[0]['source'] is None
    assert result['operation']=='instruct_tts'
    provenance=tts.project.sample(result['sample_id']).provenance
    assert provenance['operation']=='instruct_tts' and 'parent_sample_id' not in provenance
    tts.call('review_result',{'sample_id':result['sample_id']})
    tts.call('planning_add',{'sample_id':result['sample_id']})
    rendered=tts.call('mixing_render',{})
    review=tts.call('review_result',{'render_id':rendered['render_id']})
    assert review['status']=='pass' and len(tts.perception.reviews)==2
    assert tts.call('workflow_finish',{'render_id':rendered['render_id']})['status']=='pass'


def test_reference_is_not_original_or_played(tmp_path):
    ref=tmp_path/'ref.wav'; sf.write(ref,np.ones(1600)*.1,16000)
    p=Project.create(tmp_path/'p',None,'Say Hello world',reference_audio=ref)
    assert p.original_sample_id is None and not p.state['clips']
    assert p.state['sample_rate'] is None
    s=AgentService(p,{},engines=Engines(),perception=Perception())
    ref_id=p.state['reference_sample_id']
    result=s.call('AuK-tool',{'reference_sample_id':ref_id,'instruction':'Say Hello world'})
    assert p.state['sample_rate']==24000
    provenance=p.sample(result['sample_id']).provenance
    assert provenance['reference_sample_id']==ref_id and 'parent_sample_id' not in provenance
    s.call('review_result',{'sample_id':result['sample_id']})
    assert s.perception.reviews[0][1]['reference_path']==p.sample(ref_id).file_path


def test_one_generation_chain_cannot_change_role_instruction_or_seed_to_retry(tts):
    args={'instruction':'Say Hello world'}
    first=tts.call('AuK-tool',args)
    for changed in ({**args,'seed':12},{'instruction':'Say something else'}):
        with pytest.raises(ValueError,match='correction|generation'):
            tts.call('AuK-tool',changed)
    tts.perception.status='fail'
    tts.call('review_result',{'sample_id':first['sample_id']})
    with pytest.raises(ValueError,match='original|request'):
        tts.call('AuK-tool',{'instruction':'Say something else','correction':True})
    assert tts.project.state['run']['corrections_used']==0
    second=tts.call('AuK-tool',{**args,'seed':1,'correction':True})
    tts.call('review_result',{'sample_id':second['sample_id']})
    with pytest.raises(ValueError,match='correction'):
        tts.call('AuK-tool',{**args,'correction':True})
    assert len(tts.engines.requests)==2


@pytest.mark.parametrize('args',[
    {'sample_id':'a','reference_sample_id':'b'}, {'target_duration':0},
    {'target_duration':float('nan')}, {'target_duration':float('inf')}, {'edit_kind':'content'},
])
def test_bad_generation_arguments_do_not_start_engine(tts,args):
    with pytest.raises(ValueError): tts.call('AuK-tool',{'instruction':'Say hello',**args})
    assert not tts.engines.requests


@pytest.mark.parametrize('task,role,allowed',[
    ('instruct_tts','instruct_tts',True),('zero_shot_tts','zero_shot_tts',True),
    ('enhance_speech','edit',True),('instruct_tts','edit',False),
    ('content_edit','zero_shot_tts',False),('zero_shot_tts','instruct_tts',False),
    ('speed_edit','edit',False),('separate_speech','edit',False),('unknown','edit',False),
])
def test_pe_must_match_audio_role(task,role,allowed):
    if allowed: validate_edit_task(task,role)
    else:
        with pytest.raises(ValueError): validate_edit_task(task,role)


def test_runtime_instruct_tts_has_no_audio_message_and_uses_duration(tmp_path):
    from types import SimpleNamespace
    from speech_agent.engines.runtime import AukRuntime
    runtime=AukRuntime.__new__(AukRuntime)
    runtime.config={'checkpoint':'test'}
    received=[]
    def generate(messages,**kwargs):
        received.append((messages,kwargs)); return np.ones(2400)*.1,24000
    runtime.model=SimpleNamespace(generate=generate)
    runtime._generate(None,'Speak hello',tmp_path,7,2.5)
    messages,kwargs=received[0]
    assert messages==[{'role':'user','content':[{'type':'text','text':'Speak hello'}]}]
    assert kwargs['audio'] is None and kwargs['gen_seconds']==2.5
    for value in [None,0,float('nan'),float('inf')]:
        with pytest.raises(ValueError): runtime._generate(None,'Speak hello',tmp_path,7,value)
    assert len(received)==1


def test_engine_manager_no_reference_requires_no_transcript(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from speech_agent.engines import EngineManager
    monkeypatch.setenv('TTS_PE_KEY','test')
    manager=EngineManager({'auk':{},'deepseek':{'api_key_env':'TTS_PE_KEY'}})
    requests=[]
    monkeypatch.setattr(manager,'_worker',lambda name:SimpleNamespace(request=lambda req:requests.append(req) or {}))
    manager.edit(None,'Speak hello',str(tmp_path),operation='instruct_tts',target_duration=3)
    assert requests[0]['source_path'] is None and requests[0]['transcript'] is None
    assert requests[0]['target_duration']==3
    with pytest.raises(ValueError):manager.edit(None,'Speak hello',str(tmp_path),operation='zero_shot_tts')
    assert len(requests)==1


def test_runtime_pe_duration_override_and_role_validation(tmp_path,monkeypatch):
    import sys, types
    from contextlib import contextmanager
    from speech_agent.engines.runtime import AukRuntime
    prepared=types.SimpleNamespace(task_type='instruct_tts',instruction='prepared',gen_seconds=3.2,
        debug_dict=lambda **kwargs:{'task_type':'instruct_tts','prepared_params':{'text':'hello'}})
    observations=[]
    class PE:
        def __init__(self,**kwargs):pass
        @contextmanager
        def prepare(self,instruction,audio_path,*,target_duration=None):
            observations.append((instruction,audio_path,target_duration));yield prepared
    module=types.ModuleType('auk.infer.pe');module.PromptEnhancer=PE;module.ASRCall=lambda **kwargs:kwargs
    monkeypatch.setitem(sys.modules,'auk.infer.pe',module)
    monkeypatch.setenv('TTS_PE_KEY','test')
    runtime=AukRuntime.__new__(AukRuntime)
    generated=[]
    runtime._generate=lambda *args:generated.append(args) or {'metadata':{}}
    request=dict(deepseek={'api_key_env':'TTS_PE_KEY'},instruction='Say hello',source_path=None,
                 operation='instruct_tts',seed=2,output_dir=str(tmp_path),target_duration=3.2)
    result=runtime.edit(request)
    assert observations==[('Say hello',None,3.2)]
    assert generated[0][-1]==3.2 and result['metadata']['operation']=='instruct_tts'
    prepared.task_type='zero_shot_tts'
    with pytest.raises(ValueError,match='role'):runtime.edit(request)
    prepared.task_type='instruct_tts';prepared.gen_seconds=0
    with pytest.raises(ValueError,match='duration'):runtime.edit(request)
    assert len(generated)==1


def test_final_generation_judge_selected_even_when_project_has_original(tmp_path):
    src=tmp_path/'original.wav';sf.write(src,np.ones(800)*.1,8000)
    p=Project.create(tmp_path/'p',src,'Generate speech saying Hello world')
    s=AgentService(p,{},engines=Engines(),perception=Perception())
    result=s.call('AuK-tool',{'instruction':'Generate speech saying Hello world'})
    s.call('planning_replace',{'clip_id':p.clips()[0].clip_id,'source_ids':[result['sample_id']]})
    render=s.call('mixing_render',{})
    assert s.call('review_result',{'render_id':render['render_id']})['status']=='pass'
    assert len(s.perception.reviews)==1


def test_tts_judge_worker_timeout_does_not_authorize_correction(monkeypatch):
    from speech_agent.perception_process import BoundedQwenPerception
    from speech_agent.engines import EngineTimeout
    client=BoundedQwenPerception({})
    def timeout(payload):raise EngineTimeout('test deadline')
    monkeypatch.setattr(client._worker,'request',timeout)
    try: assert client.judge_generation('/not/read','Say hello')['status']=='judge_error'
    finally:client.close()


@pytest.mark.parametrize('placement',['planning_add','planning_replace'])
def test_exhausted_failed_candidate_can_be_delivered_without_new_correction(tts,placement,tmp_path):
    args={'instruction':'Say Hello world'}
    first=tts.call('AuK-tool',args)
    tts.perception.status='fail'
    tts.call('review_result',{'sample_id':first['sample_id']})
    second=tts.call('AuK-tool',{**args,'correction':True,'seed':1})
    failed=tts.call('review_result',{'sample_id':second['sample_id']})
    if placement=='planning_add':
        with pytest.raises(ValueError):
            tts.call(placement,{'sample_id':second['sample_id'],'properties':{'gain':2}})
        tts.call(placement,{'sample_id':second['sample_id']})
    else:
        # Pre-existing playback may need replacing with the final failed candidate.
        clip=tts.project.add_clip(first['sample_id'])
        tts.call(placement,{'clip_id':clip.clip_id,'source_ids':[second['sample_id']]})
    assert tts.project.state['run']['corrections_used']==1
    with pytest.raises(ValueError):
        tts.call('planning_update',{'clip_id':tts.project.clips()[0].clip_id,'properties':{'gain':2}})
    tts.perception.status='pass'  # No additional chance to turn the failure into a pass.
    render=tts.call('mixing_render',{})
    review=tts.call('review_result',{'render_id':render['render_id']})
    assert review['status']=='fail' and review['origin_review_id']==failed['review_id']
    assert len(tts.perception.reviews)==2
    report=tts.call('workflow_finish',{'render_id':render['render_id']})
    assert report['status']=='fail' and Path(report['output_path']).exists()
    assert tts.finalize_after_agent()==report


@pytest.mark.parametrize('status',['uncertain','judge_error'])
def test_unchanged_tts_review_cannot_be_overridden_by_render_id(tts,status):
    generated=tts.call('AuK-tool',{'instruction':'Say Hello world'})
    tts.perception.status=status
    original=tts.call('review_result',{'sample_id':generated['sample_id']})
    tts.call('planning_add',{'sample_id':generated['sample_id']})
    tts.perception.status='pass'
    render=tts.call('mixing_render',{})
    review=tts.call('review_result',{'render_id':render['render_id']})
    assert review['status']==status and review['origin_review_id']==original['review_id']
    assert len(tts.perception.reviews)==1
    assert tts.call('workflow_finish',{'render_id':render['render_id']})['status']==status


def test_real_dsp_correction_can_be_reviewed_again(tts):
    generated=tts.call('AuK-tool',{'instruction':'Say Hello world'})
    clip=tts.call('planning_add',{'sample_id':generated['sample_id']})
    tts.perception.status='fail'
    tts.call('review_result',{'sample_id':generated['sample_id']})
    tts.call('planning_update',{'clip_id':clip['clip_id'],'properties':{'gain':.5},'correction':True})
    render=tts.call('mixing_render',{})
    tts.perception.status='pass'
    assert tts.call('review_result',{'render_id':render['render_id']})['status']=='pass'
    assert len(tts.perception.reviews)==2
