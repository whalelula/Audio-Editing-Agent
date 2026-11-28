"""Generation is a distinct input role, not an edit of fake silence."""
from audio_scenarios import rendered_mix, review_candidate
from speech_agent.execution.operations import OperationLog
from speech_agent.execution import TurnContext
from pathlib import Path
import numpy as np
import pytest
import soundfile as sf
from speech_agent.audio import Project
from speech_agent.execution.tools import ToolExecutor, TOOLS
from speech_agent.models.auk.contracts import validate_edit_task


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
    def __init__(self): self.transcriptions=[]
    def transcribe(self,path): self.transcriptions.append(path); return 'Different reference words'


@pytest.fixture
def tts(tmp_path):
    p=Project.create(tmp_path/'project',None)
    return ToolExecutor(p,{},engines=Engines(),perception=Perception(), context=TurnContext.create(p.root, 'Say Hello world in a calm voice'))


def test_only_new_editing_tools_are_exposed():
    assert {t['name'] for t in TOOLS if t['plugin']=='editing'}=={'AuK-edit-tool','StableAudio-edit-tool','ACEStep-edit-tool'}
    assert {t['name'] for t in TOOLS if t['plugin']=='generation'}=={'AuK-generate-tool','StableAudio-generate-tool','ACEStep-generate-tool'}
    assert {t['name'] for t in TOOLS if t['plugin']=='separation'}=={'sam-separation-tool','ACEStep-separate-tool'}


def test_empty_project_has_no_fake_audio(tts):
    assert tts.project.original_sample_id is None
    assert not tts.project.state['assets'] and not tts.project.state['playlist']['clips']
    assert tts.project.state['playlist']['sample_rate'] is None
    with pytest.raises(ValueError,match='playback|empty'):
        tts.project.export()


def test_instruct_tts_leaves_placement_explicit_and_supports_candidate_and_mix_review(tts):
    result=tts.call('AuK-generate-tool',{'instruction':'Say Hello world in a calm voice'})
    assert not tts.project.state['playlist']['clips'] and not tts.perception.transcriptions
    assert tts.project.state['playlist']['sample_rate'] is None and tts.project.state['playlist']['channels'] is None
    assert tts.engines.requests[0]['source'] is None
    assert result['operation']=='instruct_tts'
    provenance=OperationLog(tts.project.root).for_sample(result['sample_id'])
    assert provenance['operation']=='instruct_tts' and 'input_sample_id' not in provenance
    reviews = review_candidate(tts, criteria='Assess requested speech quality', sample_id=result['sample_id'])
    assert all(item['sample_id'] == result['sample_id'] for item in reviews)
    tts.project.add_clip(result['sample_id'])
    rendered=rendered_mix(tts)
    reviews = review_candidate(tts, criteria='Say Hello world in a calm voice', render_id=rendered['render_id'])
    assert all(item['judgment'] == 'accept' for item in reviews)
    assert tts.call('workflow_finish',{'render_id':rendered['render_id']})['status']=='completed'


def test_reference_is_not_original_or_played(tmp_path):
    ref=tmp_path/'ref.wav'; sf.write(ref,np.ones(1600)*.1,16000)
    p=Project.create(tmp_path/'p',None,reference_audio=ref)
    assert p.original_sample_id is None and not p.state['playlist']['clips']
    assert p.state['playlist']['sample_rate'] is None
    s=ToolExecutor(p,{},engines=Engines(),perception=Perception(), context=TurnContext.create(p.root, 'Say Hello world'))
    ref_id=p.state['reference_sample_id']
    result=s.call('AuK-generate-tool',{'reference_sample_id':ref_id,'instruction':'Say Hello world'})
    assert p.state['playlist']['sample_rate'] is None
    provenance=OperationLog(p.root).for_sample(result['sample_id'])
    assert provenance['reference_sample_id']==ref_id and 'input_sample_id' not in provenance
    s.project.add_clip(result['sample_id'])
    render=rendered_mix(s)
    reviews = review_candidate(s, criteria=s.context.instruction, reference_sample_id=ref_id, render_id=render['render_id'])
    assert all(item['reference_sample_id'] == ref_id for item in reviews)




@pytest.mark.parametrize('args',[
    {'sample_id':'a','reference_sample_id':'b'}, {'target_duration':0},
    {'target_duration':float('nan')}, {'target_duration':float('inf')}, {'edit_kind':'content'},
])
def test_bad_generation_arguments_do_not_start_engine(tts,args):
    with pytest.raises(ValueError): tts.call('AuK-generate-tool',{'instruction':'Say hello',**args})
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
    from speech_agent.models.auk.runtime import AukRuntime
    runtime=AukRuntime.__new__(AukRuntime)
    runtime.config={'checkpoint':'test','cfg_strength':3.5}
    received=[]
    def generate(messages,**kwargs):
        received.append((messages,kwargs)); return np.ones(2400)*.1,24000
    runtime.model=SimpleNamespace(generate=generate)
    result=runtime._generate(None,'Speak hello',tmp_path,7,2.5)
    messages,kwargs=received[0]
    assert messages==[{'role':'user','content':[{'type':'text','text':'Speak hello'}]}]
    assert kwargs['audio'] is None and kwargs['gen_seconds']==2.5
    assert result['metadata']['cfg_strength']==kwargs['cfg_strength']==3.5
    for value in [None,0,float('nan'),float('inf')]:
        with pytest.raises(ValueError): runtime._generate(None,'Speak hello',tmp_path,7,value)
    assert len(received)==1


def test_engine_manager_no_reference_requires_no_transcript(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from speech_agent.models import EngineManager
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
    from speech_agent.models.auk.runtime import AukRuntime
    from speech_agent.models.errors import InvalidModelRequest
    prepared=types.SimpleNamespace(task_type='instruct_tts',instruction='prepared',gen_seconds=3.2,
        debug_dict=lambda **kwargs:{'task_type':'instruct_tts','prepared_params':{'text':'hello'}})
    observations=[]
    class PE:
        def __init__(self,**kwargs):pass
        @contextmanager
        def prepare(self,instruction,audio_path,*,target_duration=None):
            observations.append((instruction,audio_path,target_duration));yield prepared
    module=types.ModuleType('auk.infer.pe');module.PromptEnhancer=PE;module.ASRCall=lambda **kwargs:kwargs
    module.UnsupportedRequestError=type('UnsupportedRequestError',(RuntimeError,),{})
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
    with pytest.raises(InvalidModelRequest,match='role'):runtime.edit(request)
    prepared.task_type='instruct_tts';prepared.gen_seconds=0
    with pytest.raises(InvalidModelRequest,match='duration'):runtime.edit(request)
    assert len(generated)==1

    def unsupported(*args, **kwargs):
        raise module.UnsupportedRequestError('unsupported instruction')
    monkeypatch.setattr(PE, 'prepare', unsupported)
    with pytest.raises(InvalidModelRequest, match='unsupported instruction'):
        runtime.edit(request)
    assert len(generated)==1


def test_final_generation_judge_selected_even_when_project_has_original(tmp_path):
    src=tmp_path/'original.wav';sf.write(src,np.ones(800)*.1,8000)
    p=Project.create(tmp_path/'p',src)
    p.add_clip(p.original_sample_id)
    s=ToolExecutor(p,{},engines=Engines(),perception=Perception(), context=TurnContext.create(p.root, 'Generate speech saying Hello world'))
    result=s.call('AuK-generate-tool',{'instruction':'Generate speech saying Hello world'})
    s.project.replace_clip(p.clips()[0].clip_id, [result['sample_id']])
    render=rendered_mix(s)
    reviews = review_candidate(s, criteria=s.context.instruction, render_id=render['render_id'])
    assert all(item['judgment'] == 'accept' for item in reviews)


def test_tts_judge_worker_timeout_returns_judge_error(monkeypatch):
    from speech_agent.perception.process import BoundedQwenPerception
    from speech_agent.models import EngineTimeout
    client=BoundedQwenPerception({})
    def timeout(payload):raise EngineTimeout('test deadline')
    monkeypatch.setattr(client._worker,'request',timeout)
    try: assert client.review('/not/read','Say hello')['status']=='judge_error'
    finally:client.close()






def test_real_dsp_correction_can_be_reviewed_again(tts):
    generated=tts.call('AuK-generate-tool',{'instruction':'Say Hello world'})
    clip=tts.project.add_clip(generated['sample_id'])
    reviews = review_candidate(tts, criteria='Assess requested speech quality', sample_id=generated['sample_id'], judgment='revise')
    assert all(item['judgment'] == 'revise' for item in reviews)
    tts.project.update_clip(clip.clip_id, gain=.5)
    render=rendered_mix(tts)
    reviews = review_candidate(tts, criteria=tts.context.instruction, render_id=render['render_id'])
    assert all(item['judgment'] == 'accept' for item in reviews)


def test_generation_can_adjust_instruction_seed_role_and_edit_candidate(tts):
    first=tts.call('AuK-generate-tool',{'instruction':'Say Hello world'})
    second=tts.call('AuK-generate-tool',{'instruction':'Say Hello again','seed':12})
    third=tts.call('AuK-generate-tool',{'reference_sample_id':first['sample_id'], 'instruction':'Say another sentence'})
    fourth=tts.call('AuK-edit-tool',{'sample_id':second['sample_id'], 'instruction':'Make happier'})
    assert len({r['sample_id'] for r in (first,second,third,fourth)})==4
    assert [r['operation'] for r in tts.engines.requests]==['instruct_tts','instruct_tts','zero_shot_tts','edit']
    assert not tts.project.state['playlist']['clips']


def test_multiple_generations_final_review_uses_full_user_request(tts):
    for text in ['Say Hello', 'Say world']:
        result=tts.call('AuK-generate-tool',{'instruction':text})
        tts.project.add_clip(result['sample_id'])
    render=rendered_mix(tts)
    reviews = review_candidate(tts, criteria=tts.context.instruction, render_id=render['render_id'])
    assert all(item['criteria'] == [tts.context.instruction] for item in reviews)
    assert all('target_text' not in item for item in reviews)


def test_generated_replacement_remains_tts_after_followup_edit(tmp_path):
    source=tmp_path/'original.wav';sf.write(source,np.ones(800)*.1,8000)
    project=Project.create(tmp_path/'project',source)
    project.add_clip(project.original_sample_id)
    s=ToolExecutor(project,{},engines=Engines(),perception=Perception(), context=TurnContext.create(project.root, 'Generate speech saying Hello world'))
    generated=s.call('AuK-generate-tool',{'instruction':'Generate speech saying Hello world'})
    edited=s.call('AuK-edit-tool',{'sample_id':generated['sample_id'],'instruction':'Make happier'})
    s.project.replace_clip(project.clips()[0].clip_id, [edited['sample_id']])
    render=rendered_mix(s)
    reviews = review_candidate(s, criteria=s.context.instruction, render_id=render['render_id'])
    assert all(item['criteria'] == [s.context.instruction] for item in reviews)


def test_multiple_generated_clips_preserve_shared_voice_reference(tmp_path):
    source=tmp_path/'original.wav';sf.write(source,np.ones(800)*.1,8000)
    project=Project.create(tmp_path/'project',source)
    project.add_clip(project.original_sample_id)
    s=ToolExecutor(project,{},engines=Engines(),perception=Perception(), context=TurnContext.create(project.root, 'Generate two phrases in the input speaker voice'))
    outputs=[]
    for words in ['Hello', 'world']:
        r=s.call('AuK-generate-tool',{'reference_sample_id':project.original_sample_id,
                            'instruction':f'Generate speech saying {words} in the reference voice'})
        outputs.append(r['sample_id'])
    s.project.replace_clip(project.clips()[0].clip_id, outputs)
    render=rendered_mix(s)
    reviews = review_candidate(s, criteria=s.context.instruction, render_id=render['render_id'])
    assert all(item['reference_sample_id'] is None for item in reviews)
    reviews = review_candidate(s, criteria='Preserve the reference speaker in both phrases', render_id=render['render_id'], reference_sample_id=project.original_sample_id)
    assert all(item['reference_sample_id'] == project.original_sample_id for item in reviews)


def test_review_does_not_infer_reference_from_generation_lineage(tts,tmp_path):
    ids=[]
    for i in range(2):
        path=tmp_path/f'voice-{i}.wav';sf.write(path,np.ones(800)*(.1+i*.1),8000)
        reference=tts.project.import_asset(path)
        result=tts.call('AuK-generate-tool',{'reference_sample_id':reference.sample_id,'instruction':f'Say phrase {i}'})
        tts.project.add_clip(result['sample_id'])
    render=rendered_mix(tts)
    reviews = review_candidate(tts, criteria=tts.context.instruction, render_id=render['render_id'])
    assert all(item['judgment'] == 'accept' for item in reviews)
    assert all(item['reference_sample_id'] is None for item in reviews)
    assert all(item['criteria'] == ['Say Hello world in a calm voice'] for item in reviews)  # No hidden lineage policy.


def test_tts_reference_chain_keeps_task_reference_in_final_review(tmp_path):
    ref=tmp_path/'ref.wav';sf.write(ref,np.ones(800)*.1,8000)
    project=Project.create(tmp_path/'project',None,reference_audio=ref)
    s=ToolExecutor(project,{},engines=Engines(),perception=Perception(), context=TurnContext.create(project.root, 'Generate Hello in the supplied reference voice'))
    task_ref=project.state['reference_sample_id']
    first=s.call('AuK-generate-tool',{'reference_sample_id':task_ref,'instruction':'Generate Hello'})
    second=s.call('AuK-generate-tool',{'reference_sample_id':first['sample_id'],'instruction':'Generate Hello clearly'})
    s.project.add_clip(second['sample_id'])
    render=rendered_mix(s)
    reviews = review_candidate(s, criteria=s.context.instruction, render_id=render['render_id'])
    reviews = review_candidate(s, criteria='Preserve supplied voice, say Hello clearly', render_id=render['render_id'], reference_sample_id=task_ref)
    assert all(item['reference_sample_id'] == task_ref for item in reviews)
