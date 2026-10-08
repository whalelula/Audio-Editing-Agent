"""Behavioral integration: real project/range/cache/budget/evidence handlers."""
import json
from pathlib import Path
import numpy as np
import pytest
import soundfile as sf
from speech_agent.audio import Project
from speech_agent.execution import TurnContext
from speech_agent.execution.tools import ToolExecutor
from speech_agent.dsh.task_context import task_facts

class MusicEngines:
    def __init__(self): self.calls=[]; self.partial=False
    def music_transcribe(self, path, directory, instruments=None):
        self.calls.append(('transcribe',sf.info(path).duration,instruments))
        return {'notes':[dict(note_id='n',pitch=60,start_seconds=.1,end_seconds=.3,
                instrument='piano',program=0,is_drum=False,end_estimated=False)],
                'completion_status':'partial' if self.partial else 'complete',
                'coverage_seconds':sf.info(path).duration,'parameters':{'instruments':instruments},
                'model':{'name':'fixture','revision':'one'},'warnings':['Estimates']}
    def music_analyze(self, path, question, directory, reference_path=None):
        inputs=[dict(label=label,path=str(p),frames=sf.info(p).frames,sample_rate=sf.info(p).samplerate,
                     channels=sf.info(p).channels,coverage_seconds=sf.info(p).duration,time_origin='excerpt_local')
                for label,p in [('A',path)]+([('B',reference_path)] if reference_path else [])]
        self.calls.append(('analyze',question,[i['coverage_seconds'] for i in inputs]))
        return dict(answer='A has a piano; B has a longer decay.',completion_status='partial' if self.partial else 'complete',
                    generation_complete=not self.partial,inputs=inputs,model={'name':'fixture'},parameters={},warnings=[])
    def cancel(self): pass
    close=cancel
class Listener:
    def listen(self,path,question):
        return dict(answer='Uncertain piano onset',coverage_seconds=sf.info(path).duration,uncertainty='timbre uncertain')
    def cancel(self): pass
    close=cancel

@pytest.fixture
def music(tmp_path):
    path=tmp_path/'audio.wav'; sf.write(path,np.zeros(40*8000),8000,subtype='FLOAT')
    project=Project.create(tmp_path/'project',path)
    config={'model_services':{'enabled':['muscriptor','moss_music']},'limits':{'max_engine_calls':4}}
    return ToolExecutor(project,config,engines=MusicEngines(),perception=Listener(),context=TurnContext.create(project.root,'Inspect music'))

def test_transcribe_cache_budget_source_time_and_reopen(music):
    args=dict(sample_id=music.project.original_sample_id,start_seconds=3,end_seconds=4)
    result=music.call('omni_music_transcribe',args)
    assert 'notes' not in result and result['midi_id']
    note=music.project.midi(result['midi_id'])['notes'][0]
    assert note['start_seconds']==pytest.approx(3.1)
    assert note['end_seconds']==pytest.approx(3.3)
    again=music.call('omni_music_transcribe',args)
    assert again['midi_id']==result['midi_id']
    music.context=TurnContext.create(music.project.root,'Next turn')
    assert music.call('omni_music_transcribe',args)['midi_id']==result['midi_id']
    assert music.context.state['engine_attempts']=={}
    assert len(music.engines.calls)==1
    report=music.call('workflow_finish',{'summary':'Estimated piano note','evidence_ids':[result['observation_id']]})
    assert report['evidence'][0]['midi_id']==result['midi_id'] and 'review' not in report
    facts=json.loads(task_facts(music.project,music.context))
    assert facts['midi_assets'][0]['midi_id']==result['midi_id'] and 'notes' not in str(facts)

@pytest.mark.parametrize('tool,extra',[('omni_music_transcribe',{}),('omni_music_analyze',{'question':'Describe instrumentation'})])
def test_oversize_rejected_before_budget(music,tool,extra):
    with pytest.raises(ValueError,match='30'):
        music.call(tool,{'sample_id':music.project.original_sample_id,**extra})
    assert music.context.state['engine_attempts']=={} and music.engines.calls==[]

def test_partial_not_midi_or_success_cache(music):
    music.engines.partial=True
    args=dict(sample_id=music.project.original_sample_id,end_seconds=1)
    a=music.call('omni_music_transcribe',args); b=music.call('omni_music_transcribe',args)
    assert a['completion_status']=='partial' and 'midi_id' not in a and 'notes' not in a
    assert not music.project.state['midi_assets'] and a['observation_id']!=b['observation_id']
    assert sum(music.context.state['engine_attempts'].values())==2

def test_analyze_order_range_cache_question_config_and_reference_limit(music):
    source=music.project.original_sample_id
    args=dict(sample_id=source,start_seconds=1,end_seconds=2,reference_sample_id=source,
              reference_start_seconds=5,reference_end_seconds=7,question='Describe onset and decay')
    value=music.call('omni_music_analyze',args)
    assert [(i['label'],i['observed']['start_seconds']) for i in value['inputs']]==[('A',1),('B',5)]
    assert all('path' not in i for i in value['inputs']) and 'status' not in value
    fact=json.loads(task_facts(music.project,music.context))['available_observations'][-1]
    assert [i['source_offset_seconds'] for i in fact['inputs']]==[1,5]
    assert fact['answer_time_coordinates']=='input_excerpt_seconds'
    music.call('omni_music_analyze',args)
    assert len(music.engines.calls)==1
    music.call('omni_music_analyze',dict(args,question='Describe instruments'))
    music.config['moss_music']={'checkpoint':'revision-two'}
    music.call('omni_music_analyze',args)
    assert sum(music.context.state['engine_attempts'].values())==3
    with pytest.raises(ValueError,match='30'):
        music.call('omni_music_analyze',dict(args,reference_end_seconds=40))

def test_compare_independent_observations_no_judge_and_finish_validation(music):
    source=music.project.original_sample_id
    with pytest.raises(ValueError): music.call('omni_compare',dict(sample_id=source,question='Describe timbre'))
    result=music.call('omni_compare',dict(sample_id=source,end_seconds=1,reference_sample_id=source,
                                      reference_start_seconds=2,reference_end_seconds=3,question='Describe timbre'))
    assert [r['label'] for r in result['observations']]==['A','B']
    persisted=TurnContext.load(music.context.directory).state['observations']
    assert [r['label'] for r in persisted if r['kind']=='listening']==['A','B']
    assert all('status' not in r and r['answer'] for r in result['observations'])
    with pytest.raises(ValueError,match='evidence'):
        music.call('workflow_finish',{'evidence_ids':['missing']})
    assert music.call('workflow_finish',{'evidence_ids':[result['observation_id']]})['status']=='completed'
    assert 'reviews' not in music.context.state
    with pytest.raises(ValueError,match='Unknown'): music.call('omni_review',{})

def test_dsp_range_candidate_source_times_and_budget(music):
    args=dict(sample_id=music.project.original_sample_id,start_seconds=3,end_seconds=4)
    envelope=music.call('dsp_envelope',dict(args,candidate_times=[3.2]))
    assert envelope['candidate_measurements'][0]['candidate_time_seconds']==pytest.approx(3.2)
    assert envelope['candidate_measurements'][0]['time_to_peak_seconds']==0
    assert envelope['rms_curve'][0]['time_seconds']==3
    transient=music.call('dsp_transients',args)
    assert transient['observed']['start_seconds']==3 and transient['time_origin']=='source_seconds'
    assert music.context.state['engine_attempts']=={}
    assert music.call('workflow_finish',{'evidence_ids':[envelope['observation_id']]})['output_path'] is None


def test_compact_dsp_findings_survive_context_finish_and_reopen(music, tmp_path):
    rate = 8000
    time = np.arange(rate)/rate
    signal = np.zeros(rate)
    first = (time >= .1) & (time < .4)
    second = time >= .5
    signal[first] = np.sin(2*np.pi*440*time[first])*np.exp(-40*(time[first]-.1))
    signal[second] = .5*np.sin(2*np.pi*440*time[second])
    path = tmp_path/'ring-and-sustain.wav'
    sf.write(path, signal, rate, subtype='FLOAT')
    asset = music.project.import_asset(path)
    transient = music.call('dsp_transients', {'sample_id': asset.sample_id})
    envelope = music.call('dsp_envelope', {'sample_id': asset.sample_id, 'candidate_times': [.1, .5]})
    assert transient['energy_candidates_total'] > 0 and transient['spectral_candidates_total'] > 0
    assert envelope['peaks_total'] > 0
    assert envelope['candidate_measurements'][0]['decay_censored'] is False
    assert envelope['candidate_measurements'][1]['decay_censored'] is True
    evidence_ids = [transient['observation_id'], envelope['observation_id']]
    report = music.call('workflow_finish', {'summary': 'Measured onset candidates and censored sustained decay', 'evidence_ids': evidence_ids})
    reopened = TurnContext.load(music.context.directory)
    facts = json.loads(task_facts(Project(music.project.root), reopened))
    for compact in (report['evidence'], facts['available_observations']):
        by_id = {record['observation_id']: record for record in compact}
        a, b = by_id[evidence_ids[0]], by_id[evidence_ids[1]]
        assert a['energy_candidates_total'] == transient['energy_candidates_total']
        assert a['spectral_candidates_total'] == transient['spectral_candidates_total']
        assert a['lists_truncated'] is False
        assert b['candidate_measurements_total'] == 2 and b['peaks_total'] == envelope['peaks_total']
        assert b['candidate_measurements'] == envelope['candidate_measurements']
        assert b['candidate_measurements_truncated'] is False
        assert b['curve_step_seconds'] == .005
        assert 'rms_curve' not in b and 'peaks' not in b


def test_compact_envelope_discloses_bounded_measurement_sample(music):
    envelope = music.call('dsp_envelope', {'sample_id': music.project.original_sample_id,
                         'end_seconds': 1, 'candidate_times': [i*.05 for i in range(12)]})
    compact = music.call('workflow_finish', {'evidence_ids': [envelope['observation_id']]})['evidence'][0]
    assert compact['candidate_measurements_total'] == 12
    assert len(compact['candidate_measurements']) == 8
    assert compact['candidate_measurements_truncated'] is True
    assert compact['lists_truncated'] is False
    assert all(row['decay_censored'] and row['censor_reason'] == 'no_positive_peak'
               for row in compact['candidate_measurements'])


def test_recent_observations_follow_persisted_chronology_after_reopen(music):
    # Creation order, IDs, timestamps and last save times deliberately disagree.
    order = list(range(0, 35, 2)) + list(range(1, 35, 2))
    for i in order:
        context = TurnContext.create(music.project.root, 'Historical', turn_id=f'turn_{34-i:02d}')
        context.update(created_at=100+i, started_at=1000-i)
        for suffix in ('a', 'b'):
            context.record_observation({'observation_id': f'obs_{i}_{suffix}', 'kind': 'listening', 'answer': str(i)})
    older = TurnContext.load(music.project.root/'turns'/'turn_34')
    older.update(instruction='Later save must not reorder this old turn')
    current = TurnContext.create(music.project.root, 'Current', turn_id='turn_current')
    current.update(created_at=0)
    current.record_observation({'observation_id': 'obs_current', 'kind': 'listening', 'answer': 'Current'})
    reopened = TurnContext.load(current.directory)
    facts = json.loads(task_facts(music.project, reopened))['available_observations']
    expected = ['obs_20_b'] + [f'obs_{i}_{suffix}' for i in range(21, 35) for suffix in ('a', 'b')] + ['obs_current']
    assert [record['observation_id'] for record in facts] == expected


def test_active_duplicate_observation_is_authoritative_and_newest(music):
    prior = TurnContext.create(music.project.root, 'Prior', turn_id='turn_z')
    prior.update(created_at=10)
    prior.record_observation({'observation_id': 'shared', 'kind': 'listening', 'answer': 'Old'})
    prior.record_observation({'observation_id': 'prior-second', 'kind': 'listening', 'answer': 'Second'})
    current = TurnContext.create(music.project.root, 'Current', turn_id='turn_a')
    current.record_observation({'observation_id': 'current-first', 'kind': 'listening', 'answer': 'First'})
    current.record_observation({'observation_id': 'shared', 'kind': 'listening', 'answer': 'Saved current'})
    current = TurnContext.load(current.directory)
    current.state['observations'][-1]['answer'] = 'Unsaved authoritative current'
    available = current.available_observations()
    assert [record['observation_id'] for record in available] == ['prior-second', 'current-first', 'shared']
    assert available[-1]['answer'] == 'Unsaved authoritative current'


def test_history_without_creation_timestamp_uses_persisted_start_time(music):
    for identity, timestamp in [('turn_a', 300), ('turn_z', 100)]:
        context = TurnContext.create(music.project.root, 'Prior', turn_id=identity)
        context.state.pop('created_at', None)
        context.update(started_at=timestamp)
        context.record_observation({'observation_id': identity, 'kind': 'listening', 'answer': identity})
    assert [record['observation_id'] for record in music.context.available_observations()] == ['turn_z', 'turn_a']


def test_earlier_contexts_use_durable_event_times_instead_of_last_save(music, monkeypatch):
    import speech_agent.execution.context as context_module
    for identity, timestamp in [('turn_a', 300), ('turn_z', 100)]:
        context = TurnContext.create(music.project.root, 'Earlier pending context', turn_id=identity)
        context.state.pop('created_at', None)
        with monkeypatch.context() as patch:
            patch.setattr(context_module.time, 'time', lambda: timestamp)
            context.record_observation({'observation_id': identity, 'kind': 'listening', 'answer': identity})
    older = TurnContext.load(music.project.root/'turns'/'turn_z')
    older.update(instruction='A later save does not make this turn newest')
    reopened = TurnContext.load(music.context.directory)
    assert [record['observation_id'] for record in reopened.available_observations()] == ['turn_z', 'turn_a']


def test_undated_history_stays_older_than_dated_evidence(music):
    undated = TurnContext.create(music.project.root, 'Undated', turn_id='turn_z')
    undated.state.pop('created_at', None)
    undated.update(observations=[{'observation_id': 'undated', 'kind': 'listening', 'answer': 'Old'}])
    dated = TurnContext.create(music.project.root, 'Dated', turn_id='turn_a')
    dated.update(created_at=100)
    dated.record_observation({'observation_id': 'dated', 'kind': 'listening', 'answer': 'New'})
    assert [record['observation_id'] for record in music.context.available_observations()] == ['undated', 'dated']

def test_checkpoint_changes_in_place_invalidate_music_cache(music,tmp_path):
    checkpoint=tmp_path/'weights'; checkpoint.write_bytes(b'first')
    music.config['muscriptor']={'checkpoint':str(checkpoint)}
    args=dict(sample_id=music.project.original_sample_id,end_seconds=1)
    first=music.call('omni_music_transcribe',args)
    checkpoint.write_bytes(b'second revised weights')
    second=music.call('omni_music_transcribe',args)
    assert first['midi_id']!=second['midi_id']
    assert sum(music.context.state['engine_attempts'].values())==2


def test_music_budget_miss_rejected_but_cache_and_dsp_available(music):
    music.config['limits']['max_engine_calls']=1
    args=dict(sample_id=music.project.original_sample_id,end_seconds=1)
    first=music.call('omni_music_transcribe',args)
    assert music.call('omni_music_transcribe',args)['midi_id']==first['midi_id']
    with pytest.raises(ValueError,match='budget'):
        music.call('omni_music_analyze',dict(args,question='Describe instruments'))
    assert music.call('dsp_midi_summary',{'midi_id':first['midi_id']})['note_count']==1
    assert music.call('dsp_midi_query',{'midi_id':first['midi_id'],'start_seconds':.2,'end_seconds':.4})['total']==1
    comparison=music.call('dsp_midi_compare',{'candidate_midi_id':first['midi_id'],'reference_midi_id':first['midi_id']})
    assert comparison['matched_count']==1 and 'status' not in comparison
    assert music.call('workflow_finish',{'evidence_ids':[comparison['observation_id']]})['evidence'][0]['candidate_midi_id']==first['midi_id']


def test_complete_evidence_survives_cancel_reopen_and_session_fork(music,tmp_path):
    import shutil
    from speech_agent.execution.session_store import SessionStore
    from speech_agent.execution.turns import TurnTransaction
    store=SessionStore(tmp_path/'sessions'); parent=store.allocate(); child=store.allocate()
    shutil.copytree(music.project.root,store.path(parent)/'project')
    project=Project(store.path(parent)/'project')
    turn=TurnTransaction(project,'Music evidence').begin()
    music.project=project; music.context=turn.context
    # New service binds the resolved project, as actual session reopening does.
    service=ToolExecutor(project,music.config,engines=music.engines,perception=Listener(),context=turn.context)
    midi=service.call('omni_music_transcribe',dict(sample_id=project.original_sample_id,start_seconds=1,end_seconds=2))
    service.cancel(); turn.finish({'status':'cancelled'})
    store.copy_project(parent,child)
    fork=Project(store.path(child)/'project')
    reopened=ToolExecutor(fork,music.config,engines=MusicEngines(),perception=Listener(),context=TurnContext.create(fork.root,'Inspect copied evidence'))
    result=reopened.call('omni_music_transcribe',dict(sample_id=fork.original_sample_id,start_seconds=1,end_seconds=2))
    assert result['midi_id']==midi['midi_id'] and reopened.engines.calls==[]
    assert fork.midi(result['midi_id'])['notes'][0]['start_seconds']==pytest.approx(1.1)
    assert reopened.call('workflow_finish',{'evidence_ids':[midi['observation_id']]})['status']=='completed'


def test_cancel_before_music_inference_has_no_budget_or_partial_asset(music):
    music.cancel()
    with pytest.raises(ValueError,match='cancelled'):
        music.call('omni_music_transcribe',dict(sample_id=music.project.original_sample_id,end_seconds=1))
    assert music.engines.calls==[] and music.context.state['engine_attempts']=={}
    assert music.project.state['midi_assets']=={}


def test_model_tools_reject_paths_unknown_ids_invalid_instruments_before_budget(music):
    for args in [dict(source_path='/tmp/arbitrary.wav'),dict(sample_id='missing'),
                 dict(sample_id=music.project.original_sample_id,end_seconds=1,instruments=['piano'])]:
        with pytest.raises((ValueError,KeyError)):
            music.call('omni_music_transcribe',args)
    assert music.context.state['engine_attempts']=={}

def test_music_profile_exposes_only_intended_services_and_no_qwen_tools():
    from speech_agent.execution.catalogue import selected_tools, required_engines
    root=Path(__file__).parents[1]
    path=root/'config/profiles/music-perception.json'
    assert path.is_file()
    config=json.loads(path.read_text())
    assert set(required_engines(config))=={'muscriptor','moss_music'}
    names=set(selected_tools(config))
    assert {'omni_music_transcribe','omni_music_analyze','omni_measure','dsp_transients','dsp_envelope'}<=names
    assert not names & {'omni_listen','omni_transcribe','omni_compare','AuK-edit-tool'}
    assert not {'muscriptor','moss_music'} & set(required_engines(json.loads((root/'config/default.json').read_text())))

def test_music_only_doctor_ignores_qwen_and_prompt_enhancement_credentials(monkeypatch,tmp_path):
    from speech_agent.installation import runtime, preflight, checks
    from speech_agent.models import remote
    root=Path(__file__).parents[1]
    config=json.loads((root/'config/profiles/music-perception.json').read_text())
    config.update(qwen={'provider':'remote'},deepseek={'api_key_env':'MISSING_PE_KEY'},dsh={})
    config['_installation']={'main_python':'/unused/python','dsh':{'cli_path':str(tmp_path/'cli')}}
    seen=[]
    monkeypatch.setattr(runtime,'load_credentials',lambda cfg: seen.append(set(cfg)) or {'dsh':True})
    monkeypatch.setattr(runtime,'python_environment',lambda cfg:{'ok':True})
    monkeypatch.setattr(runtime,'verify_runtime',lambda cfg:None)
    monkeypatch.setattr(remote,'check_service',lambda *args:{'ready':True})
    monkeypatch.setattr(preflight,'asset_checks',lambda cfg:[])
    monkeypatch.setattr(preflight,'engine_checks',lambda cfg:[])
    monkeypatch.setattr(checks,'check_packages',lambda *args:None)
    monkeypatch.setattr(checks,'check_conda',lambda *args:None)
    connection=[]
    monkeypatch.setattr(runtime,'check_qwen_connection',lambda cfg:connection.append(cfg) or {'ready':False})
    result=runtime.doctor(config)
    assert seen==[{'dsh'}] and connection==[]
    assert not any(item['name'].startswith(('qwen.', 'deepseek.')) for item in result['checks'])

def test_registered_complete_midi_recovers_evidence_cache_if_turn_record_missing(music):
    args=dict(sample_id=music.project.original_sample_id,end_seconds=1)
    first=music.call('omni_music_transcribe',args)
    music.context.state['observations']=[];music.context.save()
    recovered=music.call('omni_music_transcribe',args)
    assert recovered['midi_id']==first['midi_id'] and len(music.engines.calls)==1
    assert recovered['observation_id'] in {r['observation_id'] for r in music.context.available_observations()}

def test_render_identity_is_distinct_from_source_and_old_evidence_survives_edit(music):
    source=music.project.original_sample_id
    render=music.call('mixing_render',{})
    args=dict(start_seconds=1,end_seconds=2)
    sample=music.call('omni_music_transcribe',dict(args,sample_id=source))
    output=music.call('omni_music_transcribe',dict(args,render_id=render['render_id']))
    assert sample['midi_id']!=output['midi_id']
    music.project.update_clip(music.project.clips()[0].clip_id,gain=2)
    assert music.project.midi(output['midi_id'])['observed']['render_id']==render['render_id']
    assert music.call('omni_music_transcribe',dict(args,render_id=render['render_id']))['midi_id']==output['midi_id']


def test_partial_analysis_discloses_generation_and_does_not_cache_success(music):
    music.engines.partial=True
    args=dict(sample_id=music.project.original_sample_id,end_seconds=1,question='Describe timbre')
    first=music.call('omni_music_analyze',args); second=music.call('omni_music_analyze',args)
    assert first['completion_status']=='partial' and first['generation_complete'] is False
    assert first['inputs'][0]['observed']['coverage_seconds']==1
    assert first['observation_id']!=second['observation_id']
    assert sum(music.context.state['engine_attempts'].values())==2

def test_music_and_compare_schemas_require_registered_identities():
    from jsonschema import Draft202012Validator, ValidationError
    from speech_agent.execution.registry import CONTRACTS
    for name in ('omni_music_transcribe','omni_music_analyze','dsp_transients','dsp_envelope','omni_compare'):
        validate=Draft202012Validator(CONTRACTS[name]['input_schema']).validate
        extra={'question':'Describe timbre'} if name in {'omni_compare','omni_music_analyze'} else {}
        with pytest.raises(ValidationError):validate(extra)
        with pytest.raises(ValidationError):validate(dict(extra,sample_id='a',render_id='b'))
        if name=='omni_compare':
            with pytest.raises(ValidationError):validate(dict(extra,sample_id='a'))
            validate(dict(extra,sample_id='a',reference_render_id='b'))
        else:validate(dict(extra,sample_id='a'))
