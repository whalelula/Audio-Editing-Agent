"""ACE tools resolve assets, enforce operation boundaries and preserve playback."""
from audio_scenarios import rendered_mix, review_candidate
from speech_agent.execution.operations import OperationLog
from speech_agent.execution import TurnContext
from pathlib import Path
import copy

import numpy as np
import pytest
import soundfile as sf

from speech_agent.audio import Project
from speech_agent.execution.tools import ToolExecutor
from test_tts import Perception


class AceEngine:
    def __init__(self):
        self.requests = []

    def ace_step(self, source_path, instruction, output_dir, **arguments):
        self.requests.append(dict(source_path=source_path, instruction=instruction, **arguments))
        duration = sf.info(source_path).duration if source_path else arguments['target_duration']
        duration += max(0, -arguments.get('start', 0)) + max(0, arguments.get('end', duration)-duration)
        path = Path(output_dir) / 'ace.wav'
        sf.write(path, np.full((round(duration*48000), 2), .05), 48000, subtype='FLOAT')
        return {'audio_path':str(path), 'metadata':{'operation':arguments['operation']}}


@pytest.fixture
def ace(tmp_path):
    project = Project.create(tmp_path/'p', None)
    return ToolExecutor(project, {'limits':{'max_engine_calls':20}}, engines=AceEngine(), perception=Perception(), context=TurnContext.create(project.root, 'Generate music'))


def generate(service, **extra):
    return service.call('ACEStep-generate-tool', {'instruction':'Solo piano', 'target_duration':10, **extra})


def test_ace_returns_playback_facts_without_private_generation_details(ace, monkeypatch):
    source = generate(ace)['sample_id']
    generate_audio = ace.engines.ace_step
    def with_details(*args, **kwargs):
        result = generate_audio(*args, **kwargs)
        result['metadata'].update(output_scope='generated_track_with_unedited_source_regions',
                                  source_offset_in_output=2, steps=50,
                                  pe={'conditions': {'caption': 'private generated description'}})
        return result
    monkeypatch.setattr(ace.engines, 'ace_step', with_details)
    result = ace.call('ACEStep-edit-tool', {'sample_id': source, 'instruction': 'Add drums',
                         'mode': 'lego', 'track_name': 'drums', 'start': -2, 'end': 10})
    assert result['metadata'] == {'output_scope': 'generated_track_with_unedited_source_regions',
                                  'source_offset_in_output': 2}
    record = OperationLog(ace.project.root).for_sample(result['sample_id'])
    assert record['parameters']['caption'] == 'private generated description'
    assert record['parameters']['steps'] == 50
    assert record['playback'] == result['metadata']


def test_music_lm_conditions_remain_distinct_from_requested_controls(ace, monkeypatch):
    generate_audio = ace.engines.ace_step
    def with_lm(*args, **kwargs):
        result = generate_audio(*args, **kwargs)
        result['metadata'].update(pe={'conditions': {'bpm': 90, 'keyscale': ''}},
                                  lm_metadata={'bpm': 103, 'keyscale': 'C major'})
        return result
    monkeypatch.setattr(ace.engines, 'ace_step', with_lm)
    result = generate(ace, bpm=90)
    record = OperationLog(ace.project.root).for_sample(result['sample_id'])
    assert record['parameters']['bpm'] == 90
    assert record['lm_metadata'] == {'bpm': 103, 'keyscale': 'C major'}
    assert 'lm_metadata' not in str(result)


def test_ace_operations_register_assets_without_altering_playback(ace):
    generated = generate(ace)
    source = ace.project.sample(generated['sample_id'])
    before = Path(source.file_path).read_bytes()
    ace.project.add_clip(source.sample_id)
    playlist = copy.deepcopy(ace.project.state['playlist'])
    cases = [('cover',{}),('cover-nofsq',{}),('repaint',{'start':2,'end':4}),
             ('repaint',{'start':-2,'end':10}),('repaint',{'start':10,'end':12}),
             ('lego',{'track_name':'drums'}),('lego',{'track_name':'drums','start':2,'end':4}),
             ('complete',{'track_classes':['drums','bass']}),
             ('flow_edit',{'source_description':'Solo piano','flow_conditioning':'cover'})]
    outputs=[]
    for mode, fields in cases:
        outputs.append(ace.call('ACEStep-edit-tool', {
            'sample_id':source.sample_id,'instruction':'Soft piano with drums','mode':mode,**fields}))
    outputs.append(ace.call('ACEStep-separate-tool', {
        'sample_id':source.sample_id,'instruction':'Extract drums','track_name':'drums'}))
    assert ace.project.state['playlist'] == playlist
    assert Path(source.file_path).read_bytes() == before
    assert len({r['sample_id'] for r in [generated,*outputs]}) == 11
    assert [o['duration'] for o in outputs] == [10,10,10,12,12,10,10,10,10,10]
    assert ace.engines.requests[0]['source_path'] is None
    assert all(r['source_path']==source.file_path for r in ace.engines.requests[1:])
    assert all(OperationLog(ace.project.root).for_sample(r['sample_id'])['input_sample_id']==source.sample_id for r in outputs)
    assert 'residual_id' not in outputs[-1]


def test_reference_is_resolved_separately_from_edit_source(ace):
    reference=generate(ace)['sample_id']
    result=generate(ace,reference_sample_id=reference,lyrics='Hello world',instrumental=False)
    request=ace.engines.requests[-1]
    assert request['source_path'] is None
    assert request['reference_audio_path']==ace.project.sample(reference).file_path
    assert 'reference_sample_id' not in request
    assert OperationLog(ace.project.root).for_sample(result['sample_id'])['reference_sample_id']==reference


@pytest.mark.parametrize('args',[
    {'mode':'extract'}, {'mode':'repaint','start':4,'end':2},
    {'mode':'flow_edit'}, {'mode':'complete','track_classes':[]},
    {'mode':'cover','strength':1.1}, {'mode':'cover','target_duration':20},
    {'mode':'lego','track_name':'invented'}, {'mode':'repaint','start':0,'end':601},
])
def test_invalid_edits_do_not_spend_model_budget(ace,args):
    source=generate(ace)['sample_id']
    attempts=copy.deepcopy(ace.context.state['engine_attempts'])
    with pytest.raises(ValueError):
        ace.call('ACEStep-edit-tool', {'sample_id':source,'instruction':'Change music',**args})
    assert ace.context.state['engine_attempts']==attempts
    assert len(ace.engines.requests)==1


def test_ace_generation_uses_music_review(ace):
    result=generate(ace)
    ace.project.add_clip(result['sample_id'])
    render=rendered_mix(ace)
    reviews = review_candidate(ace, criteria='Fulfill the requested change and preserve protected content', render_id=render['render_id'])
    assert all(item['criteria'] == ['Fulfill the requested change and preserve protected content'] for item in reviews)


def test_ace_and_existing_tools_share_engine_budget(ace):
    ace.config['limits']['max_engine_calls']=1
    generate(ace)
    with pytest.raises(ValueError,match='budget'):
        generate(ace)
    assert len(ace.engines.requests)==1


def test_music_style_reference_reaches_final_judge(ace):
    reference=generate(ace)['sample_id']
    generated=generate(ace,reference_sample_id=reference)
    ace.project.add_clip(generated['sample_id'])
    render=rendered_mix(ace)
    reviews = review_candidate(ace, criteria='Fulfill the requested change and preserve protected content', reference_sample_id=reference, render_id=render['render_id'], end_seconds=5)
    assert all(item['judgment'] == 'accept' for item in reviews)
    assert all(item['reference_sample_id'] == reference for item in reviews)
    assert all(item['criteria'] == ['Fulfill the requested change and preserve protected content'] for item in reviews)


def test_audio_generation_judge_accepts_style_reference(tmp_path):
    from test_omni_perception import client,audio
    c=client()
    candidate=audio(tmp_path,seconds=2)
    result=c.review(candidate,'New music in the reference style',reference_path=candidate)
    assert result['status']=='pass'
    assert len(c.transport.requests)==1
    assert result['coverage_seconds']==2
