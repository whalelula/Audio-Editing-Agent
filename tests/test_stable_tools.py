"""Stable tools preserve assets, playback, input roles and the shared budget."""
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


class StableEngine:
    def __init__(self): self.requests = []
    def stable_audio(self, source_path, instruction, output_dir, **arguments):
        self.requests.append(dict(source_path=source_path, instruction=instruction, **arguments))
        path = Path(output_dir) / 'output.wav'
        sf.write(path, np.full((int(arguments['target_duration'] * 44100), 2), .1), 44100, subtype='FLOAT')
        metadata = {'operation': arguments['operation']}
        return {'audio_path': str(path), 'metadata': metadata}


@pytest.fixture
def stable(tmp_path):
    project = Project.create(tmp_path / 'p', None)
    return ToolExecutor(project, {}, engines=StableEngine(), perception=Perception(), context=TurnContext.create(project.root, 'Generate a short piano melody'))


def generate(s):
    return s.call('StableAudio-generate-tool', {'instruction': 'Solo piano', 'target_duration': 2})


def test_stable_generation_and_modes_only_register_new_assets(stable):
    g = generate(stable)
    source = stable.project.sample(g['sample_id'])
    original_bytes = Path(source.file_path).read_bytes()
    results = []
    for mode, params in [('audio_to_audio', {'strength': .4}),
                         ('inpaint', {'regions': [{'start': .5, 'end': 1}]}),
                         ('continuation', {'target_duration': 3})]:
        results.append(stable.call('StableAudio-edit-tool', {
            'sample_id': source.sample_id, 'instruction': 'Soft piano', 'mode': mode,
            'source_description': 'A solo piano melody', **params}))
    assert [r['operation'] for r in [g, *results]] == ['text_to_audio', 'audio_to_audio', 'inpaint', 'continuation']
    assert [r['duration'] for r in results] == [2, 2, 3]
    assert stable.engines.requests[0]['source_path'] is None
    assert all(r['source_path'] == source.file_path for r in stable.engines.requests[1:])
    assert all(OperationLog(stable.project.root).for_sample(r['sample_id'])['input_sample_id'] == source.sample_id for r in results)
    assert Path(source.file_path).read_bytes() == original_bytes
    assert not stable.project.playlist.clips
    assert stable.project.playlist.sample_rate is None
    stable.config['limits'] = {'max_engine_calls': 4}
    with pytest.raises(ValueError, match='budget'): generate(stable)
    assert len(stable.engines.requests) == 4


@pytest.mark.parametrize('arguments', [
    {'mode': 'audio_to_audio'}, {'mode': 'audio_to_audio', 'strength': 1.1},
    {'mode': 'audio_to_audio', 'strength': .5, 'target_duration': 3},
    {'mode': 'inpaint', 'regions': []},
    {'mode': 'inpaint', 'regions': [{'start': 1, 'end': 3}]},
    {'mode': 'inpaint', 'regions': [{'start': 1, 'end': 1}]},
    {'mode': 'inpaint', 'regions': [{'start': 0, 'end': 1}], 'strength': .5},
    {'mode': 'continuation', 'target_duration': 2},
    {'mode': 'continuation', 'target_duration': 381},
    {'mode': 'continuation', 'target_duration': float('nan')},
])
def test_invalid_mode_parameters_do_not_start_engine(stable, arguments):
    source = generate(stable)['sample_id']
    before = copy.deepcopy(stable.context.state['engine_attempts'])
    with pytest.raises(ValueError):
        stable.call('StableAudio-edit-tool', {'sample_id': source, 'instruction': 'Piano', **arguments})
    assert len(stable.engines.requests) == 1
    assert stable.context.state['engine_attempts'] == before
    assert len(stable.project.state['assets']) == 1


def test_stable_generation_final_review_is_not_tts(stable):
    result = generate(stable)
    stable.project.add_clip(result['sample_id'])
    render = rendered_mix(stable)
    reviews = review_candidate(stable, criteria='Fulfill the requested change and preserve protected content', render_id=render['render_id'])
    assert all(item['criteria'] == ['Fulfill the requested change and preserve protected content'] for item in reviews)


@pytest.mark.parametrize('project_reference', [False, True])
def test_mixed_generation_does_not_discard_voice_reference(stable, project_reference):
    from test_tts import Engines
    music = generate(stable)
    reference = stable.project.import_asset(stable.project.sample(music['sample_id']).file_path)
    if project_reference:
        stable.project.state['reference_sample_id'] = reference.sample_id
    stable.engines = Engines()
    speech = stable.call('AuK-generate-tool', {
        'instruction': 'Say Hello world', 'reference_sample_id': reference.sample_id})
    for asset in (music, speech):
        stable.project.add_clip(asset['sample_id'])
    render = rendered_mix(stable)
    reviews = review_candidate(stable, criteria='Fulfill the requested change and preserve protected content', render_id=render['render_id'])
    assert all(item['judgment'] == 'accept' for item in reviews)
    assert all(item['reference_sample_id'] is None for item in reviews)
    reviews = review_candidate(stable, criteria='Preserve the reference voice', render_id=render['render_id'], reference_sample_id=reference.sample_id)
    assert all(item['reference_sample_id'] == reference.sample_id for item in reviews)
