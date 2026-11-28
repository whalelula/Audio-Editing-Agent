"""Behavior contracts for on-demand perception and unconstrained edit iteration."""
from speech_agent.execution import TurnContext
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from speech_agent.audio import Project
from speech_agent.execution.tools import ToolExecutor
from test_service import Engines, Perception


class Observer(Perception):
    def __init__(self):
        super().__init__()
        self.calls = []
    def listen(self, path, question):
        self.calls.append(('listen', str(path), question))
        return {'answer': 'A speaker says hello.', 'windows': [{'start': 0, 'end': .1, 'text': 'hello'}], 'coverage_seconds': .1}
    def transcribe(self, path):
        self.calls.append(('transcribe', str(path)))
        return 'hello'
    def review(self, path, criteria, reference_path=None):
        self.calls.append(('review', str(path), criteria, reference_path))
        return {'status': self.status, 'evidence': ['audible evidence']}


@pytest.fixture
def service(tmp_path):
    source = tmp_path / 'input.wav'
    sf.write(source, np.ones(2400) * .1, 24000, subtype='FLOAT')
    project = Project.create(tmp_path / 'project', source)
    project.add_clip(project.original_sample_id)
    return ToolExecutor(project, {}, engines=Engines(), perception=Observer(), context=TurnContext.create(project.root, 'Make speech clearer'))


def call(service, name, **args):
    return service.call(name, args)


def test_source_resolution_handles_assets_and_registered_render(service):
    source = service.project.original_sample_id
    separated = call(service, 'sam-separation-tool', sample_id=source, description='speech')
    render = service.project.export()
    service.context.record_render(render)
    for sample_id in (source, separated['residual_id']):
        path, duration, identity = service.audio_sources.resolve(sample_id=sample_id)
        assert path == service.project.sample(sample_id).file_path
        assert duration == pytest.approx(.1)
        assert identity == {'sample_id': sample_id}
    path, duration, identity = service.audio_sources.resolve(render_id=render['render_id'])
    assert path == render['path'] and duration == pytest.approx(.1)
    assert identity == {'render_id': render['render_id']}
    for args in ({}, {'sample_id': source, 'render_id': render['render_id']}):
        with pytest.raises(ValueError, match='exactly one'):
            service.audio_sources.resolve(**args)


def test_auk_source_transcription_cache_and_correction(service):
    source = service.project.original_sample_id
    first = call(service, 'AuK-edit-tool', sample_id=source, instruction='Make happier')
    call(service, 'AuK-edit-tool', sample_id=source, instruction='Make clearer')
    call(service, 'AuK-edit-tool', sample_id=first['sample_id'], instruction='Make clearer')
    assert service.perception.calls == [
        ('transcribe', service.project.sample(sid).file_path) for sid in (source, first['sample_id'])
    ]
    source_cache = service.context.state['transcripts'][source]
    assert source_cache['transcript'] == 'hello' and source_cache['observed']['end_seconds'] == .1
    call(service, 'AuK-edit-tool', sample_id=source, transcript='Corrected words', instruction='Use a calm voice')
    assert len(service.perception.calls) == 2
    assert service.context.state['transcripts'][source] == source_cache


def test_previous_turn_render_is_readable_but_not_deliverable(service):
    render = service.project.export()
    service.context.record_render(render)
    service.context = TurnContext.create(service.project.root, 'Next turn')
    region = service.audio_sources.region(render_id=render['render_id'], start_seconds=.02, end_seconds=.05)
    with region.materialize() as excerpt:
        assert sf.info(excerpt).frames == 720
    assert not Path(excerpt).exists()
    assert region.observed['render_id'] == render['render_id']
    with pytest.raises(ValueError, match='Unknown|current|stale'):
        call(service, 'workflow_finish', render_id=render['render_id'])


@pytest.mark.parametrize('start,end', [(-1, .05), (.05, .05), (.06, .05), (0, .11),
                                       (float('nan'), .05), (0, float('inf')), (True, .05), ('0', .05),
                                       (.00000001, .00000002)])
def test_invalid_ranges_rejected_before_perception(service, start, end):
    with pytest.raises(ValueError):
        service.audio_sources.region(sample_id=service.project.original_sample_id, start_seconds=start, end_seconds=end)
    assert not service.perception.calls


def test_legacy_full_transcript_cache_is_reused(service):
    source = service.project.original_sample_id
    service.context.cache_transcript(source, {'sample_id': source, 'transcript': 'cached words', 'coverage_seconds': .1})
    assert service._source_transcript(source) == 'cached words'
    assert not service.perception.calls
