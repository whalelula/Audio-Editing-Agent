"""Behavior contracts for on-demand perception and unconstrained edit iteration."""
from speech_agent.execution import TurnContext
from pathlib import Path
import json

import numpy as np
import pytest
import soundfile as sf

from speech_agent.audio import Project
from speech_agent.execution.tools import ToolExecutor, CATALOG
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
    def judge(self, original, candidate, instruction, **kwargs):
        self.calls.append(('final', str(original), str(candidate), instruction))
        return {'status': self.status, 'evidence': ['audible evidence']}


@pytest.fixture
def service(tmp_path):
    source = tmp_path / 'input.wav'
    sf.write(source, np.ones(2400) * .1, 24000, subtype='FLOAT')
    project = Project.create(tmp_path / 'project', source)
    return ToolExecutor(project, {}, engines=Engines(), perception=Observer(), context=TurnContext.create(project.root, 'Make speech clearer'))


def call(service, name, **args):
    return service.call(name, args)


def test_omni_catalog_has_three_tools_and_no_old_policy_arguments():
    assert {name for name, t in CATALOG.items() if t['plugin'] == 'omni-lens'} == {
        'omni_listen', 'omni_transcribe', 'omni_review'}
    assert 'perception_describe' not in CATALOG and 'review_result' not in CATALOG
    assert all('correction' not in t['input_schema']['properties'] for t in CATALOG.values())


def test_listen_is_explicit_and_supports_original_separated_and_rendered_audio(service):
    assert not service.perception.calls
    before = service.project.snapshot()['playlist']['clips']
    source = service.project.original_sample_id
    separated = call(service, 'sam-separation-tool', sample_id=source, description='speech')
    render = call(service, 'mixing_render')
    for args in ({'sample_id': source}, {'sample_id': separated['residual_id']}, {'render_id': render['render_id']}):
        result = call(service, 'omni_listen', question='What is audible?', **args)
        assert result['answer'] and result['coverage_seconds'] == .1
    assert len(service.perception.calls) == 3
    assert service.project.state['playlist']['clips'] == before
    with pytest.raises(ValueError):
        call(service, 'omni_listen', sample_id=source, render_id=render['render_id'], question='hello')


def test_public_and_auk_transcription_share_same_asset_cache(service):
    source = service.project.original_sample_id
    result = call(service, 'omni_transcribe', sample_id=source)
    assert result['transcript'] == 'hello'
    assert result['coverage_seconds'] == .1
    call(service, 'AuK-edit-tool', sample_id=source, instruction='Make happier')
    call(service, 'omni_transcribe', sample_id=source)
    assert [x[0] for x in service.perception.calls] == ['transcribe']


def test_auk_first_transcription_can_be_read_from_public_tool(service):
    source = service.project.original_sample_id
    call(service, 'AuK-edit-tool', sample_id=source, instruction='Make happier')
    assert call(service, 'omni_transcribe', sample_id=source)['transcript'] == 'hello'
    assert [x[0] for x in service.perception.calls] == ['transcribe']


def test_review_is_separate_from_completion_and_preserves_explicit_criteria(service):
    render = call(service, 'mixing_render')
    review = call(service, 'omni_review', render_id=render['render_id'], criteria='Is speech clear?')
    assert review['status'] == 'pass' and review['criteria'] == 'Is speech clear?'
    assert service.finalize_after_agent()['status'] == 'incomplete'
    report = call(service, 'workflow_finish', render_id=render['render_id'])
    assert report['status'] == 'completed' and report['review']['review_id'] == review['review_id']

def test_review_requires_criteria_and_rejects_legacy_purpose(service):
    source = service.project.original_sample_id
    for arguments in ({'sample_id': source}, {'sample_id': source, 'criteria': ''},
                      {'sample_id': source, 'criteria': 'Clear speech', 'purpose': 'final'}):
        with pytest.raises(ValueError):
            service.call('omni_review', arguments)
    assert not service.perception.calls

def test_custom_review_accepts_sam_residual_and_explicit_reference(service):
    source = service.project.original_sample_id
    separated = call(service, 'sam-separation-tool', sample_id=source, description='speech')
    result = call(service, 'omni_review', sample_id=separated['residual_id'],
                  reference_sample_id=source, criteria='Has speech been removed?')
    assert result['status'] == 'pass'
    assert service.perception.calls[-1][-1] == service.project.sample(source).file_path


def test_repeated_edits_and_candidate_chaining_need_no_review(service):
    source = service.project.original_sample_id
    a = call(service, 'AuK-edit-tool', sample_id=source, instruction='Make happier')
    b = call(service, 'AuK-edit-tool', sample_id=source, instruction='Make much happier')
    c = call(service, 'AuK-edit-tool', sample_id=b['sample_id'], instruction='Make clearer')
    assert len({a['sample_id'], b['sample_id'], c['sample_id']}) == 3
    assert 'corrections_remaining' not in call(service, 'playing_inspect')
    assert 'corrections_used' not in service.context.state


def test_failure_does_not_lock_playing_or_inherit_into_new_final_review(service):
    source = service.project.original_sample_id
    a = call(service, 'AuK-edit-tool', sample_id=source, instruction='Make happier')
    service.perception.status = 'fail'
    call(service, 'omni_review', sample_id=a['sample_id'], criteria='Is it happy?')
    call(service, 'playing_replace', clip_id=service.project.clips()[0].clip_id, source_ids=[a['sample_id']])
    for gain in (.5, .6, .7):
        call(service, 'playing_update', clip_id=service.project.clips()[0].clip_id, properties={'gain': gain})
    service.perception.status = 'pass'
    render = call(service, 'mixing_render')
    call(service, 'omni_review', criteria='Fulfill the requested change and preserve protected content', render_id=render['render_id'])
    assert call(service, 'workflow_finish', render_id=render['render_id'])['status'] == 'completed'


def test_stale_render_cannot_supply_final_review(service):
    render = call(service, 'mixing_render')
    call(service, 'omni_review', criteria='Fulfill the requested change and preserve protected content', render_id=render['render_id'])
    call(service, 'playing_update', clip_id=service.project.clips()[0].clip_id, properties={'gain': 2})
    with pytest.raises(ValueError, match='stale'):
        call(service, 'workflow_finish', render_id=render['render_id'])
    # Historical renders remain valid inputs to free listening/comparison.
    call(service, 'omni_review', render_id=render['render_id'], criteria='Is it clear?')
    current = call(service, 'mixing_render')
    report = call(service, 'workflow_finish', render_id=current['render_id'])
    assert report['status'] == 'completed' and report['review'] is None


def test_explicit_reassessment_preserves_latest_review_without_changing_completion(service):
    render = call(service, 'mixing_render')
    a = call(service, 'omni_review', criteria='Fulfill the requested change and preserve protected content', render_id=render['render_id'])
    service.perception.status = 'fail'
    b = call(service, 'omni_review', criteria='Fulfill the requested change and preserve protected content', render_id=render['render_id'])
    assert a['review_id'] != b['review_id']
    report = call(service, 'workflow_finish', render_id=render['render_id'])
    assert report['status'] == 'completed'
    assert report['review']['status'] == 'fail' and report['review']['review_id'] == b['review_id']


def test_engine_budget_still_applies(service):
    service.config['limits'] = {'max_engine_calls': 2}
    for _ in range(2):
        call(service, 'sam-separation-tool', sample_id=service.project.original_sample_id, description='speech')
    with pytest.raises(ValueError, match='budget'):
        call(service, 'sam-separation-tool', sample_id=service.project.original_sample_id, description='speech')


def test_prior_turn_render_is_observable_but_cannot_finish_current_turn(service):
    from speech_agent.execution.turns import TurnTransaction
    first = TurnTransaction(service.project,'First turn').begin()
    service.context = first.context
    render=call(service,'mixing_render')
    first.finish({'status':'unverified','output_path':None})
    second = TurnTransaction(service.project,'Second turn').begin()
    service.context = second.context
    assert not service.context.state['renders']
    assert call(service,'omni_listen',render_id=render['render_id'],question='What did the last candidate sound like?')['answer']
    assert call(service,'omni_transcribe',render_id=render['render_id'])['transcript']=='hello'
    assert call(service,'omni_review',render_id=render['render_id'],criteria='Is it clear?')['status']=='pass'
    with pytest.raises(ValueError,match='Unknown|current|stale'):
        call(service,'workflow_finish',render_id=render['render_id'])
    second.finish({'status':'unverified','output_path':None})
