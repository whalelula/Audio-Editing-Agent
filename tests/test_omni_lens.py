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
    project.add_clip(project.original_sample_id)
    return ToolExecutor(project, {}, engines=Engines(), perception=Observer(), context=TurnContext.create(project.root, 'Make speech clearer'))


def call(service, name, **args):
    return service.call(name, args)


def test_omni_catalog_retains_review_and_adds_optional_music_tools():
    assert {name for name, t in CATALOG.items() if t['plugin'] == 'omni-lens'} == {
        'omni_listen', 'omni_transcribe', 'omni_review', 'omni_measure', 'omni_beats', 'omni_music_transcribe', 'omni_music_transcribe_abc', 'omni_music_analyze'}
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


def test_range_listening_is_ephemeral_and_reports_source_coordinates(service):
    source = service.project.original_sample_id
    before = service.project.snapshot()
    seen = []
    def listen(path, question):
        seen.append(str(path))
        assert sf.info(path).duration == pytest.approx(.03)
        assert '0.020000' in question
        return {'answer': 'a click', 'windows': [{'start': 0, 'end': .03, 'text': 'a click'}],
                'coverage_seconds': .03}
    service.perception.listen = listen
    result = service.omni.listen('What happens?', sample_id=source, start_seconds=.02, end_seconds=.05)
    assert result['observed'] == {'sample_id': source, 'source_duration_seconds': .1,
                                 'start_seconds': .02, 'end_seconds': .05, 'coverage_seconds': .03}
    assert result['windows'][0]['start'] == pytest.approx(.02)
    assert result['windows'][0]['end'] == pytest.approx(.05)
    assert not Path(seen[0]).exists()
    assert service.project.snapshot() == before


@pytest.mark.parametrize('start,end', [(-1, .05), (.05, .05), (.06, .05), (0, .11),
                                      (float('nan'), .05), (0, float('inf')), (True, .05), ('0', .05)])
def test_invalid_ranges_rejected_before_perception(service, start, end):
    for method, extra in ((service.omni.listen, {'question': 'What?'}),
                          (service.omni.transcribe, {}),
                          (service.omni.review, {'criteria': 'Clear?'}),
                          (service.omni.measure, {})):
        with pytest.raises(ValueError):
            method(sample_id=service.project.original_sample_id, start_seconds=start, end_seconds=end, **extra)
    assert not service.perception.calls


def test_range_transcript_does_not_poison_full_asset_cache(service):
    source = service.project.original_sample_id
    service.perception.transcribe = lambda path: f'{sf.info(path).frames} frames'
    part = service.omni.transcribe(sample_id=source, start_seconds=.02, end_seconds=.05)
    full = service.omni.transcribe(sample_id=source)
    assert part['transcript'] == '720 frames'
    assert full['transcript'] == '2400 frames'
    assert service.context.state['transcripts'][source]['transcript'] == '2400 frames'
    assert service.omni.transcribe(sample_id=source, start_seconds=.02, end_seconds=.05) == part


def test_review_uses_independent_reference_range(service):
    source = service.project.original_sample_id
    paths = []
    def review(path, criteria, reference_path=None):
        paths.extend([path, reference_path])
        assert sf.info(path).duration == pytest.approx(.03)
        assert sf.info(reference_path).duration == pytest.approx(.02)
        assert '0.060000' in criteria and '0.010000' in criteria
        return {'status': 'pass', 'windows': [{'start': 0, 'end': .03}], 'coverage_seconds': .03}
    service.perception.review = review
    result = service.omni.review('Compare', sample_id=source, start_seconds=.06, end_seconds=.09,
                                reference_sample_id=source, reference_start_seconds=.01, reference_end_seconds=.03)
    assert result['criteria'] == 'Compare'
    assert result['observed']['start_seconds'] == .06
    assert result['reference_observed']['end_seconds'] == .03
    assert result['windows'][0]['start'] == pytest.approx(.06)
    assert result['windows'][0]['reference_start'] == pytest.approx(.01)
    assert result['windows'][0]['reference_end'] == pytest.approx(.03)
    assert all(not Path(path).exists() for path in paths)


def test_reference_bounds_require_reference_identity(service):
    for method, extra in ((service.omni.review, {'criteria': 'Compare'}), (service.omni.measure, {})):
        with pytest.raises(ValueError, match='reference'):
            method(sample_id=service.project.original_sample_id, reference_start_seconds=0, **extra)


def test_measure_is_offline_and_fit_explains_amplitude_change(service):
    source = service.project.original_sample_id
    service.project.update_clip(service.project.clips()[0].clip_id, gain=.5)
    render = call(service, 'mixing_render')
    before = service.project.snapshot()
    result = service.omni.measure(render_id=render['render_id'], reference_sample_id=source,
                                  start_seconds=.02, end_seconds=.08,
                                  reference_start_seconds=.02, reference_end_seconds=.08)
    m = result['measurements']
    assert m['duration_seconds'] == pytest.approx(.06)
    assert m['peak'] == pytest.approx(.05, abs=1e-4)
    assert m['rms'] == pytest.approx(.05, abs=1e-4)
    assert m['reference_rms'] == pytest.approx(.1)
    assert m['aligned_gain_estimate'] == pytest.approx(.5, abs=1e-3)
    assert m['gain_fit_residual_rms'] < 1e-6
    assert not service.perception.calls
    assert service.project.snapshot() == before


def test_failed_review_reports_completed_window_coverage(service):
    source = service.project.original_sample_id
    service.perception.review = lambda *a, **k: {
        'status': 'judge_error', 'windows': [{'start': 0, 'end': .01, 'status': 'pass'}]}
    result = service.omni.review('Check', sample_id=source, start_seconds=.02, end_seconds=.06)
    assert result['coverage_seconds'] == pytest.approx(.01)
    assert result['observed']['coverage_seconds'] == pytest.approx(.01)
    assert result['observed']['end_seconds'] == pytest.approx(.06)


def test_measure_unequal_durations_does_not_invent_gain_fit(service):
    source = service.project.original_sample_id
    result = service.omni.measure(sample_id=source, end_seconds=.04,
                                  reference_sample_id=source, reference_end_seconds=.05)
    assert result['measurements']['aligned_gain_estimate'] is None
    assert result['measurements']['gain_fit_residual_rms'] is None


def test_subframe_range_is_rejected(service):
    with pytest.raises(ValueError, match='frame'):
        service.omni.transcribe(sample_id=service.project.original_sample_id,
                                start_seconds=.00000001, end_seconds=.00000002)


def test_real_qwen_windows_and_answer_labels_use_original_coordinates(service):
    from speech_agent.perception.qwen import QwenPerception
    class Transport:
        def check_credentials(self): pass
        def text(self, path, prompt):
            assert 'add 0.030000s' in prompt
            return 'A click.'
    qwen = QwenPerception({'provider': 'remote', 'window_seconds': .01})
    qwen.transport = Transport()
    service.perception = qwen
    result = service.omni.listen('Describe', sample_id=service.project.original_sample_id,
                                 start_seconds=.03, end_seconds=.05)
    assert [(w['start'], w['end']) for w in result['windows']] == pytest.approx([(.03, .04), (.04, .05)])
    assert result['answer'].startswith('[0.030–0.040s]')
    assert result['coverage_seconds'] == pytest.approx(.02)


def test_temp_audio_removed_when_listener_raises(service):
    seen = []
    def listener(path, question):
        seen.append(path)
        raise RuntimeError('listener unavailable')
    service.perception.listen = listener
    with pytest.raises(RuntimeError, match='unavailable'):
        service.omni.listen('Describe', sample_id=service.project.original_sample_id, end_seconds=.05)
    assert seen and not Path(seen[0]).exists()


def test_legacy_full_transcript_cache_gets_observed_metadata_without_new_asr(service):
    source = service.project.original_sample_id
    service.context.cache_transcript(source, {'sample_id': source, 'transcript': 'cached words', 'coverage_seconds': .1})
    result = service.omni.transcribe(sample_id=source)
    assert result['observed']['start_seconds'] == 0
    assert result['observed']['end_seconds'] == .1
    assert result['transcript'] == 'cached words'
    assert not service.perception.calls
