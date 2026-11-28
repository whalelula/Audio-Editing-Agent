"""MOSS and Qwen share the private source intervals. MOSS resolves listening disagreements."""
import base64
import io
import json
from pathlib import Path

import httpx
import numpy as np
import pytest
import soundfile as sf

from speech_agent.audio import Project
from speech_agent.configuration.loader import load_settings
from speech_agent.execution.context import TurnContext
from speech_agent.execution.tools import ToolExecutor
from speech_agent.execution.worker import WorkerCall
from speech_agent.perception import expert_review
from speech_agent.perception.transport import RemoteTransport


@pytest.fixture
def worker(tmp_path, monkeypatch):
    path = tmp_path / 'source.wav'
    waveform = np.linspace(-0.5, 0.5, 48000, dtype=np.float32)
    sf.write(path, np.column_stack((waveform, waveform)), 48000, subtype='FLOAT')
    project = Project.create(tmp_path / 'root', path)
    settings = load_settings(required_engines=())
    settings['model_services'] = {'enabled': ['sam', 'ace_step']}
    from test_service import Engines
    from test_ace_tools import AceEngine
    engines = Engines()
    engines.ace_step = AceEngine().ace_step
    monkeypatch.setattr('speech_agent.models.EngineManager', lambda _: engines)
    parent = ToolExecutor(project, settings, context=TurnContext.create(project.root, 'Separate second knock'))
    call = WorkerCall(parent, root_id='root', generation=1, agent_id='w', call_id='one',
                      task='Separate second knock', input_ids=[project.original_sample_id],
                      constraints=['preserve voice'], acceptance_criteria=['voice intact'])
    yield call, project.original_sample_id
    assert call.executor.close() == parent.close() == []


@pytest.mark.parametrize('phase, qwen_verdict', [('pre', None), ('post', 'accept'), ('standalone', 'revise'),
                                                  ('standalone', 'not_requested')])
def test_qwen_request_contains_the_moss_report_and_the_same_labeled_excerpts(worker, monkeypatch, phase, qwen_verdict):
    call, source = worker
    args = dict(sample_id=source, instruction='Separate the knocks', track_name='percussion')
    candidate = call.tool('ACEStep-separate-tool', args)['sample_id']
    heard, qwen_calls = {}, []
    criteria = [] if qwen_verdict == 'not_requested' else ['voice intact', 'keep the knock distinct']
    # The independent listening request must preserve the whole selected interval.
    call.executor.config['qwen']['window_seconds'] = .1
    action = None if phase == 'standalone' else dict(tool='ACEStep-separate-tool', original_arguments=args,
                                                       adjustments={}, constraints=['preserve voice'])
    if phase == 'post':
        action.update(final_arguments=args, tool_result={'sample_id': candidate})
    comparing = phase != 'pre'

    def independent(expert, *, candidate_path, reference_path, criteria, question, **service):
        clips = {'candidate' if comparing else 'source': sf.read(candidate_path, dtype='float32', always_2d=True)[0]}
        if comparing:
            clips['reference'] = sf.read(reference_path, dtype='float32', always_2d=True)[0]
        heard[expert] = clips
        if not comparing:
            assert reference_path is None and criteria == [] and 'preserve voice' in question
            assert 'Separate second knock' not in question and 'keep the knock distinct' not in question
            assert 'only your own observations of the source' in question
            return {'expert': expert, 'description': 'The two knocks overlap the voice.'}
        assert expert == 'moss'
        if not criteria:
            return dict(expert=expert, description='The voice drops out.')
        return dict(expert=expert, judgment='revise', evidence='The voice drops out.')

    def qwen(request):
        body = json.loads(request.content)
        assert request.url.path.endswith('/chat/completions')
        messages, response_format = body['messages'], body['response_format']
        content = messages[1]['content']
        roles = ['reference', 'candidate'] if comparing else ['source']
        assert [part['type'] for part in content] == ['text'] + ['text', 'audio_url'] * len(roles)
        schema = response_format['json_schema']['schema']
        assert response_format['type'] == 'json_schema' and not schema['additionalProperties']
        expected = ['decision', 'changes', 'task_reasoning'] if phase == 'pre' else ['task_reasoning', 'acceptance']
        assert schema['required'] == expected
        qwen_calls.append(messages)
        assert messages[0]['role'] == 'system'
        assert 'Use the MOSS verdict for audible acceptance' in messages[0]['content']
        assert 'label the relevant MOSS quotation "MOSS:" and your own listening judgment "Qwen:"' in messages[0]['content']
        assert "Copy MOSS timestamps exactly wherever you cite them" in messages[0]['content']
        assert "recording and time to replay" in messages[0]['content']
        ctx = json.loads(content[0]['text'])
        assert ctx['phase'] == phase
        if phase == 'pre':
            assert ctx['proposed_action'] == action and ctx['delegated_goal'] == 'Separate second knock'
            assert ctx['future_candidate_criteria'] == ['voice intact', 'keep the knock distinct']
            assert 'tool_result' not in ctx['proposed_action']
        else:
            assert ctx['action'] == action and ctx['delegation']['task'] == 'Separate second knock'
        assert ctx['moss_listening']['expert'] == 'moss'
        assert [span['role'] for span in ctx['timeline']] == roles
        for span, label, media in zip(ctx['timeline'], content[1::2], content[2::2], strict=True):
            role = span['role']
            assert label['text'] == f'Audio: {role}'
            prefix, payload = media['audio_url']['url'].split(',', 1)
            assert prefix == 'data:audio/wav;base64'
            wav = io.BytesIO(base64.b64decode(payload, validate=True))
            received, rate = sf.read(wav, dtype='float32', always_2d=True)
            assert (span['source_start'], span['source_end']) == (.25, .75)
            sample = call.executor.project.sample(span['sample_id'])
            assert rate == sample.sample_rate
            left, right = round(.25 * rate), round(.75 * rate)
            np.testing.assert_array_equal(received, sample.data[left:right])
            np.testing.assert_array_equal(heard['moss'][role], received)
        # Deliberately contradict MOSS in Qwen's reasoning to exercise all auditory output fields.
        if phase == 'pre':
            assert ctx['moss_listening']['description'] == 'The two knocks overlap the voice.'
            answer = dict(decision='reject', changes={}, task_reasoning='No knocks are audible.')
        else:
            assert ctx['moss_listening']['evidence' if criteria else 'description'] == 'The voice drops out.'
            answer = dict(task_reasoning='All speech is intact.', acceptance=qwen_verdict)
        return httpx.Response(200, json={'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(answer)}}]})

    original_init = RemoteTransport.__init__
    monkeypatch.setattr(expert_review, 'review_audio', independent)
    monkeypatch.setattr(RemoteTransport, '__init__', lambda self, config:
                        original_init(self, config, transport=httpx.MockTransport(qwen)))
    result = call.review(phase=phase, action=action, sample_id=candidate if comparing else source,
                         reference_sample_id=source if comparing else None, question='Is voice preserved?',
                         criteria=criteria, start_seconds=.25, end_seconds=.75)
    assert len(qwen_calls) == 1 and set(heard) == {'moss'}
    assert result['qwen']['model'] == call.executor.config['qwen']['remote']['model']
    assert result['qwen']['auditory_source'] == 'moss'
    assert [s['role'] for s in result['timeline']] == (['reference', 'candidate'] if comparing else ['source'])
    if comparing:
        assert result['qwen']['evaluation'] == 'The voice drops out.'
        assert result['qwen']['acceptance'] == ('revise' if criteria else 'not_requested')
        assert result['qwen']['task_reasoning'] == 'All speech is intact.'
        if qwen_verdict == 'accept':
            assert result['qwen']['overruled_qwen_acceptance'] == 'accept'
        if criteria:
            assert call._delivery_reviews([candidate], recovery=False)[0]['review_status'] == 'complete'
        records = call.executor.context.state['reviews' if criteria else 'observations']
        assert {r['expert'] for r in records} == {'moss', 'qwen'}
        assert next(r for r in records if r['expert'] == 'qwen')['auditory_source'] == 'moss'
        assert all(r['evidence' if criteria else 'description'] == 'The voice drops out.' for r in records)
    else:
        assert result['qwen']['reason'] == 'The two knocks overlap the voice.'
        assert result['qwen']['task_reasoning'] == 'No knocks are audible.'
        assert result['qwen']['decision'] == 'reject'
        with pytest.raises(ValueError, match='Missing Listener Expert'):
            call._delivery_reviews([candidate], recovery=False)


@pytest.mark.parametrize('reply', [
    '{"decision":"allow","changes":{"description":"other source"},"task_reasoning":"louder"}',
    '{"decision":"adjust","changes":{},"task_reasoning":"clear"}',
    '{"decision":"reject","changes":{},"task_reasoning":""}',
    '{"decision":"allow","changes":{},"task_reasoning":"clear","tool":"run_python"}',
    'Here is a guess',
])
def test_qwen_unusable_predecision_never_retries(worker, monkeypatch, reply):
    call, source = worker
    calls = []

    def qwen(self, messages, temperature, *, response_format):
        calls.append(messages)
        return reply

    monkeypatch.setattr(RemoteTransport, '_request', qwen)
    monkeypatch.setattr(expert_review, 'review_audio', lambda expert, **request: dict(expert=expert, description='two knocks'))
    result = call.review(phase='pre', action=dict(tool='ACEStep-separate-tool'), sample_id=source,
                         question='Which knock?', criteria=[])
    assert len(calls) == 1
    assert not call.has_execution_evidence and not call.executor.context.state['reviews']
    assert result['qwen'] is None and result['qwen_error'] and result['acceptance'] == 'unassessed'
    report = call.close(status='incomplete', artifact_ids=[], conclusion='No pre-action permission')
    assert report['status'] == 'failure' and report['artifact_ids'] == []
    pre, = report['listener_reviews']
    assert pre['reviews'] == [{'expert': 'moss', 'description': 'two knocks'}] and pre['phase'] == 'pre'


def test_python_and_recursive_review_cannot_reach_models(worker, monkeypatch):
    call, source = worker
    monkeypatch.setattr(expert_review, 'review_audio', lambda *args, **kwargs: pytest.fail('expert called'))
    for phase in ('pre', 'post'):
        with pytest.raises(ValueError, match='SAM uses its own judge and CLAP'):
            call.review(phase=phase, action=dict(tool='sam-separation-tool'), sample_id=source, question='Listen', criteria=[])
    for name in ('run_python', 'ask_listener_experts'):
        with pytest.raises(ValueError, match='requires an available model'):
            call.review(phase='pre', action=dict(tool=name), sample_id=source, question='Listen', criteria=[])
    with pytest.raises(ValueError, match='Standalone listening'):
        call.review(action=dict(tool='run_python'), sample_id=source, question='Listen', criteria=[])
    for extra in ({'tool_result': {}}, {'final_arguments': {}}):
        with pytest.raises(ValueError, match='without execution results'):
            call.review(phase='pre', action={'tool': 'ACEStep-separate-tool', **extra},
                        sample_id=source, question='Listen', criteria=[])
    with pytest.raises(ValueError, match='reference must belong'):
        call.review(phase='pre', action={'tool': 'ACEStep-separate-tool'}, sample_id=source,
                    reference_sample_id=source, question='Listen', criteria=[])
    assert not call.has_execution_evidence


@pytest.mark.parametrize('finish,reply', [('length', '{"acceptance":'), ('stop', '{"acceptance":'),
                                          ('stop', '{"acceptance":"accept","task_reasoning":""}')])
def test_failed_qwen_post_delivers_same_wav_and_real_moss_verdict(worker, monkeypatch, finish, reply):
    call, source = worker
    args = dict(sample_id=source, instruction='Separate the knocks', track_name='percussion')
    result = call.tool('ACEStep-separate-tool', args)
    moss_review = {'expert': 'moss', 'judgment': 'revise', 'evidence': 'speech dropout'}
    monkeypatch.setattr(expert_review, 'review_audio', lambda expert, **kwargs: moss_review)
    calls = []

    def broken(request):
        calls.append(request)
        return httpx.Response(200, json={'choices': [{'finish_reason': finish, 'message': {'content': reply}}]})

    original_init = RemoteTransport.__init__
    monkeypatch.setattr(RemoteTransport, '__init__', lambda self, config:
                        original_init(self, config, transport=httpx.MockTransport(broken)))
    sid = result['sample_id']
    review = call.review(phase='post', action=dict(tool='ACEStep-separate-tool', original_arguments=args,
                                                  final_arguments=args, tool_result=result),
                        sample_id=sid, reference_sample_id=source, question='Check speech', criteria=['voice intact'])
    assert review['qwen'] is None and review['qwen_error']
    assert (review['acceptance'], review['review_status']) == ('revise', 'degraded')
    events = call.executor.context.directory / 'events'
    opinions = [json.loads(path.read_text()) for path in events.glob('*.json')
                if 'listener_moss_evidence' in path.read_text()]
    assert len(calls) == len(opinions) == 1 and opinions[0]['details']['review'] == moss_review
    assert call.executor.project.sample(result['sample_id']).duration == 1
    assert len(call.executor.project.state['assets']) == 2
    assert [r['expert'] for r in call.executor.context.state['reviews']] == ['moss']
    delivered = call.close(status='success', artifact_ids=[sid], conclusion='Please listen to the original candidate')
    record, = delivered['listener_reviews']
    assert (record['sample_id'], record['criteria'], record['reviews']) == (sid, ['voice intact'], [moss_review])
    assert record['review_status'] == 'degraded' and record['acceptance'] == 'revise'
    assert Path(call.parent.project.sample(sid).file_path).read_bytes() == Path(call.executor.project.sample(sid).file_path).read_bytes()


def test_partial_moss_never_confers_acceptance_or_pre_action_permission(worker, monkeypatch):
    call, source = worker
    args = dict(sample_id=source, instruction='Separate the knocks', track_name='percussion')
    sid = call.tool('ACEStep-separate-tool', args)['sample_id']
    def partial(expert, criteria, **kwargs):
        feedback = dict(expert=expert, status='incomplete', raw_text='<think>unfinished private reasoning',
                        reason='generation length', finish_reason='length')
        return feedback | (dict(judgment='accept', evidence='A knock.') if criteria else dict(description='A knock.'))
    monkeypatch.setattr(expert_review, 'review_audio', partial)
    def qwen(self, messages, temperature, **kwargs):
        context = json.loads(messages[1]['content'][0]['text'])
        assert 'raw_text' not in context['moss_listening']
        assert len([item for item in messages[1]['content'] if item['type'] == 'audio_url']) == 1
        if context['phase'] == 'pre':
            return json.dumps(dict(decision='allow', changes={}, task_reasoning='Proceed.'))
        return json.dumps(dict(acceptance='accept', task_reasoning='It matches.'))
    monkeypatch.setattr(RemoteTransport, '_request', qwen)
    pre = call.review(phase='pre', action=dict(tool='ACEStep-separate-tool'), sample_id=source,
                      question='Check the source', criteria=['voice intact'])
    assert pre['qwen'] is None and pre['review_status'] == 'incomplete' and pre['acceptance'] == 'unassessed'
    result = call.review(sample_id=sid, question='Check speech', criteria=['voice intact'])
    assert result['review_status'] == 'incomplete' and result['acceptance'] == 'unassessed'
    assert result['qwen']['acceptance'] == 'unassessed'
    assert not call.executor.context.state['reviews']
    delivery = call.close(status='success', artifact_ids=[sid], conclusion='Generation ended before review completed')
    assert delivery['status'] == 'incomplete' and delivery['artifact_ids'] == [sid]
    assert delivery['listener_reviews'][0]['reviews'][0] == partial('moss', ['voice intact'])
    assert Path(call.parent.project.sample(sid).file_path).read_bytes() == Path(call.executor.project.sample(sid).file_path).read_bytes()


@pytest.mark.parametrize('case', ['different criteria', 'ambiguous', 'superseded', 'input only', 'explicit'])
def test_incomplete_delivery_uses_only_identified_new_candidate(worker, monkeypatch, case):
    call, source = worker
    args = dict(sample_id=source, description='knock')
    separated = call.tool('sam-separation-tool', args)
    target, residual = separated['target_id'], separated['residual_id']
    monkeypatch.setattr(expert_review, 'review_audio', lambda *args, **kw: dict(expert='moss', evidence='a knock', judgment='accept'))
    monkeypatch.setattr(RemoteTransport, '_request', lambda *args, **kw: '{"acceptance":')
    ids = [source] if case == 'input only' else [target]
    if case == 'ambiguous':
        ids.append(residual)
    for sid in ids:
        call.review(sample_id=sid, reference_sample_id=source, question='Listen', criteria=['knock audible'])
    retained_stems = {target, residual}
    if case == 'superseded':
        newer = call.tool('sam-separation-tool', args)
        retained_stems.update((newer['target_id'], newer['residual_id']))
    with pytest.raises(ValueError, match='Missing Listener Expert'):
        call.close(status='success', artifact_ids=[target], conclusion='Did not cover the requested criteria')
    with pytest.raises(ValueError, match='Only samples produced'):
        call.close(status='success', artifact_ids=[source], conclusion='Invalid selection')
    explicit = [residual] if case == 'explicit' else []
    delivery = call.close(status='incomplete', artifact_ids=explicit, conclusion='No assessment of the voice')
    expected = {'different criteria': [target], 'explicit': [residual]}.get(case, [])
    assert delivery['artifact_ids'] == expected
    assert set(call.parent.project.state['assets']) == {source, *retained_stems}
    if expected:
        record, = delivery['listener_reviews']
        assert record['sample_id'] == expected[0] and record['acceptance'] == 'unassessed'
        assert record['review_status'] == 'incomplete' and delivery['status'] == 'incomplete'
        assert bool(record['reviews']) == (case == 'different criteria')
    else:
        assert delivery['status'] == 'failure'


def test_invalid_explicit_recovery_returns_reason_without_publishing_other_candidates(worker, monkeypatch):
    call, source = worker
    candidate = call.tool('sam-separation-tool', dict(sample_id=source, description='knock'))['target_id']
    monkeypatch.setattr(expert_review, 'review_audio', lambda *args, **kw: dict(expert='moss', evidence='knock', judgment='revise'))
    monkeypatch.setattr(RemoteTransport, '_request', lambda *args, **kw: '{"acceptance":')
    call.review(sample_id=candidate, question='Listen', criteria=['voice intact'])
    report = call.close(status='incomplete', artifact_ids=[source, candidate], conclusion='Recover selected audio')
    assert report['status'] == 'failure' and report['artifact_ids'] == []
    assert 'Selection rejected' in report['conclusion'] and set(call.parent.project.state['assets']) == {source}


@pytest.mark.parametrize('criteria, allowed', [([], ['not_requested']), (['keep speech'], ['accept', 'revise', 'uncertain'])])
def test_provider_constrains_the_actual_request_verdict(worker, monkeypatch, criteria, allowed):
    call, source = worker
    audio_paths = {'candidate': call.executor.project.sample(source).file_path}

    def qwen(self, messages, temperature, *, response_format):
        schema = response_format['json_schema']['schema']
        assert schema['properties']['acceptance']['enum'] == allowed
        return json.dumps({'task_reasoning': 'Speech is clear.', 'acceptance': allowed[0]})

    monkeypatch.setattr(RemoteTransport, '_request', qwen)
    result = expert_review.qwen_review(config={}, phase='standalone', criteria=criteria, audio_paths=audio_paths,
                                       timeline=[], moss_review=({'expert': 'moss', 'judgment': 'accept', 'evidence': 'Clear voice.'}
                                                                 if criteria else {'expert': 'moss', 'description': 'Clear voice.'}),
                                       action=None, question='Listen',
                                       delegation={'acceptance_criteria': ['keep speech']})
    assert result['acceptance'] == allowed[0]


def test_pre_edit_hears_both_existing_inputs(worker, monkeypatch):
    call, source = worker
    reference = call.tool('sam-separation-tool', dict(sample_id=source, description='knock'))['target_id']
    inputs = dict(sample_id=source, reference_sample_id=reference, instruction='Match the reference style')
    action = dict(tool='ACEStep-edit-tool', original_arguments=inputs, adjustments={})

    def independent(expert, **args):
        assert args['reference_path'] == call.executor.project.sample(reference).file_path
        assert args['candidate_path'] == call.executor.project.sample(source).file_path
        return dict(expert=expert, description='Source and reference heard')

    def judge(self, messages, temperature, *, response_format):
        context, reference_label, reference_part, source_label, source_part = messages[1]['content']
        ctx = json.loads(context['text'])
        assert ctx['proposed_action']['original_arguments'] == inputs
        expected = [('reference', reference), ('source', source)]
        assert [(entry['role'], entry['sample_id']) for entry in ctx['timeline']] == expected
        for (role, sid), label, part in zip(expected, [reference_label, source_label], [reference_part, source_part]):
            assert label['text'] == f'Audio: {role}'
            data = base64.b64decode(part['audio_url']['url'].split(',', 1)[1], validate=True)
            with open(call.executor.project.sample(sid).file_path, 'rb') as original:
                assert data == original.read()
        return json.dumps(dict(decision='allow', changes={}, task_reasoning='Source and existing style are clear'))

    monkeypatch.setattr(expert_review, 'review_audio', independent)
    monkeypatch.setattr(RemoteTransport, '_request', judge)
    result = call.review(sample_id=source, reference_sample_id=reference, question='Check the proposed style edit',
                         phase='pre', action=action, criteria=[])
    assert result['qwen']['decision'] == 'allow' and not call.executor.context.state['reviews']
