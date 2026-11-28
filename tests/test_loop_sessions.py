"""Native router and private DeepSeek sessions, with scripted model HTTP peers."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from native_fixture import native
from speech_agent.dsh import profile
from speech_agent.execution.catalogue import loop_tools
from speech_agent.execution.router import ToolRouter
from speech_agent.interfaces.http import backend
from test_service import Engines, service


def blocks(request, kind):
    return [block for message in request['messages'] if isinstance(message['content'], list)
            for block in message['content'] if block['type'] == kind]


def tool_results(request):
    return [json.loads(message['content']) for message in request['messages'] if message['role'] == 'tool']


def system_text(request):
    system = request['system']
    return system if isinstance(system, str) else '\n'.join(block['text'] for block in system)


@pytest.fixture
def bound(native):
    route = ToolRouter(native.config)
    root = 'session-private-worker-test'
    route.attach(native.service, root_id=root, generation=1)
    try:
        with backend(route) as (endpoint, token):
            def run(task):
                result = profile.run_dsh(task, native.workspace, endpoint, token, native.config, root_id=root)
                assert result.returncode == 0, result.stdout + result.stderr
            yield route, run
    finally:
        route.detach()


@pytest.fixture
def reviews_disabled(monkeypatch):
    requests = []
    def unexpected(self, **request):
        requests.append(request)
        raise AssertionError('Unexpected listener call')
    monkeypatch.setattr('speech_agent.execution.worker.WorkerCall.review', unexpected)
    return requests


@pytest.mark.parametrize('ending', ['budget', 'forbidden', 'workflow_finish', 'workflow_stop', 'empty',
                                    'explicit-failure', 'mixed-terminal'])
def test_two_independent_worker_calls(native, bound, reviews_disabled, ending):
    route, run = bound
    native.config['loop']['max_steps'] = 2
    native.config['loop']['worker_tools'].remove('ask_listener_experts')
    source = native.service.project.original_sample_id
    first_text = '{"status":"failure","artifact_ids":["unowned"],"conclusion":"return this verbatim"}'
    first_id = 'First private assignment'
    second_id = 'Independent second assignment'
    router_requests, first_requests, second_requests = [], [], []

    def decide(request):
        if any(t['function']['name'] == 'delegate_audio_edit' for t in request['tools']):
            router_requests.append(native.wire_requests[-1])
            step = len(router_requests)
            if step <= 2:
                return 'delegate_audio_edit', {'task': [first_id, second_id][step-1], 'input_ids': [source]}
            return 'Finished.'
        first = any(first_id in str(m['content']) for m in request['messages'] if m['role'] == 'user')
        history = first_requests if first else second_requests
        history.append(native.wire_requests[-1])
        if first:
            if len(history) == 1:
                return 'run_python', {'arguments': {'code': 'result = project.snapshot()'}}
            return first_text
        if len(history) == 1 or ending == 'budget':
            return 'run_python', {'arguments': {'code': 'result = project.snapshot()'}}
        return {
            'forbidden': ('ask_listener_experts', {'arguments': {'sample_id': source, 'question': 'Describe it.'}}),
            'workflow_finish': ('workflow_finish', {'summary': 'Finish root'}),
            'workflow_stop': ('workflow_stop', {'reason': 'Stop root'}),
            'explicit-failure': ('fail_delegation', {'reason': 'Reference unavailable.'}),
            'empty': '   ',
            'mixed-terminal': [('run_python', {'arguments': {'code': f'result = project.add_clip({source!r}).source.sample_id'}}),
                               ('fail_delegation', {'reason': 'Mixed failure'})],
        }[ending]

    native.script[:] = [decide]
    run('Evaluate two independent delegated assignments')
    assert len(router_requests) == 3 and len(first_requests) == len(second_requests) == 2
    assert not reviews_disabled
    assert len(route.workers) == 2
    (first_session, (first_call, first)), (second_session, (second_call, second)) = route.workers.items()
    assert first_session != second_session and first_call != second_call
    assert first.result == dict(status='success', conclusion=first_text, artifact_ids=[])
    assert second.result['status'] == 'failure' and not second.result['artifact_ids']
    assert second.result['conclusion'].strip()
    if ending == 'budget':
        assert 'budget' in second.result['conclusion'].lower()
    if ending == 'explicit-failure':
        assert second.result['conclusion'] == 'Reference unavailable.'
    assert first.executor.context.state['tool_calls'] == 1
    assert second.executor.context.state['tool_calls'] == (2 if ending == 'budget' else 1)
    assert not second.executor.project.clips()
    assert not native.service.context.state.get('completion_report') and not native.service.context.state.get('stopped')

    root_uses, root_results = blocks(router_requests[-1], 'tool_use'), blocks(router_requests[-1], 'tool_result')
    assert [b['id'] for b in root_uses] == [b['tool_use_id'] for b in root_results] == [first_call, second_call]
    assert tool_results(native.requests[-1]) == [first.result, second.result]
    first_use, = blocks(first_requests[-1], 'tool_use')
    first_result, = blocks(first_requests[-1], 'tool_result')
    assert first_use['name'] == 'run_python' and first_result['tool_use_id'] == first_use['id']
    assert first_use['id'] not in json.dumps(router_requests + second_requests)
    assert first_id not in json.dumps(second_requests)
    assert second_id not in json.dumps(first_requests)

    roles_dir = Path(__file__).resolve().parents[1] / 'dsh_plugins' / 'roles'
    procedures = {role: [p.read_text().strip() for p in (roles_dir/role).glob('*.md')]
                  for role in ['worker', 'router']}
    for role, history in [('router', router_requests), ('worker', first_requests + second_requests)]:
        for request in history:
            assert all(body in system_text(request) for body in procedures[role])
            assert all(body not in system_text(request) for body in procedures['router' if role == 'worker' else 'worker'])
            definitions = {t['name']: t['input_schema'] for t in request['tools']}
            names = set(loop_tools(native.config, role))
            if role == 'worker':
                assert set(definitions) == names | {'deliver_worker_audio', 'fail_delegation'}
                assert set(definitions['skill']['properties']) == {'name'}
                for name in names - {'skill'}:
                    assert set(definitions[name]['properties']) == {'arguments'}
                    assert definitions[name]['required'] == ['arguments']
                assert 'code' in definitions['run_python']['properties']['arguments']['properties']
                assert {'workflow_finish', 'workflow_stop', 'select_worker_audio', 'ask_qwen'}.isdisjoint(definitions)
            else:
                assert set(definitions) == names
                assert set(definitions['delegate_audio_edit']['properties']) == {
                    'task', 'input_ids', 'constraints', 'acceptance_criteria', 'require_listener', 'transcript_input_ids'}
    store = Path(native.config['_dsh_session']['store'])
    sessions = [json.loads(p.read_text().splitlines()[0]) for p in store.glob('*/*/session.v4.jsonl')]
    assert {s['id'] for s in sessions if s.get('agentPreset') == 'sound-worker'} == {first_session, second_session}



def test_worker_rejects_batched_edits_then_applies_them_one_step_at_a_time(native, bound):
    route, run = bound
    source = native.service.project.original_sample_id
    root_playlist = deepcopy(native.service.project.state['playlist'])
    add = ('run_python', {'arguments': {'code': f'result = project.add_clip({source!r}).clip_id'}})
    history, counts, playlists = [], [], []

    def decide(request):
        if any(t['function']['name'] == 'delegate_audio_edit' for t in request['tools']):
            if tool_results(request):
                return 'Done.'
            return 'delegate_audio_edit', {'task': 'Prepare a private clip.', 'input_ids': [source]}
        worker, = [w for _, w in route.workers.values()]
        counts.append(worker.executor.context.state['tool_calls'])
        playlists.append(deepcopy(worker.executor.project.state['playlist']))
        wire = native.wire_requests[-1]
        history.append(wire)
        if len(history) == 1:
            return [add, add]
        if len(history) == 2:
            return add
        if len(history) == 3:
            reply = blocks(wire, 'tool_result')[-1]['content']
            text = reply if isinstance(reply, str) else reply[0]['text']
            clip_id = json.loads(text)['result']
            return 'run_python', {'arguments': {'code': f'project.update_clip({clip_id!r}, gain=.5)'}}
        return 'Private clip prepared.'

    native.script[:] = [decide]
    run('Prepare a private clip.')
    worker, = [w for _, w in route.workers.values()]
    assert counts == [0, 0, 1, 2]
    assert playlists[0] == playlists[1]
    calls = blocks(history[-1], 'tool_use')
    results = blocks(history[-1], 'tool_result')
    assert [r['tool_use_id'] for r in results] == [c['id'] for c in calls]
    assert len(results) == 4
    assert all('at most one tool call per response' in system_text(wire) for wire in history)
    for denied in results[:2]:
        assert denied['is_error'] and 'None of the tool calls in this response ran' in str(denied['content'])
    assert all(not r.get('is_error') for r in results[2:])
    clip, = worker.executor.project.clips()
    assert (clip.source.sample_id, clip.gain) == (source, .5)
    assert worker.result == dict(status='success', artifact_ids=[], conclusion='Private clip prepared.')
    assert native.service.project.state['playlist'] == root_playlist


def test_worker_uses_error_to_correct_the_next_step(native, bound, reviews_disabled):
    route, run = bound
    source = native.service.project.original_sample_id
    private_history = []
    native.config['loop']['max_steps'] = 3

    def decide(request):
        if any(t['function']['name'] == 'delegate_audio_edit' for t in request['tools']):
            if any(m['role'] == 'tool' for m in request['messages']):
                return 'Done.'
            return 'delegate_audio_edit', {'task': 'Add the source to a private playlist.', 'input_ids': [source]}
        private_history.append(native.wire_requests[-1])
        if len(private_history) == 1:
            return 'run_python', {'arguments': {'code': "project.add_clip('missing-sample')"}}
        if len(private_history) == 2:
            return 'run_python', {'arguments': {'code': f'result = project.add_clip({source!r}).source.sample_id'}}
        return 'Added the valid source.'

    native.script[:] = [decide]
    original = deepcopy(native.service.project.state['playlist'])
    run('Prepare the input for review.')
    worker, = [w for _, w in route.workers.values()]
    assert worker.result == dict(status='success', artifact_ids=[], conclusion='Added the valid source.')
    assert native.service.project.state['playlist'] == original
    clip, = worker.executor.project.clips()
    assert clip.source.sample_id == source
    assert not reviews_disabled
    failed, succeeded = blocks(private_history[-1], 'tool_result')
    attempts = blocks(private_history[-1], 'tool_use')
    assert [failed['tool_use_id'], succeeded['tool_use_id']] == [b['id'] for b in attempts]
    assert failed['is_error'] and 'missing-sample' in json.dumps(failed['content'])
    assert not succeeded.get('is_error') and source in json.dumps(succeeded['content'])


def test_router_skill_tool_loads_only_the_packaged_router_procedures(native):
    names = ['using-sound-editing-superpowers', 'planning-sound-edits', 'delegating-audio-work',
             'finishing-sound-editing']
    native.script[:] = [[('skill', {'name': name}) for name in names + ['reviewing-audio', 'arranging-audio-clips']]]
    result = profile.run_dsh('Inspect router procedures', native.workspace, native.endpoint,
                             'fixture-token', native.config)
    assert result.returncode == 0, result.stdout + result.stderr
    responses = [m['content'] for m in native.requests[-1]['messages'] if m['role'] == 'tool']
    assert len(responses) == len(names) + 2
    directory = Path(__file__).parents[1]/'dsh_plugins/roles/router'
    for name, response in zip(names, responses):
        filename = 'skill.md' if name == names[0] else name+'.md'
        assert (directory/filename).read_text().strip() in response
    for name, response in zip(['reviewing-audio', 'arranging-audio-clips'], responses[-2:]):
        assert name in response and 'unknown' in response


def test_worker_loads_nested_skill_pages_on_demand(native, bound):
    _, run = bound
    directory = Path(__file__).parents[1] / 'dsh_plugins/roles/worker'
    pages = {'-'.join(p.relative_to(directory).with_suffix('').parts): p.read_text().strip()
             for p in sorted(directory.glob('*/**/*.md'))}
    assert {'editing-audio-auk-wording', 'editing-audio-auk-accent', 'generating-audio-auk-reference-voice'} <= pages.keys()
    names = list(pages)
    native.config['loop']['max_steps'] = len(names) + 1
    routers, workers = [], []

    def decide(request):
        if any(t['function']['name'] == 'delegate_audio_edit' for t in request['tools']):
            routers.append(native.wire_requests[-1])
            if len(routers) == 1:
                return 'delegate_audio_edit', {'task': 'Read the audio procedures.', 'input_ids': [native.service.project.original_sample_id]}
            return 'Done.'
        workers.append(request)
        if len(workers) <= len(names):
            return 'skill', {'name': names[len(workers) - 1]}
        return 'Read the requested procedures.'

    native.script[:] = [decide]
    run('Check which procedures the worker can read.')
    catalog = '\n'.join(m['content'] for m in workers[0]['messages'] if m['role'] == 'user')
    assert all(name in catalog for name in names)
    assert all(body not in catalog and body not in system_text(workers[0]) for body in pages.values())
    responses = [m['content'] for m in workers[-1]['messages'] if m['role'] == 'tool']
    assert len(responses) == len(pages)
    for response, body in zip(responses, pages.values()):
        assert body in response
    assert all(name not in json.dumps(routers) for name in names)


def test_sam_runs_directly_with_listener_available(native, bound, reviews_disabled, monkeypatch):
    _, run = bound
    native.config['plugins']['separation']['enabled'] = True
    native.config['model_services']['enabled'] = ['sam']
    engine = Engines()
    monkeypatch.setattr('speech_agent.models.EngineManager', lambda config: engine)
    source = native.service.project.original_sample_id
    observed = []

    def decide(request):
        results = tool_results(request)
        tools = {t['function']['name']: t['function'] for t in request['tools']}
        if 'delegate_audio_edit' in tools:
            return 'Done.' if results else ('delegate_audio_edit', {'task': 'Separate speech.', 'input_ids': [source]})
        if not results:
            assert 'ask_listener_experts' in tools
            schema = tools['sam-separation-tool']['parameters']
            assert set(schema['properties']) == {'arguments'} and schema['additionalProperties'] is False
            return 'sam-separation-tool', {'arguments': {'sample_id': source, 'description': 'speech'}}
        observed.extend(results)
        return 'Separated the speech.'

    native.script[:] = [decide]
    run('Separate speech.')
    result, = observed
    assert result['scores'] == {'Overall': 3.}
    assert result['scored_sample_id'] == result['target_id'] != result['residual_id']
    assert len(engine.calls) == 1 and not reviews_disabled


@pytest.mark.parametrize('mode, phased, expected_runs', [
    ('off', ['standalone'], 1),
    ('allow', ['pre', 'post'], 1),
    ('adjust', ['pre', 'post'], 1),
    ('wrong_target', ['pre'], 0),
    ('wrong_field', ['pre'], 0),
    ('reject', ['pre'], 0),
    ('pre_failed', ['pre'], 0),
    ('post_failed', ['pre', 'post'], 1),
    ('revise', ['pre', 'post'], 1),
])
def test_locate_process_review_publish_and_adopt(native, bound, monkeypatch, mode, phased, expected_runs):
    route, run = bound
    native.config['plugins']['editing']['enabled'] = True
    native.config['model_services']['enabled'] = ['stable_audio']
    engine = Engines()
    monkeypatch.setattr('speech_agent.models.EngineManager', lambda cfg: engine)
    moss_calls, qwen_calls, executed = [], [], []

    def edit(source_path, instruction, output_dir, **params):
        executed.append(instruction)
        data, rate = sf.read(source_path)
        output = Path(output_dir) / 'edited.wav'
        sf.write(output, data * .4, rate, subtype='FLOAT')
        return dict(audio_path=str(output), metadata={'operation': params['operation']})

    monkeypatch.setattr(engine, 'stable_audio', edit, raising=False)
    task = 'Soften the second tap and review the edited audio.'
    constraints = ['Keep the speech intact.']
    criteria = ['Preserve the steady background.']

    def review_audio(expert, **request):
        assert expert == 'moss'
        audio = {'candidate': sf.read(request['candidate_path'])}
        if request['reference_path'] is not None:
            audio['reference'] = sf.read(request['reference_path'])
        if request['criteria']:
            assert 'Heard the second tap.' not in request['question']
            review = dict(expert=expert, judgment='revise' if mode == 'revise' else 'accept',
                          evidence='Background changed.' if mode == 'revise' else 'Background retained.')
        else:
            review = dict(expert=expert, description='Heard the second tap.')
        moss_calls.append((audio, review))
        return review

    def qwen_review(*, phase, criteria, audio_paths, **context):
        audio = {role: sf.read(path) for role, path in audio_paths.items()}
        qwen_calls.append((phase, context, audio))
        if mode in ('pre_failed', 'post_failed') and mode == phase + '_failed':
            raise RuntimeError('scripted expert failure')
        if phase != 'pre':
            return dict(model='fixture-qwen', acceptance='revise' if mode == 'revise' else 'accept',
                        evaluation='Background changed.' if mode == 'revise' else 'Background retained.')
        changes = {'adjust': {'instruction': 'Soften the second sharp tap.'}, 'wrong_target': {'instruction': 'Remove the speech.'},
                   'wrong_field': {'sample_id': 'another private sample'}}.get(mode, {})
        decision = 'reject' if mode == 'reject' else 'adjust' if changes else 'allow'
        return dict(model='fixture-qwen', decision=decision, changes=changes, reason='Scripted localization.')

    monkeypatch.setattr('speech_agent.perception.expert_review.review_audio', review_audio)
    monkeypatch.setattr('speech_agent.perception.expert_review.qwen_review', qwen_review)
    project = native.service.project
    source = project.original_sample_id
    original_playlist = deepcopy(project.state['playlist'])
    clip_id, = original_playlist['clips']
    args = {'sample_id': source, 'instruction': 'Soften the second tap.', 'mode': 'audio_to_audio', 'strength': .4}
    private_history, outcomes, root_before_adoption = [], [], []

    def decide(request):
        results = tool_results(request)
        if any(t['function']['name'] == 'delegate_audio_edit' for t in request['tools']):
            if not results:
                return 'delegate_audio_edit', dict(task=task, input_ids=[source], constraints=constraints,
                                                  acceptance_criteria=criteria)
            if len(results) == 1:
                root_before_adoption.append(deepcopy(project.state['playlist']))
                if results[0]['status'] != 'success':
                    return 'No candidate adopted.'
                return 'run_python', {'code': f"project.replace_clip({clip_id!r}, {results[0]['artifact_ids']!r})"}
            if len(results) == 2:
                return 'run_python', {'code': 'render_mix()'}
            if len(results) == 3:
                return 'workflow_finish', {'render_id': results[-1]['render_id'], 'summary': 'Publish the edit.'}
            return 'Done.'
        private_history.append(native.wire_requests[-1])
        if not results:
            call = {'arguments': args}
            if mode != 'off':
                call['perception'] = {'intent': 'Soften the second tap without losing speech.',
                                      'adjustments': {'instruction': {'choices': ['Soften the second sharp tap.']}},
                                      'start_seconds': 0.02, 'end_seconds': 0.05}
            return 'StableAudio-edit-tool', call
        outcome = results[0]
        if len(results) == 1:
            outcomes.append(outcome)
        if outcome.get('status') in ('rejected', 'pre_failed') or mode == 'revise':
            return 'fail_delegation', {'reason': 'Insufficient evidence or candidate requires revision.'}
        raw = outcome.get('tool_result', outcome)
        if mode == 'off' and len(results) == 1:
            return 'ask_listener_experts', {'arguments': dict(sample_id=raw['sample_id'], reference_sample_id=source,
                                                              question='Did the background survive?', criteria=criteria)}
        return 'deliver_worker_audio', {'sample_ids': [raw['sample_id']], 'summary': 'Publish the edit.'}

    native.script[:] = [decide]
    run(task)
    out, = outcomes
    assert root_before_adoption == [original_playlist]
    assert len(executed) == expected_runs
    assert executed == (['Soften the second sharp tap.' if mode == 'adjust' else args['instruction']] if expected_runs else [])
    assert [phase for phase, _, _ in qwen_calls] == phased
    assert len(moss_calls) == len(qwen_calls)
    for (phase, context, qwen_audio), (audio, review) in zip(qwen_calls, moss_calls):
        assert list(qwen_audio) == [entry['role'] for entry in context['timeline']]
        assert context['moss_review'] == review
        assert context['delegation']['constraints'] == constraints
        if phase in ('pre', 'post'):
            assert context['action']['tool'] == 'StableAudio-edit-tool'
            assert context['action']['original_arguments'] == args
            assert context['action']['adjustments'] == {'instruction': {'choices': ['Soften the second sharp tap.']}}
            assert all(r['source_start'] == 0.02 and r['source_end'] == 0.05 for r in context['timeline'])
        for region in context['timeline']:
            assert set(region) == {'sample_id', 'role', 'source_start', 'source_end', 'source_duration'}
            samples, rate = audio['reference' if region['role'] == 'reference' else 'candidate']
            qwen_samples, qwen_rate = qwen_audio[region['role']]
            assert qwen_rate == rate
            np.testing.assert_array_equal(samples, qwen_samples)
            assert len(samples) == round((region['source_end'] - region['source_start']) * rate)
            np.testing.assert_allclose(samples, .1 if region['sample_id'] == source else .04, atol=1e-6)
        if phase == 'post':
            assert moss_calls[0][1]['description'] not in json.dumps(context)
            assert context['action']['tool_result'] == out['tool_result']
            assert context['action']['final_arguments'] == out['final_arguments']
            assert [r['sample_id'] for r in context['timeline']] == [source, out['tool_result']['sample_id']]
    worker, = [w for _, w in route.workers.values()]
    for request in private_history:
        uses, results = blocks(request, 'tool_use'), blocks(request, 'tool_result')
        assert [b['id'] for b in uses] == [b['tool_use_id'] for b in results]
    assert 'data:audio' not in json.dumps(native.wire_requests)
    if mode != 'off':
        assert out['tool'] == 'StableAudio-edit-tool' and out['original_arguments'] == args
    if expected_runs == 0:
        assert out['status'] == ('pre_failed' if mode == 'pre_failed' else 'rejected')
        assert out['reason'].strip() and 'tool_result' not in out
        assert worker.result['status'] == 'failure' and worker.result['artifact_ids'] == []
        if mode == 'pre_failed':
            pre = out['listener']['pre']
            assert pre['qwen'] is None and 'scripted expert failure' in pre['qwen_error']
            assert pre['reviews'][0]['description'] == 'Heard the second tap.'
            assert worker.result['listener_reviews'][0]['phase'] == 'pre'
        assert set(worker.executor.project.state['assets']) == {source}
        return
    raw = out if mode == 'off' else out['tool_result']
    assert raw['sample_id'] in worker.executor.project.state['assets']
    if mode != 'off':
        assert out['final_arguments'] == args | {'instruction': executed[0]}
        assert out['status'] == 'executed'
        assert [r['expert'] for r in out['listener']['pre']['reviews']] == ['moss']
    if mode == 'post_failed':
        post = out['listener']['post']
        assert post['review_status'] == 'degraded' and post['qwen'] is None
        assert post['acceptance'] == 'accept' and 'scripted expert failure' in post['qwen_error']
        assert post['reviews'][0]['evidence'] == 'Background retained.'
    if mode == 'revise':
        post = out['listener']['post']
        assert [r['judgment'] for r in post['reviews']] == ['revise']
        assert post['qwen']['acceptance'] == 'revise' and worker.result['status'] == 'incomplete'
        assert worker.result['artifact_ids'] == [raw['sample_id']]
        assert Path(project.sample(raw['sample_id']).file_path).read_bytes() == Path(worker.executor.project.sample(raw['sample_id']).file_path).read_bytes()
        assert project.state['playlist'] == original_playlist
        return
    assert worker.result['status'] == 'success'
    assert worker.result['artifact_ids'] == [raw['sample_id']]
    assert set(project.state['assets']) == {source, raw['sample_id']}
    assert project.clips()[0].source.sample_id == raw['sample_id']
    audio, rate = sf.read(native.service.output_directory/'output.wav')
    assert rate == 24000 and len(audio) == 2400
    np.testing.assert_allclose(audio, .04, atol=1e-6)


@pytest.mark.parametrize('ending', ['normal', 'unassessed', 'explicit', 'close_check', 'budget', 'unselected', 'invalid_id'])
def test_router_receives_selected_sam_wav_with_partial_listening(native, bound, monkeypatch, ending):
    route, run = bound
    native.config['plugins']['separation']['enabled'] = True
    native.config['model_services']['enabled'] = ['sam']
    if ending == 'budget':
        native.config['loop']['max_steps'] = 2
    engine = Engines()
    monkeypatch.setattr('speech_agent.models.EngineManager', lambda config: engine)
    heard = []
    def listen(expert, **args):
        heard.append(Path(args['candidate_path']).read_bytes())
        feedback = dict(expert='moss', judgment='accept', evidence='The background is intact.')
        if ending == 'unassessed':
            feedback.update(status='incomplete', finish_reason='length', raw_text='The background is intact. Verdict: accept')
        return feedback
    def truncated_qwen(**args):
        raise ValueError('Truncated Qwen JSON')
    monkeypatch.setattr('speech_agent.perception.expert_review.review_audio', listen)
    monkeypatch.setattr('speech_agent.perception.expert_review.qwen_review', truncated_qwen)
    project = native.service.project
    source = project.original_sample_id
    playlist = deepcopy(project.state['playlist'])
    criteria = ['Preserve the background.']
    descriptor, router_results = {}, []

    def decide(request):
        results = tool_results(request)
        if any(t['function']['name'] == 'delegate_audio_edit' for t in request['tools']):
            if not results:
                brief = dict(task='Remove speech and return the residual.', input_ids=[source], acceptance_criteria=criteria)
                if ending == 'close_check':
                    brief['transcript_input_ids'] = [source]
                return 'delegate_audio_edit', brief
            if len(results) == 1:
                router_results.append(results[0])
                ids = results[0].get('artifact_ids', [])
                if ids:
                    return 'run_python', {'code': f"result = Path(project.sample({ids[0]!r}).file_path).read_bytes()[:4].hex()"}
                if ending == 'unselected':
                    pair, = results[0]['sam_pairs']
                    return 'delegate_audio_edit', dict(task='Inspect both stems.',
                                                       input_ids=[pair['target_id'], pair['residual_id']])
            else:
                router_results.append(results[-1])
            return 'Finished reviewing the handoff.'
        if any('Inspect both stems.' in str(m['content']) for m in request['messages'] if m['role'] == 'user'):
            if not results:
                code = ("result = {sid: Path(project.sample(sid).file_path).read_bytes()[:4].hex() "
                        "for sid in project.snapshot()['assets']}")
                return 'run_python', {'arguments': {'code': code}}
            assert results[-1]['result'] == {descriptor[key]: b'RIFF'.hex() for key in ('target_id', 'residual_id')}
            return 'Read both stems.'
        if not results:
            return 'sam-separation-tool', {'arguments': {'sample_id': source, 'description': 'speech'}}
        descriptor.update(results[0])
        if ending == 'unselected':
            return 'fail_delegation', {'reason': 'No output selected for listening.'}
        candidate = descriptor['residual_id']
        if len(results) == 1:
            return 'ask_listener_experts', {'arguments': dict(sample_id=candidate, reference_sample_id=source,
                                                              question=criteria[0], criteria=criteria)}
        if ending == 'invalid_id':
            return 'deliver_worker_audio', {'sample_ids': [source], 'summary': 'An input ID cannot be published.'}
        if ending == 'explicit':
            return 'fail_delegation', {'reason': 'Qwen reasoning unavailable.', 'sample_ids': [candidate]}
        return 'deliver_worker_audio', {'sample_ids': [candidate], 'summary': 'MOSS heard the preserved background.'}

    native.script[:] = [decide]
    run('Review a separated candidate.')
    worker = next(iter(route.workers.values()))[1]
    result = router_results[0]
    candidate, sibling = descriptor['residual_id'], descriptor['target_id']
    assert len(engine.calls) == 1
    assert project.state['playlist'] == playlist
    if ending == 'invalid_id':
        assert result['status'] == 'failure' and result['artifact_ids'] == []
        assert len(heard) == 1 and 'selection rejected' in result['conclusion'].lower()
        assert 'sam_pairs' not in result and set(project.state['assets']) == {source}
        return
    assert result['sam_pairs'] == [dict(source_id=source, description='speech', target_id=sibling, residual_id=candidate)]
    assert set(project.state['assets']) == {source, sibling, candidate}
    for sid in (sibling, candidate):
        published = Path(project.sample(sid).file_path).read_bytes()
        assert published == Path(worker.executor.project.sample(sid).file_path).read_bytes()
    if ending == 'unselected':
        assert not heard and result['status'] == 'failure' and result['artifact_ids'] == []
        assert router_results[1] == dict(status='success', artifact_ids=[], conclusion='Read both stems.')
        return
    assert result['status'] == ('success' if ending == 'normal' else 'incomplete')
    assert result['artifact_ids'] == [candidate] and router_results[1]['result'] == b'RIFF'.hex()
    assert len(heard) == 1
    evidence, = result['listener_reviews']
    assert evidence['sample_id'] == candidate and evidence['criteria'] == criteria
    if ending == 'unassessed':
        assert evidence['review_status'] == 'incomplete' and evidence['acceptance'] == 'unassessed'
    else:
        assert evidence['review_status'] == 'degraded' and evidence['acceptance'] == 'accept'
    assert 'The background is intact.' in str(evidence) and 'Truncated Qwen JSON' in str(evidence)
    if ending == 'close_check':
        assert 'transcri' in result['conclusion'].lower()
    if ending == 'budget':
        assert 'budget' in result['conclusion'].lower()


def test_python_edit_returns_rounded_negative_zero_in_the_same_call(native, bound):
    _, run = bound
    native.script[:] = [('run_python', {'code': """
clip = project.clips()[0]
project.update_clip(clip.clip_id, gain=clip.gain * .5)
result = {'levels': [round(-3.64e-10, 9)]}
""" }), 'Done.']
    run('Reduce the existing clip gain and return the rounded measurement.')
    response, = tool_results(native.requests[-1])
    value, = response['result']['levels']
    assert value == 0 and not np.signbit(value)
    assert native.service.project.clips()[0].gain == .5
    assert native.service.context.state['tool_calls'] == 1


def test_numeric_authorization_single_output_and_missing_reference(native, bound, monkeypatch):
    route, run = bound
    for plugin in ('generation', 'editing', 'separation'):
        native.config['plugins'][plugin]['enabled'] = True
    native.config['model_services']['enabled'] = ['stable_audio', 'ace_step', 'auk']
    engine = Engines()
    calls, reviews, results = [], [], []
    def model(source, instruction, directory, *, operation, **params):
        calls.append((operation, params))
        return dict(audio_path=source, metadata={'operation': operation})
    monkeypatch.setattr(engine, 'stable_audio', model, raising=False)
    monkeypatch.setattr(engine, 'ace_step', model, raising=False)
    monkeypatch.setattr('speech_agent.models.EngineManager', lambda cfg: engine)

    def review(self, *, phase, question, **kwargs):
        reviews.append((phase, kwargs['sample_id']))
        changes = {'strength': .45} if question == 'within range' else {'strength': .6} if question == 'outside range' else {}
        answer = (dict(decision='adjust' if changes else 'allow', changes=changes, reason=question)
                  if phase == 'pre' else dict(acceptance='not_requested', evaluation='Listened.'))
        return dict(phase=phase, qwen=answer, reviews=[])
    monkeypatch.setattr('speech_agent.execution.worker.WorkerCall.review', review)
    source = native.service.project.original_sample_id
    stable = dict(sample_id=source, instruction='Keep the voiced tone.', mode='audio_to_audio', strength=.4)
    actions = [('StableAudio-edit-tool', dict(arguments=stable, perception={
        'intent': intent, 'adjustments': {'strength': {'minimum': .4, 'maximum': .5}}}))
        for intent in ('within range', 'outside range')]
    actions += [
        ('ACEStep-separate-tool', {'arguments': dict(sample_id=source, instruction='Isolate the vocals.', track_name='vocals'),
                                   'perception': {'intent': 'Listen to the vocal stem.'}}),
        ('AuK-generate-tool', {'arguments': {'instruction': 'Generate a voice.'}, 'perception': {'intent': 'Listen first.'}}),
    ]
    def decide(request):
        outputs = tool_results(request)
        if any(t['function']['name'] == 'delegate_audio_edit' for t in request['tools']):
            return 'Finished.' if outputs else ('delegate_audio_edit', {'task': 'Check model parameters.', 'input_ids': [source]})
        if len(outputs) < len(actions):
            return actions[len(outputs)]
        results.extend(outputs)
        return 'Finished these checks.'
    native.script[:] = [decide]
    run('Check how the worker handles authorized ranges.')
    assert [r['status'] for r in results] == ['executed', 'rejected', 'executed', 'pre_failed']
    assert [op for op, _ in calls] == ['audio_to_audio', 'extract']
    assert calls[0][1]['strength'] == .45
    assert reviews == [('pre', source), ('post', results[0]['tool_result']['sample_id']), ('pre', source),
                       ('pre', source), ('post', results[2]['tool_result']['sample_id'])]
    worker, = [w for _, w in route.workers.values()]
    assert worker.result['status'] == 'success'
