"""Our profile must mount native workers with bounded authority and lifetime."""
import json
import threading
import pytest

from speech_agent.dsh.profile import run_dsh
from speech_agent.dsh.conversation import Conversation
from test_native_task_context import native
from test_service import service


def contents(body):
    return '\n'.join(str(m.get('content', '')) for m in body['messages'])


def is_worker(body):
    return any('You are a delegated audio worker' in str(m.get('content', ''))
               for m in body['messages'] if m['role'] == 'system')


@pytest.mark.parametrize('effort', ['off', 'max'])
def test_parallel_workers_finish_before_parent_continues_and_cannot_mutate(native, effort):
    native.config['dsh']['reasoning_effort'] = effort
    barrier = threading.Barrier(2, timeout=6)
    finished = []
    main_steps = []
    child_steps = {}
    clip_id = native.service.project.clips()[0].clip_id
    def respond(body):
        if is_worker(body):
            names = {x['function']['name'] for x in body['tools']}
            assert {'playing_inspect', 'todo_write', 'skill'} <= names
            assert not names & {'workflow_finish', 'workflow_stop', 'mixing_render',
                                'playing_update', 'playing_replace', 'subagent', 'subagent_fork'}
            label = 'A' if 'worker-current-A' in contents(body) else 'B'
            child_steps[label] = child_steps.get(label, 0) + 1
            if child_steps[label] == 1:
                barrier.wait()
                return [('playing_update', {'clip_id': clip_id, 'properties': {'gain': 7}}),
                        ('workflow_finish', {'summary': 'Illicit child completion'})]
            assert any(m['role'] == 'tool' for m in body['messages'])
            finished.append(label)
            return 'worker-result-'+label
        main_steps.append(body)
        if len(main_steps) == 1:
            return [(tool, {'description': label, 'prompt': 'Analyze worker-current-'+label})
                    for tool, label in [('subagent', 'A'), ('subagent_fork', 'B')]]
        assert sorted(finished) == ['A', 'B']
        assert 'worker-result-A' in contents(body) and 'worker-result-B' in contents(body)
        return 'Collected both workers.'
    native.script[:] = [respond]
    result = run_dsh('Delegate independent analyses', native.workspace, native.endpoint,
                     'fixture-token', native.config)
    assert result.returncode == 0, result.stderr+result.stdout
    assert len(main_steps) == 2 and sorted(finished) == ['A', 'B']
    for request in native.requests:
        assert request['thinking'] == {'type': 'disabled' if effort == 'off' else 'enabled'}
        if effort == 'off':
            assert 'output_config' not in request
        else:
            assert request['output_config'] == {'effort': 'max'}
    assert native.service.project.clips()[0].gain == 1
    assert not native.service.context.state.get('completion_report')


def test_fork_inherits_completed_turn_and_explicit_new_context(native):
    children = []
    def respond(body):
        if is_worker(body):
            children.append(body)
            return 'checked-new-asset'
        if any(m['role'] == 'tool' for m in body['messages']):
            return 'Parent collected result.'
        return ('subagent_fork', {'description': 'Check candidate',
                                 'prompt': 'Current request: verify asset-new with evidence-new.'})
    with Conversation(native.config, native.workspace, 'fork-parent', native.endpoint, 'fixture-token') as parent:
        native.script[:] = ['old-answer-marker']
        assert parent.run('completed-turn-marker')['returncode'] == 0
        native.script[:] = [respond]
        assert parent.run('root-only-new-marker')['returncode'] == 0
    assert len(children) == 1
    text = contents(children[0])
    assert 'completed-turn-marker' in text and 'old-answer-marker' in text
    assert 'asset-new' in text and 'evidence-new' in text
    assert 'root-only-new-marker' not in text


def test_disabled_subagents_are_absent_from_first_request(native):
    native.config['dsh']['subagents']['enabled'] = False
    result = run_dsh('Analyze', native.workspace, native.endpoint, 'fixture-token', native.config)
    assert result.returncode == 0, result.stderr+result.stdout
    names = {t['function']['name'] for t in native.requests[0]['tools']}
    assert not names & {'subagent', 'subagent_fork'}


def test_worker_can_create_candidate_without_changing_playback(native):
    native.config['model_services'] = {'enabled': ['sam', 'auk']}
    for plugin in ('editing', 'separation', 'generation', 'omni-lens'):
        native.config['plugins'][plugin] = {'enabled': True}
    native.service.config.update(native.config)
    before = native.service.project.snapshot()['playlist']
    worker_calls = []
    def respond(body):
        if is_worker(body):
            names = {t['function']['name'] for t in body['tools']}
            assert {'AuK-edit-tool', 'AuK-generate-tool', 'sam-separation-tool', 'omni_review'} <= names
            assert not any(name.startswith(('StableAudio', 'ACEStep')) for name in names)
            worker_calls.append(body)
            if len(worker_calls) == 1:
                return ('AuK-edit-tool', {'sample_id': native.service.project.original_sample_id,
                                         'instruction': 'Say goodbye'})
            assert any(m['role'] == 'tool' and 'sample_id' in str(m['content']) for m in body['messages'])
            return 'Candidate prepared; verification still required.'
        if any(m['role'] == 'tool' for m in body['messages']):
            return 'Candidate retained without adoption.'
        return ('subagent', {'description': 'Prepare speech candidate', 'prompt': 'Edit the supplied speech asset'})
    native.script[:] = [respond]
    result = run_dsh('Prepare candidate', native.workspace, native.endpoint, 'fixture-token', native.config)
    assert result.returncode == 0, result.stderr+result.stdout
    assert len(worker_calls) == 2
    assert len(native.service.project.state['assets']) == 2
    assert native.service.project.state['playlist'] == before
    assert native.service.context.state['engine_attempts'] == {
        'auk:' + native.service.project.original_sample_id: 1}


def test_worker_cancellation_settles_before_next_turn_and_events_identify_worker(native):
    started = threading.Event()
    release = threading.Event()
    events, outcome = [], []
    worker_steps = []
    def respond(body):
        if is_worker(body):
            worker_steps.append(body)
            if len(worker_steps) == 1:
                return ('todo_write', {'todos': [{'content': 'Worker listening', 'status': 'in_progress'}]})
            started.set()
            release.wait(10)
            return 'worker-late-answer'
        return ('subagent', {'description': 'Cancellable analysis', 'prompt': 'Analyze this candidate'})
    native.script[:] = [respond]
    with Conversation(native.config, native.workspace, 'cancel-parent', native.endpoint, 'fixture-token') as parent:
        runner = threading.Thread(target=lambda: outcome.append(parent.run('Delegate', on_event=events.append)))
        runner.start()
        try:
            assert started.wait(15)
            assert parent.cancel()['status'] == 'idle'
            runner.join(5)
            assert not runner.is_alive()
            native.script[:] = ['Next turn completed']
            assert parent.run('Independent next turn')['returncode'] == 0
        finally:
            release.set()
            runner.join(5)
    worker_todos = [e for e in events if e['type'] == 'todo/write' and e.get('role') == 'subagent']
    assert len(worker_todos) == 1 and worker_todos[0]['session_id']
    assert {e['type'] for e in events} >= {'subagent/start', 'subagent/end'}
    assert next(e for e in events if e['type'] == 'subagent/end')['reason'] == 'aborted'
