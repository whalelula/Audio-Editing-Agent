"""Task context, recovery, and tool delivery in bundled DSH sessions."""
import json
from pathlib import Path

import pytest

from native_fixture import native
from speech_agent.dsh.conversation import Conversation
from speech_agent.dsh.profile import run_dsh
from test_service import service


def bundled_role_skill(role):
    path = Path(__file__).resolve().parents[1] / 'dsh_plugins' / 'roles' / role / 'skill.md'
    content = path.read_text().strip()
    assert content, path
    return content


def ended_sequence(native, session_id):
    for path in Path(native.config['_dsh_session']['store']).glob('*/*/session.v4.jsonl'):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if rows[0]['id'] == session_id:
            return [row['seq'] for row in rows if row.get('type') == 'turn/end'][-1]
    raise AssertionError('Native session JSONL not found')


def test_native_todo_updates_are_forwarded_and_preserved_in_resume_and_fork(native):
    first = [{'content': 'Preserve the speaker and lower the background', 'status': 'in_progress'},
             {'content': 'Export the result', 'status': 'pending'}]
    changed = [{'content': 'Preserve the speaker and lower the background', 'status': 'completed'},
               {'content': 'Export the result', 'status': 'in_progress'}]
    native.script[:] = [('todo_write', {'todos': first}), ('todo_write', {'todos': changed})]
    events = []
    with Conversation(native.config, native.workspace, 'plan-parent', native.endpoint, 'fixture-token') as parent:
        assert parent.run('Plan an edit', on_event=events.append)['returncode'] == 0
        child_id = parent.fork()['session_id']
        events_before = ended_sequence(native, parent.session_id)
    assert [event['todos'] for event in events if event['type'] == 'todo/write'] == [first, changed]
    assert events_before > 0
    resumed = Conversation(native.config, native.workspace, 'plan-parent', native.endpoint, 'fixture-token')
    try:
        assert resumed.start()['resumed'] is True
        assert resumed.run('A new task')['returncode'] == 0
    finally:
        resumed.close()
    child_workspace = native.workspace.parent/'child'
    with Conversation(native.config, child_workspace, child_id, native.endpoint, 'fixture-token') as child:
        assert ended_sequence(native, child.session_id) == events_before
        assert child.run('A child task')['returncode'] == 0
    for request in (native.requests[0], native.requests[-2], native.requests[-1]):
        system = next(m['content'] for m in request['messages'] if m['role'] == 'system')
        assert bundled_role_skill('router') in system
        assert bundled_role_skill('worker') not in system


def test_external_text_and_subset_reach_actual_native_request(native, tmp_path):
    native.config['plugins']['python'] = {'enabled': False}
    native.config['model_services']['enabled'] = ['stable_audio', 'auk']
    native.config['loop']['router_tools'].extend(['StableAudio-edit-tool', 'AuK-edit-tool'])
    system = tmp_path/'system.md'
    system.write_text('Custom editing capability marker.')
    descriptions = json.loads((Path(__file__).parents[1]/'resources/prompts/plugins/editing/tools.json').read_text())
    descriptions['StableAudio-edit-tool']['description'] = 'Custom model edit marker.'
    descriptions['StableAudio-edit-tool']['parameter_descriptions'] = {
        '/properties/regions/items/properties/end': 'Custom region end explanation.',
    }
    tools = tmp_path/'tools.json'
    tools.write_text(json.dumps(descriptions))
    native.config['plugins']['editing'] = {
        'enabled': True, 'system_file': str(system), 'tools_file': str(tools), 'tools': ['StableAudio-edit-tool'],
    }
    result = run_dsh('Describe available tools', native.workspace, native.endpoint, 'fixture-token', native.config)
    assert result.returncode == 0, result.stderr+result.stdout
    request = native.requests[0]
    prompt = '\n'.join(m['content'] for m in request['messages'] if m['role'] == 'system')
    assert 'Custom editing capability marker.' in prompt
    assert 'Generation creates' not in prompt
    actual = {tool['function']['name']: tool['function'] for tool in request['tools']}
    assert set(actual) == {'StableAudio-edit-tool', 'workflow_finish', 'workflow_stop', 'skill', 'todo_write', 'delegate_audio_edit'}
    edit = actual['StableAudio-edit-tool']
    assert edit['description'] == 'Custom model edit marker.'
    end = edit['parameters']['properties']['regions']['items']['properties']['end']
    assert end['description'] == 'Custom region end explanation.'
    assert end['type'] == 'number' and end['exclusiveMinimum'] == 0


@pytest.mark.parametrize('effort', ['off', 'max'])
def test_official_compaction_retains_current_constraints_and_fork(native, effort):
    native.config['dsh']['reasoning_effort'] = effort
    native.config['dsh']['compaction'] = {'threshold_ratio': .02, 'retain_ratio': .001,
                                        'headroom_tokens': 8192, 'max_tokens': 8192}
    model_calls = []
    def respond(body):
        text = json.dumps(body['messages'])
        model_calls.append(text)
        if 'You are now acting as a compaction engine' in text:
            return '## Current Work\nEarlier audio analysis finished.\n## Next Step\nContinue user request.'
        if len(model_calls) == 1:
            return 'Earlier analysis detail. ' * 16000
        return 'Current constraints preserved.'
    native.script[:] = [respond]
    events = []
    with Conversation(native.config, native.workspace, 'compact-parent', native.endpoint, 'fixture-token') as parent:
        assert parent.run('Analyze the recording')['returncode'] == 0
        assert parent.run('CURRENT-CONSTRAINT: preserve speaker identity and original words.', on_event=events.append)['returncode'] == 0
        assert any(e['type'] == 'compaction/summary' for e in events), events
        assert 'CURRENT-CONSTRAINT' in model_calls[-1]
        assert 'Current audio task and constraints' in model_calls[-1]
        child_id = parent.fork()['session_id']
    with Conversation(native.config, native.workspace.parent/'compact-child', child_id, native.endpoint, 'fixture-token') as child:
        assert child.run('Continue with protected speaker')['returncode'] == 0
    assert 'compacted-summary' in model_calls[-1]
    for request in native.requests:
        assert request['thinking'] == {'type': 'disabled' if effort == 'off' else 'enabled'}
        if effort == 'off':
            assert 'output_config' not in request
        else:
            assert request['output_config'] == {'effort': 'max'}


def test_fork_child_audio_execution_is_denied_even_through_native_tool_definition(native, monkeypatch, tmp_path):
    import speech_agent.dsh.profile as launch_dsh
    marker = tmp_path/'guard-result.json'
    helper = tmp_path/'guard-audit.mjs'
    helper.write_text('''import { writeFileSync } from 'node:fs';
export const inject = ['agents', 'tools'];
export function apply(ctx) {
  ctx.on('agent/created', ({agent}) => {
    if (!agent.session.header.parentSession || agent.session.header.origin === 'subagent') return;
    const tool = ctx.tools.get('run_python');
    void tool.execute({code:'result = project.snapshot()'}, {agent, signal:new AbortController().signal}).then(
      () => writeFileSync('''+json.dumps(str(marker))+''', JSON.stringify({blocked:false})),
      error => writeFileSync('''+json.dumps(str(marker))+''', JSON.stringify({blocked:true,error:error.message})));
  });
}
''')
    original = launch_dsh.build_profile
    def profile(*args, **kwargs):
        result = original(*args, **kwargs)
        result[0]['insert'].append({'id':'guard-audit','name':str(helper),'inject':['speechPythonReady','speechSessionBinding']})
        return result
    monkeypatch.setattr(launch_dsh,'build_profile',profile)
    with Conversation(native.config,native.workspace,'guard-parent',native.endpoint,'fixture-token') as parent:
        assert parent.run('Analyze')['returncode']==0
        parent.fork()
        result = json.loads(marker.read_text())
        assert result['blocked'] and 'not bound' in result['error']


def test_run_callback_failure_cancels_turn_and_propagates(native):
    def fail(event):
        if event['type'] == 'turn/start':
            raise RuntimeError('display failed')
    with pytest.raises(RuntimeError, match='display failed'):
        run_dsh('Inspect only', native.workspace, native.endpoint, 'fixture-token', native.config, on_event=fail)


@pytest.mark.parametrize('trigger', ['pressure', 'overflow'])
def test_same_turn_compaction_restores_current_task_and_core_rules(native, tmp_path, monkeypatch, trigger):
    core_marker = bundled_role_skill('router')
    native.config['dsh']['compaction'] = {'threshold_ratio':.02 if trigger == 'pressure' else .8, 'retain_ratio':.001,
                                        'headroom_tokens':8192, 'max_tokens':8192}
    original_call = native.service.call
    def call(name, args):
        if name == 'run_python':
            return {'analysis':'Earlier audio detail. ' * 16000}
        return original_call(name, args)
    monkeypatch.setattr(native.service, 'call', call)
    ordinary, summaries = [], []
    def respond(body):
        if 'You are now acting as a compaction engine' in json.dumps(body):
            summaries.append(body)
            return '## Current Work\nAnalysis complete.\n## Next Step\nContinue.'
        ordinary.append(body)
        if len(ordinary) == 1:
            return ('run_python', {'code': 'result = project.snapshot()'})
        if trigger == 'overflow' and len(ordinary) == 2:
            return {'status':400, 'body':{'error':{'type':'invalid_request_error',
                'message':'maximum context length exceeded'}}}
        return 'Done.'
    native.script[:] = [respond]
    events = []
    with Conversation(native.config, native.workspace, 'same-turn-compact', native.endpoint, 'fixture-token') as parent:
        result = parent.run('CURRENT_TASK_MARKER: analyze the current recording.', on_event=events.append)
        assert result['returncode'] == 0
    assert summaries and any(e['type'] == 'compaction/summary' for e in events)
    assert len(ordinary) == (2 if trigger == 'pressure' else 3)
    first_messages = ordinary[0]['messages']
    assert any(core_marker in m['content'] for m in first_messages)
    assert any('CURRENT_TASK_MARKER' in m['content'] for m in first_messages if m['role'] == 'user')
    # A static system prompt also contains the bundled skill. Check the restored
    # user messages so its presence there cannot mask a missing restoration.
    restored = [m['content'] for m in ordinary[-1]['messages'] if m['role'] == 'user']
    assert any(core_marker in text for text in restored)
    assert any('CURRENT_TASK_MARKER' in text for text in restored)


@pytest.mark.parametrize('failure', [False, True])
def test_run_preserves_native_stderr_including_shutdown(native, tmp_path, monkeypatch, failure):
    import speech_agent.dsh.profile as launch_dsh
    helper = tmp_path/'stderr-lifecycle.mjs'
    helper.write_text('''export const inject = ['agents'];
export function apply(ctx) {
  process.stderr.write('NATIVE_START_MARKER\\n');
  ctx.effect(() => () => { process.stderr.write('NATIVE_SHUTDOWN_MARKER\\n') });
  ''' + ("ctx.on('agent/pre-step', () => { throw new Error('NATIVE_FAILURE_MARKER') });" if failure else '') + '\n}\n')
    original = launch_dsh.build_profile
    def profile(*args, **kwargs):
        tree = original(*args, **kwargs)
        tree[0]['insert'].append({'id':'stderr-lifecycle', 'name':str(helper)})
        return tree
    monkeypatch.setattr(launch_dsh,'build_profile',profile)
    result = run_dsh('Inspect', native.workspace, native.endpoint, 'fixture-token', native.config)
    assert bool(result.returncode) == failure
    assert 'NATIVE_START_MARKER' in result.stderr
    assert 'NATIVE_SHUTDOWN_MARKER' in result.stderr


def test_run_reports_turn_failure_when_native_stderr_is_empty(native, tmp_path, monkeypatch):
    import speech_agent.dsh.profile as launch_dsh
    helper = tmp_path/'silent-native-failure.mjs'
    helper.write_text("export const inject=['agents']; export function apply(ctx) {\n"
                      "ctx.on('agent/pre-step', () => { throw new Error('SILENT_TURN_FAILURE') });\n}\n")
    original = launch_dsh.build_profile
    def profile(*args, **kwargs):
        tree = original(*args, **kwargs)
        tree[0]['insert'].append({'id':'silent-native-failure','name':str(helper)})
        return tree
    monkeypatch.setattr(launch_dsh,'build_profile',profile)
    result = run_dsh('Inspect', native.workspace, native.endpoint, 'fixture-token', native.config)
    assert result.returncode != 0
    assert not ''.join(path.read_text() for path in native.workspace.glob('.dsh/control-logs/*.stderr.log')).strip()
    assert 'SILENT_TURN_FAILURE' in result.stderr


def test_plain_completed_answer_under_pressure_does_not_create_another_model_request(native):
    native.config['dsh']['compaction'] = {'threshold_ratio':.02,'retain_ratio':.001,
                                        'headroom_tokens':8192,'max_tokens':8192}
    native.script[:] = ['Completed plain answer. ' * 16000]
    result = run_dsh('Produce a plain answer', native.workspace, native.endpoint, 'fixture-token', native.config)
    assert result.returncode == 0, result.stderr
    # The official loop ends before another pre-step once the answer completes.
    # Context retention must not wake it merely because that answer is large.
    assert len(native.requests) == 1


def test_run_preserves_messages_authentication_failure_in_diagnostic(native):
    native.script[:] = [{'status':401, 'body':{'error':{'type':'authentication_error',
                                                     'message':'MESSAGES_AUTH_FAILURE_MARKER'}}}]
    result = run_dsh('Inspect', native.workspace, native.endpoint, 'fixture-token', native.config)
    assert result.returncode != 0
    assert 'MESSAGES_AUTH_FAILURE_MARKER' in result.stderr
    assert 'AUTH' in result.stderr


@pytest.mark.parametrize('racing', ['bind', 'prompt'])
def test_native_fork_admission_serializes_binding_changes(native, racing):
    import queue
    from speech_agent.dsh.conversation import ConversationError
    with Conversation(native.config, native.workspace, 'fork-race-parent', native.endpoint, 'fixture-token') as parent:
        assert parent.run('Completed before fork')['returncode'] == 0
        with parent._lock:
            fork_queue, bind_queue = queue.Queue(), queue.Queue()
            parent._pending[900], parent._pending[901] = fork_queue, bind_queue
            parent._process.stdin.write(
                json.dumps({'id': 900, 'op': 'fork', 'root_id': parent.session_id,
                            'generation': parent.generation}) + '\n'
                + json.dumps({'id': 901, 'op': racing, 'root_id': 'independent-root' if racing == 'bind' else parent.session_id,
                              'generation': parent.generation + (1 if racing == 'bind' else 0), 'task': 'Must not start'}) + '\n')
            parent._process.stdin.flush()
        with pytest.raises(ConversationError, match='changing'):
            parent._receive(901, bind_queue)
        assert parent._receive(900, fork_queue)['parent_session_id'] == 'fork-race-parent'
        status = parent.status()
        assert status['session_id'] == 'fork-race-parent' and status['status'] == 'idle'
