from audio_scenarios import rendered_mix
import speech_agent.interfaces.http as http
import speech_agent.execution.sessions as execution_sessions
from speech_agent.execution.router import ToolRouter
from speech_agent.execution.sessions import SessionCoordinator
from speech_agent.execution import TurnContext
from harness_helpers import active_session, IdleConversation
import io
import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import threading

import numpy as np
import pytest
import soundfile as sf

from speech_agent.audio import Project
from speech_agent.execution.session_store import SessionStore
from speech_agent.configuration.loader import load_settings
from test_service import Engines, Perception


def test_default_cli_dispatches_chat(monkeypatch):
    import speech_agent.interfaces.cli as cli
    import speech_agent.interfaces.chat as chat
    monkeypatch.setattr(cli, 'load_config', lambda path: {})
    monkeypatch.setattr(chat, 'run_chat', lambda args, config: 17)
    assert cli.main([]) == 17
    assert cli.main(['chat']) == 17


def test_chat_creates_lists_and_requires_confirmation_to_delete(tmp_path):
    from speech_agent.interfaces.chat import run_chat
    store = SessionStore(tmp_path / 'sessions')
    session_id = SessionCoordinator(store, {}, backend_factory=http.backend).create()
    lines = iter(['/sessions', f'/delete {session_id}', 'no', '/exit'])
    output = io.StringIO()
    assert run_chat(SimpleNamespace(sessions_dir=store.root), {"model_services":{"enabled":[]}},
                    input_fn=lambda prompt: next(lines), output=output) == 0
    assert store.path(session_id).exists()
    assert session_id in output.getvalue()


def test_two_completed_turns_keep_edits_despite_optional_review_and_resume(tmp_path, monkeypatch):
    import speech_agent.interfaces.chat as chat
    from speech_agent.execution.tools import ToolExecutor
    source = tmp_path / 'source.wav'
    sf.write(source, np.ones(2400) * .1, 24000, subtype='FLOAT')
    store = SessionStore(tmp_path / 'sessions')
    session_id = SessionCoordinator(store, {}, backend_factory=http.backend).create(audio=source)
    project = Project(store.path(session_id) / 'project')
    project.add_clip(project.original_sample_id)
    monkeypatch.setattr(execution_sessions, 'preflight', lambda config: None)
    judge = Perception()
    def service_factory(project, config, *, context):
        return ToolExecutor(project, config, engines=Engines(), perception=judge, context=context)
    class Conversation(IdleConversation):
        def __init__(self, **kwargs): pass
        def start(self): pass
        def run(self, task, on_event=None, **identity):
            facts = json.loads(task)
            assert facts['instruction'] in {'Double the volume', 'Double it again'}
            service = active.proxy.current
            clip = service.project.clips()[0]
            service.project.update_clip(clip.clip_id, gain=clip.gain * 2)
            render = rendered_mix(service)
            service.context.record_review({'turn_id': service.context.id, 'render_id': render['render_id'],
                                           'status': judge.status})
            service.call('workflow_finish', {'render_id': render['render_id']})
            return {'returncode': 0, 'final_response': 'done'}
        def close(self): pass
    with active_session(store, session_id, {}, conversation_factory=Conversation,
                            service_factory=service_factory) as active:
        first = active.execute('Double the volume')
        judge.status = 'fail'
        second = active.execute('Double it again')
        assert first['committed'] and second['committed']
        assert not list(store.path(session_id).glob('*seed*.json'))
        assert second['review']['status'] == 'fail'
        assert active.project.clips()[0].gain == 4
        assert first['output_path'] != second['output_path']
    with active_session(store, session_id, {}) as resumed:
        assert resumed.project.clips()[0].gain == 4
        assert TurnContext.latest(resumed.project.root).state['status'] == 'completed'


def test_idle_backend_rejects_tools():
    from speech_agent.execution.router import ToolRouter
    proxy = ToolRouter({})
    with pytest.raises(ValueError, match='active'):
        proxy.call('run_python', {'code': 'result = project.snapshot()'})['result']


def test_idle_backend_exposes_configured_catalog_before_first_turn():
    from fastapi.testclient import TestClient
    from speech_agent.execution.router import ToolRouter
    from speech_agent.interfaces.http import create_app
    proxy = ToolRouter({'plugins': {'editing': {'enabled': False}}})
    with TestClient(create_app(proxy, 'token')) as client:
        response = client.get('/tools', headers={'Authorization': 'Bearer token'})
    assert response.status_code == 200
    names = {tool['name'] for tool in response.json()}
    assert 'run_python' in names
    assert 'AuK-edit-tool' not in names


def test_terminal_displays_native_plan_updates(tmp_path, monkeypatch):
    import speech_agent.interfaces.chat as chat
    store = SessionStore(tmp_path/'sessions')
    sid = SessionCoordinator(store, {}, backend_factory=http.backend).create()
    class PlannedSession:
        def __init__(self, runtime, session_id):
            self.id = session_id
            self._operation = threading.RLock()
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def recover(self): pass
        def execute(self, instruction, on_event):
            on_event({'type': 'todo/write', 'todos': [
                {'content': '保留人声并降低背景音量', 'status': 'in_progress'},
                {'content': '导出结果', 'status': 'pending'},
            ]})
            return {'status': 'completed', 'committed': True}
    monkeypatch.setattr(execution_sessions, 'ActiveSession', PlannedSession)
    lines = iter([f'/resume {sid}', '降低背景音量', '/exit'])
    output = io.StringIO()
    chat.run_chat(SimpleNamespace(sessions_dir=store.root), {"model_services":{"enabled":[]}},
                  input_fn=lambda prompt: next(lines), output=output)
    assert '保留人声并降低背景音量' in output.getvalue()
    assert '导出结果' in output.getvalue()
    assert '进行中' in output.getvalue() and '待执行' in output.getvalue()


def test_fork_requires_an_ended_turn_without_opening_a_native_process(tmp_path):
    from speech_agent.interfaces.chat import run_chat
    store = SessionStore(tmp_path / 'sessions')
    parent = SessionCoordinator(store, {}, backend_factory=http.backend).create()
    lines = iter([f'/resume {parent}', '/fork', '/exit'])
    output = io.StringIO()
    run_chat(SimpleNamespace(sessions_dir=store.root), {"model_services":{"enabled":[]}},
             input_fn=lambda prompt: next(lines), output=output)
    assert [row['id'] for row in store.list()] == [parent]
    assert '已结束的对话' in output.getvalue()


def test_cancel_error_still_waits_for_tool_and_rolls_back(tmp_path, monkeypatch):
    import speech_agent.interfaces.chat as chat
    from speech_agent.execution.tools import ToolExecutor
    source = tmp_path / 'source.wav'
    sf.write(source, np.ones(2400) * .1, 24000, subtype='FLOAT')
    store = SessionStore(tmp_path / 'sessions')
    session_id = SessionCoordinator(store, {}, backend_factory=http.backend).create(audio=source)
    project = Project(store.path(session_id) / 'project')
    project.add_clip(project.original_sample_id)
    monkeypatch.setattr(execution_sessions, 'preflight', lambda config: None)
    started, released = threading.Event(), threading.Event()
    worker_threads = []

    class BadCancelEngines(Engines):
        def cancel(self):
            raise RuntimeError('cancel endpoint failed')

    class ReleasingPerception(Perception):
        def cancel(self):
            released.set()

    class SlowService(ToolExecutor):
        def call(self, name, arguments):
            started.set()
            if not released.wait(timeout=5):
                raise RuntimeError('tool was never cancelled')
            return super().call(name, arguments)

    class FailedConversation(IdleConversation):
        def __init__(self, **kwargs): pass
        def start(self): pass
        def run(self, task, on_event=None, **identity):
            clip = active.project.clips()[0]
            def delayed_edit():
                with pytest.raises(RuntimeError, match='cancelled'):
                    active.proxy.call('run_python', {'code': f"project.update_clip({clip.clip_id!r}, gain=2)"},
                                      root_id=active.root_id, generation=active.generation, agent_id=active.root_id)
            worker = threading.Thread(target=delayed_edit, daemon=True)
            worker_threads.append(worker)
            worker.start()
            assert started.wait(timeout=5)
            return {'returncode': 1, 'reason': 'failed'}
        def cancel(self, **identity): return {'status': 'idle'}
        def close(self): pass

    def make_service(project, config, *, context):
        return SlowService(project, config, engines=BadCancelEngines(), perception=ReleasingPerception(), context=context)

    try:
        with active_session(store, session_id, load_settings(required_engines=()), conversation_factory=FailedConversation,
                                service_factory=make_service) as active:
            report = active.execute('Make louder')
            assert report['status'] == 'agent_error'
            assert active.project.clips()[0].gain == 1
            assert not TurnContext.index(active.project.root).get('active_turn')
        assert store.metadata(session_id)['last_status'] == 'agent_error'
    finally:
        released.set()
        for worker in worker_threads:
            worker.join(timeout=5)


def test_failed_connection_does_not_leave_backend_on_retry(tmp_path, monkeypatch):
    import speech_agent.interfaces.chat as chat
    import speech_agent.interfaces.cli as cli
    store = SessionStore(tmp_path / 'sessions')
    session_id = SessionCoordinator(store, {}, backend_factory=http.backend).create()
    alive = [0]
    starts = [0]

    @contextmanager
    def backend(_proxy):
        alive[0] += 1
        try:
            yield 'http://127.0.0.1:1', 'token'
        finally:
            alive[0] -= 1

    class FlakyConversation(IdleConversation):
        def __init__(self, **kwargs): pass
        def start(self):
            starts[0] += 1
            if starts[0] == 1:
                raise RuntimeError('startup failed')
        def close(self): pass

    monkeypatch.setattr(http, 'backend', backend)
    with active_session(store, session_id, {}, conversation_factory=FlakyConversation) as active:
        with pytest.raises(RuntimeError, match='startup failed'):
            active._connect()
        assert alive[0] == 0
        active._connect()
        assert alive[0] == 1
    assert alive[0] == 0


@pytest.mark.parametrize('failure', ['finalize', 'close'])
def test_finalization_or_worker_close_failure_restores_playback(tmp_path, monkeypatch, failure):
    import speech_agent.interfaces.chat as chat
    from speech_agent.execution.tools import ToolExecutor
    source = tmp_path / 'source.wav'
    sf.write(source, np.ones(2400) * .1, 24000, subtype='FLOAT')
    store = SessionStore(tmp_path / 'sessions')
    session_id = SessionCoordinator(store, {}, backend_factory=http.backend).create(audio=source)
    project = Project(store.path(session_id) / 'project')
    project.add_clip(project.original_sample_id)
    monkeypatch.setattr(execution_sessions, 'preflight', lambda config: None)

    class BrokenEngines(Engines):
        def close(self):
            if failure == 'close':
                raise RuntimeError('worker close failed')

    class BrokenService(ToolExecutor):
        def finalize_after_agent(self, error=None, *, stage='agent'):
            if failure == 'finalize':
                raise RuntimeError('finalize failed')
            return super().finalize_after_agent(error, stage=stage)

    class Conversation(IdleConversation):
        def __init__(self, **kwargs): pass
        def start(self): pass
        def run(self, task, on_event=None, **identity):
            service = active.proxy.current
            clip = service.project.clips()[0]
            service.project.update_clip(clip.clip_id, gain=2)
            render = rendered_mix(service)
            service.call('workflow_finish', {'render_id': render['render_id']})
            return {'returncode': 0, 'final_response': 'done'}
        def close(self): pass

    def make_service(project, config, *, context):
        return BrokenService(project, config, engines=BrokenEngines(), perception=Perception(), context=context)

    with active_session(store, session_id, {}, conversation_factory=Conversation,
                            service_factory=make_service) as active:
        report = active.execute('Make louder')
        assert report['status'] == 'agent_error'
        assert report['committed'] is False
        assert active.project.clips()[0].gain == 1
        assert not TurnContext.index(active.project.root).get('active_turn')


def test_dead_native_connection_is_recreated_on_next_request(tmp_path, monkeypatch):
    import speech_agent.interfaces.chat as chat
    from speech_agent.execution.tools import ToolExecutor
    store = SessionStore(tmp_path / 'sessions')
    source = tmp_path / 'input.wav'
    sf.write(source, np.ones(2400) * .1, 24000)
    session_id = SessionCoordinator(store, {}, backend_factory=http.backend).create(audio=source)
    project = Project(store.path(session_id) / 'project')
    project.add_clip(project.original_sample_id)
    monkeypatch.setattr(execution_sessions, 'preflight', lambda config: None)
    created = []
    class Conversation(IdleConversation):
        def __init__(self, **kw): created.append(self)
        def start(self): pass
        def run(self, task, on_event=None, **identity):
            if self is created[0]:
                raise RuntimeError('process exited')
            service = active.proxy.current
            result = rendered_mix(service)
            service.call('workflow_finish', {'render_id': result['render_id']})
            return {'returncode': 0, 'final_response': 'done'}
        def cancel(self, **identity):
            from speech_agent.dsh.conversation import ConversationError
            raise ConversationError('pipe closed')
        def close(self): pass
    with active_session(store, session_id, {}, conversation_factory=Conversation,
            service_factory=lambda p, c, *, context: ToolExecutor(p, c, engines=Engines(), perception=Perception(), context=context)) as active:
        assert active.execute('first')['status'] == 'agent_error'
        assert active.execute('second')['status'] == 'completed'
        assert len(created) == 2


def test_failed_native_binding_keeps_previous_session_handle_usable(tmp_path, monkeypatch):
    import speech_agent.interfaces.chat as chat
    import speech_agent.interfaces.cli as cli
    store = SessionStore(tmp_path / 'sessions')
    a, b = SessionCoordinator(store, {}, backend_factory=http.backend).create(), SessionCoordinator(store, {}, backend_factory=http.backend).create()
    @contextmanager
    def backend(_proxy):
        yield 'http://localhost:1', 'token'
    class RefusedBinding(IdleConversation):
        def __init__(self, **kwargs): pass
        def start(self): pass
        def close(self): pass
        def bind(self, root_id, generation):
            if root_id == b:
                from speech_agent.dsh.conversation import ConversationError
                raise ConversationError('fixture binding failed')
            return super().bind(root_id, generation)
    monkeypatch.setattr(http, 'backend', backend)
    with execution_sessions.SessionCoordinator(store, {}, conversation_factory=RefusedBinding, backend_factory=http.backend) as runtime:
        previous = runtime.activate(a)
        previous._connect()
        selected = runtime.activate(b)
        with pytest.raises(RuntimeError, match='binding failed'):
            selected._connect()
        assert runtime.active is selected
        assert isinstance(runtime.conversation, RefusedBinding)
        previous._connect()
        assert runtime.conversation.session_id == a


@pytest.mark.parametrize('resume_same', [True, False])
def test_timed_out_python_tool_can_recover_without_restarting_chat(tmp_path, monkeypatch, resume_same):
    import speech_agent.interfaces.chat as chat
    import speech_agent.interfaces.cli as cli
    from speech_agent.execution.tools import ToolExecutor
    source = tmp_path / 'source.wav'
    sf.write(source, np.ones(800) * .01, 8000)
    store = SessionStore(tmp_path / 'sessions')
    a, b = SessionCoordinator(store, {}, backend_factory=http.backend).create(audio=source), SessionCoordinator(store, {}, backend_factory=http.backend).create()
    started, release = threading.Event(), threading.Event()
    workers, services, calls = [], [], []
    class ClosingEngines(Engines):
        closed = False
        def close(self): self.closed = True
    class ClosingPerception(Perception):
        closed = False
        def close(self): self.closed = True
    class SlowService(ToolExecutor):
        def call(self, name, arguments):
            result = super().call(name, arguments)
            if name == 'run_python' and 'update_clip' in arguments['code']:
                # A completed edit can outlive its transport reply; recovery must undo it.
                started.set()
                assert release.wait(5)
            return result
    def service_factory(project, settings, *, context):
        service = SlowService(project, settings, engines=ClosingEngines(), perception=ClosingPerception(), context=context)
        services.append(service)
        return service
    @contextmanager
    def backend(_proxy):
        yield 'http://localhost:1', 'token'
    class Transport(IdleConversation):
        def __init__(self, **kwargs): pass
        def start(self): pass
        def close(self): pass
        def run(self, task, on_event=None, **identity):
            calls.append(task)
            if len(calls) == 1:
                worker = threading.Thread(target=lambda: runtime.proxy.call('run_python', {'code': f"project.update_clip({original.project.clips()[0].clip_id!r}, gain=9)"}, root_id=self.session_id, generation=self.generation, agent_id=self.session_id))
                workers.append(worker); worker.start()
                assert started.wait(15)
                return {'returncode': 1, 'reason': 'native cancelled'}
            original.proxy.current.call('workflow_finish', {'summary': 'Recovered task'})
            return {'returncode': 0, 'final_response': 'Done.'}
    monkeypatch.setattr(http, 'backend', backend)
    monkeypatch.setattr(execution_sessions, 'preflight', lambda config: None)
    try:
        with execution_sessions.SessionCoordinator(store, load_settings(required_engines=()), conversation_factory=Transport,
                                service_factory=service_factory, backend_factory=http.backend) as runtime:
            original = runtime.activate(a)
            original.project.add_clip(original.project.original_sample_id)
            detach = original.proxy.detach
            monkeypatch.setattr(original.proxy, 'detach', lambda timeout=40:
                                detach(timeout=.01 if timeout == 40 else timeout))
            with pytest.raises(RuntimeError, match='still stopping'):
                original.execute('First task times out')
            connection = runtime.conversation
            assert TurnContext.index(original.project.root).get('active_turn')
            assert not services[0].engines.closed and not services[0].perception.closed
            release.set()
            workers[0].join(3)
            assert original.project.clips()[0].gain == 9
            if not resume_same:
                runtime.activate(b)
            resumed = runtime.activate(a)
            assert resumed is original
            assert not TurnContext.index(resumed.project.root).get('active_turn')
            assert resumed.project.clips()[0].gain == 1
            assert services[0].engines.closed and services[0].perception.closed
            assert resumed.runner.pending_service is None
            assert resumed.execute('Fresh explicit task')['status'] == 'completed'
            assert len(calls) == 2 and runtime.conversation is connection
    finally:
        release.set()
        for worker in workers: worker.join(3)
