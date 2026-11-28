"""Shared runtime identity and real official controller lifecycle."""
import speech_agent.installation.runtime as runtime_checks
import speech_agent.interfaces.http as http
import speech_agent.execution.sessions as execution_sessions
from speech_agent.execution.router import ToolRouter
from speech_agent.execution.sessions import SessionCoordinator
from speech_agent.execution import TurnContext
from speech_agent.audio import Project
from speech_agent.configuration.loader import load_settings
from contextlib import nullcontext
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import speech_agent.interfaces.chat as chat
from speech_agent.execution.session_store import SessionStore, SessionBusyError


def test_late_tool_identity_is_rejected_after_rebinding_and_inflight_is_drained():
    proxy = ToolRouter(load_settings(required_engines=()))
    started, release, drained = threading.Event(), threading.Event(), threading.Event()
    writes = []
    class Service:
        def __init__(self, name): self.name = name
        def call(self, name, arguments):
            started.set()
            assert release.wait(5)
            writes.append(self.name)
            return {'result': {'project': self.name}, 'new_sample_ids': [], 'renders': []}
    a, b = Service('A'), Service('B')
    proxy.attach(a, root_id='A', generation=1)
    worker = threading.Thread(target=lambda: proxy.call('run_python', {'code': 'result = project.snapshot()'}, root_id='A', generation=1, agent_id='A')['result'])
    worker.start()
    assert started.wait(2)
    waiter = threading.Thread(target=lambda: (proxy.detach(), drained.set()))
    waiter.start()
    assert not drained.wait(.1)
    with pytest.raises((ValueError, RuntimeError)):
        proxy.attach(b, root_id='B', generation=2)
    release.set()
    worker.join(3); waiter.join(3)
    assert drained.is_set() and writes == ['A']
    proxy.attach(b, root_id='B', generation=2)
    with pytest.raises(ValueError, match='binding'):
        proxy.call('run_python', {'code': 'result = project.snapshot()'}, root_id='A', generation=1, agent_id='A')['result']
    with pytest.raises(ValueError, match='binding'):
        proxy.call('run_python', {'code': 'result = project.snapshot()'}, root_id='B', generation=1, agent_id='B')['result']
    assert proxy.call('run_python', {'code': 'result = project.snapshot()'}, root_id='B', generation=2, agent_id='B')['result'] == {'project': 'B'}
    proxy.detach()


def test_real_shared_harness_switch_fork_delete_keeps_process_and_tools(tmp_path, monkeypatch):
    from messages_fixture import response_bytes
    from speech_agent.configuration.loader import load_config
    from speech_agent.execution.tools import ToolExecutor
    from test_service import Engines, Perception
    assert hasattr(chat, 'SessionCoordinator'), 'chat needs one SessionCoordinator owning every session'
    requests = []
    catalog_fetches = []
    import speech_agent.execution.tools as service_module
    create_app = http.create_app
    def observed_app(*args, **kwargs):
        app = create_app(*args, **kwargs)
        @app.middleware('http')
        async def count_catalog(request, call_next):
            if request.url.path == '/tools':
                catalog_fetches.append(request.url.path)
            return await call_next(request)
        return app
    monkeypatch.setattr(http, 'create_app', observed_app)
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
            step = (len(requests) - 1) % 4
            if step == 0:
                answer = ('run_python', {'code': f"project.update_clip({runtime.active.project.clips()[0].clip_id!r}, gain={2 + (len(requests) - 1) // 4!r})"})
            elif step == 1:
                answer = ('run_python', {'code': 'result = project.snapshot()'})
            elif step == 2:
                answer = ('workflow_finish', {'summary': 'done'})
            else:
                answer = 'Done.'
            body = response_bytes(answer, len(requests))
            self.send_response(200); self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)
        def log_message(self, *_): pass
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    config = load_config()
    config['model_services'] = {'enabled': []}
    config['plugins'] = {name: {'enabled': False} for name in ('editing', 'generation', 'separation')}
    config['dsh'].update(base_url=f'http://127.0.0.1:{server.server_port}', timeout_seconds=30)
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'fixture-only')
    monkeypatch.setattr(execution_sessions, 'preflight', lambda config: None)
    store = SessionStore(tmp_path / 'sessions')
    import numpy as np
    import soundfile as sf
    source = tmp_path / 'input.wav'
    sf.write(source, np.ones(800) * .01, 8000)
    a, b = SessionCoordinator(store, {}, backend_factory=http.backend).create(audio=source), SessionCoordinator(store, {}, backend_factory=http.backend).create(audio=source)
    for session_id in (a, b):
        project = Project(store.path(session_id) / 'project')
        project.add_clip(project.original_sample_id)
    factory = lambda project, settings, *, context: ToolExecutor(project, settings, engines=Engines(), perception=Perception(), context=context)
    try:
        with execution_sessions.SessionCoordinator(store, config, service_factory=factory, backend_factory=http.backend) as runtime:
            first = runtime.activate(a)
            assert first.execute('Unique task A')['status'] == 'completed'
            process = runtime.conversation._process
            url = runtime.conversation.backend_url
            profile = runtime.conversation.profile_path
            old_generation = first.generation
            second = runtime.activate(b)
            assert second.execute('Unique task B')['status'] == 'completed'
            assert first.project.clips()[0].gain == 2
            assert second.project.clips()[0].gain == 3
            assert 'Unique task A' not in json.dumps(requests[4])
            assert runtime.activate(a).execute('Second task A')['status'] == 'completed'
            assert 'Unique task A' in json.dumps(requests[8])
            assert 'Unique task B' not in json.dumps(requests[8])
            assert first.project.clips()[0].gain == 4
            assert second.project.clips()[0].gain == 3
            assert first.project.clips()[0].source.file_path != second.project.clips()[0].source.file_path
            assert first.generation > old_generation
            with pytest.raises(SessionBusyError):
                with store.acquire(b): pass
            # Publication failure must release only controller-owned writers;
            # the process and existing roots survive, and the private child log
            # is removed before another fork is admitted.
            import speech_agent.execution.session_store as sessions_module
            original_write = sessions_module.write_json
            before_logs = {path for path in (store.root / 'dsh-sessions').glob('*/*/session.v4.jsonl')}
            def failed_publication(path, value):
                if path.name == 'session.json' and value['id'] not in {a, b}:
                    raise OSError('fixture publication failed')
                return original_write(path, value)
            with monkeypatch.context() as patch:
                patch.setattr(sessions_module, 'write_json', failed_publication)
                with pytest.raises(OSError, match='publication failed'):
                    runtime.active.fork()
            assert set((store.root / 'dsh-sessions').glob('*/*/session.v4.jsonl')) == before_logs
            assert {row['id'] for row in store.list()} == {a, b}
            assert runtime.conversation._process is process and process.poll() is None
            child = runtime.active.fork()
            with pytest.raises(SessionBusyError):
                with store.acquire(child): pass
            branch = runtime.activate(child)
            assert branch.project.clips()[0].gain == 4
            assert branch.execute('Independent child')['status'] == 'completed'
            assert branch.project.clips()[0].gain == 5
            assert first.project.clips()[0].gain == 4
            assert 'Second task A' in json.dumps(requests[12])
            from test_native_sessions import native_log
            worker = native_log(store, 'worker-owned', parent=a, origin='subagent')
            runtime.delete(a)
            assert not (worker / 'session.v4.jsonl').exists()
            import fcntl
            for lock in (store.root / 'dsh-sessions').glob('*/*/session.lock'):
                with lock.open('r+') as handle:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fcntl.flock(handle, fcntl.LOCK_UN)
            with pytest.raises(RuntimeError, match='binding'):
                first.execute('Stale deleted project must never be recreated')
            assert not store.path(a).exists() and store.path(child).exists()
            runtime.activate(child).execute('After parent deletion')
            runtime.activate(b).execute('Return B')
            assert branch.project.clips()[0].gain == 6
            assert second.project.clips()[0].gain == 7
            # Python and workflow each load the catalog once; session
            # switching and forking must not trigger another plugin load.
            assert catalog_fetches == ['/tools'] * 2
            assert runtime.conversation._process is process and process.poll() is None
            assert runtime.conversation.backend_url == url
            assert runtime.conversation.profile_path == profile
            assert len(list((store.root / 'dsh-home/profiles').glob('*'))) == 1
            assert not list(store.root.glob('session-*/.dsh/profiles'))
            catalogs = [[tool['name'] for tool in request['tools']] for request in requests]
            assert all(names == catalogs[0] and len(names) == len(set(names)) for names in catalogs)
            assert 'Independent child' not in json.dumps(requests[-2])
        with store.acquire(b): pass
        with store.acquire(child): pass
    finally:
        server.shutdown(); server.server_close()


def test_shared_http_backend_requires_exact_identity():
    from fastapi.testclient import TestClient
    from speech_agent.interfaces.http import create_app
    writes = []
    class Service:
        def __init__(self, label): self.label = label
        def call(self, name, args):
            writes.append(self.label)
            return {'project': self.label}
    proxy = ToolRouter(load_settings(required_engines=()))
    with TestClient(create_app(proxy, 'token')) as client:
        headers = {'Authorization': 'Bearer token'}
        proxy.attach(Service('A'), root_id='A', generation=1)
        identity = dict(root_id='A', generation=1, agent_id='A')
        assert client.post('/tools/run_python', json={'arguments': {'code': 'result = project.snapshot()'}, **identity}, headers=headers).json() == {'project': 'A'}
        proxy.detach()
        proxy.attach(Service('B'), root_id='B', generation=2)
        for stale in (identity, {}, dict(root_id='B', generation=1, agent_id='B'),
                      dict(root_id='B', generation=2)):
            result = client.post('/tools/run_python', json={'arguments': {'code': 'result = project.snapshot()'}, **stale}, headers=headers)
            assert result.status_code == 400 and 'binding' in result.text
        assert writes == ['A']
        proxy.detach()


def test_real_switch_is_independent_and_cancel_waits_for_its_own_python_tool(tmp_path, monkeypatch):
    import numpy as np
    import soundfile as sf
    from messages_fixture import readable, response_bytes
    from speech_agent.configuration.loader import load_config
    from speech_agent.execution.tools import ToolExecutor
    from test_service import Engines, Perception
    started, release, switched = threading.Event(), threading.Event(), threading.Event()
    writes, outcomes, switch_errors, b_requests = [], [], [], []
    class SlowService(ToolExecutor):
        def call(self, name, arguments):
            if name == 'run_python' and 'update_clip' in arguments['code']:
                started.set()
                assert release.wait(15)
                writes.append(str(self.project.root))
            return super().call(name, arguments)
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = readable(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
            if 'INDEPENDENT_B_DURING_A_CANCEL' in json.dumps(request):
                b_requests.append(request)
                answer = (('workflow_finish', {'summary': 'Independent analysis complete'})
                          if len(b_requests) == 1 else 'Done.')
            else:
                answer = ('run_python', {'code': f"project.update_clip({a_session.project.clips()[0].clip_id!r}, gain=9)"})
            body = response_bytes(answer)
            self.send_response(200); self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)
        def log_message(self, *_): pass
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    config = load_config()
    config['model_services'] = {'enabled': []}
    config['dsh'].update(base_url=f'http://127.0.0.1:{server.server_port}', timeout_seconds=30)
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'fixture-only')
    monkeypatch.setattr(execution_sessions, 'preflight', lambda config: None)
    source = tmp_path / 'audio.wav'; sf.write(source, np.ones(800) * .01, 8000)
    store = SessionStore(tmp_path / 'sessions')
    a, b = SessionCoordinator(store, {}, backend_factory=http.backend).create(audio=source), SessionCoordinator(store, {}, backend_factory=http.backend).create(audio=source)
    for session_id in (a, b):
        project = Project(store.path(session_id) / 'project')
        project.add_clip(project.original_sample_id)
    factory = lambda project, settings, *, context: SlowService(project, settings, engines=Engines(), perception=Perception(), context=context)
    try:
        with execution_sessions.SessionCoordinator(store, config, service_factory=factory, backend_factory=http.backend) as runtime:
            a_session = runtime.activate(a)
            runner = threading.Thread(target=lambda: outcomes.append(a_session.execute('Slow edit')))
            runner.start()
            assert started.wait(15)
            pid = runtime.conversation._process.pid
            def switch():
                try:
                    runtime.activate(b)
                    switched.set()
                    runtime.quiesce(a_session)
                except Exception as exc:
                    switch_errors.append(exc)
            switcher = threading.Thread(target=switch)
            switcher.start()
            try:
                assert switched.wait(2)
                assert runtime.active.id == b
                assert switcher.is_alive()
                with pytest.raises(RuntimeError, match='running'):
                    runtime.delete(b)
                assert store.path(b).is_dir()
                assert runtime.proxy.inflight == 1
                result_b = runtime.active.execute('INDEPENDENT_B_DURING_A_CANCEL')
                assert result_b['status'] == 'completed' and result_b['committed']
                with pytest.raises(RuntimeError, match='another editing turn is running'):
                    runtime.active.fork()
                assert runtime.proxy.inflight == 1
                assert runner.is_alive() and switcher.is_alive()
            finally:
                release.set()
                runner.join(15); switcher.join(15)
            assert not runner.is_alive() and not switcher.is_alive()
            assert not switch_errors
            assert switched.is_set() and runtime.active.id == b
            assert outcomes[0]['committed'] is False
            assert a_session.project.clips()[0].gain == 1
            assert runtime.active.project.clips()[0].gain == 1
            assert writes == [str(store.path(a) / 'project')]
            assert runtime.conversation._process.pid == pid
    finally:
        release.set(); server.shutdown(); server.server_close()


def test_real_single_run_routes_identity_and_writes_audio(tmp_path, monkeypatch, capsys):
    import numpy as np
    import soundfile as sf
    from types import SimpleNamespace
    from messages_fixture import readable, response_bytes
    import speech_agent.interfaces.cli as cli
    import speech_agent.execution.tools as service_module
    from speech_agent.configuration.loader import load_config
    from speech_agent.audio import Project
    from test_service import Engines, Perception
    requests = []
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = readable(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
            requests.append(body)
            previous = [json.loads(m['content']) for m in body['messages'] if m['role'] == 'tool']
            if len(requests) == 1:
                answer = ('run_python', {'code': 'result = project.snapshot()'})
            elif len(requests) == 2:
                assert not previous[-1]['result']['playlist']['clips']
                answer = ('run_python', {'code': f"project.add_clip({previous[-1]['result']['original_sample_id']!r}, gain=2)"})
            elif len(requests) == 3:
                answer = ('run_python', {'code': 'render_mix()'})
            elif len(requests) == 4:
                answer = ('workflow_finish', {'render_id': previous[-1]['render_id']})
            else:
                answer = 'Done.'
            data = response_bytes(answer, len(requests))
            self.send_response(200); self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Content-Length', str(len(data))); self.end_headers(); self.wfile.write(data)
        def log_message(self, *_): pass
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    config = load_config()
    config['model_services'] = {'enabled': []}
    config['dsh'].update(base_url=f'http://127.0.0.1:{server.server_port}', timeout_seconds=30)
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'fixture-only')
    monkeypatch.setattr(cli, 'verify_runtime', lambda config: None)
    monkeypatch.setattr(runtime_checks, 'check_model_services', lambda config: None)
    monkeypatch.setattr(cli, 'prepared_model_services', lambda config: nullcontext({}))
    monkeypatch.setattr(cli, 'environment_record', lambda config: {})
    actual_service = service_module.ToolExecutor
    monkeypatch.setattr(service_module, 'ToolExecutor', lambda project, settings, *, context:
                        actual_service(project, settings, engines=Engines(), perception=Perception(), context=context))
    source = tmp_path / 'audio.wav'; sf.write(source, np.ones(800) * .05, 8000, subtype='FLOAT')
    output = tmp_path / 'output'
    try:
        assert cli.run_task(SimpleNamespace(audio=source, output_dir=output, instruction='Double the gain'), config) == 0
        assert Project(output).clips()[0].gain == 2
        data, rate = sf.read(output / 'output.wav')
        assert rate == 8000 and np.allclose(data, .1, atol=1e-5)
        assert len(requests) == 5
        assert not (output / '.dsh/profiles').exists()
        assert list((tmp_path / '.speech-agent/dsh-home/profiles').glob('*/cordis.patch.yml'))
    finally:
        server.shutdown(); server.server_close()


@pytest.mark.parametrize('switch', [False, True])
def test_real_idle_process_death_allows_next_explicit_task(tmp_path, monkeypatch, switch):
    from messages_fixture import response_bytes
    from speech_agent.configuration.loader import load_config
    from speech_agent.execution.tools import ToolExecutor
    from test_service import Engines, Perception
    requests = []
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
            answer = ('workflow_finish', {'summary': 'done'}) if len(requests) % 2 else 'Done.'
            body = response_bytes(answer, len(requests))
            self.send_response(200); self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)
        def log_message(self, *_): pass
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    config = load_config()
    config['model_services'] = {'enabled': []}
    config['dsh'].update(base_url=f'http://127.0.0.1:{server.server_port}', timeout_seconds=30)
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'fixture-only')
    monkeypatch.setattr(execution_sessions, 'preflight', lambda config: None)
    store = SessionStore(tmp_path / 'sessions')
    a, b = SessionCoordinator(store, {}, backend_factory=http.backend).create(), SessionCoordinator(store, {}, backend_factory=http.backend).create()
    factory = lambda project, settings, *, context: ToolExecutor(project, settings, engines=Engines(), perception=Perception(), context=context)
    try:
        with execution_sessions.SessionCoordinator(store, config, service_factory=factory, backend_factory=http.backend) as runtime:
            previous = runtime.activate(a)
            assert previous.execute('Task before idle death')['status'] == 'completed'
            old = runtime.conversation._process
            old.kill(); old.wait(timeout=5)
            selected = runtime.activate(b) if switch else previous
            assert selected.execute('New explicitly submitted task')['status'] == 'completed'
            assert runtime.conversation._process.pid != old.pid
            assert runtime.active.id == (b if switch else a)
            assert len(requests) == 4
            assert 'New explicitly submitted task' in json.dumps(requests[2])
            if switch:
                assert 'Task before idle death' not in json.dumps(requests[2])
            assert not TurnContext.index(previous.project.root).get('active_turn')
    finally:
        server.shutdown(); server.server_close()


def test_close_allows_an_admitted_session_to_finish_connecting(tmp_path, monkeypatch):
    """Close must not hold the connection lock while draining a session lock."""
    store = SessionStore(tmp_path / 'sessions')
    runtime = SessionCoordinator(store, {})
    session = runtime.activate(runtime.create())
    admitted, closing, connected = threading.Event(), threading.Event(), threading.Event()
    monkeypatch.setattr(runtime, 'quiesce', lambda: closing.set())
    def finish_admitted():
        with session._operation:
            admitted.set()
            assert closing.wait(3)
            with runtime._operation:
                connected.set()
    worker = threading.Thread(target=finish_admitted, daemon=True)
    worker.start()
    assert admitted.wait(3)
    closer = threading.Thread(target=runtime.close, daemon=True)
    closer.start()
    worker.join(3)
    closer.join(3)
    assert connected.is_set() and not worker.is_alive() and not closer.is_alive()
