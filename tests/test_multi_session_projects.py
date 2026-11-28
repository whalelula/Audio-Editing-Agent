"""Two independent audio tasks must share one real official DSH process."""
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time

import numpy as np
import soundfile as sf

from messages_fixture import readable, response_bytes
from speech_agent.configuration.loader import load_config
from speech_agent.execution.context import TurnContext
from speech_agent.execution.session_store import SessionStore
import speech_agent.execution.sessions as execution_sessions
from speech_agent.execution.tools import ToolExecutor
import speech_agent.interfaces.http as http
from test_service import Engines, Perception


def test_real_one_process_runs_independent_projects_concurrently(tmp_path, monkeypatch):
    """B must finish while A has an admitted, blocked Python audio tool."""
    held_a, release_a = threading.Event(), threading.Event()
    requests, tool_calls, events = {'A': [], 'B': []}, [], {'A': [], 'B': []}
    reports, process_snapshots = {'A': [], 'B': []}, []
    markers = {'A': 'INDEPENDENT_ROOT_A_ONLY', 'B': 'INDEPENDENT_ROOT_B_ONLY'}
    samples = {'A': np.full(800, .01), 'B': np.full(1600, .03)}
    gains = {'A': (2, 4), 'B': (3, 5)}
    request_lock = threading.Lock()
    handler_errors = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                body = readable(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
                text = json.dumps(body['messages'])
                labels = [label for label, marker in markers.items() if marker in text]
                assert len(labels) == 1, 'A native root received another root\'s task history'
                label = labels[0]
                with request_lock:
                    requests[label].append(body)
                    number = len(requests[label])
                turn, step = divmod(number - 1, 5)
                previous = [json.loads(message['content']) for message in body['messages']
                            if message['role'] == 'tool']
                if step == 0:
                    answer = ('run_python', {'code': 'result = project.snapshot()'})
                elif step == 1:
                    clip_id = next(iter(previous[-1]['result']['playlist']['clips']))
                    answer = ('run_python', {'code': f"project.update_clip({clip_id!r}, gain={gains[label][turn]!r})"})
                elif step == 2:
                    answer = ('run_python', {'code': 'render_mix()'})
                elif step == 3:
                    answer = ('workflow_finish', {'render_id': previous[-1]['render_id']})
                else:
                    answer = f'{label} turn {turn + 1} completed.'
                payload = response_bytes(answer, number)
            except Exception as exc:
                handler_errors.append(repr(exc))
                payload = json.dumps({'error': {'type': 'test_fixture_failure',
                                               'message': str(exc)}}).encode()
                self.send_response(500)
                self.send_header('Content-Length', str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    config = load_config()
    config['model_services'] = {'enabled': []}
    config['plugins'] = {name: {'enabled': False} for name in
                         ('editing', 'generation', 'separation')}
    config['dsh'].update(base_url=f'http://127.0.0.1:{server.server_port}', timeout_seconds=30,
                         api_key_env='DSH_MULTI_SESSION_TEST_KEY')
    monkeypatch.setenv('DSH_MULTI_SESSION_TEST_KEY', 'fixture-only')
    monkeypatch.setattr(execution_sessions, 'preflight', lambda settings: None)
    store = SessionStore(tmp_path / 'sessions')
    roots = {}

    class HeldAudioTool(ToolExecutor):
        def call(self, name, arguments):
            if self.project.root == roots['A'] and name == 'run_python' and 'update_clip' in arguments['code'] and not held_a.is_set():
                held_a.set()
                assert release_a.wait(20), 'The other independent session failed to finish'
            return super().call(name, arguments)

    def service_factory(project, settings, *, context):
        return HeldAudioTool(project, settings, engines=Engines(), perception=Perception(), context=context)

    try:
        with execution_sessions.SessionCoordinator(store, config, service_factory=service_factory,
                                                    backend_factory=http.backend) as runtime:
            session_ids = {}
            for label, data in samples.items():
                source = tmp_path / f'original-{label}.wav'
                sf.write(source, data, 8000, subtype='FLOAT')
                session_ids[label] = runtime.create(audio=source)
                roots[label] = store.path(session_ids[label]) / 'project'
            sessions = {label: runtime.activate(session_id) for label, session_id in session_ids.items()}
            for session in sessions.values():
                session.project.add_clip(session.project.original_sample_id)
            assert sessions['A'].root_id != sessions['B'].root_id
            assert roots['A'] != roots['B']
            original_call = runtime.proxy.call

            def observed_call(name, arguments, **identity):
                record = {'name': name, **identity, 'started': time.monotonic()}
                tool_calls.append(record)
                result = original_call(name, arguments, **identity)
                record['finished'] = time.monotonic()
                return result

            monkeypatch.setattr(runtime.proxy, 'call', observed_call)
            with ThreadPoolExecutor(max_workers=2) as pool:
                first = pool.submit(sessions['A'].execute, markers['A'] + ': set gain to 2', events['A'].append)
                try:
                    assert held_a.wait(15), (first.result(timeout=1) if first.done() else 'A never reached its audio tool')
                    process = runtime.conversation._process
                    assert process is not None and process.poll() is None
                    process_identity = {
                        'pid': process.pid,
                        'command': Path(f'/proc/{process.pid}/cmdline').read_bytes().decode().split('\0')[:-1],
                        'official_dsh': config['_installation']['dsh'],
                    }
                    assert config['_installation']['dsh']['cli_path'] in process_identity['command']
                    process_snapshots.append({'phase': 'A audio tool held', 'pid': process.pid})
                    second = pool.submit(sessions['B'].execute,
                                         markers['B'] + ': set gain to 3', events['B'].append)
                    reports['B'].append(second.result(timeout=15))
                    assert reports['B'][0]['status'] == 'completed', reports['B'][0]
                    assert reports['B'][0]['committed'] is True
                    assert not first.done() and not release_a.is_set(), 'The root sessions did not overlap'
                    assert runtime.conversation._process is process and process.poll() is None
                    process_snapshots.append({'phase': 'B completed while A tool held', 'pid': process.pid})
                    assert sessions['A'].project.clips()[0].gain == 1
                    assert sessions['B'].project.clips()[0].gain == 3
                finally:
                    release_a.set()
                reports['A'].append(first.result(timeout=15))

            for label in ('A', 'B'):
                report = sessions[label].execute(markers[label] + ': follow-up gain change', events[label].append)
                reports[label].append(report)
                assert runtime.conversation._process is process and process.poll() is None
                process_snapshots.append({'phase': label + ' follow-up completed', 'pid': process.pid})
            assert not handler_errors, handler_errors
            assert len(requests['A']) == len(requests['B']) == 10
            assert {row['pid'] for row in process_snapshots} == {process.pid}
            assert len(list((store.root / 'dsh-home/profiles').glob('*'))) == 1

            native_logs = {}
            for path in (store.root / 'dsh-sessions').glob('*/*/session.v4.jsonl'):
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                native_logs[rows[0]['id']] = {'path': str(path), 'header': rows[0]}
            assert set(native_logs) == {session.root_id for session in sessions.values()}
            bindings = {}
            for label, session in sessions.items():
                peer = 'B' if label == 'A' else 'A'
                native = native_logs[session.root_id]
                assert not native['header'].get('parentSession')
                assert native['header'].get('origin') != 'subagent'
                assert all(event['session_id'] == session.root_id for event in events[label])
                assert sum(event['type'] == 'turn/end' for event in events[label]) == 2
                assert len(list((roots[label] / 'turns').glob('turn_*/report.json'))) == 2
                assert TurnContext.index(roots[label])['active_turn'] is None
                assert session.project.clips()[0].gain == gains[label][1]
                asset_path = Path(session.project.clips()[0].source.file_path)
                assert asset_path.is_relative_to(roots[label])
                assert not asset_path.is_relative_to(roots[peer])
                for turn, report in enumerate(reports[label]):
                    assert report['status'] == 'completed' and report['committed'] is True, report
                    assert report['instruction'].startswith(markers[label])
                    assert report['assistant_response'] == f'{label} turn {turn + 1} completed.'
                    output = Path(report['output_path'])
                    assert output.is_relative_to(roots[label]) and not output.is_relative_to(roots[peer])
                    actual, rate = sf.read(output)
                    assert rate == 8000 and actual.shape == samples[label].shape
                    np.testing.assert_allclose(actual, samples[label] * gains[label][turn], atol=1e-6)
                    assert json.loads((output.parent / 'report.json').read_text())['turn_id'] == report['turn_id']
                original, _ = sf.read(tmp_path / f'original-{label}.wav')
                np.testing.assert_allclose(original, samples[label], atol=1e-8)
                assert markers[peer] not in json.dumps(requests[label])
                assert markers[label] in json.dumps(requests[label][5]['messages'])
                calls = [call for call in tool_calls if call['root_id'] == session.root_id]
                assert len(calls) == 8
                assert {call['agent_id'] for call in calls} == {session.root_id}
                assert all(call['generation'] > 0 and 'finished' in call for call in calls)
                bindings[label] = {'session_id': session.id, 'root_id': session.root_id,
                                   'project': str(roots[label]), 'native_log': native, 'reports': reports[label]}
            assert len(tool_calls) == 16
            (tmp_path / 'multi-session-evidence.json').write_text(json.dumps({
                'uses_real_official_dsh': True, 'model_api': 'deterministic localhost Messages fixture',
                'cloud_models_called': False, 'process': process_identity,
                'process_snapshots': process_snapshots, 'bindings': bindings,
                'tool_calls': tool_calls, 'events': events,
                'request_count': {label: len(items) for label, items in requests.items()},
            }, indent=2))
            (tmp_path / 'model-requests.json').write_text(json.dumps(requests, indent=2))
    finally:
        release_a.set()
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=5)
