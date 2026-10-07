"""Exercise the real dsh profile without an API key, against a local tool server."""
import importlib.util
import json
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import pytest
from speech_agent.configuration.loader import load_config
from speech_agent.execution.catalogue import described_tools

V1 = Path(__file__).parents[1]


@pytest.mark.parametrize('effort', [None, 'off', 'low', 'high', 'max'])
def test_real_controller_loop_calls_audio_backend_and_persists_session(tmp_path, monkeypatch, effort):
    module_spec = importlib.util.spec_from_file_location('launch_dsh_loop', V1 / 'speech_agent/dsh/profile.py')
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    observed = {'requests': 0, 'calls': [], 'model_requests': []}
    live_events = []
    plan_received = threading.Event()
    def on_event(event):
        live_events.append(event)
        if event.get('type') == 'todo/write':
            plan_received.set()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            catalog = described_tools(config)
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(catalog).encode())
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            if self.path == '/tools/playing_update':
                observed['calls'].append(body)
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({'gain': body['arguments']['properties']['gain'], 'updated': True}).encode())
                return
            observed['requests'] += 1
            observed['model_requests'].append(body)
            assert self.path.endswith('/messages')
            from messages_fixture import readable, response_bytes
            body = readable(body)
            assert {tool['function']['name'] for tool in body['tools']} == {
                'playing_update', 'mixing_render', 'workflow_finish', 'workflow_stop', 'skill', 'todo_write', 'subagent', 'subagent_fork'}
            if observed['requests'] == 1:
                delta = {'role': 'assistant', 'tool_calls': [{'index': 0, 'id': 'call_plan', 'type': 'function',
                    'function': {'name': 'todo_write', 'arguments': json.dumps({'todos': [
                        {'content': 'Change gain', 'status': 'in_progress'}]})}}]}
                reason = 'tool_calls'
            elif observed['requests'] == 2:
                assert plan_received.wait(3), 'Plan must be visible before the model finishes'
                delta = {'role': 'assistant', 'tool_calls': [{'index': 0, 'id': 'call_gain', 'type': 'function',
                    'function': {'name': 'playing_update', 'arguments': '{"clip_id":"clip-fixture","properties":{"gain":2}}'}}]}
                reason = 'tool_calls'
            else:
                delta = {'role': 'assistant', 'content': 'Audio tool result received.'}
                reason = 'stop'
            response = [(c['function']['name'], json.loads(c['function']['arguments'])) for c in delta.get('tool_calls', [])] or delta.get('content', '')
            payload = response_bytes(response, observed['requests'])
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        def log_message(self, *args):
            pass
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    endpoint = f'http://127.0.0.1:{server.server_port}'
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'local-test-key')
    monkeypatch.setenv('DEEPSEEK_BASE_URL', endpoint + '/v1')
    try:
        config=load_config();config['dsh']['timeout_seconds']=30
        if effort is None:
            config['dsh'].pop('reasoning_effort', None)
        else:
            config['dsh']['reasoning_effort'] = effort
        config['plugins'] = {name: {'enabled': False} for name in ('editing','generation','separation','dsp','omni-lens')}
        config['plugins']['playing'] = {'tools': ['playing_update','mixing_render']}
        config['dsh']['base_url']=endpoint+'/v1'
        result = module.run_dsh('Set gain to two.', tmp_path, endpoint, 'local-tool-token', config,
                                on_event=on_event)
        assert result.returncode == 0, result.stderr + '\n' + result.stdout
        assert len(observed['calls']) == 1
        call = observed['calls'][0]
        assert call['arguments'] == {'clip_id': 'clip-fixture', 'properties': {'gain': 2}}
        assert call['root_id'] == call['agent_id'] and call['generation'] == 1
        assert observed['requests'] == 3
        for request in observed['model_requests']:
            assert request['thinking'] == {'type': 'disabled' if effort == 'off' else 'enabled'}
            if effort == 'off':
                assert 'output_config' not in request
            else:
                assert request['output_config'] == {'effort': effort or 'high'}
        plan = next(event for event in live_events if event.get('type') == 'todo/write')
        assert plan['todos'] == [{'content': 'Change gain', 'status': 'in_progress'}]
        events = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
        assert events[-1]['type'] == 'final'
        logs = list((tmp_path / '.dsh/sessions').rglob('*.jsonl'))
        assert logs, 'Lossless session log is required'
        assert any('playing_update' in log.read_text() for log in logs)
    finally:
        server.shutdown()
        server.server_close()


def test_catalog_failure_prevents_controller_execution(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location('launch_dsh_failure', V1 / 'speech_agent/dsh/profile.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(503)
            self.end_headers()
            self.wfile.write(b'backend not ready')
        def log_message(self, *args):
            pass
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.delenv('DEEPSEEK_API_KEY', raising=False)
    try:
        config=load_config();config['dsh']['timeout_seconds']=15
        result = module.run_dsh('Edit speech.', tmp_path, f'http://127.0.0.1:{server.server_port}', '',config)
        assert result.returncode != 0
        assert 'session-control' in result.stderr or 'catalog' in result.stderr or 'process exited' in result.stderr
        assert 'step_start' not in result.stdout
    finally:
        server.shutdown()
        server.server_close()
