"""Exercise the real dsh profile without an API key, against a local tool server."""
import importlib.util
import json
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from speech_agent.config import load_config

V1 = Path(__file__).parents[1]


def test_real_profile_registers_only_backend_audio_tools(tmp_path):
    module_spec = importlib.util.spec_from_file_location('launch_dsh_runtime', V1 / 'scripts/launch_dsh.py')
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    from speech_agent.service import TOOLS
    catalog = TOOLS
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            assert self.headers.get('Authorization') == 'Bearer test-secret'
            data = json.dumps(catalog).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(data)
        def log_message(self, *args):
            pass
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        prepared = module.prepare_launch('inspect', tmp_path, f'http://127.0.0.1:{server.server_port}', 'test-secret', load_config())
        path = tmp_path / '.dsh/profiles/speech-agent/cordis.patch.yml'
        source = Path(prepared['env']['TSX_TSCONFIG_PATH']).parent
        tree = module.build_profile(source, V1 / 'plugins', 'deepseek-chat')
        rows = tree[0]['insert']
        rows[:] = [row for row in rows if row['id'] not in {'headless-runner', 'headless-startup'}]
        rows.append({'id': 'audio-audit', 'name': str(V1 / 'tests/helpers/audit.ts')})
        module._write_profile(path, tree, tmp_path)
        command = prepared['command'][:-2]  # Audit has no headless --json/- arguments.
        result = subprocess.run(command, cwd=prepared['cwd'], env=prepared['env'], text=True,
                                capture_output=True, timeout=90)
        assert result.returncode == 0, result.stderr
        output = json.loads(result.stdout.strip().splitlines()[-1])
        assert sorted(tool['name'] for tool in output['tools']) == sorted(tool['name'] for tool in catalog)
    finally:
        server.shutdown()
        server.server_close()


def test_real_headless_loop_calls_audio_backend_and_persists_session(tmp_path, monkeypatch):
    module_spec = importlib.util.spec_from_file_location('launch_dsh_loop', V1 / 'scripts/launch_dsh.py')
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    observed = {'requests': 0, 'calls': []}
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            catalog = [{'name': 'planning_test', 'description': 'Set a test gain', 'plugin': 'planning',
                'input_schema': {'type': 'object', 'properties': {'gain': {'type': 'number'}}, 'required': ['gain']}}]
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(catalog).encode())
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            if self.path == '/tools/planning_test':
                observed['calls'].append(body)
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({'gain': body['arguments']['gain'], 'updated': True}).encode())
                return
            observed['requests'] += 1
            assert self.path.endswith('/chat/completions')
            assert sorted(tool['function']['name'] for tool in body['tools']) == ['planning_test']
            if observed['requests'] == 1:
                delta = {'role': 'assistant', 'tool_calls': [{'index': 0, 'id': 'call_gain', 'type': 'function',
                    'function': {'name': 'planning_test', 'arguments': '{"gain": 2}'}}]}
                reason = 'tool_calls'
            else:
                delta = {'role': 'assistant', 'content': 'Audio tool result received.'}
                reason = 'stop'
            events = [
                {'id': 'chat-test', 'object': 'chat.completion.chunk', 'created': 1, 'model': 'deepseek-chat',
                 'choices': [{'index': 0, 'delta': delta, 'finish_reason': None}]},
                {'id': 'chat-test', 'object': 'chat.completion.chunk', 'created': 1, 'model': 'deepseek-chat',
                 'choices': [{'index': 0, 'delta': {}, 'finish_reason': reason}],
                 'usage': {'prompt_tokens': 100, 'completion_tokens': 10, 'total_tokens': 110}},
            ]
            payload = ''.join('data: ' + json.dumps(event) + '\n\n' for event in events) + 'data: [DONE]\n\n'
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Content-Length', str(len(payload.encode())))
            self.end_headers()
            self.wfile.write(payload.encode())
        def log_message(self, *args):
            pass
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    endpoint = f'http://127.0.0.1:{server.server_port}'
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'local-test-key')
    monkeypatch.setenv('DEEPSEEK_BASE_URL', endpoint + '/v1')
    try:
        config=load_config();config['dsh']['timeout_seconds']=30
        config['deepseek']['base_url']=endpoint+'/v1'
        result = module.run_dsh('Set gain to two.', tmp_path, endpoint, 'local-tool-token', config)
        assert result.returncode == 0, result.stderr + '\n' + result.stdout
        assert observed['calls'] == [{'arguments': {'gain': 2}}]
        assert observed['requests'] == 2
        events = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
        assert events[-1]['type'] == 'final'
        logs = list((tmp_path / '.dsh/sessions').rglob('*.jsonl'))
        assert logs, 'Lossless session log is required'
        assert any('planning_test' in log.read_text() for log in logs)
    finally:
        server.shutdown()
        server.server_close()


def test_catalog_failure_prevents_headless_execution(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location('launch_dsh_failure', V1 / 'scripts/launch_dsh.py')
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
        assert 'headless-runner' in result.stderr
        assert 'step_start' not in result.stdout
    finally:
        server.shutdown()
        server.server_close()
