"""Inspect real dsh wire requests; only the external LLM is simulated."""
from harness_helpers import UnboundToolEndpoint
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from speech_agent.dsh.profile import run_dsh
from speech_agent.configuration.loader import load_config
from speech_agent.dsh.conversation import Conversation
from speech_agent.execution.catalogue import loop_tools
from speech_agent.interfaces.http import create_app
from test_service import service
from messages_fixture import readable, response_bytes


@pytest.mark.parametrize('entrypoint', ['cli', 'chat'])
@pytest.mark.parametrize('enabled', [['sam', 'auk', 'stable_audio', 'ace_step'], ['ace_step']])
def test_system_guidance_and_tool_contracts_reach_first_request(
        tmp_path, monkeypatch, service, entrypoint, enabled):
    config = load_config(Path(__file__).parents[1]/'config/profiles/all-audio.json')
    # Give the router one model contract and verify it only reaches the wire when deployed.
    config['loop']['router_tools'].append('AuK-edit-tool')
    service.config['model_services'] = {'enabled': enabled}
    # The HTTP catalogue and native client must use the same explicit selection.
    service.config['plugins'] = config['plugins']
    seen = []
    app = create_app(UnboundToolEndpoint(service), 'fixture-token')
    with TestClient(app) as backend:
        response = backend.get('/tools', headers={'Authorization': 'Bearer fixture-token'})
        assert response.status_code == 200
        catalog = response.json()

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                response = backend.get(self.path, headers={'Authorization': self.headers.get('Authorization', '')})
                self.send_response(response.status_code)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(response.content)

            def do_POST(self):
                seen.append(readable(json.loads(self.rfile.read(int(self.headers['Content-Length'])))))
                payload = response_bytes('Capabilities received.')
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Content-Length', str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *_):
                pass

        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        endpoint = f'http://127.0.0.1:{server.server_port}'
        monkeypatch.setenv('DEEPSEEK_API_KEY', 'fixture-key')
        config['model_services'] = {'enabled': enabled}
        config['dsh']['base_url'] = endpoint + '/v1'
        config['dsh']['timeout_seconds'] = 45
        task = 'Describe your available audio capabilities without calling a tool.'
        try:
            if entrypoint == 'cli':
                result = run_dsh(task, tmp_path / 'cli', endpoint, 'fixture-token', config)
                assert result.returncode == 0, result.stderr + result.stdout
                assert len(seen) == 1
            else:
                conversation = Conversation(config, tmp_path / 'chat', 'description-test', endpoint, 'fixture-token')
                try:
                    conversation.start()
                    assert conversation.run(task)['returncode'] == 0
                    assert conversation.run('Describe them again without calling a tool.')['returncode'] == 0
                    assert len(seen) == 2
                finally:
                    conversation.close()
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    skill = (Path(__file__).resolve().parents[1]/'dsh_plugins'/'roles/router/skill.md').read_text().strip()
    authorized = set(loop_tools(config, 'router'))
    expected = {t['name']: {'name': t['name'], 'description': t['description'],
                            'parameters': t['input_schema']} for t in catalog if t['name'] in authorized}
    for request in seen:
        system = '\n'.join(m['content'] for m in request['messages'] if m['role'] == 'system')
        assert 'You are an AI agent powered by DeepSeek Harness.' in system
        assert skill in system
        for plugin in {tool['plugin'] for tool in catalog if tool['name'] in expected}:
            section = (Path(__file__).parents[1]/'resources/prompts/plugins'/plugin/'system.md').read_text().strip()
            assert section in system
        actual = {t['function']['name']: t['function'] for t in request['tools']}
        listener = actual['delegate_audio_edit']['parameters']['properties']['require_listener']['description']
        assert 'MOSS-Audio and Qwen3-Omni hear the same audio intervals' in listener
        assert 'separate replay of each candidate interval with the same neutral question' in listener
        assert set(actual) == authorized
        assert {name: actual[name] for name in expected} == expected
        assert ('AuK-edit-tool' in actual) == ('auk' in enabled)
        assert 'sam-separation-tool' not in actual
        if 'AuK-edit-tool' in actual:
            assert actual['AuK-edit-tool']['description'] not in system
        assert not any(m.get('tool_calls') for m in request['messages'])


@pytest.mark.parametrize('entrypoint', ['cli', 'chat'])
def test_operation_details_stay_on_disk_after_tools_and_inspect(tmp_path, monkeypatch, service, entrypoint):
    """Real dsh receives the compact results, never private model execution details."""
    config = load_config()
    config['loop']['router_tools'].append('AuK-edit-tool')
    service.config.update(config)
    seen = []
    marker = 'private-prepared-prompt-89317'
    edit = service.engines.edit
    def detailed(*args, **kwargs):
        result = edit(*args, **kwargs)
        return result | {'metadata': {'instruction': marker, 'nfe': 32,
                                     'service': {'settings': {'checkpoint': '/private/model'}}}}
    monkeypatch.setattr(service.engines, 'edit', detailed)
    calls = [
        ('AuK-edit-tool', {'sample_id': service.project.original_sample_id, 'instruction': 'Say goodbye'}),
        ('run_python', {'code': 'result = project.snapshot()'}),
    ]
    with TestClient(create_app(UnboundToolEndpoint(service), 'fixture-token')) as backend:
        class Handler(BaseHTTPRequestHandler):
            def reply(self, response):
                self.send_response(response.status_code)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(response.content)

            def do_GET(self):
                self.reply(backend.get(self.path, headers={'Authorization': 'Bearer fixture-token'}))

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                if self.path.startswith('/tools/'):
                    self.reply(backend.post(self.path, json=body, headers={'Authorization': 'Bearer fixture-token'}))
                    return
                seen.append(readable(body))
                payload = response_bytes(calls[len(seen)-1] if len(seen) <= len(calls) else 'Done.', len(seen))
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Content-Length', str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *_):
                pass

        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        endpoint = f'http://127.0.0.1:{server.server_port}'
        config['dsh']['base_url'] = endpoint + '/v1'
        config['model_services'] = {'enabled': ['sam', 'auk', 'stable_audio', 'ace_step']}
        config['dsh']['timeout_seconds'] = 45
        monkeypatch.setenv('DEEPSEEK_API_KEY', 'fixture-key')
        try:
            if entrypoint == 'cli':
                result = run_dsh('Edit then inspect.', tmp_path / 'dsh', endpoint, 'fixture-token', config)
                assert result.returncode == 0, result.stdout + result.stderr
            else:
                with Conversation(config, tmp_path / 'dsh', 'record-isolation', endpoint, 'fixture-token') as conversation:
                    assert conversation.run('Edit then inspect.')['returncode'] == 0
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)
    assert len(seen) == 3
    messages = seen[-1]['messages']
    results = [json.loads(m['content']) for m in messages if m['role'] == 'tool']
    assert len(results) == 2
    assert 'sample_id' in results[0] and 'assets' in results[1]['result']
    assert marker not in json.dumps(seen)
    assert '/private/model' not in json.dumps(seen)
    assert all('provenance' not in asset for asset in results[1]['result']['assets'].values())
    rows = [json.loads(line) for line in (service.project.root / 'operations.jsonl').read_text().splitlines()]
    assert len(rows) == 1 and rows[0]['parameters']['prompt'] == marker
    assert 'service' not in rows[0] and 'settings' not in json.dumps(rows[0])
