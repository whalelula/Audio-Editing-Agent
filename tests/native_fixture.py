"""Local HTTP and scripted model fixture for native DSH sessions."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from harness_helpers import UnboundToolEndpoint
from messages_fixture import readable, response_bytes
from speech_agent.configuration.loader import load_config
from speech_agent.interfaces.http import create_app


@pytest.fixture
def native(tmp_path, monkeypatch, service):
    config = load_config()
    config['model_services'] = {'enabled': []}
    config['plugins'] = {name: {'enabled': False} for name in
                         ('separation', 'editing', 'generation')}
    config['dsh']['timeout_seconds'] = 30
    config['_dsh_session'] = {key: str(tmp_path/key) for key in ('home', 'store', 'cwd')}
    service.config.update(config)
    requests, wire_requests, script = [], [], []
    with TestClient(create_app(UnboundToolEndpoint(service), 'fixture-token')) as backend:
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                response = backend.get(self.path, headers={'Authorization': 'Bearer fixture-token'})
                self.send_response(response.status_code)
                self.end_headers()
                self.wfile.write(response.content)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                if self.path.startswith('/tools/'):
                    response = backend.post(self.path, json=body, headers={'Authorization': 'Bearer fixture-token'})
                    self.send_response(response.status_code)
                    self.end_headers()
                    self.wfile.write(response.content)
                    return
                wire_requests.append(body)
                body = readable(body)
                requests.append(body)
                response = (script[0](body) if script and callable(script[0]) else
                            script.pop(0) if script else 'Done.')
                if isinstance(response, dict):
                    payload = json.dumps(response['body']).encode()
                    self.send_response(response['status'])
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Content-Length', str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                payload = response_bytes(response, len(requests))
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Content-Length', str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *_): pass

        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        endpoint = f'http://127.0.0.1:{server.server_port}'
        config['dsh']['base_url'] = endpoint+'/v1'
        monkeypatch.setenv('DEEPSEEK_API_KEY', 'fixture-key')
        try:
            yield SimpleNamespace(config=config, requests=requests, script=script, endpoint=endpoint,
                                  wire_requests=wire_requests, service=service, workspace=tmp_path/'native')
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)
