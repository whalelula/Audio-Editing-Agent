"""Loopback-only authenticated HTTP interface for a ModelHost."""
import hmac
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from speech_agent.models.errors import redact_secrets


def make_server(host, token, address):
    from speech_agent.models.artifacts import ArtifactStore, service_contract
    from pathlib import Path
    cfg = host.config.get('model_services', {})
    store = (ArtifactStore(Path(cfg['artifact_root'])/cfg['deployment_id']/host.engine/host.instance_id,
                           max_bytes=cfg.get('max_upload_bytes', 1024*1024*1024))
             if cfg.get('artifact_root') else None)
    if store is not None:
        host.result_sink = lambda rid, result: store.complete(host, rid, result)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass  # No request bodies or access credentials in HTTP logs.

        def respond(self, code, body):
            data = json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def route(self):
            if not hmac.compare_digest(self.headers.get('Authorization', ''), 'Bearer '+token):
                return self.respond(401, {'error': 'Invalid model-service credential'})
            try:
                if self.path.startswith('/v1/'):
                    if store is None:
                        raise ValueError('This service has no remote file transport')
                    self.connection.settimeout(cfg.get('upload_timeout', 120))
                    parts = self.path.strip('/').split('/')
                    if self.command == 'GET' and self.path == '/v1/health':
                        return self.respond(200, dict(host.status(), contract=service_contract(host)))
                    if self.command == 'POST' and len(parts) == 3 and parts[1] == 'uploads':
                        length = int(self.headers.get('Content-Length', '0'))
                        return self.respond(201, store.upload(parts[2], self.rfile, length))
                    if self.command == 'POST' and self.path == '/v1/requests':
                        length = int(self.headers.get('Content-Length', '0'))
                        if not 0 < length <= 1024*1024:
                            raise ValueError('Request must be JSON smaller than 1 MiB')
                        return self.respond(202, store.submit(host, json.loads(self.rfile.read(length))))
                    if len(parts) == 3 and parts[1] == 'requests' and self.command == 'GET':
                        return self.respond(200, store.result(host, parts[2]))
                    if len(parts) == 4 and parts[1] == 'requests' and parts[3] == 'cancel' and self.command == 'POST':
                        return self.respond(200, store.cancel(host, parts[2]))
                    if len(parts) == 5 and parts[1] == 'requests' and parts[3] == 'files' and self.command == 'GET':
                        path, size = store.file(host, parts[2], parts[4])
                        with path.open('rb') as source:
                            self.send_response(200)
                            self.send_header('Content-Type', 'application/octet-stream')
                            self.send_header('Content-Length', str(size))
                            self.end_headers()
                            while block := source.read(1024*1024):
                                self.wfile.write(block)
                        return
                    return self.respond(404, {'error': 'Unknown remote endpoint'})
                if self.command == 'GET' and self.path == '/health':
                    from speech_agent.models.lifecycle import process_stamp
                    import os
                    return self.respond(200, dict(host.status(), pid=os.getpid(),
                                                  process_stamp=process_stamp(os.getpid())))
                if self.command == 'POST' and self.path == '/shutdown':
                    self.respond(200, {'status': 'stopping'})
                    threading.Thread(target=self.server.shutdown, daemon=True).start()
                    return
                if self.command == 'POST' and self.path in {'/requests', '/prepare'}:
                    if store is not None and self.path == '/requests':
                        raise ValueError('Use the versioned file-ID protocol for remote inference')
                    length = int(self.headers.get('Content-Length', '0'))
                    if not 0 < length <= 1024*1024:
                        raise ValueError('Request must be JSON smaller than 1 MiB')
                    request = json.loads(self.rfile.read(length))
                    return self.respond(202, host.prepare(request) if self.path == '/prepare' else host.submit(request))
                parts = self.path.strip('/').split('/')
                if len(parts) == 2 and parts[0] == 'requests' and self.command == 'GET':
                    return self.respond(200, host.result(parts[1]))
                if len(parts) == 3 and parts[0] == 'requests' and parts[2] == 'cancel' and self.command == 'POST':
                    return self.respond(200, host.cancel(parts[1]))
                self.respond(404, {'error': 'Unknown endpoint'})
            except KeyError:
                self.respond(404, {'error': 'Unknown request'})
            except (ValueError, TypeError) as exc:
                self.respond(409, {'error': redact_secrets(str(exc), host.config)})
            except Exception as exc:
                self.respond(500, {'error': redact_secrets(str(exc), host.config)})

        do_GET = route
        do_POST = route

    server = ThreadingHTTPServer(address, Handler)
    server.daemon_threads = True
    return server
