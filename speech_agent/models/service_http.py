"""Loopback-only authenticated HTTP interface for a ModelHost."""
import hmac
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from speech_agent.models.errors import redact_secrets


def make_server(host, token, address):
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
