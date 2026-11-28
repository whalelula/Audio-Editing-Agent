"""Client of persistent model services. Never starts a local model process."""
from __future__ import annotations

import json
from pathlib import Path
import threading
import sys
import time
from urllib.parse import urlsplit
import uuid

from speech_agent.models.clients import EngineError, EngineTimeout
from speech_agent.models.host import model_settings
from speech_agent.models.registry import get_model


def service_url(config, engine):
    value = config.get(engine, {}).get('service_url',
        'http://127.0.0.1:'+str(get_model(engine).port))
    parsed = urlsplit(value)
    if (parsed.scheme != 'http' or parsed.hostname != '127.0.0.1' or
            parsed.username or parsed.password or parsed.path not in ('', '/') or
            parsed.query or parsed.fragment or parsed.port is None or not 0 < parsed.port < 65536):
        raise ValueError(f'{engine}.service_url must be http://127.0.0.1:<port>')
    return value.rstrip('/')


def state_dir(config):
    explicit = config.get('model_services', {}).get('state_dir')
    if explicit:
        return Path(explicit)
    from speech_agent.configuration.loader import V1
    return Path(config.get('dsh', {}).get('runtime_dir', V1/'.runtime'))/'model-services'


def connection(config, engine):
    from .artifacts import remote_mode
    if remote_mode(config):
        from .artifact_client import remote_connection
        service, token = remote_connection(config, engine)
        return service['url'], token
    url = service_url(config, engine)
    try:
        record = json.loads((state_dir(config)/f'{engine}.json').read_text())
        if record['url'] != url or not record['token']:
            raise ValueError('Service address differs from its running configuration')
    except (OSError, ValueError, KeyError) as exc:
        raise EngineError(f'{engine} service is not configured/running; use ./run models start --engine {engine}') from exc
    return url, record['token']


def http_call(url, token, method, path, body=None, timeout=10):
    import httpx
    try:
        with httpx.Client(trust_env=False, timeout=timeout) as client:
            response = client.request(method, url+path, headers={'Authorization': 'Bearer '+token}, json=body)
        data = response.json()
        if response.is_error:
            raise EngineError(data.get('error', f'Model service HTTP {response.status_code}'))
        return data
    except (httpx.HTTPError, ValueError) as exc:
        raise EngineError(f'Model service unavailable at {url}; check ./run models status') from exc


def check_service(config, engine, *, require_loaded=False):
    from .artifacts import remote_mode
    if remote_mode(config):
        from .artifact_client import check_remote
        return check_remote(config, engine, require_loaded)
    url, token = connection(config, engine)
    status = http_call(url, token, 'GET', '/health')
    if status['engine'] != engine or status['settings'] != model_settings(config, engine):
        raise EngineError(f'{engine} model configuration differs; stop and restart the service')
    if (status['phase'] in {'failed','stopped'} or
            (status['phase']=='loading' and not status.get('initialized')) or
            (require_loaded and not status['loaded'])):
        raise EngineError(f'{engine} service is {status["phase"]}: {status.get("error") or "not ready"}')
    return status


class RemoteWorker:
    def __init__(self, config, engine):
        self.config, self.engine = config, engine
        self._lock = threading.RLock()
        self._serial = threading.Lock()
        self._active = None
        self._epoch = 0

    def request(self, payload):
        from .artifacts import remote_mode
        if remote_mode(self.config):
            from .artifact_client import ArtifactClient
            with self._lock:
                epoch = self._epoch
            with self._serial:
                client = ArtifactClient(self.config, self.engine)
                def activate(rid, request):
                    with self._lock:
                        if epoch != self._epoch:
                            raise EngineError('Engine request cancelled before submission')
                        self._active = (client.service['url'], client.token, rid)
                        # Cancellation must observe submission and its acknowledgement
                        # as one operation, never cancel a not-yet-created job.
                        client.call('POST', '/requests', request)
                def publish(action):
                    with self._lock:
                        if epoch != self._epoch:
                            raise EngineError('Engine request cancelled before completion')
                        result = action()
                        self._active = None
                        return result
                try:
                    return client.request(payload, activate=activate, cancelled=lambda: epoch != self._epoch,
                                          publish=publish)
                finally:
                    with self._lock:
                        self._active = None
        with self._lock:
            epoch = self._epoch
        with self._serial:
            url, token = connection(self.config, self.engine)
            check_service(self.config, self.engine)
            rid = uuid.uuid4().hex
            deadline = time.monotonic() + 2*float(self.config[self.engine].get('timeout',1800)) + 30
            completed = False
            try:
                with self._lock:
                    if epoch != self._epoch:
                        raise EngineError('Engine request cancelled while queued')
                    self._active = (url, token, rid)
                    http_call(url, token, 'POST', '/requests', {
                        'request_id': rid, 'settings': model_settings(self.config, self.engine), 'arguments': payload})
                while True:
                    with self._lock:
                        if epoch != self._epoch:
                            raise EngineError('Engine request cancelled')
                    result = http_call(url, token, 'GET', '/requests/'+rid)
                    with self._lock:
                        if epoch != self._epoch:
                            raise EngineError('Engine request cancelled before completion')
                        if result['status'] == 'completed':
                            completed = True
                            return result['result']
                    if result['status'] in {'failed','cancelled'}:
                        completed = True
                        raise EngineError(result.get('error', 'Engine request cancelled'))
                    if time.monotonic() > deadline:
                        raise EngineTimeout('Model service request exceeded its time budget')
                    time.sleep(.2)
            finally:
                with self._lock:
                    if self._active == (url,token,rid):
                        self._active = None
                        if not completed:
                            original = sys.exc_info()[1]
                            try:
                                http_call(url, token, 'POST', '/requests/'+rid+'/cancel', timeout=40)
                            except EngineError as exc:
                                if original is None:
                                    raise
                                original.add_note(f'Cancellation acknowledgement unavailable: {exc}')

    def cancel(self):
        with self._lock:
            self._epoch += 1
            if self._active:
                url, token, rid = self._active
                from .artifacts import remote_mode
                prefix = '/v1' if remote_mode(self.config) else ''
                http_call(url, token, 'POST', prefix+'/requests/'+rid+'/cancel', timeout=40)

    def close(self):
        from .artifacts import remote_mode
        if remote_mode(self.config):
            return  # A disconnected client does not cancel inference on the service.
        self.cancel()  # Only this client's in-flight job, never the service itself.
