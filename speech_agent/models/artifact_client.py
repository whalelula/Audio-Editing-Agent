"""SSH-forwarded HTTP client with durable receipts and explicit result recovery."""
from __future__ import annotations
import json
from pathlib import Path, PurePosixPath
import time
import uuid

import httpx

from .artifacts import PROTOCOL, INPUT_FIELDS, inference_settings, transform
from .clients import EngineError, EngineTimeout


def remote_connection(config, engine, *, allocate=False, instance_id=None):
    try:
        path = Path(config['model_services']['connection_file'])
        record = json.loads(path.read_text())
        if record['protocol_version'] != PROTOCOL:
            raise ValueError('Protocol version differs')
        service = record['services'][engine]
        from .remote import service_url
        if service['url'] != service_url(config, engine):
            raise ValueError('Service URL differs from connection file')
        replicas = [service, *service.get('replicas', [])]
        if instance_id is not None:
            matches = [replica for replica in replicas if replica['instance_id'] == instance_id]
            if len(matches) != 1:
                raise ValueError('Receipt belongs to a different remote instance')
            service = matches[0]
        elif allocate and len(replicas) > 1:
            # A single transaction rotates across all daily Agent processes on this client.
            import sqlite3
            from contextlib import closing
            with closing(sqlite3.connect(path.parent / 'replica-rotation.sqlite3')) as db, db:
                db.execute('BEGIN IMMEDIATE')
                db.execute('CREATE TABLE IF NOT EXISTS rotation (engine TEXT PRIMARY KEY, position INTEGER NOT NULL)')
                row = db.execute('SELECT position FROM rotation WHERE engine=?', (engine,)).fetchone()
                position = row[0] if row else 0
                service = replicas[position % len(replicas)]
                db.execute('INSERT OR REPLACE INTO rotation VALUES (?, ?)', (engine, position + 1))
        service_url({engine: {'service_url': service['url']}}, engine)
        if service['contract']['deployment_id'] != record['deployment_id']:
            raise ValueError('Deployment identity differs')
        token = Path(service['token_file']).read_text().strip()
        if not token or any(c.isspace() for c in token):
            raise ValueError('Invalid service credential file')
        return service, token
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise EngineError('Invalid remote connection; connect the cloud SSH tunnels and load their connection file') from exc


def check_remote(config, engine, require_loaded=False, *, selected=None):
    from .remote import http_call
    service, token = selected or remote_connection(config, engine)
    status = http_call(service['url'], token, 'GET', '/v1/health')
    if (status.get('contract') != service['contract'] or status.get('instance_id') != service['instance_id']
            or status.get('engine') != engine
            or inference_settings(config, engine) != service['contract']['inference']):
        raise EngineError(f'{engine} remote configuration or instance differs; reconnect explicitly')
    if status['phase'] in {'failed', 'stopped'} or not status.get('initialized') or require_loaded and not status['loaded']:
        raise EngineError(f'{engine} remote service is {status["phase"]}')
    return status


class ArtifactClient:
    def __init__(self, config, engine):
        self.config, self.engine = config, engine
        self.service, self.token = remote_connection(config, engine)
        self.timeout = float(config.get(engine, {}).get('timeout', 1800))

    def call(self, method, path, body=None):
        from .remote import http_call
        return http_call(self.service['url'], self.token, method, '/v1'+path, body)

    def upload(self, fid, path):
        try:
            with path.open('rb') as source, httpx.Client(trust_env=False, timeout=self.timeout) as client:
                response = client.post(self.service['url']+'/v1/uploads/'+fid, content=source,
                    headers={'Authorization': 'Bearer '+self.token, 'Content-Length': str(path.stat().st_size),
                             'Content-Type': 'application/octet-stream'})
                response.raise_for_status()
                if response.json() != {'file_id': fid, 'size': path.stat().st_size}:
                    raise ValueError('Upload receipt differs')
        except (OSError, ValueError, httpx.HTTPError) as exc:
            raise EngineError('Audio upload failed; inference was not submitted') from exc

    def request(self, payload, *, activate=None, cancelled=None, publish=None):
        self.service, self.token = remote_connection(self.config, self.engine, allocate=True)
        check_remote(self.config, self.engine, selected=(self.service, self.token))
        rid = uuid.uuid4().hex
        root = Path(payload['output_dir']).resolve()/('remote-'+rid)
        root.mkdir(parents=True, mode=0o700)
        arguments = dict(payload)
        arguments.pop('output_dir')
        inputs = {}
        for field in INPUT_FIELDS & arguments.keys():
            if arguments[field] is not None:
                source = Path(arguments[field]).resolve()
                fid = uuid.uuid4().hex
                inputs[fid] = str(source)
                arguments[field] = {'file_id': fid}
        receipt = dict(protocol_version=PROTOCOL, engine=self.engine, request_id=rid,
                       instance_id=self.service['instance_id'], contract=self.service['contract'],
                       inputs=inputs, arguments=arguments, state='uploading')
        path = root/'request.json'
        path.write_text(json.dumps(receipt, indent=2))
        for fid, source in inputs.items():
            if cancelled and cancelled():
                raise EngineError('Engine request cancelled before upload')
            self.upload(fid, Path(source))
        if cancelled and cancelled():
            raise EngineError('Engine request cancelled before submission')
        # A receipt written before POST makes even a lost acknowledgement recoverable.
        receipt['state'] = 'submitted_or_unknown'
        path.write_text(json.dumps(receipt, indent=2))
        try:
            request = {'request_id': rid, 'contract': self.service['contract'], 'arguments': arguments}
            if activate:
                activate(rid, request)
            else:
                self.call('POST', '/requests', request)
            return self.resume(path, cancelled=cancelled, publish=publish)
        except EngineError as exc:
            exc.add_note(f'Request {rid}; retrieve without resubmission using receipt {path}')
            raise

    def resume(self, receipt_path, *, cancelled=None, publish=None):
        path = Path(receipt_path).resolve()
        receipt = json.loads(path.read_text())
        if receipt['instance_id'] != self.service['instance_id']:
            self.service, self.token = remote_connection(self.config, self.engine, instance_id=receipt['instance_id'])
        if (receipt['engine'] != self.engine or receipt['protocol_version'] != PROTOCOL
                or receipt['instance_id'] != self.service['instance_id'] or receipt['contract'] != self.service['contract']):
            raise EngineError('Receipt belongs to a different remote instance; automatic replay is forbidden')
        check_remote(self.config, self.engine, selected=(self.service, self.token))
        deadline = time.monotonic()+2*self.timeout+30
        while True:
            if cancelled and cancelled():
                raise EngineError('Engine request cancelled')
            job = self.call('GET', '/requests/'+receipt['request_id'])
            if job['status'] == 'completed':
                return self.download(path, job, cancelled=cancelled, publish=publish)
            if job['status'] in {'failed', 'cancelled'}:
                raise EngineError(job.get('error', 'Engine request cancelled'))
            if time.monotonic() > deadline:
                raise EngineTimeout(f'Remote wait timed out; request may continue. Resume {path}')
            time.sleep(.2)

    def download(self, receipt_path, job, *, cancelled=None, publish=None):
        def check_cancelled():
            if cancelled and cancelled():
                raise EngineError('Engine request cancelled during download; receipt remains recoverable')
        check_cancelled()
        path = Path(receipt_path)
        receipt = json.loads(path.read_text())
        final = path.parent/'artifacts'
        completed = final/'.transfer-result.json'
        if completed.is_file():
            result = json.loads(completed.read_text())
            if all(Path(item['local_path']).is_file() for item in result['metadata']['transfer']['artifacts']):
                check_cancelled()
                return publish(lambda: result) if publish else result
            raise EngineError('Previously downloaded output is missing')
        stage = path.parent/('download-'+uuid.uuid4().hex)
        stage.mkdir(mode=0o700)
        references = {'input://'+fid: p for fid, p in receipt['inputs'].items()}
        references.update({str(p): p for p in receipt['inputs'].values()})
        # Cloud input paths can occur inside trace JSON rather than the result object.
        for fid, local in receipt['inputs'].items():
            references['input://'+fid] = local
        entries = []
        seen = set()
        try:
            with httpx.Client(trust_env=False, timeout=self.timeout,
                              headers={'Authorization': 'Bearer '+self.token}) as client:
                for entry in job['artifacts']:
                    check_cancelled()
                    rel = PurePosixPath(entry['relative_path'])
                    if rel.is_absolute() or '..' in rel.parts or '\\' in str(rel) or not rel.parts or str(rel) in seen or str(rel)=='.transfer-result.json':
                        raise ValueError('Invalid artifact path')
                    seen.add(str(rel))
                    dest = stage/str(rel)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    url = self.service['url']+'/v1/requests/'+receipt['request_id']+'/files/'+entry['file_id']
                    with client.stream('GET', url) as response, dest.open('xb') as target:
                        response.raise_for_status()
                        count = 0
                        for block in response.iter_bytes():
                            check_cancelled()
                            target.write(block); count += len(block)
                        if count != entry['size']:
                            raise ValueError('Incomplete artifact download')
                    local = str(final/str(rel))
                    references['artifact://'+entry['file_id']] = local
                    references[entry['remote_path']] = local
                    entries.append(dict(entry, local_path=local))
            def rewrite(value):
                if value in references:
                    return references[value]
                for fid, local in receipt['inputs'].items():
                    if value.endswith('/uploads/'+fid+'.wav'):
                        return local
                if value.startswith(('artifact://', 'input://')):
                    raise ValueError('Result references an absent artifact')
                return value
            for entry in entries:
                check_cancelled()
                dest = stage/entry['relative_path']
                if dest.suffix == '.json':
                    dest.write_text(json.dumps(transform(json.loads(dest.read_text()), rewrite), ensure_ascii=False, indent=2))
            result = transform(job['result'], rewrite)
            result.setdefault('metadata', {})['transfer'] = dict(protocol_version=PROTOCOL, request_id=receipt['request_id'],
                receipt_path=str(path), artifacts=entries, transport='ssh-forwarded-http', complete=True)
            (stage/'.transfer-result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
            def finish():
                check_cancelled()
                stage.rename(final)
                (path.parent/'complete.json').write_text(json.dumps({'request_id':receipt['request_id'],'complete':True}))
                return result
            # RemoteWorker publishes under its cancellation lock; explicit resume
            # has no worker owner and uses the same final check directly.
            return publish(finish) if publish else finish()
        except (OSError, ValueError, KeyError, httpx.HTTPError) as exc:
            raise EngineError(f'Output download incomplete; resume the same request using {path}') from exc
