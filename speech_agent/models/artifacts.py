"""Versioned file transport for model hosts; every inference gets private paths."""
from __future__ import annotations
import copy
import json
import os
from pathlib import Path
import re
import threading
import uuid

PROTOCOL = 'audio-artifacts/1'
INPUT_FIELDS = {'source_path', 'reference_audio_path', 'reference_path'}


def remote_mode(config):
    return config.get('model_services', {}).get('mode', 'local') == 'remote'


def inference_settings(config, engine):
    from speech_agent.configuration.paths import PATH_FIELDS
    from speech_agent.models.registry import get_model
    spec = get_model(engine)
    excluded = PATH_FIELDS | set(spec.installed_defaults) | {'repo', 'checkpoint_root', 'device', 'judge_device', 'service_url', 'timeout', 'offline'}
    settings = {k: v for k, v in {**spec.defaults, **config.get(engine, {})}.items() if k not in excluded}
    if spec.prompt_enhancement:
        settings['pe_model'] = config.get('deepseek', {}).get('model', 'deepseek-chat')
    return settings


def service_contract(host):
    if not hasattr(host, '_artifact_contract'):
        cfg = host.config.get('model_services', {})
        provenance = {}
        if host.config[host.engine].get('repo'):
            from speech_agent.installation.provenance import model_provenance
            from speech_agent.installation.checks import sources_lock
            from speech_agent.models.registry import get_model
            provenance = model_provenance(host.engine, host.config[host.engine])
            provenance['locked_weights'] = sources_lock().get('weights', {}).get(get_model(host.engine).installation.source, {})
        if cfg.get('identity_file'):
            provenance['deployment'] = json.loads(Path(cfg['identity_file']).read_text())['services'][host.engine]
        host._artifact_contract = dict(protocol_version=PROTOCOL, engine=host.engine,
            deployment_id=cfg['deployment_id'], code_snapshot_id=cfg['code_snapshot_id'],
            inference=inference_settings(host.config, host.engine), provenance=provenance)
        if host.settings.get('pe_rules'):
            host._artifact_contract['pe_rules'] = host.settings['pe_rules']
    return copy.deepcopy(host._artifact_contract)


def identifier(value):
    if not isinstance(value, str) or re.fullmatch('[0-9a-f]{32}', value) is None:
        raise ValueError('Invalid file or request ID')
    return value


def transform(value, rewrite):
    if isinstance(value, dict):
        return {k: transform(v, rewrite) for k, v in value.items()}
    if isinstance(value, list):
        return [transform(v, rewrite) for v in value]
    return rewrite(value) if isinstance(value, str) else value


class ArtifactStore:
    def __init__(self, root, *, max_bytes=1024*1024*1024):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.uploads = self.root/'uploads'
        self.uploads.mkdir(exist_ok=True, mode=0o700)
        self.max_bytes = max_bytes
        self.lock = threading.RLock()
        self.requests = {}
        self.results = {}

    def upload(self, fid, stream, length):
        identifier(fid)
        if not 0 < length <= self.max_bytes:
            raise ValueError('Invalid audio upload length')
        final = self.uploads/(fid+'.wav')
        partial = self.uploads/(fid+'.part')
        with self.lock:
            if final.exists() or partial.exists():
                raise ValueError('Upload ID already exists')
            fd = os.open(partial, os.O_WRONLY|os.O_CREAT|os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, 'wb') as out:
                remaining = length
                while remaining:
                    block = stream.read(min(1024*1024, remaining))
                    if not block:
                        raise ValueError('Incomplete audio upload')
                    out.write(block)
                    remaining -= len(block)
                out.flush()
                os.fsync(out.fileno())
            partial.rename(final)
        except BaseException:
            partial.unlink(missing_ok=True)  # Only this incomplete, newly-created upload.
            raise
        return {'file_id': fid, 'size': length}

    def input_path(self, value):
        if not isinstance(value, dict) or set(value) != {'file_id'}:
            raise ValueError('Audio inputs must be uploaded file IDs, not filesystem paths')
        path = self.uploads/(identifier(value['file_id'])+'.wav')
        if not path.is_file():
            raise ValueError('Audio input has not been completely uploaded')
        return str(path)

    def submit(self, host, request):
        if set(request) != {'request_id', 'contract', 'arguments'}:
            raise ValueError('Expected request_id, contract and arguments')
        rid = identifier(request['request_id'])
        if request['contract'] != service_contract(host):
            raise ValueError('Remote model configuration differs')
        args = copy.deepcopy(request['arguments'])
        if not isinstance(args, dict) or 'output_dir' in args:
            raise ValueError('Remote output directory is assigned by the service')
        for field in INPUT_FIELDS & args.keys():
            if args[field] is not None:
                args[field] = self.input_path(args[field])
        with self.lock:
            if rid in self.requests:
                raise ValueError('Duplicate request ID; query the existing request')
            output = self.root/'requests'/rid/'output'
            output.mkdir(parents=True, mode=0o700)
            args['output_dir'] = str(output)
            self.requests[rid] = {'output': output, 'inputs': {v: v.rsplit('/', 1)[-1][:-4]
                                     for k, v in args.items() if k in INPUT_FIELDS and v}}
        # Never acquire the host lock while holding the store lock: completion
        # persists results while the host serializes completion and cancellation.
        return host.submit({'request_id': rid, 'settings': host.settings, 'arguments': args})

    def result(self, host, rid):
        identifier(rid)
        with self.lock:
            if rid in self.results:
                return copy.deepcopy(self.results[rid])
            # A restarted service does not pretend to resume an unknown request.
            self.requests[rid]
        try:
            job = host.result(rid)
        except KeyError:
            # Completion may have raced this read and then been evicted by a
            # later submission. Its durable result was saved before eviction.
            with self.lock:
                return copy.deepcopy(self.results[rid])
        if job['status'] == 'completed':
            with self.lock:
                return copy.deepcopy(self.results[rid])
        return job

    def cancel(self, host, rid):
        job = self.result(host, rid)
        if job['status'] == 'completed':
            return job
        return host.cancel(rid)

    def complete(self, host, rid, result):
        with self.lock:
            info = self.requests[rid]
            output = info['output']
            entries = []
            paths = {}
            for path in sorted(output.rglob('*')):
                if path.is_symlink():
                    raise ValueError('Output symlinks are not transferable')
                if not path.is_file():
                    continue
                fid = uuid.uuid4().hex
                paths[str(path)] = 'artifact://'+fid
                entries.append(dict(file_id=fid, relative_path=path.relative_to(output).as_posix(),
                                    remote_path=str(path), size=path.stat().st_size))
            def rewrite(value):
                if value in paths:
                    return paths[value]
                if value in info['inputs']:
                    return 'input://'+info['inputs'][value]
                if value.startswith(str(output)+os.sep):
                    raise ValueError('Model output is missing: '+value)
                return value
            result = transform(result, rewrite)
            result.setdefault('metadata', {}).setdefault('service', {}).update(
                protocol_version=PROTOCOL, deployment_id=service_contract(host)['deployment_id'],
                code_snapshot_id=service_contract(host)['code_snapshot_id'])
            envelope = dict(status='completed', request_id=rid, result=result, artifacts=entries)
            # Persist before ModelHost marks completion or can evict its history.
            (output.parent/'result.json').write_text(json.dumps(envelope, ensure_ascii=False, allow_nan=False))
            self.results[rid] = envelope
            return copy.deepcopy(envelope)

    def file(self, host, rid, fid):
        job = self.result(host, identifier(rid))
        for entry in job.get('artifacts', []):
            if entry['file_id'] == identifier(fid):
                path = Path(entry['remote_path'])
                if not path.is_file() or path.is_symlink() or path.stat().st_size != entry['size']:
                    raise ValueError('Model output is missing or changed')
                return path, entry['size']
        raise KeyError(fid)
