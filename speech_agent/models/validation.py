"""Real inference checks in fresh, invocation-owned services and evidence directories."""
from __future__ import annotations

import copy
from datetime import datetime, timezone
from pathlib import Path
import re
import socket
import sys
import time

from speech_agent.audio.storage import write_json
from speech_agent.installation.runtime import environment_record
from .clients import EngineManager
from .errors import redact_secrets
from .lifecycle import prepared_model_services, service_status
from .registry import enabled_engines, get_model, implementation, model_names


def check_audio(path, *, sample_rate, channels, frames=None):
    import numpy as np
    import soundfile as sf
    info = sf.info(path)
    data, rate = sf.read(path, dtype='float32', always_2d=True)
    if not data.size or not np.isfinite(data).all():
        raise ValueError(f'Validation output must be nonempty and finite: {path}')
    if rate != sample_rate or data.shape[1] != channels:
        raise ValueError(f'Unexpected sample rate/channels in {path}: {rate}/{data.shape[1]}')
    if info.subtype != 'FLOAT':
        raise ValueError(f'Validation output must use FLOAT WAV: {path}')
    if frames is not None and len(data) != frames:
        raise ValueError(f'Unexpected frame count in {path}: {len(data)} != {frames}')
    return {'path': str(path), 'sample_rate': rate, 'channels': data.shape[1],
            'frames': len(data), 'duration': len(data)/rate, 'subtype': info.subtype,
            'peak': float(np.abs(data).max())}


def _source_fixture(audio, output):
    import numpy as np
    import soundfile as sf
    with sf.SoundFile(audio) as source:
        rate = source.samplerate
        data = source.read(rate*4, dtype='float32', always_2d=True)
    if not data.size or data.shape[1] not in (1, 2) or not np.isfinite(data).all():
        raise ValueError('Validation audio must contain finite mono/stereo samples')
    path = output/'source.wav'
    sf.write(path, data, rate, subtype='FLOAT')
    return path


def _private_config(config, name, directory, device):
    private = copy.deepcopy(config)
    private['model_services'] = {'enabled': [name], 'state_dir': str(directory/'services')}
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    private.setdefault(name, {})['service_url'] = f'http://127.0.0.1:{port}'
    if device is not None:
        for field in get_model(name).installation.devices:
            private[name][field] = device
    return private


def _same_loaded_service(first, second):
    return second.get('loaded') and all(first.get(key) == second.get(key) for key in
                                       ('instance_id', 'pid', 'worker_pid', 'load_count'))


def validate_models(config, *, engine=None, audio=None, output_dir=None, device=None, output=None):
    """Run registered cases sequentially; retain diagnostics and stop only owned services."""
    output = sys.stderr if output is None else output
    selected = enabled_engines(config) if engine is None else model_names() if engine == 'all' else (engine,)
    specs = [get_model(name) for name in selected]
    for spec in specs:
        if spec.validation is None:
            raise ValueError(f'{spec.name} has no registered validation case')
        if spec.validation.requires_audio and audio is None:
            raise ValueError(f'{spec.name} validation requires --audio')
    if output_dir is None:
        raise ValueError('models validate requires --output-dir for preserved diagnostics')
    if device is not None and not re.fullmatch(r'cuda:\d+', device):
        raise ValueError('--device must be a visible CUDA device such as cuda:5')
    target = Path(output_dir).expanduser().resolve()
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise ValueError('--output-dir must be new or empty; previous diagnostics are preserved')
    target.mkdir(parents=True, exist_ok=True)
    source = _source_fixture(Path(audio).expanduser().resolve(), target) if audio is not None else None
    before = source.read_bytes() if source else None
    selected_config = {**config, 'model_services': {**config.get('model_services', {}), 'enabled': list(selected)}}
    report = {'ok': True, 'created_at': datetime.now(timezone.utc).isoformat(),
              'input': str(source) if source else None,
              'scope': 'Real inference, live PE/transcription where required, private service lifecycle',
              'environment': environment_record(selected_config), 'results': {}}
    write_json(target/'report.json', report)
    for spec in specs:
        directory = target/spec.name
        directory.mkdir()
        private = _private_config(config, spec.name, directory, device)
        started = time.monotonic()
        item = {'status': 'failed', 'lifecycle': {}, 'device': {field: private[spec.name].get(field)
                    for field in spec.installation.devices}, 'service_url': private[spec.name]['service_url']}
        print(f'[{spec.name}] validation started; evidence: {directory}', file=output, flush=True)
        try:
            with prepared_model_services(private, output=output) as services:
                owner = services[spec.name]
                item['lifecycle']['owner'] = owner
                if not owner['owned'] or not owner['loaded']:
                    raise ValueError('Validation requires a fresh owned and loaded service')
                with prepared_model_services(private, output=output) as borrowers:
                    borrower = borrowers[spec.name]
                    item['lifecycle']['borrower'] = borrower
                    if borrower['owned'] or not _same_loaded_service(owner, borrower):
                        raise ValueError('Validation borrower did not reuse the loaded service')
                    with EngineManager(private) as client:
                        inference_start = time.monotonic()
                        item.update(implementation(spec.validation.run)(client, private, source, directory))
                        item['inference_seconds'] = time.monotonic() - inference_start
                after_borrow = service_status(private, spec.name)
                item['lifecycle']['after_borrow'] = after_borrow
                item['lifecycle']['borrower_preserved'] = bool(_same_loaded_service(owner, after_borrow))
                if not item['lifecycle']['borrower_preserved']:
                    raise ValueError('Borrower exit changed the owned service or reloaded its model')
                if source is not None and source.read_bytes() != before:
                    raise ValueError('Validation changed the immutable source fixture')
            item['status'] = 'passed'
        except Exception as exc:
            details = '\n'.join([f'{type(exc).__name__}: {exc}', *getattr(exc, '__notes__', ())])
            item['error'] = redact_secrets(details, private)
        finally:
            try:
                after_owner = service_status(private, spec.name)
                item['lifecycle']['after_owner'] = after_owner
                item['lifecycle']['owner_stopped'] = after_owner['phase'] == 'stopped'
                if not item['lifecycle']['owner_stopped']:
                    item['status'] = 'failed'
                    item['error'] = item.get('error', '') + '\nOwned validation service did not stop'
            except Exception as exc:
                item['status'] = 'failed'
                item['error'] = item.get('error', '') + '\n' + redact_secrets(str(exc), private)
            item['seconds'] = time.monotonic() - started
            report['results'][spec.name] = item
            report['ok'] = all(entry['status'] == 'passed' for entry in report['results'].values())
            write_json(directory/'result.json', item)
            write_json(target/'report.json', report)
            print(f'[{spec.name}] validation {item["status"]}; owned service stopped: '
                  f'{item["lifecycle"].get("owner_stopped", False)}', file=output, flush=True)
    return report
