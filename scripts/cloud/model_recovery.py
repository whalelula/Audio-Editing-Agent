"""Maintain unloaded remote model services while the owning batch is running."""
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import sys
import threading
import time
import uuid

import httpx

from speech_agent.configuration.loader import load_settings
from speech_agent.models.artifact_client import check_remote, remote_connection
from speech_agent.models.artifacts import PROTOCOL, remote_mode
from speech_agent.models.clients import EngineError
from speech_agent.models.lifecycle import private_json, process_stamp
from speech_agent.models.registry import enabled_engines


class Journal:
    """Preserve a prepare receipt across lost acknowledgements and batch restarts."""

    def __init__(self, directory):
        self.path = directory / 'state.json'
        self.records = json.loads(self.path.read_text()) if self.path.exists() else {}

    def record(self, key, event, *, problem=None, **values):
        old = self.records.setdefault(key, {})
        changes = dict(event=event, problem=problem, **values)
        if all(k in old and old[k] == v for k, v in changes.items()):
            return
        old.update(changes, at=datetime.now(timezone.utc).isoformat())
        private_json(self.path, self.records)
        line = json.dumps(dict(target=key, **old))
        with self.path.with_name('supervisor.jsonl').open('a') as log:
            print(line, file=log)
        if event.startswith('alert_'):
            print(line, file=sys.stderr, flush=True)


def observe(key, health, client, journal, policy):
    now = time.time()
    state = journal.records.get(key, {})
    rid = state.get('request_id')
    attempts = state.get('attempts', 0)
    if rid:
        reply = client.get('/requests/' + rid)
        if reply.status_code != 404:
            reply.raise_for_status()
            status = reply.json()['status']
            if status in ('queued', 'running'):
                overdue = now - state['submitted'] >= policy['overdue_seconds']
                journal.record(key, 'alert_prepare_overdue' if overdue else 'preparing')
                return
            if status == 'completed':
                journal.record(key, 'prepare_completed', request_id=None, attempts=0, retry_after=0)
            elif status in ('failed', 'cancelled'):
                event = 'alert_retry_limit' if attempts >= policy['max_attempts'] else 'prepare_failed'
                journal.record(key, event, request_id=None, retry_after=now + policy['cooldown_seconds'])
            else:
                raise ValueError('Unknown prepare result status')
            return
        # No recorded job. If submission was interrupted, replay only its original ID.
    if health['loaded']:
        journal.record(key, 'loaded', request_id=None, attempts=0, retry_after=0)
        return
    if (not health['initialized'] or health['phase'] not in ('unloaded', 'ready')
            or health['busy'] or health['queued']):
        journal.record(key, 'waiting_for_host')
        return
    if attempts >= policy['max_attempts']:
        journal.record(key, 'alert_retry_limit')
        return
    if now < state.get('retry_after', 0):
        return
    rid = rid or uuid.uuid4().hex
    journal.record(key, 'submitting_prepare', request_id=rid, attempts=attempts + 1,
                   submitted=now, retry_after=now + policy['cooldown_seconds'])
    reply = client.post('/prepare', json={'request_id': rid, 'settings': health['settings']})
    reply.raise_for_status()
    if reply.json() != {'request_id': rid, 'status': 'queued'}:
        raise ValueError('Unexpected prepare acknowledgement')
    journal.record(key, 'prepare_accepted')


def poll(profile, deployment_id, journal, policy):
    try:
        config = load_settings(profile, required_engines=())
        manifest_path = Path(config['model_services']['connection_file'])
        manifest = json.loads(manifest_path.read_text())
        if (not remote_mode(config) or manifest['protocol_version'] != PROTOCOL
                or manifest['deployment_id'] != deployment_id):
            raise ValueError('Wrong remote deployment')
        services = manifest['services']
        engines = set(policy['engines']).intersection(enabled_engines(config))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        journal.record('_connections', 'alert_connections', problem=type(exc).__name__)
        return
    journal.record('_connections', 'watching', manifest=str(manifest_path), deployment_id=deployment_id)
    for name in sorted(engines):
        try:
            primary = services[name]
            ids = [service['instance_id'] for service in [primary, *primary.get('replicas', [])]]
            if not all(isinstance(instance, str) and instance for instance in ids):
                raise ValueError('Invalid instance identity')
        except (KeyError, ValueError, TypeError, AttributeError) as exc:
            journal.record(name, 'alert_connections', problem=type(exc).__name__)
            continue
        journal.record(name, 'watching', instances=ids)
        for instance in ids:
            key = name + '/' + instance
            try:
                service, token = remote_connection(config, name, instance_id=instance)
                if service['contract']['deployment_id'] != deployment_id:
                    raise ValueError('Service belongs to another deployment')
                health = check_remote(config, name, selected=(service, token))
                with httpx.Client(base_url=service['url'], headers={'Authorization': 'Bearer ' + token},
                                  trust_env=False, timeout=policy['http_timeout_seconds']) as client:
                    observe(key, health, client, journal, policy)
            except (EngineError, httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
                problem = type(exc.__cause__ or exc).__name__
                if isinstance(exc, httpx.HTTPStatusError):
                    problem += ' HTTP ' + str(exc.response.status_code)
                journal.record(key, 'alert_service', problem=problem)


@contextmanager
def supervise(*, profile, deployment_id, state_dir):
    """Own one monitor in the batch process, including during its first admission check."""
    policy = json.loads(Path(__file__).with_suffix('.json').read_text())
    state_dir = Path(state_dir)
    state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (state_dir / 'supervisor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        journal = Journal(state_dir)
        pid = os.getpid()
        journal.record('_batch', 'started', pid=pid, start_ticks=process_stamp(pid),
                       profile=str(Path(profile).resolve()), deployment_id=deployment_id)
        finished = threading.Event()

        def monitor():
            while not finished.is_set():
                poll(profile, deployment_id, journal, policy)
                finished.wait(policy['poll_seconds'])

        thread = threading.Thread(target=monitor, name='model-recovery', daemon=True)
        thread.start()
        try:
            yield
        finally:
            finished.set()
            thread.join()
            journal.record('_batch', 'exited')
