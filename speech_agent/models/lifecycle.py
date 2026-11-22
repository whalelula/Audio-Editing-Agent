"""Model startup, explicit commands, and invocation-owned service cleanup."""
from __future__ import annotations
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import time
from urllib.parse import urlsplit
import uuid

from speech_agent.models.clients import EngineError
from speech_agent.models.remote import service_url, state_dir, http_call
from speech_agent.models.host import model_settings
from speech_agent.models.registry import (
    model_names, get_model, enabled_engines, on_demand_engines, preloaded_engines,
)


def private_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with os.fdopen(os.open(temporary, os.O_WRONLY|os.O_CREAT|os.O_EXCL, 0o600), 'w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
    os.replace(temporary, path)


def process_stamp(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return fields[19] if fields[0] != 'Z' else None
    except (OSError, IndexError):
        return None


def alive(record):
    stamp = process_stamp(record.get('pid',0))
    return stamp is not None and stamp == record.get('process_stamp')


@contextmanager
def service_lock(directory, engine, *, deadline=None):
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    with os.fdopen(os.open(directory/f'{engine}.lock', os.O_CREAT|os.O_RDWR, 0o600), 'a') as stream:
        while True:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if deadline is not None and time.monotonic() >= deadline:
                    raise EngineError(f'{engine} startup lock timed out')
                time.sleep(.02)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def read_record(directory, engine):
    path = directory/f'{engine}.json'
    return json.loads(path.read_text()) if path.exists() else None


def service_status(config, engine):
    record = read_record(state_dir(config), engine)
    if not record or not alive(record):
        return {'engine':engine, 'phase':'stopped', 'loaded':False}
    try:
        status = http_call(record['url'],record['token'],'GET','/health')
        status.update(url=record['url'], pid=record['pid'], log=record['daemon_log'])
        try:
            from speech_agent.configuration.loader import resolve_required_paths
            resolve_required_paths(config, [engine])
            status['configuration_matches'] = (record['url'] == service_url(config,engine)
                                              and status['settings'] == model_settings(config,engine))
        except (ValueError, OSError) as exc:
            from speech_agent.models.errors import redact_secrets
            status['configuration_matches'] = False
            status['configuration_error'] = redact_secrets(str(exc), config)
        return status
    except EngineError:
        return {'engine':engine,'phase':'unreachable','loaded':False,'pid':record['pid'],
                'log':record['daemon_log']}


def prepare_start(config, engine):
    from speech_agent.installation.runtime import verify_runtime
    from speech_agent.configuration.loader import load_credentials
    verify_runtime({**config,'model_services':{**config.get('model_services',{}),'enabled':[engine]}})
    if get_model(engine).prompt_enhancement and not load_credentials({'deepseek':config.get('deepseek',{})}).get('deepseek'):
        raise EngineError(f'{engine} service requires the configured DeepSeek PE credential')


def _same_instance(left, right):
    return all(left.get(key) == right.get(key) for key in
               ('instance_id', 'pid', 'process_stamp', 'url'))


def _matching_health(config, engine, record, *, timeout=2):
    if not alive(record):
        raise EngineError(f'{engine} service exited during startup')
    status = http_call(record['url'], record['token'], 'GET', '/health', timeout=timeout)
    if (status.get('instance_id') != record['instance_id'] or
            status.get('pid') != record['pid'] or
            status.get('process_stamp') != record['process_stamp'] or
            status.get('engine') != engine):
        raise EngineError(f'{engine} service identity differs from its registry record')
    if record['url'] != service_url(config, engine) or status['settings'] != model_settings(config, engine):
        raise EngineError(f'{engine} service is running with different settings; stop it explicitly')
    if config.get('_queue_on_demand') and record.get('cuda_visible_devices') != os.environ.get('CUDA_VISIBLE_DEVICES'):
        raise EngineError(f'{engine} service uses a different CUDA_VISIBLE_DEVICES allocation')
    return dict(status, url=record['url'], log=record['daemon_log'], configuration_matches=True)


def _stop_owned(config, engine, expected):
    directory = state_dir(config)
    with service_lock(directory, engine, deadline=time.monotonic()+45):
        current = read_record(directory, engine)
        if not current or not _same_instance(current, expected) or not alive(current):
            return
        status = http_call(current['url'], current['token'], 'GET', '/health', timeout=2)
        if (status.get('instance_id') != current['instance_id'] or
                status.get('pid') != current['pid'] or
                status.get('process_stamp') != current['process_stamp'] or
                status.get('engine') != engine):
            return  # Never signal a replaced daemon.
        http_call(current['url'], current['token'], 'POST', '/shutdown')
    deadline = time.monotonic() + 45
    while alive(current) and time.monotonic() < deadline:
        time.sleep(.1)
    if alive(current):
        raise EngineError(f'{engine} owned service did not stop; see {current["daemon_log"]}')


def _startup_timeout(engine, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise EngineError(f'{engine} model preload timed out')
    return min(2, remaining)


def _prepare_service(config, engine, deadline, output, *, lease_fds=(), cancelled=None):
    from speech_agent.configuration.loader import resolve_required_paths
    resolve_required_paths(config, [engine])
    directory = state_dir(config)
    owned = None
    request_id = None
    process = None
    with service_lock(directory, engine, deadline=deadline):
        _startup_timeout(engine, deadline)
        record = read_record(directory, engine)
        if record and alive(record):
            # An alive unreachable service is foreign until proven otherwise.
            _matching_health(config, engine, record, timeout=_startup_timeout(engine, deadline))
        else:
            url = service_url(config,engine)
            # Fail before allocating weights if another application owns this port.
            with socket.socket() as probe:
                probe.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
                probe.bind(('127.0.0.1',urlsplit(url).port))
            prepare_start(config,engine)
            _startup_timeout(engine, deadline)
            instance = uuid.uuid4().hex
            run_dir = directory/f'{engine}-{instance}'
            run_dir.mkdir(mode=0o700)
            from speech_agent.configuration.loader import safe_config
            config_path = run_dir/'config.json'
            private_json(config_path,safe_config(config))
            record = dict(engine=engine, url=url, token=secrets.token_urlsafe(32),
                          instance_id=instance, config_path=str(config_path),
                          cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                          worker_log=str(run_dir/'worker.log'),daemon_log=str(run_dir/'service.log'))
            if lease_fds:
                record['lease_pipe'] = lease_fds[1]
            launch_record = run_dir/'launch.json'
            private_json(launch_record,record)
            from speech_agent.configuration.loader import V1
            from speech_agent.python_environment import isolated_python_environment
            env=isolated_python_environment(V1)
            env['PYTHONUNBUFFERED']='1'
            with os.fdopen(os.open(record['daemon_log'],os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),'ab') as log:
                process=subprocess.Popen([sys.executable,'-B','-m','speech_agent.models.bootstrap',
                                          '--record',str(launch_record)],cwd=V1,env=env,
                                         stdin=subprocess.DEVNULL,stdout=log,stderr=log,
                                         start_new_session=True,pass_fds=lease_fds)
            record.update(pid=process.pid,process_stamp=process_stamp(process.pid))
            try:
                private_json(directory/f'{engine}.json',record)
            except BaseException:
                # This exact child was launched here but was never published.
                process.terminate()
                process.wait(timeout=45)
                raise
            owned = record
    print(f'[{engine}] waiting for model readiness', file=output, flush=True)
    try:
        while time.monotonic() < deadline:
            if cancelled is not None and cancelled.is_set():
                raise EngineError('Model request cancelled during startup')
            if process is not None and process.poll() is not None:
                raise EngineError(f'{engine} service startup failed; see {record["daemon_log"]} and {record["worker_log"]}')
            try:
                status = _matching_health(config, engine, record, timeout=_startup_timeout(engine, deadline))
            except EngineError:
                if process is None:
                    raise
                if not alive(record):
                    raise
                time.sleep(.05)
                continue
            if status['phase'] in {'failed', 'stopped'}:
                raise EngineError(f'{engine} preload failed: {status.get("error")}; see {record["worker_log"]}')
            if request_id is not None:
                job = http_call(record['url'], record['token'], 'GET', '/requests/'+request_id, timeout=_startup_timeout(engine, deadline))
                if job['status'] in {'failed', 'cancelled'}:
                    raise EngineError(f'{engine} prepare failed: {job.get("error", job["status"])}')
                if job['status'] != 'completed':
                    time.sleep(.05)
                    continue
            if status['loaded'] and status['phase'] == 'ready':
                print(f'[{engine}] ready ({"owned" if owned else "borrowed"})', file=output, flush=True)
                return dict(status, owned=owned is not None), owned
            if request_id is None and status.get('initialized') and status['phase'] != 'loading':
                request_id = uuid.uuid4().hex
                http_call(record['url'], record['token'], 'POST', '/prepare',
                          {'request_id': request_id, 'settings': model_settings(config, engine)}, timeout=_startup_timeout(engine, deadline))
            time.sleep(.05)
        raise EngineError(f'{engine} model preload timed out; see {record["worker_log"]}')
    except BaseException as exc:
        if request_id is not None:
            try:
                http_call(record['url'], record['token'], 'POST', '/requests/'+request_id+'/cancel', timeout=2)
            except EngineError as cancel_error:
                exc.add_note(f'Prepare cancellation unavailable: {cancel_error}')
        if owned:
            try:
                _stop_owned(config, engine, owned)
            except Exception as cleanup_error:
                exc.add_note(f'Owned startup cleanup failed: {cleanup_error}')
                try:
                    with service_lock(directory, engine, deadline=time.monotonic()+45):
                        current = read_record(directory, engine)
                        if (current and _same_instance(current, owned) and
                                process.poll() is None and alive(owned)):
                            # Our exact child may fail before exposing HTTP.
                            process.terminate()
                    if process.poll() is None and current and _same_instance(current, owned):
                        process.wait(timeout=45)
                except Exception as child_error:
                    exc.add_note(f'Owned child cleanup failed: {child_error}')
        raise


def _ready_service(config, engine, output, *, lease_fds=(), cancelled=None):
    deadline = time.monotonic() + float(config.get(engine, {}).get('timeout', 1800))
    with service_lock(state_dir(config), engine+'.start', deadline=deadline):
        return _prepare_service(config, engine, deadline, output,
                                lease_fds=lease_fds, cancelled=cancelled)


def start_service(config, engine):
    status, _ = _ready_service(config, engine, sys.stderr)
    status.pop('owned')
    return status


class OnDemandModelServices:
    """Own at most one deferred service so colocated models can swap safely."""
    def __init__(self, config, *, output=None):
        self.config = config
        self.output = sys.stderr if output is None else output
        self.allowed = frozenset(on_demand_engines(config))
        self._active = None
        import threading
        self._lock = threading.RLock()

    def activate(self, engine):
        if engine not in self.allowed:
            return None
        with self._lock:
            if self._active is not None and self._active[0] == engine:
                status = service_status(self.config, engine)
                if status['phase'] not in {'stopped', 'unreachable'}:
                    return status
                self._active = None
            self._stop_active()
            status, record = _ready_service(self.config, engine, self.output)
            if record is None:
                raise EngineError(
                    f'{engine} is configured on demand but its service is externally owned; '
                    f'stop it before running the shared-GPU task')
            self._active = (engine, record)
            return status

    def _stop_active(self):
        if self._active is None:
            return
        engine, record = self._active
        _stop_owned(self.config, engine, record)
        self._active = None

    def close(self):
        with self._lock:
            self._stop_active()


@contextmanager
def queued_model_service(config, engine, cancelled):
    """Reserve the chat group's shared GPU until the deferred daemon exits."""
    directory = state_dir(config)
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    with os.fdopen(os.open(directory/'on-demand-gpu.lock', os.O_CREAT|os.O_RDWR, 0o600), 'a') as lock:
        waiting = False
        while not cancelled.is_set():
            try:
                fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if not waiting:
                    print(f'[{engine}] waiting for the shared GPU', file=sys.stderr, flush=True)
                    waiting = True
                cancelled.wait(.1)
        if cancelled.is_set():
            raise EngineError('Model request cancelled while waiting for the shared GPU')
        for deferred in on_demand_engines(config):
            existing = read_record(directory, deferred)
            if existing and alive(existing):
                raise EngineError(f'{deferred} is already running outside the shared GPU queue')
        read_fd, write_fd = os.pipe()
        try:
            _, record = _ready_service(config, engine, sys.stderr,
                                       lease_fds=(lock.fileno(), read_fd), cancelled=cancelled)
            if record is None:
                raise EngineError(f'{engine} was started outside the shared GPU queue')
            try:
                if cancelled.is_set():
                    raise EngineError('Model request cancelled before inference')
                yield
            finally:
                _stop_owned(config, engine, record)
        finally:
            os.close(write_fd)
            os.close(read_fd)
        # Closing the file releases the lock only once the daemon's inherited
        # descriptor also closes. The pipe triggers shutdown on owner death.


@contextmanager
def prepared_model_services(config, *, output=None, keep_running=False):
    """Prepare non-deferred models; optionally retain them for other chats."""
    output = sys.stderr if output is None else output
    owned = []
    services = {}
    try:
        for engine in preloaded_engines(config):
            status, record = _ready_service(config, engine, output)
            services[engine] = status
            if record:
                owned.append((engine, record))
        if keep_running:
            owned.clear()
        yield services
    finally:
        original = sys.exc_info()[1]
        failures = []
        for engine, record in reversed(owned):
            try:
                _stop_owned(config, engine, record)
            except Exception as exc:
                failures.append(exc)
        if failures:
            if original is not None:
                for exc in failures:
                    original.add_note(f'Owned cleanup failed: {exc}')
            else:
                raise EngineError('; '.join(str(exc) for exc in failures))


def stop_service(config,engine):
    directory=state_dir(config)
    with service_lock(directory,engine):
        record=read_record(directory,engine)
        if not record or not alive(record):
            return {'engine':engine,'phase':'stopped','loaded':False}
        http_call(record['url'],record['token'],'POST','/shutdown')
        deadline=time.monotonic()+45
        while alive(record) and time.monotonic()<deadline:
            time.sleep(.1)
        if alive(record):
            raise EngineError(f'{engine} service did not stop; see {record["daemon_log"]}')
        return {'engine':engine,'phase':'stopped','loaded':False}


def models_command(config,action,engine=None):
    selected=enabled_engines(config) if engine is None else model_names() if engine=='all' else (engine,)
    if action == 'start':
        from speech_agent.configuration.loader import resolve_required_paths
        resolve_required_paths(config, selected)
    operation={'start':start_service,'status':service_status,'stop':stop_service}[action]
    services={name:operation(config,name) for name in selected}
    ok=all(s['phase'] in {'ready','unloaded','stopped'} for s in services.values())
    return {'ok':ok,'services':services}
