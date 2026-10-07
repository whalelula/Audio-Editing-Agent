"""One model service: serial jobs and a separately killable model process."""
from __future__ import annotations

import copy
import json
import queue
import threading
import time
import uuid
from pathlib import Path

from speech_agent.models.errors import redact_secrets
from speech_agent.models.registry import get_model


def model_settings(config, engine):
    """Compare effective model settings directly; no weight hashing or credentials."""
    settings = {k: v for k, v in config[engine].items()
                if k not in {'service_url', 'timeout'}}
    if get_model(engine).prompt_enhancement:
        ds = config.get('deepseek', {})
        settings['pe'] = {k: ds.get(k, default) for k, default in (
            ('base_url', 'https://api.deepseek.com'), ('model', 'deepseek-chat'), ('timeout', 120))}
    if config[engine].get('pe_config'):
        settings['pe_rules'] = json.loads(Path(config[engine]['pe_config']).read_text())
    return settings


class ModelHost:
    def __init__(self, engine, config, worker):
        self.engine, self.config, self.worker = engine, config, worker
        self.settings = model_settings(config, engine)
        self.instance_id = uuid.uuid4().hex
        self.jobs = {}
        self._lock = threading.RLock()
        self._queue = queue.Queue()
        self._stop = threading.Event()
        self._thread = None
        self._active = None
        self.load_count = 0
        self.load_seconds = 0.
        self.phase = 'loading'
        self.error = None
        self.initialized = False

    def _load(self, cancellation):
        process = self.worker.process
        if process is not None and process.poll() is None:
            return
        self.phase = 'loading'
        started = time.monotonic()
        try:
            self.worker.request({'op': 'load', 'config': self.config[self.engine]}, cancellation=cancellation)
            with self._lock:
                if cancellation.is_set():
                    raise RuntimeError('Model loading cancelled')
                self.load_count += 1
                self.load_seconds = time.monotonic() - started
                self.phase, self.error = 'ready', None
                print(json.dumps({'event':'loaded','engine':self.engine,'instance_id':self.instance_id,
                                  'worker_pid':self.worker.process.pid,'load_count':self.load_count,
                                  'seconds':self.load_seconds}),flush=True)
        except Exception:
            with self._lock:
                self.worker.close()
                self.phase = 'unloaded'
            raise

    def start(self):
        try:
            self._load(self._stop)
        except Exception as exc:
            self.error = redact_secrets(str(exc), self.config)
            self.phase = 'failed'
            self.worker.close()
            raise
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.initialized = True
        self._thread.start()

    def status(self):
        with self._lock:
            process = self.worker.process
            loaded = process is not None and process.poll() is None and self.phase == 'ready'
            return dict(engine=self.engine, instance_id=self.instance_id, phase=self.phase,
                        initialized=self.initialized,
                        loaded=loaded, worker_pid=process.pid if loaded else None,
                        busy=self._active is not None, active_request=self._active,
                        queued=sum(j['status'] == 'queued' for j in self.jobs.values()),
                        load_count=self.load_count, last_load_seconds=self.load_seconds,
                        settings=self.settings, error=self.error)

    def prepare(self, request):
        if set(request) != {'request_id', 'settings'}:
            raise ValueError('Expected request_id and settings')
        return self._submit(request, None)

    def submit(self, request):
        if set(request) != {'request_id', 'settings', 'arguments'}:
            raise ValueError('Expected request_id, settings and arguments')
        args = request['arguments']
        allowed = {'op','source_path','output_dir','seed'} | get_model(self.engine).arguments
        if not isinstance(args, dict) or set(args) - allowed:
            raise ValueError('Invalid inference arguments')
        if args.get('op') != get_model(self.engine).operation:
            raise ValueError('Unsupported operation')
        return self._submit(request, args)

    def _submit(self, request, args):
        rid = request['request_id']
        if not isinstance(rid, str) or len(rid) != 32 or any(c not in '0123456789abcdef' for c in rid):
            raise ValueError('Invalid request ID')
        if request['settings'] != self.settings:
            raise ValueError('Model configuration differs; restart the model service')
        with self._lock:
            if self._stop.is_set() or self.phase == 'failed':
                raise ValueError('Model service is stopping or failed')
            if rid in self.jobs:
                raise ValueError('Duplicate request ID; inference is never retried automatically')
            # Bound history without dropping active jobs or retaining audio in RAM.
            if len(self.jobs) >= 256:
                for key, job in list(self.jobs.items()):
                    if job['status'] in {'completed','failed','cancelled'}:
                        del self.jobs[key]
                        break
                else:
                    raise ValueError('Model request queue is full')
            self.jobs[rid] = dict(status='queued', arguments=copy.deepcopy(args),
                                  cancel=threading.Event(), submitted=time.monotonic())
            self._queue.put(rid)
            return {'request_id': rid, 'status': 'queued'}

    def result(self, rid):
        with self._lock:
            job = self.jobs[rid]
            return copy.deepcopy({k: v for k, v in job.items()
                                  if k in {'status','result','error'}})

    def cancel(self, rid):
        with self._lock:
            job = self.jobs[rid]
            if job['status'] in {'queued','running'}:
                job['cancel'].set()
                job['status'] = 'cancelled'
                if self._active == rid:
                    # Hold admission until this exact worker has exited. A later
                    # job can never be killed by cancellation of an earlier one.
                    self.worker.cancel()
                    self.phase = 'unloaded'
            return self.result(rid)

    def _run(self):
        while not self._stop.is_set():
            rid = self._queue.get()
            if rid is None:
                return
            with self._lock:
                job = self.jobs.get(rid)
                if job is None or job['cancel'].is_set():
                    continue
                self._active = rid
                job['status'] = 'running'
            started = time.monotonic()
            print(json.dumps({'event':'request_started','engine':self.engine,'request_id':rid}),flush=True)
            try:
                self._load(job['cancel'])
                if job['arguments'] is None:
                    result = {'loaded': True}
                else:
                    args = dict(job['arguments'], config=self.config[self.engine])
                    if get_model(self.engine).prompt_enhancement:
                        args['deepseek'] = self.config.get('deepseek', {})
                    result = self.worker.request(args, cancellation=job['cancel'])
                with self._lock:
                    if not job['cancel'].is_set():
                        if job['arguments'] is not None:
                            result.setdefault('metadata', {})['service'] = dict(
                                engine=self.engine, instance_id=self.instance_id, request_id=rid,
                                worker_pid=self.worker.process.pid, load_count=self.load_count,
                                seconds=time.monotonic()-started,
                                queue_seconds=started-job['submitted'], settings=self.settings)
                        job.update(status='completed', result=result)
            except Exception as exc:
                with self._lock:
                    if not job['cancel'].is_set():
                        job.update(status='failed', error=redact_secrets(str(exc), self.config))
            finally:
                with self._lock:
                    self._active = None
                    print(json.dumps({'event':'request_finished','engine':self.engine,'request_id':rid,
                                      'status':job['status'],'seconds':time.monotonic()-started}),flush=True)

    def close(self):
        self._stop.set()
        with self._lock:
            for job in self.jobs.values():
                if job['status'] in {'queued','running'}:
                    job['cancel'].set()
                    job['status'] = 'cancelled'
            self.worker.close()
            self.phase = 'stopped'
        self._queue.put(None)
        if self._thread:
            self._thread.join(timeout=35)
