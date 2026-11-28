"""One model service with isolated, separately killable process slots."""
from __future__ import annotations

import copy
import json
import queue
import threading
import time
import uuid
from pathlib import Path

from speech_agent.models.clients import EngineOutputError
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
    def __init__(self, engine, config, worker, *, replicas=()):
        self.engine, self.config, self.worker = engine, config, worker
        self.settings = model_settings(config, engine)
        self.instance_id = uuid.uuid4().hex
        self.jobs = {}
        self._lock = threading.RLock()
        self._queue = queue.Queue()
        self._stop = threading.Event()
        self._threads = []
        self.slots = [dict(worker=w, config=c, phase='unloaded', active=None,
                           cleanup_lock=threading.Lock(),
                           load_count=0, load_seconds=0., error=None)
                      for w, c in [(worker, config), *replicas]]
        for slot in self.slots:
            slot['placement'] = (dict(cuda_visible_devices=(slot['worker'].env or {}).get('CUDA_VISIBLE_DEVICES'),
                                      device=slot['config'][engine].get('device'),
                                      judge_device=slot['config'][engine].get('judge_device'))
                                 if engine == 'sam' else {})
        self.load_count = 0
        self.load_seconds = 0.
        self.error = None
        self.initialized = False
        self.result_sink = None

    @property
    def phase(self):
        if self._stop.is_set():
            return 'stopped'
        if self.error:
            return 'failed'
        phases = {slot['phase'] for slot in self.slots}
        if 'ready' in phases:
            return 'ready'
        return 'loading' if 'loading' in phases else 'unloaded'

    def _load(self, slot, cancellation):
        worker = slot['worker']
        process = worker.process
        if process is not None and process.poll() is None and slot['phase'] == 'ready':
            return
        slot['phase'] = 'loading'
        started = time.monotonic()
        try:
            worker.request({'op': 'load', 'config': slot['config'][self.engine]}, cancellation=cancellation)
            with self._lock:
                if cancellation.is_set():
                    raise RuntimeError('Model loading cancelled')
                slot['load_count'] += 1
                self.load_count += 1
                slot['load_seconds'] = self.load_seconds = time.monotonic() - started
                slot['phase'], slot['error'] = 'ready', None
                print(json.dumps({'event':'loaded','engine':self.engine,'instance_id':self.instance_id,
                                  'slot':self.slots.index(slot),'worker_pid':worker.process.pid,
                                  'load_count':slot['load_count'],'seconds':slot['load_seconds'],**slot['placement']}),flush=True)
        except Exception:
            worker.close()
            slot['phase'] = 'unloaded'
            raise

    def start(self):
        try:
            # Preload one replica; remaining isolated slots load on first demand.
            self._load(self.slots[0], self._stop)
        except Exception as exc:
            self.error = redact_secrets(str(exc), self.config)
            self.worker.close()
            raise
        with self._lock:
            if self._stop.is_set():
                return
            self.initialized = True
            for index, slot in enumerate(self.slots):
                thread = threading.Thread(target=self._run, args=(index, slot), daemon=True)
                self._threads.append(thread)
                thread.start()

    def status(self):
        with self._lock:
            slots = []
            for index, slot in enumerate(self.slots):
                process = slot['worker'].process
                loaded = process is not None and process.poll() is None and slot['phase'] == 'ready'
                slots.append(dict(slot=index, phase=slot['phase'], loaded=loaded,
                                  worker_pid=process.pid if loaded else None,
                                  active_request=slot['active'], load_count=slot['load_count'],
                                  last_load_seconds=slot['load_seconds'], error=slot['error'], **slot['placement']))
            active = [slot['active_request'] for slot in slots if slot['active_request'] is not None]
            return dict(engine=self.engine, instance_id=self.instance_id, phase=self.phase,
                        initialized=self.initialized, loaded=any(slot['loaded'] for slot in slots),
                        worker_pid=slots[0]['worker_pid'], busy=bool(active),
                        active_requests=active, active_request=active[0] if len(active)==1 else None,
                        max_concurrency=len(slots), slots=slots,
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
        target = None
        with self._lock:
            job = self.jobs[rid]
            if job['status'] in {'queued','running'}:
                job['cancel'].set()
                job['status'] = 'cancelled'
                target = next((slot for slot in self.slots if slot['active'] == rid), None)
        if target is not None:
            # Cleanup may outlast normal HTTP budgets; only this slot waits for it.
            with target['cleanup_lock']:
                with self._lock:
                    owned = target['active'] == rid
                if owned:
                    target['worker'].cancel()
                    with self._lock:
                        target['phase'] = 'unloaded'
        return self.result(rid)

    def _run(self, index, slot):
        worker = slot['worker']
        while not self._stop.is_set():
            rid = self._queue.get()
            if rid is None:
                return
            with self._lock:
                job = self.jobs.get(rid)
                if job is None or job['cancel'].is_set():
                    continue
                slot['active'] = rid
                job['status'] = 'running'
            started = time.monotonic()
            print(json.dumps({'event':'request_started','engine':self.engine,'request_id':rid,'slot':index}),flush=True)
            try:
                self._load(slot, job['cancel'])
                if job['arguments'] is None:
                    result = {'loaded': True}
                else:
                    args = dict(job['arguments'], config=slot['config'][self.engine])
                    if get_model(self.engine).prompt_enhancement:
                        args['deepseek'] = self.config.get('deepseek', {})
                    if self.engine == 'sam':
                        print(json.dumps({'event':'inference_started','engine':self.engine,'request_id':rid,
                                          'slot':index,'worker_pid':worker.process.pid,'monotonic':time.monotonic(),
                                          **slot['placement']}),flush=True)
                    result = worker.request(args, cancellation=job['cancel'])
                    if self.engine == 'sam':
                        print(json.dumps({'event':'inference_finished','engine':self.engine,'request_id':rid,
                                          'slot':index,'worker_pid':worker.process.pid,'monotonic':time.monotonic(),
                                          **slot['placement']}),flush=True)
                with self._lock:
                    if not job['cancel'].is_set():
                        if job['arguments'] is not None:
                            result.setdefault('metadata', {})['service'] = dict(
                                engine=self.engine, instance_id=self.instance_id, request_id=rid,
                                worker_pid=worker.process.pid, slot=index, load_count=slot['load_count'],
                                seconds=time.monotonic()-started,
                                queue_seconds=started-job['submitted'], settings=self.settings, **slot['placement'])
                            if self.result_sink is not None:
                                self.result_sink(rid, result)
                        job.update(status='completed', result=result)
            except EngineOutputError as exc:
                with self._lock:
                    if not job['cancel'].is_set():
                        job.update(status='failed', error=redact_secrets(str(exc), self.config))
            except Exception as exc:
                # Retire failed runtimes: upstream may retain condition caches or
                # a background CUDA thread after an error. Never reuse that process.
                worker.close()
                with self._lock:
                    slot['phase'] = 'unloaded'
                    slot['error'] = redact_secrets(str(exc), self.config)
                    if not job['cancel'].is_set():
                        job.update(status='failed', error=slot['error'])
            finally:
                # Do not hand a cancelled slot to a replacement during its cleanup.
                with slot['cleanup_lock']:
                    with self._lock:
                        slot['active'] = None
                        print(json.dumps({'event':'request_finished','engine':self.engine,'request_id':rid,
                                          'slot':index,'status':job['status'],'seconds':time.monotonic()-started}),flush=True)

    def close(self):
        self._stop.set()
        with self._lock:
            for job in self.jobs.values():
                if job['status'] in {'queued','running'}:
                    job['cancel'].set()
                    job['status'] = 'cancelled'
            for slot in self.slots:
                slot['worker'].close()
                slot['phase'] = 'stopped'
        for _ in self._threads:
            self._queue.put(None)
        for thread in self._threads:
            thread.join(timeout=35)
