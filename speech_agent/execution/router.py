"""Identity-bound tool admission and cancellation, independent of HTTP."""
from contextlib import contextmanager
from functools import cached_property
import threading
import time
from speech_agent.models.errors import redact_secrets
from speech_agent.execution.catalogue import described_tools, loop_tools

class ToolRouter:
    """Only the bound turn may admit tools; draining protects later audio state."""

    def __init__(self, config):
        self.config = config
        self.current = None
        self.identity = None
        self.condition = threading.Condition()
        self._inflight = 0
        self.routes = {}
        self.accepting = False
        self.workers = {}

    def for_session(self, root_id):
        """Give each project its own admission and drain state on the shared endpoint."""
        route = ToolRouter(self.config)
        self.routes[root_id] = route
        return route

    @property
    def inflight(self):
        return self._inflight + sum(route.inflight for route in self.routes.values())

    @cached_property
    def tool_catalog(self):
        return {tool['name']: tool for tool in described_tools(self.config)}

    def attach(self, service, *, root_id, generation):
        with self.condition:
            if self.inflight or self.current:
                raise RuntimeError('Previous turn has not stopped')
            self.current = service
            self.identity = (root_id, generation)
            self.accepting = True

    def _route(self, root_id):
        route = self.routes.get(root_id)
        if route is None:
            raise ValueError('Stale or missing audio binding')
        return route

    @contextmanager
    def _admit(self, root_id, generation, agent_id):
        with self.condition:
            if not self.accepting or self.current is None:
                raise ValueError('No active editing turn')
            if (root_id, generation) != self.identity or not agent_id:
                raise ValueError('Stale or missing audio binding')
            service = self.current
            self._inflight += 1
        try:
            yield service
        finally:
            with self.condition:
                self._inflight -= 1
                self.condition.notify_all()

    def call(self, name, arguments, *, root_id=None, generation=None, agent_id=None, call_id=None):
        identity = dict(root_id=root_id, generation=generation, agent_id=agent_id, call_id=call_id)
        if self.routes:
            return self._route(root_id).call(name, arguments, **identity)
        if call_id is not None:
            return self.worker('tool', name=name, arguments=arguments, **identity)
        with self._admit(root_id, generation, agent_id) as service:
            if agent_id != root_id:
                raise ValueError('Worker tools require an active call binding')
            if name not in loop_tools(self.config, 'router'):
                raise ValueError(f'Tool is unavailable in the router: {name}')
            return service.call(name, arguments)

    def worker(self, operation, *, root_id, generation, agent_id, call_id, **arguments):
        from speech_agent.execution.worker import WorkerCall

        identity = dict(root_id=root_id, generation=generation, agent_id=agent_id, call_id=call_id)
        if self.routes:
            return self._route(root_id).worker(operation, **identity, **arguments)
        with self._admit(root_id, generation, agent_id) as parent:
            if not call_id or agent_id == root_id:
                raise ValueError('Independent worker session and call ID required')
            with self.condition:
                if operation == 'open':
                    if 'delegate_audio_edit' not in loop_tools(self.config, 'router'):
                        raise ValueError('Tool is unavailable in the router: delegate_audio_edit')
                    if not self.accepting:
                        raise ValueError('No active editing turn')
                    if agent_id in self.workers or any(cid == call_id for cid, _ in self.workers.values()):
                        raise ValueError('Worker session or call ID already used')
                    worker = WorkerCall(parent, **identity, **arguments)
                    self.workers[agent_id] = (call_id, worker)
                    return {'input_ids': arguments['input_ids'],
                            'attachment_sample_ids': worker.executor.project.attachment_sample_ids}
                bound = self.workers.get(agent_id)
                if bound is None or bound[0] != call_id:
                    raise ValueError('Worker is not bound to this call')
                worker = bound[1]
            with worker.executor.project.lock:
                if worker.result is not None:
                    if operation == 'close' and arguments == worker.close_request:
                        return worker.result
                    raise ValueError('Worker call already closed')
                return getattr(worker, operation)(**arguments)

    def safe_error(self, exc):
        return redact_secrets(f'{type(exc).__name__}: {exc}', self.config)[-4000:]

    def cancel(self):
        if self.routes:
            return [error for route in list(self.routes.values()) for error in route.cancel()]
        with self.condition:
            self.accepting = False
            service = self.current
            workers = [worker for _, worker in self.workers.values() if worker.result is None]
        errors = service.cancel() if service is not None else []
        return errors + [error for worker in workers for error in worker.executor.cancel()]

    def detach(self, timeout=40):
        if self.routes:
            for route in list(self.routes.values()):
                route.detach(timeout)
            return
        with self.condition:
            self.accepting = False
            deadline = None if timeout is None else time.monotonic() + timeout
            while self.inflight:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    raise RuntimeError('Audio request is still stopping; session cannot be reused')
                self.condition.wait(remaining)
            errors = [error for _, worker in self.workers.values() if worker.result is None
                      for error in worker.executor.close()]
            self.workers.clear()
            self.current = None
            self.identity = None
            if errors:
                raise RuntimeError("; ".join(errors))
