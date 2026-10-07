"""Identity-bound tool admission and cancellation, independent of HTTP."""
from functools import cached_property
import threading
import time
from speech_agent.models.errors import redact_secrets
from speech_agent.execution.catalogue import described_tools

class ToolRouter:
    """Only the bound turn may admit tools; draining protects later audio state."""

    def __init__(self, config):
        self.config = config
        self.current = None
        self.identity = None
        self.condition = threading.Condition()
        self.inflight = 0
        self.accepting = False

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

    def call(self, name, arguments, *, root_id=None, generation=None, agent_id=None):
        with self.condition:
            if not self.accepting or self.current is None:
                raise ValueError('No active editing turn')
            if (root_id, generation) != self.identity or not agent_id:
                raise ValueError('Stale or missing audio binding')
            service = self.current
            self.inflight += 1
        try:
            return service.call(name, arguments)
        finally:
            with self.condition:
                self.inflight -= 1
                self.condition.notify_all()

    def safe_error(self, exc):
        return redact_secrets(f'{type(exc).__name__}: {exc}', self.config)[-4000:]

    def cancel(self):
        with self.condition:
            self.accepting = False
            service = self.current
        return service.cancel() if service is not None else []

    def detach(self, timeout=40):
        with self.condition:
            self.accepting = False
            deadline = None if timeout is None else time.monotonic() + timeout
            while self.inflight:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    raise RuntimeError('Audio request is still stopping; session cannot be reused')
                self.condition.wait(remaining)
            self.current = None
            self.identity = None
