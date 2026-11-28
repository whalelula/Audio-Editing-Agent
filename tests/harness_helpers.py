"""Test adapters for the public shared runtime lifecycle."""
import speech_agent.interfaces.http as http
from contextlib import contextmanager
from speech_agent.execution.sessions import SessionCoordinator


@contextmanager
def active_session(store, session_id, config, **options):
    options.setdefault('backend_factory', http.backend)
    with SessionCoordinator(store, config, **options) as runtime:
        yield runtime.activate(session_id)


class IdleConversation:
    """A stopped external DSH transport for Python-only transaction tests."""
    is_alive = True

    def bind(self, root_id, generation):
        self.session_id, self.generation = root_id, generation
        return {'session_id': root_id, 'generation': generation}

    def cancel(self, **identity):
        return {'status': 'idle'}


class UnboundToolEndpoint:
    """Transport fixture for tests unrelated to session admission; production uses ToolRouter."""
    def __init__(self, tools):
        self.tools = tools

    @property
    def tool_catalog(self):
        return self.tools.tool_catalog

    def call(self, name, arguments, *, root_id=None, generation=None, agent_id=None):
        return self.tools.call(name, arguments)

    def cancel(self):
        return self.tools.cancel()

    def safe_error(self, exc):
        return self.tools.safe_error(exc)
