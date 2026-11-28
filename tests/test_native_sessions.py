"""Native storage boundaries and audio-project lifecycle, without a model API."""
import speech_agent.interfaces.http as http
import speech_agent.execution.sessions as execution_sessions
from speech_agent.execution.router import ToolRouter
from speech_agent.execution.sessions import SessionCoordinator
from harness_helpers import active_session, IdleConversation
import fcntl
import json
import os
import uuid
from contextlib import contextmanager
from pathlib import Path

import pytest

from speech_agent.execution.session_store import SessionStore, SessionBusyError


def native_log(store, session_id, *, parent=None, origin=None, cwd=None):
    # The upstream layout is <root>/<project-key>/<session-id>/session.v4.jsonl.
    # Its project grouping is deliberately opaque to the cleanup adapter.
    directory = store.root / 'dsh-sessions' / '--fixture--' / session_id
    directory.mkdir(parents=True, exist_ok=True)
    header = dict(type='session', version=4, id=session_id, createdAt=1,
                  cwd=str(cwd or store.root / 'dsh-workspace'),
                  isSeeded=parent is not None, delegationDepth=1 if origin else 0)
    if parent:
        header['parentSession'] = parent
    if origin:
        header['origin'] = origin
    (directory / 'session.v4.jsonl').write_text(json.dumps(header) + '\n')
    (directory / 'session.lock').touch()
    return directory


class NativeFork:
    """Local stand-in for the external official controller's persisted result."""
    def __init__(self, store, parent):
        self.store, self.parent = store, parent
        self.child = 'session-' + str(uuid.uuid4())
        self.closed = False

    def fork(self, **identity):
        native_log(self.store, self.child, parent=self.parent)
        return {'session_id': self.child, 'parent_session_id': self.parent}

    def release_controller(self):
        self.closed = True

    def close(self):
        self.closed = True


def test_fork_uses_persisted_native_id_and_never_exports_event_seeds(tmp_path):
    store = SessionStore(tmp_path / 'sessions')
    parent = SessionCoordinator(store, {}, backend_factory=http.backend).create()
    store.update(parent, last_status='completed', last_turn_id='turn-1')
    native = NativeFork(store, parent)
    child = SessionCoordinator(store, {}, backend_factory=http.backend).fork(parent, conversation=native)
    assert child != native.child
    assert store.metadata(child)['dsh_session_id'] == native.child
    assert store.metadata(child)['parent_session_id'] == parent
    assert not list(store.path(child).glob('*seed*.json'))
    assert native_log_path(store, native.child).is_file()


def native_log_path(store, session_id):
    return store.root / 'dsh-sessions' / '--fixture--' / session_id / 'session.v4.jsonl'


def test_failed_native_delete_releases_new_application_lock(tmp_path, monkeypatch):
    import speech_agent.execution.sessions as coordinator_module
    store = SessionStore(tmp_path / 'sessions')
    coordinator = SessionCoordinator(store, {})
    parent = coordinator.create()
    def refuse(*args):
        raise RuntimeError('Native session is still locked')
    monkeypatch.setattr(coordinator_module, 'remove_native_session', refuse)
    with pytest.raises(RuntimeError, match='still locked'):
        coordinator.delete(parent)
    assert store.metadata(parent)['id'] == parent
    with store.acquire(parent):
        pass


def test_failed_audio_copy_does_not_create_native_child(tmp_path, monkeypatch):
    import speech_agent.execution.session_store as sessions
    store = SessionStore(tmp_path / 'sessions')
    parent = SessionCoordinator(store, {}, backend_factory=http.backend).create()
    store.update(parent, last_status='completed', last_turn_id='turn-1')
    native = NativeFork(store, parent)
    def fail(*args, **kwargs):
        raise OSError('disk full')
    monkeypatch.setattr(sessions.shutil, 'copytree', fail)
    with pytest.raises(OSError, match='disk full'):
        SessionCoordinator(store, {}, backend_factory=http.backend).fork(parent, conversation=native)
    assert not native_log_path(store, native.child).exists()
    assert [row['id'] for row in store.list()] == [parent]


def test_failed_registry_publication_cleans_only_private_native_child(tmp_path, monkeypatch):
    import speech_agent.execution.session_store as sessions
    store = SessionStore(tmp_path / 'sessions')
    parent = SessionCoordinator(store, {}, backend_factory=http.backend).create()
    native_log(store, parent)
    store.update(parent, last_status='completed', last_turn_id='turn-1')
    native = NativeFork(store, parent)
    write = sessions.write_json
    def fail(path, value):
        if path.name == 'session.json' and value['id'] != parent:
            raise OSError('registry failed')
        return write(path, value)
    monkeypatch.setattr(sessions, 'write_json', fail)
    with pytest.raises(OSError, match='registry failed'):
        SessionCoordinator(store, {}, backend_factory=http.backend).fork(parent, conversation=native)
    assert native.closed
    assert not native_log_path(store, native.child).exists()
    assert native_log_path(store, parent).exists()
    assert [row['id'] for row in store.list()] == [parent]


def test_delete_removes_owned_workers_but_preserves_forks_attachments_and_other_cwd(tmp_path):
    store = SessionStore(tmp_path / 'sessions')
    parent = SessionCoordinator(store, {}, backend_factory=http.backend).create()
    root_log = native_log(store, parent)
    worker = native_log(store, 'worker-a', parent=parent, origin='subagent')
    nested = native_log(store, 'worker-b', parent='worker-a', origin='subagent')
    independent = native_log(store, 'fork-independent', parent=parent)
    unrelated = native_log(store, 'other-worker', parent=parent, origin='subagent', cwd=tmp_path / 'other')
    attachments = store.root / 'dsh-home' / 'attachments'
    attachments.mkdir(parents=True)
    (attachments / 'asset').write_text('shared')
    lock_inode = (root_log / 'session.lock').stat().st_ino
    SessionCoordinator(store, {}, backend_factory=http.backend).delete(parent)
    assert not store.path(parent).exists()
    for directory in (root_log, worker, nested):
        assert not (directory / 'session.v4.jsonl').exists()
        assert (directory / 'session.lock').is_file()
    assert (root_log / 'session.lock').stat().st_ino == lock_inode
    assert (independent / 'session.v4.jsonl').exists()
    assert (unrelated / 'session.v4.jsonl').exists()
    assert (attachments / 'asset').read_text() == 'shared'


def test_delete_refuses_live_native_worker_before_removing_any_data(tmp_path):
    store = SessionStore(tmp_path / 'sessions')
    parent = SessionCoordinator(store, {}, backend_factory=http.backend).create()
    root_log = native_log(store, parent)
    worker = native_log(store, 'worker-a', parent=parent, origin='subagent')
    with (worker / 'session.lock').open('r+') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(SessionBusyError):
            SessionCoordinator(store, {}, backend_factory=http.backend).delete(parent)
    assert store.path(parent).exists()
    assert (root_log / 'session.v4.jsonl').exists()
    assert (worker / 'session.v4.jsonl').exists()


def test_dotdot_root_deletes_canonical_native_history_and_keeps_independent_fork(tmp_path):
    (tmp_path / 'alias').mkdir()
    store = SessionStore(tmp_path / 'alias' / '..' / 'sessions')
    parent = SessionCoordinator(store, {}, backend_factory=http.backend).create()
    canonical_cwd = tmp_path / 'sessions' / 'dsh-workspace'
    root_log = native_log(store, parent, cwd=canonical_cwd)
    worker = native_log(store, 'worker-a', parent=parent, origin='subagent', cwd=canonical_cwd)
    independent = native_log(store, 'fork-independent', parent=parent, cwd=canonical_cwd)

    SessionCoordinator(store, {}, backend_factory=http.backend).delete(parent)
    assert not (tmp_path / 'sessions' / parent).exists()
    assert not (root_log / 'session.v4.jsonl').exists()
    assert not (worker / 'session.v4.jsonl').exists()
    assert (independent / 'session.v4.jsonl').exists()


def test_connections_share_native_store_but_bind_distinct_project_and_native_id(tmp_path, monkeypatch):
    import speech_agent.interfaces.chat as chat
    import speech_agent.interfaces.cli as cli
    store = SessionStore(tmp_path / 'sessions')
    parent = SessionCoordinator(store, {}, backend_factory=http.backend).create()
    store.update(parent, last_status='completed', last_turn_id='turn-1')
    native = NativeFork(store, parent)
    child = SessionCoordinator(store, {}, backend_factory=http.backend).fork(parent, conversation=native)
    opened = []
    @contextmanager
    def backend(proxy):
        yield 'http://local.invalid', 'private-token'
    class Connection(IdleConversation):
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            opened.append(self)
            self.closed = False
        def start(self):
            assert all(item.closed for item in opened[:-1])
            return {'session_id': self.kwargs['session_id']}
        def close(self):
            self.closed = True
    monkeypatch.setattr(http, 'backend', backend)
    for session in (parent, child):
        with active_session(store, session, {}, conversation_factory=Connection) as active:
            active._connect()
    assert opened[0].kwargs['workspace'] == opened[1].kwargs['workspace'] == store.root
    shared = opened[0].kwargs['config']['_dsh_session']
    assert shared == opened[1].kwargs['config']['_dsh_session']
    assert shared == {'home': str(store.root / 'dsh-home'), 'store': str(store.root / 'dsh-sessions'),
                      'cwd': str(store.root / 'dsh-workspace')}
    assert opened[1].kwargs['session_id'] == native.child
    assert 'seed' not in opened[1].kwargs


def test_delete_includes_worker_created_before_parent_lock_is_acquired(tmp_path, monkeypatch):
    import speech_agent.dsh.native_storage as native_storage
    store = SessionStore(tmp_path / 'sessions')
    parent = SessionCoordinator(store, {}, backend_factory=http.backend).create()
    root_log = native_log(store, parent)
    lock = native_storage.fcntl.flock
    created = []
    def fork_just_before_lock(fd, operation):
        # A worker may have been committed after header discovery but before
        # deletion obtains the writer's lock; its log must not be orphaned.
        if not created and Path(os.readlink(f'/proc/self/fd/{fd}')).parent == root_log:
            created.append(native_log(store, 'late-worker', parent=parent, origin='subagent'))
        return lock(fd, operation)
    monkeypatch.setattr(native_storage.fcntl, 'flock', fork_just_before_lock)
    SessionCoordinator(store, {}, backend_factory=http.backend).delete(parent)
    assert created
    assert not (created[0] / 'session.v4.jsonl').exists()


def test_native_identity_cannot_be_reassigned_to_another_projects_history(tmp_path):
    store = SessionStore(tmp_path / 'sessions')
    first, second = SessionCoordinator(store, {}, backend_factory=http.backend).create(), SessionCoordinator(store, {}, backend_factory=http.backend).create()
    with pytest.raises(ValueError, match='identity'):
        store.update(first, dsh_session_id=second)
    assert store.metadata(first)['dsh_session_id'] == first


def test_active_fork_keeps_parent_bound_until_explicit_switch(tmp_path, monkeypatch):
    import speech_agent.interfaces.chat as chat
    import speech_agent.interfaces.cli as cli
    store = SessionStore(tmp_path / 'sessions')
    parent = SessionCoordinator(store, {}, backend_factory=http.backend).create()
    store.update(parent, last_status='completed', last_turn_id='turn-1')
    opened = []
    @contextmanager
    def backend(proxy):
        yield 'http://local.invalid', 'private-token'
    class Connection(NativeFork, IdleConversation):
        def __init__(self, **kwargs):
            super().__init__(store, kwargs['session_id'])
            opened.append(self)
        def start(self):
            return {'session_id': self.parent}
    monkeypatch.setattr(http, 'backend', backend)
    with active_session(store, parent, {}, conversation_factory=Connection) as active:
        child = active.fork()
        assert active.id == parent
        assert len(opened) == 1
        assert not opened[0].closed
        assert active.proxy.current is None
        assert store.metadata(child)['dsh_session_id'] == opened[0].child
    assert opened[0].closed
    with store.acquire(child):
        pass


def test_fork_refuses_unrecovered_audio_turn_even_if_metadata_is_stale(tmp_path):
    from speech_agent.audio import Project
    from speech_agent.execution.turns import TurnTransaction
    store = SessionStore(tmp_path / 'sessions')
    parent = SessionCoordinator(store, {}, backend_factory=http.backend).create()
    store.update(parent, last_status='completed', last_turn_id='turn-old')
    project = Project(store.path(parent) / 'project')
    TurnTransaction(project, 'unfinished task').begin()
    native = NativeFork(store, parent)
    with pytest.raises(ValueError, match='unfinished'):
        SessionCoordinator(store, {}, backend_factory=http.backend).fork(parent, conversation=native)
    assert not native_log_path(store, native.child).exists()


def test_real_controller_audio_fork_and_parent_delete_leave_child_resumable(tmp_path, monkeypatch):
    """Exercise actual published RC2 IDs, storage layout, flush and kernel locks."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from messages_fixture import response_bytes
    import speech_agent.interfaces.chat as chat
    from speech_agent.configuration.loader import load_config
    from speech_agent.execution.tools import ToolExecutor
    from test_service import Engines, Perception

    requests = []
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
            response = (('workflow_finish', {'summary': 'Analysis complete'})
                        if len(requests) % 2 else 'Complete.')
            body = response_bytes(response, len(requests))
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def log_message(self, *_args):
            pass
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv('DSH_NATIVE_FIXTURE_KEY', 'fixture-only')
    monkeypatch.setattr(execution_sessions, 'preflight', lambda config: None)
    config = load_config()
    config['model_services'] = {'enabled': []}
    config['dsh'].update(base_url=f'http://127.0.0.1:{server.server_port}',
                         api_key_env='DSH_NATIVE_FIXTURE_KEY', timeout_seconds=30)
    (tmp_path / 'alias').mkdir()
    store = SessionStore(tmp_path / 'alias' / '..' / 'sessions')
    parent = SessionCoordinator(store, {}, backend_factory=http.backend).create()
    factory = lambda project, settings, *, context: ToolExecutor(project, settings, engines=Engines(), perception=Perception(), context=context)
    try:
        with active_session(store, parent, config, service_factory=factory) as active:
            assert active.execute('Parent task: inspect the empty audio project')['status'] == 'completed'
            child = active.fork()
            native_child = store.metadata(child)['dsh_session_id']
            assert len(requests) == 2  # Fork does not wake the persisted child.
        with active_session(store, child, config, service_factory=factory) as active:
            assert active.execute('Child task: inspect without editing')['status'] == 'completed'
        assert 'Parent task' in json.dumps(requests[2])
        assert 'Child task' in json.dumps(requests[2])
        canonical_cwd = str(tmp_path / 'sessions' / 'dsh-workspace')
        headers = [json.loads(path.read_text().splitlines()[0])
                   for path in (store.root / 'dsh-sessions').glob('*/*/session.v4.jsonl')]
        assert {header['cwd'] for header in headers} == {canonical_cwd}
        worker = native_log(store, 'worker-a', parent=parent, origin='subagent', cwd=canonical_cwd)
        SessionCoordinator(store, {}, backend_factory=http.backend).delete(parent)
        logs = list((store.root / 'dsh-sessions').glob('*/*/session.v4.jsonl'))
        ids = {json.loads(path.read_text().splitlines()[0])['id'] for path in logs}
        assert parent not in ids
        assert native_child in ids
        assert not (worker / 'session.v4.jsonl').exists()
        with active_session(store, child, config) as active:
            active._connect()
            assert active.conversation.status()['status'] == 'idle'
        assert len(requests) == 4
        assert not list(store.root.glob('session-*/*seed*.json'))
    finally:
        server.shutdown()
        server.server_close()


def test_fork_holds_child_application_lock_before_publishing_metadata(tmp_path, monkeypatch):
    import speech_agent.execution.session_store as sessions
    store = SessionStore(tmp_path / 'sessions')
    parent = SessionCoordinator(store, {}, backend_factory=http.backend).create()
    store.update(parent, last_status='completed', last_turn_id='turn-1')
    native = NativeFork(store, parent)
    write = sessions.write_json
    checked = []
    def publish(path, value):
        write(path, value)
        if path.name == 'session.json' and value['id'] != parent:
            with pytest.raises(SessionBusyError):
                with store.acquire(value['id']):
                    pass
            checked.append(value['id'])
    monkeypatch.setattr(sessions, 'write_json', publish)
    child = SessionCoordinator(store, {}, backend_factory=http.backend).fork(parent, conversation=native)
    assert checked == [child]
    with store.acquire(child):
        pass
