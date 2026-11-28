"""Coordinate audio sessions, native history and their shared live connection."""
from __future__ import annotations

from contextlib import ExitStack
import json
from pathlib import Path
import threading

from speech_agent.configuration.loader import safe_config
from speech_agent.audio import Project
from speech_agent.audio.storage import write_json
from speech_agent.execution.tools import ToolExecutor
from speech_agent.execution import TurnContext
from speech_agent.execution.turns import recover_interrupted_turn
from speech_agent.execution.runner import TurnRunner
from speech_agent.execution.router import ToolRouter
from speech_agent.installation.runtime import preflight, environment_record
from speech_agent.execution.session_store import _now
from speech_agent.dsh.native_storage import session_settings, remove_native_session
import re
from speech_agent.dsh.task_context import task_facts


_TERMINAL_STATUSES = {
    'completed', 'incomplete', 'uncertain', 'agent_error', 'cancelled',
}

class SessionCoordinator:
    """One backend/process/profile, with application locks for every resident root."""

    def __init__(self, store, config, *, conversation_factory=None, service_factory=ToolExecutor, backend_factory=None):
        self.backend_factory = backend_factory
        self.store, self.config = store, config
        self.conversation_factory, self.service_factory = conversation_factory, service_factory
        self.proxy = ToolRouter(config)
        self.conversation = None
        self.active = None
        self.sessions = {}
        self.locks = {}
        self.generation = 0
        self._connection = None
        self._operation = threading.RLock()
        self._closing = False

    def create(self, audio=None, reference_audio=None, render_limits=None):
        session_id = self.store.allocate()
        path = self.store.path(session_id)
        try:
            Project.create(path / 'project', audio, render_limits, reference_audio=reference_audio)
            now = _now()
            self.store.publish(session_id, dict(version=2, id=session_id, dsh_session_id=session_id,
                created_at=now, updated_at=now, summary='', last_status='new'))
        except BaseException:
            self.store.remove(session_id)
            raise
        return session_id

    def native_settings(self):
        self.store._check_root()
        return session_settings(self.store.root)

    def fork(self, session_id: str, *, conversation) -> str:
        with self.store.acquire(session_id):
            return self._fork_locked(session_id, conversation=conversation)

    def _fork_locked(self, session_id: str, *, conversation, retain=None, generation=None) -> str:
        """Copy audio and publish an official persisted fork while the caller owns the lock."""
        source_metadata = self.store.metadata(session_id)
        if not source_metadata.get('last_turn_id'):
            raise ValueError('Cannot fork a session without a completed turn')
        if source_metadata.get('last_status') not in _TERMINAL_STATUSES:
            raise ValueError('Cannot fork a running or unfinished session')
        self.store._assert_no_symlinks(session_id)
        source = self.store.path(session_id)
        if TurnContext.index(source / 'project').get('active_turn'):
            raise ValueError('Cannot fork an unfinished audio turn; resume it first')
        child_id = self.store.allocate()
        child = self.store.path(child_id)
        native_id = None
        child_lock = ExitStack()
        try:
            child_lock.enter_context(self.store._acquire_lock(child_id, published=False))
            self.store.copy_project(session_id, child_id)
            parent_native = source_metadata['dsh_session_id']
            result = (conversation.fork() if generation is None else
                      conversation.fork(root_id=parent_native, generation=generation))
            candidate = result.get('session_id')
            if (result.get('parent_session_id') != parent_native or candidate == parent_native
                    or not isinstance(candidate, str)
                    or not re.fullmatch(r'session-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}', candidate)):
                raise ValueError('Invalid native fork identity')
            native_id = candidate
            now = _now()
            child_metadata = {**source_metadata, 'id': child_id, 'dsh_session_id': native_id,
                              'created_at': now, 'updated_at': now, 'parent_session_id': session_id}
            self.store.publish(child_id, child_metadata)
            if retain is not None:
                retain(child_id, child_lock.pop_all())
        except BaseException:
            # Only a private child created by this operation may be removed.
            # Native locks must be released before deleting its persisted log.
            try:
                if native_id is not None:
                    conversation.release_controller()
                    remove_native_session(self.native_settings(), native_id)
            finally:
                self.store.remove(child_id)
            raise
        finally:
            child_lock.close()
        return child_id

    def __enter__(self):
        return self

    def _retain(self, session_id):
        if session_id in self.sessions:
            return self.sessions[session_id]
        lock = ExitStack()
        try:
            lock.enter_context(self.store.acquire(session_id))
            session = ActiveSession(self, session_id)
        except BaseException:
            lock.close()
            raise
        self.locks[session_id] = lock
        self.sessions[session_id] = session
        return session

    def _adopt(self, session_id, lock):
        try:
            session = ActiveSession(self, session_id)
        except BaseException:
            lock.close()
            raise
        self.locks[session_id] = lock
        self.sessions[session_id] = session

    def activate(self, session_id):
        self.store.metadata(session_id)
        with self._operation:
            if self._closing:
                raise RuntimeError('Harness is closed')
            session = self._retain(session_id)
            if session._operation.acquire(blocking=False):
                try:
                    session.recover()
                finally:
                    session._operation.release()
            self.active = session
            return session

    def connect(self, session):
        from speech_agent.dsh.conversation import Conversation
        self._discard_dead_connection()
        if self.conversation is None:
            if self.backend_factory is None:
                raise ValueError('A backend_factory is required for DSH conversation execution')
            with ExitStack() as connection:
                url, token = connection.enter_context(self.backend_factory(self.proxy))
                config = {**self.config, '_dsh_session': self.native_settings()}
                factory = self.conversation_factory or Conversation
                conversation = factory(config=config, workspace=self.store.root,
                    session_id=session.root_id, backend_url=url, token=token)
                connection.callback(conversation.close)
                answer = conversation.start()
                if answer is not None and answer['session_id'] != session.root_id:
                    raise ValueError('Controller bound an unexpected native session')
                self._connection = connection.pop_all()
                self.conversation = conversation
                self.generation = 1
                session.generation = self.generation
        self._bind(session)

    def _discard_dead_connection(self):
        if self.conversation is None or self.conversation.is_alive:
            return False
        self.proxy.cancel()
        self.proxy.detach(timeout=None)
        self.disconnect()
        return True

    def _bind(self, session):
        from speech_agent.dsh.conversation import ConversationError
        session.proxy.detach(timeout=None)
        self.generation += 1
        try:
            self.conversation.bind(session.root_id, self.generation)
        except ConversationError:
            # A refused session is not a dead process. Only observed process
            # exit permits discarding its connection; never retry a sent task.
            self._discard_dead_connection()
            raise
        session.generation = self.generation

    def quiesce(self, session=None):
        from speech_agent.dsh.conversation import ConversationError
        # Revoke HTTP admission before requesting native cancellation. A cancelled
        # fetch does not imply that the Python worker has stopped mutating audio.
        proxy = self.proxy if session is None else session.proxy
        errors = proxy.cancel()
        if self.conversation is not None:
            for resident in list(self.sessions.values()) if session is None else [session]:
                if not resident.generation:
                    continue
                try:
                    self.conversation.cancel(root_id=resident.root_id, generation=resident.generation)
                except ConversationError:
                    if not self._discard_dead_connection():
                        raise
                    break
        proxy.detach(timeout=None)
        return errors

    def release_controller(self):
        self.quiesce()
        if self.conversation is not None:
            self.conversation.release_controller()

    def delete(self, session_id):
        self.store.metadata(session_id)
        with self._operation:
            if any(session._operation.locked() for session in self.sessions.values()):
                raise RuntimeError('Cannot delete while an editing turn is running; cancel it first')
            self.release_controller()
            with ExitStack() as temporary:
                if session_id not in self.locks:
                    temporary.enter_context(self.store.acquire(session_id))
                self.store._assert_no_symlinks(session_id)
                remove_native_session(self.native_settings(), self.store.metadata(session_id)['dsh_session_id'])
                self.store.remove(session_id)
            removed = self.sessions.pop(session_id, None)
            if removed is not None:
                self.proxy.routes.pop(removed.root_id)
            lock = self.locks.pop(session_id, None)
            if lock is not None:
                lock.close()
            if self.active is not None and self.active.id == session_id:
                self.active = None
            # Other roots remain retained and resume lazily on their next turn.

    def disconnect(self):
        if self._connection is not None:
            self._connection.close()
            self._connection = None
        self.conversation = None
        for session in self.sessions.values():
            session.generation = 0

    def close(self):
        from speech_agent.dsh.conversation import ConversationError
        if self._closing:
            return
        self._closing = True
        try:
            try:
                self.quiesce()
            except ConversationError:
                # Process exit below is the final native cancellation boundary.
                # Python workers still drain before any application lock closes.
                pass
            finally:
                self.proxy.detach(timeout=None)
                for session in self.sessions.values():
                    with session._operation:
                        session.recover()
                with self._operation:
                    self.disconnect()
        finally:
            for lock in self.locks.values():
                lock.close()
            self.locks.clear()
            self.sessions.clear()
            self.active = None

    def __exit__(self, *_exc):
        self.close()


class ActiveSession:
    """Audio/project identity and turn state; all live infrastructure is shared."""

    def __init__(self, runtime, session_id):
        self.runtime = runtime
        self.store, self.id, self.config = runtime.store, session_id, runtime.config
        self.root_id = self.store.metadata(self.id)['dsh_session_id']
        self.generation = 0
        self.project = Project(self.store.path(self.id) / 'project')
        self.project.ffmpeg_path = self.config.get('dsp', {}).get('ffmpeg_path')
        self._proxy = runtime.proxy.for_session(self.root_id)
        self._operation = threading.Lock()
        self.runner = TurnRunner(self.project, self.config, router=self.proxy, service_factory=runtime.service_factory)
        recover_interrupted_turn(self.project)
        self._sync_metadata()

    @property
    def proxy(self):
        return self._proxy

    @property
    def conversation(self):
        return self.runtime.conversation

    def _sync_metadata(self):
        path = TurnContext.index(self.project.root).get('last_turn_report')
        if path and Path(path).is_file():
            report = json.loads(Path(path).read_text())
            self.store.update(self.id, last_status=report['status'], last_turn_id=report['turn_id'])

    def _connect(self):
        with self.runtime._operation:
            if self.runtime.sessions.get(self.id) is not self or self.runtime._closing:
                raise RuntimeError('Session is no longer an audio binding')
            self.runtime.connect(self)

    def _record_runtime(self):
        if '_installation' not in self.config:
            return
        session = self.store.path(self.id)
        config_path = session / 'runtime-config.json'
        environment_path = session / 'environment.json'
        if not config_path.is_file():
            write_json(config_path, safe_config(self.config))
        if not environment_path.is_file():
            write_json(environment_path, environment_record(self.config))

    def execute(self, instruction, on_event=None):
        if not self._operation.acquire(blocking=False):
            raise RuntimeError('Session already has an active turn')
        try:
            return self._execute(instruction, on_event)
        finally:
            self._operation.release()

    def _execute(self, instruction, on_event=None):
        if self.runtime.sessions.get(self.id) is not self or self.runtime._closing:
            raise RuntimeError('Session is no longer an audio binding')
        if self.runner.unsafe:
            raise RuntimeError('An audio request is still stopping; reopen this session after it stops')
        preflight(self.config)
        self._record_runtime()
        self._connect()
        metadata = self.store.metadata(self.id)
        native_lost = False
        def begin(context):
            self.store.update(self.id, last_status='running', summary=metadata.get('summary') or instruction[:120])
        def execute(context):
            return self.conversation.run(task_facts(self.project, context, previous_turn=metadata.get('last_status')),
                                         on_event=on_event, root_id=self.root_id, generation=self.generation)
        def cancel():
            nonlocal native_lost
            try:
                self.conversation.cancel(root_id=self.root_id, generation=self.generation)
            except Exception:
                native_lost = True
                self.conversation.close()
                raise
        report = self.runner.run(instruction, execute, root_id=self.root_id, generation=self.generation,
                                 on_begin=begin, cancel_agent=cancel)
        self._sync_metadata()
        if native_lost:
            self.runtime.disconnect()
        return report

    def fork(self):
        if not self._operation.acquire(blocking=False):
            raise RuntimeError('Cannot fork while an editing turn is running')
        try:
            with self.runtime._operation:
                if any(session is not self and session._operation.locked()
                       for session in self.runtime.sessions.values()):
                    raise RuntimeError('Cannot fork while another editing turn is running')
                if self.runner.unsafe or TurnContext.index(self.project.root).get('active_turn'):
                    raise RuntimeError('Cannot fork while an editing turn is running')
                metadata = self.store.metadata(self.id)
                if not metadata.get('last_turn_id'):
                    raise ValueError('尚无已结束的对话，请先完成一轮编辑')
                self._connect()
                return self.runtime._fork_locked(self.id, conversation=self.conversation,
                                                retain=self.runtime._adopt, generation=self.generation)
        finally:
            self._operation.release()

    def recover(self):
        self.runner.recover()
        self._sync_metadata()
