"""Persistent dsh conversation controlled through a private JSONL subprocess pipe."""
from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import re
import subprocess
import threading
import time
from typing import Callable

from speech_agent.dsh.profile import prepare_session_launch


class ConversationError(RuntimeError):
    """The dsh process or its control protocol failed."""


class Conversation:
    """Own one shared dsh process; explicitly bind resident native sessions."""

    def __init__(self, config: dict, workspace: Path, session_id: str, backend_url: str,
                 token: str):
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError('session_id is required')
        self.config = config
        self.workspace = Path(workspace).resolve()
        self.session_id = session_id
        self.generation = 1
        self.backend_url = backend_url
        self.token = token
        self._process: subprocess.Popen[str] | None = None
        self._stderr_file = None
        self._next_id = 0
        self._pending: dict[int, queue.Queue[dict]] = {}
        self._lock = threading.Lock()
        self._active: set[str] = set()
        self._started = False
        self._timeout = float(config.get('dsh', {}).get('timeout_seconds', 7200))

    @property
    def is_alive(self) -> bool:
        """Whether the owned native process still exists (independent of binding errors)."""
        return self._process is not None and self._process.poll() is None

    def _reader(self) -> None:
        assert self._process is not None and self._process.stdout is not None
        try:
            for line in self._process.stdout:
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(item, dict) or not isinstance(item.get('id'), int):
                    continue
                with self._lock:
                    inbox = self._pending.get(item['id'])
                if inbox is not None:
                    inbox.put(item)
        finally:
            with self._lock:
                waiting = list(self._pending.values())
            for inbox in waiting:
                inbox.put({'kind': 'dead'})

    def _send(self, op: str, **fields) -> tuple[int, queue.Queue[dict]]:
        with self._lock:
            process = self._process
            if process is None or process.poll() is not None or process.stdin is None:
                raise ConversationError('dsh conversation process is not running')
            self._next_id += 1
            if op not in {'hello', 'shutdown', 'bind'}:
                fields = {'root_id': self.session_id, 'generation': self.generation, **fields}
            request_id = self._next_id
            inbox: queue.Queue[dict] = queue.Queue()
            self._pending[request_id] = inbox
            try:
                process.stdin.write(json.dumps({'id': request_id, 'op': op, **fields}, ensure_ascii=False) + '\n')
                process.stdin.flush()
            except (BrokenPipeError, OSError) as exc:
                self._pending.pop(request_id, None)
                raise ConversationError('dsh control pipe closed') from exc
        return request_id, inbox

    def _receive(self, request_id: int, inbox: queue.Queue[dict],
                 on_event: Callable[[dict], None] | None = None, timeout: float | None = None) -> dict:
        deadline = time.monotonic() + (self._timeout if timeout is None else timeout)
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ConversationError(f'dsh {request_id} timed out')
                try:
                    item = inbox.get(timeout=min(remaining, 1.0))
                except queue.Empty:
                    if self._process is None or self._process.poll() is not None:
                        raise ConversationError('dsh conversation process exited')
                    continue
                if item.get('kind') == 'dead':
                    raise ConversationError('dsh conversation process exited before replying')
                if item.get('kind') == 'event':
                    if on_event is not None:
                        try:
                            on_event(item['event'])
                        except Exception:
                            # A display callback cannot interrupt a native turn.
                            pass
                    continue
                if item.get('kind') != 'response':
                    continue
                if not item.get('ok'):
                    raise ConversationError(str(item.get('error', 'dsh request failed')))
                return item
        finally:
            with self._lock:
                self._pending.pop(request_id, None)

    def _request(self, op: str, on_event: Callable[[dict], None] | None = None,
                 timeout: float | None = None, **fields) -> dict:
        request_id, inbox = self._send(op, **fields)
        return self._receive(request_id, inbox, on_event, timeout)

    def start(self) -> dict:
        """Create or resume the exact native session id."""
        if self._started:
            raise ConversationError('conversation already started')
        prepared = prepare_session_launch(self.workspace, self.backend_url, self.token, self.config)
        self.profile_path = Path(prepared['profile_path'])
        log_dir = Path(prepared['env']['DSH_HOME']) / 'control-logs'
        log_dir.mkdir(parents=True, exist_ok=True)
        safe_id = re.sub(r'[^A-Za-z0-9_.-]', '_', self.session_id)[:80]
        self.log_path = log_path = log_dir / f'{safe_id}.stderr.log'
        fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        self._stderr_file = os.fdopen(fd, 'w')
        self._process = subprocess.Popen(prepared['command'], cwd=prepared['cwd'], env=prepared['env'],
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._stderr_file,
                                         text=True, bufsize=1, start_new_session=True)
        threading.Thread(target=self._reader, daemon=True).start()
        try:
            self._request('hello')
            answer = self._request('bind', root_id=self.session_id, generation=self.generation)
            self.session_id = answer['session_id']
            self._started = True
            return answer
        except BaseException:
            self.close()
            raise

    def bind(self, root_id: str, generation: int) -> dict:
        answer = self._request('bind', root_id=root_id, generation=generation)
        self.session_id, self.generation = root_id, generation
        return answer

    def release_controller(self) -> dict:
        """Release every native writer without restarting the shared process."""
        return self._request('release_controller')

    def run(self, task: str, on_event: Callable[[dict], None] | None = None, *,
            root_id: str | None = None, generation: int | None = None) -> dict:
        """Run one prompt to native idle and durable flush; allow cancel from another thread."""
        if not self._started:
            raise ConversationError('conversation has not started')
        root_id = self.session_id if root_id is None else root_id
        generation = self.generation if generation is None else generation
        with self._lock:
            if root_id in self._active:
                raise ConversationError('session already has an active turn')
            self._active.add(root_id)
        try:
            return self._request('prompt', on_event=on_event, task=task,
                                 root_id=root_id, generation=generation)
        finally:
            with self._lock:
                self._active.remove(root_id)

    def cancel(self, *, root_id: str | None = None, generation: int | None = None) -> dict:
        """Abort the current turn and wait for native idle plus durable flush."""
        if not self._started:
            raise ConversationError('conversation has not started')
        return self._request('cancel', root_id=self.session_id if root_id is None else root_id,
                             generation=self.generation if generation is None else generation)

    def status(self, *, root_id: str | None = None, generation: int | None = None) -> dict:
        if not self._started:
            return {'status': 'closed'}
        return self._request('status', root_id=self.session_id if root_id is None else root_id,
                             generation=self.generation if generation is None else generation)

    def fork(self, *, root_id: str | None = None, generation: int | None = None) -> dict:
        """Ask the official controller to persist an idle child without binding it."""
        if not self._started:
            raise ConversationError('conversation has not started')
        root_id = self.session_id if root_id is None else root_id
        with self._lock:
            if root_id in self._active:
                raise ConversationError('cannot fork an active turn')
        return self._request('fork', root_id=root_id,
                             generation=self.generation if generation is None else generation)

    def close(self) -> None:
        process = self._process
        if process is None:
            return
        try:
            if process.poll() is None:
                try:
                    self._request('shutdown', timeout=3)
                except ConversationError:
                    pass
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
        finally:
            for stream in (process.stdin, process.stdout):
                if stream is not None:
                    try:
                        stream.close()
                    except BrokenPipeError:
                        # Closing buffered stdin may flush an unsent shutdown
                        # after the child died; the connection must still reset.
                        pass
            if self._stderr_file is not None:
                self._stderr_file.close()
            self._process = None
            self._started = False

    def __enter__(self) -> 'Conversation':
        self.start()
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
