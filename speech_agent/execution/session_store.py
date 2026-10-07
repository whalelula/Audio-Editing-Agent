"""Workspace-local, independent audio editing sessions."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator
import fcntl
import json
import os
import re
import shutil
import uuid

from speech_agent.audio.storage import write_json


_SESSION_ID = re.compile(r'session-[0-9a-f]{32}\Z')
_FORK_EXCLUDED_NAMES = {
    '.dsh', '.env', 'logs', 'profile', 'profiles', 'profile.json',
    'credentials', 'credentials.json', 'runtime_config.json',
}


class SessionBusyError(RuntimeError):
    """The requested session already has an active owner."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id() -> str:
    return f'session-{uuid.uuid4().hex}'


def _fork_ignore(_directory: str, names: list[str]) -> set[str]:
    return {
        name for name in names
        if name.lower() in _FORK_EXCLUDED_NAMES
        or name.lower().startswith('.env.')
        or any(part in name.lower() for part in ('credential', 'secret', 'token'))
    }


def _remap_paths(value: object, source: str, child: str) -> object:
    if isinstance(value, dict):
        return {key: _remap_paths(item, source, child) for key, item in value.items()}
    if isinstance(value, list):
        return [_remap_paths(item, source, child) for item in value]
    if isinstance(value, str):
        return value.replace(source + os.sep, child + os.sep) if value != source else child
    return value


class SessionStore:
    def __init__(self, root: str | Path | None = None):
        candidate = Path(root if root is not None else Path.cwd() / '.speech-agent' / 'sessions').expanduser().absolute()
        self.root = candidate
        self._check_root()
        # Reject symlinks before resolving, including components hidden by '..'.
        # Project paths and native headers must use the same canonical root.
        self.root = candidate.resolve()

    def _check_root(self) -> None:
        if any(part.is_symlink() for part in (*reversed(self.root.parents), self.root)):
            raise ValueError('Session root contains a symlink')

    def path(self, session_id: str) -> Path:
        self._check_root()
        if not isinstance(session_id, str) or not _SESSION_ID.fullmatch(session_id):
            raise ValueError('Invalid session ID')
        path = self.root / session_id
        if path.is_symlink():
            raise ValueError('Session path is a symlink')
        return path

    def metadata(self, session_id: str) -> dict:
        path = self.path(session_id)
        if not path.is_dir():
            raise FileNotFoundError(f'Session does not exist: {session_id}')
        metadata_path = path / 'session.json'
        if metadata_path.is_symlink():
            raise ValueError('Session metadata is a symlink')
        data = json.loads(metadata_path.read_text(encoding='utf-8'))
        if data.get('id') != session_id or data.get('version') != 2:
            raise ValueError('Invalid session metadata')
        return data

    def list(self) -> list[dict]:
        self._check_root()
        if not self.root.exists():
            return []
        sessions = []
        for candidate in self.root.iterdir():
            if not _SESSION_ID.fullmatch(candidate.name) or candidate.is_symlink() or not candidate.is_dir():
                continue
            if not (candidate / 'session.json').is_file():
                continue
            sessions.append(self.metadata(candidate.name))
        return sorted(sessions, key=lambda item: (item['updated_at'], item['id']), reverse=True)

    def allocate(self):
        """Reserve a private directory; it is invisible until metadata is published."""
        self._check_root()
        self.root.mkdir(parents=True, exist_ok=True)
        while True:
            session_id = _new_id()
            path = self.path(session_id)
            try:
                path.mkdir()
                return session_id
            except FileExistsError:
                continue

    def publish(self, session_id, metadata):
        write_json(self.path(session_id) / 'session.json', metadata)

    def copy_project(self, source_id, child_id):
        source, child = self.path(source_id), self.path(child_id)
        shutil.copytree(source / 'project', child / 'project', ignore=_fork_ignore)
        (child / 'project' / 'logs').mkdir(exist_ok=True)
        for json_file in (child / 'project').rglob('*.json'):
            payload = json.loads(json_file.read_text(encoding='utf-8'))
            remapped = _remap_paths(payload, str(source), str(child))
            if remapped != payload:
                write_json(json_file, remapped)

    def remove(self, session_id):
        self._assert_no_symlinks(session_id)
        shutil.rmtree(self.path(session_id))

    def update(self, session_id: str, **fields: object) -> dict:
        if {'version', 'id', 'dsh_session_id', 'created_at', 'updated_at', 'parent_session_id'} & fields.keys():
            raise ValueError('Session identity fields cannot be updated')
        metadata = self.metadata(session_id)
        metadata.update(fields)
        metadata['updated_at'] = _now()
        write_json(self.path(session_id) / 'session.json', metadata)
        return metadata

    def _locks_dir(self) -> Path:
        self._check_root()
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / '.locks'
        if path.is_symlink():
            raise ValueError('Session lock directory is a symlink')
        path.mkdir(mode=0o700, exist_ok=True)
        return path

    @contextmanager
    def acquire(self, session_id: str) -> Iterator[None]:
        with self._acquire_lock(session_id):
            yield

    @contextmanager
    def _acquire_lock(self, session_id: str, *, published=True) -> Iterator[None]:
        # The lock remains outside the removable session directory. Its inode is
        # retained after deletion, so another process cannot lock an old inode.
        self.path(session_id)
        if published:
            self.metadata(session_id)
        lock_path = self._locks_dir() / f'{session_id}.lock'
        flags = os.O_CREAT | os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW
        fd = os.open(lock_path, flags, 0o600)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise SessionBusyError(f'Session is already in use: {session_id}') from exc
            try:
                # A deleted session must never be recreated by a stale owner.
                if published:
                    self.metadata(session_id)
                yield
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def _assert_no_symlinks(self, session_id: str) -> None:
        root = self.path(session_id)
        if not root.is_dir():
            raise FileNotFoundError(f'Session does not exist: {session_id}')
        for directory, dirs, files in os.walk(root, followlinks=False):
            for name in dirs + files:
                if (Path(directory) / name).is_symlink():
                    raise ValueError('Session contains a symlink')
            if Path(directory) == root and '.dsh' in dirs:
                # Launcher-owned profiles contain package symlinks. Fork never
                # copies this directory, and rmtree unlinks links without
                # following them. Project/audio paths remain strictly checked.
                dirs.remove('.dsh')
