"""Scoped deletion for RC2 JSONL storage, which has no public delete API.

The configured launcher uses uncompressed V4 logs. Only a selected root and
its origin=subagent descendants in the same cwd are owned by that project.
Keep native lock inodes in place: unlinking them could permit two writers.
"""
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import shutil


def _no_symlinks(root: Path) -> None:
    if any(path.is_symlink() for path in (*root.parents, root)):
        raise ValueError('Native session path contains a symlink')
    for directory, dirs, files in os.walk(root, followlinks=False):
        if any((Path(directory) / name).is_symlink() for name in dirs + files):
            raise ValueError('Native session contains a symlink')


def _headers(root: Path, cwd: str) -> dict[str, tuple[Path, dict]]:
    rows = {}
    if not root.exists():
        return rows
    _no_symlinks(root)
    for path in root.glob('*/*/session.v4.jsonl'):
        with path.open(encoding='utf-8') as handle:
            header = json.loads(handle.readline())
        if header.get('type') != 'session' or header.get('version') != 4:
            raise ValueError(f'Unsupported native session header: {path}')
        if header.get('cwd') != cwd:
            continue
        identity = header.get('id')
        if not isinstance(identity, str) or not identity:
            raise ValueError(f'Invalid native session identity: {path}')
        if identity in rows:
            raise ValueError(f'Duplicate native session identity: {identity}')
        rows[identity] = (path.parent, header)
    if any(root.glob('*/*/*.jsonl.zst')):
        raise ValueError('Native cleanup requires the configured uncompressed V4 storage')
    return rows


def remove_native_session(settings: dict, session_id: str) -> None:
    """Remove data after acquiring every selected native writer lock.

    Callers must hold the audio session lock and release native writers first.
    A shared runtime disposes its official SessionController Fiber (RC2 retains
    AgentHandles there), then recreates only that controller. Process exit is
    also sufficient. Disposing an agent context alone does not release writers.
    Independent forks and shared attachments are deliberately outside this set.
    """
    from speech_agent.execution.session_store import SessionBusyError
    root = Path(settings['store'])
    directories = set()
    with ExitStack() as locks:
        while True:
            rows = _headers(root, settings['cwd'])
            selected = {session_id}
            while True:
                owned = {identity for identity, (_, header) in rows.items()
                         if header.get('origin') == 'subagent' and header.get('parentSession') in selected}
                if owned <= selected:
                    break
                selected |= owned
            pending = {rows[identity][0] for identity in selected if identity in rows} - directories
            if not pending:
                break
            for directory in sorted(pending):
                fd = os.open(directory / 'session.lock', os.O_CREAT | os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
                locks.callback(os.close, fd)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise SessionBusyError(f'Native session is still in use: {directory.name}') from exc
                directories.add(directory)
            # Children committed just before acquiring an ancestor's lock must
            # join the deletion set; none can be omitted from a stale scan.
        # Validate the complete selection before the first destructive write.
        for directory in directories:
            _no_symlinks(directory)
        for directory in directories:
            for path in directory.iterdir():
                if path.name == 'session.lock':
                    continue
                if path.is_dir():
                    shutil.rmtree(path)
                else:
                    path.unlink()


def session_settings(root) -> dict:
    """Every project shares native history identity but owns its audio files."""

    settings = {name: str(root / directory) for name, directory in (
        ('home', 'dsh-home'), ('store', 'dsh-sessions'), ('cwd', 'dsh-workspace'))}
    for value in settings.values():
        path = Path(value)
        if path.is_symlink():
            raise ValueError('Native session directory is a symlink')
        path.mkdir(parents=True, exist_ok=True)
    return settings
