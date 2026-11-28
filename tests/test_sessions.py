import speech_agent.interfaces.http as http
from speech_agent.execution.sessions import SessionCoordinator
from speech_agent.execution import TurnContext
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from speech_agent.audio import Project
from speech_agent.execution.turns import TurnTransaction
from speech_agent.execution.session_store import SessionBusyError, SessionStore
from test_native_sessions import NativeFork


@pytest.fixture
def audio(tmp_path):
    path = tmp_path / 'input.wav'
    sf.write(path, np.full(2400, .125, dtype=np.float32), 24000, subtype='FLOAT')
    return path


def test_create_uses_explicit_root_and_copies_audio(tmp_path, audio):
    store = SessionStore(tmp_path / 'sessions')
    session_id = SessionCoordinator(store, {}, backend_factory=http.backend).create(audio, render_limits={'max_duration_seconds': 10, 'max_samples': 10000})
    session = store.path(session_id)
    project = Project(session / 'project')
    assert session_id.startswith('session-')
    assert TurnContext.latest(project.root) is None
    assert project.state['render_limits']['max_samples'] == 10000
    sample = project.sample(project.original_sample_id)
    assert sample.data[0, 0] == pytest.approx(.125)
    assert sample.file_path.startswith(str(session))
    assert project.playlist.snapshot() == dict(
        clips={}, sample_rate=None, channels=None, empty_duration=0.0)
    assert store.metadata(session_id)['last_status'] == 'new'
    assert store.list() == [store.metadata(session_id)]
    audio.unlink()
    assert project.sample(project.original_sample_id).data[0, 0] == pytest.approx(.125)


def test_default_root_is_workspace_local(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = SessionStore()
    session_id = SessionCoordinator(store, {}, backend_factory=http.backend).create()
    assert store.path(session_id).parent == tmp_path / '.speech-agent' / 'sessions'
    assert Project(store.path(session_id) / 'project').state['original_sample_id'] is None


def test_root_symlink_cannot_redirect_workspace_sessions(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    outside = tmp_path / 'outside'
    outside.mkdir()
    (tmp_path / '.speech-agent').symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match='symlink'):
        SessionCoordinator(SessionStore(), {}, backend_factory=http.backend).create()
    assert list(outside.iterdir()) == []


def test_root_replaced_by_symlink_after_store_creation_is_rejected(tmp_path):
    root = tmp_path / 'sessions'
    store = SessionStore(root)
    outside = tmp_path / 'outside'
    outside.mkdir()
    root.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match='symlink'):
        SessionCoordinator(store, {}, backend_factory=http.backend).create()
    assert list(outside.iterdir()) == []


def test_root_symlink_followed_by_dotdot_is_rejected(tmp_path):
    outside = tmp_path / 'outside'
    outside.mkdir()
    link = tmp_path / 'link'
    link.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match='symlink'):
        SessionStore(link / '..' / 'sessions')
    assert not (tmp_path / 'sessions').exists()


def test_list_orders_recent_update_first_and_persists_metadata(tmp_path):
    store = SessionStore(tmp_path / 'sessions')
    first = SessionCoordinator(store, {}, backend_factory=http.backend).create()
    second = SessionCoordinator(store, {}, backend_factory=http.backend).create()
    time.sleep(.01)
    store.update(first, summary='edited', last_status='completed', last_turn_id='turn-1')
    assert [entry['id'] for entry in store.list()] == [first, second]
    assert SessionStore(store.root).metadata(first)['summary'] == 'edited'
    assert store.metadata(first)['updated_at'] > store.metadata(first)['created_at']


def test_acquire_rejects_second_process_without_waiting(tmp_path):
    store = SessionStore(tmp_path / 'sessions')
    session_id = SessionCoordinator(store, {}, backend_factory=http.backend).create()
    code = (
        'from speech_agent.execution.session_store import SessionStore, SessionBusyError\n'
        f'store = SessionStore({str(store.root)!r})\n'
        f'try:\n    with store.acquire({session_id!r}):\n        raise SystemExit(2)\n'
        'except SessionBusyError:\n    raise SystemExit(0)\n'
    )
    with store.acquire(session_id):
        result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=10)
        assert result.returncode == 0, result.stderr
    with store.acquire(session_id):
        pass


def test_fork_copies_project_turns_and_rewrites_paths_without_sharing_files(tmp_path, audio):
    store = SessionStore(tmp_path / 'sessions')
    source_id = SessionCoordinator(store, {}, backend_factory=http.backend).create(audio)
    source = store.path(source_id)
    source_project = Project(source / 'project')
    source_project.add_clip(source_project.original_sample_id)
    sample = source_project.sample(source_project.original_sample_id)
    turn = TurnTransaction(source_project, 'Inspect the audio').begin()
    turn.context.record_render({'path': str(source / 'project' / 'renders' / 'out.wav')})
    turn.finish({'status': 'completed', 'project_path': str(source / 'project')})
    (source / 'project' / 'logs' / 'old.log').write_text('private log')
    (source / 'project' / 'work' / 'runtime_credentials.json').write_text('{"api_key": "private"}')
    (source / '.dsh').mkdir()
    (source / '.dsh' / 'secret.log').write_text('secret')
    (source / 'profile.json').write_text('secret')
    store.update(source_id, last_status='completed', last_turn_id=turn.id, summary='source summary')

    child_id = SessionCoordinator(store, {}, backend_factory=http.backend).fork(source_id, conversation=NativeFork(store, source_id))
    child = store.path(child_id)
    child_project = Project(child / 'project')
    assert store.metadata(child_id)['parent_session_id'] == source_id
    assert store.metadata(child_id)['summary'] == 'source summary'
    assert store.metadata(child_id)['last_status'] == 'completed'
    assert store.metadata(child_id)['last_turn_id'] == turn.id
    assert child_project.clips()[0].source.data[0, 0] == pytest.approx(.125)
    assert json.loads((child / 'project' / 'turns' / turn.id / 'context.json').read_text())['renders'][0]['path'] == str(child / 'project' / 'renders' / 'out.wav')
    assert json.loads((child / 'project' / 'turns' / turn.id / 'report.json').read_text())['project_path'] == str(child / 'project')
    assert (child / 'project' / 'logs').is_dir()
    assert not (child / 'project' / 'logs' / 'old.log').exists()
    assert not (child / 'project' / 'work' / 'runtime_credentials.json').exists()
    assert not (child / '.dsh').exists()
    assert not (child / 'profile.json').exists()
    assert Path(sample.file_path).stat().st_ino != Path(child_project.clips()[0].source.file_path).stat().st_ino
    child_project.update_clip(child_project.clips()[0].clip_id, gain=2)
    assert Project(source / 'project').clips()[0].gain == 1


def test_fork_with_dotdot_root_keeps_child_report_and_output_after_parent_delete(tmp_path, audio):
    (tmp_path / 'alias').mkdir()
    store = SessionStore(tmp_path / 'alias' / '..' / 'sessions')
    parent = SessionCoordinator(store, {}, backend_factory=http.backend).create(audio)
    project = Project(store.path(parent) / 'project')
    project.add_clip(project.original_sample_id)
    turn = TurnTransaction(project, 'Export the audio').begin()
    render = project.export()
    turn.context.record_render(render)
    turn.finish({'status': 'completed', 'project_path': str(project.root),
                 'output_path': render['path'], 'summary': 'Child keeps this report'})
    store.update(parent, last_status='completed', last_turn_id=turn.id)

    child = SessionCoordinator(store, {}, backend_factory=http.backend).fork(parent, conversation=NativeFork(store, parent))
    child_root = tmp_path / 'sessions' / child / 'project'
    child_project = Project(store.path(child) / 'project')
    report_path = child_root / 'turns' / turn.id / 'report.json'
    output_path = child_root / 'renders' / Path(render['path']).name
    assert TurnContext.index(child_project.root)['last_turn_report'] == str(report_path)
    assert child_project.state['current_output_path'] == str(output_path)
    assert TurnContext.latest(child_project.root).state['renders'][0]['path'] == str(output_path)
    report = json.loads(report_path.read_text())
    assert report['project_path'] == str(child_root)
    assert report['output_path'] == str(output_path)

    SessionCoordinator(store, {}, backend_factory=http.backend).delete(parent)
    assert not (tmp_path / 'sessions' / parent).exists()
    assert json.loads(Path(TurnContext.index(child_project.root)['last_turn_report']).read_text())['summary'] == 'Child keeps this report'
    data, sample_rate = sf.read(child_project.state['current_output_path'])
    assert sample_rate == 24000
    assert data[0] == pytest.approx(.125)
    assert Project(child_root).clips()[0].source.data[0, 0] == pytest.approx(.125)


def test_fork_requires_prior_turn_and_idle_source(tmp_path):
    store = SessionStore(tmp_path / 'sessions')
    session_id = SessionCoordinator(store, {}, backend_factory=http.backend).create()
    with pytest.raises(ValueError, match='turn'):
        SessionCoordinator(store, {}, backend_factory=http.backend).fork(session_id, conversation=NativeFork(store, session_id))
    store.update(session_id, last_turn_id='turn-1', last_status='running')
    with pytest.raises(ValueError, match='running'):
        SessionCoordinator(store, {}, backend_factory=http.backend).fork(session_id, conversation=NativeFork(store, session_id))
    store.update(session_id, last_status='completed')
    with store.acquire(session_id), pytest.raises(SessionBusyError):
        SessionCoordinator(store, {}, backend_factory=http.backend).fork(session_id, conversation=NativeFork(store, session_id))


def test_delete_is_session_only_and_parent_child_independent(tmp_path, audio):
    store = SessionStore(tmp_path / 'sessions')
    source_id = SessionCoordinator(store, {}, backend_factory=http.backend).create(audio)
    store.update(source_id, last_turn_id='turn-1', last_status='completed')
    child_id = SessionCoordinator(store, {}, backend_factory=http.backend).fork(source_id, conversation=NativeFork(store, source_id))
    external = tmp_path / 'external.txt'
    external.write_text('keep')
    SessionCoordinator(store, {}, backend_factory=http.backend).delete(source_id)
    assert not store.path(source_id).exists()
    assert external.read_text() == 'keep'
    child_project = Project(store.path(child_id) / 'project')
    assert not child_project.clips()
    assert child_project.sample(child_project.original_sample_id).data[0, 0] == pytest.approx(.125)
    assert (store.root / '.locks' / f'{source_id}.lock').exists()


@pytest.mark.parametrize('bad_id', ['../outside', 'session-not-hex', '.locks', 'session-' + 'a' * 33])
def test_rejects_noncanonical_ids(tmp_path, bad_id):
    store = SessionStore(tmp_path / 'sessions')
    with pytest.raises(ValueError):
        store.path(bad_id)
    with pytest.raises(ValueError):
        SessionCoordinator(store, {}, backend_factory=http.backend).delete(bad_id)


def test_rejects_symlinked_session_or_content_on_fork_and_delete(tmp_path):
    store = SessionStore(tmp_path / 'sessions')
    session_id = SessionCoordinator(store, {}, backend_factory=http.backend).create()
    store.update(session_id, last_turn_id='turn-1', last_status='completed')
    outside = tmp_path / 'outside.txt'
    outside.write_text('safe')
    (store.path(session_id) / 'project' / 'link').symlink_to(outside)
    with pytest.raises(ValueError, match='symlink'):
        SessionCoordinator(store, {}, backend_factory=http.backend).fork(session_id, conversation=NativeFork(store, session_id))
    with pytest.raises(ValueError, match='symlink'):
        SessionCoordinator(store, {}, backend_factory=http.backend).delete(session_id)
    assert outside.read_text() == 'safe'


def test_delete_rejects_locked_session(tmp_path):
    store = SessionStore(tmp_path / 'sessions')
    session_id = SessionCoordinator(store, {}, backend_factory=http.backend).create()
    with store.acquire(session_id), pytest.raises(SessionBusyError):
        SessionCoordinator(store, {}, backend_factory=http.backend).delete(session_id)
