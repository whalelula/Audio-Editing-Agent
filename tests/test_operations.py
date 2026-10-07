"""Audio objects stay small; model lineage is stored outside model-facing state."""
import speech_agent.interfaces.http as http
from speech_agent.execution.operations import OperationLog
from speech_agent.execution.sessions import SessionCoordinator
from speech_agent.execution import TurnContext
import dataclasses
import json
from pathlib import Path

import pytest

from speech_agent.audio import AudioSample, AudioClip, Project
from speech_agent.execution.turns import TurnTransaction
from test_service import service, call
from test_tts import tts


def records(project):
    path = project.root / 'operations.jsonl'
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def test_audio_objects_and_saved_state_have_only_audio_and_playback_fields(service):
    assert {f.name for f in dataclasses.fields(AudioSample)} == {'data', 'sample_rate', 'file_path', 'sample_id'}
    assert {f.name for f in dataclasses.fields(AudioClip)} == {
        'source', 'clip_id', 'position', 'source_offset', 'source_end', 'gain', 'playback_rate', 'pitch_semitones'}
    reopened = Project(service.project.root)
    assert reopened.state['version'] == 5
    assert set(reopened.state['assets'][reopened.original_sample_id]) == {
        'sample_id', 'file_path', 'sample_rate', 'frames', 'channels'}
    assert records(reopened) == []  # Importing is not model generation.


def test_envelope_is_rejected_before_mutating_playback(service):
    before = service.project.snapshot()
    with pytest.raises(ValueError, match='envelope'):
        call(service, 'playing_update', clip_id=service.project.clips()[0].clip_id,
             properties={'envelope': [[0, 0], [.1, 1]]})
    assert service.project.snapshot() == before


def test_separation_pair_has_one_disk_record_and_no_details_in_inspect(service):
    result = call(service, 'sam-separation-tool', sample_id=service.project.original_sample_id,
                  description='speech', seed=7)
    rows = records(service.project)
    assert len(rows) == 1
    operation = rows[0]
    assert operation['tool'] == 'sam-separation-tool'
    assert operation['input_sample_id'] == service.project.original_sample_id
    assert operation['outputs'] == {'target': result['target_id'], 'residual': result['residual_id']}
    assert operation['parameters'] == {'description': 'speech', 'seed': 7}
    trace = json.loads((service.project.root / operation['details_path']).read_text())
    assert trace['scores'] == result['scores']
    assert 'metadata' not in result
    assert OperationLog(Project(service.project.root).root).for_sample(result['residual_id']) == operation
    inspected = json.dumps(call(service, 'playing_inspect'))
    assert 'provenance' not in inspected and 'operations' not in inspected
    assert 'description' not in inspected


def test_failed_turn_retains_operations_and_assets_but_restores_playback(service):
    original = service.project.playlist.snapshot()
    turn = TurnTransaction(service.project, 'Change a word').begin()
    service.context = turn.context
    result = call(service, 'AuK-edit-tool', sample_id=service.project.original_sample_id, instruction='Say goodbye')
    call(service, 'playing_replace', clip_id=service.project.clips()[0].clip_id, source_ids=[result['sample_id']])
    turn.finish({'status': 'incomplete'})
    reopened = Project(service.project.root)
    assert reopened.playlist.snapshot() == original
    assert result['sample_id'] in reopened.state['assets']
    assert OperationLog(reopened.root).for_sample(result['sample_id'])['turn_id'] == turn.id


def test_generation_reference_and_edit_lineage_survive_reopen(tts):
    first = tts.call('AuK-generate-tool', {'instruction': 'Say hello'})
    second = tts.call('AuK-generate-tool', {'instruction': 'Say goodbye', 'reference_sample_id': first['sample_id']})
    third = tts.call('AuK-edit-tool', {'instruction': 'Speak gently', 'sample_id': second['sample_id']})
    p = Project(tts.project.root)
    assert OperationLog(p.root).for_sample(second['sample_id'])['reference_sample_id'] == first['sample_id']
    assert OperationLog(p.root).for_sample(third['sample_id'])['input_sample_id'] == second['sample_id']
    assert all('metadata' not in r for r in (first, second, third))
    assert len(records(p)) == 3


def test_sam_trace_is_referenced_once_with_portable_path(service, monkeypatch):
    separate = service.engines.separate
    def traced(*args, **kwargs):
        result = separate(*args, **kwargs)
        trace = Path(args[2]) / 'trace.json'
        trace.write_text(json.dumps({'candidate_records': ['private-candidate-details']}))
        return result | {'metadata': {'candidate_records': ['private-candidate-details']}, 'trace_path': str(trace)}
    monkeypatch.setattr(service.engines, 'separate', traced)
    result = call(service, 'sam-separation-tool', sample_id=service.project.original_sample_id, description='speech')
    row = records(service.project)[0]
    assert not Path(row['details_path']).is_absolute()
    assert (service.project.root / row['details_path']).is_file()
    assert 'private-candidate-details' not in json.dumps(row)
    assert 'private-candidate-details' not in json.dumps(result)


def test_fork_carries_operations_and_relative_details_without_linking_parent(tmp_path):
    from speech_agent.execution.session_store import SessionStore
    from speech_agent.execution.tools import ToolExecutor
    from test_tts import Engines, Perception
    store = SessionStore(tmp_path / 'sessions')
    session_id = SessionCoordinator(store, {}, backend_factory=http.backend).create()
    project = Project(store.path(session_id) / 'project')
    service = ToolExecutor(project, {}, engines=Engines(), perception=Perception(), context=TurnContext.create(project.root, 'test'))
    turn = TurnTransaction(project, 'Say hello').begin()
    service.context = turn.context
    result = service.call('AuK-generate-tool', {'instruction': 'Say hello'})
    from test_service import Engines as SeparationEngine
    service.engines = SeparationEngine()
    separate = service.engines.separate
    def traced(*args, **kwargs):
        separated = separate(*args, **kwargs)
        trace = Path(args[2]) / 'trace.json'
        trace.write_text('{"selected_candidate": 0}')
        return separated | {'trace_path': str(trace)}
    service.engines.separate = traced
    separated = service.call('sam-separation-tool', {'sample_id': result['sample_id'], 'description': 'speech'})
    turn.finish({'status': 'incomplete'})
    store.update(session_id, last_status='incomplete', last_turn_id=turn.id)
    from test_native_sessions import NativeFork
    child_id = SessionCoordinator(store, {}, backend_factory=http.backend).fork(session_id, conversation=NativeFork(store, session_id))
    child = Project(store.path(child_id) / 'project')
    assert OperationLog(child.root).for_sample(result['sample_id']) == OperationLog(project.root).for_sample(result['sample_id'])
    assert OperationLog(child.root).for_sample(result['sample_id'])['parameters']['instruction'] == 'Say hello'
    assert child.sample(result['sample_id']).file_path.startswith(str(child.root))
    trace = OperationLog(child.root).for_sample(separated['target_id'])['details_path']
    assert json.loads((child.root / trace).read_text()) == {'selected_candidate': 0}
    assert (child.root / trace).stat().st_ino != (project.root / trace).stat().st_ino
    child_service = ToolExecutor(child, {}, engines=Engines(), perception=Perception(), context=TurnContext.create(child.root, 'test'))
    child_service.call('AuK-generate-tool', {'instruction': 'Say goodbye'})
    assert len(records(child)) == 3 and len(records(project)) == 2


def test_failed_model_call_does_not_append_success_operation(service, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError('inference failed')
    monkeypatch.setattr(service.engines, 'edit', fail)
    with pytest.raises(RuntimeError, match='inference failed'):
        call(service, 'AuK-edit-tool', sample_id=service.project.original_sample_id, instruction='Say goodbye')
    assert records(service.project) == []
    assert any(json.loads(p.read_text())['action'] == 'tool_failed'
               for p in (service.context.directory / 'events').glob('*.json'))


def test_separation_requires_its_trace_instead_of_fabricating_a_replacement_record(service, monkeypatch):
    separate = service.engines.separate
    def missing_trace(*args, **kwargs):
        result = separate(*args, **kwargs)
        result.pop('trace_path')
        return result
    monkeypatch.setattr(service.engines, 'separate', missing_trace)
    with pytest.raises(KeyError, match='trace_path'):
        call(service, 'sam-separation-tool', sample_id=service.project.original_sample_id, description='speech')
    assert records(service.project) == []
