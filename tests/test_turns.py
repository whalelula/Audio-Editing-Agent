from speech_agent.execution import TurnContext
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from speech_agent.audio import Project


@pytest.fixture
def project(tmp_path):
    source = tmp_path / 'input.wav'
    sf.write(source, np.ones(2400) * .1, 24000, subtype='FLOAT')
    project = Project.create(tmp_path / 'project', source)
    project.add_clip(project.original_sample_id)
    return project


def transaction(project, instruction):
    import speech_agent.execution.turns as turns
    return turns.TurnTransaction(project, instruction)


def test_completed_commits_and_next_turn_starts_fresh_without_baseline(project, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('Starting a turn must not render playback')
    monkeypatch.setattr(project, 'render', forbidden)
    assets_before = set(project.state['assets'])
    first = transaction(project, 'louder')
    first.begin()
    clip = project.clips()[0]
    project.update_clip(clip.clip_id, gain=2)
    first.context.state['engine_attempts'] = {'auk:generation': 3}
    first.finish({'status': 'completed', 'output_path': None})
    accepted = project.playlist.snapshot()
    second = transaction(project, 'quieter')
    second.begin()
    assert project.playlist.snapshot() == accepted
    assert project.clips()[0].gain == 2
    assert set(project.state['assets']) == assets_before
    for turn in (first, second):
        assert 'baseline_sample_id' not in turn.context.state
        assert not (turn.directory / 'baseline.wav').exists()
    assert second.context.state['engine_attempts'] == {}
    assert second.context.state['tool_calls'] == 0
    assert second.directory != first.directory


@pytest.mark.parametrize('status', ['pass', 'incomplete', 'uncertain', 'agent_error', 'cancelled'])
def test_without_explicit_completion_restores_playback_and_retains_assets(project, status):
    before = project.snapshot()
    turn = transaction(project, 'louder')
    turn.begin()
    asset = project.import_asset(project.sample(project.original_sample_id).file_path)
    project.update_clip(project.clips()[0].clip_id, source_id=asset.sample_id, gain=2)
    report = turn.finish({'status': status, 'output_path': None})
    assert project.state['playlist']['clips'] == before['playlist']['clips']
    assert asset.sample_id in project.state['assets']
    assert report['committed'] is False
    assert json.loads((turn.directory / 'candidate.json').read_text())['playlist']['clips'] != before['playlist']['clips']
    assert not TurnContext.index(project.root).get('active_turn')


def test_crash_recovery_does_not_rerun_tools(project):
    from speech_agent.execution.turns import recover_interrupted_turn
    before = project.snapshot()['playlist']['clips']
    turn = transaction(project, 'louder')
    turn.begin()
    project.update_clip(project.clips()[0].clip_id, gain=3)
    # Existing session artifacts and fields are historical data, not migrated.
    legacy_baseline = turn.directory / 'baseline.wav'
    historical_bytes = Path(project.sample(project.original_sample_id).file_path).read_bytes()
    legacy_baseline.write_bytes(historical_bytes)
    turn.context.update(baseline_sample_id=project.original_sample_id)
    reopened = Project(project.root)
    report = recover_interrupted_turn(reopened)
    assert report['status'] == 'cancelled'
    assert reopened.state['playlist']['clips'] == before
    assert legacy_baseline.read_bytes() == historical_bytes
    assert TurnContext.load(turn.directory).state['baseline_sample_id'] == project.original_sample_id
    assert recover_interrupted_turn(Project(project.root)) is None


def test_failed_first_generation_asset_can_be_placed_next_turn(tmp_path):
    project = Project.create(tmp_path / 'empty', None)
    turn = transaction(project, 'generate speech')
    turn.begin()
    path = tmp_path / 'generated.wav'
    sf.write(path, np.ones(2400) * .1, 24000)
    asset = project.import_asset(path)
    project.add_clip(asset.sample_id)
    turn.finish({'status': 'incomplete', 'output_path': None})
    assert project.state['playlist']['sample_rate'] is None
    project.add_clip(asset.sample_id)
    assert project.export()['sample_rate'] == 24000


@pytest.mark.parametrize('status', ['incomplete', 'completed'])
def test_recovery_replays_terminal_outcome_without_overwriting_candidate(project, monkeypatch, status):
    from speech_agent.execution.turns import recover_interrupted_turn

    turn = transaction(project, 'louder').begin()
    asset = project.import_asset(project.sample(project.original_sample_id).file_path)
    project.update_clip(project.clips()[0].clip_id, source_id=asset.sample_id, gain=2)
    expected_candidate = project.snapshot()
    expected_gain = 2 if status == 'completed' else 1
    update_index = TurnContext.update_index

    def interrupt_publication(root, **fields):
        if fields.get('active_turn', 'unchanged') is None:
            # The Project write completed, but execution still advertises an active turn.
            assert Project(root).clips()[0].gain == expected_gain
            raise OSError('interrupted before index publication')
        return update_index(root, **fields)

    with monkeypatch.context() as patch:
        patch.setattr(TurnContext, 'update_index', interrupt_publication)
        with pytest.raises(OSError, match='index publication'):
            turn.finish({'status': status, 'output_path': None, 'summary': 'Explicit outcome'})

    candidate_path = turn.directory / 'candidate.json'
    candidate_bytes = candidate_path.read_bytes()
    report_bytes = (turn.directory / 'report.json').read_bytes()
    assert json.loads(candidate_bytes) == expected_candidate
    assert TurnContext.index(project.root)['active_turn'] == turn.id

    reopened = Project(project.root)
    report = recover_interrupted_turn(reopened)
    assert candidate_path.read_bytes() == candidate_bytes
    assert (turn.directory / 'report.json').read_bytes() == report_bytes
    assert reopened.clips()[0].gain == expected_gain
    assert asset.sample_id in reopened.state['assets']
    assert report['status'] == status
    assert report['committed'] is (status == 'completed')
    assert TurnContext.load(turn.directory).state['status'] == status
    index = TurnContext.index(project.root)
    assert index['active_turn'] is None
    assert index['last_turn_id'] == turn.id
    assert recover_interrupted_turn(Project(project.root)) is None


def test_completed_finalization_keeps_existing_playlist_view(project):
    turn = transaction(project, 'louder').begin()
    playlist = project.playlist
    project.update_clip(project.clips()[0].clip_id, gain=2)
    turn.finish({'status': 'completed', 'output_path': None})
    playlist.remember_empty_duration(.2)
    assert project.playlist.snapshot()['empty_duration'] == .2


@pytest.mark.parametrize('historical_baseline', [False, True])
def test_task_facts_keep_original_and_reference_roles_without_baseline(tmp_path, historical_baseline):
    from speech_agent.dsh.task_context import task_facts

    source = tmp_path / 'source.wav'
    reference = tmp_path / 'reference.wav'
    sf.write(source, np.full(1600, .1), 16000, subtype='FLOAT')
    sf.write(reference, np.full((4800, 2), .2), 48000, subtype='FLOAT')
    project = Project.create(tmp_path / 'project', source, reference_audio=reference)
    context = TurnContext.create(project.root, 'Use the reference voice')
    if historical_baseline:
        context.update(baseline_sample_id=project.original_sample_id)
    facts = json.loads(task_facts(project, context))
    assert facts['original_sample_id'] == project.original_sample_id
    assert facts['reference_sample_id'] == project.state['reference_sample_id']
    assert facts['original_sample_id'] != facts['reference_sample_id']
    assert 'baseline_sample_id' not in facts
