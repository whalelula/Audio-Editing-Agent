from speech_agent.execution import TurnContext
import json

import numpy as np
import pytest
import soundfile as sf

from speech_agent.audio import Project


@pytest.fixture
def project(tmp_path):
    source = tmp_path / 'input.wav'
    sf.write(source, np.ones(2400) * .1, 24000, subtype='FLOAT')
    return Project.create(tmp_path / 'project', source)


def transaction(project, instruction):
    import speech_agent.execution.turns as turns
    return turns.TurnTransaction(project, instruction)


def test_completed_commits_and_next_turn_starts_fresh(project):
    first = transaction(project, 'louder')
    first.begin()
    clip = project.clips()[0]
    project.update_clip(clip.clip_id, gain=2)
    first.context.state['engine_attempts'] = {'auk:generation': 3}
    first.finish({'status': 'completed', 'output_path': None})
    second = transaction(project, 'quieter')
    second.begin()
    baseline = project.sample(second.context.state['baseline_sample_id'])
    assert float(baseline.data.max()) == pytest.approx(.2)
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
    reopened = Project(project.root)
    report = recover_interrupted_turn(reopened)
    assert report['status'] == 'cancelled'
    assert reopened.state['playlist']['clips'] == before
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
