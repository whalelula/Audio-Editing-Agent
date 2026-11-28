"""Playlist persistence, output format and per-request empty playback."""
from audio_scenarios import rendered_mix, review_candidate
import json

import numpy as np
import pytest
import soundfile as sf

from speech_agent.audio import Project
from speech_agent.execution.turns import TurnTransaction
from test_service import service, call


def audio_file(tmp_path, name='input', sr=24000, channels=1, seconds=.1):
    path = tmp_path / f'{name}.wav'
    sf.write(path, np.full((round(sr * seconds), channels), .125, np.float32), sr, subtype='FLOAT')
    return path


def test_playlist_is_the_only_saved_playback_state(tmp_path):
    project = Project.create(tmp_path / 'p', audio_file(tmp_path))
    project.add_clip(project.original_sample_id)
    clip = project.clips()[0]
    project.add_clip(clip.source.sample_id, position=.2, gain=2)
    saved = json.loads((project.root / 'project.json').read_text())
    assert saved['version'] == 6
    assert not {'clips', 'sample_rate', 'channels', 'mixer'} & saved.keys()
    assert len(saved['playlist']['clips']) == 2
    assert all('mixer_channel' not in c for c in saved['playlist']['clips'].values())
    reopened = Project(project.root)
    assert reopened.playlist.snapshot() == saved['playlist']
    output = reopened.render()
    assert output.shape == (7200, 1)
    np.testing.assert_array_equal(output[:2400], .125)
    np.testing.assert_array_equal(output[2400:4800], 0)
    np.testing.assert_array_equal(output[4800:], .25)


def test_format_is_chosen_by_first_placed_asset_not_import(tmp_path):
    project = Project.create(tmp_path / 'p', audio_file(tmp_path, 'unused', 16000, 1, .2))
    unused = project.sample(project.original_sample_id)
    chosen = project.import_asset(audio_file(tmp_path, 'chosen', 48000, 2))
    assert project.state.get('sample_rate') is None
    assert project.state.get('playlist', {}).get('sample_rate') is None
    with pytest.raises(ValueError, match='empty'):
        project.export()
    project.add_clip(chosen.sample_id)
    project.add_clip(unused.sample_id, source_end=.05)
    result = project.export()
    assert (result['sample_rate'], result['channels'], result['frames']) == (48000, 2, 4800)
    assert 'clips' not in result
    assert result['playlist'] == project.playlist.snapshot()


@pytest.mark.parametrize('version', [1, 2, 3, 4])
def test_old_project_is_rejected_without_rewriting_files(tmp_path, version):
    root = tmp_path / 'legacy'
    root.mkdir()
    content = json.dumps({'version': version, 'assets': {}, 'clips': {}})
    (root / 'project.json').write_text(content)
    with pytest.raises(ValueError, match='[Cc]reate a new project'):
        Project(root)
    assert (root / 'project.json').read_text() == content


def test_explicit_empty_playlist_length_survives_turns_and_reopen(tmp_path):
    project = Project.create(tmp_path / 'p', audio_file(tmp_path))
    project.add_clip(project.original_sample_id)
    first = TurnTransaction(project, 'move later').begin()
    project.update_clip(project.clips()[0].clip_id, position=.2)
    project.playlist.remember_empty_duration(.3)
    first.finish({'status': 'completed', 'output_path': None})
    second = TurnTransaction(project, 'remove all sound').begin()
    project.remove_clip(project.clips()[0].clip_id)
    output = project.render()
    assert output.shape == (7200, 1)
    assert not output.any()
    second.finish({'status': 'completed', 'output_path': None})
    reopened = Project(project.root)
    third = TurnTransaction(reopened, 'keep silence').begin()
    assert 'baseline_sample_id' not in third.context.state
    assert not (third.directory / 'baseline.wav').exists()
    assert reopened.playlist.snapshot()['empty_duration'] == .3
    assert reopened.render().shape == (7200, 1)
    third.finish({'status': 'completed', 'output_path': None})


def test_deleting_generated_playback_does_not_reserve_silence(tmp_path):
    project = Project.create(tmp_path / 'p', None)
    first = TurnTransaction(project, 'generate').begin()
    asset = project.import_asset(audio_file(tmp_path))
    project.add_clip(asset.sample_id)
    first.finish({'status': 'completed', 'output_path': None})
    second = TurnTransaction(project, 'remove all').begin()
    project.remove_clip(project.clips()[0].clip_id)
    assert project.playlist.snapshot()['empty_duration'] == 0
    with pytest.raises(ValueError, match='empty'):
        project.render()
    second.finish({'status': 'completed', 'output_path': None})


def test_failed_turn_restores_whole_playlist_including_format_and_empty_length(tmp_path):
    project = Project.create(tmp_path / 'p', audio_file(tmp_path))
    project.add_clip(project.original_sample_id)
    project.update_clip(project.clips()[0].clip_id, position=.2)
    project.playlist.remember_empty_duration(.3)
    before = project.snapshot()
    turn = TurnTransaction(project, 'remove sound').begin()
    project.remove_clip(project.clips()[0].clip_id)
    assert project.render().shape == (7200, 1)
    turn.finish({'status': 'fail', 'output_path': None})
    assert project.state['playlist'] == before['playlist']
    assert project.render().shape == (7200, 1)


@pytest.mark.parametrize('property,value', [('sample_rate', 48000), ('channels', 2), ('empty_duration', .2)])
def test_completion_is_invalidated_by_playlist_settings(service, property, value):
    if property == 'empty_duration':
        service.project.playlist.remember_empty_duration(.1)
        service.project.remove_clip(service.project.clips()[0].clip_id)
    previous = rendered_mix(service)
    review_candidate(service, criteria='Fulfill the requested change and preserve protected content', render_id=previous['render_id'])
    service.project.state['playlist'][property] = value
    assert review_candidate(service, criteria='Assess this historical render', render_id=previous['render_id'])[0]['judgment'] == 'accept'
    with pytest.raises(ValueError, match='stale'):
        call(service, 'workflow_finish', render_id=previous['render_id'])
    current = rendered_mix(service)
    assert current['render_id'] != previous['render_id']
    assert service.finalize_after_agent()['status'] == 'incomplete'
