import dataclasses
import json

import numpy as np
import pytest
from pydantic import ValidationError
import soundfile as sf

from speech_agent.audio import AudioClip, AudioSample, Project


@pytest.fixture
def sample():
    return AudioSample(np.full((2400, 1), .125, dtype=np.float32), 24000,
                       sample_id='sample_fixture')


@pytest.mark.parametrize('field', [
    'position', 'source_offset', 'source_end', 'gain', 'playback_rate', 'pitch_semitones',
])
@pytest.mark.parametrize('value', [True, False, '1', float('nan'), float('inf'), -float('inf')])
def test_clip_constructor_rejects_nonfinite_and_coerced_numbers(sample, field, value):
    with pytest.raises(ValidationError):
        AudioClip(sample, **{field: value})


@pytest.mark.parametrize('properties', [
    {'position': -1}, {'source_offset': -1}, {'source_offset': .1},
    {'source_offset': .2}, {'gain': -1}, {'playback_rate': 0},
    {'playback_rate': .009}, {'playback_rate': 100.001},
    {'pitch_semitones': -48.001}, {'pitch_semitones': 48.001},
])
def test_clip_constructor_enforces_ranges_and_source_duration(sample, properties):
    with pytest.raises(ValidationError):
        AudioClip(sample, **properties)


@pytest.mark.parametrize('clip_id', [True, 1, None])
def test_clip_id_is_strict_string(sample, clip_id):
    with pytest.raises(ValidationError):
        AudioClip(sample, clip_id)


def test_clip_defaults_positional_calls_and_immutability_preserve_source(sample):
    clip = AudioClip(sample)
    assert (clip.clip_id, clip.position, clip.source_offset, clip.gain,
            clip.playback_rate, clip.pitch_semitones, clip.duration) == (
                '', 0.0, 0.0, 1.0, 1.0, 0.0, .1)
    assert clip.source is sample and clip.source.data is sample.data
    positional = AudioClip(sample, 'clip_fixture', 2, .02, 3, 2, -12)
    assert positional.duration == .04 and positional.position == 2
    assert positional.source is sample and positional.source.data is sample.data
    with pytest.raises(dataclasses.FrozenInstanceError):
        clip.gain = 2


@pytest.mark.parametrize('rate,pitch', [(.01, -48), (100, 48)])
def test_clip_accepts_existing_inclusive_boundaries(sample, rate, pitch):
    clip = AudioClip(sample, position=0, gain=0, playback_rate=rate, pitch_semitones=pitch)
    assert clip.duration == pytest.approx(.1 / rate)


def test_clip_rejects_source_mapping_instead_of_copying_audio(sample):
    with pytest.raises(ValidationError):
        AudioClip({'data': sample.data, 'sample_rate': sample.sample_rate})


def test_clip_rejects_unsupported_properties(sample):
    with pytest.raises(ValidationError):
        AudioClip(sample, envelope=[[0, 1]])


@pytest.mark.parametrize('properties', [
    {'gain': True}, {'position': '1'}, {'gain': float('nan')},
    {'playback_rate': float('inf')}, {'source_offset': .1},
    {'pitch_semitones': 49},
])
def test_replace_revalidates_without_mutating_original(sample, properties):
    clip = AudioClip(sample, source_offset=.02)
    with pytest.raises(ValidationError):
        dataclasses.replace(clip, **properties)
    assert clip.source_offset == .02 and clip.gain == 1
    assert clip.source is sample


def test_replace_preserves_array_identity_and_rechecks_new_source_duration(sample):
    clip = AudioClip(sample, source_offset=.02)
    updated = dataclasses.replace(clip, gain=2, playback_rate=2)
    assert updated.duration == .04 and updated.gain == 2
    assert updated.source is sample and updated.source.data is sample.data
    shorter = AudioSample(np.ones((240, 1), dtype=np.float32), 24000)
    with pytest.raises(ValidationError):
        dataclasses.replace(clip, source=shorter)
    assert clip.source is sample


def test_project_persists_scalar_clip_record_and_reloads_validated_clip(tmp_path, sample):
    path = tmp_path / 'input.wav'
    sf.write(path, sample.data, sample.sample_rate, subtype='FLOAT')
    project = Project.create(tmp_path / 'project', path)
    project.add_clip(project.original_sample_id)
    clip = project.clips()[0]
    project.update_clip(clip.clip_id, gain=2, source_offset=.02, playback_rate=2)
    persisted = json.loads((project.root / 'project.json').read_text())
    record = persisted['playlist']['clips'][clip.clip_id]
    assert record == {
        'clip_id': clip.clip_id, 'source_id': project.original_sample_id,
        'position': 0.0, 'source_offset': .02, 'gain': 2.0,
        'playback_rate': 2.0, 'pitch_semitones': 0.0, 'source_end': None,
    }
    assert all(value is None or isinstance(value, (str, int, float)) for value in record.values())
    reloaded = Project(project.root).clip(clip.clip_id)
    assert reloaded.duration == .04 and reloaded.gain == 2
    np.testing.assert_array_equal(reloaded.source.data, sample.data)
    persisted['playlist']['clips'][clip.clip_id]['gain'] = '2'
    (project.root / 'project.json').write_text(json.dumps(persisted))
    with pytest.raises(ValidationError):
        Project(project.root).clip(clip.clip_id)


def test_invalid_shorter_replacement_keeps_playlist_and_saved_state(tmp_path, sample):
    source_path = tmp_path / 'source.wav'
    sf.write(source_path, sample.data, sample.sample_rate, subtype='FLOAT')
    project = Project.create(tmp_path / 'project', source_path)
    project.add_clip(project.original_sample_id)
    clip = project.clips()[0]
    project.update_clip(clip.clip_id, source_offset=.02)
    short_path = tmp_path / 'short.wav'
    sf.write(short_path, np.ones(240, dtype=np.float32), 24000, subtype='FLOAT')
    short = project.import_asset(short_path)
    before = project.snapshot()
    saved = (project.root / 'project.json').read_bytes()
    with pytest.raises(ValidationError):
        project.replace_clip(clip.clip_id, [project.original_sample_id, short.sample_id])
    assert project.snapshot() == before
    assert (project.root / 'project.json').read_bytes() == saved
