"""Playback bounds must agree across persisted clips, timeline metadata and DSP."""
import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
import soundfile as sf

from speech_agent.audio import AudioClip, AudioSample, Project
from speech_agent.audio.dsp import render_clip


@pytest.fixture
def project(tmp_path):
    source = tmp_path / 'input.wav'
    sf.write(source, np.arange(80, dtype=np.float32)[:, None] / 80, 80, subtype='FLOAT')
    project = Project.create(tmp_path / 'project', source)
    project.add_clip(project.original_sample_id)
    return project


def test_source_end_roundtrip_drives_render_and_timeline_length(project):
    original = project.clips()[0]
    source_bytes = Path(original.source.file_path).read_bytes()
    clip = project.update_clip(original.clip_id, position=.1, source_offset=.2, source_end=.6, gain=2)
    assert clip.duration == pytest.approx(.4)
    assert project.playlist.frame_count(project.state['assets']) == 40
    expected = np.concatenate([np.zeros((8, 1), np.float32),
                               (np.arange(16, 48, dtype=np.float32) / 40)[:, None]])
    np.testing.assert_array_equal(project.render(), expected)
    reloaded = Project(project.root)
    assert reloaded.clip(clip.clip_id).source_end == .6
    np.testing.assert_array_equal(reloaded.render(), expected)
    assert Path(original.source.file_path).read_bytes() == source_bytes


def test_source_end_reset_and_legacy_missing_field_play_to_end(project):
    clip = project.clips()[0]
    project.update_clip(clip.clip_id, source_offset=.2, source_end=.6)
    reset = project.update_clip(clip.clip_id, source_end=None)
    assert reset.duration == .8
    assert project.render().shape == (64, 1)
    path = project.root / 'project.json'
    state = json.loads(path.read_text())
    state['playlist']['clips'][clip.clip_id].pop('source_end')
    path.write_text(json.dumps(state))
    before = path.read_bytes()
    old = Project(project.root)
    assert old.clip(clip.clip_id).source_end is None
    np.testing.assert_array_equal(old.render(), project.render())
    assert path.read_bytes() == before


@pytest.mark.parametrize('end', [0, -.1, .2, 1.01, True, '0.5', float('nan'), float('inf')])
def test_invalid_source_end_is_atomic(project, end):
    clip = project.clips()[0]
    project.update_clip(clip.clip_id, source_offset=.2)
    before = project.snapshot()
    saved = (project.root / 'project.json').read_bytes()
    with pytest.raises(ValidationError):
        project.update_clip(clip.clip_id, source_end=end)
    assert project.snapshot() == before
    assert (project.root / 'project.json').read_bytes() == saved


def test_replacement_preserves_bounds_and_rejects_short_source_atomically(project, tmp_path):
    clip = project.update_clip(project.clips()[0].clip_id, source_offset=.2, source_end=.6)
    short_path = tmp_path / 'short.wav'
    sf.write(short_path, np.full(32, .25, np.float32), 80, subtype='FLOAT')
    short = project.import_asset(short_path)
    before = project.snapshot()
    with pytest.raises(ValidationError):
        project.replace_clip(clip.clip_id, [clip.source.sample_id, short.sample_id])
    assert project.snapshot() == before
    updated = project.update_clip(clip.clip_id, source_id=short.sample_id, source_end=None)
    assert updated.duration == .2
    np.testing.assert_array_equal(project.render(), np.full((16, 1), .25, np.float32))


@pytest.mark.parametrize('offset,end,rate', [(0, .004, 1), (.001, .005, .01), (0, .01, 100)])
def test_subframe_source_or_output_spans_are_rejected(offset, end, rate):
    sample = AudioSample(np.ones((80, 1), np.float32), 80)
    with pytest.raises(ValueError, match='frame'):
        render_clip(AudioClip(sample, source_offset=offset, source_end=end, playback_rate=rate), 80, 1)


@pytest.mark.parametrize('properties', [{'source_end': .004}, {'source_end': .01, 'playback_rate': 100}])
def test_unrenderable_subframe_update_is_rejected_before_persisting(project, properties):
    before = project.snapshot()
    saved = (project.root / 'project.json').read_bytes()
    with pytest.raises(ValueError, match='frame'):
        project.update_clip(project.clips()[0].clip_id, **properties)
    assert project.snapshot() == before
    assert (project.root / 'project.json').read_bytes() == saved


def test_original_positional_clip_constructor_keeps_meaning():
    sample = AudioSample(np.ones((80, 1), np.float32), 80)
    clip = AudioClip(sample, 'clip', .1, .2, 3, 2, -12)
    assert clip.source_end is None
    assert clip.duration == .4 and clip.gain == 3 and clip.pitch_semitones == -12


def test_trim_precedes_combined_time_pitch_and_excludes_outside_signal():
    sr = 24000
    t = np.arange(4 * sr) / sr
    data = .2 * np.sin(2 * np.pi * 440 * t)
    data[:sr] = 0
    data[3 * sr:] = .8 * np.sin(2 * np.pi * 3000 * t[3 * sr:])
    stereo = np.column_stack((data, data)).astype(np.float32)
    source = AudioSample(stereo, sr)
    clip = AudioClip(source, source_offset=1, source_end=3, playback_rate=2, pitch_semitones=12)
    ffmpeg = json.loads((Path(__file__).parents[1] / '.runtime/installation.json').read_text())['tools']['ffmpeg_path']
    actual = render_clip(clip, sr, 2, ffmpeg_path=ffmpeg)
    clean = AudioSample(stereo[sr:3 * sr], sr)
    expected = render_clip(AudioClip(clean, playback_rate=2, pitch_semitones=12), sr, 2, ffmpeg_path=ffmpeg)
    np.testing.assert_array_equal(actual, expected)
    assert actual.shape == (24000, 2)
    np.testing.assert_array_equal(actual[:, 0], actual[:, 1])
    center = actual[6000:18000, 0]
    peak_hz = np.fft.rfftfreq(len(center), 1 / sr)[np.argmax(abs(np.fft.rfft(center)))]
    assert abs(peak_hz - 880) < 5
    assert np.sqrt(np.mean(actual[-1200:] ** 2)) > .05
    np.testing.assert_array_equal(source.data, stereo)


def test_common_sample_processor_matches_clip_and_converts_output_format():
    from speech_agent.audio import dsp
    processor = getattr(dsp, 'process_sample', None)
    assert callable(processor), 'DSP and Playing need a shared sample processor'
    sample = AudioSample(np.full((80, 1), .25, np.float32), 80)
    actual = processor(sample, source_offset=.2, source_end=.6, gain=8,
                       sample_rate=160, channels=2)
    assert actual.shape == (64, 2)
    np.testing.assert_array_equal(actual[:, 0], actual[:, 1])
    assert np.median(actual) == pytest.approx(2, abs=.01)
    np.testing.assert_array_equal(actual, render_clip(
        AudioClip(sample, source_offset=.2, source_end=.6, gain=8), 160, 2))


@pytest.mark.parametrize('operation', ['add', 'update', 'replace'])
def test_mixed_rate_subframe_clip_is_rejected_atomically(tmp_path, operation):
    initial = tmp_path / 'initial.wav'
    sf.write(initial, np.ones((16000, 1), np.float32), 16000, subtype='FLOAT')
    project = Project.create(tmp_path / 'project', initial)
    project.add_clip(project.original_sample_id)
    high_rate = tmp_path / 'high.wav'
    sf.write(high_rate, np.ones((48000, 1), np.float32), 48000, subtype='FLOAT')
    high = project.import_asset(high_rate)
    tiny_path = tmp_path / 'tiny.wav'
    sf.write(tiny_path, np.ones((1, 1), np.float32), 48000, subtype='FLOAT')
    tiny = project.import_asset(tiny_path)
    clip = project.clips()[0]
    before = project.snapshot()
    saved = (project.root / 'project.json').read_bytes()
    with pytest.raises(ValueError, match='frame'):
        if operation == 'add':
            project.add_clip(high.sample_id, source_end=1 / 48000)
        elif operation == 'update':
            project.update_clip(clip.clip_id, source_id=high.sample_id, source_end=1 / 48000)
        else:
            project.replace_clip(clip.clip_id, [high.sample_id, tiny.sample_id])
    assert project.snapshot() == before
    assert (project.root / 'project.json').read_bytes() == saved
    assert project.render().shape == (16000, 1)
