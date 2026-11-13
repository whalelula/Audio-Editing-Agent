from pathlib import Path
import dataclasses
import json
import numpy as np
import pytest
import soundfile as sf

from speech_agent.audio import Project, AudioClip, AudioSample
from speech_agent.audio.dsp import render_clip


@pytest.fixture
def audio(tmp_path):
    path = tmp_path / 'input.wav'
    data = np.full((2400, 2), 0.125, dtype=np.float32)
    sf.write(path, data, 24000, subtype='FLOAT')
    return path


@pytest.fixture
def project(tmp_path, audio):
    project = Project.create(tmp_path / 'project', audio)
    project.add_clip(project.original_sample_id)
    return project


def test_new_project_keeps_input_in_library_without_initial_playback(tmp_path, audio):
    project = Project.create(tmp_path / 'project', audio)
    sample = project.sample(project.original_sample_id)
    assert sample.duration == .1
    assert set(project.state['assets']) == {sample.sample_id}
    assert project.playlist.snapshot() == dict(
        clips={}, sample_rate=None, channels=None, empty_duration=0.0)
    assert Project(project.root).playlist.snapshot() == project.playlist.snapshot()
    with pytest.raises(ValueError, match='empty'):
        project.export()


def test_import_is_independent_and_original_immutable(project, audio):
    sample = project.sample(project.original_sample_id)
    assert Path(sample.file_path) != audio
    assert sample.duration == .1
    with pytest.raises((ValueError, dataclasses.FrozenInstanceError)):
        sample.data[0, 0] = 1
    before = audio.read_bytes()
    clip = project.clips()[0]
    project.update_clip(clip.clip_id, gain=2)
    assert audio.read_bytes() == before
    np.testing.assert_array_equal(sample.data, 0.125)


def test_duration_readonly_and_computed(project):
    clip = project.clips()[0]
    project.update_clip(clip.clip_id, source_offset=.02, playback_rate=2)
    assert project.clips()[0].duration == pytest.approx(.04)
    with pytest.raises(ValueError, match='duration'):
        project.update_clip(clip.clip_id, duration=2)


@pytest.mark.parametrize('patch', [dict(gain=-1), dict(gain=float('nan')), dict(position=-1), dict(source_offset=.1), dict(playback_rate=0), dict(pitch_semitones=float('inf')), dict(envelope=[[.1,1],[.05,2]])])
def test_invalid_update_is_atomic(project, patch):
    before = project.snapshot()
    with pytest.raises(ValueError):
        project.update_clip(project.clips()[0].clip_id, **patch)
    assert project.snapshot() == before


def test_persistence_and_gain_does_not_rewrite_asset(project):
    clip = project.clips()[0]
    path = Path(clip.source.file_path)
    before = path.read_bytes()
    project.update_clip(clip.clip_id, gain=2, position=.05)
    reloaded = Project(project.root)
    assert reloaded.clips()[0].gain == 2
    assert reloaded.clips()[0].position == .05
    assert path.read_bytes() == before


def test_identity_render_exact(project):
    result = project.render()
    np.testing.assert_array_equal(result, project.clips()[0].source.data)


def test_overlap_and_more_than_six_clips(project):
    original = project.clips()[0]
    project.update_clip(original.clip_id, position=.05)
    for _ in range(7):
        project.add_clip(original.source.sample_id)
    output = project.render()
    assert output.shape == (3600, 2)
    np.testing.assert_array_equal(output[:1200], .875)
    np.testing.assert_array_equal(output[1200:2400], 1.)
    np.testing.assert_array_equal(output[2400:], .125)


def test_replace_removes_only_audible_original(project, tmp_path):
    original = project.clips()[0]
    path = tmp_path / 'target.wav'
    sf.write(path, np.full(2400, .075, np.float32), 24000, subtype='FLOAT')
    target = project.import_asset(path)
    sf.write(path, np.full(2400, .05, np.float32), 24000, subtype='FLOAT')
    residual = project.import_asset(path)
    project.replace_clip(original.clip_id, [target.sample_id, residual.sample_id])
    assert len(project.clips()) == 2
    assert original.source.sample_id in project.state['assets']
    np.testing.assert_allclose(project.render(), .125, atol=1e-7)


def test_empty_playlist_renders_explicitly_reserved_silence(project):
    project.playlist.remember_empty_duration(.1)
    project.remove_clip(project.clips()[0].clip_id)
    output = project.render()
    assert output.shape == (2400, 2)
    assert not output.any()


def test_export_float_preserves_peak_no_normalization(project):
    project.update_clip(project.clips()[0].clip_id, gain=16)
    record = project.export()
    data, sr = sf.read(record['path'], always_2d=True)
    assert data.max() == 2
    assert record['over_full_scale'] is True
    assert sf.info(record['path']).subtype == 'FLOAT'


def test_source_replacement_recomputes_duration_and_retains_start(project, tmp_path):
    path=tmp_path/'new.wav'
    sf.write(path,np.ones(4800,np.float32)*.1,24000,subtype='FLOAT')
    asset=project.import_asset(path)
    clip=project.clips()[0]
    project.update_clip(clip.clip_id,position=.3,playback_rate=2)
    project.update_clip(clip.clip_id,source_id=asset.sample_id)
    assert project.clips()[0].position == .3
    assert project.clips()[0].duration == .1


def tone_sample(tmp_path, seconds=2):
    sr=24000
    x=.2*np.sin(2*np.pi*440*np.arange(round(seconds*sr))/sr)
    path=tmp_path/'tone.wav'
    sf.write(path,x,sr,subtype='FLOAT')
    project = Project.create(tmp_path/'tone-project',path)
    return project.add_clip(project.original_sample_id)


@pytest.mark.parametrize('rate,pitch,hz,frames',[(2,0,440,24000),(1,12,880,48000),(.5,0,440,96000),(1,-12,220,48000)])
def test_independent_tempo_pitch_and_duration(tmp_path,rate,pitch,hz,frames):
    clip=dataclasses.replace(tone_sample(tmp_path),playback_rate=rate,pitch_semitones=pitch)
    installation = json.loads((Path(__file__).parents[1] / '.runtime/installation.json').read_text())
    out=render_clip(clip,24000,1,ffmpeg_path=installation['tools']['ffmpeg_path'])[:,0]
    assert len(out)==frames
    center=out[len(out)//4:3*len(out)//4]
    peak=np.fft.rfftfreq(len(center),1/24000)[np.argmax(abs(np.fft.rfft(center)))]
    assert abs(peak-hz)<5
    assert np.isfinite(out).all()
    assert np.sqrt(np.mean(out[-1200:]**2)) > .05


def test_render_rejects_unbounded_timeline_before_allocating_audio(project,monkeypatch):
    project.state['render_limits']={'max_duration_seconds':1,'max_samples':240000}
    project.update_clip(project.clips()[0].clip_id,position=1e12)
    def forbidden(*args,**kwargs): raise AssertionError('audio was loaded before timeline validation')
    monkeypatch.setattr(project,'sample',forbidden)
    with pytest.raises(ValueError,match='render limit'):
        project.render()


def test_render_limit_bounds_sample_memory(project):
    project.state['render_limits']={'max_duration_seconds':10,'max_samples':1000}
    with pytest.raises(ValueError,match='render limit'):
        project.render()


@pytest.mark.parametrize('seconds,sample_rate,allowed', [
    (600, 48000, True), (601, 48000, False), (600, 96000, False),
])
def test_default_input_limits_allow_ten_minute_48k_stereo_only_within_bounds(
        tmp_path, monkeypatch, seconds, sample_rate, allowed):
    from types import SimpleNamespace
    import speech_agent.audio.project as project_module

    class AudioReadReached(Exception):
        pass

    # Model a long audio header; never allocate or decode a ten-minute waveform.
    monkeypatch.setattr(project_module.sf, 'info', lambda path: SimpleNamespace(
        duration=seconds, frames=seconds * sample_rate, channels=2))
    def read_audio(*args, **kwargs):
        raise AudioReadReached()
    monkeypatch.setattr(project_module.sf, 'read', read_audio)
    expected = AudioReadReached if allowed else ValueError
    with pytest.raises(expected):
        Project.create(tmp_path / 'project', tmp_path / 'ten-minute.wav')


@pytest.mark.parametrize('use_fallback', [False, True])
@pytest.mark.parametrize('seconds,sample_rate,allowed', [
    (600, 48000, True), (601, 48000, False), (600, 96000, False),
])
def test_default_render_limits_allow_ten_minute_48k_stereo_only_within_bounds(
        tmp_path, monkeypatch, use_fallback, seconds, sample_rate, allowed):
    import speech_agent.audio.dsp as dsp

    class AllocationReached(Exception):
        pass

    project = Project.create(tmp_path / 'project', None)
    project.state['playlist'].update(sample_rate=sample_rate, channels=2, empty_duration=seconds)
    if use_fallback:
        project.state.pop('render_limits')
    allocations = []
    def allocate(shape, **kwargs):
        allocations.append(shape)
        raise AllocationReached()
    monkeypatch.setattr(dsp.np, 'zeros', allocate)
    expected = AllocationReached if allowed else ValueError
    with pytest.raises(expected):
        project.render()
    assert allocations == ([(28_800_000, 2)] if allowed else [])


def test_dsp_uses_explicit_executable(tmp_path):
    from speech_agent.audio.dsp import render_clip
    from speech_agent.audio import AudioSample,AudioClip
    import numpy as np
    import pytest
    clip=AudioClip(AudioSample(np.ones((2400,1),dtype=np.float32),24000),playback_rate=1.1)
    with pytest.raises(FileNotFoundError) as error:
        render_clip(clip,24000,1,ffmpeg_path=str(tmp_path/'chosen-ffmpeg'))
    assert error.value.filename==str(tmp_path/'chosen-ffmpeg')


def test_dsp_never_falls_back_to_system_ffmpeg(tmp_path, monkeypatch):
    import speech_agent.audio.process as processes
    clip=dataclasses.replace(tone_sample(tmp_path),playback_rate=2)
    def forbidden(*args, **kwargs):
        pytest.fail('An unconfigured DSP must not launch any executable')
    monkeypatch.setattr(processes.subprocess,'Popen',forbidden)
    with pytest.raises(ValueError,match='FFmpeg'):
        render_clip(clip,24000,1)
