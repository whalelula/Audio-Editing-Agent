from pathlib import Path
import dataclasses
import numpy as np
import pytest
import soundfile as sf

from speech_agent.project import Project, AudioClip, AudioSample
from speech_agent.dsp import render_clip, render_project


@pytest.fixture
def audio(tmp_path):
    path = tmp_path / 'input.wav'
    data = np.full((2400, 2), 0.125, dtype=np.float32)
    sf.write(path, data, 24000, subtype='FLOAT')
    return path


@pytest.fixture
def project(tmp_path, audio):
    return Project.create(tmp_path / 'project', audio, 'Turn it up')


def test_import_is_independent_and_original_immutable(project, audio):
    sample = project.sample(project.original_sample_id)
    assert sample.domain == 'speech'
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


def test_identity_render_exact_and_disabled_mixer_unity(project):
    result = render_project(project)
    np.testing.assert_array_equal(result, project.clips()[0].source.data)
    project.state['mixer']['master_gain'] = .01
    project.state['mixer']['channel_gains'] = [0] * 6
    np.testing.assert_array_equal(render_project(project), result)


def test_overlap_and_more_than_six_clips(project):
    original = project.clips()[0]
    project.update_clip(original.clip_id, position=.05)
    for _ in range(7):
        project.add_clip(original.source.sample_id)
    output = render_project(project)
    assert output.shape == (3600, 2)
    np.testing.assert_array_equal(output[:1200], .875)
    np.testing.assert_array_equal(output[1200:2400], 1.)
    np.testing.assert_array_equal(output[2400:], .125)


def test_gain_and_envelope(project):
    clip = project.clips()[0]
    project.update_clip(clip.clip_id, gain=2, envelope=[[0,0],[.05,1]])
    output = render_project(project)
    assert output[0,0] == 0
    assert output[600,0] == pytest.approx(.125)
    assert output[-1,0] == .25


def test_replace_removes_only_audible_original(project, tmp_path):
    original = project.clips()[0]
    path = tmp_path / 'target.wav'
    sf.write(path, np.full(2400, .075, np.float32), 24000, subtype='FLOAT')
    target = project.import_asset(path, {'engine': 'sam', 'parent_sample_id': original.source.sample_id})
    sf.write(path, np.full(2400, .05, np.float32), 24000, subtype='FLOAT')
    residual = project.import_asset(path, {'engine': 'sam', 'parent_sample_id': original.source.sample_id})
    project.replace_clip(original.clip_id, [target.sample_id, residual.sample_id])
    assert len(project.clips()) == 2
    assert original.source.sample_id in project.state['assets']
    np.testing.assert_allclose(render_project(project), .125, atol=1e-7)


def test_empty_arrangement_renders_original_length_silence(project):
    project.remove_clip(project.clips()[0].clip_id)
    output = render_project(project)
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
    asset=project.import_asset(path,{'engine':'auk'})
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
    return Project.create(tmp_path/'tone-project',path,'test').clips()[0]


@pytest.mark.parametrize('rate,pitch,hz,frames',[(2,0,440,24000),(1,12,880,48000),(.5,0,440,96000),(1,-12,220,48000)])
def test_independent_tempo_pitch_and_duration(tmp_path,rate,pitch,hz,frames):
    clip=dataclasses.replace(tone_sample(tmp_path),playback_rate=rate,pitch_semitones=pitch)
    from speech_agent.config import load_config
    out=render_clip(clip,24000,1,ffmpeg_path=load_config()['dsp']['ffmpeg_path'])[:,0]
    assert len(out)==frames
    center=out[len(out)//4:3*len(out)//4]
    peak=np.fft.rfftfreq(len(center),1/24000)[np.argmax(abs(np.fft.rfft(center)))]
    assert abs(peak-hz)<5
    assert np.isfinite(out).all()
    assert np.sqrt(np.mean(out[-1200:]**2)) > .05


def test_render_rejects_unbounded_timeline_before_allocating_audio(project,monkeypatch):
    import speech_agent.dsp as dsp
    project.state['render_limits']={'max_duration_seconds':1,'max_samples':240000}
    project.update_clip(project.clips()[0].clip_id,position=1e12)
    def forbidden(*args,**kwargs): raise AssertionError('audio was loaded before timeline validation')
    monkeypatch.setattr(project,'clips',forbidden)
    with pytest.raises(ValueError,match='render limit'):
        dsp.render_project(project)


def test_render_limit_bounds_sample_memory(project):
    project.state['render_limits']={'max_duration_seconds':10,'max_samples':1000}
    with pytest.raises(ValueError,match='render limit'):
        render_project(project)


def test_dsp_uses_explicit_executable(tmp_path):
    from speech_agent.dsp import render_clip
    from speech_agent.project import AudioSample,AudioClip
    import numpy as np
    import pytest
    clip=AudioClip(AudioSample(np.ones((2400,1),dtype=np.float32),24000),playback_rate=1.1)
    with pytest.raises(FileNotFoundError) as error:
        render_clip(clip,24000,1,ffmpeg_path=str(tmp_path/'chosen-ffmpeg'))
    assert error.value.filename==str(tmp_path/'chosen-ffmpeg')


def test_dsp_never_falls_back_to_system_ffmpeg(tmp_path, monkeypatch):
    import speech_agent.dsp as dsp
    clip=dataclasses.replace(tone_sample(tmp_path),playback_rate=2)
    def forbidden(*args, **kwargs):
        pytest.fail('An unconfigured DSP must not launch any executable')
    monkeypatch.setattr(dsp.subprocess,'run',forbidden)
    with pytest.raises(ValueError,match='FFmpeg'):
        render_clip(clip,24000,1)
