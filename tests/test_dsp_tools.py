"""Materialized DSP assets and playback use the same bounds and processing."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest
import soundfile as sf

from speech_agent.audio import Project, process_sample
from audio_scenarios import rendered_mix
from speech_agent.configuration.loader import load_config
from speech_agent.execution import TurnContext
from speech_agent.execution.tools import ToolExecutor
from test_dsp_process import wait_for_pid
from test_service import Engines, Perception


@pytest.fixture
def service(tmp_path):
    source = tmp_path / 'input.wav'
    sf.write(source, np.full((16000, 2), .25, np.float32), 8000, subtype='FLOAT')
    project = Project.create(tmp_path / 'project', source)
    project.add_clip(project.original_sample_id)
    ffmpeg = load_config()['dsp']['ffmpeg_path']
    config = {'model_services': {'enabled': []}, 'dsp': {'ffmpeg_path': ffmpeg}}
    tool = ToolExecutor(project, config, engines=Engines(), perception=Perception(),
                        context=TurnContext.create(project.root, 'Process audio'))
    yield tool
    tool.close()


def materialize(service, sample_id, **properties):
    code = (f"source = project.sample({sample_id!r})\n"
            "nan, inf = np.nan, np.inf\n"
            f"audio = process_sample(source, **{properties!r})\n"
            "sf.write('candidate.wav', audio, source.sample_rate, subtype='FLOAT')\n"
            "result = project.import_asset('candidate.wav').sample_id")
    response = service.call('run_python', {'code': code})
    assert response['new_sample_ids'] == [response['result']]
    return service.project.sample(response['result'])


def test_python_materializes_new_float_asset_and_records_provenance_without_playback_changes(service):
    project = service.project
    source = project.sample(project.original_sample_id)
    before = project.playlist.snapshot()
    original_bytes = Path(source.file_path).read_bytes()
    output = materialize(service, source.sample_id, source_offset=.25, source_end=.75, gain=8)
    assert output.sample_id != source.sample_id
    assert (output.duration, output.sample_rate, output.channels) == (.5, 8000, 2)
    np.testing.assert_array_equal(output.data, np.full((4000, 2), 2, np.float32))
    assert sf.info(output.file_path).subtype == 'FLOAT'
    assert Path(source.file_path).read_bytes() == original_bytes
    assert project.playlist.snapshot() == before
    events = [json.loads(path.read_text()) for path in (project.root / 'events').glob('*.json')]
    assert any(event['action'] == 'python_executed' and
               event['details']['new_sample_ids'] == [output.sample_id] for event in events)
    scripts = [json.loads(path.read_text()) for path in (service.context.directory / 'events').glob('*.json')]
    assert any(event['action'] == 'tool_started' and source.sample_id in
               event['details']['arguments']['code'] for event in scripts)
    assert service.context.state['tool_calls'] == 1
    assert service.context.state['engine_attempts'] == {}
    assert service.engines.calls == []


def test_identity_dsp_still_creates_independent_asset(service):
    source = service.project.sample(service.project.original_sample_id)
    output = materialize(service, source.sample_id)
    assert output.sample_id != source.sample_id
    np.testing.assert_array_equal(output.data, source.data)


def test_combined_dsp_uses_one_process_and_preserves_independent_pitch(service, tmp_path, monkeypatch):
    import speech_agent.audio.process as processes
    source = tmp_path / 'tone.wav'
    sr = 24000
    sf.write(source, .2 * np.sin(2 * np.pi * 440 * np.arange(4 * sr) / sr), sr, subtype='FLOAT')
    sample = service.project.import_asset(source)
    popen = processes.subprocess.Popen
    calls = []
    def launch(args, **kwargs):
        calls.append(args)
        return popen(args, **kwargs)
    monkeypatch.setattr(processes.subprocess, 'Popen', launch)
    data = process_sample(sample, source_offset=1, source_end=3, playback_rate=2,
                          pitch_semitones=-12, gain=2, ffmpeg_path=service.project.ffmpeg_path)
    assert len(calls) == 1
    assert data.shape == (24000, 1)
    center = data[6000:18000, 0]
    hz = np.fft.rfftfreq(len(center), 1 / sr)[np.argmax(abs(np.fft.rfft(center)))]
    assert abs(hz - 220) < 5
    assert .2 < np.sqrt(np.mean(center ** 2)) < .4


def test_completed_dsp_candidate_survives_rollback_and_can_be_used_next_turn(service):
    from speech_agent.execution.turns import TurnTransaction
    project = service.project
    original = project.playlist.snapshot()
    turn = TurnTransaction(project, 'Create candidate').begin()
    first = ToolExecutor(project, service.config, engines=Engines(), perception=Perception(), context=turn.context)
    try:
        output = materialize(first, project.original_sample_id, source_end=.5, gain=2)
        first.project.update_clip(project.clips()[0].clip_id, source_id=output.sample_id)
        turn.finish({'status': 'cancelled', 'output_path': None})
    finally:
        first.close()
    assert project.playlist.snapshot() == original
    assert output.sample_id in project.state['assets']
    next_turn = TurnTransaction(project, 'Use previous candidate').begin()
    second = ToolExecutor(project, service.config, engines=Engines(), perception=Perception(), context=next_turn.context)
    try:
        second.project.update_clip(project.clips()[0].clip_id, source_id=output.sample_id)
        render = rendered_mix(second)
        report = second.call('workflow_finish', {'render_id': render['render_id']})
        assert next_turn.finish(report)['committed'] is True
        data, _ = sf.read(report['output_path'], always_2d=True)
        np.testing.assert_array_equal(data, np.full((4000, 2), .5, np.float32))
    finally:
        second.close()


@pytest.mark.parametrize('properties', [
    {'source_end': 3}, {'source_offset': .5, 'source_end': .4}, {'source_end': 0},
    {'gain': -1}, {'gain': True}, {'gain': float('inf')}, {'source_end': float('nan')},
    {'source_end': '1'}, {'playback_rate': 0}, {'pitch_semitones': 49},
    {'position': 1}, {'output_path': '/tmp/unrequested.wav'},
])
def test_invalid_dsp_does_not_register_assets_or_operations(service, properties):
    before = service.project.snapshot()
    with pytest.raises(ValueError):
        materialize(service, service.project.original_sample_id, **properties)
    assert service.project.snapshot() == before
    assert not (service.project.root / 'operations.jsonl').exists()


def test_dsp_output_limit_is_checked_before_audio_processing(service, monkeypatch):
    source = service.project.sample(service.project.original_sample_id)
    def forbidden(*args, **kwargs):
        raise AssertionError('FFmpeg must not run when output exceeds the limit')
    monkeypatch.setattr(service.dsp_process, 'run', forbidden)
    with pytest.raises(ValueError, match='render limit'):
        process_sample(source, playback_rate=.01, limits={'max_duration_seconds': 1, 'max_samples': 16000},
                       dsp_process=service.dsp_process, ffmpeg_path=service.project.ffmpeg_path)


def test_python_uses_normal_budget_and_can_be_disabled_independently(service):
    service.config['limits'] = {'max_tool_calls': 1, 'max_engine_calls': 0}
    materialize(service, service.project.original_sample_id, gain=.5)
    with pytest.raises(ValueError, match='tool-call budget'):
        materialize(service, service.project.original_sample_id)
    other = ToolExecutor(service.project, {**service.config, 'plugins': {'python': {'enabled': False}}},
                         engines=Engines(), perception=Perception(),
                         context=TurnContext.create(service.project.root, 'Playback only'))
    try:
        with pytest.raises(ValueError, match='disabled'):
            other.call('run_python', {'code': 'render_mix()'})
        service.project.update_clip(service.project.clips()[0].clip_id, source_end=1, playback_rate=2)
        assert sf.info(service.project.export()['path']).frames == 4000
    finally:
        other.close()


def test_materialized_replacement_explicitly_resets_baked_properties(service):
    project = service.project
    clip = project.update_clip(project.clips()[0].clip_id, position=.25, gain=2,
                               source_offset=.25, source_end=1.5)
    output = materialize(service, clip.source.sample_id, source_offset=.25, source_end=.75, gain=3)
    assert np.max(np.abs(output.data)) == .75
    updated = project.update_clip(clip.clip_id, source_id=output.sample_id, source_offset=0, source_end=None,
                                  gain=1, playback_rate=1, pitch_semitones=0)
    assert updated.duration == .5 and updated.source_end is None
    render = rendered_mix(service)
    report = service.call('workflow_finish', {'render_id': render['render_id']})
    audio, _ = sf.read(report['output_path'], always_2d=True)
    np.testing.assert_array_equal(audio[:2000], 0)
    np.testing.assert_array_equal(audio[2000:], .75)
    assert audio.shape == (6000, 2)


def test_project_add_accepts_source_end_and_rejects_duplicate_source_id(service):
    sample_id = service.project.original_sample_id
    result = service.project.add_clip(sample_id, source_end=.5)
    assert result.duration == .5
    before = service.project.playlist.snapshot()
    with pytest.raises(TypeError, match='multiple values'):
        service.project.add_clip(sample_id, source_id=sample_id)
    assert service.project.playlist.snapshot() == before


@pytest.mark.parametrize('render', [False, True])
def test_cancellation_stops_real_dsp_child_without_partial_output(service, tmp_path, render):
    ready = tmp_path / 'dsp.pid'
    executable = tmp_path / 'slow-ffmpeg'
    executable.write_text(f'#!{sys.executable}\nimport os,time\nfrom pathlib import Path\nPath({str(ready)!r}).write_text(str(os.getpid()))\ntime.sleep(12)\n')
    executable.chmod(0o700)
    service.project.ffmpeg_path = str(executable)
    source = service.project.sample(service.project.original_sample_id)
    if render:
        service.project.update_clip(service.project.clips()[0].clip_id, playback_rate=2)
    before = service.project.snapshot()
    with ThreadPoolExecutor(max_workers=1) as threads:
        if render:
            task = threads.submit(rendered_mix, service)
        else:
            task = threads.submit(process_sample, source, playback_rate=2, ffmpeg_path=str(executable),
                                  dsp_process=service.dsp_process)
        try:
            pid = wait_for_pid(ready)
            assert service.cancel() == []
            with pytest.raises(RuntimeError, match='cancelled'):
                task.result(timeout=3)
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)
        finally:
            service.close()
    assert service.project.snapshot() == before
    assert service.context.state['renders'] == []
    assert not list((service.project.root / 'work').glob('python_*'))


def test_ffmpeg_failure_does_not_publish_render(service, tmp_path):
    executable = tmp_path / 'failed-ffmpeg'
    executable.write_text(f'#!{sys.executable}\nimport sys\nsys.stderr.write("invalid processing")\nsys.exit(7)\n')
    executable.chmod(0o700)
    service.project.ffmpeg_path = str(executable)
    service.project.update_clip(service.project.clips()[0].clip_id, playback_rate=2)
    before = service.project.snapshot()
    with pytest.raises(ValueError, match='invalid processing'):
        rendered_mix(service)
    assert service.project.snapshot() == before
    assert not service.context.state['renders']
