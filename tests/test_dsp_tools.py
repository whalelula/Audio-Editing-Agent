"""Materialized DSP assets and playback use the same bounds and processing."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest
import soundfile as sf

from speech_agent.audio import Project
from speech_agent.execution import TurnContext
from speech_agent.execution.operations import OperationLog
from speech_agent.execution.tools import ToolExecutor
from test_dsp_process import wait_for_pid
from test_service import Engines, Perception


@pytest.fixture
def service(tmp_path):
    source = tmp_path / 'input.wav'
    sf.write(source, np.full((16000, 2), .25, np.float32), 8000, subtype='FLOAT')
    project = Project.create(tmp_path / 'project', source)
    project.add_clip(project.original_sample_id)
    ffmpeg = json.loads((Path(__file__).parents[1] / '.runtime/installation.json').read_text())['tools']['ffmpeg_path']
    config = {'model_services': {'enabled': []}, 'dsp': {'ffmpeg_path': ffmpeg}}
    tool = ToolExecutor(project, config, engines=Engines(), perception=Perception(),
                        context=TurnContext.create(project.root, 'Process audio'))
    yield tool
    tool.close()


def test_dsp_materializes_new_float_asset_and_records_provenance_without_playback_changes(service):
    project = service.project
    source = project.sample(project.original_sample_id)
    before = project.playlist.snapshot()
    original_bytes = Path(source.file_path).read_bytes()
    result = service.call('dsp_apply', {'sample_id': source.sample_id, 'source_offset': .25,
                                       'source_end': .75, 'gain': 8})
    assert result['sample_id'] != source.sample_id
    assert result == {'sample_id': result['sample_id'], 'duration': .5, 'sample_rate': 8000,
                      'channels': 2, 'peak': 2, 'over_full_scale': True}
    output = project.sample(result['sample_id'])
    np.testing.assert_array_equal(output.data, np.full((4000, 2), 2, np.float32))
    assert sf.info(output.file_path).subtype == 'FLOAT'
    assert Path(source.file_path).read_bytes() == original_bytes
    assert project.playlist.snapshot() == before
    operation = OperationLog(project.root).for_sample(output.sample_id)
    assert operation == {'tool': 'dsp_apply', 'operation': 'dsp', 'outputs': {'sample': output.sample_id},
                         'input_sample_id': source.sample_id, 'turn_id': service.context.id,
                         'parameters': {'source_offset': .25, 'source_end': .75, 'gain': 8,
                                        'playback_rate': 1, 'pitch_semitones': 0}}
    assert service.context.state['tool_calls'] == 1
    assert service.context.state['engine_attempts'] == {}
    assert service.engines.calls == []


def test_identity_dsp_still_creates_independent_asset(service):
    source = service.project.sample(service.project.original_sample_id)
    result = service.call('dsp_apply', {'sample_id': source.sample_id})
    assert result['sample_id'] != source.sample_id
    np.testing.assert_array_equal(service.project.sample(result['sample_id']).data, source.data)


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
    result = service.call('dsp_apply', {'sample_id': sample.sample_id, 'source_offset': 1,
                                       'source_end': 3, 'playback_rate': 2,
                                       'pitch_semitones': -12, 'gain': 2})
    assert len(calls) == 1
    output = service.project.sample(result['sample_id'])
    assert output.data.shape == (24000, 1) and result['duration'] == 1
    center = output.data[6000:18000, 0]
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
        output = first.call('dsp_apply', {'sample_id': project.original_sample_id, 'source_end': .5, 'gain': 2})
        first.call('playing_update', {'clip_id': project.clips()[0].clip_id,
                                      'properties': {'source_id': output['sample_id']}})
        turn.finish({'status': 'cancelled', 'output_path': None})
    finally:
        first.close()
    assert project.playlist.snapshot() == original
    assert output['sample_id'] in project.state['assets']
    next_turn = TurnTransaction(project, 'Use previous candidate').begin()
    second = ToolExecutor(project, service.config, engines=Engines(), perception=Perception(), context=next_turn.context)
    try:
        second.call('playing_update', {'clip_id': project.clips()[0].clip_id,
                                       'properties': {'source_id': output['sample_id']}})
        render = second.call('mixing_render', {})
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
        service.call('dsp_apply', {'sample_id': service.project.original_sample_id, **properties})
    assert service.project.snapshot() == before
    assert not (service.project.root / 'operations.jsonl').exists()


def test_dsp_output_limit_is_checked_before_loading_source(service, monkeypatch):
    service.project.state['render_limits'] = {'max_duration_seconds': 1, 'max_samples': 16000}
    before = service.project.snapshot()
    def forbidden(*args):
        raise AssertionError('Must check output size before decoding audio')
    monkeypatch.setattr(service.project, 'sample', forbidden)
    with pytest.raises(ValueError, match='render limit'):
        service.call('dsp_apply', {'sample_id': service.project.original_sample_id, 'playback_rate': .01})
    assert service.project.snapshot() == before


def test_dsp_uses_normal_budget_and_disabled_plugin_rejects_only_public_tool(service):
    service.config['limits'] = {'max_tool_calls': 1, 'max_engine_calls': 0}
    service.call('dsp_apply', {'sample_id': service.project.original_sample_id, 'gain': .5})
    with pytest.raises(ValueError, match='tool-call budget'):
        service.call('dsp_apply', {'sample_id': service.project.original_sample_id})
    other = ToolExecutor(service.project, {**service.config, 'plugins': {'dsp': {'enabled': False}}},
                         engines=Engines(), perception=Perception(),
                         context=TurnContext.create(service.project.root, 'Playback only'))
    try:
        with pytest.raises(ValueError, match='disabled'):
            other.call('dsp_apply', {'sample_id': service.project.original_sample_id})
        service.project.update_clip(service.project.clips()[0].clip_id, source_end=1, playback_rate=2)
        render = other.call('mixing_render', {})
        assert sf.info(render['path']).frames == 4000
    finally:
        other.close()


def test_dsp_to_playing_replacement_explicitly_resets_baked_properties(service):
    project = service.project
    clip = project.update_clip(project.clips()[0].clip_id, position=.25, gain=2,
                               source_offset=.25, source_end=1.5)
    result = service.call('dsp_apply', {'sample_id': clip.source.sample_id, 'source_offset': .25,
                                       'source_end': .75, 'gain': 3})
    # DSP ignores clip properties; otherwise this would incorrectly produce 1.5.
    assert result['peak'] == .75
    service.call('playing_update', {'clip_id': clip.clip_id, 'properties': {
        'source_id': result['sample_id'], 'source_offset': 0, 'source_end': None,
        'gain': 1, 'playback_rate': 1, 'pitch_semitones': 0}})
    inspected = service.call('playing_inspect', {})['playlist']['clips'][clip.clip_id]
    assert inspected['duration'] == .5 and inspected['source_end'] is None
    render = service.call('mixing_render', {})
    report = service.call('workflow_finish', {'render_id': render['render_id']})
    audio, _ = sf.read(report['output_path'], always_2d=True)
    np.testing.assert_array_equal(audio[:2000], 0)
    np.testing.assert_array_equal(audio[2000:], .75)
    assert audio.shape == (6000, 2)


def test_playing_add_accepts_source_end_and_rejects_duplicate_source_id(service):
    sample_id = service.project.original_sample_id
    result = service.call('playing_add', {'sample_id': sample_id, 'properties': {'source_end': .5}})
    assert result['duration'] == .5
    before = service.project.playlist.snapshot()
    with pytest.raises(ValueError):
        service.call('playing_add', {'sample_id': sample_id, 'properties': {'source_id': sample_id}})
    assert service.project.playlist.snapshot() == before


@pytest.mark.parametrize('tool', ['dsp_apply', 'mixing_render'])
def test_cancellation_stops_real_dsp_child_without_partial_asset_or_render(service, tmp_path, tool):
    ready = tmp_path / 'dsp.pid'
    executable = tmp_path / 'slow-ffmpeg'
    executable.write_text(f'#!{sys.executable}\nimport os,time\nfrom pathlib import Path\nPath({str(ready)!r}).write_text(str(os.getpid()))\ntime.sleep(60)\n')
    executable.chmod(0o700)
    service.project.ffmpeg_path = str(executable)
    service.config['dsp']['ffmpeg_path'] = str(executable)
    if tool == 'mixing_render':
        service.project.update_clip(service.project.clips()[0].clip_id, playback_rate=2)
    args = {} if tool == 'mixing_render' else {'sample_id': service.project.original_sample_id, 'playback_rate': 2}
    before = service.project.snapshot()
    assert 'dsp_apply' in service.tool_catalog, 'DSP tool is not registered'
    with ThreadPoolExecutor(max_workers=1) as threads:
        task = threads.submit(service.call, tool, args)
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
    assert not (service.project.root / 'operations.jsonl').exists()
    assert not list((service.project.root / 'work').glob('dsp_*'))


def test_ffmpeg_failure_does_not_publish_new_asset(service, tmp_path):
    executable = tmp_path / 'failed-ffmpeg'
    executable.write_text(f'#!{sys.executable}\nimport sys\nsys.stderr.write("invalid processing")\nsys.exit(7)\n')
    executable.chmod(0o700)
    service.project.ffmpeg_path = str(executable)
    before = service.project.snapshot()
    with pytest.raises(RuntimeError, match='invalid processing'):
        service.call('dsp_apply', {'sample_id': service.project.original_sample_id, 'playback_rate': 2})
    assert service.project.snapshot() == before
    assert not (service.project.root / 'operations.jsonl').exists()
