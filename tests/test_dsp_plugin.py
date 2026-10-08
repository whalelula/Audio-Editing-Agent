"""The DSP domain must be usable through the actual DSH tool transport."""
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from speech_agent.configuration.loader import load_settings
from speech_agent.dsh.conversation import Conversation
from speech_agent.dsh.profile import build_profile, run_dsh
from speech_agent.execution.catalogue import described_tools, required_engines
from test_native_task_context import native
from test_service import service


@pytest.mark.parametrize('profile', ['speech', 'all-audio'])
def test_dsp_profile_has_readiness_worker_access_and_no_model_dependency(profile):
    root = Path(__file__).parents[1]
    config = load_settings(root / 'config/profiles' / f'{profile}.json')
    config['model_services'] = {'enabled': []}
    tools = {tool['name']: tool for tool in described_tools(config)}
    assert 'dsp_apply' in tools and required_engines(config) == ()
    assert 'source_id' not in tools['playing_add']['input_schema']['properties']['properties']['properties']
    rows = {row['id']: row for row in build_profile(Path('/sdk'), Path('/plugins'), 'test', config)[0]['insert']}
    assert rows['speech-dsp']['config']['toolNames'] == ['dsp_apply','dsp_midi_summary','dsp_midi_query','dsp_midi_compare','dsp_transients','dsp_envelope']
    for controller in ('session-control', 'tool-subagent', 'tool-subagent_fork'):
        assert 'speechDspReady' in rows[controller]['inject']
    assert 'dsp_apply' in rows['tool-subagent']['config']['toolFilter']['allow']
    config['plugins']['dsp'] = {'enabled': False}
    rows = {row['id']: row for row in build_profile(Path('/sdk'), Path('/plugins'), 'test', config)[0]['insert']}
    assert 'speech-dsp' not in rows
    assert 'speechDspReady' not in rows['session-control']['inject']
    assert 'dsp_apply' not in rows['tool-subagent']['config']['toolFilter']['allow']


def tool_results(body):
    return [json.loads(message['content']) for message in body['messages'] if message['role'] == 'tool']


@pytest.mark.parametrize('entrypoint', ['run', 'chat'])
def test_native_dsp_then_playing_then_finish_delivers_trimmed_audio(native, entrypoint):
    project = native.service.project
    clip = project.clips()[0]
    before = project.playlist.snapshot()
    source_id = project.original_sample_id
    def respond(body):
        tools = {tool['function']['name']: tool['function'] for tool in body['tools']}
        assert 'dsp_apply' in tools
        assert 'source_end' in tools['dsp_apply']['parameters']['properties']
        results = tool_results(body)
        if not results:
            return ('dsp_apply', {'sample_id': source_id, 'source_offset': .02, 'source_end': .06, 'gain': 3})
        if len(results) == 1:
            assert project.playlist.snapshot() == before
            assert results[0]['sample_id'] != source_id
            return ('playing_update', {'clip_id': clip.clip_id, 'properties': {
                'source_id': results[0]['sample_id'], 'source_offset': 0, 'source_end': None,
                'gain': 1, 'playback_rate': 1, 'pitch_semitones': 0}})
        if len(results) == 2:
            return ('mixing_render', {})
        if len(results) == 3:
            return ('workflow_finish', {'render_id': results[-1]['render_id']})
        return 'Trimmed audio is ready.'
    native.script[:] = [respond]
    if entrypoint == 'run':
        result = run_dsh('Prepare a trimmed louder asset and place it.', native.workspace,
                         native.endpoint, 'fixture-token', native.config)
        assert result.returncode == 0, result.stderr + result.stdout
    else:
        with Conversation(native.config, native.workspace, 'dsp-chat', native.endpoint, 'fixture-token') as conversation:
            assert conversation.run('Prepare a trimmed louder asset and place it.')['returncode'] == 0
    assert len(native.requests) == 5
    report = native.service.finalize_after_agent()
    assert report['status'] == 'completed'
    audio, sr = sf.read(report['output_path'], always_2d=True)
    assert sr == 24000 and audio.shape == (960, 1)
    np.testing.assert_allclose(audio, .3, atol=1e-7)
    assert native.service.context.state['engine_attempts'] == {}


def test_native_playing_renders_when_public_dsp_is_disabled(native):
    native.config['plugins']['dsp'] = {'enabled': False}
    native.service.config.update(native.config)
    native.service.project.ffmpeg_path = native.config['dsp']['ffmpeg_path']
    clip = native.service.project.clips()[0]
    def respond(body):
        assert 'dsp_apply' not in {tool['function']['name'] for tool in body['tools']}
        results = tool_results(body)
        if not results:
            return ('playing_update', {'clip_id': clip.clip_id,
                                       'properties': {'source_end': .05, 'playback_rate': 2}})
        if len(results) == 1:
            return ('mixing_render', {})
        return 'Playback rendered.'
    native.script[:] = [respond]
    result = run_dsh('Trim playback and double speed.', native.workspace,
                     native.endpoint, 'fixture-token', native.config)
    assert result.returncode == 0, result.stderr + result.stdout
    render = native.service.context.state['renders'][-1]
    assert sf.info(render['path']).frames == 600


def test_native_worker_creates_dsp_candidate_without_playback_authority(native):
    before = native.service.project.playlist.snapshot()
    worker_requests = []
    def respond(body):
        worker = any('You are a delegated audio worker' in str(m.get('content', ''))
                     for m in body['messages'] if m['role'] == 'system')
        if worker:
            worker_requests.append(body)
            names = {tool['function']['name'] for tool in body['tools']}
            assert 'dsp_apply' in names
            assert not names & {'playing_update', 'playing_add', 'mixing_render', 'workflow_finish'}
            if len(worker_requests) == 1:
                return ('dsp_apply', {'sample_id': native.service.project.original_sample_id,
                                      'source_end': .05, 'gain': .5})
            assert tool_results(body)[-1]['duration'] == .05
            return 'DSP candidate created.'
        if any(m['role'] == 'tool' for m in body['messages']):
            return 'Candidate retained without adoption.'
        return ('subagent', {'description': 'Prepare candidate', 'prompt': 'Create a trimmed quieter DSP asset; do not change playback.'})
    native.script[:] = [respond]
    result = run_dsh('Delegate candidate creation.', native.workspace,
                     native.endpoint, 'fixture-token', native.config)
    assert result.returncode == 0, result.stderr + result.stdout
    assert len(worker_requests) == 2
    assert len(native.service.project.state['assets']) == 2
    assert native.service.project.playlist.snapshot() == before
    assert native.service.context.state['engine_attempts'] == {}
