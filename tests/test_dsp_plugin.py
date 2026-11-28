"""Project-bound Python must be usable through the actual DSH tool transport."""
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from speech_agent.configuration.loader import load_settings
from speech_agent.dsh.conversation import Conversation
from speech_agent.dsh.profile import build_profile, run_dsh
from speech_agent.execution.catalogue import described_tools, required_engines
from speech_agent.execution.router import ToolRouter
from native_fixture import native
from test_service import service


@pytest.mark.parametrize('profile', ['speech', 'all-audio'])
def test_python_profile_serves_both_roles_and_has_no_model_dependency(profile):
    root = Path(__file__).parents[1]
    config = load_settings(root / 'config/profiles' / f'{profile}.json')
    config['model_services'] = {'enabled': []}
    tools = {tool['name']: tool for tool in described_tools(config)}
    assert 'run_python' in tools and required_engines(config) == ()
    schema = tools['run_python']['input_schema']
    assert schema['required'] == ['code'] and set(schema['properties']) == {'code'}
    patches = build_profile(Path('/sdk'), 'test', config)
    rows = {row['id']: row for row in patches[1:]}
    assert rows['speech-python']['config']['toolNames'] == ['run_python']
    assert 'speechPythonReady' in rows['session-control']['inject']
    permissions = rows['session-control']['config']['loop']
    assert 'run_python' in permissions['routerTools'] and 'run_python' in permissions['workerTools']
    workflow = {'workflow_finish', 'workflow_stop'}
    assert workflow <= set(permissions['routerTools'])
    assert workflow.isdisjoint(permissions['workerTools'])
    config['plugins']['python'] = {'enabled': False}
    patches = build_profile(Path('/sdk'), 'test', config)
    rows = {row['id']: row for row in patches[1:]}
    assert 'speech-python' not in rows
    assert 'speechPythonReady' not in rows['session-control']['inject']
    assert 'run_python' not in rows['session-control']['config']['loop']['workerTools']



def tool_results(body):
    return [json.loads(message['content']) for message in body['messages'] if message['role'] == 'tool']


@pytest.mark.parametrize('entrypoint', ['run', 'chat'])
def test_native_python_asset_then_placement_then_finish_delivers_trimmed_audio(native, entrypoint):
    project = native.service.project
    clip = project.clips()[0]
    before = project.playlist.snapshot()
    source_id = project.original_sample_id
    def respond(body):
        tools = {tool['function']['name']: tool['function'] for tool in body['tools']}
        assert 'run_python' in tools
        assert set(tools['run_python']['parameters']['properties']) == {'code'}
        results = tool_results(body)
        if not results:
            code = (f"source = project.sample({source_id!r})\n"
                    "audio = process_sample(source, source_offset=.02, source_end=.06, gain=3)\n"
                    "sf.write('trim.wav', audio, source.sample_rate, subtype='FLOAT')\n"
                    "result = project.import_asset('trim.wav').sample_id")
            return ('run_python', {'code': code})
        if len(results) == 1:
            assert project.playlist.snapshot() == before
            candidate = results[0]['result']
            assert results[0]['new_sample_ids'] == [candidate] and candidate != source_id
            return ('run_python', {'code': f'project.update_clip({clip.clip_id!r}, source_id={candidate!r})'})
        if len(results) == 2:
            return ('run_python', {'code': 'render_mix()'})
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


def test_removing_deployed_tool_from_role_lists_changes_live_visibility_and_admission(native):
    for role in ('router', 'worker'):
        native.config['loop'][role+'_tools'].remove('run_python')
    assert 'run_python' in {tool['name'] for tool in described_tools(native.config)}
    native.script[:] = ['Done.']
    result = run_dsh('List the available tools.', native.workspace,
                     native.endpoint, 'fixture-token', native.config)
    assert result.returncode == 0, result.stdout + result.stderr
    visible = {tool['function']['name'] for tool in native.requests[0]['tools']}
    assert 'run_python' not in visible and 'workflow_finish' in visible

    router = ToolRouter(native.config)
    router.attach(native.service, root_id='root', generation=1)
    root = dict(root_id='root', generation=1, agent_id='root')
    child = root | dict(agent_id='w', call_id='c')
    sample = native.service.project.original_sample_id
    try:
        router.worker('open', **child, task='inspect audio', input_ids=[sample],
                      constraints=[], acceptance_criteria=[])
        for identity, role in [(root, 'router'), (child, 'worker')]:
            with pytest.raises(ValueError, match=f'unavailable in the {role}: run_python'):
                router.call('run_python', {'code': 'result = project.snapshot()'}, **identity)
    finally:
        router.detach()


def test_lower_level_render_works_when_public_python_is_disabled(native):
    native.config['plugins']['python'] = {'enabled': False}
    native.service.config.update(native.config)
    native.service.project.ffmpeg_path = native.config['dsp']['ffmpeg_path']
    native.script[:] = ['Done.']
    result = run_dsh('List available tools.', native.workspace,
                     native.endpoint, 'fixture-token', native.config)
    assert result.returncode == 0, result.stderr + result.stdout
    assert 'run_python' not in {tool['function']['name'] for tool in native.requests[0]['tools']}
    project = native.service.project
    project.update_clip(project.clips()[0].clip_id, source_end=.05, playback_rate=2)
    assert sf.info(project.export()['path']).frames == 600
