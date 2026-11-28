"""Validate that the application profile configures its installed bundle only once."""
import json
from pathlib import Path

import pytest

from speech_agent.configuration.loader import load_config
from speech_agent.configuration.schema import validate_shape, validate_types
from speech_agent.dsh.profile import prepare_session_launch
from speech_agent.execution.catalogue import loop_tools, required_engines, selected_tools
from speech_agent.execution.router import ToolRouter


def test_profile_loads_bundled_entries_and_mounts_configured_models(tmp_path):
    config = load_config()
    config['model_services']['enabled'] = ['sam']
    config['dsh'].update(router_protocol='openai-completions', model='test-deepseek',
                         base_url='https://example.test/v1')
    config['_dsh_session'] = {'home':str(tmp_path/'home')}
    launch = prepare_session_launch(tmp_path/'cwd', 'http://localhost:1234', 'test', config)
    profile = Path(launch['profile_path'])
    manifest = json.loads((profile/'package.json').read_text())
    assert manifest['dsh']['profile']['bundles'] == ['dsh-sound-editing']
    patches = json.loads((profile/'cordis.patch.yml').read_text())
    services = {r['id']:r for r in patches[0]['insert']}
    assert services['agent-default-model']['config'] == {'provider':'deepseek-openai','model':'test-deepseek'}
    assert all('dsh-sound-editing/' not in r['name'] for r in services.values())
    control = next(r for r in patches[1:] if r['id'] == 'session-control')['config']['loop']
    assert (control['routerPreset'],control['workerPreset']) == ('sound-router','sound-worker')
    assert control['qwen'] == {'timeoutMs': int(config['qwen']['remote']['timeout_seconds'] * 1000)}
    capabilities = set(selected_tools(config)) | {'ask_listener_experts', 'delegate_audio_edit', 'skill', 'todo_write'}
    for role in ('router', 'worker'):
        assert control[role+'Tools'] == [name for name in config['loop'][role+'_tools'] if name in capabilities]
    assert set(control['workerTools']) >= {'skill', 'ask_listener_experts', 'run_python'}
    assert set(control['routerTools']) >= {'skill', 'todo_write', 'delegate_audio_edit', 'run_python'}
    patches_by_id = {row['id']: row for row in patches[1:]}
    assert patches_by_id['speech-python']['config']['toolNames'] == ['run_python']
    assert {'speech-dsp', 'speech-playing', 'speech-measurement', 'speech-omni-lens'}.isdisjoint(patches_by_id)
    assert 'sam-separation-tool' not in control['routerTools'] and 'sam-separation-tool' in control['workerTools']
    assert {'delegate_audio_edit','subagent','subagent_fork'}.isdisjoint(control['workerTools'])


def test_bundled_role_instructions_match_worker_tool_contract():
    roles = Path(__file__).parents[1] / 'dsh_plugins' / 'roles'
    worker = (roles / 'worker' / 'persona.md').read_text()
    assert 'DeepSeek worker' in worker
    import yaml

    patch = yaml.safe_load((roles.parent / 'cordis.patch.yml').read_text())
    presets = {row['id']: row['config'] for row in patch[0]['insert']}
    registered = {
        role: {row['name']: row['file'] for row in presets['sound-' + role]['plugins'][0]['config']['skills']}
        for role in ('router', 'worker')
    }
    assert registered['worker']['using-listener-expert'] == 'using-listener-expert.md'
    assert 'using-listener-expert' not in registered['router']
    listening = (roles / 'worker' / registered['worker']['using-listener-expert']).read_text()
    assert all(field in listening for field in ('`arguments`', '`perception`', '`intent`', '`adjustments`',
                                               '`run_python`', '`ask_listener_experts`', '`listener.post`'))
    assert 'ask_listener_experts' in worker and 'MOSS-Transcribe-Diarize' in worker
    for instructions in (worker, listening):
        assert 'MOSS-Audio and Qwen3-Omni hear the same audio intervals' in instructions
        assert 'use the MOSS account' in instructions
    assert '`listener.pre.qwen.task_reasoning`' in listening and '`listener.pre.qwen.reason`' in listening
    assert '`qwen.evaluation`' in listening
    router = (roles / 'router' / 'persona.md').read_text()
    assert 'DeepSeek worker' in router and 'delegate_audio_edit' in router
    all_skills = '\n'.join(path.read_text() for path in roles.rglob('*.md'))
    assert all(stale not in all_skills for stale in ('select_worker_audio', 'Qwen session', 'Qwen worker'))


@pytest.mark.parametrize('settings', [
    {'max_steps':0},
    {'worker_tools':['run_python','run_python']},
    {'router_tools':['ask_listener_experts']},
    {'worker_tools':['unregistered']},
    {'experts':{'moss':{'timeout':'a second'}}},
    {'experts':{'moss':{'typo':True}}},
])
def test_loop_settings_reject_invalid_deployments(settings):
    with pytest.raises(ValueError, match='loop'):
        validate_shape({'loop':settings})
        validate_types({'loop':settings})


def test_explicit_names_control_registration_and_backend_access(tmp_path):
    from speech_agent.dsh.profile import build_profile
    config = load_config()
    config['model_services']['enabled'] = ['auk', 'stable_audio', 'ace_step']
    # Three deployed generation contracts, independently chosen subsets for each role.
    config['loop']['router_tools'] = ['AuK-generate-tool']
    config['loop']['worker_tools'] = ['StableAudio-generate-tool']
    assert set(required_engines(config)) == {'auk', 'stable_audio'}
    for role in ('router', 'worker'):
        assert list(loop_tools(config, role)) == config['loop'][role + '_tools']
    rows = {r['id']: r for r in build_profile(tmp_path, 'test', config)[1:]}
    assert rows['speech-generation']['config']['toolNames'] == ['AuK-generate-tool', 'StableAudio-generate-tool']
    control = rows['session-control']['config']['loop']
    assert control['routerTools'] == ['AuK-generate-tool']
    assert control['workerTools'] == ['StableAudio-generate-tool']
    router = ToolRouter(config)
    router.attach(object(), root_id='root', generation=1)
    with pytest.raises(ValueError, match='unavailable in the router: ACEStep-generate-tool'):
        router.call('ACEStep-generate-tool', {}, root_id='root', generation=1, agent_id='root')
    with pytest.raises(ValueError, match='unavailable in the router: delegate_audio_edit'):
        router.worker('open', root_id='root', generation=1, agent_id='child', call_id='c')
