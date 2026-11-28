"""The audio-only launcher must not inherit the coding agent's tools."""
import importlib.util
import json
from pathlib import Path
import pytest
from speech_agent.configuration.loader import load_config, load_settings

SCRIPT = Path(__file__).parents[1] / 'speech_agent' / 'dsh' / 'profile.py'


def launcher():
    spec = importlib.util.spec_from_file_location('launch_dsh', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_profile_is_audio_only(tmp_path):
    mod = launcher()
    profile = mod.build_profile(Path('/source'), 'test-model', load_settings(required_engines=()))
    rows = profile[0]['insert']
    names = [row['name'] for row in rows]
    assert not any('bash' in name or 'tool-fs' in name or 'user-question' in name for name in names)
    domains = {row['id'] for row in profile[1:]}
    assert {'speech-python', 'speech-workflow', 'session-control'} <= domains
    assert 'speech-omni-lens' not in domains
    llm = next(row for row in rows if row['id'] == 'llm-deepseek')
    assert llm['name'] == '@deepseek-ai/dsh-llm-deepseek-api-key'
    assert next(row for row in rows if row['id'] == 'sessions')['config']['compression'] == 'none'
    assert next(row for row in rows if row['id'] == 'agent-loop')['config']['maxParallelToolCalls'] == 1


def test_prepare_keeps_credentials_out_of_files(tmp_path, monkeypatch):
    mod = launcher()
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'secret-key')
    config = load_config()
    config['_dsh_session'] = {'home': str(tmp_path / 'home')}
    prepared = mod.prepare_session_launch(tmp_path, 'http://127.0.0.1:1234', 'private-token', config)
    assert prepared['env']['SPEECH_AGENT_TOKEN'] == 'private-token'
    assert prepared['env']['DEEPSEEK_API_KEY'] == 'secret-key'
    for path in tmp_path.rglob('*'):
        if path.is_file():
            assert 'secret-key' not in path.read_text()
            assert 'private-token' not in path.read_text()
    assert prepared['cwd'] == str(tmp_path)
    assert '--profile' in prepared['command']
    manifest = json.loads((Path(prepared['profile_path']) / 'package.json').read_text())
    assert manifest['dsh']['profile']['bundles'] == ['dsh-sound-editing']


def test_resolved_runtime_requires_installation_record():
    import pytest
    mod=launcher()
    with pytest.raises(ValueError, match='installation'):
        mod.resolve_runtime({'dsh': {'source_dir': '/old', 'node_path': '/old/node'}})


def test_resolved_runtime_uses_installed_source_and_node():
    mod=launcher()
    facts={'source_dir':'/installed/source','node_path':'/installed/node'}
    assert mod.resolve_runtime({'dsh':{},'_installation':{'dsh':facts}})==facts


def test_profile_uses_official_skill_and_plan_plugins():
    rows = launcher().build_profile(Path('/source'), 'test-model', load_settings(required_engines=()))[0]['insert']
    by_id = {row['id']: row for row in rows}
    assert {'skill', 'tool-skill', 'tool-todo'} <= by_id.keys()
    system = by_id['system-prompt']['config']
    assert system.get('includeHarnessIdentity', True) is True
    assert system.get('includeRuntimeContext', True) is True
    assert '## Observe and decide' not in system.get('personaPrefix', '')
    assert 'skill-filesystem' not in by_id
    assert by_id['tool-todo']['config']['allowParallelInProgress'] is False


def test_disabled_plugins_are_not_loaded_or_awaited(tmp_path):
    config = load_config()
    config['plugins'] = {name: {'enabled': False} for name in
                         ('editing', 'generation', 'separation')}
    prepared = launcher().prepare_session_launch(tmp_path, 'http://localhost:1234', 'token', config)
    text = (Path(prepared['profile_path'])/'cordis.patch.yml').read_text()
    assert 'speech-editing' not in {row['id'] for row in json.loads(text)[1:]}
    assert 'speechEditingReady' not in text
    assert 'speechPythonReady' in text
