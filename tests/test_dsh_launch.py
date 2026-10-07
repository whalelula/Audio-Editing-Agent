"""The audio-only launcher must not inherit the coding agent's tools."""
import importlib.util
import json
from pathlib import Path
import pytest

SCRIPT = Path(__file__).parents[1] / 'speech_agent' / 'dsh' / 'profile.py'


def launcher():
    spec = importlib.util.spec_from_file_location('launch_dsh', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_profile_is_audio_only(tmp_path):
    mod = launcher()
    profile = mod.build_profile(Path('/source'), Path('/plugins'), 'test-model')
    rows = profile[0]['insert']
    names = [row['name'] for row in rows]
    assert not any('bash' in name or 'tool-fs' in name or 'user-question' in name for name in names)
    assert {name for name in names if name.startswith('/plugins/')} == {
        '/plugins/separation/index.js', '/plugins/editing/index.js', '/plugins/dsp/index.js',
        '/plugins/playing/index.js', '/plugins/omni-lens/index.js', '/plugins/generation/index.js',
        '/plugins/task-context/index.js', '/plugins/session-control/index.js', '/plugins/workflow/index.js', '/plugins/subagent-context/index.js',
    }
    llm = next(row for row in rows if row['id'] == 'llm-deepseek')
    assert llm['name'] == '@deepseek-ai/dsh-llm-deepseek-api-key'
    assert next(row for row in rows if row['id'] == 'sessions')['config']['compression'] == 'none'
    assert next(row for row in rows if row['id'] == 'agent-loop')['config']['maxParallelToolCalls'] == 2


def test_prepare_keeps_credentials_out_of_files(tmp_path, monkeypatch):
    mod = launcher()
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'secret-key')
    prepared = mod.prepare_session_launch(tmp_path, 'http://127.0.0.1:1234', 'private-token',
        {'dsh': {}, 'deepseek': {'model': 'deepseek-chat'}, '_installation': {'dsh': {'source_dir': '/source', 'node_path': '/node'}}})
    assert prepared['env']['SPEECH_AGENT_TOKEN'] == 'private-token'
    assert prepared['env']['DEEPSEEK_API_KEY'] == 'secret-key'
    for path in tmp_path.rglob('*'):
        if path.is_file():
            assert 'secret-key' not in path.read_text()
            assert 'private-token' not in path.read_text()
    assert prepared['cwd'] == str(tmp_path)
    assert '--profile' in prepared['command']
    manifest = json.loads((Path(prepared['profile_path']) / 'package.json').read_text())
    assert manifest['dsh']['profile']['bundles'] == []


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
    rows = launcher().build_profile(Path('/source'), Path('/plugins'), 'test-model')[0]['insert']
    by_id = {row['id']: row for row in rows}
    assert {'skill', 'skill-filesystem', 'tool-skill', 'tool-todo'} <= by_id.keys()
    system = by_id['system-prompt']['config']
    assert system.get('includeHarnessIdentity', True) is True
    assert system.get('includeRuntimeContext', True) is True
    assert '## Observe and decide' not in system.get('personaPrefix', '')
    assert by_id['skill-filesystem']['config']['includeDefaultRoots'] is False
    assert by_id['tool-todo']['config']['allowParallelInProgress'] is False


def test_disabled_plugins_are_not_loaded_or_awaited(tmp_path):
    config = {'dsh': {}, 'deepseek': {'model': 'deepseek-chat'},
              '_installation': {'dsh': {'source_dir': '/source', 'node_path': '/node'}},
              'plugins': {name: {'enabled': False} for name in
                          ('editing', 'generation', 'separation', 'omni-lens')}}
    prepared = launcher().prepare_session_launch(tmp_path, 'http://localhost:1234', 'token', config)
    text = (Path(prepared['profile_path'])/'cordis.patch.yml').read_text()
    assert 'id: speech-editing' not in text
    assert 'speechEditingReady' not in text
    assert 'speechPlayingReady' in text
