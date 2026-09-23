"""The audio-only launcher must not inherit the coding agent's tools."""
import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / 'scripts' / 'launch_dsh.py'


def launcher():
    spec = importlib.util.spec_from_file_location('launch_dsh', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_profile_is_audio_only(tmp_path):
    mod = launcher()
    profile = mod.build_profile(Path('/dsh'), Path('/plugins'), 'test-model')
    rows = profile[0]['insert']
    names = [row['name'] for row in rows]
    assert not any('bash' in name or 'tool-fs' in name or 'user-question' in name for name in names)
    assert sum(name.startswith('/plugins/') and name.endswith('/index.ts') for name in names) == 3
    llm = next(row for row in rows if row['id'] == 'llm-deepseek')
    assert llm['config']['protocol'] == 'chat-completions'
    assert next(row for row in rows if row['id'] == 'sessions')['config']['compression'] == 'none'
    assert next(row for row in rows if row['id'] == 'agent-loop')['config']['maxParallelToolCalls'] == 1


def test_prepare_keeps_credentials_out_of_files(tmp_path, monkeypatch):
    mod = launcher()
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'secret-key')
    prepared = mod.prepare_launch('edit words', tmp_path, 'http://127.0.0.1:1234', 'private-token',
        {'dsh': {}, 'deepseek': {'model': 'deepseek-chat'}, '_installation': {'dsh': {'source_dir': '/source', 'node_path': '/node'}}})
    assert prepared['env']['SPEECH_AGENT_TOKEN'] == 'private-token'
    assert prepared['env']['DEEPSEEK_API_KEY'] == 'secret-key'
    for path in tmp_path.rglob('*'):
        if path.is_file():
            assert 'secret-key' not in path.read_text()
            assert 'private-token' not in path.read_text()
    assert prepared['cwd'] == str(tmp_path)
    assert '--json' in prepared['command']
    manifest = json.loads((tmp_path / '.dsh/profiles/speech-agent/package.json').read_text())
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
