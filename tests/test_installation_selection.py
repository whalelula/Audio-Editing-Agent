"""Installation target selection preserves usable base and unrelated model facts."""
import json
import pytest
from test_installation_authority import fake_install


@pytest.mark.parametrize('names', [[], ['sam', 'auk'], ['sam', 'auk', 'stable_audio', 'ace_step']])
def test_installation_records_only_selected_models(tmp_path, monkeypatch, names):
    install, root, _ = fake_install(tmp_path, monkeypatch)
    (root/'config/local.json').write_text(json.dumps({'model_services': {'enabled': names}}))
    install.main(['--base-only'] if not names else [])
    facts = json.loads((root/'.runtime/installation.json').read_text())
    assert set(facts['engines']) == set(names)
    assert facts['main_python'] and facts['dsh'] and facts['tools']


def test_base_and_subset_updates_preserve_other_models(tmp_path, monkeypatch):
    install, root, _ = fake_install(tmp_path, monkeypatch)
    (root/'config/local.json').write_text(json.dumps({'model_services': {'enabled': ['sam', 'auk']}}))
    install.main([])
    path = root/'.runtime/installation.json'
    before = json.loads(path.read_text())
    install.main(['--models', 'ace_step'])
    after = json.loads(path.read_text())
    for name in ('sam', 'auk'):
        assert after['engines'][name] == before['engines'][name]
    install.main(['--base-only'])
    assert json.loads(path.read_text())['engines'] == after['engines']


def test_selected_missing_model_errors_without_installing(tmp_path, monkeypatch):
    import speech_agent.configuration.loader as config
    import speech_agent.installation.runtime as runtime
    install, root, _ = fake_install(tmp_path, monkeypatch)
    install.main(['--base-only'])
    cfg = config.load_config()
    monkeypatch.setattr(runtime, 'python_environment', lambda cfg: {'ok': True})
    with pytest.raises(ValueError, match=r'sam.*not installed.*setup_env.sh'):
        runtime.verify_runtime({**cfg, 'model_services': {'enabled': ['sam']}})
    assert cfg['_installation']['engines'] == {}


@pytest.mark.parametrize('name,field', [('ace_step', 'source_commit'), ('ace_step', 'model_revision'), ('ace_step', 'common_revision'), ('stable_audio', 'revision')])
def test_user_revision_overrides_rejected(name, field):
    from speech_agent.configuration.loader import validate_settings
    with pytest.raises(ValueError, match=field):
        validate_settings({name: {field: 'unverified'}})


def test_added_registry_model_installs_without_installer_branch(tmp_path, monkeypatch):
    from speech_agent.models.registry import ModelSpec, InstallationSpec, MODELS
    import speech_agent.configuration.loader as config
    install, root, _ = fake_install(tmp_path, monkeypatch)
    spec = ModelSpec('fixture_model', 'fixture:Runtime', 'generate', 19999, frozenset(), {}, {},
                     InstallationSpec('fixture_model', 'fixture_model', 'dependencies/fixture.lock', 'dependencies/fixture.conda.lock', 'fixture'))
    monkeypatch.setitem(MODELS, spec.name, spec)
    path = root/'dependencies/sources.lock.json'
    lock = json.loads(path.read_text())
    lock['sources'][spec.name] = {'repository': 'https://example.test/model', 'commit': 'a'*40}
    lock['python'][spec.name] = '3.11.16'
    path.write_text(json.dumps(lock))
    install.main(['--models', spec.name])
    cfg = config.load_config()
    assert set(cfg['_installation']['engines']) == {spec.name}
    assert cfg[spec.name]['repo'].endswith(spec.name+'-'+'a'*40)


def test_base_runtime_works_with_all_models_disabled(tmp_path, monkeypatch):
    from speech_agent.configuration import load_config
    from speech_agent.installation import runtime, checks, dsh
    install, root, _ = fake_install(tmp_path, monkeypatch)
    install.main(['--base-only'])
    cfg = load_config()
    cfg['model_services'] = {'enabled': []}
    monkeypatch.setattr(runtime, 'python_environment', lambda cfg: {'ok': True})
    monkeypatch.setattr(dsh, 'verify_published_runtime', lambda facts: facts)
    monkeypatch.setattr(checks, 'check_checkout', lambda *args: pytest.fail('Unselected model checked'))
    lock = checks.sources_lock()
    monkeypatch.setattr(runtime.subprocess, 'check_output', lambda args, **kwargs:
                        'v'+lock['node']['version'] if args[-1] == '--version' else 'ffmpeg version '+lock['ffmpeg']['version'])
    runtime.verify_runtime(cfg)


def test_unverified_installed_weight_revision_is_rejected(tmp_path, monkeypatch):
    from speech_agent.installation import read_installation
    install, root, _ = fake_install(tmp_path, monkeypatch)
    install.main(['--models', 'ace_step'])
    path = root/'.runtime/installation.json'
    facts = json.loads(path.read_text())
    facts['engines']['ace_step']['weights'] = {'base': {'revision': 'invented'}}
    path.write_text(json.dumps(facts))
    with pytest.raises(ValueError, match='weight revisions differ'):
        read_installation(root/'.runtime', root)


def test_shared_checks_import_with_standard_library_only():
    import subprocess
    import sys
    code = '''import sys
before = list(sys.path)
import speech_agent.installation.checks
assert sys.path == before
assert 'speech_agent.installation.executor' not in sys.modules
assert 'torch' not in sys.modules and 'numpy' not in sys.modules
'''
    result = subprocess.run([sys.executable, '-S', '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
